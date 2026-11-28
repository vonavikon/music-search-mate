"""Тесты сборщика живых пар «Не то» (scripts/live_feedback.py).

Сырые данные синтетические, лежат в tmp_path. Ни сети, ни ssh: external_ip,
copy_to_server и run_remote на каждом тесте подменены запретом, тест включает
их только заглушками. Скрипты для контейнеров исполняются локальным Python на
временной SQLite-базе настоящей схемы, SQL для ClickHouse проверяется как текст.
"""
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_feedback.py"
if not _SCRIPT.exists():
    pytest.skip("scripts/live_feedback.py нет в дереве (публичное зеркало)",
                allow_module_level=True)
_spec = importlib.util.spec_from_file_location("live_feedback", _SCRIPT)
lf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lf)

# настоящие реализации трёх функций, ходящих наружу: фикстура ниже подменяет их запретом
REAL = {"external_ip": lf.external_ip, "copy_to_server": lf.copy_to_server, "run_remote": lf.run_remote}

T0 = datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp()      # 2026-10-01 00:00 UTC
DAY = "2026-10-01"
MINUTE = 60

# идентификаторы посетителей: не должны дойти ни до датасета, ни до лога
IDENT = {
    "session_key": "SK-7f3a9c1e5b2d4a6f8e0c",
    "uid": "UID-2b7d4f6a8c0e1a3d5f7b",
    "ip_hash": "IPH-a1b2c3d4e5f60718293a4b5c6d7e8f90",
    "user_id": 987654321,
    "chat_id": -100987654321,
    "correlation_id": "COR-c9f1a3e5b7d2f4a6c8e0b1d3f5a7c9e1",
    "session_id": "VIS-5d4c3b2a1f0e9d8c7b6a",
}


def tid(n):
    """trace_id из 32 шестнадцатеричных знаков; разные числа различаются первыми восемью."""
    return format(n, "08x") + "0" * 24


def vid(n):
    """video_id ровно из 11 знаков, как у YouTube."""
    return f"v{n:010d}"


def sid(letter):
    """search_id сайта: 32 шестнадцатеричных знака."""
    return letter * 32


def site_search(search_id, trace_id=None, *, ts=T0, session_key=None,
                visit=IDENT["session_id"], intent="this_track", lang="ru", status="ok"):
    """Серверный близнец search_done: session_key пустой, trace_id и q_lang живут здесь."""
    props = {"status": status, "took_ms": 1100, "cache_hit": False, "q_len": 20,
             "intent": intent, "q_lang": lang, "q_norm": "хвост-кеша-не-для-датасета",
             "search_id": search_id, "cache_key": "c" * 64, "trace_id": trace_id}
    return {"session_key": session_key, "ts": ts, "event": "search_done",
            "search_id": search_id, "session_id": visit, "props": props}


def site_verdict(kind, ts, *, search_id, chain_pos, video_id,
                 session_key=IDENT["session_key"], visit=IDENT["session_id"],
                 intent="this_track"):
    return {"session_key": session_key, "ts": ts, "event": f"verdict_{kind}",
            "search_id": search_id, "session_id": visit,
            "props": {"chain_pos": chain_pos, "time_to_verdict_ms": 1400,
                      "search_id": search_id, "video_id": video_id, "intent": intent}}


RANK_INPUT = (
    "Описание: песня\nСигналы: mood=dark\n\nКандидаты:\n"
    f"0. video_id={vid(1)} | Policy of Truth | Depeche Mode - Topic | dur=240s | views=10\n"
    f"1. video_id={vid(2)} | Waiting for the Night (Remix) | Depeche Mode | dur=303s | views=5\n"
    f"2. video_id={vid(3)} | Enjoy the Silence | Depeche Mode - Topic | dur=390s | views=9\n")


def trace(n, name, value, output=None):
    """Строка traces.jsonl; input и output лежат JSON-кодом, как в events_full."""
    return {"trace_id": tid(n), "name": name, "input": json.dumps(value),
            "output": None if output is None else json.dumps(output)}


def rank_trace(n, *, text, ranked=None):
    return trace(n, "llm-rank", text, {"ranked": ranked if ranked is not None else [
        {"video_id": vid(1), "score": 0.9, "rationale": "хит"},
        {"video_id": vid(2), "score": 0.5, "rationale": "похоже"},
        {"video_id": vid(3), "score": 0.1, "rationale": "далеко"}],
        "best_index": 0, "confidence": "high", "verdict": "сингл"})


def bot_query(n, description, *, ts, user=IDENT["user_id"], intent="mood"):
    return {"id": n, "created_at": ts, "user_id": user, "intent": intent,
            "description": description, "best_video_id": vid(100 + n),
            "best_title": f"Лучший номер {n}", "confidence": "high",
            "outcome": "ok", "chat_type": "private"}


def bot_feedback(ts, query_id, video_id, title, verdict, rank):
    return {"created_at": ts, "query_id": query_id, "video_id": video_id,
            "title": title, "feedback": verdict, "shown_rank": rank}


def write_raw(raw_dir, *, site=(), traces=(), queries=(), feedback=()):
    raw_dir.mkdir(parents=True, exist_ok=True)
    lf.write_json(raw_dir / lf.RAW_SITE, list(site))
    lf.write_jsonl(raw_dir / lf.RAW_TRACES, list(traces))
    lf.write_json(raw_dir / lf.RAW_QUERIES, list(queries))
    lf.write_json(raw_dir / lf.RAW_FEEDBACK, list(feedback))


def build(tmp_path, **parts):
    """Сборка через настоящие файлы и настоящую cmd_build: строки, лог, stdout."""
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "out"
    write_raw(raw_dir, **parts)
    code = lf.main(["build", "--raw", str(raw_dir), "--out", str(out_dir)])
    assert code == 0
    rows = [json.loads(line) for line in
            (out_dir / lf.OUT_DATASET).read_text(encoding="utf-8").splitlines()]
    log = (out_dir / lf.OUT_LOG).read_text(encoding="utf-8")
    return rows, log


def one(rows, **wanted):
    """Единственная строка с нужными значениями полей."""
    found = [row for row in rows if all(row.get(key) == value for key, value in wanted.items())]
    assert len(found) == 1, f"ожидалась одна строка {wanted}, найдено {len(found)}: {rows}"
    return found[0]


@pytest.fixture(autouse=True)
def _no_servers(monkeypatch):
    """Сеть и серверы запрещены: попытка роняет тест, пока тест сам не поставит заглушку."""
    def forbidden(*args, **kwargs):
        raise AssertionError("тест не должен ходить в сеть или на сервер")

    monkeypatch.setattr(lf, "external_ip", forbidden)
    monkeypatch.setattr(lf, "copy_to_server", forbidden)
    monkeypatch.setattr(lf, "run_remote", forbidden)


# --- сайт: цепочки ---

def test_site_resolved_chain_in_one_search(tmp_path):
    """miss, miss, hit в одном поиске: решённая цепочка, названия из llm-rank."""
    search = sid("a")
    rows, _ = build(tmp_path,
                    site=[site_search(search, tid(1)),
                          site_verdict("miss", T0 + 10, search_id=search, chain_pos=0, video_id=vid(1)),
                          site_verdict("miss", T0 + 20, search_id=search, chain_pos=1, video_id=vid(2)),
                          site_verdict("hit", T0 + 30, search_id=search, chain_pos=2, video_id=vid(3))],
                    traces=[trace(1, "llm-extract", "депеш мод наслаждайся тишиной"),
                            rank_trace(1, text=RANK_INPUT)])
    assert len(rows) == 1
    assert list(rows[0]) == list(lf.ROW_KEYS)
    assert rows[0] == {
        "source": "site", "date": DAY, "lang": "ru", "intent": "this_track",
        "query": "депеш мод наслаждайся тишиной", "has_text": True,
        "rejected": [{"title": "Policy of Truth", "video_id": vid(1)},
                     {"title": "Waiting for the Night (Remix)", "video_id": vid(2)}],
        "accepted": {"title": "Enjoy the Silence", "video_id": vid(3)},
        "kind": "same_search", "steps": 2, "trace_id": tid(1)[:8]}


def test_site_resolved_chain_when_every_step_is_a_new_search(tmp_path):
    """Уточнение после «Не то» заводит новый поиск с другим search_id, цепочка та же.

    Так работает текущий фронт: chain_pos растёт, а search_id у каждого шага свой."""
    a, b, c = sid("a"), sid("b"), sid("c")
    rows, _ = build(tmp_path,
                    site=[site_search(a, tid(1)), site_search(b, tid(2)), site_search(c, tid(3)),
                          site_verdict("miss", T0 + 10, search_id=a, chain_pos=0, video_id=vid(1)),
                          site_verdict("miss", T0 + 25, search_id=b, chain_pos=1, video_id=vid(2)),
                          site_verdict("hit", T0 + 40, search_id=c, chain_pos=2, video_id=vid(3))],
                    traces=[trace(1, "llm-extract", "депеш мод наслаждайся тишиной"),
                            rank_trace(1, text=RANK_INPUT)])
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "same_search" and row["steps"] == 2
    assert [item["video_id"] for item in row["rejected"]] == [vid(1), vid(2)]
    assert row["accepted"]["video_id"] == vid(3)
    assert row["query"] == "депеш мод наслаждайся тишиной"
    assert row["trace_id"] == tid(1)[:8]        # запрос и след ведёт первый поиск цепочки


def test_site_chain_survives_a_lost_event(tmp_path):
    """Между miss(0) и hit(2) потерялось событие: цепочка не должна рваться."""
    search = sid("a")
    rows, _ = build(tmp_path, site=[
        site_verdict("miss", T0 + 10, search_id=search, chain_pos=0, video_id=vid(1)),
        site_verdict("hit", T0 + 30, search_id=search, chain_pos=2, video_id=vid(3))])
    assert len(rows) == 1
    assert rows[0]["kind"] == "same_search" and rows[0]["steps"] == 1
    assert rows[0]["accepted"]["video_id"] == vid(3)


def test_site_next_query_within_30_minutes(tmp_path):
    """После miss человек запустил новый поиск и нажал «То» на chain_pos 0: next_query."""
    a, b = sid("a"), sid("b")
    rows, _ = build(tmp_path,
                    site=[site_search(a, tid(1)),
                          site_verdict("miss", T0 + 10, search_id=a, chain_pos=0, video_id=vid(1)),
                          site_search(b, tid(2), ts=T0 + 10 * MINUTE),
                          site_verdict("hit", T0 + 10 * MINUTE + 5, search_id=b,
                                       chain_pos=0, video_id=vid(9))],
                    traces=[trace(1, "llm-extract", "песня из фильма про машину времени"),
                            trace(2, "llm-extract", "гибралтар клип")])
    assert len(rows) == 2
    first = one(rows, trace_id=tid(1)[:8])
    assert first["kind"] == "next_query" and first["steps"] == 1
    assert first["query"] == "песня из фильма про машину времени"
    assert first["rejected"] == [{"title": "", "video_id": vid(1)}]
    assert first["accepted"] == {"title": "", "video_id": vid(9)}
    second = one(rows, trace_id=tid(2)[:8])     # новый поиск остаётся своей парой запрос → ответ
    assert second["kind"] == "same_search" and second["rejected"] == []
    assert second["query"] == "гибралтар клип"
    assert second["accepted"]["video_id"] == vid(9)


def test_site_next_query_needs_30_minutes_and_the_same_session(tmp_path):
    """Позже 30 минут или из другой вкладки «То» цепочку не решает."""
    a, b = sid("a"), sid("b")
    late = site_verdict("hit", T0 + 31 * MINUTE, search_id=b, chain_pos=0, video_id=vid(8))
    other_tab = site_verdict("hit", T0 + 10 * MINUTE, search_id=sid("c"),
                             chain_pos=0, video_id=vid(9))
    other_tab["session_key"] = "SK-другая-вкладка"
    rows, _ = build(tmp_path, site=[
        site_verdict("miss", T0, search_id=a, chain_pos=0, video_id=vid(1)), late, other_tab])
    unresolved = one(rows, kind="unresolved")
    assert unresolved["accepted"] is None and unresolved["steps"] == 1
    assert {row["accepted"]["video_id"] for row in rows if row["kind"] == "same_search"} == {vid(8), vid(9)}


def test_site_next_query_links_only_the_nearest_unresolved_chain(tmp_path):
    """Две нерешённые цепочки подряд: «То» нового запроса решает только последнюю."""
    a, b, c = sid("a"), sid("b"), sid("c")
    rows, _ = build(tmp_path, site=[
        site_search(a, tid(1)),
        site_verdict("miss", T0, search_id=a, chain_pos=0, video_id=vid(1)),
        site_search(b, tid(2), ts=T0 + 5 * MINUTE),
        site_verdict("miss", T0 + 5 * MINUTE + 1, search_id=b, chain_pos=0, video_id=vid(4)),
        site_search(c, tid(3), ts=T0 + 6 * MINUTE),
        site_verdict("hit", T0 + 6 * MINUTE + 1, search_id=c, chain_pos=0, video_id=vid(9))],
        traces=[trace(1, "llm-extract", "первый запрос"), trace(2, "llm-extract", "второй запрос")])
    assert len(rows) == 3
    assert one(rows, query="первый запрос")["kind"] == "unresolved"
    linked = one(rows, query="второй запрос")
    assert linked["kind"] == "next_query" and linked["accepted"]["video_id"] == vid(9)


def test_site_linked_chain_is_not_relinked_by_a_later_hit(tmp_path):
    """После miss было два «То» в новых поисках: цепочку решает первое, второе остаётся своей парой."""
    a, b, c = sid("a"), sid("b"), sid("c")
    rows, _ = build(tmp_path, site=[
        site_verdict("miss", T0, search_id=a, chain_pos=0, video_id=vid(1)),
        site_verdict("hit", T0 + 5 * MINUTE, search_id=b, chain_pos=0, video_id=vid(8)),
        site_verdict("hit", T0 + 10 * MINUTE, search_id=c, chain_pos=0, video_id=vid(9))])
    assert len(rows) == 3
    linked = one(rows, kind="next_query")
    assert linked["accepted"]["video_id"] == vid(8)
    assert sorted(row["accepted"]["video_id"] for row in rows if row["kind"] == "same_search") == [vid(8), vid(9)]


def test_site_fresh_search_with_misses_opens_a_new_chain(tmp_path):
    """После misses новый поиск начался снова с «Не то»: это другая цепочка, а не продолжение."""
    a, b = sid("a"), sid("b")
    rows, _ = build(tmp_path, site=[
        site_verdict("miss", T0, search_id=a, chain_pos=0, video_id=vid(1)),
        site_verdict("miss", T0 + 5 * MINUTE, search_id=b, chain_pos=0, video_id=vid(4)),
        site_verdict("miss", T0 + 6 * MINUTE, search_id=b, chain_pos=1, video_id=vid(5))])
    assert sorted((row["steps"], [item["video_id"] for item in row["rejected"]]) for row in rows) == [
        (1, [vid(1)]), (2, [vid(4), vid(5)])]
    assert all(row["kind"] == "unresolved" for row in rows)


def test_site_unresolved_chain(tmp_path):
    """Цепочка без «То» попадает в датасет с accepted null: что не нашли."""
    a, b = sid("a"), sid("b")
    rows, _ = build(tmp_path,
                    site=[site_search(a, tid(1)),
                          site_verdict("miss", T0 + 10, search_id=a, chain_pos=0, video_id=vid(1)),
                          site_verdict("miss", T0 + 20, search_id=b, chain_pos=1, video_id=vid(2)),
                          site_verdict("miss", T0 + 30, search_id=b, chain_pos=2, video_id=vid(3))],
                    traces=[trace(1, "llm-extract", "песня которую не нашли"),
                            rank_trace(1, text=RANK_INPUT)])
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "unresolved" and row["accepted"] is None and row["steps"] == 3
    assert row["rejected"] == [{"title": "Policy of Truth", "video_id": vid(1)},
                               {"title": "Waiting for the Night (Remix)", "video_id": vid(2)},
                               {"title": "Enjoy the Silence", "video_id": vid(3)}]
    assert row["query"] == "песня которую не нашли"


def test_site_sessions_do_not_mix(tmp_path):
    """Одновременные цепочки в двух вкладках не склеиваются."""
    a = sid("a")
    rows, _ = build(tmp_path, site=[
        site_verdict("miss", T0, search_id=a, chain_pos=0, video_id=vid(1)),
        site_verdict("miss", T0 + 1, search_id=a, chain_pos=0, video_id=vid(4), session_key="SK-вкладка-2"),
        site_verdict("hit", T0 + 2, search_id=a, chain_pos=1, video_id=vid(2)),
        site_verdict("hit", T0 + 3, search_id=a, chain_pos=1, video_id=vid(5), session_key="SK-вкладка-2")])
    assert len(rows) == 2
    assert sorted(row["accepted"]["video_id"] for row in rows) == [vid(2), vid(5)]
    assert all(row["steps"] == 1 for row in rows)


# --- сайт: сессия и трейсы ---

def test_site_rows_without_session_key_follow_the_visit(tmp_path):
    """Браузер с «не отслеживать» шлёт реакции без session_key: цепочка склеивается по визиту.

    У серверного близнеца search_done session_key тоже пустой; текст запроса
    находится через search_id."""
    search, following = sid("a"), sid("b")
    raw_dir = tmp_path / "raw"
    write_raw(raw_dir,
              site=[site_search(search, tid(1)), site_search(following, tid(2)),
                    site_verdict("miss", T0 + 10, search_id=search, chain_pos=0,
                                 video_id=vid(1), session_key=None),
                    site_verdict("hit", T0 + 20, search_id=following, chain_pos=1,
                                 video_id=vid(2), session_key=None)],
              traces=[trace(1, "llm-extract", "депеш мод")])
    stats = Counter()
    rows = lf.build_dataset(lf.load_raw(raw_dir), stats)
    assert len(rows) == 1 and stats == Counter()      # поиски разные: склеил только общий визит
    assert rows[0]["kind"] == "same_search" and rows[0]["steps"] == 1
    assert rows[0]["query"] == "депеш мод"


def test_site_verdict_without_any_session_groups_by_search(tmp_path):
    """Нет ни session_key, ни визита: остаётся search_id самой реакции."""
    search = sid("a")

    def bare(kind, ts, chain_pos, video_id):
        return {"session_key": None, "ts": ts, "event": f"verdict_{kind}", "search_id": None,
                "session_id": None,
                "props": {"chain_pos": chain_pos, "video_id": video_id, "search_id": search}}

    rows, _ = build(tmp_path, site=[bare("miss", T0 + 10, 0, vid(1)), bare("hit", T0 + 20, 1, vid(2))])
    assert len(rows) == 1 and rows[0]["kind"] == "same_search"


def test_site_verdict_without_time_or_session_is_dropped():
    stats = Counter()
    rows = lf.build_dataset({"site": [
        {"session_key": None, "ts": "вчера", "event": "verdict_miss", "props": {}},
        {"session_key": IDENT["session_key"], "ts": None, "event": "verdict_hit", "props": {}},
        {"session_key": None, "ts": T0, "event": "verdict_miss", "props": {}},
        "мусор",
    ], "traces": [], "bot_queries": [], "bot_feedback": []}, stats)
    assert rows == []
    assert stats["site_verdict_no_session_or_time"] == 3


def test_site_trace_id_may_be_truncated_in_site_db(tmp_path):
    """В базе сайта trace_id обрезан до восьми знаков: текст ищется по префиксу."""
    search = sid("a")
    rows, _ = build(tmp_path,
                    site=[site_search(search, tid(1)[:8]),
                          site_verdict("hit", T0 + 10, search_id=search, chain_pos=0, video_id=vid(3))],
                    traces=[trace(1, "llm-extract", "личный текст"), rank_trace(1, text=RANK_INPUT)])
    assert rows[0]["query"] == "личный текст"
    assert rows[0]["trace_id"] == tid(1)[:8]
    assert rows[0]["accepted"]["title"] == "Enjoy the Silence"


def test_site_without_trace_keeps_the_row_without_text(tmp_path):
    """Трейса нет в ClickHouse или его не было у поиска: строка остаётся, has_text false."""
    a, b = sid("a"), sid("b")
    rows, _ = build(tmp_path, site=[
        site_search(a, tid(1)),                              # трейс не сохранился
        site_verdict("hit", T0 + 10, search_id=a, chain_pos=0, video_id=vid(3)),
        site_search(b),                                      # кеш-хит: trace_id пустой
        site_verdict("hit", T0 + 20, search_id=b, chain_pos=0, video_id=vid(4))])
    lost, cached = rows
    assert lost["query"] is None and lost["has_text"] is False and lost["trace_id"] == tid(1)[:8]
    assert cached["query"] is None and cached["has_text"] is False and cached["trace_id"] is None
    assert lost["lang"] == "ru"


def test_site_text_falls_back_to_root_search_span(tmp_path):
    """Кеш вердикта извлечения пропускает llm-extract: остаётся корневой span search."""
    search = sid("a")
    rows, _ = build(tmp_path,
                    site=[site_search(search, tid(1)),
                          site_verdict("hit", T0 + 10, search_id=search, chain_pos=0, video_id=vid(3))],
                    traces=[trace(1, "search", "текст из корня трейса")])
    assert rows[0]["query"] == "текст из корня трейса" and rows[0]["has_text"] is True


def test_site_lang_and_intent_come_from_search_rows(tmp_path):
    search = sid("a")
    rows, _ = build(tmp_path, site=[
        site_verdict("hit", T0 + 10, search_id=search, chain_pos=0, video_id=vid(3), intent=None),
        site_search(search, tid(1), intent="mood", lang="en")])
    assert rows[0]["lang"] == "en" and rows[0]["intent"] == "mood"


# --- бот ---

NOT_IT = "песня как Nights in White Satin\nНе то: Procol Harum; Dear Mr. Fantasy"


def test_bot_miss_then_hit_in_one_query(tmp_path):
    """miss и hit в одном поиске: отвергнутое в rejected, попавшее в accepted."""
    rows, _ = build(tmp_path, queries=[bot_query(1, "музыка для бега", ts=T0)], feedback=[
        bot_feedback(T0 + 10, 1, vid(101), "Лучший номер 1", "miss", 0),
        bot_feedback(T0 + 20, 1, vid(102), "Second Wind", "hit", 2)])
    assert len(rows) == 1
    assert list(rows[0]) == list(lf.ROW_KEYS)
    assert rows[0] == {
        "source": "bot", "date": DAY, "lang": None, "intent": "mood",
        "query": "музыка для бега", "has_text": True,
        "rejected": [{"title": "Лучший номер 1", "video_id": vid(101)}],
        "accepted": {"title": "Second Wind", "video_id": vid(102)},
        "kind": "same_search", "steps": 1, "trace_id": None}


def test_bot_hit_on_first_candidate_is_a_pair(tmp_path):
    """«То» без «Не то»: пара запрос → ответ с пустым rejected."""
    rows, _ = build(tmp_path, queries=[bot_query(1, "кайф", ts=T0)],
                    feedback=[bot_feedback(T0 + 10, 1, vid(101), None, "hit", 0)])
    assert rows[0]["kind"] == "same_search" and rows[0]["steps"] == 0 and rows[0]["rejected"] == []
    assert rows[0]["accepted"] == {"title": "Лучший номер 1", "video_id": vid(101)}   # нет title: взят best_title


def test_bot_next_query_through_not_it_description(tmp_path):
    """После двух miss бот перезапускает поиск с «Не то:», «То» жмут уже в нём."""
    rows, _ = build(tmp_path, queries=[
        bot_query(1, "песня как Nights in White Satin", ts=T0, intent="similar"),
        bot_query(2, NOT_IT, ts=T0 + 60, intent="similar")], feedback=[
        bot_feedback(T0 + 10, 1, vid(101), "A Whiter Shade of Pale", "miss", 0),
        bot_feedback(T0 + 20, 1, vid(102), "Grand Hotel", "miss", 1),
        bot_feedback(T0 + 90, 2, vid(103), "Nights in White Satin", "hit", 0)])
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "next_query" and row["steps"] == 2
    assert row["query"] == "песня как Nights in White Satin"       # без хвоста «Не то:»
    assert [item["title"] for item in row["rejected"]] == ["A Whiter Shade of Pale", "Grand Hotel"]
    assert row["accepted"] == {"title": "Nights in White Satin", "video_id": vid(103)}


def test_bot_restart_alone_in_raw_uses_description(tmp_path):
    """Исходного поиска нет в окне выгрузки: оригинал берётся из самого описания."""
    rows, _ = build(tmp_path, queries=[bot_query(7, NOT_IT, ts=T0)],
                    feedback=[bot_feedback(T0 + 10, 7, vid(103), "Nights", "hit", 0)])
    assert rows[0]["kind"] == "same_search"
    assert rows[0]["query"] == "песня как Nights in White Satin"


def test_bot_fresh_query_closes_the_chain(tmp_path):
    """Поиск без «Не то:» не продолжает чужую цепочку: прежняя остаётся нерешённой."""
    rows, _ = build(tmp_path, queries=[bot_query(1, "первый", ts=T0), bot_query(2, "второй", ts=T0 + 60)],
                    feedback=[bot_feedback(T0 + 10, 1, vid(101), "A", "miss", 0),
                              bot_feedback(T0 + 70, 2, vid(102), "B", "hit", 0)])
    assert len(rows) == 2
    first = one(rows, query="первый")
    assert first["kind"] == "unresolved" and first["accepted"] is None
    assert one(rows, query="второй")["kind"] == "same_search"


def test_bot_chain_through_several_restarts(tmp_path):
    """«То» нажато не в следующем поиске, а через перезапуск: цепочка одна."""
    rows, _ = build(tmp_path, queries=[
        bot_query(1, "оригинал", ts=T0), bot_query(2, NOT_IT, ts=T0 + 60),
        bot_query(3, NOT_IT + "; Grand Hotel", ts=T0 + 120)], feedback=[
        bot_feedback(T0 + 10, 1, vid(101), "A", "miss", 0),
        bot_feedback(T0 + 20, 1, vid(102), "B", "miss", 1),
        bot_feedback(T0 + 70, 2, vid(103), "C", "miss", 0),
        bot_feedback(T0 + 80, 2, vid(104), "D", "miss", 1),
        bot_feedback(T0 + 130, 3, vid(105), "E", "hit", 0)])
    assert len(rows) == 1
    assert rows[0]["kind"] == "next_query" and rows[0]["steps"] == 4
    assert rows[0]["query"] == "оригинал"
    assert [item["title"] for item in rows[0]["rejected"]] == ["A", "B", "C", "D"]


def test_bot_unresolved_chain(tmp_path):
    rows, _ = build(tmp_path, queries=[bot_query(1, "оригинал", ts=T0), bot_query(2, NOT_IT, ts=T0 + 60)],
                    feedback=[bot_feedback(T0 + 10, 1, vid(101), "A", "miss", 0),
                              bot_feedback(T0 + 20, 1, vid(102), "B", "miss", 1),
                              bot_feedback(T0 + 70, 2, vid(103), "C", "miss", 0)])
    assert len(rows) == 1
    assert rows[0]["kind"] == "unresolved" and rows[0]["steps"] == 3 and rows[0]["accepted"] is None


def test_bot_chains_never_cross_users(tmp_path):
    """Перезапуск одного пользователя не подхватывает чужой поиск, даже с «Не то:» и «То»."""
    rows, _ = build(tmp_path, queries=[
        bot_query(1, "мой", ts=T0),
        bot_query(2, NOT_IT, ts=T0 + 60, user=555000111)], feedback=[
        bot_feedback(T0 + 10, 1, vid(101), "A", "miss", 0),
        bot_feedback(T0 + 20, 1, vid(102), "B", "miss", 1),
        bot_feedback(T0 + 70, 2, vid(103), "C", "hit", 0)])
    assert len(rows) == 2
    mine = one(rows, query="мой")
    assert mine["kind"] == "unresolved" and mine["accepted"] is None and mine["steps"] == 2
    theirs = one(rows, query="песня как Nights in White Satin")     # оригинал из чужого описания
    assert theirs["kind"] == "same_search" and theirs["accepted"]["video_id"] == vid(103)


def test_bot_query_without_feedback_is_not_a_chain(tmp_path):
    rows, _ = build(tmp_path, queries=[bot_query(1, "без реакций", ts=T0), bot_query(2, "с реакцией", ts=T0 + 60)],
                    feedback=[bot_feedback(T0 + 70, 2, vid(102), "B", "hit", 0)])
    assert [row["query"] for row in rows] == ["с реакцией"]


def test_bot_broken_rows_are_counted_not_chained():
    """Реакция без вердикта или времени и поиск без пользователя в цепочки не попадают."""
    stats = Counter()
    rows = lf.build_dataset({
        "site": [], "traces": [],
        "bot_queries": [bot_query(1, "нормальный", ts=T0), bot_query(2, "без пользователя", ts=T0, user=None),
                        {"id": 3, "created_at": "сегодня", "user_id": 1, "description": "без времени"}],
        "bot_feedback": [bot_feedback(T0 + 10, 1, vid(101), "A", "hit", 0),
                         bot_feedback(T0 + 20, 1, vid(102), "B", "maybe", 1),
                         {"query_id": 1, "feedback": "miss", "video_id": vid(103)},
                         bot_feedback(T0 + 30, 99, vid(104), "D", "miss", 0)]}, stats)
    assert len(rows) == 1 and rows[0]["kind"] == "same_search"
    assert stats["bot_feedback_broken"] == 2
    assert stats["bot_feedback_without_query"] == 1
    assert stats["bot_query_broken"] == 2


@pytest.mark.parametrize("description, expected", [
    (NOT_IT, "песня как Nights in White Satin"),
    ("ORIGINAL_QUERY: песня из фильма\n\nREFINEMENT: без слов\n\n"
     "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте приоритет за REFINEMENT)\nНе то: A; B",
     "песня из фильма\n\nREFINEMENT: без слов\n\n"
     "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте приоритет за REFINEMENT)"),
    ("  Мой запрос \n", "Мой запрос"),
    ("не то: со строчной это текст человека", "не то: со строчной это текст человека"),
    ("", None),
    (None, None),
    (123, None),
])
def test_bot_original_query(description, expected):
    assert lf.bot_original_query(description) == expected


def test_bot_is_restart():
    assert lf.bot_is_restart(NOT_IT) is True
    assert lf.bot_is_restart("песня\n  Не то: A") is True        # строка с отступом
    assert lf.bot_is_restart("хочу трек Не то: ли") is False     # не в начале строки
    assert lf.bot_is_restart("обычный запрос") is False
    assert lf.bot_is_restart(None) is False


def test_rows_are_sorted_by_time_across_sources(tmp_path):
    rows, _ = build(tmp_path,
                    site=[site_verdict("hit", T0 + 3600, search_id=sid("a"), chain_pos=0, video_id=vid(3))],
                    queries=[bot_query(1, "раньше", ts=T0 - 600)],
                    feedback=[bot_feedback(T0 + 60, 1, vid(101), "A", "hit", 0)])
    assert [row["source"] for row in rows] == ["bot", "site"]
    assert [(row["date"], row["query"]) for row in rows] == [
        (datetime.fromtimestamp(T0 + 60, timezone.utc).date().isoformat(), "раньше"),
        (datetime.fromtimestamp(T0 + 3600, timezone.utc).date().isoformat(), None)]


# --- приватность и лог ---

def test_identifiers_never_reach_dataset_log_or_stdout(tmp_path, capsys):
    """session_key, uid, ip_hash, user_id, chat_id, correlation_id не встречаются в выходах build."""
    search = "abcdef01" * 4
    site = [
        {**site_search(search, tid(1)), "uid": IDENT["uid"], "ip_hash": IDENT["ip_hash"],
         "event_uid": "EVT-8a7b6c5d4e", "bot_reason": "ua:headless"},
        {**site_verdict("miss", T0 + 10, search_id=search, chain_pos=0, video_id=vid(1)),
         "uid": IDENT["uid"], "ip_hash": IDENT["ip_hash"]},
        site_verdict("hit", T0 + 20, search_id=search, chain_pos=1, video_id=vid(2)),
        site_verdict("miss", T0 + 60, search_id=sid("b"), chain_pos=0, video_id=vid(4)),
    ]
    queries = [
        {**bot_query(1, "запрос бота", ts=T0), "correlation_id": IDENT["correlation_id"],
         "chat_id": IDENT["chat_id"]},
        {**bot_query(2, "запрос без «То»", ts=T0 + 500), "correlation_id": IDENT["correlation_id"]},
    ]
    feedback = [bot_feedback(T0 + 10, 1, vid(101), "Название", "hit", 0),
                bot_feedback(T0 + 510, 2, vid(102), "Ещё", "miss", 0)]
    rows, log = build(tmp_path, site=site, queries=queries, feedback=feedback,
                      traces=[trace(1, "llm-extract", "текст запроса сайта")])
    stdout = capsys.readouterr().out
    assert len(rows) == 4
    for row in rows:
        assert list(row) == list(lf.ROW_KEYS)       # никаких лишних ключей из сырых строк
    raw_text = "".join((tmp_path / "raw" / name).read_text(encoding="utf-8")
                       for name in (lf.RAW_SITE, lf.RAW_QUERIES))
    outputs = {"датасет": "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
               "лог": log, "stdout": stdout}
    needles = dict(IDENT, search_id=search)
    for name, value in needles.items():
        assert str(value) in raw_text, f"{name} нет в сырых данных: проверка была бы пустой"
        variants = {str(value)} | ({str(abs(value))} if isinstance(value, int) else set())
        for where, text in outputs.items():
            for variant in variants:
                assert variant not in text, f"{name} попал в {where}"


def _mixed(tmp_path):
    """Смесь для сводки: 5 строк.

    Сайт: решённая в одном поиске; next_query (miss, через 10 минут «То» нового
    поиска); «То» нового поиска отдельной парой. Бот: решённая и нерешённая."""
    a, b, c = sid("a"), sid("b"), sid("c")
    return build(tmp_path,
                 site=[site_search(a, tid(1)),
                       site_verdict("miss", T0 + 10, search_id=a, chain_pos=0, video_id=vid(1)),
                       site_verdict("hit", T0 + 20, search_id=a, chain_pos=1, video_id=vid(2)),
                       site_verdict("miss", T0 + 60, search_id=b, chain_pos=0, video_id=vid(4)),
                       site_search(c, tid(3), ts=T0 + 600),
                       site_verdict("hit", T0 + 610, search_id=c, chain_pos=0, video_id=vid(9))],
                 traces=[trace(1, "llm-extract", "депеш мод"), rank_trace(1, text=RANK_INPUT),
                         trace(3, "llm-extract", "новый запрос")],
                 queries=[bot_query(1, "музыка для бега", ts=T0 + 1000),
                          bot_query(2, "не нашли", ts=T0 + 2000)],
                 feedback=[bot_feedback(T0 + 1010, 1, vid(101), "Run Track", "miss", 0),
                           bot_feedback(T0 + 1020, 1, vid(102), "Second Wind", "hit", 1),
                           bot_feedback(T0 + 2010, 2, vid(103), "Мимо", "miss", 0)])


def _table_rows(part):
    return [line for line in part.splitlines() if line.startswith("| 20")]


def _cells(line):
    """Шесть ячеек строки таблицы лога."""
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    assert len(cells) == 6, line
    return cells


def test_log_summary_matches_rows(tmp_path, capsys):
    """Числа сводки равны числу строк датасета, в таблицах столько же строк."""
    rows, log = _mixed(tmp_path)
    assert len(rows) == 5

    def summary_line(prefix):
        found = re.findall(rf"^{re.escape(prefix)}(.*)$", log, re.M)
        assert len(found) == 1, prefix
        return found[0]

    def count(**wanted):
        return sum(all(row[key] == value for key, value in wanted.items()) for row in rows)

    resolved = len(rows) - count(accepted=None)
    with_text = count(has_text=True)
    assert summary_line("- Цепочек: ") == str(len(rows))
    assert summary_line("- По источникам: ") == f"сайт {count(source='site')}, бот {count(source='bot')}"
    assert summary_line("- По типам: ") == ", ".join(f"{kind} {count(kind=kind)}" for kind in lf.KINDS)
    assert summary_line("- Решённых: ") == f"{resolved}, нерешённых: {len(rows) - resolved}"
    assert summary_line("- С текстом запроса: ") == f"{with_text}, без текста: {len(rows) - with_text}"
    intents = sorted(Counter(row["intent"] or "" for row in rows).items(), key=lambda kv: (-kv[1], kv[0]))
    assert summary_line("- По интентам: ") == ", ".join(f"{name or '(без интента)'} {n}" for name, n in intents)
    assert (resolved, with_text) == (4, 4)                      # см. _mixed

    head, unresolved_part = log.split("## Нерешённые цепочки")
    resolved_part = head.split("## Решённые цепочки")[1]
    assert len(_table_rows(resolved_part)) == resolved
    assert len(_table_rows(unresolved_part)) == len(rows) - resolved
    assert f"## Решённые цепочки ({resolved})" in log
    assert f"## Нерешённые цепочки ({len(rows) - resolved})" in log
    assert {_cells(line)[-1] for line in _table_rows(resolved_part)} == {"same_search", "next_query"}
    assert {_cells(line)[-1] for line in _table_rows(unresolved_part)} == {"unresolved"}
    assert Counter(_cells(line)[0] for line in _table_rows(resolved_part)) == Counter(
        row["date"] for row in rows if row["accepted"] is not None)
    assert Counter(_cells(line)[0] for line in _table_rows(unresolved_part)) == Counter(
        row["date"] for row in rows if row["accepted"] is None)
    stdout = capsys.readouterr().out
    assert f"Цепочек: {len(rows)}" in stdout                  # stdout говорит то же, что и сводка
    assert stdout.index("Цепочек:") < stdout.index("По источникам") < stdout.index("Решённых")


def test_log_cells_are_single_line_without_long_dashes(tmp_path):
    """Ячейки: одной строкой, без «|» и длинных тире, запрос до 80 знаков, отвергнутые до трёх."""
    query = "Песня | из фильма — с очень длинным\n\nназванием " + "я" * 200
    rank_input = "\n".join(
        f"{i}. video_id={vid(i + 1)} | Название {i + 1} — с чертой | канал | dur=1s" for i in range(5))
    rows, log = build(tmp_path,
                      site=[site_search(sid("a"), tid(1))] + [
                          site_verdict("miss", T0 + i, search_id=sid("a"), chain_pos=i, video_id=vid(i + 1))
                          for i in range(5)],
                      traces=[trace(1, "llm-extract", query), rank_trace(1, text=rank_input)])
    assert rows[0]["query"] == query                           # датасет хранит текст как есть
    assert rows[0]["rejected"][0]["title"] == "Название 1 — с чертой"
    assert "—" not in log and "―" not in log
    table = _table_rows(log)
    assert len(table) == 1
    cells = _cells(table[0])
    assert cells[-1] == "unresolved"
    assert cells[2] == lf._cell(query, 80)
    assert len(cells[2]) == 80 and "\n" not in cells[2] and "|" not in cells[2] and "—" not in cells[2]
    assert cells[3].count("; ") == 2 and cells[3].endswith(" и ещё 2") and "—" not in cells[3]
    assert cells[4] == "нет"


def test_log_marks_accepted_from_another_query(tmp_path):
    """В next_query принятое пришло не из запроса строки: ячейка говорит об этом."""
    _, log = _mixed(tmp_path)
    marked = [line for line in _table_rows(log) if _cells(line)[-1] == "next_query"]
    assert len(marked) == 1 and "(по новому запросу)" in _cells(marked[0])[4]
    rows, log = build(tmp_path, queries=[bot_query(1, "песня", ts=T0), bot_query(2, NOT_IT, ts=T0 + 60)],
                      feedback=[bot_feedback(T0 + 10, 1, vid(101), "A", "miss", 0),
                                bot_feedback(T0 + 11, 1, vid(102), "B", "miss", 1),
                                bot_feedback(T0 + 70, 2, vid(103), "C", "hit", 0)])
    marked = [line for line in _table_rows(log) if _cells(line)[-1] == "next_query"]
    assert len(rows) == 1 and len(marked) == 1 and "(после перезапуска)" in _cells(marked[0])[4]


def test_log_without_rows_still_has_summary(tmp_path):
    rows, log = build(tmp_path)
    assert rows == [] and "- Цепочек: 0" in log
    assert "## Решённые цепочки (0)" in log and "## Нерешённые цепочки (0)" in log


def test_build_refuses_without_raw_and_warns_about_missing(tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert lf.main(["build", "--raw", str(tmp_path / "none"), "--out", str(out_dir)]) == 1
    assert "нет ни одного сырого файла" in capsys.readouterr().err
    assert not out_dir.exists()
    raw_dir = tmp_path / "raw"
    write_raw(raw_dir, site=[site_verdict("hit", T0, search_id=sid("a"), chain_pos=0, video_id=vid(3))])
    for name in (lf.RAW_TRACES, lf.RAW_FEEDBACK):
        (raw_dir / name).unlink()
    assert lf.main(["build", "--raw", str(raw_dir), "--out", str(out_dir)]) == 0
    err = capsys.readouterr().err
    assert lf.RAW_TRACES in err and lf.RAW_FEEDBACK in err and lf.RAW_SITE not in err


def test_build_reports_broken_json(tmp_path):
    raw_dir = tmp_path / "raw"
    write_raw(raw_dir)
    (raw_dir / lf.RAW_SITE).write_text("{не json", encoding="utf-8")
    assert lf.main(["build", "--raw", str(raw_dir), "--out", str(tmp_path / "out")]) == 1

# --- dump: гейт и команды по образцу (ssh подменён) ---

@pytest.mark.parametrize("address", ["203.0.113.7", "2001:db8::1", ""])
def test_vpn_gate_stops_with_code_2_on_foreign_address(tmp_path, capsys, monkeypatch, address):
    """Чужой адрес или адрес не узнали: «нужен VPN», код 2, до серверов дело не дошло."""
    monkeypatch.setattr(lf, "external_ip", lambda: address)
    out_dir = tmp_path / "raw"
    assert lf.main(["dump", "--out", str(out_dir)]) == 2 == lf.EXIT_NO_VPN
    assert "нужен VPN" in capsys.readouterr().err
    assert not out_dir.exists()


def test_vpn_gate_has_no_bypass():
    """Обхода гейта нет: неизвестный флаг это ошибка аргументов."""
    for argv in (["dump", "--skip-vpn"], ["dump", "--no-vpn"], ["dump", "--expect-ip", "203.0.113.7"]):
        with pytest.raises(SystemExit) as stopped:
            lf.main(argv)
        assert stopped.value.code == lf.EXIT_USAGE


def test_vpn_gate_passes_for_owner_address(tmp_path, monkeypatch):
    monkeypatch.setattr(lf, "external_ip", lambda: lf.VPN_IP)
    seen = []
    empty = {"queries": [], "feedback": []}
    monkeypatch.setattr(lf, "fetch_site_events", lambda since: seen.append(("site", since)) or [])
    monkeypatch.setattr(lf, "fetch_traces", lambda ids: seen.append(("traces", ids)) or [])
    monkeypatch.setattr(lf, "fetch_bot", lambda since: seen.append(("bot", since)) or dict(empty))
    out_dir = tmp_path / "raw"
    assert lf.main(["dump", "--out", str(out_dir), "--since-days", "7"]) == 0
    assert [name for name, _ in seen] == ["site", "traces", "bot"]
    assert seen[1][1] == []                                    # без trace_id в ClickHouse не идут
    assert time.time() - 8 * 86400 < seen[0][1] < time.time() - 6 * 86400
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(
        [lf.RAW_SITE, lf.RAW_TRACES, lf.RAW_QUERIES, lf.RAW_FEEDBACK])


def test_dump_reports_a_failed_step_and_keeps_earlier_files(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lf, "external_ip", lambda: lf.VPN_IP)
    monkeypatch.setattr(lf, "fetch_site_events", lambda since: [])
    monkeypatch.setattr(lf, "fetch_traces", lambda ids: [])
    monkeypatch.setattr(lf, "fetch_bot", _raising(lf.DumpError("ssh host: код 126: permission denied")))
    out_dir = tmp_path / "raw"
    assert lf.main(["dump", "--out", str(out_dir)]) == lf.EXIT_ERROR
    err = capsys.readouterr().err
    assert "выгрузка остановлена" in err and "код 126" in err and "готово" not in err
    assert not (out_dir / lf.RAW_QUERIES).exists()


def _raising(exc):
    def raise_it(*args, **kwargs):
        raise exc
    return raise_it


def test_external_ip_runs_the_curl_sample(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(argv=argv, kwargs=kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout=b" 203.0.113.9 \n", stderr=b"")

    monkeypatch.setattr(lf.subprocess, "run", fake_run)
    assert REAL["external_ip"]() == "203.0.113.9"
    assert seen["argv"] == ["curl", "-s", "--max-time", "8", lf.IP_CHECK_URL]
    assert seen["kwargs"]["timeout"] == lf.IP_CHECK_TIMEOUT
    for failure in (OSError("no curl"), subprocess.TimeoutExpired("curl", lf.IP_CHECK_TIMEOUT)):
        monkeypatch.setattr(lf.subprocess, "run", _raising(failure))
        assert REAL["external_ip"]() == ""


def test_run_process_on_a_local_command():
    python = [sys.executable, "-I", "-c"]
    assert lf.run_process(python + ["print('ok')"], "тест") == "ok\n"
    with pytest.raises(lf.DumpError) as caught:
        lf.run_process(python + ["import sys; sys.stderr.write('denied'); sys.exit(3)"], "тест")
    assert "код 3" in str(caught.value) and "denied" in str(caught.value)
    with pytest.raises(lf.DumpError, match="нет программы"):
        lf.run_process(["no-such-program-xyz"], "тест")
    with pytest.raises(lf.DumpError, match="нет ответа 1 с"):
        lf.run_process(python + ["import time; time.sleep(30)"], "тест", timeout=1)


def test_run_process_closes_stdin_for_the_child():
    """ssh без закрытого stdin съедает ввод терминала: ребёнок не должен его увидеть."""
    read_end, write_end = os.pipe()
    os.write(write_end, "терминальный ввод".encode("utf-8"))
    try:
        saved = os.dup(0)
    except OSError:
        os.close(read_end)
        os.close(write_end)
        pytest.skip("stdin процесса закрыт: подменять нечего")
    try:
        os.dup2(read_end, 0)
        output = lf.run_process(
            [sys.executable, "-I", "-c", "import sys; print(repr(sys.stdin.read()))"], "тест")
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        os.close(read_end)
        os.close(write_end)
    assert output == "''\n"


def test_ssh_and_scp_follow_the_sample(monkeypatch):
    seen = []
    monkeypatch.setattr(lf, "run_process", lambda argv, what: seen.append(argv) or "")
    sample = f"docker exec -i {lf.SITE_CONTAINER} python3 - < {lf.SITE_REMOTE}"
    REAL["copy_to_server"](lf.SITE_HOST, Path(lf.SITE_REMOTE), lf.SITE_REMOTE)
    REAL["run_remote"](lf.SITE_HOST, sample)
    assert seen[0] == ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                       lf.SITE_REMOTE, f"{lf.SITE_HOST}:{lf.SITE_REMOTE}"]
    assert seen[1] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", lf.SITE_HOST, sample]


def test_dump_orchestration_with_stubbed_ssh(tmp_path, monkeypatch, capsys):
    """Порядок scp → ssh, команды для контейнеров, IN затем LIKE по префиксу, четыре сырых файла."""
    search = "abcdef01" * 4
    site = [site_search(search, tid(11)),
            site_verdict("miss", T0 + 10, search_id=search, chain_pos=0, video_id=vid(1), session_key=None),
            site_search(sid("b"), tid(12)[:8]),          # в базе сайта trace_id обрезан
            site_search(sid("c"), tid(13))]              # трейс не сохранился
    query_rows = [bot_query(1, "музыка для бега, кириллица", ts=T0)]
    feedback_rows = [bot_feedback(T0 + 10, 1, vid(101), "Название", "hit", 0)]
    clickhouse = [trace(11, "llm-extract", "текст полный"),
                  {"trace_id": tid(12), "name": "search", "input": json.dumps("текст по префиксу"),
                   "output": None}]
    uploaded, calls, sqls = {}, [], []

    def fake_copy(host, local_path, remote_path):
        uploaded[remote_path] = Path(local_path).read_text(encoding="utf-8")
        if remote_path == lf.TRACES_REMOTE:
            sqls.append(uploaded[remote_path])
        calls.append(("scp", host, remote_path))

    def clickhouse_reply(sql):
        lines = []
        for statement in sql.split("FORMAT JSONEachRow;"):
            exact = re.findall(r"trace_id IN \(([^)]*)\)", statement)
            likes = re.findall(r"trace_id LIKE '([0-9a-f]+)%'", statement)
            for row in clickhouse:
                if (exact and f"'{row['trace_id']}'" in exact[0]) or any(
                        row["trace_id"].startswith(prefix) for prefix in likes):
                    lines.append(json.dumps(row))
        return "".join(line + "\n" for line in lines)

    def fake_ssh(host, command):
        calls.append(("ssh", host, command))
        for remote_path, reply in ((lf.SITE_REMOTE, json.dumps(site)),
                                   (lf.BOT_REMOTE, json.dumps({"queries": query_rows, "feedback": feedback_rows})),
                                   (lf.TRACES_REMOTE, None)):
            if command.endswith("< " + remote_path):
                return clickhouse_reply(uploaded[remote_path]) if reply is None else reply
        raise AssertionError("неизвестная команда: " + command)

    monkeypatch.setattr(lf, "external_ip", lambda: lf.VPN_IP)
    monkeypatch.setattr(lf, "copy_to_server", fake_copy)
    monkeypatch.setattr(lf, "run_remote", fake_ssh)
    out_dir = tmp_path / "raw"
    assert lf.main(["dump", "--out", str(out_dir), "--since-days", "30"]) == 0

    def remote_of(call):
        kind, _, third = call
        return third if kind == "scp" else third.rsplit("< ", 1)[1]

    assert [(call[0], remote_of(call)) for call in calls] == [
        ("scp", lf.SITE_REMOTE), ("ssh", lf.SITE_REMOTE),        # сайт
        ("scp", lf.TRACES_REMOTE), ("ssh", lf.TRACES_REMOTE),    # трейсы: точный IN
        ("scp", lf.TRACES_REMOTE), ("ssh", lf.TRACES_REMOTE),    # трейсы: LIKE по префиксу
        ("scp", lf.BOT_REMOTE), ("ssh", lf.BOT_REMOTE)]          # бот
    commands = [command for kind, _, command in calls if kind == "ssh"]
    assert commands[0] == f"docker exec -i {lf.SITE_CONTAINER} python3 - < {lf.SITE_REMOTE}"
    assert commands[-1] == f"docker exec -i {lf.BOT_CONTAINER} python3 - < {lf.BOT_REMOTE}"
    assert all(command == f"docker exec -i {lf.TRACES_CONTAINER} clickhouse-client "
                 f"--multiquery < {lf.TRACES_REMOTE}" for command in commands[1:3])

    site_script, bot_script = uploaded[lf.SITE_REMOTE], uploaded[lf.BOT_REMOTE]
    for script, db in ((site_script, lf.SITE_DB), (bot_script, lf.BOT_DB)):
        assert f"DB_PATH = {db!r}" in script
        assert "sqlite3.connect(\"file:\" + DB_PATH + \"?mode=ro\", uri=True)" in script
        assert script.endswith("sys.stdout.flush()\nos._exit(0)\n")      # обязательные приёмы
        assert "SINCE = " in script and not re.search(r"\b(INSERT|UPDATE|DELETE|CREATE)\b", script)
    assert f"trace_id IN ('{tid(11)}'" in sqls[0] and " LIKE " not in sqls[0]     # первый проход: точный IN
    assert f"trace_id LIKE '{tid(12)[:8]}%'" in sqls[1]                           # второй: префикс
    assert f"trace_id LIKE '{tid(13)[:8]}%'" in sqls[1] and "trace_id IN (" not in sqls[1]

    # содержимое сырых файлов
    assert json.loads((out_dir / lf.RAW_SITE).read_text(encoding="utf-8")) == site
    assert json.loads((out_dir / lf.RAW_QUERIES).read_text(encoding="utf-8")) == query_rows
    assert json.loads((out_dir / lf.RAW_FEEDBACK).read_text(encoding="utf-8")) == feedback_rows
    traces = [json.loads(line) for line in (out_dir / lf.RAW_TRACES).read_text(encoding="utf-8").splitlines()]
    assert [row["name"] for row in traces] == ["llm-extract", "search"]
    assert traces[1]["input"] == json.dumps("текст по префиксу")

    out = capsys.readouterr().out
    assert "сайт: событий 4 (search_done 3, verdict_miss 1, verdict_hit 0), с trace_id 3" in out
    assert "трейсы: trace_id 3, партий 1, событий 2 (llm-extract 1, llm-rank 0, search 1)" in out
    assert "не найдено 1 из 3" in out
    assert "бот: запросов 1, реакций 1" in out and "готово" in out
    for name, value in IDENT.items():                      # ход работы: счётчики, без идентификаторов
        assert str(value) not in out, name


# --- dump: SQL для ClickHouse как текст и партиями ---

def test_sql_literals_and_traces_queries():
    assert lf._sql_literal("a'b") == "'a\\'b'"
    assert lf._sql_literal("x\\y") == "'x\\\\y'"
    assert lf.traces_sql_in([tid(1), tid(2)]) == (
        "SELECT trace_id, name, input, output FROM default.events_full\n"
        "WHERE name IN ('llm-extract', 'llm-rank', 'search') "
        f"AND trace_id IN ('{tid(1)}', '{tid(2)}')\nFORMAT JSONEachRow;\n")
    assert lf.traces_sql_like(["abcd1234", "0000ffff"]) == (
        "SELECT trace_id, name, input, output FROM default.events_full\n"
        "WHERE name IN ('llm-extract', 'llm-rank', 'search') "
        "AND (trace_id LIKE 'abcd1234%' OR trace_id LIKE '0000ffff%')\nFORMAT JSONEachRow;\n")


def test_valid_trace_ids_keeps_hex_unique_in_order():
    assert lf.valid_trace_ids([tid(1), " " + tid(2) + " ", tid(1), "short", "z" * 32, "", None, 42,
                               "abc-def", "ABCDEF01" * 4]) == [tid(1), tid(2), "ABCDEF01" * 4]


def test_fetch_traces_batches_by_200_then_prefix_for_the_rest(monkeypatch, capsys):
    ids = [tid(n) for n in range(1, 451)]
    seen = []

    def fake(sql):
        seen.append(sql)
        rows = []
        for statement in sql.split("FORMAT JSONEachRow;"):
            exact = re.search(r"trace_id IN \(([^)]*)\)", statement)
            values = (re.findall(r"'([0-9a-f]+)'", exact.group(1)) if exact
                      else re.findall(r"trace_id LIKE '([0-9a-f]+)%'", statement))
            for value in values:
                if not value.startswith(tid(7)[:8]):            # этого трейса в ClickHouse нет
                    rows.append({"trace_id": value.ljust(32, "0"), "name": "llm-extract",
                                 "input": '"x"', "output": None})
        return rows

    monkeypatch.setattr(lf, "_run_traces_sql", fake)
    rows = lf.fetch_traces(ids + ids[:5] + ["мусор"])
    assert len(rows) == 449
    assert len(seen) == 2                                   # проход IN, затем LIKE только для недостающего
    statements = [part for part in seen[0].split("FORMAT JSONEachRow;") if "SELECT" in part]
    assert [len(re.findall(r"'[0-9a-f]{32}'", part.split("name IN")[1])) for part in statements] == [
        200, 200, 50]                                        # длинный IN режется партиями по 200
    assert "trace_id LIKE '00000007%'" in seen[1] and "trace_id IN (" not in seen[1]
    out = capsys.readouterr().out
    assert "trace_id 450, партий 3, событий 449" in out and "не найдено 1 из 450" in out
    assert "пропущено неподходящих id 1" in out


def test_fetch_traces_skips_clickhouse_without_ids(monkeypatch):
    monkeypatch.setattr(lf, "_run_traces_sql", _raising(AssertionError("ClickHouse не нужен")))
    assert lf.fetch_traces([]) == [] and lf.fetch_traces(["", None, "мусор"]) == []


def test_parse_traces_output_keeps_needed_columns_and_skips_broken_lines():
    text = "\n".join([
        json.dumps({"trace_id": tid(1), "name": "llm-rank", "input": None, "output": "x",
                    "start_time": "2026-11-01", "project_id": "p", "environment": "production"}),
        "мусор",
        json.dumps(["не объект"]),
        "",
        json.dumps({"trace_id": tid(2), "name": "search", "input": "текст", "output": None}),
    ])
    assert lf.parse_traces_output(text) == [
        {"trace_id": tid(1), "name": "llm-rank", "input": None, "output": "x"},
        {"trace_id": tid(2), "name": "search", "input": "текст", "output": None}]


def test_parse_json_output_survives_a_banner_on_stdout():
    assert lf.parse_json_output("Welcome to the server\n[1, 2]\n", "тест") == [1, 2]
    assert lf.parse_json_output('{"a": 1}', "тест") == {"a": 1}
    with pytest.raises(lf.DumpError, match="не JSON"):
        lf.parse_json_output("ничего похожего", "тест")


# --- скрипты для контейнеров: исполняются локально на настоящих схемах ---

def _run_as_in_container(script):
    """`python3 - < файл` локальным интерпретатором: тот же запуск, что в контейнере."""
    proc = subprocess.run([sys.executable, "-I", "-"], input=script.encode("utf-8"),
                          capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return proc.stdout.decode("utf-8")


def _assert_container_techniques(script, db):
    assert f"DB_PATH = {db!r}" in script
    assert 'sqlite3.connect("file:" + DB_PATH + "?mode=ro", uri=True)' in script
    assert script.endswith("sys.stdout.flush()\nos._exit(0)\n")     # без flush вывод теряется
    assert not re.search(r"\b(INSERT|UPDATE|DELETE|CREATE|DROP|VACUUM|ATTACH)\b", script)


def test_site_container_script_on_the_real_schema(tmp_path):
    from web import analytics as web_analytics      # настоящая схема web_events

    db = tmp_path / "web-events.db"
    con = sqlite3.connect(db)
    con.executescript(web_analytics._SCHEMA_BASE)
    for name, decl in web_analytics._NEW_COLUMNS:
        con.execute(f"ALTER TABLE web_events ADD COLUMN {name} {decl}")
    con.executescript(web_analytics._SCHEMA_V2)
    columns = ("ts, session_id, ip_hash, event, props, uid, session_key, session_start_ts, "
               "search_id, event_uid, src, is_bot, bot_reason, ts_recv")    # порядок insert_events

    def add(ts, event, props, *, session_key=None, search_id=None, src="client"):
        con.execute(f"INSERT INTO web_events ({columns}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, "visit-1", "ip-day-hash", event, props, "cookie-uid", session_key,
                     None, search_id, "event-uid", src, 0, None, ts))

    search = sid("a")
    twin = {"status": "ok", "took_ms": 900, "cache_hit": False, "q_len": 12, "intent": "mood",
            "q_lang": "ru", "q_norm": "нормализованный запрос", "search_id": search,
            "cache_key": "k" * 64, "trace_id": tid(1)}
    add(T0 + 5, "search_done", json.dumps(twin), search_id=search, src="server")   # серверный близнец
    add(T0 + 10, "verdict_miss", json.dumps({"chain_pos": 0, "video_id": vid(1), "search_id": search,
                                              "time_to_verdict_ms": 5}),
        session_key="tab-key", search_id=search)
    add(T0 + 15, "page_view", json.dumps({"path": "/"}), session_key="tab-key")    # не выгружается
    add(T0 - 1, "search_done", json.dumps(twin), search_id=search, src="server")   # старше окна
    add(T0 + 20, "verdict_hit", None, session_key="tab-key", search_id=search)     # props пустые
    add(T0 + 25, "verdict_miss", "не json", session_key="tab-key")                 # props битые
    con.commit()
    con.close()

    script = lf.container_script(lf.SITE_EXPORT, db=str(db), since=T0)
    _assert_container_techniques(script, str(db))
    out = _run_as_in_container(script)
    assert out.isascii()                                    # кодировка stdout контейнера неизвестна
    rows = json.loads(out)
    assert [row["event"] for row in rows] == [
        "search_done", "verdict_miss", "verdict_hit", "verdict_miss"]
    assert all(set(row) == {"session_key", "ts", "event", "search_id", "session_id", "props"}
               for row in rows)
    assert rows[0] == {"session_key": None, "ts": T0 + 5, "event": "search_done",
                       "search_id": search, "session_id": "visit-1",
                       "props": {"status": "ok", "took_ms": 900, "intent": "mood", "q_lang": "ru",
                                 "trace_id": tid(1)}}     # только нужные поля, без q_norm и cache_key
    assert rows[1]["session_key"] == "tab-key" and rows[1]["props"]["chain_pos"] == 0
    assert rows[2]["props"] == {} and rows[3]["props"] == {}
    db.chmod(0o444)
    assert json.loads(_run_as_in_container(script)) == rows  # записи в базу не нужно


def test_bot_container_script_on_the_real_schema(tmp_path):
    from services.store import SCHEMA            # настоящая схема queries и feedback

    db = tmp_path / "music-search.db"
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)

    def add_query(n, ts, description):
        con.execute(
            "INSERT INTO queries (created_at, user_id, correlation_id, description, intent, signals_json, "
            "queries_json, candidates_json, best_video_id, best_title, best_score, confidence, match_score, "
            "auto_download, ambiguous, outcome, latency_ms, chat_type, llm_model) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts, IDENT["user_id"], IDENT["correlation_id"], description, "mood", None, None, None,
             vid(100 + n), "Лучший", 0.9, "high", 0.8, 1, 0, "ok", 1500, "private", "model"))

    def add_feedback(ts, query_id, video_id, title, verdict, rank):
        con.execute(
            "INSERT INTO feedback (created_at, query_id, user_id, video_id, title, feedback, shown_rank) "
            "VALUES (?,?,?,?,?,?,?)", (ts, query_id, IDENT["user_id"], video_id, title, verdict, rank))

    add_query(1, T0 + 10, "музыка для бега")
    add_query(2, T0 - 100, "старый поиск")               # старше окна
    add_query(3, T0 + 20, "без реакций")
    add_feedback(T0 + 11, 1, vid(101), "Лучший", "miss", 0)
    add_feedback(T0 + 12, 1, vid(107), "Второй", "hit", 3)
    add_feedback(T0 - 90, 2, vid(102), "Старый", "hit", 0)        # поиск старше окна
    add_feedback(T0 + 13, 999, vid(108), "Висячая", "hit", 0)     # без своего поиска
    con.commit()
    con.close()

    script = lf.container_script(lf.BOT_EXPORT, db=str(db), since=T0)
    _assert_container_techniques(script, str(db))
    data = json.loads(_run_as_in_container(script))
    assert data["queries"] == [{
        "id": 1, "created_at": T0 + 10, "user_id": IDENT["user_id"], "intent": "mood",
        "description": "музыка для бега", "best_video_id": vid(101), "best_title": "Лучший",
        "confidence": "high", "outcome": "ok", "chat_type": "private"}, {
        "id": 3, "created_at": T0 + 20, "user_id": IDENT["user_id"], "intent": "mood",
        "description": "без реакций", "best_video_id": vid(103), "best_title": "Лучший",
        "confidence": "high", "outcome": "ok", "chat_type": "private"}]
    assert data["feedback"] == [{
        "created_at": T0 + 11, "query_id": 1, "video_id": vid(101), "title": "Лучший",
        "feedback": "miss", "shown_rank": 0}, {
        "created_at": T0 + 12, "query_id": 1, "video_id": vid(107), "title": "Второй",
        "feedback": "hit", "shown_rank": 3}]


# --- полезная нагрузка трейсов: JSON-код, обрезы, escape-последовательности ---

def test_trace_payload_survives_truncation_and_escapes():
    rows = [
        # обрывок JSON-строки: кириллица escape-последовательностями, закрывающей кавычки нет
        {"trace_id": tid(1), "name": "llm-extract",
         "input": '"\\u041e\\u043f\\u0438\\u0441\\u0430\\u043d\\u0438\\u0435: \\u043f\\u0435\\u0441\\u043d\\u044f \\u043f\\u0440\\u043e',
         "output": None},
        {"trace_id": tid(1), "name": "llm-rank",
         "input": ('"Кандидаты:\\n0. video_id=' + vid(1)
                   + ' | Песня про \\u043c\\u043e\\u0440\\u0435 | канал | dur=1s\\n1. video_id=' + vid(2)),
         "output": ('{"ranked": [{"video_id": "' + vid(3)
                    + '", "title": "Название из output", "score": 0.9}, {"video_id": "' + vid(4) + '", "sco')},
        {"trace_id": tid(2), "name": "llm-extract", "input": "сырой текст без JSON-кавычек", "output": None},
        {"trace_id": tid(3), "name": "llm-extract", "input": None, "output": None},
        {"trace_id": tid(4), "name": "search", "input": {"query": "объект"}, "output": None},
        {"trace_id": tid(5), "name": "llm-extract", "input": '"   "', "output": None},
        "мусор",
    ]
    index = lf.TraceIndex(rows)
    assert index.query(tid(1)) == "Описание: песня про"
    assert index.title(vid(1)) == "Песня про море"        # из обрезанного input ранжирования
    assert index.title(vid(3)) == "Название из output"    # из обрезанного output
    assert index.title(vid(4)) == ""                      # title обрезан до закрывающей кавычки
    assert index.title(vid(2)) == ""                      # строка кандидата обрезана до названия
    assert index.query(tid(2)) == "сырой текст без JSON-кавычек"
    assert index.query(tid(4)) == "объект"
    assert index.query(tid(3)) is None and index.query(tid(5)) is None
    assert index.query(tid(6)) is None
    assert index.title(None) == "" and index.title("нет-такого") == ""


def test_rank_titles_when_json_is_encoded_twice():
    inner = json.dumps({"ranked": [{"video_id": vid(1), "title": "Из двойного кодирования", "score": 1}]})
    assert lf._rank_titles(json.dumps(inner), None) == [(vid(1), "Из двойного кодирования")]
    assert lf._rank_titles({"ranked": [{"video_id": vid(2), "score": 1}]}, None) == [(vid(2), "")]
    assert lf._rank_titles(None, None) == []


@pytest.mark.parametrize("raw, expected", [
    ('"текст"', "текст"),
    ('"\\u0442\\u0435\\u043a\\u0441\\u0442"', "текст"),
    ('"обрыв', "обрыв"),
    ('{"a": 1}', {"a": 1}),
    ('{"a": "обрыв', '{"a": "обрыв'),
    ("без кавычек", "без кавычек"),
    ("", ""),
    (None, None),
])
def test_decode_clickhouse_string(raw, expected):
    assert lf._decode(raw) == expected


# --- аргументы и расположение файлов ---

def test_usage_error_has_its_own_exit_code():
    """Код 2 занят гейтом VPN: ошибка аргументов уходит с 64."""
    for argv in ([], ["no-such-command"], ["dump", "--since-days", "-1"], ["dump", "--since-days", "x"]):
        with pytest.raises(SystemExit) as stopped:
            lf.main(argv)
        assert stopped.value.code == lf.EXIT_USAGE == 64


def test_raw_directory_is_ignored_by_git():
    """В сырых файлах идентификаторы посетителей: каталог должен быть в .gitignore."""
    gitignore = (lf.REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "acceptance/live-feedback/raw/" in gitignore
    assert lf.DEFAULT_RAW == lf.REPO / "acceptance" / "live-feedback" / "raw"
    assert lf.DEFAULT_OUT == lf.DEFAULT_RAW.parent


def test_run_remote_retries_connection_failures_only(monkeypatch):
    """Код 255 (рукопожатие ssh замерзло) повторяется с паузой; сбой самой
    удалённой команды не повторяется: живой прогон 28.11.2026 упал на
    «Connection timed out during banner exchange» после первого же раза."""
    monkeypatch.setattr(lf, "run_remote", REAL["run_remote"])
    calls, sleeps = [], []
    seq = [255, 255, 0]

    def fake_run(argv, what, timeout=None):
        calls.append(what)
        code = seq[len(calls) - 1]
        if code == 0:
            return "ok"
        raise lf.DumpError(f"{what}: код 255: Connection timed out during banner exchange")

    monkeypatch.setattr(lf, "run_process", fake_run)
    monkeypatch.setattr(lf.time, "sleep", lambda s: sleeps.append(s))
    assert lf.run_remote("host-a", "true") == "ok"
    assert len(calls) == 3 and sleeps == [10, 20]

    calls.clear(); sleeps.clear()

    def failing(argv, what, timeout=None):
        raise lf.DumpError(f"{what}: код 1: SQL error")

    monkeypatch.setattr(lf, "run_process", failing)
    with pytest.raises(lf.DumpError):
        lf.run_remote("host-a", "false")
    assert sleeps == []
