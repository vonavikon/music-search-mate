"""Реакции «То / Не то», привязанные к поиску (волна 35, web/feedback.py).

Уровни проверки (без сети, движок замокан, аналитика в tmp):
1. серверный близнец поиска несёт ключ кеша (когда ответ лежит в кеше) и
   id трейса поиска (когда движок работал);
2. реакция своей сессии: строка web_feedback, search_id у клиентского
   события, метрика; «Не то» удаляет запись кеша, «То» её не трогает; поиск
   без записи кеша ничего не сбрасывает; повторный клик меняет вердикт, дубля
   нет; пустой тип поиска нового клика не затирает прежний;
3. чужой search_id и мусор тихо отбрасываются, без 500; старый формат
   события (без номера поиска) принимается как раньше;
4. оценка в Langfuse: ровно один вызов на привязанную реакцию с трейсом,
   ни одного без трейса; упавший вызов не виден клиенту;
5. таблица появляется и на старой базе событий (миграция).
"""
import json
import os
import sqlite3
import time
import types
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import analytics as web_analytics
from web.feedback import parse

VID = "abc12345678"          # 11 символов [A-Za-z0-9_-]
OTHER_VID = "zzzzzzzzzzz"


def _cand(vid=VID):
    return Candidate(vid, "Artist - Track", "Artist - Topic", 240, 1000, 0.9,
                     source="youtube")


def _out(vid=VID, intent="this_track"):
    return SearchOut(intent=intent, signals={}, queries=["q"], assoc=[],
                     candidates=[_cand(vid)], best_index=0, confidence="high")


@pytest.fixture
def engine(monkeypatch):
    state = {"calls": 0, "out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"] += 1
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


ENV = {
    "BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "", "LASTFM_API_KEY": "",
    "WEB_CLEANUP_INTERVAL_SEC": "0",
    "WEB_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_EVENTS_BATCHES_PER_HOUR": "100000",
    "WEB_EVENTS_IP_HOURLY": "100000",
    "WEB_EVENTS_SUBNET_HOURLY": "100000",
}


@pytest.fixture
def client(monkeypatch):
    """Приложение с запущенным жизненным циклом (хранилища живут в app.state)
    и сессия с известной кукой msm_sid."""
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    with TestClient(web_app.create_app()) as c:
        sid = uuid.uuid4().hex
        c.cookies.set("msm_sid", sid)
        yield c, sid


def _q() -> str:
    """Уникальный запрос: кеш поиска живёт в файле и переживает тесты."""
    return "song " + uuid.uuid4().hex[:10]


def _rows(query: str, params=()) -> list:
    """Чтение web-events.db вторым соединением (WAL: коммиты приложения видны)."""
    con = sqlite3.connect(Path(os.environ["WEB_DATA_DIR"]) / "web-events.db")
    try:
        return con.execute(query, params).fetchall()
    finally:
        con.close()


def _search(c, q=None, **params) -> dict:
    r = c.get("/api/search", params={"q": q or _q(), **params})
    assert r.status_code == 200, r.text
    return r.json()


def _verdict(c, kind: str, **props):
    return c.post("/api/events", json=[{"event": kind, "props": props}])


@pytest.fixture
def seen_metrics(monkeypatch):
    seen = {"feedback": [], "invalidated": []}
    monkeypatch.setattr(web_app.metrics, "observe_feedback",
                        lambda v, i: seen["feedback"].append((v, i)))
    monkeypatch.setattr(web_app.metrics, "observe_cache_invalidation",
                        lambda cache, reason: seen["invalidated"].append((cache, reason)))
    return seen


@pytest.fixture
def scores(monkeypatch):
    """Подмена оценки Langfuse с ожиданием потока."""
    box = types.SimpleNamespace(calls=[])
    monkeypatch.setattr(web_app, "score_feedback", lambda *a: box.calls.append(a))

    def wait(timeout=3.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.05)
        return list(box.calls)   # хвост: лишние вызовы тоже должны успеть
    box.wait = wait
    return box


# ---------- 1. близнец поиска ----------

def test_search_twin_carries_cache_key_and_trace(monkeypatch, engine, client):
    c, sid = client
    q = _q()
    live = _search(c, q)
    assert live["status"] == "ok" and live["search_id"]
    twin = json.loads(_rows(
        "SELECT props FROM web_events WHERE event='search_done' AND src='server'")[0][0])
    assert twin["search_id"] == live["search_id"] and twin["cache_hit"] is False
    assert len(twin["cache_key"]) == 64 and len(twin["trace_id"]) == 32

    again = _search(c, q)
    assert again.get("cache") is True and again["search_id"] != live["search_id"]
    twin2 = json.loads(_rows(
        "SELECT props FROM web_events WHERE event='search_done' AND src='server' "
        "AND search_id=?", (again["search_id"],))[0][0])
    assert twin2["cache_hit"] is True
    assert twin2["cache_key"] == twin["cache_key"]
    assert twin2["trace_id"] is None          # движок не работал, трейса нет
    assert engine["calls"] == 1


def test_feedback_language_is_the_language_of_the_search(monkeypatch, engine, client):
    """Язык реакции — язык поиска, а не адреса /api/events (его фронт не
    шлёт, там умолчание ru)."""
    c, sid = client
    res = _search(c, q="english " + uuid.uuid4().hex[:6], lang="en")
    r = _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID)
    assert r.status_code == 200
    assert _rows("SELECT lang FROM web_feedback") == [("en",)]


def test_search_without_cache_entry_has_no_cache_key(monkeypatch, engine, client):
    """Поиск с контекстом в кеш не пишется: у близнеца нет ключа."""
    c, sid = client
    res = _search(c, context="previous query")
    twin = json.loads(_rows(
        "SELECT props FROM web_events WHERE event='search_done' AND src='server'")[0][0])
    assert twin["cache_key"] is None and len(twin["trace_id"]) == 32
    assert res["status"] == "ok"


# ---------- 2. реакция своей сессии ----------

def test_miss_removes_cached_answer(monkeypatch, engine, seen_metrics, scores, client):
    """«Не то» на ответ из кеша: реакция записана, запись кеша удалена,
    следующий такой же поиск снова идёт через движок."""
    c, sid = client
    q = _q()
    first = _search(c, q)
    hit = _search(c, q)
    assert hit.get("cache") is True

    r = _verdict(c, "verdict_miss", search_id=hit["search_id"], video_id=VID,
                 intent="this_track", chain_pos=0)
    assert r.status_code == 200 and r.json() == {"accepted": 1}

    assert _rows("SELECT search_id, session_id, video_id, verdict, intent, "
                 "chain_pos, lang FROM web_feedback") == [
        (hit["search_id"], sid, VID, "miss", "this_track", 0, "ru")]
    assert _rows("SELECT search_id FROM web_events WHERE event='verdict_miss' "
                 "AND src='client'") == [(hit["search_id"],)]
    assert seen_metrics["feedback"] == [("miss", "this_track")]
    assert seen_metrics["invalidated"] == [("search", "feedback")]

    after = _search(c, q)
    assert after.get("cache") is not True and engine["calls"] == 2


def test_hit_keeps_cached_answer(monkeypatch, engine, seen_metrics, client):
    c, sid = client
    q = _q()
    _search(c, q)
    hit = _search(c, q)
    r = _verdict(c, "verdict_hit", search_id=hit["search_id"], video_id=VID,
                 intent="this_track", chain_pos=0)
    assert r.status_code == 200
    assert _rows("SELECT verdict FROM web_feedback") == [("hit",)]
    assert seen_metrics["feedback"] == [("hit", "this_track")]
    assert seen_metrics["invalidated"] == []
    assert _search(c, q).get("cache") is True and engine["calls"] == 1


def test_miss_on_live_search_touches_no_cache(monkeypatch, engine, seen_metrics, client):
    """Поиск без записи в кеше: реакция записана, сбрасывать нечего."""
    c, sid = client
    res = _search(c, context="previous query")
    _verdict(c, "verdict_miss", search_id=res["search_id"], video_id=VID)
    assert _rows("SELECT verdict FROM web_feedback") == [("miss",)]
    assert seen_metrics["invalidated"] == []


def test_second_click_updates_verdict_without_duplicate(monkeypatch, engine, client):
    """Тот же поиск и трек: одна строка, вердикт последний; пустой тип
    поиска нового клика не затирает прежний."""
    c, sid = client
    res = _search(c)
    _verdict(c, "verdict_miss", search_id=res["search_id"], video_id=VID,
             intent="this_track", chain_pos=1)
    _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID,
             chain_pos=2)
    assert _rows("SELECT verdict, chain_pos, intent FROM web_feedback") == [
        ("hit", 2, "this_track")]


def test_feedback_counts_by_intent(monkeypatch, engine, client):
    c, sid = client
    res = _search(c)
    _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID, intent="this_track")
    _verdict(c, "verdict_miss", search_id=res["search_id"], video_id=OTHER_VID)
    assert _rows("SELECT verdict, intent, COUNT(*) FROM web_feedback "
                 "GROUP BY verdict, intent") == [("hit", "this_track", 1), ("miss", None, 1)]


# ---------- 3. чужой поиск и мусор ----------

def test_other_session_search_id_is_rejected(monkeypatch, engine, seen_metrics, client):
    """Реакция за чужой поиск не записывается и кеш не трогает; само событие
    в аналитику попадает, но без номера поиска."""
    c, sid_a = client
    q = _q()
    _search(c, q)
    hit = _search(c, q)

    sid_b = uuid.uuid4().hex
    c.cookies.set("msm_sid", sid_b)
    r = _verdict(c, "verdict_miss", search_id=hit["search_id"], video_id=VID)
    assert r.status_code == 200 and r.json() == {"accepted": 1}
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]
    assert _rows("SELECT search_id FROM web_events WHERE event='verdict_miss' "
                 "AND src='client' AND session_id=?", (sid_b,)) == [(None,)]
    assert seen_metrics["feedback"] == [] and seen_metrics["invalidated"] == []

    c.cookies.set("msm_sid", sid_a)
    assert _search(c, q).get("cache") is True


def test_unknown_search_id_is_rejected(monkeypatch, engine, client):
    c, sid = client
    _verdict(c, "verdict_hit", search_id=uuid.uuid4().hex, video_id=VID)
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]


@pytest.mark.parametrize("props", [
    {},                                                       # пусто
    {"video_id": VID},                                        # нет поиска
    {"search_id": "abc", "video_id": VID},                    # не hex
    {"search_id": "F" * 32, "video_id": VID},                 # заглавные
    {"search_id": "0" * 31, "video_id": VID},                 # короче
    {"search_id": "0" * 32, "video_id": "short"},             # id не той длины
    {"search_id": "0" * 32, "video_id": "abc'defghij"},       # посторонний знак
    {"search_id": "0" * 32, "video_id": 12345678901},         # число
    {"search_id": 123, "video_id": VID},
    {"search_id": "0" * 32, "video_id": VID, "chain_pos": True},
    {"search_id": "0" * 32, "video_id": VID, "chain_pos": -1},
    {"search_id": "0" * 32, "video_id": VID, "chain_pos": 100},
    {"search_id": "0" * 32, "video_id": VID, "chain_pos": "1"},
    {"search_id": "0' OR 1=1 --", "video_id": VID},
    {"search_id": "0" * 32, "video_id": VID, "intent": "x'; DROP TABLE web_feedback; --"},
    {"search_id": "0" * 32, "video_id": VID, "intent": "<script>alert(1)</script>"},
    {"search_id": "0" * 32, "video_id": VID, "intent": "A" * 5000},
    {"search_id": "0" * 32, "video_id": VID, "junk": "я" * 5000},   # >8192 байт
    {"search_id": ["0" * 32], "video_id": {"id": VID}},
])
def test_garbage_feedback_is_dropped_silently(monkeypatch, engine, seen_metrics, props, client):
    c, sid = client
    # база аналитики открывается лениво: сначала обычное событие, чтобы
    # читать из неё можно было и в тех случаях, когда реакция отброшена целиком
    assert c.post("/api/events", json=[{"event": "click", "props": {}}]).status_code == 200
    r = _verdict(c, "verdict_miss", **props)
    assert r.status_code == 200
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]
    assert seen_metrics["invalidated"] == []
    # таблица на месте после строк с SQL-вставками
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]


def test_verdict_fields_with_bad_types_are_ignored_not_fatal(monkeypatch, engine, client):
    """Верный поиск и трек, неверный тип у необязательных полей: реакция
    принята, неверные поля не записаны."""
    c, sid = client
    res = _search(c)
    _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID,
             intent="Not An Intent!", chain_pos="2")
    assert _rows("SELECT verdict, intent, chain_pos FROM web_feedback") == [
        ("hit", None, None)]


def test_old_format_events_still_accepted(monkeypatch, engine, client):
    """Событие реакции без номера поиска: как раньше, в счётчики аналитики."""
    c, sid = client
    r = c.post("/api/events", json=[
        {"event": "verdict_hit", "props": {"chain_pos": 0, "time_to_verdict_ms": 1200}},
        {"event": "click", "props": {"zone": "card"}}])
    assert r.status_code == 200 and r.json() == {"accepted": 2}
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]
    assert _rows("SELECT COUNT(*) FROM web_events WHERE event='verdict_hit'") == [(1,)]


def test_parse_contract():
    assert parse("verdict_hit", {"search_id": "a" * 32, "video_id": VID}) == {
        "search_id": "a" * 32, "video_id": VID, "verdict": "hit",
        "intent": None, "chain_pos": None}
    assert parse("click", {"search_id": "a" * 32, "video_id": VID}) is None
    assert parse("verdict_miss", None) is None
    assert parse("verdict_miss", "строка") is None


# ---------- 4. оценка в Langfuse ----------

def test_score_once_for_bound_verdict_with_trace(monkeypatch, engine, scores, client):
    c, sid = client
    res = _search(c)
    _verdict(c, "verdict_miss", search_id=res["search_id"], video_id=VID,
             intent="this_track", chain_pos=3)
    calls = scores.wait()
    assert len(calls) == 1
    trace_id, hit, rank, vid = calls[0]
    assert len(trace_id) == 32 and hit is False and rank == 3 and vid == VID


def test_score_skipped_without_trace(monkeypatch, engine, scores, client):
    """Кеш-хит: трейса нет, оценки нет; реакция при этом записана."""
    c, sid = client
    q = _q()
    _search(c, q)
    hit = _search(c, q)
    _verdict(c, "verdict_hit", search_id=hit["search_id"], video_id=VID, chain_pos=0)
    assert scores.wait() == []
    assert _rows("SELECT verdict, trace_id FROM web_feedback") == [("hit", None)]


def test_score_skipped_for_other_session(monkeypatch, engine, scores, client):
    c, _ = client
    res = _search(c)
    c.cookies.set("msm_sid", uuid.uuid4().hex)   # другой посетитель
    _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID)
    assert scores.wait() == []


def test_failing_score_is_invisible_to_client(monkeypatch, engine, client):
    def boom(*a):
        raise RuntimeError("langfuse down")
    monkeypatch.setattr(web_app, "score_feedback", boom)
    c, sid = client
    res = _search(c)
    r = _verdict(c, "verdict_hit", search_id=res["search_id"], video_id=VID)
    assert r.status_code == 200
    assert _rows("SELECT verdict FROM web_feedback") == [("hit",)]
    time.sleep(0.3)
    assert _rows("SELECT verdict FROM web_feedback") == [("hit",)]


# ---------- 5. миграция старой базы ----------

async def test_old_events_db_gets_feedback_table(tmp_path):
    db_path = tmp_path / "old-web-events.db"
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE web_events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, "
            "session_id TEXT NOT NULL, ip_hash TEXT NOT NULL, "
            "event TEXT NOT NULL, props TEXT)")
        con.execute(
            "INSERT INTO web_events (ts, session_id, ip_hash, event, props) "
            "VALUES (1700000000, 'oldsid', 'h', 'resolve', '{}')")
        con.commit()
    finally:
        con.close()

    db = web_analytics.WebEventsDB(db_path, salt="s")
    await db.record_feedback(ts=time.time(), search_id="a" * 32, session_id="s",
                             video_id=VID, verdict="hit", intent="this_track",
                             chain_pos=0, lang="ru", trace_id="b" * 32)
    # повтор: строка одна, вердикт обновлён, прежний intent сохранён
    await db.record_feedback(ts=time.time(), search_id="a" * 32, session_id="s",
                             video_id=VID, verdict="miss")
    twin = await db.search_twin("a" * 32)
    assert twin is None                       # близнеца с таким id нет
    assert await db.feedback_counts(0) == {("miss", "this_track"): 1}
    await db.aclose()

    con = sqlite3.connect(db_path)
    try:
        assert con.execute("SELECT COUNT(*) FROM web_events WHERE session_id='oldsid'").fetchone() == (1,)
        assert con.execute("SELECT verdict, intent, chain_pos FROM web_feedback").fetchall() == [
            ("miss", "this_track", 0)]
        indexes = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='index'")}
        assert "idx_web_events_search_id" in indexes
    finally:
        con.close()
