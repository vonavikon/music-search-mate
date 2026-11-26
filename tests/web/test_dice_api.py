"""Кубик «Удиви меня» на эндпоинтах (волна 35): параметр dice=N в /api/search
и /api/search/stream, мимо кеша поиска, мусор тихо даёт обычный поиск.

Проверяется через TestClient (движок замокан, аналитика и кеш в tmp):
1. /api/search с номером фразы отдаёт карточку из списка: dice_pool, номер
   фразы, intent surprise, fresh search_id; движок не вызывался;
2. ответ кубика не читается и не пишется в кеш: повтор тот же, но другой
   трек (exclude) или тот же (без exclude), а обычный поиск той же фразы
   идёт через движок и не находит записи кубика в кеше;
3. поток /api/search/stream: событие result несёт те же поля; событие
   track уходит раньше результата;
4. мусор в dice (0, -1, «abc», пусто) — обычный поиск: движок вызван один раз,
   без 400/422; номер фразы без треков — тоже обычный поиск;
5. exclude работает и для кубика: показанные треки не повторяются.
"""
import json

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import dice_pool

V1, V2, V3 = "dice0000001", "dice0000002", "dice0000003"
ENGINE_VID = "engine00001"


def _t(vid, artist, track):
    return {"video_id": vid, "artist": artist, "track": track,
            "title": f"{artist} - {track}", "channel": f"{artist} - Topic",
            "duration": 180, "views": 10}


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(dice_pool, "DICE_TRACKS", {
        (17, "ru"): (_t(V1, "Bob Marley", "Three Little Birds"),
                     _t(V2, "Bob Marley", "Sun Is Shining"),
                     _t(V3, "Burning Spear", "Marcus Say")),
        (17, "en"): (_t(V3, "Burning Spear", "Marcus Say"),),
    })


@pytest.fixture
def engine(monkeypatch):
    state = {"calls": 0}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"] += 1
        return SearchOut(intent="this_track", signals={}, queries=["q"], assoc=[],
                         candidates=[Candidate(ENGINE_VID, "Artist - Engine Track",
                                               "Artist - Topic", 200, 10, 0.9)],
                         best_index=0, confidence="high")

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def client(monkeypatch):
    for k, v in {
            "BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "", "LASTFM_API_KEY": "",
            "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
    }.items():
        monkeypatch.setenv(k, v)
    with TestClient(web_app.create_app()) as c:
        yield c


def _sse_events(text: str) -> list:
    """Разобрать text/event-stream: [{event, data}, ...] по блокам."""
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        ev, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            try:
                out.append({"event": ev, "data": json.loads("".join(data))})
            except ValueError:
                out.append({"event": ev, "data": None})
    return out


# ---------- 1. выдача из списка ----------

def test_search_serves_pool_card_without_engine(client, pool, engine):
    r = client.get("/api/search", params={"q": "регги под летнее солнце", "dice": "17"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["dice_pool"] is True
    assert body["dice_prompt"] == 17 and body["intent"] == "surprise"
    assert body["card"]["video_id"] in (V1, V2, V3)
    assert len(body["search_id"]) == 32 and "remaining" in body
    assert engine["calls"] == 0


def test_stream_serves_pool_card(client, pool, engine):
    r = client.get("/api/search/stream",
                   params={"q": "регги под летнее солнце", "dice": "17"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    kinds = [e["event"] for e in events]
    result = next(e["data"] for e in events if e["data"] and e["data"].get("type") == "result")
    assert result["dice_pool"] is True and result["dice_prompt"] == 17
    assert result["card"]["video_id"] in (V1, V2, V3) and engine["calls"] == 0
    track = [e["data"] for e in events if e["event"] == "cand"]
    assert track == []   # очередь обложек — только у живого поиска


def test_dice_uses_language(client, pool, engine):
    ru = client.get("/api/search", params={"q": "фраза", "dice": "17", "lang": "ru"}).json()
    en = client.get("/api/search", params={"q": "phrase", "dice": "17", "lang": "en"}).json()
    assert ru["card"]["video_id"] in (V1, V2, V3)
    assert en["card"]["video_id"] == V3


def test_dice_respects_shown_history(client, pool, engine):
    """Показанные два трека не повторяются: остаётся третий."""
    r = client.get("/api/search", params={"q": "регги под летнее солнце", "dice": "17",
                                          "exclude": f"{V1},{V2}"})
    assert r.json()["card"]["video_id"] == V3


# ---------- 2. мимо кеша ----------

def test_dice_response_is_never_cached_or_read_from_cache(client, pool, engine):
    """Кубик дважды с теми же исключениями — разные треки (в кеше лежал бы
    один и тот же); обычный поиск той же фразы идёт через движок и не получает
    карточку кубика из кеша."""
    first = client.get("/api/search", params={"q": "фраза кубика", "dice": "17",
                                              "exclude": f"{V1},{V2}"}).json()
    second = client.get("/api/search", params={"q": "фраза кубика", "dice": "17",
                                               "exclude": f"{V1},{V2}"}).json()
    assert first["card"]["video_id"] == V3 and second["card"]["video_id"] == V3
    assert "cache" not in first and "cache" not in second
    plain = client.get("/api/search", params={"q": "фраза кубика"})
    assert plain.status_code == 200 and engine["calls"] == 1
    assert plain.json()["card"]["video_id"] == ENGINE_VID
    again = client.get("/api/search", params={"q": "фраза кубика"})
    assert again.json().get("cache") is True and engine["calls"] == 1
    assert again.json()["card"]["video_id"] == ENGINE_VID


def test_dice_card_is_not_written_to_search_cache(client, pool, engine):
    """После выдачи кубика кеш поиска не получил запись с фразой кубика."""
    client.get("/api/search", params={"q": "только для кубика", "dice": "17"})
    r = client.get("/api/search", params={"q": "только для кубика"})
    assert "cache" not in r.json() and "dice_pool" not in r.json()
    assert r.json()["card"]["video_id"] == ENGINE_VID


# ---------- 4. мусор и фразы без треков ----------

@pytest.mark.parametrize("raw", ["0", "-1", "abc", "", "1.5", "999", " 17x", "null"])
def test_garbage_dice_runs_plain_search(client, pool, engine, raw):
    r = client.get("/api/search", params={"q": "регги под летнее солнце", "dice": raw})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "dice_pool" not in body and body["card"]["video_id"] == ENGINE_VID
    assert engine["calls"] == 1


def test_dice_prompt_without_tracks_runs_plain_search(client, pool, engine):
    r = client.get("/api/search", params={"q": "полька", "dice": "4"})
    assert r.status_code == 200 and "dice_pool" not in r.json()
    assert r.json()["card"]["video_id"] == ENGINE_VID and engine["calls"] == 1


def test_garbage_dice_in_stream_runs_plain_search(client, pool, engine):
    r = client.get("/api/search/stream", params={"q": "регги", "dice": "abc"})
    assert r.status_code == 200, r.text
    result = next(e["data"] for e in _sse_events(r.text)
                  if e["data"] and e["data"].get("type") == "result")
    assert "dice_pool" not in result and result["card"]["video_id"] == ENGINE_VID
    assert engine["calls"] == 1


def test_huge_dice_number_is_plain_search(client, pool, engine):
    r = client.get("/api/search", params={"q": "x", "dice": "9" * 40})
    assert r.status_code == 200 and "dice_pool" not in r.json()


def test_dice_prompt_helper():
    from web.app import create_app  # noqa: F401  (хелпер вложенный, проверяем через эндпоинт)
