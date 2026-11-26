"""Тесты /api/resolve — выбор трека из pick_list без нового LLM-поиска.

Фиксирует главную задачу: клик по пику больше не перезапускает полный
поиск текстом «title + channel» (тот путь часто возвращал новый pick_list —
вечный цикл списков), а собирает карточку по video_id: yt-dlp extract
без скачивания (замокан через web.facts._get_media_svc — тот же синглтон,
который зовёт WebPipeline.resolve) + каскад метаданных. Без сети и без
общей БД (conftest.py уводит аналитику в tmp).
"""
import json

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut
from web import analytics as web_analytics
from web import facts as web_facts
from web import search_cache as web_search_cache

# форма карточки 1-в-1 как card из /api/search (web/pipeline.py::_card_json)
_CARD_KEYS = {"video_id", "title", "channel", "artist", "duration", "views",
              "year", "album", "artwork_url", "bio", "score", "source"}

VALID_VID = "E0ozmU9cJDg"  # ровно 11 символов [A-Za-z0-9_-]
# другие валидные id: после волны кеша resolve (раздел 6) повтор того же
# video_id — бесплатный хит ДО лестницы, лестничные тесты требуют РАЗНЫЕ
# треки, чтобы каждый запрос реально шёл в движок и сжигал слот
VID2 = "dQw4w9WgXcQ"
VID3 = "kJQP7kiw5Fk"


@pytest.fixture
def resolve_mocks(monkeypatch):
    """Подмена yt-dlp extract и каскада метаданных — уровней с сетью у
    /api/resolve больше нет (LLM не участвует совсем)."""
    state = {
        "info": {"video_id": VALID_VID,
                 "title": "Metallica - Master of Puppets",
                 "channel": "Metallica - Topic",
                 "duration": 515, "extractor": "youtube"},
        "meta": None,   # MetaOut каскада; None -> фолбэки канала/ytimg
        "extract_raises": None,
        "extract_calls": [],
    }

    class _StubMedia:
        async def extract_url_meta(self, url):
            state["extract_calls"].append(url)
            if state["extract_raises"] is not None:
                raise state["extract_raises"]
            return state["info"]

    async def fake_meta_resolve(self, info, video_id):
        return state["meta"]

    monkeypatch.setattr(web_facts, "_get_media_svc", lambda cfg: _StubMedia())
    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_meta_resolve)
    return state


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates для сравнения формы card с /api/search."""
    state = {"out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


def _client(monkeypatch, **env):
    """Приложение с env-ручками лимитов; лестница по умолчанию выключена."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app())


# ---------- 1. happy path: карточка по video_id ----------

def test_resolve_happy_path(monkeypatch, resolve_mocks):
    resolve_mocks["meta"] = MetaOut(
        artist="Metallica", track="Master of Puppets",
        album="Master of Puppets", year="1986",
        bio="Американская трэш-метал-группа из Лос-Анджелеса.",
        artwork_url="https://itunes/x600.jpg")
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"video_id": VALID_VID,
                                         "q": "metallica master of puppets"})
    assert r.status_code == 200
    assert r.headers["x-ratelimit-remaining"].isdigit()
    body = r.json()
    assert set(body) == {"card", "remaining"}
    card = body["card"]
    assert set(card) == _CARD_KEYS
    assert card["video_id"] == VALID_VID
    assert card["title"] == "Metallica - Master of Puppets"
    assert card["channel"] == "Metallica - Topic"
    assert card["artist"] == "Metallica"           # canonical из каскада
    assert card["album"] == "Master of Puppets" and card["year"] == "1986"
    assert card["artwork_url"] == "https://itunes/x600.jpg"
    assert card["bio"].startswith("Американская")
    assert card["duration"] == 515
    assert card["views"] == 0                       # extract просмотров не даёт
    assert card["score"] == 0.0                     # выбора не «ранжировали»
    assert card["source"] == "youtube"
    # yt-dlp ходил ровно по адресу этого трека (без скачивания)
    assert resolve_mocks["extract_calls"] == \
        [f"https://www.youtube.com/watch?v={VALID_VID}"]


def test_resolve_meta_none_uses_fallbacks(monkeypatch, resolve_mocks):
    """Каскад пуст -> artist из канала (без «- Topic»), обложка ytimg."""
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"video_id": VALID_VID})
    card = r.json()["card"]
    assert card["artist"] == "Metallica"            # «Metallica - Topic» без суффикса
    assert card["artwork_url"] == f"https://i.ytimg.com/vi/{VALID_VID}/hqdefault.jpg"
    assert card["album"] == "" and card["year"] == "" and card["bio"] == ""


def test_resolve_card_shape_same_as_search(monkeypatch, resolve_mocks, engine):
    """Форма card из resolve 1-в-1 совпадает с card из /api/search:
    множества ключей равны (тот же _card_json в web/pipeline.py)."""
    resolve_mocks["meta"] = MetaOut(artist="Metallica", track="One",
                                    bio="Группа из Лос-Анджелеса.")
    engine["out"] = _out(candidates=[Candidate(
        VALID_VID, "Metallica - Master of Puppets", "Metallica - Topic",
        515, 1000, 0.9, source="youtube")], best_index=0)
    with _client(monkeypatch) as c:
        search_card = c.get("/api/search", params={"q": "metallica"}).json()["card"]
        resolve_card = c.post("/api/resolve", json={"video_id": VALID_VID}).json()["card"]
    assert search_card is not None and resolve_card is not None
    assert set(search_card) == set(resolve_card) == _CARD_KEYS


def test_resolve_title_cleaned(monkeypatch, resolve_mocks):
    """yt-dlp отдаёт сырой title ролика («... (Official Video)») — карточка
    resolve чистит его тем же clean_title, что и карточка поиска."""
    resolve_mocks["info"] = dict(resolve_mocks["info"],
                                 title="Modjo - Chillin' (Official Video)")
    with _client(monkeypatch) as c:
        card = c.post("/api/resolve", json={"video_id": VALID_VID}).json()["card"]
    assert card["title"] == "Modjo - Chillin'"


# ---------- 2. валидация video_id ----------

def test_resolve_bad_video_id_400(monkeypatch, resolve_mocks):
    """Кривой id (включая path-traversal) — 400 без обращения к сети."""
    bads = ["", "short", "longer-than-eleven",
            "../../etc/passwd", "..\\..\\windows", "abc/def/gh1",
            "abc?def=gh1", "abc#def=gh", "abc def gh1",
            "E0ozmU9cJD!", "тректректрек", "%2e%2e%2fetc",
            "abc:def:ghi", "AAAAAAAAAAA=", "AAAAAAAAAAAAAAAAAAAA"]
    with _client(monkeypatch) as c:
        for bad in bads:
            r = c.post("/api/resolve", json={"video_id": bad})
            assert r.status_code == 400, bad
            assert "detail" in r.json()
        # не-строка и отсутствие поля — те же 400
        assert c.post("/api/resolve", json={"video_id": 123}).status_code == 400
        assert c.post("/api/resolve", json={"q": "нет id"}).status_code == 400
        # локализация ошибок (как у факт-слоя)
        assert c.post("/api/resolve",
                      json={"video_id": "../x", "lang": "en"}).json()["detail"] \
            == "Invalid track id."
        assert c.post("/api/resolve", json={"video_id": "../x"}).json()["detail"] \
            == "Некорректный идентификатор трека."
    assert resolve_mocks["extract_calls"] == []  # до сети не дошли


def test_resolve_bad_body_400(monkeypatch, resolve_mocks):
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", content=b"not json",
                   headers={"content-type": "application/json"})
        assert r.status_code == 400
        assert c.post("/api/resolve", json=[1, 2]).status_code == 400
        assert c.post("/api/resolve", json="string").status_code == 400


# ---------- 3. собственный лимит resolve (волна 17: лестницу поиска НЕ тратит) ----------

def test_resolve_own_limit_429(monkeypatch, resolve_mocks):
    """resolve — собственный счётчик (WEB_RESOLVE_RATE_LIMIT_PER_HOUR):
    после N живых слотов 429 с retry_after и локализованным detail —
    тот же формат, что у /api/search."""
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="2") as c:
        # каждый resolve — РАЗНЫЙ трек: повтор того же video_id теперь
        # бесплатный кеш-хит до лимита (раздел 6) и слота бы не сжёг
        assert c.post("/api/resolve",
                      json={"video_id": VALID_VID, "q": "a"}).status_code == 200
        assert c.post("/api/resolve",
                      json={"video_id": VID2, "q": "b"}).status_code == 200
        r = c.post("/api/resolve", json={"video_id": VID3, "q": "c"})
        assert r.status_code == 429
        body = r.json()
        assert body["detail"] == "Слишком много запросов, подождите немного и попробуйте снова."
        assert isinstance(body["retry_after"], int) and body["retry_after"] >= 1
        assert body["remaining"] == 0
        assert int(r.headers["retry-after"]) == body["retry_after"]
        assert r.headers["x-ratelimit-remaining"] == "0"


def test_resolve_does_not_touch_search_ladder(monkeypatch, resolve_mocks, engine):
    """Обратная сторона волны 17, п.4: исчерпанная ПОИСКОВЫМ часом лестница
    не мешает открывать карточки из «Недавних» — живой resolve идёт на
    собственном лимите (сценарий бага: клик по истории после поиска)."""
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="1",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="1",
                 WEB_RESOLVE_RATE_LIMIT_PER_HOUR="5") as c:
        assert c.get("/api/search", params={"q": "a"}).status_code == 200
        assert c.get("/api/search", params={"q": "b"}).status_code == 429
        # поиск исчерпан, а resolve живой (кеша нет) — проходит на своём лимите
        r = c.post("/api/resolve", json={"video_id": VALID_VID, "q": "a"})
        assert r.status_code == 200
        assert r.json()["remaining"] == 4  # первый слот из ПЯТИ resolve-слотов
        assert r.headers["x-ratelimit-remaining"] == "4"
    assert len(resolve_mocks["extract_calls"]) == 1


# ---------- 4. отказ yt-dlp: 502 с локализацией ----------

def test_resolve_extract_failure_502(monkeypatch, resolve_mocks):
    resolve_mocks["extract_raises"] = RuntimeError("yt-dlp boom")
    with _client(monkeypatch) as c:
        ru = c.post("/api/resolve", json={"video_id": VALID_VID})
        resolve_mocks["extract_raises"] = None
        resolve_mocks["info"] = None  # extract вернул None — трека нет
        en = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "en"})
    assert ru.status_code == 502
    assert "boom" not in ru.json()["detail"]  # наружу — только локализованная строка
    assert ru.json()["detail"] == "Не удалось открыть этот трек."
    assert en.status_code == 502
    assert en.json()["detail"] == "Couldn't open this track."


# ---------- 5. кеш поиска и аналитика ----------

def test_resolve_does_not_write_search_cache(monkeypatch, resolve_mocks):
    """resolve — не результат поиска: в кеш точных повторов не пишется
    (даже при повторном клике по тому же пику — данные берём свежие)."""
    puts = []

    async def fake_put(self, key, lang, resp):
        puts.append(key)

    monkeypatch.setattr(web_search_cache.SearchCache, "put", fake_put)
    with _client(monkeypatch) as c:
        assert c.post("/api/resolve", json={"video_id": VALID_VID}).status_code == 200
        assert c.post("/api/resolve", json={"video_id": VALID_VID}).status_code == 200
    assert puts == []


def test_resolve_analytics_event(monkeypatch, resolve_mocks):
    """Серверное событие resolve_open (v2): props — только q/entry/кеш,
    video_id в аналитику не попадает; uid=sid, src=server."""
    rows = []

    async def fake_insert(self, new_rows, visit=None):
        rows.extend(new_rows)
        return len(new_rows)

    monkeypatch.setattr(web_analytics.WebEventsDB, "insert_events", fake_insert)
    with _client(monkeypatch) as c:
        assert c.post("/api/resolve", json={"video_id": VALID_VID,
                                            "q": "metallica master"}).status_code == 200
    assert len(rows) == 1
    (ts, sid, ip_hash, name, props_json, uid, _sk, _sst, _search_id,
     _euid, src, _bot, _bot_reason, _ts_recv) = rows[0]
    assert name == "resolve_open"
    props = json.loads(props_json)
    assert props["q_norm"] == "metallica master"
    assert "video_id" not in props and VALID_VID not in props_json
    assert sid and uid == sid and src == "server"
    assert len(ip_hash) == 64   # сессия + хеш IP (сам IP не хранится)


def test_resolve_no_analytics_event_on_429(monkeypatch, resolve_mocks):
    """Отказ лестницы — работы не было, события тоже нет."""
    rows = []

    async def fake_insert(self, new_rows, visit=None):
        rows.extend(new_rows)
        return len(new_rows)

    monkeypatch.setattr(web_analytics.WebEventsDB, "insert_events", fake_insert)
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="1") as c:
        assert c.post("/api/resolve", json={"video_id": VALID_VID}).status_code == 200
        # другой трек: повтор того же id стал бы кеш-хитом до лимита
        assert c.post("/api/resolve", json={"video_id": VID2}).status_code == 429
    assert len(rows) == 1


# ---------- 6. кеш resolve (web/resolve_cache.py, шареные ссылки) ----------

def test_resolve_cache_hit_free(monkeypatch, resolve_mocks):
    """Шареная карточка из кеша: повтор того же video_id+lang — 200 с той же
    карточкой, движок не зван, слот лимита resolve НЕ сожжён (remaining не
    уменьшился), ответ помечен заголовком X-Cache: hit."""
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="3") as c:
        first = c.post("/api/resolve",
                       json={"video_id": VALID_VID, "q": "metallica"})
        assert first.status_code == 200
        assert "x-cache" not in first.headers      # живой путь без метки
        second = c.post("/api/resolve",
                        json={"video_id": VALID_VID, "q": "metallica"})
        assert second.status_code == 200
        assert second.headers["x-cache"] == "hit"
        assert second.json()["card"] == first.json()["card"]
        # хит бесплатный: после первого слота remaining=2, хит его не потратил
        assert first.json()["remaining"] == 2
        assert second.json()["remaining"] == 2
        # следующий ЖИВОЙ resolve видит remaining=1 — сожжён только один слот
        live = c.post("/api/resolve", json={"video_id": VID2})
        assert live.status_code == 200 and live.json()["remaining"] == 1
    # движок ходил ровно дважды — первый и третий запросы; хит мимо движка
    assert len(resolve_mocks["extract_calls"]) == 2


def test_resolve_cache_lang_separate_keys(monkeypatch, resolve_mocks):
    """lang входит в ключ: смена языка — мисс, движок зовётся заново; у
    каждого языка после этого свой хит (bio каскада может локализоваться)."""
    with _client(monkeypatch) as c:
        ru1 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "ru"})
        en1 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "en"})
        assert ru1.status_code == en1.status_code == 200
        assert "x-cache" not in ru1.headers and "x-cache" not in en1.headers
        ru2 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "ru"})
        assert ru2.headers["x-cache"] == "hit"
    assert len(resolve_mocks["extract_calls"]) == 2  # ru и en жили отдельно


def test_resolve_failure_not_cached(monkeypatch, resolve_mocks):
    """Кеш — только успешных resolve: сбой ничего не пишет, повтор после
    сбоя снова зовёт движок; хитом становится лишь ответ после успеха."""
    resolve_mocks["extract_raises"] = RuntimeError("yt-dlp boom")
    with _client(monkeypatch) as c:
        assert c.post("/api/resolve",
                      json={"video_id": VALID_VID}).status_code == 502
        resolve_mocks["extract_raises"] = None
        ok = c.post("/api/resolve", json={"video_id": VALID_VID})
        assert ok.status_code == 200 and "x-cache" not in ok.headers
        assert c.post("/api/resolve",
                      json={"video_id": VALID_VID}).headers["x-cache"] == "hit"
    # движок — дважды (сбой + успех), кеш-хит прошёл мимо него
    assert len(resolve_mocks["extract_calls"]) == 2
