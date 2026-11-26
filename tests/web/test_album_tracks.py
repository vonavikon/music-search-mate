"""Тесты треклиста альбома в карточке (в.25, п.11а владельца: «данные из
альбома, а-ля список песен альбома» на тыльной стороне обложки — фронт
делает flip, сервер отдаёт card.tracks).

Треклист собирает web/pipeline.py::WebPipeline._album_tracks рядом с
bio-локализацией: Last.fm album.getInfo через
services/metadata.py::MetadataService.album_tracks (кеш 24ч по
artist|album). Контракт: "tracks": [{"n": 1, "t": "Battery", "d": 312}, …]
(d — длительность сек, может быть null), максимум 15. Деградация сквозная:
нет альбома / Last.fm промолчал / сбой / таймаут — поля просто нет, ошибка
наружу не выходит. Здесь без сети: каскад resolve и album_tracks замоканы.
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut, MetadataService
from web import facts as web_facts

VALID_VID = "E0ozmU9cJDg"  # ровно 11 символов [A-Za-z0-9_-]

# ответ album.getInfo (вид services/metadata.py::_album_tracks_uncached)
_MOP_LFM = [
    {"rank": 1, "name": "Battery", "duration": 312},
    {"rank": 2, "name": "Master of Puppets", "duration": 515},
    {"rank": 3, "name": "The Thing That Should Not Be", "duration": None},
]


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети; album управляемо (None -> MetaOut без альбома)."""
    state = {"album": "Master of Puppets"}

    async def fake_resolve(self, info, video_id):
        return MetaOut(artist="Metallica", track="Master of Puppets",
                       album=state["album"] or "", year="1986",
                       bio="Американская трэш-метал-группа.",
                       artwork_url="https://itunes/x600.jpg")

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return state


@pytest.fixture
def lfm(monkeypatch):
    """Подмена MetadataService.album_tracks: записывает пары artist|album,
    отвечает управляемо (список / исключение / пауза)."""
    state = {"tracks": list(_MOP_LFM), "raise": None}

    async def fake_album_tracks(self, artist, album):
        if state["raise"] is not None:
            raise state["raise"]
        return state["tracks"]

    monkeypatch.setattr(MetadataService, "album_tracks", fake_album_tracks)
    return state


@pytest.fixture
def tracks_calls(monkeypatch):
    """Счётчик вызовов album_tracks (для «без альбома не зовём»)."""
    calls = []

    from services.metadata import MetadataService as _MS

    async def fake_album_tracks(self, artist, album):
        calls.append((artist, album))
        return list(_MOP_LFM)

    monkeypatch.setattr(_MS, "album_tracks", fake_album_tracks)
    return calls


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates: один кандидат-победитель -> статус ok."""
    state = {"out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def resolve_mocks(monkeypatch):
    """Подмена yt-dlp extract для /api/resolve (как в test_resolve.py)."""
    state = {"extract_calls": []}

    class _StubMedia:
        async def extract_url_meta(self, url):
            state["extract_calls"].append(url)
            return {"video_id": VALID_VID,
                    "title": "Metallica - Master of Puppets",
                    "channel": "Metallica - Topic",
                    "duration": 515, "extractor": "youtube"}

    monkeypatch.setattr(web_facts, "_get_media_svc", lambda cfg: _StubMedia())
    return state


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[Candidate("abc12345678", "Metallica - Master of Puppets",
                                      "Metallica - Topic", 515, 1000, 0.9,
                                      source="youtube")], best_index=0,
                confidence="high")
    base.update(kw)
    return SearchOut(**base)


def _client(monkeypatch):
    """Приложение с лестницей выключенной и пустыми ключами (перевод био
    не оплачивается, тестируется только треклист)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    return TestClient(web_app.create_app())


def _sse_result(text: str) -> dict:
    """Событие result из SSE-потока /api/search/stream."""
    for chunk in text.split("\n\n"):
        if chunk.startswith("data: ") and '"type": "result"' in chunk:
            return json.loads(chunk[len("data: "):])
    raise AssertionError("no result event in SSE stream")


# ---------- 1. юнит: MetadataService.album_tracks (парсинг + кеш) ----------

class _FakeResp:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload


class _FakeHttp:
    """httpx-стаб: один и тот же ответ album.getInfo на любой GET."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def get(self, url, params=None):
        self.calls += 1
        return _FakeResp(self.payload)


def _lfm_album_payload() -> dict:
    """Сырой JSON album.getInfo: rank из @attr, нулевая длительность -> None,
    безымянный трек — пропускается."""
    return {"album": {"name": "Master of Puppets", "artist": "Metallica",
                      "tracks": {"track": [
                          {"@attr": {"rank": "1"}, "name": "Battery",
                           "duration": "312"},
                          {"@attr": {"rank": "2"}, "name": "Master of Puppets",
                           "duration": "515"},
                          {"@attr": {"rank": "3"}, "name": "The Thing That Should Not Be",
                           "duration": "0"},          # Last.fm не знает -> None
                          {"@attr": {"rank": "4"}, "name": "",   # мусор — пропускаем
                           "duration": "100"},
                      ]}}}


def test_metadata_album_tracks_parses_and_caches():
    """album.getInfo -> [{rank, name, duration}]; повтор — из 24ч-кеша
    сервиса (второй вызов сети не делает)."""
    svc = MetadataService("test-key")
    svc._http = _FakeHttp(_lfm_album_payload())
    out = asyncio.run(svc.album_tracks("Metallica", "Master of Puppets"))
    assert out == [
        {"rank": 1, "name": "Battery", "duration": 312},
        {"rank": 2, "name": "Master of Puppets", "duration": 515},
        {"rank": 3, "name": "The Thing That Should Not Be", "duration": None},
    ]
    again = asyncio.run(svc.album_tracks("Metallica", "Master of Puppets"))
    assert again == out
    assert svc._http.calls == 1  # кеш: сеть ровно один раз
    # без ключа / без альбома — сразу пусто, до сети не доходит
    svc2 = MetadataService("")
    svc2._http = _FakeHttp(_lfm_album_payload())
    assert asyncio.run(svc2.album_tracks("Metallica", "Master of Puppets")) == []
    assert svc2._http.calls == 0


def test_metadata_album_tracks_silent_on_lastfm_error():
    """Промах/ошибка Last.fm — [] без исключения наружу."""
    svc = MetadataService("test-key")

    class _ErrHttp:
        async def get(self, url, params=None):
            raise RuntimeError("lastfm down")

    svc._http = _ErrHttp()
    assert asyncio.run(svc.album_tracks("Metallica", "Master of Puppets")) == []


# ---------- 2. /api/search: поле tracks в карточке ----------

def test_search_card_has_tracks(monkeypatch, engine, card_meta, lfm):
    """Есть artist и альбом — в card поле "tracks" в контракте фронтовой
    панели: n — номер, t — название, d — длительность сек (null, когда
    Last.fm её не знает)."""
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica mop"}).json()
    assert body["status"] == "ok"
    assert body["card"]["tracks"] == [
        {"n": 1, "t": "Battery", "d": 312},
        {"n": 2, "t": "Master of Puppets", "d": 515},
        {"n": 3, "t": "The Thing That Should Not Be", "d": None},
    ]


def test_search_tracks_survive_search_cache_roundtrip(monkeypatch, engine,
                                                      card_meta, lfm):
    """tracks едут в кеш ответа целиком (search_cache хранит JSON): точный
    повтор — кеш-хит с тем же треклистом, null внутри списка сериализуется."""
    with _client(monkeypatch) as c:
        first = c.get("/api/search", params={"q": "metallica cache"}).json()
        second = c.get("/api/search", params={"q": "metallica cache"}).json()
    assert second.get("cache") is True
    assert second["card"]["tracks"] == first["card"]["tracks"]


def test_search_no_album_no_tracks_field(monkeypatch, engine, card_meta,
                                         tracks_calls):
    """Нет альбома — поля tracks нет вовсе, Last.fm не спрашиваем."""
    card_meta["album"] = ""
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica no album"}).json()
    assert body["status"] == "ok"
    assert body["card"]["album"] == ""
    assert "tracks" not in body["card"]
    assert tracks_calls == []


def test_search_tracks_clamped_to_15(monkeypatch, engine, card_meta, lfm):
    """Длинный альбом — молча первые 15 (панель фронтовая)."""
    lfm["tracks"] = [{"rank": i, "name": f"Track {i}", "duration": 100 + i}
                     for i in range(1, 21)]
    with _client(monkeypatch) as c:
        tracks = c.get("/api/search", params={"q": "long album"}).json()["card"]["tracks"]
    assert len(tracks) == 15
    assert tracks[0] == {"n": 1, "t": "Track 1", "d": 101}
    assert tracks[-1]["n"] == 15


def test_search_lastfm_failure_no_tracks_field(monkeypatch, engine, card_meta, lfm):
    """Сбой Last.fm — карточка живая, поля tracks нет, ошибки наружу нет
    (как bio-перевод в в.24: тихий отказ = честная деградация)."""
    lfm["raise"] = RuntimeError("lastfm boom")
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica fail"}).json()
    assert body["status"] == "ok"
    assert body["card"]["album"] == "Master of Puppets"
    assert "tracks" not in body["card"]


def test_search_tracks_timeout_no_field(monkeypatch, engine, card_meta, lfm):
    """Таймаут треклиста (_TRACKS_TIMEOUT_SEC) не тянет бюджет поиска:
    поле отсутствует, ответ ok."""

    async def slow(self, artist, album):
        await asyncio.sleep(0.3)
        return list(_MOP_LFM)

    monkeypatch.setattr(MetadataService, "album_tracks", slow)
    monkeypatch.setattr(web_pipeline, "_TRACKS_TIMEOUT_SEC", 0.05)
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica slow"}).json()
    assert body["status"] == "ok"
    assert "tracks" not in body["card"]


# ---------- 3. SSE-путь /api/search/stream тоже несёт tracks ----------

def test_search_stream_carries_tracks(monkeypatch, engine, card_meta, lfm):
    with _client(monkeypatch) as c:
        text = c.get("/api/search/stream",
                     params={"q": "metallica stream"}).text
    result = _sse_result(text)
    assert result["status"] == "ok"
    assert result["card"]["tracks"][0] == {"n": 1, "t": "Battery", "d": 312}


# ---------- 4. /api/resolve: карточка по video_id + кеш resolve_cache ----------

def test_resolve_card_has_tracks_and_cache_roundtrip(monkeypatch, resolve_mocks,
                                                     card_meta, lfm):
    """resolve несёт тот же tracks; resolve_cache хранит card целиком
    (json-поле): повтор — x-cache hit с тем же треклистом, d=null живёт."""
    with _client(monkeypatch) as c:
        live = c.post("/api/resolve", json={"video_id": VALID_VID, "q": "metallica"})
        hit = c.post("/api/resolve", json={"video_id": VALID_VID, "q": "metallica"})
    assert live.status_code == 200
    assert live.headers.get("x-cache") is None      # живой путь без метки
    assert hit.headers["x-cache"] == "hit"
    assert hit.json()["card"]["tracks"] == live.json()["card"]["tracks"]
    assert hit.json()["card"]["tracks"][2]["d"] is None


def test_resolve_no_album_no_tracks(monkeypatch, resolve_mocks, card_meta, lfm):
    """Без альбома resolve-карточка без поля tracks (фронт — декоративная
    сторона), Last.fm не спрашиваем."""
    card_meta["album"] = ""
    with _client(monkeypatch) as c:
        card = c.post("/api/resolve", json={"video_id": VALID_VID}).json()["card"]
    assert card["album"] == ""
    assert "tracks" not in card
