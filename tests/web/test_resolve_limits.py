"""Тесты собственного лимита /api/resolve (волна 17, п.4).

Баг: трек найден живым поиском, /api/resolve для него не вызывался; владелец
кликнул карточку в «Недавних» — кеш-промах resolve уходил в ПОИСКОВУЮ
лестницу (3/ч на проде), поиск за час исчерпал слоты — и безобидное открытие
истории получало 429. Фикс: resolve живёт на собственном щедром лимите
WEB_RESOLVE_RATE_LIMIT_PER_HOUR (дефолт 30/ч, сессия msm_sid + IP), лестницу
поиска не тратит; кеш-хит resolve_cache бесплатен и этому лимиту (движок
замокан, сети нет — как принято в tests/web, изоляция через WEB_DATA_DIR
в conftest.py).
"""
import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
import web.facts as web_facts
from services.llm_search import Candidate, SearchOut

VALID_VID = "E0ozmU9cJDg"  # ровно 11 символов [A-Za-z0-9_-]
VID2 = "dQw4w9WgXcQ"
VID3 = "kJQP7kiw5Fk"
VID4 = "abcdefghijk"
# 31 валидный id для дефолта 30/ч: f"{i:011d}" — 11 цифр [0-9]


@pytest.fixture
def resolve_mocks(monkeypatch):
    """Подмена yt-dlp extract + каскада метаданных (как в test_resolve.py):
    уровней с сетью у /api/resolve нет, extract_calls считает живые вызовы."""
    state = {
        "info": {"video_id": VALID_VID,
                 "title": "Metallica - Master of Puppets",
                 "channel": "Metallica - Topic",
                 "duration": 515, "extractor": "youtube"},
        "meta": None,
        "extract_calls": [],
    }

    class _StubMedia:
        async def extract_url_meta(self, url):
            state["extract_calls"].append(url)
            return state["info"]

    async def fake_meta_resolve(self, info, video_id):
        return state["meta"]

    monkeypatch.setattr(web_facts, "_get_media_svc", lambda cfg: _StubMedia())
    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_meta_resolve)
    return state


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates — /api/search живой, но без сети."""
    state = {"out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[Candidate("abc12345678", "Artist - Track",
                                      "Artist - Topic", 240, 1000, 0.9,
                                      source="youtube")],
                best_index=0, confidence="high")
    base.update(kw)
    return SearchOut(**base)


def _client(monkeypatch, client_addr=None, **env):
    """Приложение с env-ручками лимитов; лестница поиска по умолчанию
    выключена, лимит resolve — тоже (каждый тест включает свой)."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_RESOLVE_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    if client_addr is not None:
        return TestClient(web_app.create_app(), client=client_addr)
    return TestClient(web_app.create_app())


def _vid(i: int) -> str:
    return f"{i:011d}"


# ---------- (a) resolve-промах НЕ тратит слоты ПОИСКОВОЙ лестницы ----------
# (обратное направление — «поиск исчерпал час, а карточка из «Недавних»
# открывается» — сценарий самого бага, живёт в test_resolve.py)


def test_resolve_does_not_burn_search_ladder(monkeypatch, resolve_mocks, engine):
    """Сколько бы карточек ни открыли живым resolve, поисковые слоты целы:
    после трёх resolve поиск дважды проходит, третьим ловит СВОЙ 429."""
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="2",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="2") as c:
        for vid in (VALID_VID, VID2, VID3):
            assert c.post("/api/resolve", json={"video_id": vid}).status_code == 200
        assert c.get("/api/search", params={"q": "a"}).status_code == 200
        assert c.get("/api/search", params={"q": "b"}).status_code == 200
        assert c.get("/api/search", params={"q": "c"}).status_code == 429
    assert len(resolve_mocks["extract_calls"]) == 3


# ---------- (b) собственный лимит resolve: уровни сессии и IP ----------

def test_resolve_limit_session_level(monkeypatch, resolve_mocks):
    """WEB_RESOLVE_RATE_LIMIT_PER_HOUR=2: третий живой resolve той же сессии
    — 429 с retry_after в теле и заголовке, EN-локализация detail."""
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="2") as c:
        assert c.post("/api/resolve", json={"video_id": VALID_VID}).status_code == 200
        assert c.post("/api/resolve", json={"video_id": VID2}).status_code == 200
        r = c.post("/api/resolve", json={"video_id": VID3, "lang": "en"})
        assert r.status_code == 429
        body = r.json()
        assert body["detail"] == "Too many searches, please wait and try again."
        assert isinstance(body["retry_after"], int) and body["retry_after"] >= 1
        assert body["remaining"] == 0
        assert int(r.headers["retry-after"]) == body["retry_after"]
        assert r.headers["x-ratelimit-remaining"] == "0"
    assert len(resolve_mocks["extract_calls"]) == 2


def test_resolve_limit_ip_level_shared_across_sessions(
        monkeypatch, resolve_mocks):
    """IP-уровень resolve-лимита общий для разных сессий (как у лестницы
    поиска): две cookie-сессии с одного адреса упираются в один счётчик;
    ПОИСК при этом свободен — resolve-лимит его не тратит."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_RESOLVE_RATE_LIMIT_PER_HOUR", "2")
    app = web_app.create_app()
    with TestClient(app) as c1:  # первая сессия: оба слота — её
        assert c1.post("/api/resolve", json={"video_id": VALID_VID}).status_code == 200
        assert c1.post("/api/resolve", json={"video_id": VID2}).status_code == 200
    with TestClient(app) as c2:  # новая cookie, тот же адрес testclient
        assert c2.post("/api/resolve", json={"video_id": VID3}).status_code == 429
        # а поиск живёт на своей лестнице и свободен
        assert c2.get("/api/search", params={"q": "x"}).status_code == 200


# ---------- (c) кеш-хит resolve бесплатен везде ----------

def test_resolve_cache_hit_free_and_counts_nowhere(monkeypatch, resolve_mocks, engine):
    """Хит resolve_cache не тратит ни лимит resolve, ни (подавно) лестницу
    поиска: remaining не снижается, хит проходит даже при исчерпанном
    лимите resolve; поисковые слоты после resolve-активности целы."""
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="1",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="1",
                 WEB_RESOLVE_RATE_LIMIT_PER_HOUR="2") as c:
        first = c.post("/api/resolve", json={"video_id": VALID_VID})
        assert first.status_code == 200 and first.json()["remaining"] == 1
        # хит того же id: remaining не снизился (слот НЕ потрачен)
        hit = c.post("/api/resolve", json={"video_id": VALID_VID})
        assert hit.status_code == 200 and hit.headers["x-cache"] == "hit"
        assert hit.json()["remaining"] == 1
        # второй живой слот — на другой трек; лимит resolve исчерпан
        second = c.post("/api/resolve", json={"video_id": VID2})
        assert second.status_code == 200 and second.json()["remaining"] == 0
        # третий живой — 429, но ХИТ прошедается мимо лимита (проба ДО)
        assert c.post("/api/resolve", json={"video_id": VID3}).status_code == 429
        assert c.post("/api/resolve", json={"video_id": VALID_VID}).headers["x-cache"] == "hit"
        # лестница поиска не тронута resolve-активностью: свой слот цел
        assert c.get("/api/search", params={"q": "a"}).status_code == 200
    assert len(resolve_mocks["extract_calls"]) == 2  # хиты — мимо движка


# ---------- (d) дефолт 30/ч ----------

def test_resolve_default_limit_thirty(monkeypatch, resolve_mocks, engine):
    """Без env-переопределения лимит resolve — 30/час: 30-й живой resolve
    проходит, 31-й — 429 (щедрее поиска 3/ч, но не безлимит)."""
    # env НЕ задаём (и снимаем, если попал в процесс извне) — проверяем дефолт
    monkeypatch.delenv("WEB_RESOLVE_RATE_LIMIT_PER_HOUR", raising=False)
    for k, v in {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
                 "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
                 "WEB_RATE_LIMIT_PER_HOUR": "100000",
                 "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
                 "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}.items():
        monkeypatch.setenv(k, v)
    with TestClient(web_app.create_app()) as c:
        for i in range(30):
            r = c.post("/api/resolve", json={"video_id": _vid(i)})
            assert r.status_code == 200, i
        assert c.post("/api/resolve", json={"video_id": _vid(30)}).status_code == 429
        # поиск по-прежнему на своей лестнице — не пострадал от 30 resolve
        assert c.get("/api/search", params={"q": "a"}).status_code == 200
    assert len(resolve_mocks["extract_calls"]) == 30
