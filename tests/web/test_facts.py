"""Тесты факт-слоя /api/fact — веб-аналога кнопки 💡 бота (замечание #10).

Без сети и без общей БД: контекст по video_id, 30-дневный кеш фактов и
sonar-вызов замоканы на уровне web.facts (эндпоинт зовёт их через модуль).
"""
import asyncio
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.facts as web_facts
# оригиналы до monkeypatch — для юнит-проверок промпта/контекста
from web.facts import resolve_track_context, sonar_track_fact
from services.metadata import MetaOut


@pytest.fixture
def fact_mocks(monkeypatch):
    """Подмена факт-слоя: контекст по video_id, кеш 30 дней, sonar-вызов."""
    state = {
        # контекст, который «нашёлся» по video_id (file_cache/каскад замоканы)
        "ctx": {"artist": "Metallica", "track": "Master of Puppets",
                "album": "Master of Puppets", "year": "1986"},
        "cache": {},        # (artist, track, lang) -> fact, как таблица facts
        "sonar_calls": [],  # каждый реальный (оплаченный) вызов sonar
        "sonar_reply": "Альбом записан в Копенгагене, продюсер Флемминг Расмулсен.",
        "saved": [],
    }

    async def fake_resolve(cfg, metadata, video_id):
        return state["ctx"]

    async def fake_get_cached(artist, track, lang):
        return state["cache"].get((artist, track, lang))

    async def fake_save_cached(artist, track, lang, fact):
        state["saved"].append((artist, track, lang))
        state["cache"][(artist, track, lang)] = fact

    async def fake_sonar(bothub, artist, track, album="", year="", lang="ru", trace=None):
        state["sonar_calls"].append(
            {"artist": artist, "track": track, "album": album,
             "year": year, "lang": lang})
        return state["sonar_reply"]

    monkeypatch.setattr(web_facts, "resolve_track_context", fake_resolve)
    monkeypatch.setattr(web_facts, "get_cached_fact", fake_get_cached)
    monkeypatch.setattr(web_facts, "save_cached_fact", fake_save_cached)
    monkeypatch.setattr(web_facts, "sonar_track_fact", fake_sonar)
    return state


@contextmanager
def _fact_client(monkeypatch, fact_limit="2"):
    """Приложение с заданным дневным лимитом фактов (по умолчанию 2 — как у бота)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_FACT_DAILY_LIMIT", fact_limit)
    with TestClient(web_app.create_app()) as c:
        yield c


# ---------- 1. первый вызов: sonar, cached=false, remaining ----------

def test_fact_first_call_sonar(monkeypatch, fact_mocks):
    # ответ sonar с markdown-мусором и сносками — как в Telegram, чистим на выдаче
    fact_mocks["sonar_reply"] = "**Альбом** записан в Копенгагене [1] с продюсером."
    with _fact_client(monkeypatch) as c:
        r = c.get("/api/fact", params={"q": "metallica master of puppets",
                                       "video_id": "E0ozmU9cJDg"})
    assert r.status_code == 200
    body = r.json()
    assert body["fact"] == "Альбом записан в Копенгагене  с продюсером."
    assert body["cached"] is False
    assert body["remaining"] == 1  # лимит 2, один слот израсходован
    # контекст собран по video_id (артист+название), а не сырой запрос
    call = fact_mocks["sonar_calls"][0]
    assert call["artist"] == "Metallica"
    assert call["track"] == "Master of Puppets"
    assert call["year"] == "1986" and call["album"] == "Master of Puppets"
    # факт записан в общий с ботом кеш
    assert fact_mocks["saved"] == [("Metallica", "Master of Puppets", "ru")]


# ---------- 2. повторный запрос: кеш-хит бесплатный, sonar не зовётся ----------

def test_fact_cache_hit_free_no_sonar(monkeypatch, fact_mocks):
    with _fact_client(monkeypatch) as c:
        first = c.get("/api/fact", params={"q": "metallica", "video_id": "v1"}).json()
        second = c.get("/api/fact", params={"q": "metallica", "video_id": "v1"}).json()
    assert first["cached"] is False and second["cached"] is True
    assert second["fact"] == first["fact"]
    # ровно один оплаченный вызов sonar; кеш повторно не перезаписывался
    assert len(fact_mocks["sonar_calls"]) == 1
    assert len(fact_mocks["saved"]) == 1
    # кеш-хит не сжигает дневной лимит: remaining не уменьшился
    assert second["remaining"] == first["remaining"] == 1


# ---------- 3. дневной лимит на IP: 429 с retry_after ----------

def test_fact_daily_limit_429(monkeypatch, fact_mocks):
    with _fact_client(monkeypatch, fact_limit="1") as c:
        first = c.get("/api/fact", params={"q": "metallica", "video_id": "v1"})
        # другой трек — иначе повтор ушёл бы в бесплатный кеш
        fact_mocks["ctx"] = {"artist": "Daft Punk", "track": "One More Time",
                             "album": "Discovery", "year": "2000"}
        second = c.get("/api/fact", params={"q": "daft punk", "video_id": "v2",
                                            "lang": "en"})
    assert first.status_code == 200
    assert second.status_code == 429
    body = second.json()
    assert body["remaining"] == 0
    assert isinstance(body["retry_after"], int) and body["retry_after"] > 0
    assert second.headers["Retry-After"] == str(body["retry_after"])
    # локализация ошибки (строка бота fact_cap_user)
    assert body["detail"] == "No more facts today, come back tomorrow."
    assert len(fact_mocks["sonar_calls"]) == 1  # второй вызов не оплачен


# ---------- 4. отсутствие q: 400 с локализацией ----------

def test_fact_missing_q_400(monkeypatch, fact_mocks):
    with _fact_client(monkeypatch) as c:
        ru = c.get("/api/fact", params={"video_id": "E0ozmU9cJDg"})
        en = c.get("/api/fact", params={"q": "   ", "lang": "en"})
    assert ru.status_code == 400
    assert ru.json()["detail"] == "Пустой запрос. Опишите, что искать."
    assert en.status_code == 400
    assert en.json()["detail"] == "Empty query. Describe what to search for."
    assert fact_mocks["sonar_calls"] == []  # без q факта не ищем


# ---------- 5. пустой ответ модели: 502, честная деградация ----------

def test_fact_empty_model_answer_502(monkeypatch, fact_mocks):
    fact_mocks["sonar_reply"] = ""
    with _fact_client(monkeypatch) as c:
        r = c.get("/api/fact", params={"q": "metallica", "video_id": "v1"})
    assert r.status_code == 502
    assert r.json()["detail"] == "Про этот трек факта не нашлось."
    # пустой факт в кеш не пишется (иначе кеш-хит отдавал бы «нет факта»)
    assert fact_mocks["saved"] == []


# ---------- 6. lang прокидывается до факт-функции и в промпт ----------

def test_fact_lang_passed(monkeypatch, fact_mocks):
    with _fact_client(monkeypatch) as c:
        r = c.get("/api/fact", params={"q": "metallica", "video_id": "v1",
                                       "lang": "en"})
    assert r.status_code == 200
    assert fact_mocks["sonar_calls"][0]["lang"] == "en"
    # и сохранён факт в кеш с тем же lang (ключ кеша трёхчастный, как у бота)
    assert fact_mocks["saved"] == [("Metallica", "Master of Puppets", "en")]

    # юнит-проверка самой промпт-логики (копия bot/handler.py::_sonar_track_fact):
    # язык попадает в системный промпт, модель и лимит токенов — как у бота
    class _StubBothub:
        sonar_enabled = True
        _sonar_model = "sonar-test"

        def __init__(self):
            self.calls = []

        async def chat_text(self, system, user, max_tokens=600, model=None):
            self.calls.append({"system": system, "user": user,
                               "max_tokens": max_tokens, "model": model})
            return "Достаточно длинный осмысленный факт о треке."

    stub = _StubBothub()
    out = asyncio.run(sonar_track_fact(
        stub, "Metallica", "Master of Puppets",
        album="Master of Puppets", year="1986", lang="en"))
    assert len(out) > 10
    (c0,) = stub.calls
    assert "English" in c0["system"]          # факт просим на языке lang
    assert "ОДИН интересный факт" in c0["system"]  # промпт — дословная копия
    assert c0["user"] == "Metallica - Master of Puppets, 1986 (альбом: Master of Puppets)"
    assert c0["model"] == "sonar-test" and c0["max_tokens"] == 300


# ---------- 7. контекст по video_id: file_cache бота — первый источник ----------

def test_fact_context_from_bot_file_cache(monkeypatch):
    """Тот же источник, что у кнопки 💡 бота: services/store.get_cached_file."""
    async def fake_cached_file(vid):
        assert vid == "E0ozmU9cJDg"
        return {"artist": "Metallica", "track": "Master of Puppets",
                "album": "Master of Puppets", "year": "1986"}

    monkeypatch.setattr(web_facts, "get_cached_file", fake_cached_file)
    # cfg/metadata не нужны: file_cache-хит не доходит до каскада
    ctx = asyncio.run(resolve_track_context(None, None, "E0ozmU9cJDg"))
    assert ctx == {"artist": "Metallica", "track": "Master of Puppets",
                   "album": "Master of Puppets", "year": "1986"}


# ---------- 8. контекст: каскад yt-dlp/Last.fm; фолбэк на сам q ----------

def test_fact_context_cascade_and_q_fallback(monkeypatch, fact_mocks):
    # file_cache пуст -> каскад карточки: extract_url_meta -> MetadataService.resolve
    async def no_file(vid):
        return None

    class _StubMedia:
        async def extract_url_meta(self, url):
            assert "E0ozmU9cJDg" in url
            return {"video_id": "E0ozmU9cJDg", "title": "Metallica - Master of Puppets",
                    "channel": "Metallica - Topic", "duration": 515}

    async def fake_resolve_meta(self, info, video_id):
        return MetaOut(artist="Metallica", track="Master of Puppets",
                       album="Master of Puppets", year="1986")

    import services.metadata as metadata_mod
    monkeypatch.setattr(web_facts, "get_cached_file", no_file)
    monkeypatch.setattr(web_facts, "_get_media_svc", lambda cfg: _StubMedia())
    monkeypatch.setattr(metadata_mod.MetadataService, "resolve", fake_resolve_meta)
    svc = metadata_mod.MetadataService("")  # ключ не нужен: resolve замокан
    ctx = asyncio.run(resolve_track_context(None, svc, "E0ozmU9cJDg"))
    assert ctx == {"artist": "Metallica", "track": "Master of Puppets",
                   "album": "Master of Puppets", "year": "1986"}

    # контекст не собрался совсем -> факт ищем по самому q (оригинальному запросу)
    fact_mocks["ctx"] = None
    with _fact_client(monkeypatch) as c:
        r = c.get("/api/fact", params={"q": "metallica master of puppets",
                                       "video_id": "zzz"})
    assert r.status_code == 200
    call = fact_mocks["sonar_calls"][0]
    assert call["artist"] == ""                       # канонического артиста нет
    assert call["track"] == "metallica master of puppets"  # sonar получает q
    assert fact_mocks["saved"] == []  # сырой q в общий кеш бота не пишем
