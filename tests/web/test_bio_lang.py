"""Тесты био на языке сайта (волна 19, задача владельца «текст о группе —
на языке сайта, как и факт»).

Last.fm wiki отдаёт био по-английски; web/pipeline.py::translate_bio_ru —
веб-копия bot/handler.py::_translate_bio (LLM-перевод через движковый
BothubClient.chat_text, 24ч ин-мемори кеш, ошибка = оригинал). Здесь без
сети: chat_text и каскад метаданных замоканы, BOTHUB_API_KEY непустой
(гвард стоимости: без ключа перевод не оплачивается).
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut
from web import facts as web_facts

# англ. био из Last.fm wiki (типовой вид каскада services/metadata.py)
EN_BIO = ("American thrash metal band from Los Angeles. The band was formed "
          "in 1981 by vocalist/guitarist James Hetfield and drummer Lars Ulrich.")
RU_REPLY = "Американская трэш-метал-группа из Лос-Анджелеса, основана в 1981 году."
VALID_VID = "E0ozmU9cJDg"  # ровно 11 символов [A-Za-z0-9_-]


@pytest.fixture(autouse=True)
def _clear_bio_cache():
    """Модульный кеш переводов живёт на уровне процесса — чистим до/после,
    иначе тесты склеиваются через чужой хит."""
    web_pipeline._bio_tr_cache.clear()
    yield
    web_pipeline._bio_tr_cache.clear()


@pytest.fixture
def llm(monkeypatch):
    """Подмена BothubClient.chat_text: записывает вызовы, отвечает управляемо."""
    state = {"reply": RU_REPLY, "calls": []}

    async def fake_chat_text(self, system, user, max_tokens=600, model=None):
        state["calls"].append({"system": system, "user": user,
                               "max_tokens": max_tokens, "model": model})
        return state["reply"]

    monkeypatch.setattr(web_pipeline.BothubClient, "chat_text", fake_chat_text)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети. MetaOut собирается ЗАНОВО на каждый вызов:
    перевод меняет meta.bio на месте, один общий объект на серию запросов
    ломал бы изоляцию (второй поиск получал бы уже переведённый текст).
    artist управляемо (в.28): смена артиста = другой ключ долговременного
    кеша био meta_artist."""
    state = {"bio": EN_BIO, "artist": "Metallica"}

    async def fake_resolve(self, info, video_id):
        return MetaOut(artist=state["artist"], track="Master of Puppets",
                       album="Master of Puppets", year="1986",
                       bio=state["bio"], artwork_url="https://itunes/x600.jpg")

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return state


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


def _client(monkeypatch, bothub_key="test-key"):
    """Приложение с лестницей выключенной; BOTHUB_API_KEY управляемый —
    гвард translate_bio_ru смотрит именно на него (стоимость LLM)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", bothub_key)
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


# ---------- 1. юнит: определение «англ. био» и сам переводчик ----------

def test_bio_needs_ru():
    """Латиница > кириллицы — переводим; русский текст (даже с латинским
    названием группы), пустоту и текст без латиницы — не трогаем."""
    assert web_pipeline.bio_needs_ru(EN_BIO) is True
    assert web_pipeline.bio_needs_ru("Русская справка о группе Кино.") is False
    # русский текст с латинским именем группы: кириллицы больше — НЕ перевод
    assert web_pipeline.bio_needs_ru(
        "Группа «Кино» Цоя; западная пресса звала их Kino.") is False
    assert web_pipeline.bio_needs_ru("") is False
    assert web_pipeline.bio_needs_ru("1976–1985, Лос-Анджелес") is False  # цифры — не буквы


def test_translate_bio_ru_unit():
    """Перевод через стаб LLM, кеш 24ч по hash(bio), русский вход — мимо LLM."""
    class _Stub:
        def __init__(self):
            self.calls = []

        async def chat_text(self, system, user, max_tokens=600, model=None):
            self.calls.append(user)
            return "Перевод."

    stub = _Stub()
    assert asyncio.run(web_pipeline.translate_bio_ru(stub, EN_BIO)) == "Перевод."
    # повтор того же био — из кеша, модель не зовётся
    assert asyncio.run(web_pipeline.translate_bio_ru(stub, EN_BIO)) == "Перевод."
    assert stub.calls == [EN_BIO]
    # уже русский текст не доходит до модели
    ru = "Русская справка."
    assert asyncio.run(web_pipeline.translate_bio_ru(stub, ru)) == ru
    assert stub.calls == [EN_BIO]


def test_translate_bio_ru_prompt_is_bot_copy():
    """Промпт — дословная копия bot/handler.py::_translate_bio (каналы бота
    и сайта расходятся только источником lang), модель основная, не sonar."""
    class _Stub:
        def __init__(self):
            self.calls = []

        async def chat_text(self, system, user, max_tokens=600, model=None):
            self.calls.append({"system": system, "user": user,
                               "max_tokens": max_tokens, "model": model})
            return RU_REPLY

    stub = _Stub()
    out = asyncio.run(web_pipeline.translate_bio_ru(stub, EN_BIO))
    assert out == RU_REPLY
    (call,) = stub.calls
    assert call["system"] == (
        "Ты переводчик музыкальных справок. Переведи текст на русский язык. "
        "Имена, названия треков и альбомов оставь в оригинале. "
        "Верни только перевод, без комментариев.")
    assert call["user"] == EN_BIO
    assert call["max_tokens"] == 550   # в.27, п.8: 400 -> 550 под потолок био 900
    assert call["model"] is None       # основная модель движка, не sonar


# ---------- 2. /api/search: bio на языке запроса ----------

def test_search_ru_translates_bio(monkeypatch, engine, card_meta, llm):
    """lang=ru (дефолт): англ. био Last.fm уходит в карточку переведённым."""
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica"}).json()
    assert body["status"] == "ok"
    assert body["card"]["bio"] == RU_REPLY
    assert len(llm["calls"]) == 1


def test_search_en_keeps_english_bio(monkeypatch, engine, card_meta, llm):
    """lang=en: био как есть (Last.fm wiki и так английский), LLM не зовём."""
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica", "lang": "en"}).json()
    assert body["card"]["bio"] == EN_BIO
    assert llm["calls"] == []


def test_search_ru_bio_already_russian_no_llm(monkeypatch, engine, card_meta, llm):
    """Уже русское био (рунет-артисты) не греет LLM даже на ru-сайте."""
    card_meta["bio"] = "Легендарная ленинградская рок-группа."
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "kino"}).json()
    assert body["card"]["bio"] == "Легендарная ленинградская рок-группа."
    assert llm["calls"] == []


def test_search_no_llm_key_no_translation(monkeypatch, engine, card_meta, llm):
    """BOTHUB_API_KEY пуст (стенд/тесты): перевод не оплачиваем — оригинал."""
    with _client(monkeypatch, bothub_key="") as c:
        body = c.get("/api/search", params={"q": "metallica"}).json()
    assert body["card"]["bio"] == EN_BIO
    assert llm["calls"] == []


def test_search_llm_failure_keeps_original(monkeypatch, engine, card_meta, llm):
    """Сбой/пустой ответ модели — честная деградация оригиналом (как у бота)."""
    llm["reply"] = None
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica"}).json()
    assert body["card"]["bio"] == EN_BIO


def test_search_translation_cached_between_searches(monkeypatch, engine, card_meta, llm):
    """Кеш переводов (24ч, hash(bio)): два ЖИВЫХ поиска (разные q — мимо
    кеша поиска) с одним био платят за перевод один раз."""
    with _client(monkeypatch) as c:
        first = c.get("/api/search", params={"q": "metallica one"}).json()
        second = c.get("/api/search", params={"q": "metallica two"}).json()
    assert first["card"]["bio"] == second["card"]["bio"] == RU_REPLY
    assert len(llm["calls"]) == 1


def test_search_bio_translation_timeout_falls_back(monkeypatch, engine, card_meta, llm):
    """Таймаут перевода (_BIO_TR_TIMEOUT_SEC) не тянет бюджет поиска:
    waited_for превысил — карточка с оригиналом, без ошибки наружу."""
    async def slow(self, system, user, max_tokens=600, model=None):
        await asyncio.sleep(0.3)
        return RU_REPLY

    monkeypatch.setattr(web_pipeline.BothubClient, "chat_text", slow)
    monkeypatch.setattr(web_pipeline, "_BIO_TR_TIMEOUT_SEC", 0.05)
    with _client(monkeypatch) as c:
        body = c.get("/api/search", params={"q": "metallica"}).json()
    assert body["status"] == "ok" and body["card"]["bio"] == EN_BIO


def test_search_long_translated_bio_clamped_900(monkeypatch, engine, card_meta, llm):
    """Потолок bio 900 (в.27, п.8 владельца: +300, было 600/в.19 240): длинный
    перевод режем по последнему пробелу + «…»; до 900 — проходит целиком."""
    llm["reply"] = "слово " * 200  # 1200 символов переведённого био
    with _client(monkeypatch) as c:
        bio = c.get("/api/search", params={"q": "long bio"}).json()["card"]["bio"]
    assert len(bio) <= 901 and bio.endswith("…") and not bio.endswith("о …")
    # короткий перевод — без обрезки вовсе. в.28: перевод первой половины
    # куплен и лежит не только в L1 (24ч, hash(bio)), но и в долговременном
    # meta_artist — чистим L1 и берём ДРУГОГО артиста с другим био и новым
    # video_id (meta_track карточки), иначе слой в.28 честно отдаст длинный
    web_pipeline._bio_tr_cache.clear()
    card_meta["artist"] = "Nirvana"
    card_meta["bio"] = ("American rock band from Aberdeen, Washington, "
                        "formed in 1987.")
    engine["out"] = _out(candidates=[Candidate(
        "shortbio0001", "Nirvana - About a Girl", "Nirvana - Topic",
        515, 1000, 0.9, source="youtube")], best_index=0)
    llm["reply"] = "Короткая справка."
    with _client(monkeypatch) as c2:
        bio2 = c2.get("/api/search", params={"q": "short bio"}).json()["card"]["bio"]
    assert bio2 == "Короткая справка."


# ---------- 3. SSE-путь: lang доезжает и через /api/search/stream ----------

def test_search_stream_ru_translates_bio(monkeypatch, engine, card_meta, llm):
    text = None
    with _client(monkeypatch) as c:
        text = c.get("/api/search/stream",
                     params={"q": "metallica stream", "lang": "ru"}).text
    result = _sse_result(text)
    assert result["status"] == "ok" and result["card"]["bio"] == RU_REPLY
    assert len(llm["calls"]) == 1


# ---------- 4. /api/resolve: био локализуется ДО кеша карточки ----------

def test_resolve_ru_translates_bio_and_cache_keeps_lang_split(
        monkeypatch, resolve_mocks, card_meta, llm):
    """resolve с lang=ru переводит био; кеш resolve_cache хранит ru и en
    раздельно (ключ video_id+lang): у каждого языка своя карточка, повтор
    ru — бесплатный хит с уже переведённым био, LLM платится один раз."""
    with _client(monkeypatch) as c:
        ru1 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "ru"})
        en1 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "en"})
        assert ru1.status_code == en1.status_code == 200
        assert ru1.json()["card"]["bio"] == RU_REPLY     # переведено
        assert en1.json()["card"]["bio"] == EN_BIO       # оригинал для en
        assert "x-cache" not in ru1.headers and "x-cache" not in en1.headers
        ru2 = c.post("/api/resolve", json={"video_id": VALID_VID, "lang": "ru"})
        assert ru2.headers["x-cache"] == "hit"
        assert ru2.json()["card"]["bio"] == RU_REPLY     # из кеша, перевод сохранился
    # en не переводится вовсе: единственный оплаченный вызов — первый ru
    assert len(llm["calls"]) == 1
    # движок ходил дважды: ru и en жили в кеше раздельно
    assert len(resolve_mocks["extract_calls"]) == 2
