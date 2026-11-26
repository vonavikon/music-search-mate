"""Тесты кеша точных повторов поиска (web/search_cache.py, ЭТАП 1 концепта).

Без сети: движок замокан (как в test_api.py), SQLite кеша уходит в
WEB_DATA_DIR каждого теста (conftest). Юнит-тесты хранилища пишут в
tmp_path напрямую. Сырые строки таблицы проверяются через отдельное
aiosqlite-соединение (WAL разрешает читателя при открытом писателе).
"""
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import aiosqlite
import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web.search_cache import (SearchCache, cache_key, is_cacheable_response,
                              normalize_query)


def _cand(vid="abc12345678", title="Artist - Track", channel="Artist - Topic",
          duration=240, views=1000, score=0.9, source="youtube"):
    return Candidate(vid, title, channel, duration, views, score, source=source)


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates: считает вызовы, возвращает заготовку."""
    state = {"out": _out(), "raise": None, "calls": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"].append({"description": description})
        if state["raise"] is not None:
            raise state["raise"]
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети."""
    async def fake_resolve(self, info, video_id):
        return None

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return None


@pytest.fixture
def client(monkeypatch):
    """Приложение без ключей и без часовых лимитов (кеш-изоляция — WEB_DATA_DIR)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    # вся лестница выключена: дефолты 3/ч (стандарт «3 запроса максимум»)
    # мешали бы тестам с несколькими разными поисками
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    with TestClient(app) as c:
        yield c


def _db_file() -> Path:
    return Path(os.environ["WEB_DATA_DIR"]) / "search-cache.db"


async def _raw_rows() -> list:
    async with aiosqlite.connect(_db_file()) as db:
        async with db.execute(
                "SELECT key, lang, hits, response_json FROM search_cache") as cur:
            return await cur.fetchall()


def _sse_events(text: str) -> list:
    """Типовые события старого контракта. Именованные кадры очереди
    кандидатов (event: cand, живая очередь обложек) — отдельный канал:
    их data не имеет "type" и сюда не попадает."""
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        if lines and lines[0].startswith("event: "):
            continue  # именованный кадр (cand) — не типовое событие
        events.extend(json.loads(line[len("data: "):])
                      for line in lines if line.startswith("data: "))
    return events


# ---------- юнит: хранилище ----------

def test_put_get_roundtrip(tmp_path):
    """put/get: ответ возвращается целиком; per-request поля не хранятся."""
    cache = SearchCache(tmp_path / "c.db")
    resp = {"status": "ok", "card": {"video_id": "x"}, "finalists": [],
            "took_ms": 1234, "remaining": 7}

    async def flow():
        await cache.put("k1", "ru", resp)
        got1 = await cache.get("k1")
        got2 = await cache.get("k1")
        await cache.aclose()
        return got1, got2

    got1, got2 = asyncio.run(flow())
    # took_ms/remaining — per-request, в кеше их нет; остальное дословно
    assert got1 == {"status": "ok", "card": {"video_id": "x"}, "finalists": []}
    assert got2 == got1
    # промах по незнакомому ключу
    assert asyncio.run(SearchCache(tmp_path / "c.db").get("nope")) is None


def test_ttl_expired_is_miss(tmp_path):
    """Запись старше TTL (30 дней) — промах, строка удаляется лениво."""
    cache = SearchCache(tmp_path / "c.db", ttl_days=30)

    async def flow():
        await cache.put("k1", "ru", {"status": "ok"})
        # сдвигаем created_ts на 31 день назад напрямую в таблице
        async with aiosqlite.connect(tmp_path / "c.db") as db:
            await db.execute(
                "UPDATE search_cache SET created_ts = ?", (time.time() - 31 * 86400,))
            await db.commit()
        got = await cache.get("k1")
        async with aiosqlite.connect(tmp_path / "c.db") as db:
            async with db.execute("SELECT COUNT(*) FROM search_cache") as cur:
                n = (await cur.fetchone())[0]
        await cache.aclose()
        return got, n

    got, n = asyncio.run(flow())
    assert got is None
    assert n == 0  # истёкшая строка удалена, а не отдана


def test_hits_increment(tmp_path):
    """Каждый хит инкрементирует hits (счётчик полезности кеша)."""
    cache = SearchCache(tmp_path / "c.db")

    async def flow():
        await cache.put("k1", "ru", {"status": "ok"})
        for _ in range(3):
            await cache.get("k1")
        async with aiosqlite.connect(tmp_path / "c.db") as db:
            async with db.execute("SELECT hits FROM search_cache") as cur:
                hits = (await cur.fetchone())[0]
        await cache.aclose()
        return hits

    assert asyncio.run(flow()) == 3


def test_normalize_key_variants():
    """Нормализация ключа: регистр, двойные пробелы, ё, хвостовая пунктуация."""
    assert normalize_query("Depeche Mode  ENJOY…") == "depeche mode enjoy"
    assert cache_key("Depeche Mode  ENJOY…", "ru") == cache_key("depeche mode enjoy", "ru")
    assert cache_key("Ёлка зелёная", "ru") == cache_key("елка зеленая", "ru")
    assert cache_key("наслаждайся тишиной!.", "ru") == cache_key("наслаждайся тишиной", "ru")
    # lang входит в ключ: ru и en — разные записи
    assert cache_key("metallica", "ru") != cache_key("metallica", "en")


def test_cache_key_schema_version():
    """Версия схемы в материале ключа (этап 1): текущий ключ ОТЛИЧАЕТСЯ от
    старого формата (sha256 без версии) и остаётся голым sha256-hex: строки
    разных поколений в таблице неотличимы, поэтому чистки старых нет."""
    old = hashlib.sha256(
        f"{normalize_query('metallica one')}|ru".encode("utf-8")).hexdigest()
    new = cache_key("metallica one", "ru")
    assert new != old  # бамп схемы сменил ключ: старые записи недостижимы
    assert len(new) == len(old) == 64
    assert all(c in "0123456789abcdef" for c in new + old)
    # нормализация поверх прежняя: версионирование не сломало схлопывание
    assert cache_key("  Metallica  ONE… ", "ru") == new


def test_old_generation_row_isolated(tmp_path):
    """Изолированность поколений: строка под СТАРЫМ ключом (sha256 без
    версии схемы, приведённая напрямую в sqlite) НЕ читается через текущий
    cache_key; чистки/миграции её нет (TTL снесёт сам), свежий ответ пишется
    рядом под другим ключом."""
    cache = SearchCache(tmp_path / "c.db")
    q, lang = "daft punk", "en"
    old_key = hashlib.sha256(
        f"{normalize_query(q)}|{lang}".encode("utf-8")).hexdigest()

    async def flow():
        # put создаёт файл/схему; прямым UPDATE переводим ключ строки в
        # старый формат: как запись, оставшуюся от поколения до бампа
        await cache.put(cache_key(q, lang), lang, {"status": "ok"})
        async with aiosqlite.connect(tmp_path / "c.db") as db:
            await db.execute("UPDATE search_cache SET key=?", (old_key,))
            await db.commit()
        got = await cache.get(cache_key(q, lang))  # ключ текущего поколения
        await cache.put(cache_key(q, lang), lang, {"status": "ok"})
        async with aiosqlite.connect(tmp_path / "c.db") as db:
            async with db.execute(
                    "SELECT key FROM search_cache") as cur:
                keys = {r[0] for r in await cur.fetchall()}
        await cache.aclose()
        return got, keys

    got, keys = asyncio.run(flow())
    assert got is None  # старая запись недостижима: повтор уйдёт живым путём
    # сирота не снесена и не перезаписана; новый ключ лёг рядом
    assert keys == {old_key, cache_key(q, lang)}


def test_is_cacheable_statuses():
    """Кешируем ok/clarify/pick_list; НЕ кешируем degraded/blocked/empty
    и ответы с budget_exhausted (деньги кончились — не результат поиска)."""
    for status in ("ok", "clarify", "pick_list"):
        assert is_cacheable_response({"status": status}) is True
    for status in ("degraded", "blocked", "empty"):
        assert is_cacheable_response({"status": status}) is False
    assert is_cacheable_response({"status": "ok", "budget_exhausted": True}) is False
    assert is_cacheable_response(None) is False


# ---------- интеграция: /api/search ----------

def test_search_repeat_cache_true(client, engine, card_meta):
    """Повтор того же запроса (иной поверхностной формой) — cache:true,
    движок вызван один раз, карточка та же, took_ms реальный."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    first = client.get("/api/search", params={"q": "metallica one"}).json()
    # «ТУТ ЖЕ» запрос иначе записан: NFKC+lower+пунктуация дают один ключ
    second = client.get("/api/search", params={"q": "  Metallica  ONE… "}).json()
    assert first["status"] == "ok" and "cache" not in first
    assert second["cache"] is True
    assert second["card"] == first["card"]
    assert isinstance(second["took_ms"], int) and second["took_ms"] >= 0
    assert len(engine["calls"]) == 1  # тяжёлый путь — ровно один раз


def test_context_and_exclude_bypass_cache(client, engine, card_meta):
    """context/exclude — всегда мимо кеша (уточнения и «Не то» живые),
    даже если чистый поиск уже закеширован."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    client.get("/api/search", params={"q": "daft punk"})           # закеширован
    with_ctx = client.get("/api/search", params={"q": "daft punk", "context": "вчера"})
    with_excl = client.get("/api/search", params={"q": "daft punk",
                                                  "exclude": "aaaaaaaaaa1"})
    assert with_ctx.status_code == 200 and with_excl.status_code == 200
    assert "cache" not in with_ctx.json() and "cache" not in with_excl.json()
    assert len(engine["calls"]) == 3  # все три прошли в движок


def test_degraded_blocked_not_cached(client, engine, card_meta):
    """degraded/blocked не пишутся: каждый повтор идёт в движок заново."""
    engine["out"] = _out(candidates=[_cand(vid="d1")], best_index=0, degraded=True)
    d1 = client.get("/api/search", params={"q": "beatles"}).json()
    d2 = client.get("/api/search", params={"q": "beatles"}).json()
    assert d1["status"] == "degraded" and "cache" not in d2
    engine["out"] = _out(block="drugs")
    b1 = client.get("/api/search", params={"q": "запрещённое"}).json()
    b2 = client.get("/api/search", params={"q": "запрещённое"}).json()
    assert b1["status"] == "blocked" and "cache" not in b2
    assert len(engine["calls"]) == 4  # ни один ответ не взят из кеша


def test_lang_separate_entries(client, engine, card_meta):
    """ru и en — разные ключи: два живых поиска, дальше у каждого свой хит."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    ru1 = client.get("/api/search", params={"q": "metallica", "lang": "ru"}).json()
    en1 = client.get("/api/search", params={"q": "metallica", "lang": "en"}).json()
    ru2 = client.get("/api/search", params={"q": "metallica", "lang": "ru"}).json()
    en2 = client.get("/api/search", params={"q": "metallica", "lang": "en"}).json()
    assert "cache" not in ru1 and "cache" not in en1
    assert ru2["cache"] is True and en2["cache"] is True
    assert len(engine["calls"]) == 2
    rows = asyncio.run(_raw_rows())
    assert len(rows) == 2
    assert {r[1] for r in rows} == {"ru", "en"}  # lang хранится раздельно
    assert rows[0][0] != rows[1][0]              # ключи разные


def test_old_generation_row_not_masking_engine(client, engine, card_meta):
    """Ревью этапа 1: старый ok-ответ (ключ БЕЗ версии схемы, до
    сценарного движка) НЕ маскирует новый движок: повтор того же запроса
    уходит в движок, свежая запись пишется под версионируемый ключ,
    сирота старого поколения остаётся до TTL."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    q, lang = "generation gap", "ru"
    old_key = hashlib.sha256(
        f"{normalize_query(q)}|{lang}".encode("utf-8")).hexdigest()
    first = client.get("/api/search", params={"q": q, "lang": lang}).json()

    async def to_old_generation():
        # ключ единственной строки ведём к старому формату: запись
        # «сделана» до бампа схемы
        async with aiosqlite.connect(_db_file()) as db:
            await db.execute("UPDATE search_cache SET key=?", (old_key,))
            await db.commit()

    asyncio.run(to_old_generation())
    second = client.get("/api/search", params={"q": q, "lang": lang}).json()
    third = client.get("/api/search", params={"q": q, "lang": lang}).json()

    assert first["status"] == "ok" and "cache" not in first
    assert "cache" not in second      # живой путь: старая сирота не прочитана
    assert third["cache"] is True     # свежая запись нового поколения читается
    assert len(engine["calls"]) == 2  # старый ok движок НЕ замаскировал
    rows = asyncio.run(_raw_rows())
    assert len(rows) == 2             # сирота не снесена: чистки/миграций нет
    assert {r[0] for r in rows} == {old_key, cache_key(q, lang)}


def test_cache_hit_free_no_limit_slot(monkeypatch, engine, card_meta):
    """Хит НЕ тратит слот лестницы: после повтора остаток не уменьшился."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "2")
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with TestClient(web_app.create_app()) as c:
        first = c.get("/api/search", params={"q": "a"})
        repeat = c.get("/api/search", params={"q": "a"})   # хит — бесплатно
        other = c.get("/api/search", params={"q": "b"})    # 2-й слот ещё жив
        third = c.get("/api/search", params={"q": "c"})    # слотов больше нет
    assert [r.status_code for r in (first, repeat, other, third)] == [200, 200, 200, 429]
    assert repeat.json()["cache"] is True
    # remaining после повтора не уменьшился: хит слот не сжёг
    assert first.json()["remaining"] == 1
    assert repeat.json()["remaining"] == 1
    assert other.json()["remaining"] == 0


# ---------- интеграция: SSE ----------

def test_sse_repeat_stage_and_cache(client, engine, card_meta):
    """SSE-повтор (волна 13): стадия «Из кеша» пользователю НЕ показывается
    (владелец просил убрать) — хит = одно-единственное событие result с
    cache:true; движок вызван один раз."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    first = _sse_events(
        client.get("/api/search/stream", params={"q": "nin", "lang": "ru"}).text)
    second = _sse_events(
        client.get("/api/search/stream", params={"q": "nin", "lang": "ru"}).text)
    types = [e["type"] for e in first]
    # живой путь: стадии/track + терминальный result
    assert "result" in types and types[-1] == "result"
    assert "cache" not in first[-1]
    # хит: ровно ОДНО событие — готовый результат, никаких стадий и track
    assert len(second) == 1
    assert second[0]["type"] == "result" and second[0]["cache"] is True
    assert isinstance(second[0]["took_ms"], int)
    assert len(engine["calls"]) == 1
    # EN-повтор другого запроса: тоже без стадии
    client.get("/api/search/stream", params={"q": "tool", "lang": "en"})
    en = _sse_events(
        client.get("/api/search/stream", params={"q": "tool", "lang": "en"}).text)
    assert len(en) == 1 and en[0]["type"] == "result"


def test_sse_track_event_before_result(client, engine, card_meta):
    """Волна 15 («звук с начала загрузки карточки»): живой поиск шлёт
    track-событие с video_id лучшего ДО result (фронт по нему греет буфер
    /api/stream). Поля: video_id + title победителя; после result — ничего.
    Кеш-хит track НЕ шлёт (данных раньше result нет)."""
    engine["out"] = _out(candidates=[_cand(vid="trk12345678", title="Artist - Song")],
                         best_index=0)
    events = _sse_events(
        client.get("/api/search/stream", params={"q": "unique track q"}).text)
    types = [e["type"] for e in events]
    assert "track" in types, f"track-событие пропало: {types}"
    i_track = types.index("track")
    i_result = types.index("result")
    assert i_track < i_result, "track обязан приходить ДО result"
    tr = events[i_track]
    assert tr["video_id"] == "trk12345678"
    assert tr["title"] == "Artist - Song"
    # карточка в result — тот же трек
    assert events[i_result]["card"]["video_id"] == "trk12345678"
    # повтор из кеша: одно result, track нет
    repeat = _sse_events(
        client.get("/api/search/stream", params={"q": "unique track q"}).text)
    assert [e["type"] for e in repeat] == ["result"] and repeat[0]["cache"] is True


def test_sse_track_prewarms_audio(monkeypatch, engine, card_meta):
    """Волна 15: вместе с track-событием сервер фоном греет аудиофайл
    (media.prepare(video_id)) — холодный yt-dlp уходит с пути первого
    звука. По умолчанию тесты держат WEB_AUDIO_PREWARM=0 (conftest), здесь
    включаем точечно и подменяем prepare счётчиком (без сети)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_AUDIO_PREWARM", "1")
    calls = []

    app = web_app.create_app()

    async def fake_prepare(vid):
        calls.append(vid)

    with TestClient(app) as c:
        app.state.media.prepare = fake_prepare
        engine["out"] = _out(candidates=[_cand(vid="pw123456789")], best_index=0)
        events = _sse_events(
            c.get("/api/search/stream", params={"q": "prewarm q"}).text)
        assert any(e["type"] == "track" and e["video_id"] == "pw123456789"
                   for e in events)
        # фоновая задача асинхронна: даём циклу портала догнать её
        deadline = time.time() + 2.0
        while time.time() < deadline and "pw123456789" not in calls:
            time.sleep(0.02)
    assert calls == ["pw123456789"]
