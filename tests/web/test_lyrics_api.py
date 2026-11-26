"""Тесты волны 28: /api/lyrics (LRCLIB + негативный кеш), интеграция
web/meta_cache.py в каскад карточки/био/факты и аудио-пул популярных
(web/media.py). Без сети: LRCLIB, движок поиска, каскад Last.fm/iTunes,
sonar и скачивание аудио замоканы; БД meta-cache — в WEB_DATA_DIR каждого
теста (conftest), сырые строки проверяются отдельным aiosqlite-соединением
(как test_meta_cache.py — WAL разрешает читателя при открытом писателе).
"""
import asyncio
import json
import os
import time
from types import SimpleNamespace

import aiosqlite
import pytest
from fastapi.testclient import TestClient

import services.media as svc_media
import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut, MetadataService
from web import facts as web_facts
from web.meta_cache import MetaCache

VID = "abc12345678"   # video_id кандидата в engine-моке (11 символов)
POOL_VID = "poolvid00001"  # id для стрим-теста (валидный [A-Za-z0-9_-])

EN_BIO = ("American thrash metal band from Los Angeles. The band was formed "
          "in 1981 by vocalist/guitarist James Hetfield and drummer Lars Ulrich.")
RU_REPLY = "Американская трэш-метал-группа из Лос-Анджелеса, основана в 1981 году."


# ---------- заготовки ----------

def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[Candidate(VID, "Metallica - One",
                                      "Metallica - Topic", 515, 1000, 0.9,
                                      source="youtube")], best_index=0,
                confidence="high")
    base.update(kw)
    return SearchOut(**base)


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
def card_meta(monkeypatch):
    """Каскад Last.fm/iTunes без сети; MetaOut собирается ЗАНОВО на каждый
    вызов (перевод меняет bio на месте) и считает вызовы."""
    state = {"calls": 0, "bio": "Американская трэш-метал-группа."}

    async def fake_resolve(self, info, video_id):
        state["calls"] += 1
        return MetaOut(artist="Metallica", track="One",
                       album="...And Justice for All", year="1988",
                       bio=state["bio"], artwork_url="https://itunes/x600.jpg")

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return state


@pytest.fixture
def album(monkeypatch):
    """Подмена album_tracks (Last.fm album.getInfo): считает вызовы."""
    calls = []

    async def fake_album_tracks(self, artist, album_name):
        calls.append((artist, album_name))
        return [{"rank": 1, "name": "Blackened", "duration": 296},
                {"rank": 2, "name": "...And Justice for All", "duration": 515}]

    monkeypatch.setattr(MetadataService, "album_tracks", fake_album_tracks)
    return calls


@pytest.fixture
def llm(monkeypatch):
    """Подмена BothubClient.chat_text (перевод био): считает вызовы."""
    state = {"reply": RU_REPLY, "calls": []}

    async def fake_chat_text(self, system, user, max_tokens=600, model=None):
        state["calls"].append(user)
        return state["reply"]

    monkeypatch.setattr(web_pipeline.BothubClient, "chat_text", fake_chat_text)
    return state


@pytest.fixture
def lrclib(monkeypatch):
    """Подмена web.app._lrclib_get (сеть LRCLIB): считает вызовы; reply —
    {'status': 200, 'synced', 'plain'} | {'status': 404} | None (сбой)."""
    state = {"reply": {"status": 200, "synced": "[00:12.50] строка",
                       "plain": "строка"}, "calls": []}

    async def fake_get(http, artist, track, duration):
        state["calls"].append({"artist": artist, "track": track,
                               "duration": duration})
        return state["reply"]

    monkeypatch.setattr(web_app, "_lrclib_get", fake_get)
    return state


@pytest.fixture
def fact_mocks(monkeypatch):
    """Подмена факт-слоя (как test_facts.py); кеш БОТА всегда промах —
    метой выступает новый слой meta_fact."""
    state = {
        "ctx": {"artist": "Metallica", "track": "One",
                "album": "...And Justice for All", "year": "1988"},
        "sonar_calls": [],
        "sonar_reply": "Альбом записан в Копенгагене, продюсер Флемминг Расмулсен.",
    }

    async def fake_resolve(cfg, metadata, video_id):
        return state["ctx"]

    async def fake_get_cached(artist, track, lang):
        return None  # кеш бота пуст: честный промах

    async def fake_save_cached(artist, track, lang, fact):
        pass

    async def fake_sonar(bothub, artist, track, album="", year="", lang="ru", trace=None):
        state["sonar_calls"].append({"artist": artist, "track": track})
        return state["sonar_reply"]

    monkeypatch.setattr(web_facts, "resolve_track_context", fake_resolve)
    monkeypatch.setattr(web_facts, "get_cached_fact", fake_get_cached)
    monkeypatch.setattr(web_facts, "save_cached_fact", fake_save_cached)
    monkeypatch.setattr(web_facts, "sonar_track_fact", fake_sonar)
    return state


@pytest.fixture
def media_engine(monkeypatch, tmp_path):
    """Подмена MediaService.download_audio (как test_web_media.py)."""
    state = {"calls": 0}

    async def fake_download(self, url, on_progress=None):
        state["calls"] += 1
        dl_dir = tmp_path / "dl_x"
        dl_dir.mkdir(exist_ok=True)
        f = dl_dir / "track.m4a"
        f.write_bytes(bytes(range(256)) * 20)
        vid = url.rsplit("=", 1)[-1]
        return (str(f), None, {"id": vid, "channel": "Metallica - Topic",
                               "title": "Metallica - One"})

    monkeypatch.setattr("services.media.MediaService.download_audio", fake_download)
    return state


@pytest.fixture(autouse=True)
def _clear_bio_l1():
    """Ин-мемори L1 переводов живёт на уровне процесса — чистим до/после."""
    web_pipeline._bio_tr_cache.clear()
    yield
    web_pipeline._bio_tr_cache.clear()


def _client(monkeypatch, tmp_path, **env):
    """Приложение с лестницей выключенной, кешем медиа в tmp и без чистки."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_MEDIA_CACHE_DIR": str(tmp_path / "web-media"),
            "WEB_CLEANUP_INTERVAL_SEC": "0"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app())


def _meta_db_path(tmp_path):
    return tmp_path / "web-data" / "meta-cache.db"


def _meta_fetchone(tmp_path, sql: str, params=()):
    """Сырое чтение meta-cache.db отдельным соединением (WAL читателя)."""
    async def q():
        async with aiosqlite.connect(_meta_db_path(tmp_path)) as db:
            async with db.execute(sql, params) as cur:
                return await cur.fetchone()
    return asyncio.run(q())


# ---------- 1. /api/lyrics: фронт-контракт ----------

def test_lyrics_found_true_and_cached(monkeypatch, tmp_path, lrclib):
    """200 от LRCLIB -> found:true с synced/plain/provider; запись в meta:
    повтор — тот же ответ без сети (кеш-хит бесплатен)."""
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/lyrics", params={"artist": "Metallica",
                                          "track": "One", "duration": 267})
        r2 = c.get("/api/lyrics", params={"artist": "Metallica",
                                          "track": "One"})
    assert r1.status_code == r2.status_code == 200
    assert r1.headers["cache-control"] == "public, max-age=86400"
    body = r1.json()
    assert body == {"found": True, "synced": "[00:12.50] строка",
                    "plain": "строка", "provider": "lrclib"}
    assert r2.json() == body
    assert len(lrclib["calls"]) == 1          # повтор — из кеша
    assert lrclib["calls"][0]["duration"] == 267  # длительность едет в LRCLIB
    row = _meta_fetchone(tmp_path, "SELECT synced_lrc, plain, provider, "
                                   "duration_sec FROM meta_lyrics")
    assert row == ("[00:12.50] строка", "строка", "lrclib", 267)


def test_lyrics_404_negative_cache(monkeypatch, tmp_path, lrclib):
    """404 -> found:false + негативная запись: повтор НЕ идёт в сеть."""
    lrclib["reply"] = {"status": 404}
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/lyrics", params={"artist": "Nirvana", "track": "Polly"})
        r2 = c.get("/api/lyrics", params={"artist": "Nirvana", "track": "Polly"})
    assert r1.status_code == r2.status_code == 200
    assert r1.json() == {"found": False}
    assert r1.headers["cache-control"] == "public, max-age=86400"
    assert r2.json() == {"found": False}
    assert len(lrclib["calls"]) == 1          # негативный кеш: сети нет
    row = _meta_fetchone(tmp_path, "SELECT provider FROM meta_lyrics")
    assert row[0] == "none"


def test_lyrics_network_fail_no_negative_record(monkeypatch, tmp_path, lrclib):
    """Сетевой сбой: found:false БЕЗ записи и БЕЗ браузерного кеша —
    следующий запрос снова идёт в сеть (сбой != отсутствие лирики)."""
    lrclib["reply"] = None
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/lyrics", params={"artist": "A", "track": "B"})
        r2 = c.get("/api/lyrics", params={"artist": "A", "track": "B"})
    assert r1.status_code == r2.status_code == 200
    assert r1.json() == {"found": False}
    assert "cache-control" not in r1.headers   # клиент может повторить сразу
    assert len(lrclib["calls"]) == 2           # записи нет — каждый раз в сеть
    row = _meta_fetchone(tmp_path, "SELECT COUNT(*) FROM meta_lyrics")
    assert row[0] == 0


def test_lyrics_validation_422(monkeypatch, tmp_path, lrclib):
    """Невалидные параметры — 422 до кеша/лимита/сети: пустой артист,
    длиннее 150, Cf-символы (ZWSP/RLM), duration вне 0..3600."""
    with _client(monkeypatch, tmp_path) as c:
        cases = [
            {"artist": "", "track": "One"},                      # пустой
            {"artist": "   ", "track": "One"},                   # пробелы
            {"artist": "a" * 151, "track": "One"},               # >150
            {"artist": "AB\u200bC", "track": "One"},             # ZWSP (Cf)
            {"artist": "Metallica", "track": "One\u200f"},       # RLM (Cf)
            {"artist": "Metallica", "track": "One", "duration": 9999},
            {"artist": "Metallica", "track": "One", "duration": -5},
        ]
        codes = [c.get("/api/lyrics", params=p).status_code for p in cases]
    assert codes == [422] * len(cases)
    assert lrclib["calls"] == []
    # границы duration валидны: 0 и 3600 проходят до LRCLIB (мок)
    with _client(monkeypatch, tmp_path) as c2:
        ok0 = c2.get("/api/lyrics", params={"artist": "X", "track": "Y",
                                            "duration": 0})
        ok3600 = c2.get("/api/lyrics", params={"artist": "X", "track": "Y2",
                                               "duration": 3600})
    assert ok0.status_code == 200 and ok3600.status_code == 200


def test_lyrics_rate_limit_61st_per_ip(monkeypatch, tmp_path, lrclib):
    """Лимит 60/час на IP: 60 живых промахов проходят, 61-й — 429."""
    lrclib["reply"] = None  # без записей — каждый запрос живой
    with _client(monkeypatch, tmp_path,
                 WEB_LYRICS_RATE_LIMIT_PER_HOUR="60") as c:
        codes = [c.get("/api/lyrics", params={"artist": "A", "track": "T"})
                 .status_code for _ in range(61)]
    assert codes[:60] == [200] * 60
    assert codes[60] == 429
    assert len(lrclib["calls"]) == 60          # 61-й в сеть не пошёл


# ---------- 2. каскад карточки: meta.get_track/put_track ----------

def test_cascade_puts_track_second_search_skips_lastfm(
        monkeypatch, tmp_path, engine, card_meta, album):
    """Живой каскад пишет meta_track; второй поиск того же трека строит
    карточку ИЗ КЕША — Last.fm/iTunes (resolve) и album.getInfo не зовутся."""
    with _client(monkeypatch, tmp_path) as c:
        b1 = c.get("/api/search", params={"q": "metallica one"}).json()
        b2 = c.get("/api/search", params={"q": "metallica two"}).json()
    assert b1["status"] == b2["status"] == "ok"
    assert b2["card"] == b1["card"]              # та же карточка без каскада
    assert b1["card"]["tracks"][0] == {"n": 1, "t": "Blackened", "d": 296}
    assert card_meta["calls"] == 1               # каскад — ровно один раз
    assert album == [("Metallica", "...And Justice for All")]  # и треклист
    row = _meta_fetchone(tmp_path,
                         "SELECT base_json, tracks_json FROM meta_track "
                         "WHERE video_id=?", (VID,))
    base = json.loads(row[0])
    assert base["artist"] == "Metallica"
    assert base["artwork_url"] == "https://itunes/x600.jpg"
    assert json.loads(row[1])[0]["t"] == "Blackened"  # треклист дописан


def test_translate_bio_ru_persistent_layer(tmp_path):
    """Юнит: перевод пишется в meta_artist('ru') и переживает сброс L1 —
    второй перевод не платит LLM (новый stub, сеть запрещена)."""
    meta = MetaCache(tmp_path)

    class _Stub:
        def __init__(self):
            self.calls = []

        async def chat_text(self, system, user, max_tokens=600, model=None):
            self.calls.append(user)
            return RU_REPLY

    stub = _Stub()
    out = asyncio.run(web_pipeline.translate_bio_ru(
        stub, EN_BIO, artist="Metallica", meta=meta))
    assert out == RU_REPLY and stub.calls == [EN_BIO]
    stored = asyncio.run(meta.get_bio("Metallica"))
    assert stored == {"en": None, "ru": RU_REPLY}

    class _Forbidden:  # LLM запрещён: ответ обязан прийти из meta
        async def chat_text(self, *a, **kw):
            raise AssertionError("L2 miss: LLM не должен зваться")

    web_pipeline._bio_tr_cache.clear()          # «рестарт процесса»
    again = asyncio.run(web_pipeline.translate_bio_ru(
        _Forbidden(), EN_BIO, artist="metallica ", meta=meta))  # ключ нормализуется
    assert again == RU_REPLY
    asyncio.run(meta.close())


def test_search_bio_ru_bought_once_via_meta(monkeypatch, tmp_path, engine,
                                             card_meta, llm):
    """HTTP-путь: перевод оплачен один раз; после сброса L1 (рестарт)
    био приходит из meta_artist — LLM молчит, карточка с русским био."""
    card_meta["bio"] = EN_BIO
    with _client(monkeypatch, tmp_path, BOTHUB_API_KEY="test-key") as c:
        b1 = c.get("/api/search", params={"q": "metallica bio one"}).json()
        web_pipeline._bio_tr_cache.clear()      # L1 снесён — как рестарт
        b2 = c.get("/api/search", params={"q": "metallica bio two"}).json()
    assert b1["card"]["bio"] == b2["card"]["bio"] == RU_REPLY
    assert len(llm["calls"]) == 1               # оплачено один раз
    row = _meta_fetchone(tmp_path, "SELECT bio_en, bio_ru FROM meta_artist")
    assert row[0] == EN_BIO                     # оригинал сохранён каскадом
    assert row[1] == RU_REPLY                   # перевод куплен и сохранён


# ---------- 3. факты: meta_fact ----------

def test_fact_written_to_meta_second_call_free(monkeypatch, tmp_path,
                                                fact_mocks):
    """Первый факт — sonar + запись в meta_fact (кеш бота пуст); повтор —
    бесплатный хит из meta: sonar не зовётся, лимит не тратится."""
    with _client(monkeypatch, tmp_path, WEB_FACT_DAILY_LIMIT="2") as c:
        r1 = c.get("/api/fact", params={"q": "metallica one", "video_id": "v1"})
        r2 = c.get("/api/fact", params={"q": "metallica one", "video_id": "v1"})
    assert r1.status_code == r2.status_code == 200
    assert r1.json()["cached"] is False
    assert r2.json()["cached"] is True
    assert r2.json()["fact"] == r1.json()["fact"]
    assert len(fact_mocks["sonar_calls"]) == 1
    row = _meta_fetchone(tmp_path, "SELECT artist_key, track_key, lang, fact "
                                   "FROM meta_fact")
    assert row == ("metallica", "one", "ru", fact_mocks["sonar_reply"])


# ---------- 4. аудио-пул популярных ----------

def test_stream_bumps_plays(monkeypatch, tmp_path, engine, card_meta,
                            media_engine):
    """/api/stream инкрементирует plays: карточка (meta_track из каскада) +
    два стрима -> plays=2 в базе (ядро честной ротации пула)."""
    engine["out"] = _out(candidates=[Candidate(
        POOL_VID, "Metallica - One", "Metallica - Topic", 515, 1000, 0.9,
        source="youtube")], best_index=0)
    with _client(monkeypatch, tmp_path) as c:
        body = c.get("/api/search", params={"q": "pool track"}).json()
        vid = body["card"]["video_id"]
        s1 = c.get(f"/api/stream/{vid}")
        s2 = c.get(f"/api/stream/{vid}")
    assert s1.status_code == s2.status_code == 200
    row = _meta_fetchone(tmp_path, "SELECT plays FROM meta_track "
                                   "WHERE video_id=?", (vid,))
    assert row[0] == 2


def _pool_media(tmp_path, meta=None):
    """WebMedia с кешем в tmp (cfg-заглушка: используется только лимит загрузок)."""
    from web.media import WebMedia
    return WebMedia(SimpleNamespace(max_concurrent_downloads=1), None,
                    cache_dir=tmp_path / "web-media", meta=meta)


def _pool_meta(tmp_path):
    meta = MetaCache(tmp_path / "meta")

    async def init():
        await meta.init()
        await meta.put_track("top11111111", {"title": "Top"})
        await meta.bump_plays("top11111111")   # plays=1 -> в топе
        await meta.put_track("low22222222", {"title": "Low"})  # plays=0

    asyncio.run(init())
    return meta


def test_pool_cleanup_rescues_top_and_deletes_rest(monkeypatch, tmp_path):
    """Чистка: топ-играемый {vid}.m4a переезжает в pool/ (и выживает),
    tagged/служебные/вне-топа удаляются по TTL (решение владельца:
    только стрим-копии)."""
    meta = _pool_meta(tmp_path)
    media = _pool_media(tmp_path, meta=meta)
    cache = media.cache_dir
    old = time.time() - 7200
    for name in ("top11111111.m4a", "top11111111.tagged.m4a",
                 "top11111111.info.json", "low22222222.m4a"):
        f = cache / name
        f.write_bytes(b"x" * 100)
        os.utime(f, (old, old))
    # TEMP_DIR движка уводим в tmp: cleanup_temp не трогает репозиторий
    monkeypatch.setattr(svc_media, "TEMP_DIR", tmp_path)

    removed = asyncio.run(media.cleanup_with_pool(30))  # TTL 30 мин, файлы 2ч

    assert (media.pool_dir / "top11111111.m4a").is_file()   # спасён в пул
    assert not (cache / "top11111111.m4a").exists()         # перенесён из корня
    assert not (cache / "top11111111.tagged.m4a").exists()  # tagged НЕ защищён
    assert not (cache / "low22222222.m4a").exists()         # вне топа — TTL
    assert not (cache / "top11111111.info.json").exists()   # служебное — TTL
    assert removed >= 3
    asyncio.run(meta.close())


def test_pool_evicts_lowest_plays_first(monkeypatch, tmp_path):
    """Переполнение пула: уходит файл с наименьшим plays (старейшее при
    равенстве), пока pool/ не влезет в WEB_AUDIO_POOL_MB."""
    meta = MetaCache(tmp_path / "meta")

    async def init():
        await meta.init()
        await meta.put_track("vlow0000000", {"title": "L"})
        await meta.put_track("vhigh000000", {"title": "H"})
        await meta.bump_plays("vlow0000000")
        await meta.bump_plays("vhigh000000")
        for _ in range(4):
            await meta.bump_plays("vhigh000000")   # vhigh=5, vlow=1

    asyncio.run(init())
    media = _pool_media(tmp_path, meta=meta)
    for vid in ("vlow0000000", "vhigh000000"):
        f = media.pool_dir / f"{vid}.m4a"
        f.write_bytes(b"y" * 100)
    # потолок 150 байт: оба (200) не влезают — vlow (plays=1) вытесняется
    monkeypatch.setenv("WEB_AUDIO_POOL_MB", str(150 / 1048576))
    asyncio.run(media.pool_sweep(30))
    assert not (media.pool_dir / "vlow0000000.m4a").exists()
    assert (media.pool_dir / "vhigh000000.m4a").is_file()
    asyncio.run(meta.close())


def test_pool_full_pool_rotates_to_more_played(monkeypatch, tmp_path):
    """Полный пул не застывает: под более играемого кандидата уходит файл
    с наименьшим plays (старейший при равенстве). Равноиграемые новому
    остаются, слабейший из пула места не получает и ждёт своего TTL."""
    meta = MetaCache(tmp_path / "meta")
    plays = {"pooledAAA1": 5, "pooledBBB2": 3, "pooledCCC3": 3,
             "newDDD1111": 4, "weakEEE111": 1}

    async def init():
        await meta.init()
        for vid, n in plays.items():
            await meta.put_track(vid, {"title": vid})
            for _ in range(n):
                await meta.bump_plays(vid)

    asyncio.run(init())
    media = _pool_media(tmp_path, meta=meta)
    older, newer = time.time() - 7200, time.time() - 3600
    for vid, mtime in (("pooledAAA1", newer), ("pooledBBB2", newer),
                       ("pooledCCC3", older)):
        f = media.pool_dir / f"{vid}.m4a"
        f.write_bytes(b"y" * 100)
        os.utime(f, (mtime, mtime))
    for vid in ("newDDD1111", "weakEEE111"):
        f = media.cache_dir / f"{vid}.m4a"
        f.write_bytes(b"y" * 100)
        os.utime(f, (older, older))
    monkeypatch.setenv("WEB_AUDIO_POOL_MB", str(300 / 1048576))  # пул полон
    moved = asyncio.run(media.pool_sweep(30))
    assert moved == 1
    assert (media.pool_dir / "newDDD1111.m4a").is_file()
    assert (media.pool_dir / "pooledAAA1.m4a").is_file()      # plays=5 сильнее нового
    assert (media.pool_dir / "pooledBBB2.m4a").is_file()
    assert not (media.pool_dir / "pooledCCC3.m4a").exists()   # равенство -> старейший
    assert not (media.pool_dir / "weakEEE111.m4a").exists()   # слабее всех в пуле
    assert (media.cache_dir / "weakEEE111.m4a").exists()      # осталось TTL-чистке
    asyncio.run(meta.close())


def test_pool_over_budget_not_rescued(monkeypatch, tmp_path):
    """Файл не влезает в потолок пула — НЕ переносится (остаётся обычному
    TTL-удалению), меньший может занять его место."""
    meta = _pool_meta(tmp_path)
    media = _pool_media(tmp_path, meta=meta)
    cache = media.cache_dir
    old = time.time() - 7200
    big = cache / "top11111111.m4a"
    big.write_bytes(b"z" * 400)
    os.utime(big, (old, old))
    monkeypatch.setenv("WEB_AUDIO_POOL_MB", str(150 / 1048576))  # < 400 байт
    moved = asyncio.run(media.pool_sweep(30))
    assert moved == 0
    assert not (media.pool_dir / "top11111111.m4a").exists()
    assert big.exists()   # на месте: чистка-temp разберётся по TTL
    asyncio.run(meta.close())


def test_stream_serves_from_pool_without_download(tmp_path, media_engine):
    """pool/ — второй источник стрима: найденное там отдаётся как обычно
    и не считается устаревшим (без yt-dlp/движка)."""
    media = _pool_media(tmp_path)  # meta=None: пул выключен, но pool/ читается
    pooled = media.pool_dir / f"{POOL_VID}.m4a"
    pooled.write_bytes(b"p" * 4096)
    path = asyncio.run(media.prepare(POOL_VID))
    assert path == pooled
    assert media_engine["calls"] == 0    # скачивания не было
