"""Тесты общего кеша метаданных сайт+бот (web/remote_meta_cache.py,
feat/shared-cache, 2026-11-14) и проводки shared-слоя в web/pipeline.py.

Без сети и без приложения: локальный MetaCache пишет в tmp_path, сервис
msm-cache подменяется httpx.MockTransport (магазин ключей + журнал
запросов; режимы fail/плюх — имитация лежащего сервиса и таймаута).
Проверяются контрактные правила: remote-first read-through, write-through
чтения, push-on-read, write-through записи, троттлинг лога «meta remote
unreachable», по-языковое био, фабрика (env-токен/токен-файл/дефолт
base_url), сплит продуктовых метрик (plays остаются в ЛОКАЛЬНОМ кеше)
и ленивое зеркало обложек в локальную статику.
"""
import json
import logging
import types

import httpx
import pytest

import web.pipeline as web_pipeline
from web.meta_cache import normalize_key
from services.llm_search import Candidate
from services.metadata import MetaOut
from web.meta_cache import MetaCache
from web.remote_meta_cache import (
    UNREACHABLE_LOG_EVERY_SEC,
    RemoteMetaCache,
    remote_meta_cache,
)

JPEG = b"\xff\xd8\xff\xe0" + b"mirror-art-payload" * 4
BASE_URL = "http://msm-cache.test"


class FakeService:
    """Фейковый msm-cache на httpx.MockTransport.

    Магазины: tracks/bios/facts/lyrics/arts (None в значении = честный
    промах сервиса). Журнал requests — все пришедшие запросы с телами.
    fail=True — любой запрос падает ConnectTimeout («сервис лёг»);
    timeout_get=True — GET падает ReadTimeout (тот же класс исключения,
    что даёт реальный таймаут клиента: MockTransport клиентские таймауты
    НЕ применяет, sleep в хендлере доезжает целиком).
    """

    def __init__(self):
        self.tracks: dict = {}   # vid -> base|None
        self.bios: dict = {}     # (artist, lang) -> str|None
        self.facts: dict = {}    # (artist, track, lang) -> str|None
        self.lyrics: dict = {}   # (artist, track) -> data|None
        self.arts: dict = {}     # (artist, album|"") -> (bytes, content-type)
        self.requests: list = []
        self.fail = False
        self.timeout_get = False
        self.transport = httpx.MockTransport(self._handler)

    async def _handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        body = json.loads(request.content) if request.content else None
        self.requests.append({"method": request.method, "path": path,
                              "params": params, "body": body})
        if self.timeout_get and request.method == "GET":
            raise httpx.ReadTimeout("simulated client timeout")
        if self.fail:
            raise httpx.ConnectTimeout("service down")
        # (2026-11-14, стык-фикс msm-cache) ключи едут QUERY-параметрами
        # (path-сегмент не переживает слэш «AC/DC»); стор нормализован
        kind = path.strip("/").split("/")[0]
        nk = normalize_key
        if kind == "track":
            vid = params.get("track") or path.strip("/").split("/")[-1]
            if request.method == "GET":
                return httpx.Response(200, json={"base": self.tracks.get(vid)})
            self.tracks[vid] = body.get("base")
        elif kind == "bio":
            artist = nk(params.get("artist", ""))
            if request.method == "GET":
                return httpx.Response(
                    200, json={"bio": self.bios.get((artist, params.get("lang")))})
            self.bios[(artist, body["lang"])] = body.get("bio")
        elif kind == "fact":
            artist, track = nk(params.get("artist", "")), nk(params.get("track", ""))
            if request.method == "GET":
                return httpx.Response(200, json={
                    "fact": self.facts.get((artist, track, params.get("lang")))})
            self.facts[(artist, track, body["lang"])] = body.get("fact")
        elif kind == "lyrics":
            artist, track = nk(params.get("artist", "")), nk(params.get("track", ""))
            if request.method == "GET":
                return httpx.Response(
                    200, json={"lyrics": self.lyrics.get((artist, track))})
            self.lyrics[(artist, track)] = body.get("data")
        elif kind == "art":
            if request.method == "GET":
                hit = self.arts.get((nk(params.get("artist", "")),
                                     nk(params.get("album", ""))))
                if hit is None:
                    return httpx.Response(404, json={"detail": "no art"})
                data, ct = hit
                return httpx.Response(200, content=data,
                                      headers={"content-type": ct})
        return httpx.Response(200, json={"ok": True})

    def puts(self, prefix: str) -> list:
        return [r for r in self.requests
                if r["method"] == "PUT" and r["path"].startswith(prefix)]


@pytest.fixture
def local(tmp_path) -> MetaCache:
    return MetaCache(tmp_path)


@pytest.fixture
def svc() -> FakeService:
    return FakeService()


def _shared(local: MetaCache, svc: FakeService, timeout: float = 0.5,
            art_dir=None) -> RemoteMetaCache:
    return RemoteMetaCache(local, base_url=BASE_URL, token="tok123",
                           transport=svc.transport, timeout=timeout,
                           art_dir=art_dir)


def _cand(vid: str = "vid0000000") -> Candidate:
    return Candidate(video_id=vid, title="Song", channel="Chan - Topic",
                     duration=180, views=10, score=1.0)


def _pipe(local: MetaCache, shared: RemoteMetaCache | None) -> web_pipeline.WebPipeline:
    """WebPipeline без тяжёлого __init__: _card_meta_cached/_localize_bio/
    _enrich_winner используют только _metadata/_meta/_shared/_cfg."""
    pipe = object.__new__(web_pipeline.WebPipeline)
    pipe._metadata = None
    pipe._bothub = None
    pipe._meta = local
    pipe._shared = shared
    pipe._cfg = types.SimpleNamespace(bothub_api_key="key")
    return pipe


@pytest.fixture
def no_canon(monkeypatch):
    """Канонизация саундтреков — no-op: тесты про кеш, не про артистов."""
    async def _noop(artist, track, metadata_svc):
        return ""
    monkeypatch.setattr(web_pipeline, "canonize_artist", _noop)


# ---------- чтение: remote-first read-through ----------

async def test_remote_hit_returns_and_writes_local(local, svc):
    """remote-хит: данные возвращены И записаны в локаль (write-through
    чтения) — следующий читатель уже локален."""
    svc.tracks["vid1"] = {"artist": "A", "bio": "b"}
    shared = _shared(local, svc)
    hit = await shared.get_track("vid1")
    assert hit is not None and hit["base"]["artist"] == "A"
    loc = await local.get_track("vid1")
    assert loc is not None and loc["base"]["artist"] == "A"


async def test_remote_timeout_local_hit_pushes_to_remote(local, svc):
    """remote-таймаут + локальный хит: данные возвращены И запушены в
    remote (push-on-read); запрос к сервису был (журнал PUT-ов)."""
    await local.put_track("vid2", {"artist": "B"}, ["t1"])
    svc.timeout_get = True  # GET «не успевает» (ReadTimeout), PUT жив
    shared = _shared(local, svc)
    hit = await shared.get_track("vid2")
    assert hit is not None and hit["base"]["artist"] == "B"
    assert hit["tracks"] == ["t1"]
    puts = svc.puts("/track/vid2")
    assert len(puts) == 1 and puts[0]["body"]["base"]["artist"] == "B"
    assert shared.unreachable_count >= 1  # таймаут посчитан сбоем


async def test_remote_miss_local_hit_pushes(local, svc):
    """remote-промах (404-стиль) + локальный хит: возврат + push (ценная
    локальная строка уезжает в общий кеш)."""
    await local.put_track("vid3", {"artist": "C"})
    shared = _shared(local, svc)
    hit = await shared.get_track("vid3")
    assert hit["base"]["artist"] == "C"
    assert svc.tracks["vid3"]["artist"] == "C"


async def test_both_miss_returns_none(local, svc):
    """оба промаха: None — вызывающий идёт в живой источник, как до кеша;
    пустышку в remote не пушим (никаких PUT)."""
    shared = _shared(local, svc)
    assert await shared.get_track("ghost") is None
    assert await shared.get_fact("a", "t", "ru") is None
    assert await shared.get_lyrics("a", "t") is None
    assert await shared.get_bio("ghost") is None
    assert svc.requests and all(r["method"] == "GET" for r in svc.requests)


# ---------- запись: write-through обе стороны ----------

async def test_put_reaches_remote_and_local(local, svc):
    """put: доехало И в remote (только base — plays/tracks локальные),
    И в локаль (base + tracks)."""
    shared = _shared(local, svc)
    await shared.put_track("v", {"artist": "X"}, ["t1"])
    assert svc.tracks["v"] == {"artist": "X"}
    loc = await local.get_track("v")
    assert loc["base"]["artist"] == "X" and loc["tracks"] == ["t1"]

    await shared.put_fact("a", "t", "ru", "факт")
    assert svc.facts[("a", "t", "ru")] == "факт"
    assert await local.get_fact("a", "t", "ru") == "факт"

    await shared.put_lyrics("a", "t", "[00:01] строка", "строка")
    assert svc.lyrics[("a", "t")]["provider"] == "lrclib"
    lh = await local.get_lyrics("a", "t")
    assert lh is not None and lh["plain"] == "строка"


async def test_put_remote_down_writes_local_and_throttles_log(
        local, svc, caplog):
    """remote лежит: put записался в ЛОКАЛЬ, лог «meta remote unreachable»
    есть, но не чаще раза в 30с (мемо-timestamp)."""
    svc.fail = True
    shared = _shared(local, svc)
    with caplog.at_level(logging.INFO, logger="web.remote_meta_cache"):
        await shared.put_track("v1", {"artist": "X"})
        await shared.put_track("v2", {"artist": "Y"})
        await shared.put_bio("a", "en", "bio text")
        await shared.get_track("nope")
        logged = [r for r in caplog.records
                  if r.getMessage() == "meta remote unreachable"]
        assert len(logged) == 1  # четыре сбоя — один лог (окно 30с)
        # окно прошло (откатываем мемо-timestamp назад) — лог повторится
        shared._last_unreach_log -= UNREACHABLE_LOG_EVERY_SEC + 1.0
        await shared.put_fact("a", "t", "ru", "f")
        logged = [r for r in caplog.records
                  if r.getMessage() == "meta remote unreachable"]
        assert len(logged) == 2
    assert shared.unreachable_count == 5  # полный счётчик не троттлится
    loc = await local.get_track("v1")
    assert loc is not None and loc["base"]["artist"] == "X"
    assert await local.get_fact("a", "t", "ru") == "f"


# ---------- био: по-языковое хранение сервиса ----------

async def test_bio_remote_hit_assembles_dict_and_backfills(local, svc):
    """remote хранит по-языково: клиент собирает {'en','ru'} из двух GET;
    язык, которого сервис не знает, добирается из локали и пушится."""
    svc.bios[("radiohead", "en")] = "english bio"
    await local.put_bio("radiohead", "ru", "русское био")
    shared = _shared(local, svc)
    res = await shared.get_bio("Radiohead")
    assert res == {"en": "english bio", "ru": "русское био"}
    # недостающий ru запушен по-языково
    assert svc.bios[("radiohead", "ru")] == "русское био"
    # remote-хит en записан в локаль (write-through чтения)
    assert (await local.get_bio("Radiohead"))["en"] == "english bio"


async def test_bio_both_remote_miss_pushes_local_languages(local, svc):
    """оба remote-промаха: локальное био возвращается И уезжает в сервис
    двумя PUT (по-языково)."""
    await local.put_bio("abba", "en", "en text")
    await local.put_bio("abba", "ru", "ru text")
    shared = _shared(local, svc)
    res = await shared.get_bio("Abba")
    assert res == {"en": "en text", "ru": "ru text"}
    assert svc.bios[("abba", "en")] == "en text"
    assert svc.bios[("abba", "ru")] == "ru text"


async def test_put_bio_per_language(local, svc):
    """put_bio пишет язык отдельно, второй язык не затирает."""
    shared = _shared(local, svc)
    await shared.put_bio("abba", "en", "only en")
    svc.bios[("abba", "ru")] = "already there"
    await shared.put_bio("abba", "ru", "now ru")
    assert svc.bios[("abba", "en")] == "only en"
    assert svc.bios[("abba", "ru")] == "now ru"


# ---------- фабрика: env MSM_CACHE_TOKEN / TOKEN_FILE / URL ----------

async def test_factory_off_without_token(local, monkeypatch):
    """нет ни токена, ни токен-файла — фабрика отдаёт None: фича выкл,
    всё как сегодня."""
    monkeypatch.delenv("MSM_CACHE_TOKEN", raising=False)
    monkeypatch.delenv("MSM_CACHE_TOKEN_FILE", raising=False)
    monkeypatch.delenv("MSM_CACHE_URL", raising=False)
    assert remote_meta_cache(local=local) is None


async def test_factory_token_env_and_default_url(local, monkeypatch):
    """токен напрямую + пустой MSM_CACHE_URL: дефолт bridge-IP
    http://172.18.0.1:8090 (паттерн туннеля LANGFUSE_HOST)."""
    monkeypatch.setenv("MSM_CACHE_TOKEN", "abc")
    monkeypatch.delenv("MSM_CACHE_TOKEN_FILE", raising=False)
    monkeypatch.delenv("MSM_CACHE_URL", raising=False)
    c = remote_meta_cache(local=local)
    assert isinstance(c, RemoteMetaCache)
    assert str(c._http.base_url).rstrip("/") == "http://172.18.0.1:8090"
    assert c._http.headers["Authorization"] == "Bearer abc"
    await c.aclose()


async def test_factory_token_file(tmp_path, local, monkeypatch):
    """токен-файл (secrets-маунт, читается ОДИН раз при создании):
    приоритет MSM_CACHE_TOKEN напрямую > файл; URL из env важнее дефолта."""
    token_file = tmp_path / "msm-cache-token"
    token_file.write_text("filetok\n", encoding="utf-8")
    monkeypatch.delenv("MSM_CACHE_TOKEN", raising=False)
    monkeypatch.setenv("MSM_CACHE_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("MSM_CACHE_URL", "http://127.0.0.1:8090")
    c = remote_meta_cache(local=local)
    assert isinstance(c, RemoteMetaCache)
    assert c._http.headers["Authorization"] == "Bearer filetok"
    assert str(c._http.base_url).rstrip("/") == "http://127.0.0.1:8090"
    await c.aclose()
    # прямой env-токен важнее файла
    monkeypatch.setenv("MSM_CACHE_TOKEN", "direct")
    c2 = remote_meta_cache(local=local)
    assert c2._http.headers["Authorization"] == "Bearer direct"
    await c2.aclose()


async def test_factory_unreadable_token_file(local, monkeypatch):
    """токен-файл не читается — фича выкл (None), старт не роняем."""
    monkeypatch.delenv("MSM_CACHE_TOKEN", raising=False)
    monkeypatch.setenv("MSM_CACHE_TOKEN_FILE", "/nonexistent/msm-token")
    assert remote_meta_cache(local=local) is None


async def test_factory_needs_local_layer(monkeypatch):
    """токен есть, но локального MetaCache не передали — None (общему
    слою нужна локальная копия для write-through/зеркала)."""
    monkeypatch.setenv("MSM_CACHE_TOKEN", "abc")
    monkeypatch.delenv("MSM_CACHE_TOKEN_FILE", raising=False)
    assert remote_meta_cache(local=None) is None


# ---------- сплит продуктовых метрик: plays остаются локальными ----------

async def test_plays_stay_local_with_shared_enabled(local, svc):
    """plays are product metrics: local-only, never the shared cache —
    bump_plays/top_played работают через ЛОКАЛЬНЫЙ кеш при включённом
    remote; remote-хит карточки сохраняет локальный счётчик."""
    shared = _shared(local, svc)
    await shared.put_track("vidP", {"artist": "P"})
    assert await local.bump_plays("vidP") == 1
    assert await local.bump_plays("vidP") == 2
    assert await local.top_played() == [("vidP", 2)]
    # remote-хит читает plays из ЛОКАЛЬНОЙ строки (в сервисе их нет)
    hit = await shared.get_track("vidP")
    assert hit["plays"] == 2
    # сервис видел только track GET/PUT — метрики никуда не уехали
    assert all(r["path"].startswith("/track") for r in svc.requests)


# ---------- обложки: ленивое зеркало в локальную статику ----------

async def test_art_hit_saves_file_into_local_static(tmp_path, local, svc):
    """remote-хит обложки: файл лег в локальный каталог статики, отдан
    локальный веб-путь; повторное обращение — из зеркала, БЕЗ сети."""
    svc.arts[("pink floyd", "")] = (JPEG, "image/jpeg")
    shared = _shared(local, svc, art_dir=tmp_path / "mirror")
    url = await shared.get_art("Pink Floyd")
    assert url == "/artcache/mirror/pink-floyd.jpg"
    assert (tmp_path / "mirror" / "pink-floyd.jpg").read_bytes() == JPEG
    n_gets = len([r for r in svc.requests if r["method"] == "GET"
                  and r["path"] == "/art"
                  and r["params"].get("artist") == "Pink Floyd"])
    assert n_gets == 1
    # зеркало уже скачано — второй вызов без запроса к сервису
    assert await shared.get_art("Pink Floyd") == url
    assert len([r for r in svc.requests if r["method"] == "GET"
                and r["path"] == "/art"
                and r["params"].get("artist") == "Pink Floyd"]) == 1


async def test_art_album_param_and_miss(tmp_path, local, svc):
    """альбом ездит параметром ?album=; промах/сбой сервиса = None
    (прежнее поведение вызывающего); уже зазеркаленное отдаётся без сети
    даже при лежащем сервисе."""
    svc.arts[("pf", "the wall")] = (JPEG, "image/jpeg")
    shared = _shared(local, svc, art_dir=tmp_path / "mirror")
    assert await shared.get_art("pf", album="The Wall") == \
        "/artcache/mirror/pf-the-wall.jpg"
    assert await shared.get_art("pf", album="Wish You Were Here") is None
    svc.fail = True
    # другого альбома в зеркале нет и сервис лежит — None
    assert await shared.get_art("pf", album="Animals") is None
    # а зазеркаленный The Wall — из локального файла, без сервиса
    assert await shared.get_art("pf", album="The Wall") == \
        "/artcache/mirror/pf-the-wall.jpg"


# ---------- проводка в web/pipeline.py ----------

async def test_pipeline_card_meta_cached_shared_first(local, svc, no_canon):
    """включённый shared: карточка приходит из remote (remote-first),
    локаль получает write-through; plays-комментарий контракта —
    локальная строка создаётся, счётчик продолжит работать."""
    svc.tracks["vidC"] = {"artist": "Cake", "bio": "band"}
    pipe = _pipe(local, _shared(local, svc))
    meta, tracks, base = await pipe._card_meta_cached(_cand("vidC"))
    assert meta.artist == "Cake" and base["artist"] == "Cake"
    assert (await local.get_track("vidC"))["base"]["artist"] == "Cake"


async def test_pipeline_card_meta_cached_bit_identical_without_shared(
        local, svc, no_canon):
    """shared=None: прежний путь ЛОКАЛЬНОГО кеша бит-в-бит (хит из
    локали, сервис не спрашивается вовсе)."""
    await local.put_track("vidL", {"artist": "Local"}, ["t"])
    pipe = _pipe(local, None)
    meta, tracks, base = await pipe._card_meta_cached(_cand("vidL"))
    assert meta.artist == "Local" and tracks == ["t"]
    assert svc.requests == []


async def test_pipeline_localize_bio_layer_is_shared(local, svc, monkeypatch):
    """_localize_bio передаёт в translate_bio_ru общий слой при включённом
    remote и локальный при выключенном (L2 био — делимая сущность)."""
    seen = {}

    async def fake_tr(bothub, bio, artist="", meta=None):
        seen["meta"] = meta
        return bio

    monkeypatch.setattr(web_pipeline, "translate_bio_ru", fake_tr)
    shared = _shared(local, svc)
    pipe = _pipe(local, shared)
    await pipe._localize_bio(MetaOut(artist="A", track="T", bio="english words"), "ru")
    assert seen["meta"] is shared
    pipe._shared = None
    await pipe._localize_bio(MetaOut(artist="A", track="T", bio="english words"), "ru")
    assert seen["meta"] is local


async def test_pipeline_art_mirror_before_default(tmp_path, local, svc, no_canon):
    """каскад не дал artwork_url: до ytimg-дефолта просится /art общего
    кеша, файл ложится в локальную статику, карточка несёт локальный
    путь (прод отдаёт статику мгновенно)."""
    svc.tracks["vidA"] = {"artist": "Abba", "track": "Song"}
    svc.arts[("abba", "")] = (JPEG, "image/jpeg")
    art_dir = tmp_path / "mirror"
    pipe = _pipe(local, _shared(local, svc, art_dir=art_dir))
    meta, tracks, album_info = await pipe._enrich_winner(_cand("vidA"), "en")
    card = web_pipeline._card_json(_cand("vidA"), meta)
    assert card["artwork_url"] == "/artcache/mirror/abba.jpg"
    assert (art_dir / "abba.jpg").read_bytes() == JPEG


async def test_pipeline_art_mirror_failure_keeps_default(tmp_path, local, svc, no_canon):
    """сервис обложек лежит: прежнее поведение — ytimg-фолбэк, карточка
    не падает (сетевой сбой глотается)."""
    svc.tracks["vidB"] = {"artist": "Bee", "track": "Song"}
    svc.fail = True
    pipe = _pipe(local, _shared(local, svc, art_dir=tmp_path / "mirror"))
    meta, _, _ = await pipe._enrich_winner(_cand("vidB"), "en")
    card = web_pipeline._card_json(_cand("vidB"), meta)
    assert card["artwork_url"].startswith("https://i.ytimg.com/vi/vidB/")


async def test_from_env_auto_wires_shared_from_env(tmp_path, local, monkeypatch):
    """from_env сам собирает shared-слой из env (деплой без правки
    app.py): без токена — None (бит-в-бит), с токен-файлом — включён
    поверх переданного локального meta."""
    monkeypatch.delenv("MSM_CACHE_TOKEN", raising=False)
    monkeypatch.delenv("MSM_CACHE_TOKEN_FILE", raising=False)
    monkeypatch.delenv("MSM_CACHE_URL", raising=False)
    pipe = web_pipeline.WebPipeline.from_env(meta=local)
    assert pipe._shared is None
    await pipe.aclose()

    token_file = tmp_path / "msm-cache-token"
    token_file.write_text("deploytok\n", encoding="utf-8")
    monkeypatch.setenv("MSM_CACHE_TOKEN_FILE", str(token_file))
    pipe2 = web_pipeline.WebPipeline.from_env(meta=local)
    assert isinstance(pipe2._shared, RemoteMetaCache)
    assert pipe2._shared.local is local
    await pipe2.aclose()


# ════ ключ названия в общей базе: сайт пишет track, бот читает title ════

def test_base_track_reads_either_key():
    """base_track достаёт название из-под любого ключа и переживает пустой base."""
    assert web_pipeline.base_track({"track": "T"}) == "T"
    assert web_pipeline.base_track({"title": "T"}) == "T"
    assert web_pipeline.base_track({}) == "" and web_pipeline.base_track(None) == ""


def test_meta_base_writes_title_for_bot():
    """Запись сайта в общий кеш несёт title рядом с track: бот читает title."""
    base = web_pipeline._meta_base(MetaOut(artist="A", track="T", album="Al"))
    assert base["track"] == "T" and base["title"] == "T"
    assert web_pipeline._meta_from_base({"artist": "A", "title": "T"}).track == "T"


async def test_remote_hit_from_bot_record_keeps_title(local, svc):
    """Запись бота (только title) приходит на сайт с названием и не
    переписывается."""
    svc.tracks["vidB"] = {"artist": "Bee", "title": "Song"}
    hit = await _shared(local, svc).get_track("vidB")
    assert hit["base"]["title"] == "Song" and hit["base"].get("track") is None
    assert svc.puts("/track") == []


async def test_remote_hit_old_site_record_gets_title(local, svc):
    """Запись сайта до правки (только track) дописывается title на месте:
    иначе бот читает её с пустым названием. Второй читатель PUT не шлёт."""
    svc.tracks["vidA"] = {"artist": "Abba", "track": "Song"}
    shared = _shared(local, svc)
    hit = await shared.get_track("vidA")
    assert hit["base"] == {"artist": "Abba", "track": "Song", "title": "Song"}
    assert svc.tracks["vidA"]["title"] == "Song"
    assert len(svc.puts("/track")) == 1
    await shared.get_track("vidA")
    assert len(svc.puts("/track")) == 1
    assert (await local.get_track("vidA"))["base"]["title"] == "Song"


async def test_pipeline_card_from_bot_record_canonizes_with_title(
        local, svc, monkeypatch):
    """Карточка из записи бота: название доходит и до MetaOut, и до
    канонизации артиста (с пустым названием та уходила мимо)."""
    seen = []

    async def canon(artist, track, metadata_svc):
        seen.append(track)
        return "Bee"

    monkeypatch.setattr(web_pipeline, "canonize_artist", canon)
    svc.tracks["vidB"] = {"artist": "Bee Tr", "title": "Song"}
    pipe = _pipe(local, _shared(local, svc))
    meta, _, base = await pipe._card_meta_cached(_cand("vidB"))
    assert meta.track == "Song" and meta.artist == "Bee"
    assert seen == ["Song"]


# ════ стык с msm-cache: ключи пути нормализованы до запроса ════

@pytest.mark.asyncio
async def test_slash_artist_key_normalized_in_path(local, svc):
    """«AC/DC»: сырой слэш не доезжает до маршрута — клиент шлёт
    нормализованный ключ («ac dc»), как ждёт сервис (стык-риск msm-cache)."""
    svc.bios[("ac/dc", "en")] = "hard rock bio"
    shared = _shared(local, svc)
    assert await shared.get_bio("AC/DC") == {"en": "hard rock bio",
                                             "ru": None}
    bio_reqs = [r for r in svc.requests
                if r["method"] == "GET" and r["path"] == "/bio"]
    assert bio_reqs and all(r["params"].get("artist") == "AC/DC"
                            for r in bio_reqs)


# ---------- исходы транспорта (24.11.2026, бэклог п.22): «нет записи» ≠ «сервис недоступен» ----------
# До этого 401/403 считались обычным промахом: отказ токена не был виден ни в
# метриках, ни в предупреждении. Теперь три исхода различаются: промах (4xx
# кроме 401/403), недоступен (сетевой сбой и 5xx), токен отвергнут (401/403).

def _lookups(kind: str, result: str) -> float:
    from web import metrics as web_metrics
    return web_metrics.CACHE_LOOKUPS.labels(kind, result)._value.get()


async def test_rejected_token_is_not_a_miss(local, caplog):
    def handler(request):
        return httpx.Response(401, json={"detail": "bad token"})
    shared = RemoteMetaCache(local, base_url=BASE_URL, token="wrong",
                             transport=httpx.MockTransport(handler))
    before = _lookups("meta_remote", "unauthorized")
    with caplog.at_level(logging.WARNING, logger="web.remote_meta_cache"):
        assert await shared._get("/fact") is None
        assert await shared._get("/lyrics") is None
        assert await shared._put("/fact", {"artist": "a"}, {"lang": "ru", "fact": "x"}) is False
    assert shared.auth_failures == 3 and shared.unreachable_count == 0
    assert _lookups("meta_remote", "unauthorized") == before + 3
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "401" in warnings[0].getMessage()   # одно на 10 минут


async def test_first_rejection_is_logged_on_a_fresh_machine(local, caplog, monkeypatch):
    """(25.11.2026, найдено в CI) на только что загруженной машине
    time.monotonic() меньше десяти минут, и ноль вместо «ещё не логировали» в
    отметке времени глотал первое предупреждение об отвергнутом токене (на
    машине с большим аптаймом тот же тест зелёный)."""
    import web.remote_meta_cache as rmc
    monkeypatch.setattr(rmc, "time", types.SimpleNamespace(monotonic=lambda: 5.0))

    def handler(request):
        return httpx.Response(403, json={})
    shared = RemoteMetaCache(local, base_url=BASE_URL, token="wrong",
                             transport=httpx.MockTransport(handler))
    assert shared._last_auth_log is None and shared._last_unreach_log is None
    with caplog.at_level(logging.WARNING, logger="web.remote_meta_cache"):
        assert await shared._get("/fact") is None
        assert await shared._get("/lyrics") is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "403" in warnings[0]


async def test_client_errors_are_plain_misses(local):
    codes = iter([404, 400, 422])
    shared = RemoteMetaCache(local, base_url=BASE_URL, token="t",
                             transport=httpx.MockTransport(
                                 lambda request: httpx.Response(next(codes), json={})))
    assert (await shared._get("/fact")).status_code == 404
    assert (await shared._get("/fact")).status_code == 400
    assert (await shared._get("/fact")).status_code == 422
    assert shared.auth_failures == 0 and shared.unreachable_count == 0


async def test_unreachable_is_counted_in_metric(local, svc):
    shared = _shared(local, svc)
    before = _lookups("meta_remote", "unreachable")
    svc.fail = True
    assert await shared._get("/fact") is None
    assert await shared._put("/fact", {"artist": "a"}, {"lang": "ru", "fact": "x"}) is False
    assert _lookups("meta_remote", "unreachable") == before + 2
    assert shared.auth_failures == 0


async def test_fact_and_lyrics_remote_outcome_metrics(local, svc):
    """Удалённый ответ получен: запись была (hit) или нет (miss). Сбой
    сервиса не считается ни попаданием, ни промахом."""
    shared = _shared(local, svc)
    hit0, miss0 = _lookups("remote_fact", "hit"), _lookups("remote_fact", "miss")
    lhit0 = _lookups("remote_lyrics", "hit")
    svc.facts[("metallica", "master of puppets", "ru")] = "Факт"
    assert await shared.get_fact("Metallica", "Master of Puppets", "ru") == "Факт"
    assert _lookups("remote_fact", "hit") == hit0 + 1
    assert await shared.get_fact("Nobody", "No Song", "ru") is None
    assert _lookups("remote_fact", "miss") == miss0 + 1
    svc.lyrics[("metallica", "one")] = {"synced": "[00:01.00] x", "provider": "lrclib"}
    assert (await shared.get_lyrics("Metallica", "One"))["synced"] == "[00:01.00] x"
    assert _lookups("remote_lyrics", "hit") == lhit0 + 1
    hit1, miss1 = _lookups("remote_fact", "hit"), _lookups("remote_fact", "miss")
    svc.fail = True
    assert await shared.get_fact("Metallica", "Master of Puppets", "ru") == "Факт"   # локальная копия
    assert (_lookups("remote_fact", "hit"), _lookups("remote_fact", "miss")) == (hit1, miss1)
