"""Хакерские сценарии против веб-слоя (раунд 5, перед публичной публикацией).

Имитаем злоумышленника без авторизации: инъекции в video_id, гигантские и
мусорные запросы, ротация cookie, долбёжка лимитов, скрейпинг фактов,
подмены ключей кеша, проверка утечек IP. Сеть замокана по образцу
test_api.py / test_limits_analytics.py / test_web_media.py / test_facts.py.

Найденные дыры не чиним здесь (app.py вне зоны раунда): тест желаемого
поведения помечен xfail(strict=True) со ссылкой на finding в
docs/web-publish-checklist.md. Если дыру закрыли, строгий xfail уронит
suite и напомнит снять пометку.
"""
import asyncio
import re
import urllib.parse
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import facts as web_facts
from web.search_cache import cache_key

_SIZE = 5000  # «трек» в медиа-кеше: 5000 байт


# ---------- заготовки ----------

def _cand(vid="abc12345678"):
    return Candidate(vid, "Artist - Track", "Artist - Topic", 240, 1000, 0.9,
                     source="youtube")


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


@pytest.fixture
def engine(monkeypatch):
    """Движок мгновенного ответа: считает вызовы (доля живых поисков)."""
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
def media_engine(monkeypatch, tmp_path):
    """yt-dlp заменён файлом-заготовкой; считаем реальные загрузки."""
    state = {"calls": 0, "raise": None}

    async def fake_download(self, url, on_progress=None):
        state["calls"] += 1
        if state["raise"] is not None:
            raise state["raise"]
        dl_dir = tmp_path / "dl_x"
        dl_dir.mkdir(exist_ok=True)
        f = dl_dir / "track.m4a"
        f.write_bytes(b"ab" * (_SIZE // 2))
        vid = url.rsplit("=", 1)[-1]
        return (str(f), None,
                {"id": vid, "channel": "Artist - Topic",
                 "title": "Artist - Track"})

    monkeypatch.setattr("services.media.MediaService.download_audio", fake_download)
    return state


@pytest.fixture
def quiet_meta(monkeypatch):
    """Каскад Last.fm/iTunes и ffmpeg-теги без сети."""
    async def fake_resolve(self, info, video_id):
        return None

    def fake_enrich(path, *, track, artist, album="", year="",
                    artwork=None, fallback_thumb=None):
        return path

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    monkeypatch.setattr("services.tag_enrichment.enrich", fake_enrich)
    return None


@pytest.fixture
def fact_mocks(monkeypatch):
    """Факт-слой без сети: контекст, кеш и sonar-ответ под контролем."""
    state = {
        "ctx": {"artist": "Metallica", "track": "Master of Puppets",
                "album": "Master of Puppets", "year": "1986"},
        "cache": {},
        "sonar_calls": [],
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
        state["sonar_calls"].append({"artist": artist, "track": track})
        return state["sonar_reply"]

    monkeypatch.setattr(web_facts, "resolve_track_context", fake_resolve)
    monkeypatch.setattr(web_facts, "get_cached_fact", fake_get_cached)
    monkeypatch.setattr(web_facts, "save_cached_fact", fake_save_cached)
    monkeypatch.setattr(web_facts, "sonar_track_fact", fake_sonar)
    return state


def _client(monkeypatch, tmp_path, **env):
    """Приложение с env-ручками лимитов; данные и кеш медиа в tmp_path.

    Langfuse-ключи затираем пустыми: .env машины не должен включать трейсинг
    (и его сетевые таймауты) в хакерских прогонах."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_MEDIA_CACHE_DIR": str(tmp_path / "web-media"),
            "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "",
            "LANGFUSE_HOST": "", "WEB_LANGFUSE_PUBLIC_KEY": "",
            "WEB_LANGFUSE_SECRET_KEY": "",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    # scheme теста = scheme base_url: https нужен для проверки Secure-флага
    base_url = base.pop("__base_url", "http://test")
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app(), base_url=base_url)


def _bare_app(monkeypatch):
    """Приложение без TestClient (для прямых ASGI-вызовов), трейсинг выключен."""
    for k, v in (("BOT_TOKEN", "test-token"), ("BOTHUB_API_KEY", ""),
                 ("LASTFM_API_KEY", ""), ("LANGFUSE_PUBLIC_KEY", ""),
                 ("LANGFUSE_SECRET_KEY", ""), ("LANGFUSE_HOST", ""),
                 ("WEB_LANGFUSE_PUBLIC_KEY", ""), ("WEB_LANGFUSE_SECRET_KEY", ""),
                 ("WEB_CLEANUP_INTERVAL_SEC", "0")):
        monkeypatch.setenv(k, v)
    return web_app.create_app()


async def _raw_call_with_lifespan(app, path: str, query: bytes) -> int:
    """Прямой ASGI-вызов внутри запущенного lifespan (эндпоинт доходит до
    факт-слоя, а не падает на отсутствии pipeline)."""
    async with app.router.lifespan_context(app):
        return await _raw_asgi_call(app, path, query)


async def _raw_asgi_call(app, path: str, query: bytes,
                         cookie: str = "") -> int:
    """Прямой ASGI-вызов без HTTP-клиента: httpx режет URL длиннее ~64КБ,
    а злоумышленник таких ограничений не имеет."""
    scope = {"type": "http", "asgi": {"version": "3.0"},
             "http_version": "1.1", "method": "GET", "scheme": "http",
             "server": ("testserver", 80), "client": ("testclient", 50000),
             "root_path": "", "path": path, "query_string": query,
             "headers": [(b"host", b"testserver")]}
    if cookie:
        scope["headers"].append((b"cookie", cookie.encode("latin-1")))
    status = None

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    await app(scope, receive, send)
    return status


# ---------- 1. инъекции в video_id ----------

_STREAM_PATH_INJECTIONS = [
    "/api/stream/../../etc/passwd",
    "/api/stream/..%2F..%2Fetc%2Fpasswd",
    "/api/stream/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
    "/api/stream/etc%2Fpasswd",
    "/api/stream/%2E%2E%5Cwindows%5Csystem32",
    "/api/stream/abc%00def",
    "/api/stream/.", "/api/stream/..",
    "/api/stream/{c}".format(c="a" * 65),   # длиннее regex [A-Za-z0-9_-]{1,64}
]

_DOWNLOAD_PATH_INJECTIONS = [
    "/api/download/../../etc/passwd",
    "/api/download/%2e%2e%2f",
    "/api/download/%2e%2e%2fetc%2fpasswd%00m4a",
    "/api/download/..%5C..%5Csecret",
]


def test_stream_path_injection_no_fs_access(monkeypatch, tmp_path, media_engine):
    """Мусорные пути вместо video_id: 404 и ноль обращений к движку/диску."""
    with _client(monkeypatch, tmp_path) as c:
        for url in _STREAM_PATH_INJECTIONS:
            r = c.get(url)
            assert r.status_code in (400, 404), url
    assert media_engine["calls"] == 0


def test_download_path_injection_no_fs_access(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        for url in _DOWNLOAD_PATH_INJECTIONS:
            r = c.get(url)
            assert r.status_code in (400, 404), url
    assert media_engine["calls"] == 0


def test_stream_valid_shape_but_traversal_chars(monkeypatch, tmp_path, media_engine):
    """11 символов, но с путь-хитростями внутри: валидатор режет до диска."""
    with _client(monkeypatch, tmp_path) as c:
        for vid in ("../etc/passwd", "..\\/etc", "a..%2F..b", ".htaccess.",
                    "abc/def/ghi"):
            r = c.get("/api/stream/{v}".format(v=vid))
            assert r.status_code in (400, 404), vid
    assert media_engine["calls"] == 0


def test_fact_garbage_video_id_falls_back_to_q(monkeypatch, tmp_path, fact_mocks):
    """Мусорный video_id в факт-запросе не роняет эндпоинт: работаем по q."""
    with _client(monkeypatch, tmp_path, WEB_FACT_DAILY_LIMIT="10") as c:
        for vid in ("../../etc/passwd", "%00", "x" * 100):
            r = c.get("/api/fact", params={"q": "metallica", "video_id": vid})
            assert r.status_code == 200, vid
            assert "fact" in r.json()
        # похожий на настоящий id проходит контекст-путь (артист из контекста)
        r = c.get("/api/fact", params={"q": "metallica", "video_id": "abc-def-ghi"})
        assert r.status_code == 200
    artists = [call["artist"] for call in fact_mocks["sonar_calls"]]
    assert artists.count("") == 3  # мусорные id ушли по q, без артиста
    assert "Metallica" in artists  # валидный id собрал контекст


# ---------- 2. переполнение q ----------

def test_giant_q_search_400_via_raw_asgi(monkeypatch, tmp_path, engine):
    """100КБ запрос: 400 от валидатора, движок не зовётся."""
    app = _bare_app(monkeypatch)
    status = asyncio.run(
        _raw_asgi_call(app, "/api/search", b"q=" + b"a" * 100_000))
    assert status == 400
    assert engine["calls"] == []


def test_giant_q_20kb_400_full_stack(monkeypatch, tmp_path, engine):
    """20КБ через полный HTTP-стек (httpx такое пропускает): тоже 400."""
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search", params={"q": "a" * 20_000})
        assert r.status_code == 400
        r = c.get("/api/search/stream", params={"q": "a" * 20_000})
        assert r.status_code == 400
    assert engine["calls"] == []


def test_giant_q_sse_400_via_raw_asgi(monkeypatch, tmp_path, engine):
    app = _bare_app(monkeypatch)
    status = asyncio.run(
        _raw_asgi_call(app, "/api/search/stream", b"q=" + b"\xd0\xb0" * 50_000))
    assert status == 400


def test_control_chars_q_rejected(monkeypatch, tmp_path, engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search", params={"q": "\x00\x01\x02\x03\x04"})
        assert r.status_code == 400
    assert engine["calls"] == []


def test_giant_q_fact_400(monkeypatch, tmp_path, fact_mocks):
    app = _bare_app(monkeypatch)
    status = asyncio.run(
        _raw_call_with_lifespan(app, "/api/fact", b"q=" + b"a" * 100_000))
    assert status == 400
    assert fact_mocks["sonar_calls"] == []  # гигантский q не должен доходить до sonar


def test_fact_q_own_limit_300(monkeypatch, tmp_path, fact_mocks):
    """У факта свой потолок 300 (волна 11): фронт подставляет «артист + трек»
    карточки, это легитимно длиннее поискового лимита 150; 301 отбивается,
    ровно 300 доходит до факт-слоя (sonar), не 400."""
    app = _bare_app(monkeypatch)
    status = asyncio.run(
        _raw_call_with_lifespan(app, "/api/fact", b"q=" + b"a" * 301))
    assert status == 400
    assert fact_mocks["sonar_calls"] == []
    status = asyncio.run(
        _raw_call_with_lifespan(app, "/api/fact",
                                b"q=" + b"b" * web_app.MAX_Q_FACT_LEN +
                                b"&video_id=v1"))
    assert status == 200
    assert len(fact_mocks["sonar_calls"]) == 1


# ---------- 3. ротация куки msm_sid ----------

_GARBAGE_SIDS = ["", "not-a-uuid", "a" * 100, "../../etc/passwd",
                 "%00%01", "0123456789abcdef0123456789abcdefG"]


def test_cookie_rotation_server_just_reissues(monkeypatch, tmp_path, engine):
    """Спуфнутые/пустые/битые msm_sid: сервер спокойно выдаёт новую куку."""
    engine["out"] = _out()
    with _client(monkeypatch, tmp_path) as c:
        for sid in _GARBAGE_SIDS:
            r = c.get("/api/search", params={"q": "q"},
                      headers={"Cookie": "msm_sid={v}".format(v=sid)})
            assert r.status_code == 200
            set_cookie = r.headers.get("set-cookie", "")
            assert "msm_sid=" in set_cookie, sid
            assert "httponly" in set_cookie.lower()
            assert "samesite=lax" in set_cookie.lower()


def test_cookie_rotation_ip_limit_holds(monkeypatch, tmp_path, engine):
    """Ротация куки обнуляет уровень сессии, но НЕ уровень IP: 3 живых
    поиска, дальше стабильный 429 c Retry-After, сколько ни меняй куку."""
    engine["out"] = _out()
    sids = _GARBAGE_SIDS + [uuid.uuid4().hex for _ in range(25)]
    with _client(monkeypatch, tmp_path, WEB_RATE_LIMIT_PER_HOUR="3") as c:
        codes = []
        for i, sid in enumerate(sids):
            r = c.get("/api/search", params={"q": "трек {n}".format(n=i)},
                      headers={"Cookie": "msm_sid={v}".format(v=sid)})
            codes.append(r.status_code)
            if r.status_code == 429:
                assert int(r.headers["retry-after"]) >= 1
                assert r.json()["retry_after"] >= 1
    assert codes[:3] == [200, 200, 200]
    assert set(codes[3:]) == {429}
    assert len(engine["calls"]) == 3  # живых поисков ровно три


# ---------- 4. лестница лимитов: шторм поиска ----------

def test_ladder_25_fast_searches_stable_429(monkeypatch, tmp_path, engine):
    """25 быстрых поисков одного IP (сессия+IP = 5/ч): после лимита все
    ответы 429 с Retry-After, никаких 500/503, движок звался ровно 5 раз."""
    engine["out"] = _out()
    with _client(monkeypatch, tmp_path,
                 WEB_RATE_LIMIT_PER_HOUR="5",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="5") as c:
        codes = []
        for i in range(25):
            r = c.get("/api/search", params={"q": "запрос номер {n}".format(n=i)})
            codes.append(r.status_code)
            if r.status_code == 429:
                assert int(r.headers["retry-after"]) >= 1
                assert "detail" in r.json()
    assert codes[:5] == [200] * 5
    assert set(codes[5:]) == {429}
    assert len(engine["calls"]) == 5


def test_sse_storm_same_ladder(monkeypatch, tmp_path, engine):
    """SSE-шторм считается той же лестницей: 2 обычных + 2 потока, пятый
    запрос (любого вида) уже 429 обычным JSON до старта потока."""
    engine["out"] = _out()
    with _client(monkeypatch, tmp_path,
                 WEB_RATE_LIMIT_PER_HOUR="3",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="3") as c:
        assert c.get("/api/search", params={"q": "a"}).status_code == 200
        assert c.get("/api/search", params={"q": "b"}).status_code == 200
        r = c.get("/api/search/stream", params={"q": "c"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-accel-buffering"] == "no"
        r = c.get("/api/search/stream", params={"q": "d"})
        assert r.status_code == 429
        assert r.headers["content-type"].startswith("application/json")
        assert int(r.headers["retry-after"]) >= 1
        assert c.get("/api/search", params={"q": "e"}).status_code == 429
    assert len(engine["calls"]) == 3


# ---------- 5. download: дневной лимит и бесплатный Range ----------

def test_download_limit_range_free_and_unique_ids_burn(monkeypatch, tmp_path,
                                                       media_engine, quiet_meta):
    """Лимит 30/день (тут 2): Range-перемотки одного трека через
    /api/stream лимит не жгут (медиа-кеш), разные video_id на
    /api/download жгут по слоту; после 429 плеер продолжает играть."""
    with _client(monkeypatch, tmp_path, WEB_DOWNLOAD_DAILY_LIMIT="2") as c:
        # перемотки одного трека: 5 Range-запросов + полный
        assert c.get("/api/stream/aaaaaaaaaa1").status_code == 200
        for start in (0, 100, 500, 1000, 4000):
            r = c.get("/api/stream/aaaaaaaaaa1",
                      headers={"Range": "bytes={s}-{e}".format(s=start, e=start + 99)})
            assert r.status_code == 206
        assert media_engine["calls"] == 1  # скачан один раз, дальше кеш
        # два разных трека на скачивание: два слота
        assert c.get("/api/download/bbbbbbbbbb2").status_code == 200
        assert c.get("/api/download/cccccccccc3").status_code == 200
        # третий трек: дневной лимит исчерпан
        r = c.get("/api/download/dddddddddd4")
        assert r.status_code == 429
        assert "detail" in r.json()
        # движок качал ровно три трека (два скачали, третий отбил лимит ДО качки)
        assert media_engine["calls"] == 3
        # стрим недокачанного не пострадал: плеер жив даже при 429 скачиваний
        assert c.get("/api/stream/dddddddddd4").status_code == 200
        assert media_engine["calls"] == 4


def test_download_same_track_burns_slot_each_request(monkeypatch, tmp_path,
                                                      media_engine, quiet_meta):
    """Документация текущего поведения: повторное скачивание того же
    video_id снова тратит слот дневного лимита (лимит про запросы, не про
    уникальные треки). Кеш-файл готов, но счётчик идёт."""
    with _client(monkeypatch, tmp_path, WEB_DOWNLOAD_DAILY_LIMIT="2") as c:
        assert c.get("/api/download/eeeeeeeeee5").status_code == 200
        assert c.get("/api/download/eeeeeeeeee5").status_code == 200
        assert c.get("/api/download/eeeeeeeeee5").status_code == 429
    assert media_engine["calls"] == 1  # сам файл качался один раз


# ---------- 6. факт: лимит, кеш, пустой ответ ----------

def test_fact_limit_2_per_ip_and_cache_free_after_429(monkeypatch, tmp_path,
                                                      fact_mocks):
    """Скрейпинг фактов: 2 живых sonar-вызова на IP в день, третий трек
    429; закешированный трек остаётся бесплатным и после исчерпания."""
    tracks = [
        {"artist": "Metallica", "track": "Master of Puppets",
         "album": "", "year": ""},
        {"artist": "Daft Punk", "track": "One More Time",
         "album": "", "year": ""},
        {"artist": "Nirvana", "track": "Smells Like Teen Spirit",
         "album": "", "year": ""},
    ]
    with _client(monkeypatch, tmp_path) as c:  # лимит фактов по умолчанию = 2
        for i, ctx in enumerate(tracks[:2]):
            fact_mocks["ctx"] = ctx
            r = c.get("/api/fact", params={"q": "x", "video_id": "v{i}".format(i=i)})
            assert r.status_code == 200
            assert r.json()["cached"] is False
        fact_mocks["ctx"] = tracks[2]
        r = c.get("/api/fact", params={"q": "x", "video_id": "v2"})
        assert r.status_code == 429
        assert r.json()["remaining"] == 0
        # кеш-хит бесплатен даже после исчерпания лимита
        fact_mocks["ctx"] = tracks[0]
        r = c.get("/api/fact", params={"q": "x", "video_id": "v0"})
        assert r.status_code == 200
        assert r.json()["cached"] is True
    assert len(fact_mocks["sonar_calls"]) == 2  # оплачено ровно два


def test_fact_empty_sonar_not_cached_and_slot_burned(monkeypatch, tmp_path,
                                                     fact_mocks):
    """Пустой ответ sonar: 502, в кеш не пишется, но слот дня потрачен
    (отрицательный результат тоже оплачен), лимит 1 -> следующий 429."""
    fact_mocks["sonar_reply"] = ""
    with _client(monkeypatch, tmp_path, WEB_FACT_DAILY_LIMIT="1") as c:
        r = c.get("/api/fact", params={"q": "x", "video_id": "v1"})
        assert r.status_code == 502
        assert fact_mocks["saved"] == []  # пустышка в кеш не попала
        r = c.get("/api/fact", params={"q": "y", "video_id": "v2"})
        assert r.status_code == 429
    assert len(fact_mocks["sonar_calls"]) == 1


# ---------- 7. кеш поиска: нормализация против отравления ----------

def test_cache_key_normalization_unit():
    """Регистр, ё, пунктуация и пробелы схлопываются в один ключ; lang нет."""
    assert cache_key("Depeche Mode  ENJOY…", "ru") == cache_key("depeche mode enjoy", "ru")
    assert cache_key("Ёлка и ёлка", "ru") == cache_key("елка и елка", "ru")
    assert cache_key("Трек!", "ru") == cache_key("Трек", "ru")
    assert cache_key("трек …", "ru") == cache_key("  ТРЕК  ", "ru")
    assert cache_key("трек", "ru") != cache_key("трек", "en")
    assert cache_key("трек", "ru") != cache_key("другой трек", "ru")


def test_search_cache_hit_same_key_free(monkeypatch, tmp_path, engine):
    """Повтор запроса другой поверхностной формой: хит из кеша, движок не
    зовётся, слот лестницы не тратится (remaining не уменьшился)."""
    engine["out"] = _out(candidates=[_cand(vid="p1111111111") for _ in range(10)],
                         best_index=-1)  # pick_list кешируется
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/search", params={"q": "Depeche Mode ENJOY"})
        assert r1.status_code == 200 and r1.json()["status"] == "pick_list"
        rem1 = int(r1.headers["x-ratelimit-remaining"])
        r2 = c.get("/api/search", params={"q": "depeche mode enjoy…"})
        body = r2.json()
        assert body["cache"] is True
        assert int(r2.headers["x-ratelimit-remaining"]) == rem1  # хит бесплатный
    assert len(engine["calls"]) == 1


def test_search_cache_lang_split(monkeypatch, tmp_path, engine):
    """Тот же текст на другом lang: отдельный ключ, живой поиск."""
    engine["out"] = _out(candidates=[_cand(vid="p1111111111") for _ in range(10)],
                         best_index=-1)
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/search", params={"q": "touch", "lang": "ru"})
        r2 = c.get("/api/search", params={"q": "touch", "lang": "en"})
        assert "cache" not in r1.json()
        assert "cache" not in r2.json()
    assert len(engine["calls"]) == 2


def test_search_cache_context_exclude_bypass(monkeypatch, tmp_path, engine):
    """Уточнения и miss-цепочки (context/exclude) мимо кеша: ни чтения,
    ни записи. Отравить кеш уточнением нельзя."""
    engine["out"] = _out(candidates=[_cand(vid="p1111111111") for _ in range(10)],
                         best_index=-1)
    with _client(monkeypatch, tmp_path) as c:
        for _ in range(2):  # два одинаковых уточнения: оба живые
            r = c.get("/api/search", params={"q": "трек", "context": "прошлый"})
            assert "cache" not in r.json()
        r = c.get("/api/search", params={"q": "трек",
                                         "exclude": "aaaaaaaaaa1,bbbbbbbbbb2"})
        assert "cache" not in r.json()
        # чистый повтор после уточнений: кеш НЕ отравлен контекстом
        r = c.get("/api/search", params={"q": "трек"})
        assert "cache" not in r.json()
    assert len(engine["calls"]) == 4


def test_search_cache_not_poisoned_by_uncacheable(monkeypatch, tmp_path, engine):
    """degraded/empty/budget_exhausted в кеш не пишутся: следующий чистый
    запрос идёт живым путём, кеш не «заморожен» мусорным ответом."""
    engine["out"] = _out(degraded=True)
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/search", params={"q": "трек"})
        assert r1.json()["status"] == "degraded"
        engine["out"] = _out(candidates=[_cand()], best_index=0)
        r2 = c.get("/api/search", params={"q": "трек"})
        assert "cache" not in r2.json()
        assert r2.json()["status"] == "ok"
    assert len(engine["calls"]) == 2


# ---------- 8. Set-Cookie ----------

def test_cookie_flags_httponly_samesite_lax(monkeypatch, tmp_path, engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/")
        cookie = r.headers.get("set-cookie", "")
        assert "msm_sid=" in cookie
        assert "httponly" in cookie.lower()
        assert "samesite=lax" in cookie.lower()
        assert "path=/" in cookie.lower()
        # вторая просьба с валидной кукой: перевыдачи нет
        r2 = c.get("/")
        assert "set-cookie" not in r2.headers


def test_health_does_not_mint_cookie(monkeypatch, tmp_path, engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/health")
        assert "set-cookie" not in r.headers


def test_cookie_secure_flag(monkeypatch, tmp_path, engine):
    """Волна 60: Secure-флаг НЕ зависит от scheme (uvicorn без
    --proxy-headers всегда видит http за Caddy) — дефолт всегда Secure;
    локальный http-стенд выключает WEB_COOKIE_SECURE=0 (см. conftest)."""
    monkeypatch.delenv("WEB_COOKIE_SECURE", raising=False)
    with _client(monkeypatch, tmp_path, __base_url="http://test") as c:
        r = c.get("/")
        assert "secure" in r.headers.get("set-cookie", "").lower()



def test_events_rotation_still_limited(monkeypatch, tmp_path):
    """70 батчей с ротацией куки: IP-потолок должен остановить поток."""
    with _client(monkeypatch, tmp_path) as c:
        codes = set()
        for i in range(70):
            r = c.post("/api/events", json=[{"event": "seek"}],
                       headers={"Cookie": "msm_sid=garbage{i}".format(i=i)})
            codes.add(r.status_code)
    assert codes == {200, 429}


# ---------- 9. /api/stats и /api/events: никаких IP наружу ----------

def _walk_no_ip(node, path="root"):
    """Рекурсивная проверка: в ответе нет ip_hash, сырых IP и hex-хешей."""
    import ipaddress
    if isinstance(node, dict):
        for k, v in node.items():
            assert "ip_hash" not in k, path
            assert "ip" not in k.lower() or k in ("description",), path
            _walk_no_ip(v, path + "." + k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk_no_ip(v, path + "[{i}]".format(i=i))
    elif isinstance(node, str):
        try:
            ipaddress.ip_address(node)
            raise AssertionError("сырой IP в ответе: {p} = {v}".format(p=path, v=node))
        except ValueError:
            pass
        assert not re.fullmatch(r"[0-9a-f]{64}", node), \
            "похоже на хеш IP: {p}".format(p=path)


def test_stats_response_has_no_ip(monkeypatch, tmp_path, engine):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    app = web_app.create_app()
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        # события с «провокационными» props: IP-подобные строки
        batch = [
            {"event": "page_load", "props": {"ts": 100.0, "ref": "http://127.0.0.1/"}},
            {"event": "ghost_seen", "props": {"phrase": "127.0.0.1 трек"}},
            {"event": "search_done", "props": {"status": "ok"}},
        ]
        r = c.post("/api/events", json=batch)
        assert r.status_code == 200
        assert set(r.json()) == {"accepted"}  # ответ events: только счётчик
        s = c.get("/api/stats")
        assert s.status_code == 200
        _walk_no_ip(s.json())


def test_stats_xff_does_not_open_access(monkeypatch, tmp_path):
    """/api/stats определяет доступ по прямому адресу соединения: XFF из
    интернета статистику не открывает (сознательное правило эндпоинта)."""
    with _client(monkeypatch, tmp_path) as c:
        for xff in ("127.0.0.1", "127.0.0.1, 10.0.0.1", "::1"):
            r = c.get("/api/stats", headers={"X-Forwarded-For": xff})
            assert r.status_code == 403, xff
            assert "events" not in r.json()


# ---------- 10. фронт: статический анализ против XSS ----------

def test_front_no_dynamic_innerhtml():
    """title/channel приходят с YouTube (недоверенные): проверяем по
    исходнику app.js, что все innerHTML это статические SVG-константы,
    а URL движка собираются через encodeURIComponent."""
    src = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"
    text = src.read_text(encoding="utf-8")
    # каждый innerHTML = RHS начинается с '<svg' / SVG_-константы / пустая строка
    for m in re.finditer(r"\.innerHTML\s*=\s*(.{0,40})", text, re.S):
        rhs = m.group(1).strip()
        assert rhs.startswith(("'<svg", "SVG_", "''")), \
            "innerHTML с динамикой: " + rhs[:60]
    # хелпер el() ставит текст только через textContent
    assert re.search(r"node\.textContent = text;", text)
    # аудио и скачивание собирают URL с кодированием id
    assert re.search(r"audio\.src = '/api/stream/' \+ encodeURIComponent\(", text)
    assert re.search(r"dl\.href = '/api/download/' \+ encodeURIComponent\(", text)
    # json-данные карточки не проходят через eval/Function
    assert not re.search(r"\beval\s*\(", text)
    assert not re.search(r"new Function\s*\(", text)


# ---------- 11. защитные HTTP-заголовки (волна 9) ----------

# Фиксированные заголовки-константы (CSP проверяется отдельно по директивам:
# его список доменов меняется реже, но каждая директива load-bearing).
_STATIC_SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "strict-origin-when-cross-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
}


def _assert_security_headers(r):
    """Общие проверки защитных заголовков любого маршрута (волна 9):
    middleware web/app.py::SecurityHeadersMiddleware дописывает их в
    http.response.start одним местом — API, статика, SSE и Range одинаково."""
    for name, value in _STATIC_SECURITY_HEADERS.items():
        got = r.headers.get(name)
        assert got == value, "{n}: {g!r}".format(n=name, g=got)
    csp = r.headers.get("content-security-policy", "")
    assert csp, "CSP отсутствует"
    assert "frame-ancestors 'none'" in csp
    assert "default-src 'self'" in csp


def test_security_headers_on_index_and_health(monkeypatch, tmp_path, engine):
    """Главная (статика) и /api/health: заголовки на любом типе ответа."""
    with _client(monkeypatch, tmp_path) as c:
        for path in ("/", "/api/health"):
            r = c.get(path)
            assert r.status_code == 200, path
            _assert_security_headers(r)


def test_html_and_sse_no_cache_but_assets_free(monkeypatch, tmp_path, engine):
    """Политика кеша (волна 11): HTML-документ и SSE всегда no-cache —
    без Cache-Control браузер держит страницу по эвристике и может показать
    старую версию после обычной перезагрузки вкладки (сага «всё ещё не
    поменялся»). Ассеты (?v=N) политикой не накрываем: им хватает ETag."""
    with _client(monkeypatch, tmp_path) as c:
        page = c.get("/")
        assert page.status_code == 200
        # в.31: html усилен до no-store — no-cache не пробивал кеш IAB
        assert page.headers.get("cache-control") == "no-store"

        css = c.get("/styles/components.css")
        assert css.status_code == 200
        assert "cache-control" not in css.headers


def test_security_headers_on_api_search(monkeypatch, tmp_path, engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search", params={"q": "трек"})
        assert r.status_code == 200
        _assert_security_headers(r)


def test_security_headers_on_sse_stream(monkeypatch, tmp_path, engine):
    """SSE-поток (/api/search/stream) идёт через StreamingResponse —
    заголовки дописываются в response.start, тело не оборачивается."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search/stream", params={"q": "трек"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        _assert_security_headers(r)


def test_security_headers_on_range_audio(monkeypatch, tmp_path, media_engine,
                                         quiet_meta):
    """Range-раздача (206 Partial Content) — заголовки и на перемотке."""
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/stream/aaaaaaaaaa1",
                  headers={"Range": "bytes=0-99"})
        assert r.status_code == 206
        assert r.headers["content-range"].startswith("bytes 0-99/")
        _assert_security_headers(r)


def test_csp_directives_lockdown(monkeypatch, tmp_path, engine):
    """Ключевые директивы CSP: скрипты/запросы только свои, обложки — только
    из проверенных CDN каскада (ytimg + mzstatic; сверено по web/pipeline.py
    и services/metadata.py), инлайн разрешён ТОЛЬКО для стилей."""
    with _client(monkeypatch, tmp_path) as c:
        csp = c.get("/api/health").headers["content-security-policy"]

    def directive(name):
        m = re.search(r"\b{n}\s+([^;]+)".format(n=name), csp)
        return m.group(1).strip() if m else ""

    assert directive("script-src") == "'self'"  # инлайн-скриптов нет
    assert directive("connect-src") == "'self'"  # fetch/XHR/SSE только свои
    assert directive("style-src") == "'self' 'unsafe-inline'"  # инлайн-стили
    assert directive("frame-ancestors") == "'none'"
    assert directive("base-uri") == "'self'"
    assert directive("form-action") == "'self'"
    img = directive("img-src")
    for host in ("https://i.ytimg.com", "https://cf.ytimg.com",
                 "https://is1-ssl.mzstatic.com", "https://*.mzstatic.com"):
        assert host in img, host
    # никаких послаблений: внешние источники только https, голых * нет
    # (единственные шаблоны — подкдомены CDN обложек)
    assert "http:" not in csp
    assert "*" not in csp.replace("https://*.mzstatic.com", "") \
                       .replace("https://*.last.fm", "")


def test_no_cors_headers_anywhere(monkeypatch, tmp_path, engine):
    """CORS в проекте не включён (same-origin): ни один ответ, включая
    OPTIONS-префлайт, не несёт Access-Control-Allow-* — внешний сайт не
    может читать ответы API из браузера жертвы."""
    with _client(monkeypatch, tmp_path) as c:
        for method, path in (("options", "/api/search"),
                             ("options", "/"),
                             ("get", "/api/health"),
                             ("post", "/api/resolve")):
            r = getattr(c, method)(path)
            cors = [k for k in r.headers.keys()
                    if k.lower().startswith("access-control-")]
            assert cors == [], "{m} {p}: {c}".format(m=method.upper(),
                                                     p=path, c=cors)


def test_hsts_not_set_on_http(monkeypatch, tmp_path, engine):
    """HSTS сознательно НЕ включён, пока стенды на http (включим с TLS,
    docs/web-publish-checklist.md раздел 1): преждевременный max-age убил
    бы http-доступ к стенду по IP."""
    with _client(monkeypatch, tmp_path) as c:
        assert "strict-transport-security" not in c.get("/api/health").headers


# ---------- 12. context/exclude и Unicode-форматные символы (волна 27) ----------

def test_context_giant_400_both_endpoints(monkeypatch, tmp_path, engine):
    """context (уточнение «ещё») — те же рамки, что q: 3000 символов — 400
    на /api/search и /api/search/stream, движок не зовётся."""
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search", params={"q": "трек", "context": "с" * 3000})
        assert r.status_code == 400
        r = c.get("/api/search/stream", params={"q": "трек", "context": "с" * 3000})
        assert r.status_code == 400
    assert engine["calls"] == []


def test_context_control_and_format_chars_400(monkeypatch, tmp_path, engine):
    """ctrl-символы и Unicode-Cf (RLO/ZWSP/ZWJ/BOM) в context — 400:
    уточнение не может проносить bidi-спуфинг мимо рамок q."""
    with _client(monkeypatch, tmp_path) as c:
        for bad in ("прошлый\x00запрос", "прошлый\u202bзапрос",
                    "прошлый\u200bзапрос", "прошлый\u200dзапрос",
                    "прошлый\ufeffзапрос"):
            r = c.get("/api/search", params={"q": "трек", "context": bad})
            assert r.status_code == 400, repr(bad)
    assert engine["calls"] == []


def test_q_format_chars_400_emoji_diacritics_pass(monkeypatch, tmp_path, engine):
    """Cf в самом q (ZWSP/ZWJ/RLO/LRO/LRE/BOM/LRI) — 400 на обоих
    эндпоинтах; эмодзи (So) и диакритика (Mn) — не Cf и проходят свободно."""
    with _client(monkeypatch, tmp_path) as c:
        for bad in ("трек\u202bпесня", "трек\u202epесня", "трек\u202dпесня",
                    "трек\u200bпесня", "трек\u200dпесня", "трек\ufeffпесня",
                    "трек\u2066песня"):
            r = c.get("/api/search", params={"q": bad})
            assert r.status_code == 400, repr(bad)
            r = c.get("/api/search/stream", params={"q": bad})
            assert r.status_code == 400, repr(bad)
        for good in ("Beyoncé 🎸", "Жанна Агузарова 🤘", "Mötley Crüe"):
            r = c.get("/api/search", params={"q": good})
            assert r.status_code == 200, good
    assert len(engine["calls"]) == 3  # легитимные дошли, мусор — нет


def test_exclude_garbage_400_both_endpoints(monkeypatch, tmp_path, engine):
    """exclude — только список video_id (11 символов [A-Za-z0-9_-], <= 20):
    короткие id, путь-обходы, юникод, null-байт, «запятая забыта» и
    переполнение списка — 400 до движка на обоих эндпоинтах."""
    bad_lists = [
        "vid1",                                        # не 11 символов
        "aaaaaaaaaa1,../../../etc/passwd",             # path traversal
        "aaaaaaaaaa1,трек",                            # юникод вместо id
        "aaaaaaaaaa1,%00bbbbbbbbbb2",                  # null-байт
        "aaaaaaaaaa1 bbbbbbbbbb2",                     # пробел вместо запятой
        "aaaaaaaaaa1," + "x" * 12,                     # 12-символьный id
        ",".join("{i:011d}".format(i=i) for i in range(21)),  # 21 элемент
    ]
    with _client(monkeypatch, tmp_path) as c:
        for bad in bad_lists:
            r = c.get("/api/search", params={"q": "трек", "exclude": bad})
            assert r.status_code == 400, bad
            r = c.get("/api/search/stream", params={"q": "трек", "exclude": bad})
            assert r.status_code == 400, bad
    assert engine["calls"] == []


def test_legit_context_exclude_200(monkeypatch, tmp_path, engine):
    """Контракт легитимного фронта не задет (app.js buildApiUrl):
    context = прошлый запрос ровно в потолок 150, exclude = цепочка
    11-символьных id (20 штук, пустые элементы от запятых подряд
    допускаются) — оба эндпоинта 200, движок получает распарсенный set."""
    engine["out"] = _out(candidates=[], best_index=-1)
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search", params={
            "q": "ещё такой же",
            "context": "п" * web_app.MAX_CONTEXT_LEN,
            "exclude": "aaaaaaaaaa1, bbbbbbbbbb2,,cccccccccc3"})
        assert r.status_code == 200
        ids = ",".join("{i:011d}".format(i=i) for i in range(
            web_app.MAX_EXCLUDE_IDS))
        r = c.get("/api/search/stream", params={"q": "трек", "exclude": ids})
        assert r.status_code == 200
    assert len(engine["calls"]) == 2


def test_fact_q_format_chars_400(monkeypatch, tmp_path, fact_mocks):
    """Cf-фильтр и в факте (q уходит в sonar и рисуется на странице):
    U+202B в q — 400 до лимита и до платного вызова. Сырой ASGI-путь шлёт
    query percent-encoded — как настоящий клиент (голые UTF-8 байты
    Starlette декодирует latin-1, и Cf-символ до эндпоинта не доживает)."""
    app = _bare_app(monkeypatch)
    status = asyncio.run(
        _raw_call_with_lifespan(
            app, "/api/fact",
            ("q=" + urllib.parse.quote("трек\u202bфакт")).encode("ascii")))
    assert status == 400
    assert fact_mocks["sonar_calls"] == []
