"""Тесты медиа-эндпоинтов и SSE (tests/web/). Без сети: yt-dlp (MediaService),
каскад метаданных и ffmpeg-теги замоканы; кеш — во временном каталоге pytest."""
import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut

_SIZE = 5000  # «трек» из 5000 байт паттерна


# ---------- заготовки ----------

def _cand(vid="abc12345678", title="Nirvana - Smells Like Teen Spirit",
          channel="Nirvana - Topic", score=0.9):
    return Candidate(vid, title, channel, 240, 1000, score, source="youtube")


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


@pytest.fixture
def media_engine(monkeypatch, tmp_path):
    """Подмена MediaService.download_audio: пишет файл-заготовку в dl-каталог,
    возвращает (путь, thumb, info). Считает вызовы — база для тестов кеша."""
    state = {"calls": 0, "raise": None, "sleep": 0.0}

    async def fake_download(self, url, on_progress=None):
        state["calls"] += 1
        if state["sleep"]:
            await asyncio.sleep(state["sleep"])
        if state["raise"] is not None:
            raise state["raise"]
        dl_dir = tmp_path / "dl_x"
        dl_dir.mkdir(exist_ok=True)
        f = dl_dir / "track.m4a"
        f.write_bytes(bytes(range(256)) * (_SIZE // 256) + b"\x00" * (_SIZE % 256))
        vid = url.rsplit("=", 1)[-1]
        return (str(f), None,
                {"id": vid, "channel": "Nirvana - Topic",
                 "title": "Nirvana - Smells Like Teen Spirit (Official Video)"})

    monkeypatch.setattr("services.media.MediaService.download_audio", fake_download)
    return state


@pytest.fixture
def fast_dl(monkeypatch):
    """Подмена web.media._run_cmd (быстрый путь): yt-dlp «скачивает» файл по
    шаблону -o (+ info.json), ffmpeg-ремукс копирует байты. Управление: ext
    (.m4a/.webm/...), yt_rc / ffmpeg_rc (ненулевой rc = команда «упала»).
    Перекрывает autouse-заглушку _no_real_subprocess из conftest (LIFO)."""
    state = {"yt": [], "ffmpeg": [], "ext": ".m4a", "yt_rc": 0, "ffmpeg_rc": 0}

    async def fake_run_cmd(args, timeout):
        if "yt-dlp" in args[0]:
            state["yt"].append(args)
            if state["yt_rc"] != 0:
                return state["yt_rc"], b"yt-dlp fast test failure"
            i = args.index("-o")
            out = args[i + 1]
            media = out.replace("%(ext)s", state["ext"].lstrip("."))
            Path(media).write_bytes(
                bytes(range(256)) * (_SIZE // 256) + b"\x00" * (_SIZE % 256))
            if "--write-info-json" in args:
                info = out.replace("%(ext)s", "info.json")
                Path(info).write_text(json.dumps({
                    "id": "x", "channel": "Nirvana - Topic",
                    "title": "Nirvana - Smells Like Teen Spirit (Official Video)",
                    "duration": 240}), encoding="utf-8")
            return 0, b""
        state["ffmpeg"].append(args)
        if state["ffmpeg_rc"] != 0:
            return state["ffmpeg_rc"], b"ffmpeg remux test failure"
        src = Path(args[args.index("-i") + 1])
        Path(args[-1]).write_bytes(src.read_bytes())
        return 0, b""

    monkeypatch.setattr("web.media._run_cmd", fake_run_cmd)
    return state


@pytest.fixture
def resolve_meta(monkeypatch):
    """Подмена каскада Last.fm/iTunes (как test_api.card_meta)."""
    state = {"meta": None, "calls": 0}

    async def fake_resolve(self, info, video_id):
        state["calls"] += 1
        return state["meta"]

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return state


@pytest.fixture
def enrich(monkeypatch):
    """ffmpeg-теги -> no-op (считаем вызовы; файл не меняем)."""
    state = {"calls": []}

    def fake_enrich(path, *, track, artist, album="", year="",
                    artwork=None, fallback_thumb=None):
        state["calls"].append({"path": path, "track": track, "artist": artist,
                               "album": album, "artwork": artwork})
        return path

    monkeypatch.setattr("services.tag_enrichment.enrich", fake_enrich)
    return state


def _client(monkeypatch, tmp_path, **env):
    """Приложение с кешем в tmp_path, без фоновой чистки и с бесплатным поиском."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_MEDIA_CACHE_DIR": str(tmp_path / "web-media"),
            "WEB_CLEANUP_INTERVAL_SEC": "0"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app())


def _parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith("event: "):
            continue  # именованный кадр (event: cand — очередь обложек)
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


# ---------- /api/stream: Range ----------

def test_stream_full_200_no_range(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/stream/vid11111111")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mp4"
    assert r.headers["accept-ranges"] == "bytes"
    assert int(r.headers["content-length"]) == _SIZE
    assert len(r.content) == _SIZE


def test_stream_range_206_single_part(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        full = c.get("/api/stream/vid11111111").content
        r = c.get("/api/stream/vid11111111", headers={"Range": "bytes=100-299"})
    assert r.status_code == 206
    assert r.headers["content-type"] == "audio/mp4"
    assert r.headers["content-range"] == f"bytes 100-299/{_SIZE}"
    assert int(r.headers["content-length"]) == 200
    assert r.content == full[100:300]  # точный срез полного файла


def test_stream_range_206_multipart(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        full = c.get("/api/stream/vid11111111").content
        r = c.get("/api/stream/vid11111111",
                  headers={"Range": "bytes=0-9,100-109"})
    assert r.status_code == 206
    assert r.headers["content-type"].startswith("multipart/byteranges; boundary=")
    body = r.content
    # обе части присутствуют целиком, с корректными Content-Range
    assert full[0:10] in body and full[100:110] in body
    assert b"Content-Range: bytes 0-9/5000" in body
    assert b"Content-Range: bytes 100-109/5000" in body
    # части не перекрываются и завершаются boundary
    assert body.rstrip().endswith(b"--")


def test_stream_range_end_clamped_to_size(monkeypatch, tmp_path, media_engine):
    """end за концом файла зажимается к size-1 — это законный 206."""
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/stream/vid11111111", headers={"Range": "bytes=4990-999999"})
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes 4990-4999/{_SIZE}"
    assert len(r.content) == 10


def test_stream_range_start_beyond_end_416(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/stream/vid11111111", headers={"Range": "bytes=6000-"})
    assert r.status_code == 416
    assert r.headers["content-range"] == f"bytes */{_SIZE}"


# ---------- /api/stream: кеш и ошибки ----------

def test_stream_second_request_from_cache(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        r1 = c.get("/api/stream/vid22222222")
        r2 = c.get("/api/stream/vid22222222",
                   headers={"Range": "bytes=0-99"})
    assert r1.status_code == 200 and r2.status_code == 206
    assert media_engine["calls"] == 1  # перекачки нет


def test_stream_garbage_id_404(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        # мусорный id: путь-инъекция и небезопасные символы отсекаются до диска
        assert c.get("/api/stream/..%2Fetc%2Fpasswd").status_code == 404
        assert c.get("/api/stream/bad..id").status_code == 404
        assert c.get("/api/stream/").status_code == 404
    assert media_engine["calls"] == 0  # движок не звался


def test_stream_engine_fail_404(monkeypatch, tmp_path, media_engine):
    media_engine["raise"] = RuntimeError("yt-dlp circuit open")
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/stream/vid33333333")
    assert r.status_code == 404
    assert "detail" in r.json() and "yt-dlp" not in r.json()["detail"]


def _minimal_cfg():
    """Минимальный Config для WebMedia (без обращения к .env-секретам)."""
    from config import Config
    return Config(
        bot_token="t", bothub_api_key="", bothub_base="", llm_model="",
        llm_model_sonar="", max_concurrent_downloads=1, temp_ttl_minutes=30,
        user_rate_limit_per_hour=20, lastfm_api_key="",
        langfuse_public_key="", langfuse_secret_key="", langfuse_host="",
        langfuse_environment="development", tg_api_id=0, tg_api_hash="",
        local_bot_api_url="", allowed_user_ids=(), bot_owner_id=0,
        search_daily_limit=1, url_daily_limit=1, global_daily_search_budget=1,
        fact_daily_limit=1, global_daily_fact_budget=1, video_daily_limit=1,
        sends_daily_limit=1, url_allowed_hosts=(), data_retention_days=1,
    )


def test_prepare_concurrent_single_download(monkeypatch, tmp_path, media_engine):
    """Параллельные prepare одного id качают один раз (lock + double-check)."""
    from web.media import WebMedia
    media_engine["sleep"] = 0.05
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")

    async def run():
        return await asyncio.gather(*(media.prepare("vid44444444") for _ in range(3)))

    paths = asyncio.run(run())
    assert media_engine["calls"] == 1
    assert all(p == paths[0] for p in paths)


# ---------- prepare: быстрый путь без перекодировки ----------

def test_prepare_fast_path_downloads_ready_m4a(tmp_path, fast_dl, media_engine):
    """yt-dlp БЕЗ --extract-audio/--audio-quality: готовый m4a (AAC) не
    реэнкодится, файл в кеше сразу после скачивания, движок не звался."""
    from web.media import WebMedia
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    path = asyncio.run(media.prepare("fast1111111"))
    assert path.name == "fast1111111.m4a"
    assert path.is_file() and path.stat().st_size == _SIZE
    (args,) = fast_dl["yt"]
    i = args.index("-f")
    assert args[i + 1] == "bestaudio[ext=m4a]/bestaudio[ext=aac]/bestaudio"
    assert "--extract-audio" not in args       # нет перекодировки ffmpeg VBR
    assert "--audio-quality" not in args
    assert fast_dl["ffmpeg"] == []             # ни ремукса, ни реэнкода
    assert media_engine["calls"] == 0          # движковый путь не понадобился
    # info.json быстрого пути — вход каскада тегов, чтобы /api/download не
    # перекачивал трек движком
    assert json.loads((tmp_path / "web-media" / "fast1111111.info.json")
                      .read_text(encoding="utf-8"))["channel"] == "Nirvana - Topic"


def test_prepare_fast_path_remuxes_webm(tmp_path, fast_dl, media_engine):
    """Не-m4a исходник (webm/opus): ремукс копированием кодака — ffmpeg ровно
    раз, .webm после ремукса удалён, в кеше лежит {id}.m4a."""
    from web.media import WebMedia
    fast_dl["ext"] = ".webm"
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    path = asyncio.run(media.prepare("fast2222222"))
    assert path.name == "fast2222222.m4a"
    assert path.is_file() and path.stat().st_size == _SIZE
    assert len(fast_dl["ffmpeg"]) == 1
    (ff,) = fast_dl["ffmpeg"]
    assert ff[0] == "ffmpeg" and "-vn" in ff
    i = ff.index("-acodec")
    assert ff[i + 1] == "copy"                  # копирование, не реэнкод
    assert not (tmp_path / "web-media" / "fast2222222.webm").exists()
    assert media_engine["calls"] == 0


def test_prepare_fast_remux_fail_falls_back_to_engine(tmp_path, fast_dl,
                                                      media_engine):
    """Ремукс не удался (opus в m4a не лезет и т.п.) — движковый путь как
    раньше: полный --extract-audio, битый .webm из кеша убран."""
    from web.media import WebMedia
    fast_dl["ext"] = ".webm"
    fast_dl["ffmpeg_rc"] = 1
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    path = asyncio.run(media.prepare("fast3333333"))
    assert path.name == "fast3333333.m4a" and path.is_file()
    assert len(fast_dl["ffmpeg"]) == 1
    assert media_engine["calls"] == 1           # фолбэк на движок
    assert not (tmp_path / "web-media" / "fast3333333.webm").exists()
    assert not (tmp_path / "web-media" / "fast3333333.remux.m4a").exists()


def test_prepare_fast_ytdlp_fail_falls_back_to_engine(tmp_path, fast_dl,
                                                      media_engine):
    """Быстрый yt-dlp упал (rc!=0 / формат недоступен) — движковый фолбэк,
    наружу поведение prepare то же: готовый {id}.m4a в том же кеше."""
    from web.media import WebMedia
    fast_dl["yt_rc"] = 1
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    path = asyncio.run(media.prepare("fast7777777"))
    assert path.name == "fast7777777.m4a" and path.is_file()
    assert media_engine["calls"] == 1


def test_prepare_cached_hit_skips_ytdlp_and_touches_mtime(tmp_path, fast_dl,
                                                          media_engine):
    """Повторный prepare готового файла НЕ зовёт yt-dlp (кеш) и обновляет
    mtime: популярный трек не забирает TTL-чистка."""
    from web.media import WebMedia
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    p1 = asyncio.run(media.prepare("fast44444444"))
    old = time.time() - 3600
    os.utime(p1, (old, old))                    # «файл час как лежит»
    p2 = asyncio.run(media.prepare("fast44444444"))
    assert p2 == p1
    assert len(fast_dl["yt"]) == 1              # перекачки нет
    assert p2.stat().st_mtime > old             # touch продлил жизнь кеша


def test_prepare_total_timeout_caps_fast_path(tmp_path, fast_dl, media_engine,
                                              monkeypatch):
    """Общий потолок prepare: зависший yt-dlp отменяется по таймауту,
    /api/stream получит исключение (404), а не вечное ожидание."""
    from web.media import WebMedia
    monkeypatch.setattr("web.media._PREPARE_TIMEOUT", 0.05)

    async def hang(args, timeout):
        await asyncio.sleep(5)

    monkeypatch.setattr("web.media._run_cmd", hang)
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(media.prepare("fast5555555"))
    assert media_engine["calls"] == 0           # фолбэк не успел — и не надо


def test_download_after_fast_stream_uses_cached_info(tmp_path, fast_dl,
                                                     media_engine, enrich):
    """/api/download после быстрого стрима НЕ перекачивает трек: info.json
    быстрого пути достаточен для каскада тегов (artist из канала)."""
    from web.media import WebMedia
    media = WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "web-media")
    asyncio.run(media.prepare("fast66666666"))
    tagged, filename = asyncio.run(media.prepare_download("fast66666666"))
    assert media_engine["calls"] == 0           # движок не дёргали
    assert enrich["calls"] and enrich["calls"][0]["artist"] == "Nirvana"
    assert tagged.name == "fast66666666.tagged.m4a"
    assert filename.endswith(".m4a")


# ---------- /api/download ----------

def test_download_headers_and_tags(monkeypatch, tmp_path, media_engine,
                                   resolve_meta, enrich):
    resolve_meta["meta"] = MetaOut(artist="Nirvana", track="Smells Like Teen Spirit",
                                   album="Nevermind", year="1991",
                                   artwork_url="https://itunes/x600.jpg")
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/download/vid55555555")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mp4"
    disp = r.headers["content-disposition"]
    assert disp.startswith("attachment;")
    # starlette кодирует пробелы через RFC 5987 (filename*=utf-8''...):
    # сравниваем после декодирования
    from urllib.parse import unquote
    assert "Nirvana-Smells" not in disp  # пробелы не вырезаются, а кодируются
    assert unquote(disp).endswith("Nirvana - Smells Like Teen Spirit.m4a")
    # теги пишутся тем же каскадом, что карточка: resolve + enrich с canonical полями
    assert resolve_meta["calls"] == 1
    assert enrich["calls"][0]["artist"] == "Nirvana"
    assert enrich["calls"][0]["track"] == "Smells Like Teen Spirit"
    assert enrich["calls"][0]["album"] == "Nevermind"
    # повторное скачивание берёт готовый tagged-файл из кеша
    with _client(monkeypatch, tmp_path) as c2:
        c2.get("/api/download/vid55555555")
    assert enrich["calls"] and len(enrich["calls"]) == 1


def test_download_daily_limit_429(monkeypatch, tmp_path, media_engine, resolve_meta):
    with _client(monkeypatch, tmp_path, WEB_DOWNLOAD_DAILY_LIMIT="2") as c:
        codes = [c.get("/api/download/vid66666666").status_code for _ in range(3)]
        last = c.get("/api/download/vid66666666").json()
    assert codes == [200, 200, 429]
    assert "detail" in last


def test_download_garbage_id_404(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        assert c.get("/api/download/%2E%2E%2Fsecret").status_code == 404
    assert media_engine["calls"] == 0


# ---------- /api/search/stream: SSE ----------

def test_sse_stages_before_result_with_card(monkeypatch, tmp_path, media_engine,
                                            resolve_meta):
    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        if on_progress:
            await on_progress("intro", "Понял, копаю…")
            await on_progress("search", "Ищу на YouTube…")
            await on_progress("rank", "Сравниваю кандидатов…")
        return _out(candidates=[_cand()], best_index=0)

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search/stream", params={"q": "nirvana smells"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-accel-buffering"] == "no"
    assert r.headers["cache-control"] == "no-cache"
    events = _parse_sse(r.text)
    kinds = [e["type"] for e in events]
    # все stage-события приходят ДО track; track (лучший выбран, волна 15)
    # — ДО result; result — последний
    assert kinds == ["stage", "stage", "stage", "track", "result"]
    assert events[0]["text"] == "Понял, копаю…"
    track = events[3]
    assert track["video_id"] == "abc12345678"
    assert track["title"]  # заголовок победителя для раннего прогрева фронта
    result = events[-1]
    assert isinstance(result["took_ms"], int)
    assert result["status"] == "ok"
    assert result["card"]["video_id"] == "abc12345678"
    assert result["card"]["artist"]  # канал без "- Topic"


def test_sse_error_event_on_exception(monkeypatch, tmp_path, media_engine):
    async def broken(description, bothub, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(web_pipeline, "search_candidates", broken)
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search/stream", params={"q": "anything"})
    assert r.status_code == 200  # поток открылся; ошибка — событием внутри
    events = _parse_sse(r.text)
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert "detail" in events[0] and "boom" not in events[0]["detail"]


def test_sse_timeout_error_event(monkeypatch, tmp_path, media_engine):
    async def slow(description, bothub, **kw):
        await asyncio.sleep(0.5)
        return _out()

    monkeypatch.setattr(web_pipeline, "search_candidates", slow)
    monkeypatch.setattr(web_app, "SEARCH_TIMEOUT_SEC", 0.05)
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search/stream", params={"q": "slow"})
    events = _parse_sse(r.text)
    assert [e["type"] for e in events] == ["error"]
    assert events[0]["detail"]  # локализованный текст таймаута


def test_sse_empty_q_400(monkeypatch, tmp_path, media_engine):
    with _client(monkeypatch, tmp_path) as c:
        r = c.get("/api/search/stream", params={"q": "   "})
    assert r.status_code == 400
    assert "detail" in r.json()


def test_sse_rate_limit_shared_with_search(monkeypatch, tmp_path, media_engine):
    """Окно лимита общее с /api/search: 2 запроса любых типов, третий — 429."""
    async def fake_search(description, bothub, **kw):
        return _out()

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    with _client(monkeypatch, tmp_path, WEB_RATE_LIMIT_PER_HOUR="2") as c:
        assert c.get("/api/search", params={"q": "x"}).status_code == 200
        assert c.get("/api/search/stream", params={"q": "x"}).status_code == 200
        r = c.get("/api/search/stream", params={"q": "x"})
        assert r.status_code == 429
        assert "detail" in r.json()
