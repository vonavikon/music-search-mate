"""Волна 20: браузерный кеш стрима — Cache-Control на аудио-ответах +
маяк /api/stream/{id}/hit (счётчик plays живёт при уходе хитов в кеш)."""
import web.app as web_app
from fastapi.testclient import TestClient
from web.media import audio_response


def _client(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    with TestClient(app) as c:
        yield c


def test_audio_response_cache_control_200(tmp_path):
    f = tmp_path / "x.m4a"
    f.write_bytes(b"\x00" * 128)
    r = audio_response(f, None)
    assert r.status_code == 200
    assert r.headers["cache-control"] == "private, max-age=86400"
    assert r.headers["accept-ranges"] == "bytes"


def test_audio_response_cache_control_206(tmp_path):
    f = tmp_path / "x.m4a"
    f.write_bytes(b"\x00" * 128)
    r = audio_response(f, "bytes=0-63")
    assert r.status_code == 206
    assert r.headers["cache-control"] == "private, max-age=86400"
    assert r.headers["content-range"] == "bytes 0-63/128"


def test_audio_response_416_no_cache(tmp_path):
    f = tmp_path / "x.m4a"
    f.write_bytes(b"\x00" * 128)
    r = audio_response(f, "bytes=9999-")
    assert r.status_code == 416
    assert "cache-control" not in r.headers


def test_stream_hit_bumps_plays(monkeypatch):
    client_gen = _client(monkeypatch)
    client = next(client_gen)
    calls = []

    async def bump(vid):
        calls.append(vid)
        return len(calls)

    app_obj = client.app
    app_obj.state.meta.bump_plays = bump
    r = client.post("/api/stream/Pbwaq0E80hQ/hit")
    assert r.status_code == 204
    assert calls == ["Pbwaq0E80hQ"]
    client_gen.close()


def test_stream_hit_bad_id_silent(monkeypatch):
    client_gen = _client(monkeypatch)
    client = next(client_gen)
    r = client.post("/api/stream/!!!/hit")
    assert r.status_code == 204
    client_gen.close()
