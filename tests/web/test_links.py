"""Track links pasted into the search field: SoundCloud, Bandcamp and VK
(backlog item 7, server part).

A link to a track on another platform becomes a playable card the way a
YouTube link does. Contract under test:

S1  services/url_policy.py::allowed_link_host — the one host policy for the
    site and the bot (http/https, no userinfo, port 443 or none, host equal
    to an allowed one or a subdomain of it);
S2  link id: 11 characters [A-Za-z0-9_-], deterministic from the canonical
    URL (base64url(sha256(platform + "\\n" + url)) without padding, first 11
    characters; a collision takes the next 11 characters of the same digest);
S3  web/links.py: sqlite store web-links.db next to web-events.db, records
    unused for 30 days swept by the existing cleanup task, a store failure
    never crashes a request;
S4  POST /api/resolve accepts "url"; the metadata probe runs WITHOUT the
    YouTube cookie file and WITHOUT the EJS solver;
S5  /api/stream/{id}: a stored id downloads from the stored URL through the
    engine fallback only (no fast path, no cookies, no solver);
S6  /api/download/{id}: the same path and the same daily limit as a YouTube id;
S7  /t/{id} resolves through the store;
S8  limits: the existing resolve and stream limiters; msm_link_resolve_total;
S9  analytics: "link_open" in the allowlist, the resolve_open twin as for
    YouTube, and the URL itself never reaches web_events or the log.

No network and no child process: an autouse fixture closes the sockets and
refuses asyncio.create_subprocess_exec, the media service is mocked in every
test (extract_url_meta and download_audio record their keyword arguments),
the metadata cascade, ffmpeg tags and the search are stubbed too.
"""
import asyncio
import base64
import hashlib
import inspect
import json
import logging
import os
import re
import socket
import sqlite3
import time
import traceback
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import config
import web.app as web_app
import web.facts as web_facts
import web.media as web_media
import web.ogimage as web_ogimage
import web.pipeline as web_pipeline
from config import Config
from services import url_policy
from services.llm_search import Candidate, SearchOut
from services.media import MediaService
from web import analytics as web_analytics
from web import links as web_links

# ---------- data ----------

YT_VID = "E0ozmU9cJDg"            # ровно 11 символов [A-Za-z0-9_-]
YT_URL = f"https://www.youtube.com/watch?v={YT_VID}"

SC_URL = "https://soundcloud.com/forss/flickermood"
BC_URL = "https://bluehoursounds.bandcamp.com/track/mercurial/"
BC_CANON = "https://bluehoursounds.bandcamp.com/track/mercurial"
VK_URL = "https://vk.com/video-2001158501_456239479"
VK_AUDIO_URL = "https://vk.com/audio-2001158501_456239479"

# Field shapes yt-dlp really answers with (owner's probe, one metadata
# request each): SoundCloud gives title == track; Bandcamp repeats the
# artist inside title, the clean name sits in track.
SC_INFO = {"video_id": "123456", "title": "Flickermood", "channel": "Forss",
           "duration": 213.886, "extractor": "soundcloud",
           "artist": "Forss", "track": "Flickermood"}
BC_INFO = {"video_id": "1505282727", "title": "Gaiana - Gaiana - Mercurial",
           "channel": "Gaiana", "duration": 508.068, "extractor": "Bandcamp",
           "artist": "Gaiana", "track": "Gaiana - Mercurial"}
YT_INFO = {"video_id": YT_VID, "title": "Artist - Track",
           "channel": "Artist - Topic", "duration": 240, "extractor": "youtube"}

LINK_HOSTS = ("soundcloud.com", "bandcamp.com", "vk.com", "vk.ru", "vk.video",
              "music.vk.com")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_SIZE = 5000                     # «трек» из 5000 байт паттерна
_AUDIO = bytes(range(256)) * (_SIZE // 256) + b"\x00" * (_SIZE % 256)

_BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/605.1.15 (KHTML, like Gecko) "
               "Version/17.1 Safari/605.1.15")


# ---------- fixtures ----------

@pytest.fixture(autouse=True)
def _no_network_and_no_subprocess(monkeypatch):
    """Not one real socket and not one child process in this module: an
    attempt to connect, resolve a name or spawn a process fails the code
    path loudly instead of leaving the machine (the engine runs yt-dlp as a
    child process; an in-process socket guard alone would not see it)."""
    def _refuse(*args, **kwargs):
        raise OSError("network is disabled in tests/web/test_links.py")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)

    async def _no_exec(*args, **kwargs):
        raise OSError("subprocesses are disabled in tests/web/test_links.py")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _no_exec)


@pytest.fixture(autouse=True)
def _cascade_offline(monkeypatch):
    """The layers around the media service: the Last.fm/iTunes cascade (it
    reaches iTunes without any key), ffmpeg tag writing and the search."""
    async def no_meta(self, info, video_id):
        return None

    async def no_search(*args, **kwargs):
        return SearchOut(
            intent="this_track", signals={}, queries=["q"], assoc=[],
            candidates=[Candidate(YT_VID, "Artist - Track", "Artist - Topic",
                                  240, 1000, 0.9)],
            best_index=0, confidence="high")

    monkeypatch.setattr("services.metadata.MetadataService.resolve", no_meta)
    monkeypatch.setattr("services.tag_enrichment.enrich",
                        lambda path, **kwargs: path)
    monkeypatch.setattr(web_pipeline, "search_candidates", no_search)


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """The media service, mocked. extract_url_meta is the lazy singleton the
    resolve path borrows (web.facts._get_media_svc, as in the other resolve
    tests); download_audio is patched on the class because the audio cache
    owns its own MediaService. Both record (url, keyword arguments)."""
    state = {"info": dict(SC_INFO), "extract_calls": [], "download_calls": [],
             "extract_sleep": 0.0}

    class _StubMedia:
        async def extract_url_meta(self, url, **kwargs):
            state["extract_calls"].append((url, kwargs))
            if state["extract_sleep"]:
                await asyncio.sleep(state["extract_sleep"])
            if isinstance(state["info"], Exception):
                raise state["info"]
            return state["info"]

    async def fake_download(self, url, on_progress=None, **kwargs):
        state["download_calls"].append((url, kwargs))
        dl_dir = tmp_path / "dl_x"
        dl_dir.mkdir(exist_ok=True)
        (dl_dir / "track.m4a").write_bytes(_AUDIO)
        info = state["info"] if isinstance(state["info"], dict) else {}
        return (str(dl_dir / "track.m4a"), None,
                {"id": info.get("video_id") or "x",
                 "channel": info.get("channel") or "",
                 "title": info.get("title") or "",
                 "artist": info.get("artist") or "",
                 "track": info.get("track") or "",
                 "duration": info.get("duration") or 0})

    monkeypatch.setattr(web_facts, "_get_media_svc", lambda cfg: _StubMedia())
    monkeypatch.setattr("services.media.MediaService.download_audio",
                        fake_download)
    return state


# ---------- helpers ----------

def _data_dir() -> Path:
    """WEB_DATA_DIR of the test (conftest.py: tmp_path/web-data)."""
    return Path(os.environ["WEB_DATA_DIR"])


def _client(monkeypatch, **env):
    """App with every limiter wide open, the audio cache under the test's
    data directory and no background cleanup; a test narrows what it checks."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "", "LASTFM_API_KEY": "",
            "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_RESOLVE_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_STREAM_PER_HOUR": "100000",
            "WEB_MEDIA_CACHE_DIR": str(_data_dir() / "web-media")}
    base.update(env)
    for key, value in base.items():
        monkeypatch.setenv(key, value)
    return TestClient(web_app.create_app())


def _link_rows(link_id: str | None = None) -> list[dict]:
    """web-links.db through a second connection (WAL: app commits are visible)."""
    path = _data_dir() / "web-links.db"
    if not path.exists():
        return []
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        sql = ("SELECT link_id, url, platform, title, artist, channel, "
               "duration, created_ts, used_ts FROM web_links")
        if link_id is None:
            return [dict(r) for r in con.execute(sql)]
        return [dict(r) for r in con.execute(sql + " WHERE link_id=?", (link_id,))]
    finally:
        con.close()


def _event_rows() -> list[tuple]:
    path = _data_dir() / "web-events.db"
    if not path.exists():
        return []
    con = sqlite3.connect(path)
    try:
        return con.execute(
            "SELECT event, props, session_id, uid, search_id, src "
            "FROM web_events ORDER BY id").fetchall()
    finally:
        con.close()


def _drop_resolve_cache() -> None:
    """A «fresh process without the card cache»: the store on disk stays."""
    for suffix in ("", "-wal", "-shm"):
        path = _data_dir() / f"resolve-cache.db{suffix}"
        if path.exists():
            path.unlink()


def _resolve(c, url: str, **extra) -> dict:
    """POST /api/resolve by url; the card of a 200 answer."""
    r = c.post("/api/resolve", json={"url": url, **extra})
    assert r.status_code == 200, r.text
    return r.json()["card"]


def _metric(platform: str, outcome: str) -> float:
    return REGISTRY.get_sample_value(
        "msm_link_resolve_total",
        {"platform": platform, "outcome": outcome}) or 0.0


def _expected_id(platform: str, url: str, attempt: int = 0) -> str:
    """The id straight from the contract text, independent of the module."""
    digest = base64.urlsafe_b64encode(
        hashlib.sha256(f"{platform}\n{url}".encode()).digest()
    ).decode("ascii").rstrip("=")
    return digest[attempt * 11:(attempt + 1) * 11]


def _minimal_cfg() -> Config:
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


def _metas(text: str) -> dict:
    return dict(re.findall(
        r'<meta (?:property|name)="([^"]+)" content="([^"]*)">', text))


# =====================================================================
# S1. Host policy: services/url_policy.py::allowed_link_host
# =====================================================================

HOSTS = ("soundcloud.com", "bandcamp.com", "vk.com")


def test_host_policy_accepts_exact_host_and_subdomains():
    ok = url_policy.allowed_link_host
    for url in (
            "https://soundcloud.com/forss/flickermood",
            "https://m.soundcloud.com/forss/flickermood",     # a subdomain
            "https://api.soundcloud.com/tracks/1",
            "https://SOUNDCLOUD.COM/Forss",                   # the host is case-insensitive
            "http://soundcloud.com/forss/flickermood",        # plain http passes the policy
            "https://soundcloud.com:443/x",                   # the default port
            "https://bluehoursounds.bandcamp.com/track/mercurial/",
            "https://vk.com/audio-2001158501_456239479",
            "https://soundcloud.com",                         # the bare host
            "https://soundcloud.com/x?next=https://evil.example",  # a host in the query is text
            "https://soundcloud.com/x#https://evil.example",
    ):
        assert ok(url, HOSTS), url
    # the allowed list is normalized the same way as the host
    assert ok("https://m.soundcloud.com/x", ("SoundCloud.com", " bandcamp.com "))


def test_host_policy_rejects_lookalikes():
    ok = url_policy.allowed_link_host
    for url in (
            "https://soundcloud.com.evil.example/x",      # the allowed host as a prefix
            "https://evilsoundcloud.com/x",               # ...as a suffix, without a dot
            "https://notbandcamp.com/track/x",
            "https://xbandcamp.com/x",
            "https://evil.example/soundcloud.com/track",  # in the path
            "https://evil.example/?u=https://soundcloud.com/x",
            "https://soundcloud.com./x",                  # the trailing-dot form is another name
            "https://s0undcloud.com/x",
    ):
        assert not ok(url, HOSTS), url


def test_host_policy_rejects_userinfo():
    """https://soundcloud.com@evil.example/x names soundcloud.com before the
    @, but the request goes to evil.example. The policy wants no userinfo at
    all, so a real allowed host behind a userinfo is refused as well."""
    ok = url_policy.allowed_link_host
    assert not ok("https://soundcloud.com@evil.example/x", HOSTS)
    assert not ok("https://soundcloud.com:secret@evil.example/x", HOSTS)
    assert not ok("https://evil.example@soundcloud.com/x", HOSTS)
    assert not ok("https://user@soundcloud.com/forss/flickermood", HOSTS)
    assert not ok("https://soundcloud.com\\@evil.example/x", HOSTS)


def test_host_policy_rejects_other_schemes_and_ports():
    ok = url_policy.allowed_link_host
    for url in (
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,<script>alert(1)</script>",
            "ftp://soundcloud.com/x",
            "//soundcloud.com/x",                  # no scheme
            "soundcloud.com/forss",               # no scheme
            "https://soundcloud.com:8443/x",
            "https://soundcloud.com:444/x",
            "http://soundcloud.com:80/x",
            "https://soundcloud.com:notaport/x",
            "https://soundcloud.com:443:evil/x",
            "http://169.254.169.254/latest/meta-data",
            "http://localhost:6379",
            "https://[::1]/x",
            "https://127.0.0.1/x",
            "https://evil.example:443/x",
            "",
            "not a url",
            "https:///x",
            "https://",
    ):
        assert not ok(url, HOSTS), url


# =====================================================================
# S2. Canonical URL, platform and link id
# =====================================================================

def test_canonical_url_rules():
    can = url_policy.canonical_link_url
    # https, lowercased host, no fragment, no trailing slash
    assert can("http://SoundCloud.com/forss/flickermood/?t=30#top") == \
        "https://soundcloud.com/forss/flickermood?t=30"
    assert can("https://soundcloud.com") == "https://soundcloud.com"
    assert can("https://soundcloud.com/") == "https://soundcloud.com"
    assert can("https://SOUNDcloud.COM/") == "https://soundcloud.com"
    assert can("https://soundcloud.com:443/forss/flickermood") == \
        "https://soundcloud.com/forss/flickermood"
    # SoundCloud's ?in= (the playlist the visitor came from) is dropped,
    # every other parameter stays as written
    assert can("https://soundcloud.com/forss/flickermood/s-abc"
               "?in=forss/sets/night&si=Q2&t=12") == \
        "https://soundcloud.com/forss/flickermood/s-abc?si=Q2&t=12"
    assert can("https://soundcloud.com/forss/flickermood?in=forss/sets/night") == \
        "https://soundcloud.com/forss/flickermood"
    assert can("https://soundcloud.com/forss/flickermood?t=12&in=x") == \
        "https://soundcloud.com/forss/flickermood?t=12"
    assert can("https://soundcloud.com/forss/flickermood?%69n=x") == \
        "https://soundcloud.com/forss/flickermood"
    assert can("https://soundcloud.com/forss/flickermood?int=5&si=a%2Bb") == \
        "https://soundcloud.com/forss/flickermood?int=5&si=a%2Bb"
    # on other platforms «in» is an ordinary parameter
    assert can("https://x.bandcamp.com/track/a?in=list") == \
        "https://x.bandcamp.com/track/a?in=list"
    assert can("https://bluehoursounds.bandcamp.com/track/mercurial/?from=xl") == \
        "https://bluehoursounds.bandcamp.com/track/mercurial?from=xl"
    assert can("https://vk.com:443/audio-1_2?z=audio-1_2#/audio") == \
        "https://vk.com/audio-1_2?z=audio-1_2"
    assert can("https://music.vk.com/track/1/") == "https://music.vk.com/track/1"
    # no canonical form for what the policy refuses
    for url in ("https://user@soundcloud.com/a", "https://soundcloud.com:8443/a",
                "ftp://soundcloud.com/a", "soundcloud.com/a", "", "not a url",
                "https://soundcloud.com:bad/a"):
        assert can(url) is None, url


def test_link_id_is_11_chars_and_deterministic():
    lid = url_policy.link_id_for
    first = lid("soundcloud", SC_URL)
    assert ID_RE.fullmatch(first)
    assert first == lid("soundcloud", SC_URL)                 # deterministic
    assert first == _expected_id("soundcloud", SC_URL)        # straight from the contract
    # different URLs and different platforms never share an id
    others = {lid("soundcloud", "https://soundcloud.com/forss/other"),
              lid("soundcloud", "https://m.soundcloud.com/forss/flickermood"),
              lid("bandcamp", BC_CANON),
              lid("vk", "https://vk.com/audio-1_2"),
              lid("bandcamp", SC_URL)}                        # the same URL, another platform
    assert len(others | {first}) == 6
    assert all(ID_RE.fullmatch(i) for i in others)
    # the same track spelled differently is one id: the canonical URL feeds the digest
    assert lid("soundcloud", url_policy.canonical_link_url(
        "http://SOUNDCLOUD.com/forss/flickermood/?in=a/b&si=Q#x")) == \
        lid("soundcloud", "https://soundcloud.com/forss/flickermood?si=Q")


def test_link_id_collision_windows_come_from_the_same_digest():
    """The retry takes the NEXT 11 characters of the same digest. base64url of
    a sha256 digest is 43 characters without padding, so three full windows
    exist; the fourth window the contract allows («up to 4 attempts») is 10
    characters long, not a valid id, and the store reads it as «no window
    left»."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(
        f"soundcloud\n{SC_URL}".encode()).digest()).decode("ascii").rstrip("=")
    assert len(digest) == 43
    assert url_policy.link_id_for("soundcloud", SC_URL, 1) == digest[11:22]
    assert url_policy.link_id_for("soundcloud", SC_URL, 2) == digest[22:33]
    assert url_policy.link_id_for("soundcloud", SC_URL, 3) == digest[33:43]
    assert len(url_policy.link_id_for("soundcloud", SC_URL, 3)) == 10
    assert len({url_policy.link_id_for("soundcloud", SC_URL, i) for i in range(3)}) == 3


def test_link_platform_detection():
    parse = url_policy.parse_link
    assert parse("https://m.soundcloud.com/a/b") == \
        ("soundcloud", "https://m.soundcloud.com/a/b")
    assert parse(BC_URL) == ("bandcamp", BC_CANON)
    assert parse(VK_URL) == ("vk", VK_URL)
    assert parse("https://vk.ru/audio-1_2") == ("vk", "https://vk.ru/audio-1_2")
    assert parse("https://vk.video/video-1_2") == ("vk", "https://vk.video/video-1_2")
    assert parse("https://music.vk.com/track/1") == ("vk", "https://music.vk.com/track/1")
    # YouTube keeps the video_id path; other sites are not link hosts
    for url in ("https://youtu.be/" + YT_VID, YT_URL,
                "https://music.youtube.com/watch?v=" + YT_VID,
                "https://open.spotify.com/track/x",
                "https://soundcloud.com.evil.example/x",
                "https://soundcloud.com@evil.example/x", "javascript:alert(1)", ""):
        assert parse(url) is None, url
    assert url_policy.LINK_PLATFORMS == ("soundcloud", "bandcamp", "vk")


def test_link_hosts_agree_with_bot_list():
    """The site's LINK_HOSTS is a subset of the bot's list, every site host
    names a platform, and the bot's default list gained vk.ru and vk.video."""
    assert config.LINK_HOSTS == LINK_HOSTS
    assert set(config.LINK_HOSTS) <= set(config.URL_ALLOWED_HOSTS_DEFAULT)
    assert {"vk.ru", "vk.video"} <= set(config.URL_ALLOWED_HOSTS_DEFAULT)
    for host in config.LINK_HOSTS:
        assert url_policy.link_platform(f"https://x.{host}/a") is not None, host
    assert "youtube.com" not in config.LINK_HOSTS


def test_bot_config_default_hosts_come_from_the_constant(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.delenv("URL_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("BOT_TOKEN", "x")
    monkeypatch.setenv("BOTHUB_API_KEY", "x")
    cfg = config.load_config()
    assert cfg.url_allowed_hosts == config.URL_ALLOWED_HOSTS_DEFAULT
    assert {"youtube.com", "youtu.be", "music.youtube.com", "soundcloud.com",
            "bandcamp.com", "vk.com", "vk.ru", "vk.video"} <= set(cfg.url_allowed_hosts)


# =====================================================================
# S3. Store: web/links.py
# =====================================================================

def _rec(url: str, platform: str, title: str = "Track", artist: str = "Artist"):
    return {"url": url, "platform": platform, "title": title, "artist": artist,
            "channel": artist, "duration": 200}


def _table_rows(path: Path) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT COUNT(*) FROM web_links").fetchone()[0]
    finally:
        con.close()


async def test_store_save_get_touch_find(tmp_path):
    db = tmp_path / "web-links.db"
    store = web_links.LinkStore(db)
    assert not db.exists()                          # lazy: no file before the first use
    rid = await store.save(_rec(SC_URL, "soundcloud", "Flickermood", "Forss"))
    assert rid == _expected_id("soundcloud", SC_URL) and ID_RE.fullmatch(rid)
    assert db.exists()

    rec = await store.get(rid)
    now = time.time()
    assert rec["link_id"] == rid and rec["url"] == SC_URL
    assert rec["platform"] == "soundcloud" and rec["title"] == "Flickermood"
    assert rec["artist"] == "Forss" and rec["channel"] == "Forss"
    assert rec["duration"] == 200
    assert abs(rec["created_ts"] - now) < 5 and abs(rec["used_ts"] - now) < 5

    # get() touches used_ts
    con = sqlite3.connect(db)
    con.execute("UPDATE web_links SET used_ts=? WHERE link_id=?", (now - 1000, rid))
    con.commit()
    con.close()
    rec = await store.get(rid)
    assert rec["used_ts"] > now - 5

    # find_by_url; the same URL saved again is the same id with fresh metadata
    assert (await store.find_by_url(SC_URL))["link_id"] == rid
    assert await store.find_by_url("https://soundcloud.com/forss/other") is None
    again = await store.save(_rec(SC_URL, "soundcloud", "Flickermood (2019)", "Forss"))
    assert again == rid
    assert (await store.get(rid))["title"] == "Flickermood (2019)"
    assert _table_rows(db) == 1

    # what cannot be a link id never reaches the database
    assert await store.get("../x") is None
    assert await store.get("A" * 12) is None
    assert await store.get("") is None
    await store.aclose()


async def test_store_sweep_removes_records_unused_for_30_days(tmp_path):
    db = tmp_path / "web-links.db"
    store = web_links.LinkStore(db)
    old = await store.save(_rec("https://soundcloud.com/a/old", "soundcloud"))
    fresh = await store.save(_rec("https://soundcloud.com/a/fresh", "soundcloud"))
    con = sqlite3.connect(db)
    con.execute("UPDATE web_links SET used_ts=? WHERE link_id=?",
                (time.time() - 31 * 86400, old))
    con.commit()
    con.close()
    assert await store.sweep() == 1
    assert await store.get(old) is None
    assert (await store.get(fresh))["link_id"] == fresh
    assert await store.sweep() == 0                # nothing left to remove
    await store.aclose()


async def test_store_collision_retry(tmp_path, monkeypatch):
    """A digest collision is simulated: the first window of URL B is patched
    to return the id already stored for URL A. B then takes the next 11
    characters of its own digest, and the row of A is untouched."""
    store = web_links.LinkStore(tmp_path / "web-links.db")
    url_a = "https://soundcloud.com/a/one"
    url_b = "https://x.bandcamp.com/track/two"
    id_a = await store.save(_rec(url_a, "soundcloud"))
    real = web_links.link_id_for

    def fake(platform, url, attempt=0):
        if url == url_b and attempt == 0:
            return id_a                 # the simulated collision
        return real(platform, url, attempt)

    monkeypatch.setattr(web_links, "link_id_for", fake)
    id_b = await store.save(_rec(url_b, "bandcamp"))
    assert id_b == _expected_id("bandcamp", url_b, attempt=1)
    assert id_b != id_a
    assert (await store.get(id_a))["url"] == url_a
    assert (await store.get(id_b))["url"] == url_b
    await store.aclose()


async def test_store_parallel_saves_of_one_link_share_the_row(tmp_path):
    """Две вкладки открывают одну ссылку одновременно: одна запись, один
    идентификатор, ни одной ошибки уникальности."""
    store = web_links.LinkStore(tmp_path / "web-links.db")
    ids = await asyncio.gather(*[store.save(_rec(SC_URL, "soundcloud", f"T{i}", "Forss"))
                                 for i in range(6)])
    assert set(ids) == {_expected_id("soundcloud", SC_URL)}
    assert _table_rows(tmp_path / "web-links.db") == 1
    assert (await store.find_by_url(SC_URL))["link_id"] == ids[0]
    await store.aclose()


async def test_store_collision_exhausted_raises(tmp_path, monkeypatch):
    db = tmp_path / "web-links.db"
    store = web_links.LinkStore(db)
    url_a = "https://soundcloud.com/a/one"
    url_b = "https://soundcloud.com/a/two"
    id_a = await store.save(_rec(url_a, "soundcloud"))
    monkeypatch.setattr(web_links, "link_id_for",
                        lambda platform, url, attempt=0: id_a)
    with pytest.raises(web_links.LinkIdExhausted):
        await store.save(_rec(url_b, "soundcloud"))
    assert (await store.get(id_a))["url"] == url_a       # nothing was overwritten
    assert _table_rows(db) == 1
    await store.aclose()


# =====================================================================
# Engine: the YouTube network flags never travel to another platform
# =====================================================================

def _capture_ytdlp(monkeypatch):
    """A real MediaService; its subprocess is replaced by a capture of argv."""
    captured = []
    proc = AsyncMock()
    proc.returncode = 0
    proc.communicate.return_value = (b"", b"")

    async def fake_exec(*args, **kwargs):
        captured.append(list(args))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return captured, proc


def _flags(cmd: list) -> set:
    return {word for word in cmd if word.startswith("--")} | {
        cmd[i + 1] for i, word in enumerate(cmd[:-1])
        if word in ("--cookies", "--remote-components")}


async def test_engine_extract_and_download_skip_youtube_flags(monkeypatch, tmp_path):
    """With net_args=[] the yt-dlp argv carries neither --cookies nor
    --remote-components, even with a cookie file configured; the default call
    (YouTube) still gets both, as before."""
    cookie = tmp_path / "cookies.txt"
    cookie.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv("YTDLP_COOKIEFILE", str(cookie))
    monkeypatch.setattr("services.media.TEMP_DIR", tmp_path)
    svc = MediaService(2)
    captured, proc = _capture_ytdlp(monkeypatch)
    proc.communicate.return_value = (json.dumps(SC_INFO).encode(), b"")

    await svc.extract_url_meta(SC_URL, net_args=[])
    cmd = captured[-1]
    assert cmd[0].endswith("yt-dlp") and "--dump-json" in cmd and cmd[-1] == SC_URL
    assert "--cookies" not in _flags(cmd)
    assert "--remote-components" not in _flags(cmd)

    await svc.extract_url_meta(YT_URL)
    assert _flags(captured[-1]) >= {"--cookies", str(cookie),
                                    "--remote-components", "ejs:github"}

    sc_id = "123456"
    fake_m4a = tmp_path / f"{sc_id}.m4a"
    fake_m4a.write_text("fake")
    fake_info = tmp_path / f"{sc_id}.info.json"
    fake_info.write_text(json.dumps({"id": sc_id, "title": "Flickermood"}))
    monkeypatch.setattr("pathlib.Path.iterdir", lambda self: iter([fake_m4a, fake_info]))
    proc.communicate.return_value = (b"", b"")

    _, _, info = await svc.download_audio(SC_URL, net_args=[])
    cmd = captured[-1]
    assert cmd[-1] == SC_URL and "--extract-audio" in cmd
    assert "--cookies" not in _flags(cmd)
    assert "--remote-components" not in _flags(cmd)
    assert info.get("title") == "Flickermood"

    await svc.download_audio(YT_URL)
    assert _flags(captured[-1]) >= {"--cookies", str(cookie),
                                    "--remote-components", "ejs:github"}


async def test_engine_extract_returns_track_and_artist(monkeypatch):
    """extract_url_meta gains track and artist for the link path; the fields
    the YouTube path reads (id, title, channel, duration, extractor) are as
    before."""
    svc = MediaService(2)
    _, proc = _capture_ytdlp(monkeypatch)
    proc.communicate.return_value = (json.dumps(BC_INFO).encode(), b"")
    info = await svc.extract_url_meta(BC_URL, net_args=[])
    assert info == {"video_id": "1505282727",
                    "title": "Gaiana - Gaiana - Mercurial",
                    "channel": "Gaiana", "duration": 508.068,
                    "extractor": "Bandcamp",
                    "artist": "Gaiana", "track": "Gaiana - Mercurial"}
    proc.communicate.return_value = (json.dumps(YT_INFO).encode(), b"")
    info = await svc.extract_url_meta(YT_URL)
    assert info["video_id"] == YT_VID and info["title"] == "Artist - Track"
    assert info["channel"] == "Artist - Topic" and info["duration"] == 240
    assert info["extractor"] == "youtube"
    assert info["track"] == "" and info["artist"] == ""


# =====================================================================
# S4. POST /api/resolve by url
# =====================================================================

def test_resolve_link_soundcloud_card_store_row_and_engine_call(monkeypatch, engine):
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"url": SC_URL, "entry": "pick"})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"card", "remaining"}
    assert r.headers["x-ratelimit-remaining"].isdigit()
    assert "x-cache" not in r.headers                 # the live path, as for YouTube
    lid = _expected_id("soundcloud", SC_URL)
    assert r.json()["card"] == {
        "video_id": lid, "source": "soundcloud", "page_url": SC_URL,
        "title": "Flickermood", "artist": "Forss", "channel": "Forss",
        "duration": 213, "artwork_url": "", "score": 1.0,
        "year": None, "album": None, "bio": None, "views": 0}
    # the metadata probe: by the canonical URL, with NO cookie file and NO EJS solver
    assert engine["extract_calls"] == [(SC_URL, {"net_args": []})]
    assert engine["download_calls"] == []             # a resolve never downloads
    # the store is the one place the URL lives: web-links.db next to web-events.db
    assert (_data_dir() / "web-events.db").exists()
    rows = _link_rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["link_id"] == lid
    assert row["url"] == SC_URL and row["platform"] == "soundcloud"
    assert row["title"] == "Flickermood" and row["artist"] == "Forss"
    assert row["channel"] == "Forss" and row["duration"] == 213
    assert abs(row["created_ts"] - time.time()) < 5
    assert abs(row["used_ts"] - time.time()) < 5


def test_resolve_link_canonicalizes_the_url(monkeypatch, engine):
    messy = "http://SoundCloud.com/forss/flickermood/?t=30&in=forss/sets/night#top"
    canon = "https://soundcloud.com/forss/flickermood?t=30"
    with _client(monkeypatch) as c:
        card = _resolve(c, messy)
        # the same track shared from another playlist is the same link
        same = c.post("/api/resolve", json={
            "url": "https://soundcloud.com/forss/flickermood?in=other&t=30"})
        assert same.status_code == 200
        assert same.json()["card"]["video_id"] == card["video_id"]
    assert card["page_url"] == canon
    assert card["video_id"] == _expected_id("soundcloud", canon)
    assert engine["extract_calls"] == [(canon, {"net_args": []})]   # one probe for both
    assert len(_link_rows()) == 1


def test_resolve_link_bandcamp_title_from_track(monkeypatch, engine):
    """Bandcamp repeats the artist inside title; the card title is `track`
    when it is present, else `title`. artist is `artist`, else the uploader."""
    engine["info"] = dict(BC_INFO)
    with _client(monkeypatch) as c:
        card = _resolve(c, BC_URL)
        assert card["title"] == "Gaiana - Mercurial"
        assert card["artist"] == "Gaiana" and card["channel"] == "Gaiana"
        assert card["duration"] == 508 and card["source"] == "bandcamp"
        assert card["page_url"] == BC_CANON
        assert card["video_id"] == _expected_id("bandcamp", BC_CANON)
        # no track and no artist: title is the raw title, artist is the uploader
        engine["info"] = {"video_id": "9", "title": "Some Song", "channel": "Someone",
                          "duration": 100.7, "extractor": "Bandcamp"}
        plain = _resolve(c, "https://x.bandcamp.com/track/some-song")
        assert plain["title"] == "Some Song"
        assert plain["artist"] == "Someone" and plain["channel"] == "Someone"
        assert plain["duration"] == 100
    assert engine["extract_calls"][0] == (BC_CANON, {"net_args": []})


def test_resolve_link_vk_card_and_page_url(monkeypatch, engine):
    engine["info"] = {"video_id": "456239479", "title": "Clip", "channel": "Uploader",
                      "duration": 215, "extractor": "vk"}
    with _client(monkeypatch) as c:
        card = _resolve(c, VK_URL)
    assert card["source"] == "vk" and card["page_url"] == VK_URL
    assert card["video_id"] == _expected_id("vk", VK_URL)
    assert card["title"] == "Clip" and card["artist"] == "Uploader"
    assert card["channel"] == "Uploader" and card["duration"] == 215
    assert _link_rows()[0]["platform"] == "vk"


def test_resolve_link_vk_audio_unsupported_is_the_normal_502(monkeypatch, engine):
    """yt-dlp 2026.10.26 has no extractor for VK audio (owner's probe: the
    link answers «Unsupported URL» through the generic fallback). The route
    answers the normal failure shape, for every VK host, and stores nothing."""
    engine["info"] = None
    urls = [VK_AUDIO_URL, "https://vk.ru/audio-2001158501_456239479",
            "https://vk.video/audio-2001158501_456239479"]
    with _client(monkeypatch) as c:
        for url in urls:
            ru = c.post("/api/resolve", json={"url": url})
            assert ru.status_code == 502, url
            assert ru.json() == {"detail": "Не удалось открыть этот трек."}, url
            en = c.post("/api/resolve", json={"url": url, "lang": "en"})
            assert en.status_code == 502 and en.json() == {"detail": "Couldn't open this track."}
    assert [call for call in engine["extract_calls"]] == \
        [(url, {"net_args": []}) for url in urls for _ in range(2)]
    assert _link_rows() == []


def test_resolve_link_hanging_extract_is_cut_by_the_existing_timeout(monkeypatch, engine):
    monkeypatch.setattr(web_app, "RESOLVE_TIMEOUT_SEC", 0.3)
    engine["extract_sleep"] = 30.0
    with _client(monkeypatch) as c:
        t0 = time.monotonic()
        r = c.post("/api/resolve", json={"url": VK_AUDIO_URL, "lang": "en"})
        took = time.monotonic() - t0
    assert r.status_code == 502 and r.json() == {"detail": "Couldn't open this track."}
    assert took < 5                        # cut at 0.3s: the engine's own 90s is never waited out
    assert _link_rows() == []


def test_resolve_link_unsupported_400(monkeypatch, engine):
    exactly_600 = "https://soundcloud.com/" + "a" * (600 - len("https://soundcloud.com/"))
    assert len(exactly_600) == 600
    too_long = exactly_600 + "a"
    bad = ["https://soundcloud.com.evil.example/x", "https://evilsoundcloud.com/x",
           "https://notbandcamp.com/x", "https://soundcloud.com@evil.example/x",
           "https://soundcloud.com:8443/x", "ftp://soundcloud.com/x",
           "https://youtu.be/" + YT_VID, YT_URL,
           "javascript:alert(1)", "file:///etc/passwd",
           "not a link", "   ", too_long]
    with _client(monkeypatch) as c:
        for url in bad:
            ru = c.post("/api/resolve", json={"url": url})
            assert ru.status_code == 400, url
            assert ru.json() == {"detail": "unsupported link"}, url
        assert c.post("/api/resolve", json={"url": too_long, "lang": "en"}).json() == \
            {"detail": "unsupported link"}
        for non_string in (123, ["https://soundcloud.com/x"], {"a": 1}, True):
            r = c.post("/api/resolve", json={"url": non_string})
            assert r.status_code == 400 and r.json() == {"detail": "unsupported link"}
        # 600 characters is the limit itself, not one past it
        assert c.post("/api/resolve", json={"url": exactly_600}).status_code == 200
    assert engine["extract_calls"] == [(exactly_600, {"net_args": []})]
    # a null or blank url is «not given»: the request is the usual YouTube one
    # (here: no id), the answer is today's
    with _client(monkeypatch) as c:
        for empty in (None, ""):
            r = c.post("/api/resolve", json={"url": empty})
            assert r.status_code == 400 and r.json() == {"detail": "Некорректный идентификатор трека."}, empty


def test_resolve_both_params_400(monkeypatch, engine):
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"url": SC_URL, "video_id": YT_VID})
        assert r.status_code == 400
        assert r.json() == {"detail": "Некорректный идентификатор трека."}
        assert c.post("/api/resolve",
                      json={"url": SC_URL, "video_id": YT_VID, "lang": "en"}
                      ).json() == {"detail": "Invalid track id."}
    assert engine["extract_calls"] == [] and engine["download_calls"] == []
    assert _link_rows() == []
    # a blank value is «not given»: each path still works on its own
    with _client(monkeypatch) as c:
        engine["info"] = dict(YT_INFO)
        yt = c.post("/api/resolve", json={"url": "", "video_id": YT_VID})
        assert yt.status_code == 200 and yt.json()["card"]["source"] == "youtube"
        engine["info"] = dict(SC_INFO)
        link = c.post("/api/resolve", json={"url": SC_URL, "video_id": ""})
        assert link.status_code == 200 and link.json()["card"]["source"] == "soundcloud"


def test_resolve_link_extraction_failure_502_and_no_url_in_log(monkeypatch, engine, caplog):
    """A failed extraction answers the error shape the YouTube path uses; the
    URL is in neither the response nor any line of the log."""
    caplog.set_level(logging.DEBUG)
    engine["info"] = None
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"url": SC_URL})
        assert r.status_code == 502
        assert r.json() == {"detail": "Не удалось открыть этот трек."}
        # an exception from the engine: the same shape; its message, which
        # names the URL, reaches the log redacted only
        engine["info"] = RuntimeError(
            "yt-dlp failed for https://soundcloud.com/forss/other: ERROR: Unsupported URL")
        r = c.post("/api/resolve", json={"url": "https://soundcloud.com/forss/other",
                                         "lang": "en"})
        assert r.status_code == 502
        assert r.json() == {"detail": "Couldn't open this track."}
    assert len(engine["extract_calls"]) == 2
    assert _link_rows() == []
    log = caplog.text.lower()
    assert "soundcloud.com" not in log and "/forss/" not in log
    assert "unsupported url" in log             # the reason stays, for the owner


def test_resolve_link_counts_in_resolve_limiter(monkeypatch, engine):
    """Link resolves live on the existing resolve limiter (session + IP) and
    leave the search ladder alone; a repeated link is free, like a cache hit."""
    a, b, d = ("https://soundcloud.com/a/one", "https://soundcloud.com/a/two",
               "https://soundcloud.com/a/three")
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="2") as c:
        first = c.post("/api/resolve", json={"url": a})
        assert first.status_code == 200 and first.json()["remaining"] == 1
        second = c.post("/api/resolve", json={"url": b})
        assert second.status_code == 200 and second.json()["remaining"] == 0
        third = c.post("/api/resolve", json={"url": d, "lang": "en"})
        assert third.status_code == 429
        body = third.json()
        assert body["detail"] == "Too many searches, please wait and try again."
        assert isinstance(body["retry_after"], int) and body["retry_after"] >= 1
        assert body["remaining"] == 0
        assert int(third.headers["retry-after"]) == body["retry_after"]
        assert third.headers["x-ratelimit-remaining"] == "0"
        # the search ladder is another counter: still open
        assert c.get("/api/search", params={"q": "x"}).status_code == 200
        # the same link again: answered from the store, no slot, even now
        again = c.post("/api/resolve", json={"url": a})
        assert again.status_code == 200 and again.headers["x-cache"] == "hit"
        assert again.json()["remaining"] == 0
    assert len(engine["extract_calls"]) == 2        # two live probes; the 429 and the repeat: none


def test_resolve_link_shares_the_limiter_with_youtube(monkeypatch, engine):
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="2") as c:
        engine["info"] = dict(YT_INFO)
        assert c.post("/api/resolve", json={"video_id": YT_VID}).json()["remaining"] == 1
        engine["info"] = dict(SC_INFO)
        assert c.post("/api/resolve", json={"url": SC_URL}).json()["remaining"] == 0
        assert c.post("/api/resolve", json={"video_id": "dQw4w9WgXcQ"}).status_code == 429


def test_resolve_link_repeated_url_is_a_store_hit(monkeypatch, engine):
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="1") as c:
        first = c.post("/api/resolve", json={"url": SC_URL})
        assert first.status_code == 200 and "x-cache" not in first.headers
        second = c.post("/api/resolve", json={"url": SC_URL + "/", "entry": "history"})
        assert second.status_code == 200 and second.headers["x-cache"] == "hit"
        assert second.json()["card"] == first.json()["card"]
        assert second.json()["remaining"] == 0
    assert len(engine["extract_calls"]) == 1
    assert len(_link_rows()) == 1


def test_resolve_link_metrics_and_twin(monkeypatch, engine):
    before = {(p, o): _metric(p, o)
              for p in ("soundcloud", "bandcamp", "vk") for o in ("ok", "error")}
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"url": SC_URL, "entry": "pick",
                                         "search_id": "f" * 32, "q": SC_URL})
        assert r.status_code == 200
        engine["info"] = None
        assert c.post("/api/resolve", json={"url": VK_AUDIO_URL}).status_code == 502
        # the frontend's own event name is accepted, with its platform only
        batch = [{"event": "link_open", "ts": int(time.time() * 1000),
                  "props": {"platform": "soundcloud"}}]
        assert c.post("/api/events", json=batch,
                      headers={"User-Agent": _BROWSER_UA}).json() == {"accepted": 1}
    after = {(p, o): _metric(p, o)
             for p in ("soundcloud", "bandcamp", "vk") for o in ("ok", "error")}
    assert after == {**before, ("soundcloud", "ok"): before[("soundcloud", "ok")] + 1,
                     ("vk", "error"): before[("vk", "error")] + 1}
    # the twin of the funnel: written for a link exactly as for YouTube — the
    # same props, src=server, the pasted text (sent here as q) left out
    twins = [row for row in _event_rows() if row[0] == "resolve_open"]
    assert len(twins) == 1                          # the failed probe writes nothing
    _, props, sid, uid, search_id, src = twins[0]
    assert src == "server" and uid == sid and search_id == "f" * 32
    props = json.loads(props)
    assert set(props) == {"entry", "cache_hit", "took_ms", "q_norm", "search_id"}
    assert props["entry"] == "pick" and props["cache_hit"] is False
    assert props["q_norm"] is None and props["search_id"] == "f" * 32
    assert isinstance(props["took_ms"], int)
    assert [json.loads(row[1]) for row in _event_rows() if row[0] == "link_open"] == \
        [{"platform": "soundcloud"}]
    assert "link_open" in web_analytics.EVENT_NAMES


# =====================================================================
# Resolve by link id (share link, a queue restored after a reload)
# =====================================================================

def test_resolve_by_link_id_from_store(monkeypatch, engine):
    """A fresh process without the resolve cache still answers from the
    store: the same card, free (no engine call, no limiter slot)."""
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="1") as c:
        first = _resolve(c, SC_URL)
        # a second open of the same id inside one process: the resolve cache
        hit = c.post("/api/resolve", json={"video_id": first["video_id"], "entry": "shared"})
        assert hit.status_code == 200 and hit.headers["x-cache"] == "hit"
        assert hit.json()["card"] == first
    _drop_resolve_cache()                            # the card cache is gone; the store stays
    with _client(monkeypatch, WEB_RESOLVE_RATE_LIMIT_PER_HOUR="1") as c:
        r = c.post("/api/resolve", json={"video_id": first["video_id"], "entry": "shared"})
        assert r.status_code == 200, r.text
        assert r.headers["x-cache"] == "hit"
        assert r.json() == {"card": first, "remaining": 1}
        # free: the single limiter slot is still whole for a live resolve
        assert c.post("/api/resolve", json={"url": BC_URL}).status_code == 200
    assert len(engine["extract_calls"]) == 2        # SoundCloud once, Bandcamp once; by id: never


def test_resolve_by_link_id_counts_in_link_metric(monkeypatch, engine):
    before = _metric("bandcamp", "ok")
    with _client(monkeypatch) as c:
        lid = _resolve(c, BC_URL)["video_id"]
    _drop_resolve_cache()
    with _client(monkeypatch) as c:
        assert c.post("/api/resolve", json={"video_id": lid}).status_code == 200
    assert _metric("bandcamp", "ok") == before + 2   # the live resolve and the store hit


def test_resolve_unknown_link_id_is_the_existing_unavailable_error(monkeypatch, engine):
    """An 11-character id the store does not know is handled as today: the
    YouTube path, and its «unavailable» answer when there is nothing there."""
    engine["info"] = None
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"video_id": "zzzzzzzzzzz"})
        assert r.status_code == 502
        assert r.json() == {"detail": "Не удалось открыть этот трек."}
    assert engine["extract_calls"] == [("https://www.youtube.com/watch?v=zzzzzzzzzzz", {})]


def test_resolve_youtube_id_keeps_its_path(monkeypatch, engine):
    """Regression guard: a YouTube id is resolved by the YouTube path, with
    the probe called exactly as before (no new keyword arguments)."""
    engine["info"] = dict(YT_INFO)
    with _client(monkeypatch) as c:
        card = c.post("/api/resolve", json={"video_id": YT_VID}).json()["card"]
    assert card["video_id"] == YT_VID and card["source"] == "youtube"
    assert engine["extract_calls"] == [(YT_URL, {})]
    assert _link_rows() == []


def test_resolve_link_collision_retry(monkeypatch, engine):
    """Store a record under the first id, then resolve a different URL that
    maps to it (a simulated collision): the second link takes the next 11
    characters of its own digest, the first one keeps its id."""
    url_a = "https://soundcloud.com/a/one"
    url_b = "https://x.bandcamp.com/track/two"
    real = web_links.link_id_for
    with _client(monkeypatch) as c:
        card_a = _resolve(c, url_a)
        id_a = card_a["video_id"]

        def fake(platform, url, attempt=0):
            if url == url_b and attempt == 0:
                return id_a
            return real(platform, url, attempt)

        monkeypatch.setattr(web_links, "link_id_for", fake)
        engine["info"] = dict(BC_INFO)
        card_b = _resolve(c, url_b)
        assert card_b["video_id"] == _expected_id("bandcamp", url_b, attempt=1)
        assert card_b["video_id"] != id_a
        # both open by their id and stay two different tracks
        a = c.post("/api/resolve", json={"video_id": id_a}).json()["card"]
        b = c.post("/api/resolve", json={"video_id": card_b["video_id"]}).json()["card"]
        assert a["page_url"] == url_a and b["page_url"] == url_b
    assert {row["link_id"] for row in _link_rows()} == {id_a, card_b["video_id"]}


def test_resolve_link_id_exhausted_is_500(monkeypatch, engine):
    with _client(monkeypatch) as c:
        id_a = _resolve(c, "https://soundcloud.com/a/one")["video_id"]
        monkeypatch.setattr(web_links, "link_id_for",
                            lambda platform, url, attempt=0: id_a)
        err_before = _metric("soundcloud", "error")
        r = c.post("/api/resolve", json={"url": "https://soundcloud.com/a/two"})
        assert r.status_code == 500
        assert r.json() == {"detail": "Внутренняя ошибка сервера."}
        assert _metric("soundcloud", "error") == err_before + 1
    assert [row["link_id"] for row in _link_rows()] == [id_a]   # the first link intact


def test_store_failure_never_crashes_a_request(monkeypatch, engine, caplog):
    """A dead store is logged and answered with the error shape; it never
    takes a YouTube card, its audio or a permalink down with it."""
    async def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(web_links.LinkStore, "save", broken)
    monkeypatch.setattr(web_links.LinkStore, "get", broken)
    monkeypatch.setattr(web_links.LinkStore, "find_by_url", broken)
    with _client(monkeypatch) as c:
        r = c.post("/api/resolve", json={"url": SC_URL})
        assert r.status_code == 502 and r.json() == {"detail": "Не удалось открыть этот трек."}
        engine["info"] = dict(YT_INFO)
        yt = c.post("/api/resolve", json={"video_id": YT_VID})
        assert yt.status_code == 200 and yt.json()["card"]["source"] == "youtube"
        assert c.get(f"/api/stream/{YT_VID}").status_code == 200
        assert c.get(f"/api/download/{YT_VID}").status_code == 200
        assert c.get(f"/t/{YT_VID}").status_code == 200
        # as today: the card resolved just above is already in the resolve
        # cache, and /api/meta reads it from there
        meta = c.get(f"/api/meta/{YT_VID}")
        assert meta.status_code == 200 and meta.json() == {
            "artist": "Artist", "title": "Artist - Track",
            "artwork_url": "https://i.ytimg.com/vi/E0ozmU9cJDg/hqdefault.jpg"}
    assert "database is locked" in caplog.text
    assert SC_URL not in caplog.text


def test_cleanup_task_sweeps_link_records_unused_for_30_days(monkeypatch, tmp_path, engine):
    """The existing cleanup task (WEB_CLEANUP_INTERVAL_SEC) removes records
    unused for 30 days and keeps the rest."""
    temp = tmp_path / "temp"                        # the task also cleans TEMP_DIR
    monkeypatch.setattr("config.TEMP_DIR", temp)
    monkeypatch.setattr("services.media.TEMP_DIR", temp)
    with _client(monkeypatch, WEB_CLEANUP_INTERVAL_SEC="1") as c:
        old = _resolve(c, "https://soundcloud.com/a/old")["video_id"]
        fresh = _resolve(c, "https://soundcloud.com/a/fresh")["video_id"]
        con = sqlite3.connect(_data_dir() / "web-links.db")
        con.execute("UPDATE web_links SET used_ts=? WHERE link_id=?",
                    (time.time() - 31 * 86400, old))
        con.commit()
        con.close()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and _link_rows(old):
            time.sleep(0.1)
        assert _link_rows(old) == []
        assert [row["link_id"] for row in _link_rows()] == [fresh]


# =====================================================================
# S7. /t/<id>, /og/<id>.jpg and /api/meta/<id>
# =====================================================================

def test_permalink_meta_for_link(monkeypatch, engine):
    fetched = []

    async def spy_fetch(url):                      # the platform cover must not be fetched
        fetched.append(url)
        return None

    monkeypatch.setattr(web_ogimage, "_fetch_artwork", spy_fetch)
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        page = c.get(f"/t/{lid}")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert page.text.count('<base href="/">') == 1
        assert page.text.count('property="og:title"') == 1     # no duplicate from the static block
        metas = _metas(page.text)
        assert metas["og:title"] == "Forss - Flickermood"
        assert metas["og:url"] == f"https://musicsearchmate.pro/t/{lid}"
        assert metas["og:image"] == f"https://musicsearchmate.pro/og/{lid}.jpg"
        assert metas["twitter:card"] == "summary_large_image"
        # the card image is drawn locally (a placeholder: the platform's cover
        # does not live under our own origin)
        img = c.get(f"/og/{lid}.jpg")
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        assert img.content[:2] == b"\xff\xd8"
        # the public meta endpoint answers from the store, without a YouTube cover URL
        meta = c.get(f"/api/meta/{lid}")
        assert meta.status_code == 200
        assert meta.json() == {"artist": "Forss", "title": "Flickermood", "artwork_url": ""}
        # garbage ids answer as today
        assert c.get("/t/not-an-id").status_code == 404
        assert c.get("/og/xyz.jpg").status_code == 404
        assert c.get("/api/meta/not-an-id").status_code == 404
    assert fetched == []


def test_share_page_reads_the_record_through_get(monkeypatch, engine):
    """/t/<id> reads the store with get(), which counts as a use: used_ts
    moves forward and the record lives another 30 days."""
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        con = sqlite3.connect(_data_dir() / "web-links.db")
        con.execute("UPDATE web_links SET used_ts=? WHERE link_id=?", (1000.0, lid))
        con.commit()
        con.close()
        assert c.get(f"/t/{lid}").status_code == 200
    assert _link_rows(lid)[0]["used_ts"] > 1000.0


# =====================================================================
# S5. GET /api/stream/{id}
# =====================================================================

def test_stream_link_uses_stored_url_no_fast_path_no_cookies(monkeypatch, engine):
    fast_calls = []

    async def spy_run_cmd(args, timeout):           # the YouTube fast path
        fast_calls.append(args)
        return 1, b"refused"

    monkeypatch.setattr("web.media._run_cmd", spy_run_cmd)
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        r = c.get(f"/api/stream/{lid}")
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mp4"
        assert r.headers["accept-ranges"] == "bytes"
        assert r.headers["cache-control"] == "private, max-age=86400"
        assert r.content == _AUDIO
        assert engine["download_calls"] == [(SC_URL, {"net_args": []})]
        assert fast_calls == []                     # no YouTube URL was ever tried
        # the pool file is keyed by the id, as today
        assert (_data_dir() / "web-media" / f"{lid}.m4a").is_file()
        # a second listen and Range requests come from the file: no download
        assert c.get(f"/api/stream/{lid}").status_code == 200
        part = c.get(f"/api/stream/{lid}", headers={"Range": "bytes=100-299"})
        assert part.status_code == 206
        assert part.headers["content-range"] == f"bytes 100-299/{_SIZE}"
        assert part.content == _AUDIO[100:300]
        assert c.get(f"/api/stream/{lid}", headers={"Range": "bytes=6000-"}).status_code == 416
        assert len(engine["download_calls"]) == 1
        assert c.post(f"/api/stream/{lid}/hit").status_code == 204


def test_stream_link_engine_failure_is_404_without_the_url(monkeypatch, engine, caplog):
    async def failing(self, url, on_progress=None, **kwargs):
        raise RuntimeError(f"yt-dlp failed for {url}: ERROR: HTTP Error 403: Forbidden")

    monkeypatch.setattr("services.media.MediaService.download_audio", failing)
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        r = c.get(f"/api/stream/{lid}")
        assert r.status_code == 404
        assert r.json() == {"detail": "Не удалось получить аудио."}
    assert "403" in caplog.text                       # the reason is still there
    assert "soundcloud.com" not in caplog.text and "flickermood" not in caplog.text


def test_stream_ignores_a_stored_url_outside_the_policy(monkeypatch, engine):
    """The record is read again at the door of the engine: a URL that no
    longer passes the host policy is not handed to yt-dlp (the id is then
    treated as any unknown id, the YouTube way)."""
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        con = sqlite3.connect(_data_dir() / "web-links.db")
        con.execute("UPDATE web_links SET url=? WHERE link_id=?",
                    ("http://169.254.169.254/latest/meta-data", lid))
        con.commit()
        con.close()
        c.get(f"/api/stream/{lid}")
    assert engine["download_calls"], "the YouTube path ran instead"
    assert all("169.254" not in call[0] for call in engine["download_calls"])


def test_stream_link_counts_in_stream_limiter(monkeypatch, engine):
    with _client(monkeypatch, WEB_STREAM_PER_HOUR="1") as c:
        a = _resolve(c, SC_URL)["video_id"]
        b = _resolve(c, BC_URL)["video_id"]
        first = c.get(f"/api/stream/{a}")
        assert first.status_code == 200 and first.headers["x-ratelimit-remaining"] == "0"
        second = c.get(f"/api/stream/{b}", headers={"Range": "bytes=0-9"})
        assert second.status_code == 429
        assert second.json()["detail"] == \
            "Слишком много треков за час, подождите немного и попробуйте снова."
        assert second.json()["remaining"] == 0
        # the ready file is free: a full listen and a Range request
        assert c.get(f"/api/stream/{a}").status_code == 200
        assert c.get(f"/api/stream/{a}", headers={"Range": "bytes=0-9"}).status_code == 206
    assert len(engine["download_calls"]) == 1


# =====================================================================
# S6. GET /api/download/{id}
# =====================================================================

def test_download_link_uses_stored_url_and_the_daily_limit(monkeypatch, engine):
    with _client(monkeypatch, WEB_DOWNLOAD_DAILY_LIMIT="1") as c:
        lid = _resolve(c, SC_URL)["video_id"]
        r = c.get(f"/api/download/{lid}")
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mp4"
        assert r.headers["accept-ranges"] == "bytes"
        assert r.headers["content-disposition"].startswith("attachment;")
        assert unquote(r.headers["content-disposition"]).endswith("Forss - Flickermood.m4a")
        assert r.content == _AUDIO
        # from the stored URL, without the YouTube flags, through the usual path
        assert engine["download_calls"] == [(SC_URL, {"net_args": []})]
        # the same daily limit as a YouTube id
        limited = c.get(f"/api/download/{lid}")
        assert limited.status_code == 429
        assert limited.json() == {"detail": "Дневной лимит скачиваний исчерпан, попробуйте завтра."}
        assert len(engine["download_calls"]) == 1


def test_download_ids_that_are_not_links_answer_as_today(monkeypatch, engine):
    with _client(monkeypatch) as c:
        for garbage in ("not-an-id!", "a.b.c"):
            r = c.get(f"/api/download/{garbage}")
            assert r.status_code == 404, garbage
            assert r.json() == {"detail": "Не удалось получить аудио."}
        # a path segment with a slash in it does not reach the route at all:
        # the router's own 404, as today
        assert c.get("/api/download/%2E%2E%2Fsecret").status_code == 404
        assert engine["download_calls"] == []
        # an 11-character id the store does not know is a YouTube id, as today
        assert c.get("/api/download/zzzzzzzzzzz").status_code == 200
        assert engine["download_calls"] == [
            ("https://www.youtube.com/watch?v=zzzzzzzzzzz", {})]


# =====================================================================
# web/media.py: the audio cache knows stored links
# =====================================================================

async def test_web_media_link_prepare_and_download_use_the_stored_url(monkeypatch, tmp_path, engine):
    store = web_links.LinkStore(tmp_path / "web-links.db")
    lid = await store.save(web_links.record_from_meta("soundcloud", SC_URL, SC_INFO))
    cache = tmp_path / "web-media"
    media = web_media.WebMedia(_minimal_cfg(), None, cache_dir=cache, links=store)
    fast_calls = []

    async def spy_run_cmd(args, timeout):
        fast_calls.append(args)
        return 1, b"refused"

    monkeypatch.setattr("web.media._run_cmd", spy_run_cmd)

    path = await media.prepare(lid)
    assert engine["download_calls"] == [(SC_URL, {"net_args": []})]
    assert fast_calls == []                         # the engine fallback only
    assert path == cache / f"{lid}.m4a"             # the file is keyed by the id
    assert (cache / f"{lid}.info.json").is_file()
    await media.prepare(lid)                        # a second prepare: the cached file
    assert len(engine["download_calls"]) == 1

    tagged, filename = await media.prepare_download(lid)
    assert tagged == cache / f"{lid}.tagged.m4a"
    assert filename == "Forss - Flickermood.m4a"
    assert len(engine["download_calls"]) == 1       # the stream copy was reused

    # without the store the same id is a YouTube id: the fast path first,
    # then the engine, called exactly as before (no new keyword arguments)
    plain = web_media.WebMedia(_minimal_cfg(), None, cache_dir=tmp_path / "plain")
    engine["info"] = dict(YT_INFO)
    await plain.prepare(YT_VID)
    assert YT_URL in fast_calls[-1]
    assert engine["download_calls"][-1] == (YT_URL, {})


async def test_web_media_rejects_links_through_the_shared_policy(monkeypatch, tmp_path):
    """A record whose URL left the host policy is not a link for the audio
    cache either, whatever the store says."""
    store = web_links.LinkStore(tmp_path / "web-links.db")
    calls = []

    async def fake_download(self, url, on_progress=None, **kwargs):
        calls.append(url)
        raise RuntimeError("no")

    monkeypatch.setattr("services.media.MediaService.download_audio", fake_download)
    await store.sweep()        # хранилище ленивое: файл и таблица появляются при первом обращении
    con = sqlite3.connect(tmp_path / "web-links.db")
    con.execute("INSERT INTO web_links (link_id, url, platform, title, artist, channel, "
                "duration, created_ts, used_ts) VALUES (?,?,?,?,?,?,?,?,?)",
                ("AbCdEfGhIjK", "http://169.254.169.254/latest/meta-data", "vk", "T", "A",
                 "A", 1, time.time(), time.time()))
    con.commit()
    con.close()
    media = web_media.WebMedia(_minimal_cfg(), None,
                               cache_dir=tmp_path / "web-media", links=store)
    with pytest.raises(RuntimeError):
        await media.prepare("AbCdEfGhIjK")
    assert calls == ["https://www.youtube.com/watch?v=AbCdEfGhIjK"]


# =====================================================================
# S9. The URL lives in the store only
# =====================================================================

def test_url_never_in_events_nor_logs(monkeypatch, engine, caplog):
    """The whole life of a link — resolve, open by id, stream, beacon,
    download, share page — leaves the URL in web-links.db and nowhere else:
    not in web_events, not in one line of the log."""
    caplog.set_level(logging.DEBUG)
    with _client(monkeypatch) as c:
        card = _resolve(c, SC_URL, q=SC_URL)        # the frontend may echo the pasted text as q
        lid = card["video_id"]
        assert c.post("/api/resolve", json={"video_id": lid, "q": SC_URL}).status_code == 200
        assert c.get(f"/api/stream/{lid}").status_code == 200
        c.post(f"/api/stream/{lid}/hit")
        assert c.get(f"/api/download/{lid}").status_code == 200
        assert c.get(f"/t/{lid}").status_code == 200
    events = "\n".join(str(row) for row in _event_rows()).lower()
    assert events                                   # the funnel was written
    assert {"resolve_open", "download_click", "stream_hit"} <= \
        {row[0] for row in _event_rows()}
    # the platform name itself may appear (metrics, INFO lines), and so may
    # the track title, which is public metadata (the store's own SQL debug
    # line names it); what must not is the address: its host and its path
    for needle in ("/forss/flickermood", "soundcloud.com"):
        assert needle not in events, needle
    log = caplog.text.lower()
    assert "/forss/flickermood" not in log and "soundcloud.com" not in log
    assert _link_rows()[0]["url"] == SC_URL         # the one place


def test_fact_of_a_link_card_uses_the_store(monkeypatch, engine):
    """«Интересный факт» на карточке ссылки: контекст трека берётся из
    хранилища ссылок. С идентификатором ссылки к YouTube сайт не ходит (у
    видео контекст собирает yt-dlp по video_id, для ссылки это чужой путь)."""
    calls = {"ctx": 0, "cache": []}

    async def spy_ctx(cfg, metadata, video_id):
        calls["ctx"] += 1
        return None

    async def spy_cached(artist, track, lang):
        calls["cache"].append((artist, track, lang))
        return None

    monkeypatch.setattr(web_facts, "resolve_track_context", spy_ctx)
    monkeypatch.setattr(web_facts, "get_cached_fact", spy_cached)
    with _client(monkeypatch) as c:
        lid = _resolve(c, SC_URL)["video_id"]
        c.get("/api/fact", params={"q": "Forss - Flickermood", "video_id": lid, "lang": "ru"})
    assert calls["ctx"] == 0
    assert calls["cache"] == [("Forss", "Flickermood", "ru")]


# =====================================================================
# The bot keeps its SSRF filter
# =====================================================================

def test_bot_url_host_allowed_keeps_behaviour_and_gains_vk():
    from bot.handler import _url_host_allowed
    hosts = config.URL_ALLOWED_HOSTS_DEFAULT
    allowed = ("https://www.youtube.com/watch?v=abc", "https://youtu.be/abc",
               "https://music.youtube.com/x", "https://m.soundcloud.com/track",
               "https://artist.bandcamp.com/track/x", "https://vk.com/video-1_2",
               "https://vk.ru/audio-1_2", "https://vk.video/video-1_2",
               "https://music.vk.com/track/x")
    refused = ("http://tgapi:8081/bot", "http://169.254.169.254/meta",
               "http://localhost:6379", "https://evil-youtube.com/x",
               "https://notyoutube.com", "https://soundcloud.com@evil.example/x",
               "https://soundcloud.com.evil.example/x", "https://evilsoundcloud.com/x",
               "https://soundcloud.com:8443/x", "ftp://soundcloud.com/x")
    for url in allowed:
        assert _url_host_allowed(url, hosts), url
    for url in refused:
        assert not _url_host_allowed(url, hosts), url
    # the name, the signature and the answers are the shared policy's
    for url in allowed + refused:
        assert _url_host_allowed(url, hosts) == url_policy.allowed_link_host(url, hosts)
    assert _url_host_allowed("https://m.soundcloud.com/x", ("youtube.com", "soundcloud.com"))
    assert not _url_host_allowed("https://m.soundcloud.com/x", ("youtube.com",))
    assert "allowed_link_host" in inspect.getsource(_url_host_allowed)
