"""Pytest fixtures providing a mocked test pipeline.

The suite is hermetic, and everything below in this file serves that:
  * `_no_network`: no test reaches the network, an attempt fails the test;
  * `_no_dev_env`: no developer .env, keys are empty or stubs;
  * `no_ytdlp_network`: shared replacement of the yt-dlp entry point (opt-in).
"""
import errno
import importlib.util as _importlib_util
import socket
import sys
import threading
from dataclasses import dataclass

import asyncio
import pytest
from telegram._bot import Bot
from telegram.ext import ApplicationBuilder
from telegram.request import BaseRequest

from config import Config

# --- Site tests: tests/web and tests/test_remote_meta_cache.py -------------------
# When the site code is absent on disk, the site tests are skipped and a line
# about it goes into the summary.

_SITE_SENTINEL = "web.pipeline"
_SITE_TESTS = ("tests/web", "tests/test_remote_meta_cache.py")


def _site_code_present() -> bool:
    try:
        return _importlib_util.find_spec(_SITE_SENTINEL) is not None
    except (ImportError, ValueError):
        return False


def pytest_ignore_collect(collection_path, config):
    if _site_code_present():
        return None
    in_tests = collection_path.parent.name == "tests"
    if in_tests and collection_path.name in ("web", "test_remote_meta_cache.py"):
        return True
    return None


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _site_code_present():
        terminalreporter.write_line(
            "тесты сайта не собирались, кода сайта нет на диске: " + ", ".join(_SITE_TESTS))
    with _net_lock:
        total, dirty, stray = _net_total, _net_dirty, list(_net_stray)
    terminalreporter.write_line(
        f"сеть: попыток {total}, тестов с попытками {dirty}, вне тестов {len(stray)}")
    for item in stray[:10]:
        terminalreporter.write_line("  попытка вне теста: " + item)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """An attempt outside any test (a thread that outlived its test; collection)
    is a failure too: the test counter does not see it, but the run must not
    stay green."""
    with _net_lock:
        stray = list(_net_stray)
    if stray:
        raise pytest.UsageError(f"код пытался в сеть вне теста: {stray[:5]}")


# ---------- no network: the suite stays inside ---------------------------------
# One rule for every test. A connect to AF_INET/AF_INET6, a name lookup and
# an outgoing datagram are refused and COUNTED; a test during which an attempt
# happened fails at teardown with the address in the message, even when the
# code swallowed the exception (the fail-soft layers of the engine and the
# site swallow it silently).
#
# The ban lasts for the whole process, not for the lifetime of a fixture:
# yt-dlp works in executor threads, and a thread that outlived its test must
# not find the network open. The replacements sit on the socket module and
# class and stay until the end of the run. AF_UNIX is left alone: asyncio
# wakes itself through a socketpair.
#
# The code gets a plausible failure (gaierror on a name lookup,
# ConnectionRefusedError on a connect), not RuntimeError: the "no network"
# paths run as they do in production without a network. The only sign of a
# violation is the counter.

_NET_FAMILIES = (socket.AF_INET, getattr(socket, "AF_INET6", object()))
_NET_LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex",
                "gethostbyaddr", "getnameinfo")
_NET_EAI = getattr(socket, "EAI_NONAME", -2)
_net_lock = threading.Lock()
_net_installed = False
_net_test = None            # nodeid of the running test; None = no test
_net_attempts = []          # attempts of the current test
_net_stray = []             # attempts outside a test: collection, a thread outliving its test
_net_total = 0
_net_dirty = 0              # tests during which an attempt happened
_net_main = threading.get_ident()


def _net_address(address) -> str:
    """Address as one line: ('www.youtube.com', 443) -> www.youtube.com:443."""
    if (isinstance(address, tuple) and len(address) >= 2
            and not isinstance(address[1], tuple)):
        host, port = address[0], address[1]
        if isinstance(host, bytes):
            host = host.decode("utf-8", "replace")
        return f"{host}:{port}"
    return str(address)


def _net_refused(kind: str, address) -> str:
    """Counts an attempt and returns the refusal text (also the address name)."""
    where = ""
    if threading.get_ident() != _net_main:
        where = f" [поток {threading.current_thread().name}]"
    target = f"{kind} {_net_address(address)}{where}"
    with _net_lock:
        (_net_attempts if _net_test is not None else _net_stray).append(target)
    return f"network is forbidden in tests: {target}"


def _net_install() -> None:
    """Installs the ban on the process: by the first test, once per run."""
    global _net_installed
    if _net_installed:
        return
    _net_installed = True
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    sendto = socket.socket.sendto

    def _connect(self, address, *args, **kwargs):
        if self.family in _NET_FAMILIES:
            raise ConnectionRefusedError(
                errno.ECONNREFUSED, _net_refused("connect", address))
        return connect(self, address, *args, **kwargs)

    def _connect_ex(self, address, *args, **kwargs):
        if self.family in _NET_FAMILIES:
            _net_refused("connect_ex", address)
            return errno.ECONNREFUSED      # connect_ex contract: errno, no exception
        return connect_ex(self, address, *args, **kwargs)

    def _sendto(self, data, *args, **kwargs):
        if self.family in _NET_FAMILIES:
            address = args[0] if args else None
            raise OSError(errno.ENETUNREACH, _net_refused("sendto", address))
        return sendto(self, data, *args, **kwargs)

    def _create_connection(address, *args, **kwargs):
        raise ConnectionRefusedError(
            errno.ECONNREFUSED, _net_refused("create_connection", address))

    def _lookup(kind):
        def refuse(host, *args, **kwargs):
            whole = kind.startswith("gethostby") or kind == "getnameinfo"
            name = host if whole else (host, args[0] if args else 0)
            raise socket.gaierror(_NET_EAI, _net_refused(kind, name))
        return refuse

    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.socket.sendto = _sendto
    socket.create_connection = _create_connection
    for kind in _NET_LOOKUPS:
        setattr(socket, kind, _lookup(kind))


@pytest.fixture(autouse=True)
def _no_network(request):
    """No network for the duration of every test: an attempt fails the test
    at teardown.

    Yields the list of attempts of this test ("kind address"): the test of
    the guard itself reads it through this fixture and clears it; other tests
    do not need the list, a violation shows as the failure."""
    global _net_test, _net_total, _net_dirty
    _net_install()
    with _net_lock:
        del _net_attempts[:]
        _net_test = request.node.nodeid
    yield _net_attempts
    with _net_lock:
        attempts = list(_net_attempts)
        del _net_attempts[:]
        _net_test = None
        _net_total += len(attempts)
        _net_dirty += bool(attempts)
    if attempts:
        pytest.fail(f"код пытался в сеть ({len(attempts)}): {'; '.join(attempts)}",
                    pytrace=False)


@dataclass
class RecordedMessage:
    method: str
    kwargs: dict
    text_sent: str = ""


class RecordingRequest(BaseRequest):
    def __init__(self, token: str = "test:token"):
        super().__init__()
        self._token = token
        self.sent: list[RecordedMessage] = []

    async def do_request(self, *args, **kwargs):
        return 200, b"{}"

    async def _request_wrapper(self, *args, **kwargs):
        return 200, b"{}"

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    @property
    def base_url(self) -> str:
        return "http://fake-telegram.local/bot"

    @property
    def base_file_url(self) -> str:
        return "http://fake-telegram.local/file/bot"

    @property
    def token(self) -> str:
        return self._token

    # PTB 22.x: BaseRequest has abstract timeout properties: stub them
    @property
    def read_timeout(self):
        return 5.0

    @property
    def write_timeout(self):
        return 5.0

    @property
    def connect_timeout(self):
        return 5.0

    @property
    def pool_timeout(self):
        return 1.0

    @property
    def media_write_timeout(self):
        return 20.0

    async def post(self, url: str, request_data=None, read_timeout=None,
                   write_timeout=None, connect_timeout=None, pool_timeout=None):
        """Core hook: intercepts bot._post and records the call."""
        endpoint = url.rsplit("/", 1)[-1] if "/" in url else url

        data = {}
        if request_data and hasattr(request_data, "parameters"):
            params = request_data.parameters  # property returning a dict {name: value}
            if isinstance(params, dict):
                data = dict(params)
            else:
                for p in params:
                    try:
                        data[p.name] = p.value
                    except Exception:
                        data[p.name] = str(p.value)

        text = str(data.get("text", data.get("caption", "")))
        self.sent.append(RecordedMessage(
            method=endpoint,
            kwargs=data,
            text_sent=text,
        ))
        if endpoint == "sendMessage":
            return {
                "message_id": 999, "date": 1,
                "chat": {"id": 123, "type": "private"},
                "text": text,
            }
        if endpoint == "sendAudio":
            return {
                "message_id": 1000, "date": 1,
                "chat": {"id": 123, "type": "private"},
                "audio": {"file_id": "fake_audio_id", "duration": 180},
            }
        if endpoint in ("editMessageText", "editMessageCaption"):
            return True
        if endpoint == "answerCallbackQuery":
            return True
        if endpoint == "getMe":
            return {
                "id": 123456, "is_bot": True, "first_name": "TestBot",
                "username": "test_bot",
            }
        return True

    def find(self, method_prefix: str) -> list[RecordedMessage]:
        return [m for m in self.sent if m.method.startswith(method_prefix)]

    def texts(self) -> list[str]:
        return [m.text_sent for m in self.sent if m.text_sent]


@pytest.fixture
def fake_config():
    return Config(
        bot_token="test:fake_token",
        bothub_api_key="fake-bothub-key",
        bothub_base="https://fake-bothub.local/v1",
        llm_model="fake-model",
        llm_model_sonar="",
        max_concurrent_downloads=2,
        temp_ttl_minutes=30,
        user_rate_limit_per_hour=100,
        lastfm_api_key="",
        langfuse_public_key="",
        langfuse_secret_key="",
        langfuse_host="",
        langfuse_environment="development",
        allowed_user_ids=(),
        bot_owner_id=0,
        search_daily_limit=500,
        url_daily_limit=500,
        global_daily_search_budget=1000,
        fact_daily_limit=2,
        global_daily_fact_budget=125,
        video_daily_limit=30,
        sends_daily_limit=100,
        url_allowed_hosts=("youtube.com", "youtu.be", "soundcloud.com", "bandcamp.com", "vk.com"),
        data_retention_days=180,
        tg_api_id=0,
        local_bot_api_url="",
    )


@pytest.fixture
def recording():
    return RecordingRequest()


@pytest.fixture
async def bot(fake_config, recording):
    b = Bot(token=fake_config.bot_token, request=recording)
    yield b
    try:
        await b.shutdown()
    except Exception:
        pass


@pytest.fixture
async def app(fake_config, bot):
    builder = ApplicationBuilder()
    builder.bot(bot)
    builder.updater(None)
    app = builder.build()
    await app.initialize()
    yield app
    try:
        await app.shutdown()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _store_in_tmp(tmp_path, monkeypatch):
    """Every test gets its own engine database, in tmp, with the schema.
    services.store imports DB_PATH from config at module load, so patching
    config.DB_PATH alone has no effect. An empty database breaks no test (the
    suite is green with it in CI); the schema is created so that store
    functions behave as in production."""
    db_file = tmp_path / "music-search.db"
    monkeypatch.setattr("services.store.DB_PATH", str(db_file))
    from services import store as _store
    asyncio.run(_store.init_db())
    yield db_file


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    db_file = tmp_path / "test-music-search.db"
    monkeypatch.setattr("config.DB_PATH", str(db_file))
    monkeypatch.setattr("config.DATA_DIR", str(tmp_path))
    monkeypatch.setattr("services.store.DB_PATH", str(db_file))
    return db_file


@pytest.fixture
def bothub_client(fake_config):
    from services.llm_search import BothubClient
    return BothubClient(
        fake_config.bothub_base,
        fake_config.bothub_api_key,
        llm_model=fake_config.llm_model,
    )


@pytest.fixture(autouse=True)
def _no_yt_suggest_network(monkeypatch):
    """The this_track pipeline calls YouTube's search-suggest endpoint
    (services/suggest.py). Cut its HTTP layer for EVERY test: the suite is
    hermetic, a down endpoint makes yt_suggest fail-soft to []. Tests that
    exercise suggest patch services.suggest._fetch / yt_suggest themselves;
    the cache is reset around each test so cached results never leak between
    tests."""
    from services import suggest as suggest_mod

    async def _offline(query, timeout):
        return None

    monkeypatch.setattr(suggest_mod, "_fetch", _offline)
    suggest_mod._CACHE.clear()
    yield
    suggest_mod._CACHE.clear()


class _SilentYoutubeDL:
    """Silent replacement of the yt-dlp entry point: services/search.py calls
    yt_dlp.YoutubeDL(opts) as a context manager and extract_info(url)."""

    def __init__(self, opts=None, *args, **kwargs):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False, *args, **kwargs):
        return None


@pytest.fixture
def no_ytdlp_network(monkeypatch):
    """The enrich step offline: the real yt_dlp.YoutubeDL is replaced by the
    silent one (extract_info -> None). `_extract_info_no_dl`, enrich_candidates
    and the pipeline stay real, only the outer layer is replaced. Opt-in:
    pytestmark = pytest.mark.usefixtures("no_ytdlp_network")."""
    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _SilentYoutubeDL)


# ---------- without the developer .env ------------------------------------------
# config.load_config() and web.pipeline._build_config() call dotenv.load_dotenv().
# Here load_dotenv reads no file, and the external keys are empty or stubs for
# the whole run; a test that needs a key sets it itself (monkeypatch.setenv on
# top).
_ENV_STUBS = {
    # required by config.load_config(): stubs, not real keys
    "BOT_TOKEN": "123456789:TEST-TOKEN-XXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    "BOTHUB_API_KEY": "",      # empty = the engine goes to raw search without an LLM
    "LASTFM_API_KEY": "",      # empty = the Last.fm layer is off
    "TG_API_HASH": "",
    # tracing and analytics are off: the exporters have nothing to send
    "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "",
    "LANGFUSE_HOST": "", "LANGFUSE_BASE_URL": "",
    "WEB_LANGFUSE_PUBLIC_KEY": "", "WEB_LANGFUSE_SECRET_KEY": "",
    "WEB_GA4_MEASUREMENT_ID": "", "WEB_GA4_API_SECRET": "",
    # shared metadata cache and yt-dlp cookies: only when a test sets them
    "MSM_CACHE_TOKEN": "", "MSM_CACHE_TOKEN_FILE": "", "MSM_CACHE_URL": "",
    "YTDLP_COOKIEFILE": "",
}


@pytest.fixture(scope="session", autouse=True)
def _no_dev_env():
    import dotenv
    import dotenv.main

    def _no_dotenv(*args, **kwargs):
        return False        # load_dotenv contract: False = no variable set

    real_load_dotenv = dotenv.main.load_dotenv
    mp = pytest.MonkeyPatch()
    try:
        for name, value in _ENV_STUBS.items():
            mp.setenv(name, value)
        mp.setattr(dotenv.main, "find_dotenv", lambda *a, **kw: "")
        mp.setattr(dotenv, "find_dotenv", lambda *a, **kw: "")
        mp.setattr(dotenv.main, "load_dotenv", _no_dotenv)
        mp.setattr(dotenv, "load_dotenv", _no_dotenv)
        # modules imported during collection (config.py) hold the real function
        # in their own name: patch those references too. Read __dict__, not
        # getattr: on lazy modules (yt_dlp.dependencies.*) access to a missing
        # attribute triggers an import
        for mod in list(sys.modules.values()):
            namespace = getattr(mod, "__dict__", None)
            if namespace is not None and namespace.get("load_dotenv") is real_load_dotenv:
                mp.setattr(mod, "load_dotenv", _no_dotenv)
        yield
    finally:
        mp.undo()


# ---------- meta cache isolation ----------
# handler code calls services.meta_cache at card/fact/bio/artwork sites.
# Every test gets a no-op cache unless it opts in with @pytest.mark.real_meta_cache
# (the port tests exercise the real module against temp dirs).
import pytest as _pytest

_real_mc = _pytest.importorskip("services.meta_cache")


@_pytest.fixture(autouse=True)
def _isolate_meta_cache(request):
    if request.node.get_closest_marker("real_meta_cache"):
        yield
        return
    from unittest.mock import AsyncMock
    _names = ("get_track", "put_track", "get_bio", "put_bio", "get_fact",
              "put_fact", "artwork_path", "store_artwork", "init", "aclose")
    _saved = {n: getattr(_real_mc, n) for n in _names}
    for n in _names:
        setattr(_real_mc, n, AsyncMock(return_value=None))
    # the exact-repeat cache is DB-backed too: same isolation, so handler
    # tests never touch data/bot-search-cache.db (pure helpers stay real)
    _sc = _pytest.importorskip("services.search_cache")
    _sc_names = ("get", "put", "init", "aclose")
    _sc_saved = {n: getattr(_sc, n) for n in _sc_names}
    for n in _sc_names:
        setattr(_sc, n, AsyncMock(return_value=None))
    yield
    for n, fn in _saved.items():
        setattr(_real_mc, n, fn)
    for n, fn in _sc_saved.items():
        setattr(_sc, n, fn)
