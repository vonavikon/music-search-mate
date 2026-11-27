"""Pytest fixtures providing a mocked test pipeline.

Герметичность набора (волна 45), всё ниже в этом файле:
  * `_no_network` — ни один тест не ходит в сеть, попытка роняет тест;
  * `_no_dev_env` — без .env разработчика: ключи пустые или заглушки;
  * `no_ytdlp_network` — общая подмена точки входа yt-dlp (подключать явно).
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

# --- Тесты сайта: tests/web и tests/test_remote_meta_cache.py -------------------
# В этом репозитории исходники сайта лежат в git вместе с тестами (web/ вошёл
# в git 23.11.2026). Оговорка ниже — страховка для выкладок без кода сайта.
# Публичное зеркало бота (music-search-mate) с 27.11.2026 не вывозит ни web/,
# ни тесты сайта: у сайта свой публичный репозиторий (music-search-mate-web).
# Раньше тесты сайта оставались в зеркале без кода, сборка падала на импорте
# (35 ошибок с 11.11.2026), и из-за этого не выполнялся ни один тест, включая
# тесты бота. Когда кода сайта нет на диске, тесты сайта пропускаются, и об
# этом пишется строка в итог.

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
    """Попытка вне теста (поток, переживший свой тест; сборка) — тоже провал:
    счётчик теста её уже не увидит, а прогон не должен остаться зелёным."""
    with _net_lock:
        stray = list(_net_stray)
    if stray:
        raise pytest.UsageError(f"код пытался в сеть вне теста: {stray[:5]}")


# ---------- запрет сети: набор её не покидает -----------------------------------
# Одно правило на каждый тест. Подключение к AF_INET/AF_INET6, разрешение имени
# и датаграмма наружу отклоняются и СЧИТАЮТСЯ; тест, при котором была попытка,
# падает на teardown с именем адреса — даже если код проглотил исключение
# (fail-soft слои движка и сайта глотают его молча: до запрета 57 тестов
# уходили в DNS по-настоящему, и все были зелёные).
#
# Запрет держится весь процесс, а не время фикстуры: yt-dlp работает в потоках
# executor'а, и поток, переживший свой тест, не должен найти сеть открытой.
# Подмены стоят на модуле и классе socket и не снимаются до конца прогона.
# AF_UNIX не трогаем: asyncio будит себя через socketpair.
#
# Код получает правдоподобный отказ (gaierror на разрешении имени,
# ConnectionRefusedError на подключении), а не RuntimeError: пути «сети нет»
# идут так же, как в проде без сети. Единственный признак нарушения — счётчик.

_NET_FAMILIES = (socket.AF_INET, getattr(socket, "AF_INET6", object()))
_NET_LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex",
                "gethostbyaddr", "getnameinfo")
_NET_EAI = getattr(socket, "EAI_NONAME", -2)
_net_lock = threading.Lock()
_net_installed = False
_net_test = None            # nodeid выполняющегося теста; None = теста нет
_net_attempts = []          # попытки текущего теста
_net_stray = []             # попытки вне теста: сборка, поток, переживший тест
_net_total = 0
_net_dirty = 0              # тесты, при которых была попытка
_net_main = threading.get_ident()


def _net_address(address) -> str:
    """Имя адреса одной строкой: ('www.youtube.com', 443) -> www.youtube.com:443."""
    if (isinstance(address, tuple) and len(address) >= 2
            and not isinstance(address[1], tuple)):
        host, port = address[0], address[1]
        if isinstance(host, bytes):
            host = host.decode("utf-8", "replace")
        return f"{host}:{port}"
    return str(address)


def _net_refused(kind: str, address) -> str:
    """Считает попытку и возвращает текст отказа (он же — имя адреса)."""
    where = ""
    if threading.get_ident() != _net_main:
        where = f" [поток {threading.current_thread().name}]"
    target = f"{kind} {_net_address(address)}{where}"
    with _net_lock:
        (_net_attempts if _net_test is not None else _net_stray).append(target)
    return f"network is forbidden in tests: {target}"


def _net_install() -> None:
    """Ставит запрет на процесс: первым тестом, один раз за прогон."""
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
            return errno.ECONNREFUSED      # контракт connect_ex: errno, без исключения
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
    """Без сети на время каждого теста: попытка роняет тест на teardown.

    Отдаёт список попыток этого теста («kind адрес»): проверка самой защиты
    читает его через эту фикстуру и чистит; остальным тестам список не нужен
    — нарушение видно в падении."""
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

    # PTB 22.x: BaseRequest gained abstract timeout properties — stub them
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
    """База движка у каждого теста своя, в tmp, со схемой. services.store
    импортирует DB_PATH из config при загрузке модуля, поэтому патч одного
    config.DB_PATH не действовал: тесты бота писали в настоящий
    data/music-search.db разработчика (найдено 27.11.2026 по времени файла).
    В CI, где этого файла нет, набор и так зелёный, значит пустая база никого
    не ломает; схема создаётся, чтобы store-функции вели себя как в бою."""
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
    """B3: the this_track pipeline calls YouTube's search-suggest endpoint
    (services/suggest.py). Cut its HTTP layer for EVERY test — the suite is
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
    """Точка входа yt-dlp, заменённая на молчаливую: services/search.py зовёт
    yt_dlp.YoutubeDL(opts) как контекст-менеджер и extract_info(url)."""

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
    """Шаг enrich офлайн: настоящий yt_dlp.YoutubeDL заменён молчаливым
    (extract_info -> None). Сам `_extract_info_no_dl`, enrich_candidates и
    пайплайн остаются настоящими — подмена ровно внешнего слоя. Подключать
    явно: pytestmark = pytest.mark.usefixtures("no_ytdlp_network")."""
    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _SilentYoutubeDL)


# ---------- без .env разработчика ----------------------------------------------
# config.load_config() и web.pipeline._build_config() зовут dotenv.load_dotenv().
# Рядом с тестами лежит настоящий .env, и его ключи (BOT_TOKEN, BOTHUB_API_KEY,
# LASTFM_API_KEY, WEB_GA4_*) попадали в процесс тестов: несколько тестов
# проходили только с ними. Здесь load_dotenv не читает ни одного файла, а
# внешние ключи стоят пустыми или заглушками на весь прогон; тест, которому
# нужен ключ, выставляет его сам (monkeypatch.setenv поверх).
_ENV_STUBS = {
    # обязательные для config.load_config(): заглушки, не настоящие ключи
    "BOT_TOKEN": "123456789:TEST-TOKEN-XXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    "BOTHUB_API_KEY": "",      # пустой = движок идёт в raw-поиск без LLM
    "LASTFM_API_KEY": "",      # пустой = слой Last.fm выключен
    "TG_API_HASH": "",
    # трейсинг и аналитика выключены: экспортёрам нечего отправлять
    "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "",
    "LANGFUSE_HOST": "", "LANGFUSE_BASE_URL": "",
    "WEB_LANGFUSE_PUBLIC_KEY": "", "WEB_LANGFUSE_SECRET_KEY": "",
    "WEB_GA4_MEASUREMENT_ID": "", "WEB_GA4_API_SECRET": "",
    # общий кеш метаданных и cookies yt-dlp — только явной рукой теста
    "MSM_CACHE_TOKEN": "", "MSM_CACHE_TOKEN_FILE": "", "MSM_CACHE_URL": "",
    "YTDLP_COOKIEFILE": "",
}


@pytest.fixture(scope="session", autouse=True)
def _no_dev_env():
    import dotenv
    import dotenv.main

    def _no_dotenv(*args, **kwargs):
        return False        # контракт load_dotenv: ни одной переменной не выставлено

    real_load_dotenv = dotenv.main.load_dotenv
    mp = pytest.MonkeyPatch()
    try:
        for name, value in _ENV_STUBS.items():
            mp.setenv(name, value)
        mp.setattr(dotenv.main, "find_dotenv", lambda *a, **kw: "")
        mp.setattr(dotenv, "find_dotenv", lambda *a, **kw: "")
        mp.setattr(dotenv.main, "load_dotenv", _no_dotenv)
        mp.setattr(dotenv, "load_dotenv", _no_dotenv)
        # модули, импортированные во время сборки (config.py), уже унесли
        # настоящую функцию в своё имя — подменяем и эти ссылки. Читаем
        # __dict__, а не getattr: у ленивых модулей (yt_dlp.dependencies.*)
        # доступ к отсутствующему атрибуту тянет импорт
        for mod in list(sys.modules.values()):
            namespace = getattr(mod, "__dict__", None)
            if namespace is not None and namespace.get("load_dotenv") is real_load_dotenv:
                mp.setattr(mod, "load_dotenv", _no_dotenv)
        yield
    finally:
        mp.undo()


# ---------- meta cache isolation (12.11) ----------
# handler code calls services.meta_cache at card/fact/bio/artwork sites;
# unpatched tests used to open the REAL data/meta-cache.db and a hit from a
# previous run silently changed control flow (head-start test flake). Every
# test gets a no-op cache unless it opts in with @pytest.mark.real_meta_cache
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
