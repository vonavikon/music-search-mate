"""Тесты PoW-турникета (волна 53-3, web/pow.py + интеграция в web/app.py).

Юнит-слой (asyncio.run, как test_honeypot.py): выдача задачи и честное
решение (sha256 с bits=8: env WEB_POW_BITS, дефолт 17 слишком медленный
для теста), неверный nonce и мусорный заголовок, повторное использование
соли, просроченная соль, соль чужого IP. Интеграционный слой (паттерн
test_gate.py: httpx ASGITransport + ручной lifespan): тесный 429 /api/
search несёт поле pow; запрос с решением X-Msm-Pow идёт обычной лестницей;
далее без заголовка по пардону не 429; тесные 429 /api/search/stream и
/api/stream тоже несут pow. WEB_DATA_DIR уводит pow.db в tmp (conftest.py),
сети нет. Майнер честный: перебор sha256 до нужного числа нулевых БИТ.
"""
import asyncio
import hashlib
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import web.app as web_app
import web.behavior
from web import pow

_BITS_TEST = 8
_DB_FILE = "pow.db"


@pytest.fixture(autouse=True)
def _fresh_pow(monkeypatch):
    """Модуль это singleton: между тестами состояние (БД/соль/лок)
    сбрасываем; WEB_POW_BITS=8 везде, дефолтные 17 замедлили бы майнинг.
    Открытые соединения закрывают сами тесты: unit-флоу через close()
    внутри asyncio.run, HTTP через shutdown lifespan приложения."""
    monkeypatch.setenv("WEB_POW_BITS", str(_BITS_TEST))
    pow._reset()
    yield
    pow._reset()


def _db_path() -> Path:
    return Path(os.environ["WEB_DATA_DIR"]) / _DB_FILE


def _zero_bits(salt_str: str, nonce) -> int:
    digest = hashlib.sha256(f"{salt_str}:{nonce}".encode()).digest()
    return pow._leading_zero_bits(digest)


def _mine(salt_str: str, need_bits: int) -> str:
    """Nonce (десятичная запись), дающий >= need_bits нулевых БИТ: при
    bits=8 в среднем 128 итераций sha256, миллисекунды."""
    nonce = 0
    while _zero_bits(salt_str, nonce) < need_bits:
        nonce += 1
    return str(nonce)


def _failing_nonce(salt_str: str, need_bits: int) -> str:
    """Nonce, заведомо НЕ решающий задачу (для негативных проверок)."""
    nonce = 0
    while _zero_bits(salt_str, nonce) >= need_bits:
        nonce += 1
    return str(nonce)


# ---------- честность подсчёта битов (БИТЫ, не hex-нули) ----------

def test_leading_zero_bits_counts_bits_not_hex_zeros():
    """0x01 -> 7 нулевых битов, 0x80 -> 0, нулевой дайджест -> 256:
    hex-нулей тут ноль, сложность считается по битам."""
    assert pow._leading_zero_bits(b"\x01" + b"\xff" * 31) == 7
    assert pow._leading_zero_bits(b"\x80" + b"\x00" * 31) == 0
    assert pow._leading_zero_bits(b"\x00" * 32) == 256
    assert pow._leading_zero_bits(b"\x0f" + b"\x11" * 31) == 4


# ---------- юнит: issue / verify / pardoned ----------

def test_issue_and_verify_honest_solution():
    """Выдача: соль 32 hex, bits из env, max_age = TTL (дефолт 300).
    Честное решение verify=True, пардон встаёт только на IP просителя."""
    async def flow():
        await pow.init()
        ch = await pow.issue("203.0.113.10")
        assert set(ch) == {"salt", "bits", "max_age"}
        assert ch["bits"] == _BITS_TEST
        assert ch["max_age"] == 300
        assert len(ch["salt"]) == 32
        int(ch["salt"], 16)  # строго hex
        nonce = _mine(ch["salt"], _BITS_TEST)
        assert await pow.verify("203.0.113.10",
                                f"{ch['salt']}:{nonce}") is True
        assert await pow.pardoned("203.0.113.10") is True
        assert await pow.pardoned("198.51.100.7") is False
        await pow.close()
    asyncio.run(flow())


def test_wrong_nonce_and_garbage_header_rejected():
    """Nonce без нужных нулевых битов = False; мусорные заголовки
    (без двоеточия, не-hex соль, знак/буквы в nonce, пусто) = False
    без касания БД."""
    async def flow():
        await pow.init()
        ch = await pow.issue("203.0.113.11")
        bad = _failing_nonce(ch["salt"], _BITS_TEST)
        assert await pow.verify("203.0.113.11",
                                f"{ch['salt']}:{bad}") is False
        for header in ("", "только-соль", f"{ch['salt']}",
                       f"{'zz' * 16}:1", f"{ch['salt']}:-1",
                       f"{ch['salt']}:abc", f"{ch['salt']}:1 2",
                       f"{ch['salt']}:1:2"):
            assert await pow.verify("203.0.113.11", header) is False, header
        assert await pow.pardoned("203.0.113.11") is False
        await pow.close()
    asyncio.run(flow())


def test_salt_single_use():
    """Соль одноразовая: второе verify с тем же решением = False."""
    async def flow():
        await pow.init()
        ch = await pow.issue("203.0.113.12")
        header = f"{ch['salt']}:{_mine(ch['salt'], _BITS_TEST)}"
        assert await pow.verify("203.0.113.12", header) is True
        assert await pow.verify("203.0.113.12", header) is False
        await pow.close()
    asyncio.run(flow())


def test_expired_salt_rejected():
    """Соль старше WEB_POW_SALT_TTL_SEC (дефолт 300) не проходит, даже
    с честным решением (сдвиг ts в самой БД, как test_honeypot.py)."""
    state = {}

    async def seed():
        await pow.init()
        ch = await pow.issue("203.0.113.13")
        state["header"] = f"{ch['salt']}:{_mine(ch['salt'], _BITS_TEST)}"
        await pow.close()
    asyncio.run(seed())

    con = sqlite3.connect(_db_path())
    con.execute("UPDATE issued_salts SET ts = ts - 301")
    con.commit()
    con.close()

    async def reflow():
        await pow.init()
        assert await pow.verify("203.0.113.13",
                                state["header"]) is False
        assert await pow.pardoned("203.0.113.13") is False
        await pow.close()
    asyncio.run(reflow())


def test_salt_bound_to_requester_ip():
    """Соль, выданная другому IP, не принимается; неудачная попытка не
    жжёт выдачу: тот же заголовок потом проходит с IP просителя."""
    async def flow():
        await pow.init()
        ch = await pow.issue("203.0.113.14")
        header = f"{ch['salt']}:{_mine(ch['salt'], _BITS_TEST)}"
        assert await pow.verify("198.51.100.2", header) is False
        assert await pow.verify("203.0.113.14", header) is True
        await pow.close()
    asyncio.run(flow())


def test_ttl_sweep_on_init():
    """init выметает просроченные соли и истёкшие пардоны, живое не
    трогает (сдвиг ts/until в БД между двумя init)."""
    state = {}

    async def seed():
        await pow.init()
        ch = await pow.issue("203.0.113.15")
        state["live_salt"] = ch["salt"]
        state["live_header"] = f"{ch['salt']}:{_mine(ch['salt'], _BITS_TEST)}"
        await pow.issue("203.0.113.15")  # вторая соль уйдёт в просрочку
        await pow.close()
    asyncio.run(seed())

    con = sqlite3.connect(_db_path())
    stale = con.execute(
        "SELECT salt FROM issued_salts WHERE salt != ?",
        (state["live_salt"],)).fetchone()[0]
    con.execute("UPDATE issued_salts SET ts = ts - 301 WHERE salt = ?",
                (stale,))
    con.execute(
        "INSERT INTO pardons (ip_hash, until) VALUES ('deadbeef', 1)")
    con.commit()
    con.close()

    async def reflow():
        removed = await pow.init()
        assert removed == 2  # просроченная соль + истёкший пардон
        assert await pow.verify("203.0.113.15",
                                state["live_header"]) is True
        await pow.close()
    asyncio.run(reflow())


# ---------- интеграция: тесный 429 несёт задачу, решение пардонит ----------

def _vid(i: int) -> str:
    return f"{i:010d}a"


class FakeMedia:
    """Готовка = мгновенный успех; счётчик вызовов (паттерн test_gate.py)."""

    def __init__(self, path):
        self._path = path
        self.ready: set[str] = set()
        self.calls = 0

    def _audio_path(self, video_id: str):
        return self._path if video_id in self.ready else None

    async def prepare(self, video_id: str):
        if video_id not in self.ready:
            self.calls += 1
            self.ready.add(video_id)
        return self._path

    def touch(self, video_id: str) -> None:
        pass


async def _ok_search(q, context=None, exclude=None, excluded_artist="",
                     excluded_title="", restart_streak=0, session_id="",
                     lang="ru"):
    return {"status": "ok", "confidence": "high", "intent": "mood",
            "question": "", "card": {"video_id": "aaaaaaaaaaa",
                                     "title": "t", "artist": "a"}}


def _env(monkeypatch, tmp_path, **env):
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_MEDIA_CACHE_DIR": str(tmp_path / "web-media"),
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_BEHAVIOR_CACHE_TTL": "0"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)


@asynccontextmanager
async def _client(monkeypatch, tmp_path, media=None, **env):
    _env(monkeypatch, tmp_path, **env)
    app = web_app.create_app()
    async with app.router.lifespan_context(app):
        if media is not None:
            app.state.media = media
        app.state.pipeline = SimpleNamespace(search=_ok_search)
        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test") as client:
            yield client, app


def _mark_via_behavior(monkeypatch):
    """Все запросы помечены: вердикт tighten (web/behavior.py мокнут,
    путь до honeypot/behavior в _tightened закрыт пардоном/verify)."""
    async def _tight(events_db, uid=None, ip_hash=None, window_minutes=10):
        return {"action": "tighten", "score": 1.0, "reasons": ["test"]}
    monkeypatch.setattr(web.behavior, "verdict", _tight)


async def test_pow_pardon_on_tight_search(monkeypatch, tmp_path):
    """Полный цикл: тесный 429 несёт pow-задачу; неверное решение не
    прощает; валидный X-Msm-Pow идёт обычной лестницей (200 при
    WEB_TIGHT_PER_HOUR=1); далее без заголовка пардон держит (не 429
    на втором подряд и дальше)."""
    _mark_via_behavior(monkeypatch)
    async with _client(monkeypatch, tmp_path,
                       WEB_TIGHT_PER_HOUR="1") as (c, app):
        r1 = await c.get("/api/search", params={"q": "a"})
        assert r1.status_code == 200          # первый: единственный тесный слот
        r2 = await c.get("/api/search", params={"q": "b"})
        assert r2.status_code == 429          # тесный лимит исчерпан
        body = r2.json()
        assert "detail" in body and body["retry_after"] >= 1
        assert set(body["pow"]) == {"salt", "bits", "max_age"}
        assert body["pow"]["bits"] == _BITS_TEST
        assert len(body["pow"]["salt"]) == 32
        assert body["pow"]["max_age"] == 300
        salt = body["pow"]["salt"]

        # неверное решение: пардона нет, соль не сожжена
        r_bad = await c.get("/api/search", params={"q": "c"},
                            headers={"X-Msm-Pow":
                                     f"{salt}:{_failing_nonce(salt, _BITS_TEST)}"})
        assert r_bad.status_code == 429

        # валидное решение: обычная лестница, пардон записан
        r3 = await c.get("/api/search", params={"q": "d"},
                         headers={"X-Msm-Pow":
                                  f"{salt}:{_mine(salt, _BITS_TEST)}"})
        assert r3.status_code == 200

        # дальше без заголовка: пардон, не тесный 429
        r4 = await c.get("/api/search", params={"q": "e"})
        assert r4.status_code == 200
        r5 = await c.get("/api/search", params={"q": "f"})
        assert r5.status_code == 200


async def test_pow_field_in_sse_and_stream_tight_429(monkeypatch, tmp_path):
    """Оба остальных тесных 429 тоже несут задачу: SSE-поиск (тот же
    tight_ip_limiter, слот уже снят стримом ниже) и готовка /api/stream
    (stream_limited)."""
    _mark_via_behavior(monkeypatch)
    track = tmp_path / "t.m4a"
    track.write_bytes(b"ab" * 2048)
    media = FakeMedia(track)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_TIGHT_PER_HOUR="1") as (c, app):
        r1 = await c.get(f"/api/stream/{_vid(1)}")
        assert r1.status_code == 200 and media.calls == 1  # тесный слот снят

        r_sse = await c.get("/api/search/stream", params={"q": "x"})
        assert r_sse.status_code == 429      # кеша нет: тесный лимит
        assert set(r_sse.json()["pow"]) == {"salt", "bits", "max_age"}

        r2 = await c.get(f"/api/stream/{_vid(2)}")  # новая готовка: тесный
        assert r2.status_code == 429 and media.calls == 1
        body = r2.json()
        assert set(body["pow"]) == {"salt", "bits", "max_age"}
        assert body["pow"]["bits"] == _BITS_TEST
        # и решение из стримового 429 пардонит поиск
        salt = body["pow"]["salt"]
        r3 = await c.get("/api/search", params={"q": "g"},
                         headers={"X-Msm-Pow":
                                  f"{salt}:{_mine(salt, _BITS_TEST)}"})
        assert r3.status_code == 200


async def test_unmarked_client_gets_no_pow_field(monkeypatch, tmp_path):
    """Обычный 429 лестницы немаркированного клиента поле pow не несёт
    (задача выдаётся только тесным лимитом)."""
    async def _ok(events_db, uid=None, ip_hash=None, window_minutes=10):
        return {"action": "ok", "score": 0.0, "reasons": []}
    monkeypatch.setattr(web.behavior, "verdict", _ok)
    async with _client(monkeypatch, tmp_path,
                       WEB_RATE_LIMIT_PER_HOUR="1",
                       WEB_SESSION_RATE_LIMIT_PER_HOUR="100000",
                       WEB_SUBNET_RATE_LIMIT_PER_HOUR="100000") as (c, app):
        assert (await c.get("/api/search", params={"q": "a"})).status_code == 200
        r = await c.get("/api/search", params={"q": "b"})
        assert r.status_code == 429
        assert "pow" not in r.json()
