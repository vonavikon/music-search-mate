"""Тесты honeypot-ловушек (волна 53, web/honeypot.py): хранилище
init/record_hit/is_trapped + TTL-чистка + схлопывание повторов, HTTP-поведение
роутера на мини-приложении (приманка отвечает пустым 404/403 без подписи
фреймворка и запоминает IP; чистый IP не помечен), XFF учитывается только от
доверенного peer (зеркало логики web/app.py). БД уводится в tmp через
WEB_DATA_DIR (conftest.py), сети нет: всё офлайн.

Ловушки не выдают себя: пустое тело, без Server-заголовка, не 200: здесь
это проверяется явно (жёсткое правило волны).
"""
import asyncio
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from web import honeypot

_DB_FILE = "honeypot.db"


@pytest.fixture(autouse=True)
def _fresh_honeypot():
    """Модуль это singleton: между тестами состояние (БД/соль/счётчики/лок)
    сбрасываем. Открытые соединения закрывают сами тесты: unit-флоу через
    close() внутри asyncio.run, HTTP через shutdown мини-приложения
    (иначе соединение aiosqlite живёт в чужом event loop)."""
    honeypot._reset()
    yield
    honeypot._reset()


def _db_path() -> Path:
    return Path(os.environ["WEB_DATA_DIR"]) / _DB_FILE


def _mini_app() -> FastAPI:
    """FastAPI + honeypot.router ровно как подключит лид (одна строка),
    плюс служебный маршрут /__trapped: is_trapped выполняется в ТОМ ЖЕ
    event loop, что и запросы (aiosqlite-соединение loop-зависимо)."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await honeypot.init()
        yield
        await honeypot.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(honeypot.router)

    @app.get("/__trapped")
    async def _trapped(ip: str):
        return {"trapped": await honeypot.is_trapped(ip)}

    return app


# ---------- хранилище: init / record_hit / is_trapped ----------

def test_record_and_is_trapped_roundtrip():
    """Попадание запоминается, чужой IP чист; close корректно гасит БД."""
    async def flow():
        await honeypot.init()
        await honeypot.record_hit("203.0.113.10", "/wp-login.php")
        assert await honeypot.is_trapped("203.0.113.10") is True
        assert await honeypot.is_trapped("198.51.100.3") is False
        await honeypot.close()
    asyncio.run(flow())


def test_own_db_file_not_web_events():
    """Хранилище: свой honeypot.db в WEB_DATA_DIR, web-events.db аналитики
    не создаётся: чистки аналитики не трогают память ловушек."""
    async def flow():
        await honeypot.init()
        await honeypot.record_hit("203.0.113.10", "/.env")
        await honeypot.close()
    asyncio.run(flow())
    assert _db_path().exists()
    assert not (Path(os.environ["WEB_DATA_DIR"]) / "web-events.db").exists()


def test_ip_stored_only_as_hash():
    """В таблице нет сырого IP: только дневной sha256-хеш с той же солью,
    что у аналитики (ожидание считаем внутри флоу, до close-сброса соли)."""
    state = {}

    async def flow():
        await honeypot.init()
        await honeypot.record_hit("203.0.113.55", "/.env")
        state["expected"] = honeypot._ip_hash(
            honeypot._salt, honeypot._utc_today(), "203.0.113.55")
        await honeypot.close()
    asyncio.run(flow())
    con = sqlite3.connect(_db_path())
    try:
        rows = con.execute(
            "SELECT ip_hash, path FROM honeypot_hits").fetchall()
    finally:
        con.close()
    assert len(rows) == 1
    ip_hash, path = rows[0]
    assert ip_hash == state["expected"]
    assert len(ip_hash) == 64 and "203.0.113.55" not in ip_hash
    assert path == "/.env"


def test_dedupe_collapses_repeated_hits():
    """Сканер долбит одну дверь: в БД одна строка на ip+path в пределах
    часа, счётчик snapshot при этом считает каждый запрос."""
    async def flow():
        await honeypot.init()
        for _ in range(5):
            await honeypot.record_hit("203.0.113.12", "/wp-login.php")
        await honeypot.close()
    asyncio.run(flow())
    con = sqlite3.connect(_db_path())
    try:
        n = con.execute("SELECT COUNT(*) FROM honeypot_hits").fetchone()[0]
    finally:
        con.close()
    assert n == 1
    snap = honeypot.snapshot()
    assert snap["hits_total"] == 5
    assert snap["by_path"]["/wp-login.php"] == 5


# ---------- TTL ----------

def test_ttl_sweep_removes_expired(monkeypatch):
    """WEB_HONEYPOT_TTL_DAYS=7: строка старше 7 дней выметается при init,
    is_trapped по ней больше не срабатывает."""
    monkeypatch.setenv("WEB_HONEYPOT_TTL_DAYS", "7")

    async def seed():
        await honeypot.init()
        await honeypot.record_hit("203.0.113.13", "/.env")
        await honeypot.close()
    asyncio.run(seed())

    con = sqlite3.connect(_db_path())
    con.execute("UPDATE honeypot_hits SET ts = ts - 8 * 86400")
    con.commit()
    con.close()

    async def reflow():
        removed = await honeypot.init()
        assert removed == 1
        assert await honeypot.is_trapped("203.0.113.13") is False
        await honeypot.close()
    asyncio.run(reflow())


def test_ttl_zero_forbids_everything(monkeypatch):
    """TTL=0: «ничего не помним»: init выметает всё, is_trapped всегда
    False (ловушка отвечает, но не метит)."""
    monkeypatch.setenv("WEB_HONEYPOT_TTL_DAYS", "0")

    async def flow():
        await honeypot.init()
        await honeypot.record_hit("203.0.113.14", "/wp-login.php")
        assert await honeypot.is_trapped("203.0.113.14") is False
        await honeypot.close()
    asyncio.run(flow())
    con = sqlite3.connect(_db_path())
    try:
        n = con.execute("SELECT COUNT(*) FROM honeypot_hits").fetchone()[0]
    finally:
        con.close()
    assert n == 0


# ---------- HTTP: мини-FastAPI(app + router) ----------

_TRAP_EXPECT = [
    ("/wp-login.php", 404, "GET"),
    ("/wp-admin/", 403, "GET"),
    ("/wp-admin/setup-config.php", 403, "GET"),
    ("/.env", 404, "GET"),
    ("/admin/config.php", 404, "GET"),
    ("/phpmyadmin/", 403, "GET"),
    ("/phpmyadmin/index.php", 403, "GET"),
    ("/.git/config", 404, "GET"),
    ("/xmlrpc.php", 403, "POST"),
]


def test_trap_routes_answer_plain_errors_and_remember_ip():
    """Каждая приманка: заявленный статус, ПУСТОЕ тело (без подписи
    фреймворка и без Server-заголовка), IP запоминается; чистый IP нет."""
    with TestClient(_mini_app(), client=("203.0.113.20", 44444)) as c:
        for path, status, method in _TRAP_EXPECT:
            r = c.request(method, path)
            assert r.status_code == status, path
            assert r.text == "", path
            assert "server" not in r.headers, path
        trapped = c.get("/__trapped", params={"ip": "203.0.113.20"})
        assert trapped.json() == {"trapped": True}
        clean = c.get("/__trapped", params={"ip": "198.51.100.1"})
        assert clean.json() == {"trapped": False}
        snap = honeypot.snapshot()
        assert snap["hits_total"] == len(_TRAP_EXPECT)
        assert snap["by_path"]["/wp-login.php"] == 1
        # волна 60: метка = ШАБЛОН маршрута (конечная кардинальность
        # у catch-all), не сырой путь
        assert snap["by_path"]["/wp-admin/{rest:path}"] == 1


def test_normal_paths_do_not_trap():
    """Обычные пути роутер не перехватывает: 404 мини-приложения с JSON
    detail (не наш пустой), IP не помечается."""
    with TestClient(_mini_app(), client=("198.51.100.2", 44444)) as c:
        r = c.get("/")
        assert r.status_code == 404
        assert r.json() == {"detail": "Not Found"}
        assert c.get("/api/health").status_code == 404
        assert c.get("/__trapped",
                     params={"ip": "198.51.100.2"}).json() == {"trapped": False}
        assert honeypot.snapshot()["hits_total"] == 0


def test_xff_trusted_proxy_records_real_client():
    """Peer = доверенный прокси (дефолт 127.0.0.1): XFF честный, метится
    реальный клиент из XFF, сам прокси не записывается (за Caddy так)."""
    with TestClient(_mini_app(), client=("127.0.0.1", 44444)) as c:
        c.get("/wp-login.php", headers={"X-Forwarded-For": "203.0.113.30"})
        assert c.get("/__trapped",
                     params={"ip": "203.0.113.30"}).json() == {"trapped": True}
        assert c.get("/__trapped",
                     params={"ip": "127.0.0.1"}).json() == {"trapped": False}


def test_xff_spoof_from_untrusted_peer_ignored():
    """Чужой peer с подложным XFF: заголовок игнорируется, метится сам
    peer (зеркало анти-спуфа _client_ip из web/app.py)."""
    with TestClient(_mini_app(), client=("203.0.113.40", 44444)) as c:
        c.get("/.env", headers={"X-Forwarded-For": "6.6.6.6"})
        assert c.get("/__trapped",
                     params={"ip": "6.6.6.6"}).json() == {"trapped": False}
        assert c.get("/__trapped",
                     params={"ip": "203.0.113.40"}).json() == {"trapped": True}


async def test_trusted_ip_is_never_trapped(tmp_path, monkeypatch):
    """26.11.2026: аудит изнутри VPN владельца открыл /.env, ловушка на 30
    суток пометила адрес выхода VPN, а с ним самого владельца (тесный лимит,
    429 на втором поиске). Адрес из WEB_HONEYPOT_TRUSTED_IPS не считается
    пойманным, даже когда попадания записаны."""
    import os
    from web import honeypot
    monkeypatch.setattr(honeypot, "_conn", None)
    monkeypatch.setattr(honeypot, "_salt", None)
    monkeypatch.setattr(honeypot, "_dir", tmp_path)
    monkeypatch.setenv("WEB_HONEYPOT_TTL_DAYS", "30")
    monkeypatch.setenv("WEB_HONEYPOT_TRUSTED_IPS", "203.0.113.7, 2001:db8::1")
    await honeypot.record_hit("203.0.113.7", "/.env")
    await honeypot.record_hit("198.51.100.9", "/.env")
    assert not await honeypot.is_trapped("203.0.113.7")     # свой адрес
    assert await honeypot.is_trapped("198.51.100.9")       # чужой помечен как прежде
    monkeypatch.delenv("WEB_HONEYPOT_TRUSTED_IPS")
    assert await honeypot.is_trapped("203.0.113.7")        # без списка правило прежнее
    await honeypot.close()
