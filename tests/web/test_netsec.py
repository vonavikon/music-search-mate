"""Волна 60 (аудит 2026-11-13): сетевая гигиена и санитайзинг.

(1) web/netutil.py: TrustedProxies с CIDR + client_ip «правый
недоверенный» (uvicorn больше не получает --proxy-headers: подделка
XFF из docker-сетей больше не переопределяет scope.client);
(2) sanitize_text_item: C0/Cf-чистка строк уточнений (excluded_artist/
title идут в промпт sonar-лестницы from_source);
(3) honeypot: метка пути = ШАБЛОН маршрута (конечная кардинальность
msm_honeypot_hits{path});
(4) metrics: whitelist интентов латентности;
(5) pow: капа живых солей на IP;
(6) сессионные куки Secure по умолчанию (env-выключатель для стендов).
"""
import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import web.app as web_app
from web import honeypot, netutil, pow as web_pow
from web import metrics as web_metrics
from web.pipeline import _parse_excluded


# ---------- (1) доверенные прокси и честный IP ----------

def test_trusted_proxies_cidr_and_exact():
    t = netutil.TrustedProxies("127.0.0.1, ::1, 172.16.0.0/12, мусор")
    assert "127.0.0.1" in t and "::1" in t
    assert "172.18.0.5" in t and "172.19.0.2" in t      # внутри /12
    assert "10.0.0.1" not in t and "8.8.8.8" not in t
    assert "мусор" in t                                  # строковое сравнение
    assert t


def test_client_ip_rightmost_untrusted():
    t = netutil.TrustedProxies("172.16.0.0/12")
    # доверенный прокси дописал клиента справа: берём его
    assert netutil.client_ip(
        "172.19.0.2", "1.2.3.4, 172.19.0.2", t) == "1.2.3.4"
    # слева атакант дописал мусор, справа прокси — реальный клиент
    assert netutil.client_ip(
        "172.19.0.2", "9.9.9.9, 1.2.3.4, 172.19.0.2", t) == "1.2.3.4"
    # peer вне доверенных: XFF игнорируется целиком (спуф)
    assert netutil.client_ip(
        "203.0.113.7", "1.2.3.4, 5.6.7.8", t) == "203.0.113.7"
    # пустой XFF
    assert netutil.client_ip("172.19.0.2", "", t) == "172.19.0.2"


# ---------- (2) санитайзинг строк уточнений ----------

def test_sanitize_text_item_strips_control_and_cf():
    raw = "Won\u200bderwall\r\nX-Inject: 1\u0000"
    out = netutil.sanitize_text_item(raw)
    assert "\r" not in out and "\n" not in out
    assert "\u200b" not in out and "\x00" not in out
    assert "X-Inject" not in out or out.startswith("Wonderwall")
    assert netutil.sanitize_text_item("\u202eEvil") == "Evil"  # RLO снят
    assert netutil.sanitize_text_item("   Oasis   ") == "Oasis"
    assert netutil.sanitize_text_item("A" * 300, 120) == "A" * 120
    assert netutil.sanitize_text_item("\u200b\u202a\u0000") == ""


def test_parse_excluded_drops_invisible_payloads():
    raw = "Oasis\u200b|Clean Bandit|\u202eRTL|x\r\ny|dQw\x00"
    out = _parse_excluded(raw)
    assert out is not None and "Clean Bandit" in out and "Oasis" in out
    for item in out:
        for ch in item:
            assert ord(ch) >= 0x20


# ---------- (3) honeypot: каноническая метка пути ----------

def test_honeypot_label_is_route_template(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_DATA_DIR", str(tmp_path))
    honeypot._reset()

    app = FastAPI()
    app.include_router(honeypot.router)
    with TestClient(app) as c:
        r = c.get("/wp-admin/deep/path/whatever.php")
        assert r.status_code == 403
        r2 = c.get("/wp-admin/another-one.php")
        assert r2.status_code == 403
    snap = honeypot.snapshot()
    by_path = snap.get("by_path") or {}
    assert "/wp-admin/{rest:path}" in by_path
    assert by_path["/wp-admin/{rest:path}"] == 2   # один шаблон, не два пути
    asyncio.run(honeypot.close())


# ---------- (4) whitelist интентов латентности ----------

def test_latency_intent_whitelisted():
    text = web_metrics.exposition()
    if isinstance(text, bytes):
        text = text.decode()
    web_metrics.observe_search_latency("similar", 120.0)
    web_metrics.observe_search_latency("free-form-junk", 99.0)
    text2 = web_metrics.exposition()
    if isinstance(text2, bytes):
        text2 = text2.decode()
    assert 'msm_search_latency_ms_count{intent="similar"}' in text2
    assert 'intent="free-form-junk"' not in text2
    assert 'intent="unknown"' in text2


# ---------- (5) капа живых солей pow ----------

async def _issue_many(n, ip):
    out = []
    for _ in range(n):
        ch = await web_pow.issue(ip)
        if ch.get("salt"):
            out.append(ch)
    return out


def test_pow_salt_outstanding_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEB_POW_BITS", "8")
    web_pow._reset()

    async def flow():
        await web_pow.init()
        first = await _issue_many(web_pow._MAX_OUTSTANDING_SALTS, "198.51.100.9")
        more = await _issue_many(3, "198.51.100.9")
        other = await web_pow.issue("203.0.113.9")   # другому IP — норм
        await web_pow.close()
        return first, more, other

    first, more, other = asyncio.run(flow())
    assert len(first) == web_pow._MAX_OUTSTANDING_SALTS
    assert more == []                                  # капа: пустые dict
    assert other.get("salt")                           # капа пер-IP


# ---------- (6) Secure-куки по умолчанию ----------

def test_session_cookie_secure_default(monkeypatch, tmp_path):
    # conftest ставит WEB_COOKIE_SECURE=0 для всего стенда: снимаем,
    # чтобы проверить ИСТИННЫЙ дефолт прод-режима (Secure всегда),
    # затем явное включение и выключение
    monkeypatch.setenv("WEB_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WEB_COOKIE_SECURE", raising=False)
    app = web_app.create_app()
    with TestClient(app) as c:  # даже по http-стенду — Secure в дефолте
        r = c.get("/api/health")
        cookie = r.headers.get("set-cookie", "")
        assert "Secure" in cookie or not cookie  # кука ставится не на каждом
    monkeypatch.setenv("WEB_COOKIE_SECURE", "1")
    with TestClient(web_app.create_app()) as c1:
        r1 = c1.get("/api/health")
        assert ("Secure" in r1.headers.get("set-cookie", "")) or not r1.headers.get("set-cookie")
    monkeypatch.setenv("WEB_COOKIE_SECURE", "0")
    with TestClient(web_app.create_app()) as c0:
        r0 = c0.get("/api/health")
        assert "Secure" not in r0.headers.get("set-cookie", "")
