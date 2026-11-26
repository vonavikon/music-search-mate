"""Тесты GA4 Measurement Protocol моста (волна 45-5, docs/analytics-concept.md
слой 4, web/ga4.py). Сети НЕТ: реальный POST живёт в единственной функции
web.ga4._post_json — все тесты подменяют её моком. Проверяется: выключение
без env (no-op без тасков), фильтр подмножества событий и ботов, формат
URL/payload (client_id, session_id-число, engagement_time_msec, dr,
отсутствие q), ретраи с бэкофом и тихий дроп, подключение в web/app.py
(lifespan start/stop + /api/events)."""
import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from web import ga4

MID = "G-TEST12345"
SECRET = "test-secret-1234567890"


@pytest.fixture(autouse=True)
async def _clean_ga4(monkeypatch):
    """Чистое состояние синглтона на каждый тест: env снесён, глобалы
    обнулены, флушер-таск остановлен В ЕГО цикле (мост не течёт между
    тестами; в sync-тестах TestClient-lifespan уже позвал shutdown —
    повторный вызов безвреден)."""
    for key in ("WEB_GA4_MEASUREMENT_ID", "WEB_GA4_API_SECRET",
                "WEB_GA4_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    yield
    try:
        await ga4.shutdown()
    except Exception:
        pass
    ga4._enabled = False
    ga4._measurement_id = ""
    ga4._api_secret = ""
    ga4._task = None
    ga4._queue = None
    ga4._wake = None


def _enable(monkeypatch, mid=MID, secret=SECRET):
    monkeypatch.setenv("WEB_GA4_MEASUREMENT_ID", mid)
    monkeypatch.setenv("WEB_GA4_API_SECRET", secret)


def _poster(calls):
    """Мок send-функции модуля: пишет (url, payload) в calls, отвечает ок."""
    async def fake_post(url, payload):
        calls.append((url, payload))
        return True
    return fake_post


# ---------- выключен без env ----------

async def test_disabled_without_env():
    assert ga4.start() is False
    assert ga4._task is None      # таск не создаётся
    assert ga4._queue is None
    # enqueue — no-op и не бросает
    ga4.enqueue({"name": "search_done", "props": {}, "uid": "u1",
                 "is_bot": False})
    assert ga4._queue is None


async def test_disabled_with_partial_env(monkeypatch):
    monkeypatch.setenv("WEB_GA4_API_SECRET", SECRET)  # ID нет
    assert ga4.configure() is False


async def test_force_off_with_keys(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setenv("WEB_GA4_ENABLED", "0")
    assert ga4.start() is False
    assert ga4._task is None


async def test_bad_measurement_id(monkeypatch):
    _enable(monkeypatch, mid="not-a-ga4-id")
    assert ga4.configure() is False


# ---------- фильтр подмножества ----------

async def test_only_subset_enqueued(monkeypatch):
    _enable(monkeypatch)
    assert ga4.start() is True
    for name in ("page_view", "click", "session_end", "scroll_depth",
                 "verdict_miss", "play_start", "error_client"):
        ga4.enqueue({"name": name, "props": {}, "uid": "u1",
                     "is_bot": False})
    assert ga4._queue.qsize() == 0
    ga4.enqueue({"name": "search_done", "props": {"status": "ok"},
                 "uid": "u1", "is_bot": False})
    assert ga4._queue.qsize() == 1


async def test_bot_events_not_enqueued(monkeypatch):
    _enable(monkeypatch)
    ga4.start()
    ga4.enqueue({"name": "search_done", "props": {}, "uid": "bot",
                 "is_bot": True})
    ga4.enqueue({"name": "session_start", "props": {}, "uid": "bot2",
                 "is_bot": 1})
    assert ga4._queue.qsize() == 0


async def test_no_identity_not_enqueued(monkeypatch):
    # нет ни puid, ни session_key — client_id не собрать, событие мимо
    _enable(monkeypatch)
    ga4.start()
    ga4.enqueue({"name": "search_done", "props": {}, "uid": None,
                 "session_key": "", "is_bot": False})
    assert ga4._queue.qsize() == 0


# ---------- флушер: URL и payload (мок send-функции) ----------

async def test_flush_payload_format(monkeypatch):
    _enable(monkeypatch)
    ga4.start()
    calls = []
    monkeypatch.setattr(ga4, "_post_json", _poster(calls))
    ga4.enqueue({"name": "session_start",
                 "props": {"ref_origin": "https://t.me",
                           "utm_source": "x", "gclid": "abc"},
                 "uid": "puid-1", "session_key": "sk-1",
                 "session_start_ts": 1762760400, "is_bot": False})
    ga4.enqueue({"name": "search_done",
                 "props": {"status": "ok", "took_ms": 1500, "q": "тайный запрос",
                           "q_norm": "тайный запрос", "q_len": 13,
                           "q_lang": "ru", "search_id": "sid-9"},
                 "uid": "puid-1", "session_key": "sk-1",
                 "session_start_ts": 1762760400, "is_bot": False})
    sent = await ga4.flush_pending()
    assert sent == 2
    assert len(calls) == 1            # один client_id — один запрос GA4
    url, payload = calls[0]
    assert url.startswith("https://www.google-analytics.com/mp/collect?")
    assert f"measurement_id={MID}" in url
    assert f"api_secret={SECRET}" in url
    assert payload["client_id"] == "puid-1"
    events = {e["name"]: e["params"] for e in payload["events"]}
    assert set(events) == {"session_start", "search_done"}
    ss = events["session_start"]
    assert ss["session_id"] == 1762760400
    assert isinstance(ss["session_id"], int)   # GA4: session_id — число
    assert ss["engagement_time_msec"] == 100
    assert ss["dr"] == "https://t.me"          # реферер входа, origin only
    sd = events["search_done"]
    assert sd["session_id"] == 1762760400      # склейка сессий GA4
    assert sd["engagement_time_msec"] == 100
    assert sd["status"] == "ok"
    assert sd["q_len"] == 13 and sd["q_lang"] == "ru"
    for params in events.values():
        assert "q" not in params               # тексты запросов — никогда
        assert "q_norm" not in params
        assert "gclid" not in params
        assert "utm_source" not in params
    # реальное время приёма: timestamp_micros не ставим
    for e in payload["events"]:
        assert "timestamp_micros" not in e


async def test_client_id_fallback_and_split(monkeypatch):
    # пустой puid -> client_id = session_key; разные client_id -> разные POST
    _enable(monkeypatch)
    ga4.start()
    calls = []
    monkeypatch.setattr(ga4, "_post_json", _poster(calls))
    ga4.enqueue({"name": "search_start", "props": {}, "uid": None,
                 "session_key": "sess-42", "session_start_ts": 1762760400,
                 "is_bot": False})
    ga4.enqueue({"name": "share_click", "props": {}, "uid": "puid-2",
                 "session_key": "sk-2", "session_start_ts": 1762760500,
                 "is_bot": False})
    await ga4.flush_pending()
    assert len(calls) == 2
    by_cid = {payload["client_id"] for _, payload in calls}
    assert by_cid == {"sess-42", "puid-2"}


async def test_server_twin_without_session_ts(monkeypatch):
    # серверные близнецы: session_start_ts нет — session_id опускается,
    # client_id = uid (sid)
    _enable(monkeypatch)
    ga4.start()
    calls = []
    monkeypatch.setattr(ga4, "_post_json", _poster(calls))
    ga4.enqueue({"name": "download_click", "props": {}, "uid": "sid-77",
                 "session_key": None, "session_start_ts": None,
                 "search_id": "abc", "is_bot": False})
    await ga4.flush_pending()
    assert len(calls) == 1
    _, payload = calls[0]
    assert payload["client_id"] == "sid-77"
    assert "session_id" not in payload["events"][0]["params"]


# ---------- ошибки сети: ретраи и дроп ----------

async def test_retries_then_drops_on_exception(monkeypatch, caplog):
    _enable(monkeypatch)
    ga4.start()
    monkeypatch.setattr(ga4, "_RETRY_DELAYS_SEC", (0.0, 0.0))  # без sleep
    attempts = []

    async def exploding_post(url, payload):
        attempts.append(url)
        raise RuntimeError("network down")

    monkeypatch.setattr(ga4, "_post_json", exploding_post)
    ga4.enqueue({"name": "search_done", "props": {}, "uid": "u1",
                 "is_bot": False})
    with caplog.at_level(logging.WARNING, logger="web.ga4"):
        await ga4.flush_pending()      # не бросает наружу
    assert len(attempts) == 3          # 3 попытки с бэкофом
    assert any("dropped" in r.message for r in caplog.records)
    assert ga4._queue.empty()          # после дропа — навсегда


async def test_retries_on_non_2xx(monkeypatch):
    _enable(monkeypatch)
    ga4.start()
    monkeypatch.setattr(ga4, "_RETRY_DELAYS_SEC", (0.0, 0.0))
    attempts = []

    async def refused_post(url, payload):
        attempts.append(url)
        return False                   # не-2xx/сбой без исключения

    monkeypatch.setattr(ga4, "_post_json", refused_post)
    ga4.enqueue({"name": "verdict_hit", "props": {}, "uid": "u1",
                 "is_bot": False})
    await ga4.flush_pending()
    assert len(attempts) == 3


async def test_success_after_one_retry(monkeypatch):
    _enable(monkeypatch)
    ga4.start()
    monkeypatch.setattr(ga4, "_RETRY_DELAYS_SEC", (0.0, 0.0))
    attempts = []

    async def flaky_post(url, payload):
        attempts.append(url)
        return len(attempts) >= 2      # первая попытка мимо

    monkeypatch.setattr(ga4, "_post_json", flaky_post)
    ga4.enqueue({"name": "svc_click", "props": {}, "uid": "u1",
                 "is_bot": False})
    await ga4.flush_pending()
    assert len(attempts) == 2


async def test_queue_overflow_silent_drop(monkeypatch):
    # очередь вручную (БЕЗ флушер-таска: 25+ событий разбудили бы его и он
    # ушёл бы в реальную сеть) — проверяем только дроп-политику enqueue
    _enable(monkeypatch)
    ga4.configure()
    ga4._queue = asyncio.Queue(maxsize=ga4._QUEUE_MAX)
    ga4._wake = asyncio.Event()
    for _ in range(ga4._QUEUE_MAX + 5):   # 505 при потолке 500
        ga4.enqueue({"name": "search_done", "props": {}, "uid": "u1",
                     "is_bot": False})
    assert ga4._queue.qsize() == ga4._QUEUE_MAX   # дроп тихий, без исключений


# ---------- подключение в web/app.py ----------

def _app_client(monkeypatch, **env):
    from web import app as web_app
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app())


def test_app_lifecycle_starts_and_stops_bridge(monkeypatch):
    _enable(monkeypatch)
    calls = []
    monkeypatch.setattr(ga4, "_post_json", _poster(calls))
    with _app_client(monkeypatch) as c:
        assert ga4._enabled and ga4._task is not None
        batch = {"events": [
            {"event": "page_view", "ts": 1762760400, "puid": "puid-9",
             "session_key": "sk-9", "session_start_ts": 1762760400,
             "props": {}},
            {"event": "session_start", "ts": 1762760400, "puid": "puid-9",
             "session_key": "sk-9", "session_start_ts": 1762760400,
             "props": {"ref_origin": "https://t.me"}},
            {"event": "verdict_hit", "ts": 1762760430, "puid": "puid-9",
             "session_key": "sk-9", "session_start_ts": 1762760400,
             "props": {}},
        ]}
        resp = c.post("/api/events", json=batch)
        assert resp.status_code == 200
        assert resp.json() == {"accepted": 3}
        # в GA4-очередь прошли только события подмножества
        assert ga4._queue.qsize() == 2
        names = []
        while not ga4._queue.empty():
            names.append(ga4._queue.get_nowait()["name"])
        assert names == ["session_start", "verdict_hit"]
    # выход из with = lifespan shutdown: мост остановлен и снова no-op
    assert ga4._task is None
    assert ga4._enabled is False
    ga4.enqueue({"name": "search_done", "props": {}, "uid": "u",
                 "is_bot": False})
    assert ga4._queue is None


def test_app_bridge_stays_off_without_keys(monkeypatch):
    with _app_client(monkeypatch) as c:
        assert c.get("/api/health").status_code == 200
        assert ga4._enabled is False and ga4._task is None
