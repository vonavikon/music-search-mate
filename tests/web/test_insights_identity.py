"""Человек и сессия в «Цифрах» с настоящими серверными близнецами, и ночная
разметка без освобождения по одному признаку «не отслеживать» (25.11.2026,
ревью п. 30 бэклога).

S3. Серверный близнец (search_done и др., web/app.py::_log_server_event)
пишет uid = кука msm_puid из запроса, нет её — sid. До 25.11 всегда писался
sid: посетитель с клиентскими событиями считался двумя людьми (puid и sid),
а его близнецы падали в отдельную сессию. Теперь посетитель с включённым
сбором (клиентские события + близнецы) — один человек и одна сессия, и
браузер с «не отслеживать» (близнецы + реакции без идентификаторов) — тоже.
Близнецы здесь пишет настоящий путь — HTTP-обработчики поиска, а не ручные
строки; фикстуры test_insights.py (близнец с uid и ключом клиента) — тот же
вид данных, каким он выглядит после склейки.

S4. Ночная разметка (web/insights.py::behavior_sweep) больше не освобождает
визит по одному флагу dnt. Профиль без событий поведения не оценивается —
это и есть режим «не отслеживать»; скрипт, который шлёт DNT и всё равно
постит машинные клики, помечается.

Без сети: сокеты закрыты фикстурой, движок замокан, аналитика в tmp."""
import json
import os
import socket
import sqlite3
import time
import uuid
from pathlib import Path

import aiosqlite
import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import analytics as web_analytics
from web import insights as web_insights

VID = "abc12345678"          # 11 символов [A-Za-z0-9_-]
_BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/605.1.15 (KHTML, like Gecko) "
               "Version/17.1 Safari/605.1.15")
UA = {"User-Agent": _BROWSER_UA}
DNT_HEADERS = [pytest.param({"DNT": "1"}, id="dnt"),
               pytest.param({"Sec-GPC": "1"}, id="gpc")]
SK_A, SK_B = "sk-tab-a", "sk-tab-b"

ENV = {
    "BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "", "LASTFM_API_KEY": "",
    "WEB_CLEANUP_INTERVAL_SEC": "0",
    "WEB_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000",
    "WEB_EVENTS_BATCHES_PER_HOUR": "100000",
    "WEB_EVENTS_IP_HOURLY": "100000",
    "WEB_EVENTS_SUBNET_HOURLY": "100000",
    "WEB_EVENTS_VERDICT_SESSION_HOURLY": "100000",
    "WEB_EVENTS_VERDICT_IP_HOURLY": "100000",
    "WEB_EVENTS_VERDICT_SUBNET_HOURLY": "100000",
}


# ---------- заготовки ----------

def _cand(vid=VID):
    return Candidate(vid, "Artist - Track", "Artist - Topic", 240, 1000, 0.9,
                     source="youtube")


def _out(vid=VID, intent="this_track"):
    return SearchOut(intent=intent, signals={}, queries=["q"], assoc=[],
                     candidates=[_cand(vid)], best_index=0, confidence="high")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Правило после 24.11.2026: в этом модуле ни одного настоящего сокета —
    любая попытка соединиться или разрешить имя роняет тест, а не уходит в сеть."""
    def _refuse(*args, **kwargs):
        raise OSError("network is disabled in tests/web/test_insights_identity.py")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)


@pytest.fixture
def engine(monkeypatch):
    state = {"out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          on_progress=None, metadata_svc=None, trace=None):
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def make_client(monkeypatch, engine):
    """Приложение с запущенным жизненным циклом; sid=False — без готовой куки
    msm_sid, обе куки выдаёт сам сайт (по ним и проверяем близнецов)."""
    made = []

    def _make(sid=True):
        # правило 25.11.2026: приложение не собираем, пока движок не подменён
        assert web_pipeline.search_candidates.__name__ == "fake_search", (
            "движок поиска не подменён — приложение не собираем")
        for key, value in ENV.items():
            monkeypatch.setenv(key, value)
        c = TestClient(web_app.create_app())
        c.__enter__()
        if sid:
            c.cookies.set("msm_sid", uuid.uuid4().hex)
        made.append(c)
        return c

    yield _make
    for c in reversed(made):
        c.__exit__(None, None, None)


def _db_path() -> Path:
    return Path(os.environ["WEB_DATA_DIR"]) / "web-events.db"


def _rows(query: str, params=()) -> list:
    """Чтение web-events.db вторым соединением (WAL: коммиты приложения видны)."""
    con = sqlite3.connect(_db_path())
    try:
        return con.execute(query, params).fetchall()
    finally:
        con.close()


def _db() -> web_analytics.WebEventsDB:
    """Второе подключение к той же базе в петле теста: так же читают цифры
    тесты test_insights.py."""
    return web_analytics.WebEventsDB(_db_path(), salt="s")


def _q() -> str:
    """Уникальный запрос: кеш поиска живёт в файле и переживает тесты."""
    return "song " + uuid.uuid4().hex[:10]


def _search(c, q=None, headers=None) -> dict:
    r = c.get("/api/search", params={"q": q or _q()}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _item(kind: str, **props) -> dict:
    """Конверт msmTrackEssential при «не отслеживать»: без идентификаторов."""
    return {"event": kind, "ts": int(time.time() * 1000), "props": props}


def _full(kind: str, uid: str, skey: str, **props) -> dict:
    """Конверт msmTrack от вкладки skey посетителя uid."""
    return {"event": kind, "ts": int(time.time() * 1000), "puid": uid,
            "session_key": skey, "session_start_ts": int(time.time()),
            "event_uid": uuid.uuid4().hex, "props": props}


def _client_row(ts: float, sid: str, event: str, uid: str, skey: str, props=None) -> tuple:
    """Клиентская строка вкладки skey в момент ts (для событий вне HTTP-пути)."""
    return (ts, sid, "h", event, json.dumps(props or {}), uid, skey, None, None,
            None, "client", 0, None, ts)


def _steps(data: dict) -> dict:
    return {s["step"]: s["n"] for s in data["funnel_7d"]["steps"]}


# ---------- S3: один человек, одна сессия ----------

async def test_tracked_visitor_is_one_person_and_one_session(make_client):
    """Посетитель с включённым сбором: живой поиск (запрос без кук — близнец
    с uid=sid), кеш-хит (запрос уже с кукой посетителя — близнец с uid=puid) и
    клиентский батч его вкладки. В «Цифрах» это один человек и одна сессия,
    поиск и «То» считаются в его же сессии."""
    c = make_client(sid=False)
    q = _q()
    _search(c, q=q)
    puid, sid = c.cookies.get("msm_puid"), c.cookies.get("msm_sid")
    assert puid and sid and puid != sid
    hit = _search(c, q=q)
    assert hit.get("cache") is True
    # настоящий путь: что записал _log_server_event для каждого из запросов
    assert _rows("SELECT uid, session_key, src FROM web_events ORDER BY id") == [
        (sid, None, "server"), (puid, None, "server")]

    r = c.post("/api/events", json=[
        _full("session_start", puid, SK_A, entry="organic"),
        _full("page_view", puid, SK_A, vw=1280, vh=800),
        _full("search_start", puid, SK_A, q_len=5),
        _full("search_done", puid, SK_A, status="ok"),
        _full("verdict_hit", puid, SK_A, search_id=hit["search_id"], video_id=VID),
    ])
    assert r.json() == {"accepted": 5}

    db = _db()
    try:
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"] == {"dau_today": 1, "dau_yesterday": 0, "dau_avg7": 0.1,
                             "wau": 1, "mau": 1, "new_7d": 1, "returning_7d": 0}
    assert data["sessions"]["count_24h"] == 1
    assert _steps(data) == {"visits": 1, "searched": 1, "hit": 1, "shared": 0}
    assert data["funnel_7d"]["by_entry"] == [
        {"entry": "organic", "sessions": 1, "hit_rate": 100.0}]
    assert len(data["retention"]) == 1 and data["retention"][0]["size"] == 1


async def test_new_visitor_with_one_search_and_one_event_is_one_person(make_client):
    """Новый посетитель: первый же запрос — поиск (кук ещё нет, близнец пишет
    uid=sid), за ним одно клиентское событие с уже выданной кукой. Строк с
    uid=sid и с кукой поровну — человек всё равно один: настоящая кука
    посетителя важнее фолбэка, а не «у кого больше строк»."""
    c = make_client(sid=False)
    _search(c)
    puid, sid = c.cookies.get("msm_puid"), c.cookies.get("msm_sid")
    assert puid and puid != sid
    r = c.post("/api/events", json=[_full("search_start", puid, SK_A, q_len=5)])
    assert r.json() == {"accepted": 1}
    assert _rows("SELECT uid, src FROM web_events ORDER BY id") == [
        (sid, "server"), (puid, "client")]

    db = _db()
    try:
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"]["wau"] == 1 and data["users"]["new_7d"] == 1
    assert data["sessions"]["count_24h"] == 1


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
async def test_do_not_track_visitor_is_one_person_and_one_session(make_client, dnt_header):
    """Браузер с «не отслеживать»: куки посетителя нет, близнецы пишутся с
    uid=sid, реакции приходят без идентификаторов. Один человек, одна сессия,
    поиск и «То» — в ней же."""
    headers = {**UA, **dnt_header}
    c = make_client(sid=False)
    q = _q()
    live = _search(c, q=q, headers=headers)
    hit = _search(c, q=q, headers=headers)
    assert hit.get("cache") is True and "msm_puid" not in c.cookies
    sid = c.cookies.get("msm_sid")
    r = c.post("/api/events", json=[
        _item("verdict_miss", search_id=live["search_id"], video_id=VID),
        _item("verdict_hit", search_id=hit["search_id"], video_id=VID),
    ], headers=headers)
    assert r.json() == {"accepted": 2}
    assert _rows("SELECT uid, session_key, src FROM web_events ORDER BY id") == [
        (sid, None, "server"), (sid, None, "server"),
        (None, None, "client"), (None, None, "client")]

    db = _db()
    try:
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"]["wau"] == 1 and data["users"]["dau_today"] == 1
    assert data["sessions"]["count_24h"] == 1
    assert _steps(data) == {"visits": 1, "searched": 1, "hit": 1, "shared": 0}


async def test_do_not_track_visitor_with_earlier_cookie_is_one_person(make_client):
    """Кука посетителя осталась от визита до включения «не отслеживать»:
    близнец помнит её (uid=puid), реакция хранится без идентификаторов — и это
    по-прежнему один человек и одна сессия, а не два человека."""
    c = make_client(sid=False)
    c.get("/", headers=UA)                       # обе куки, сигнала ещё не было
    puid, sid = c.cookies.get("msm_puid"), c.cookies.get("msm_sid")
    headers = {**UA, "DNT": "1"}
    res = _search(c, headers=headers)
    r = c.post("/api/events", json=[
        _item("verdict_hit", search_id=res["search_id"], video_id=VID)], headers=headers)
    assert r.json() == {"accepted": 1}
    assert _rows("SELECT uid, session_key, src FROM web_events ORDER BY id") == [
        (puid, None, "server"), (None, None, "client")]

    db = _db()
    try:
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"] == {"dau_today": 1, "dau_yesterday": 0, "dau_avg7": 0.1,
                             "wau": 1, "mau": 1, "new_7d": 1, "returning_7d": 0}
    assert data["sessions"]["count_24h"] == 1
    assert _steps(data) == {"visits": 1, "searched": 1, "hit": 1, "shared": 0}


async def test_twins_follow_the_tab_that_made_the_request(make_client):
    """Две вкладки одного посетителя (два session_key) — две сессии, один
    человек; каждый близнец относится к событиям своей вкладки: запрос делает
    та вкладка, которая шлёт события вокруг него. События вставлены не по
    времени (батчи вкладок приходят независимо): более поздние — раньше."""
    c = make_client(sid=False)
    _search(c)
    time.sleep(0.3)
    _search(c)
    (t_a,), (t_b,) = _rows("SELECT ts FROM web_events WHERE src='server' ORDER BY id")
    assert t_b - t_a >= 0.2
    puid, sid = c.cookies.get("msm_puid"), c.cookies.get("msm_sid")
    db = _db()
    try:
        await db.insert_events([
            _client_row(t_b + 5, sid, "session_start", puid, SK_B, {"entry": "history"}),
            _client_row(t_b + 4, sid, "search_start", puid, SK_B, {"q_len": 5}),
            _client_row(t_a - 4, sid, "search_start", puid, SK_A, {"q_len": 5}),
            _client_row(t_a - 5, sid, "session_start", puid, SK_A, {"entry": "organic"}),
        ])
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"]["wau"] == 1
    assert data["sessions"]["count_24h"] == 2
    assert _steps(data) == {"visits": 2, "searched": 2, "hit": 0, "shared": 0}
    # и каждая вкладка — со своим входом: близнец не перепутал сессии
    assert data["funnel_7d"]["by_entry"] == [
        {"entry": "history", "sessions": 1, "hit_rate": 0.0},
        {"entry": "organic", "sessions": 1, "hit_rate": 0.0}]


@pytest.mark.parametrize("inside", [pytest.param(True, id="inside-window"),
                                    pytest.param(False, id="outside-window")])
async def test_twin_joins_a_client_session_only_within_the_link_window(make_client, inside):
    """Близнец без клиентских событий рядом (события вкладки были задолго до
    него) — своя сессия по sid; в пределах окна склейки — сессия той вкладки.
    Человек в обоих случаях один."""
    c = make_client(sid=False)
    _search(c)
    (t_twin,), = _rows("SELECT ts FROM web_events WHERE src='server'")
    puid, sid = c.cookies.get("msm_puid"), c.cookies.get("msm_sid")
    window = web_analytics.SESSION_LINK_SEC
    offset = window - 60 if inside else window + 60
    db = _db()
    try:
        await db.insert_events([_client_row(t_twin - offset, sid, "page_view", puid, SK_A)])
        data = await web_analytics.insights_data(db)
    finally:
        await db.aclose()
    assert data["users"]["wau"] == 1
    assert data["sessions"]["count_24h"] == (1 if inside else 2)


async def test_identity_links_by_time_not_by_row_order(tmp_path):
    """load() сортирует метки визита сам: строки приходят не по времени (батчи
    вкладок независимы), и не всякий план запроса отдаст их по индексу ts —
    без сортировки бинарный поиск берёт не ближайшее, а то, что легло рядом.
    Сырая таблица без индексов: строки возвращаются в порядке вставки."""
    conn = await aiosqlite.connect(tmp_path / "raw.db")
    try:
        await conn.execute("CREATE TABLE web_events (ts REAL, session_id TEXT, uid TEXT, "
                           "session_key TEXT, src TEXT, is_bot INTEGER)")
        now = time.time()
        await conn.executemany(
            "INSERT INTO web_events VALUES (?,?,?,?,?,0)", [
                (now + 1, "s", "p", "sk-near", "client"),      # ближайшая — вставлена первой
                (now - 100, "s", "p", "sk-far-before", "client"),
                (now + 100, "s", "p", "sk-far-after", "client"),
            ])
        await conn.commit()
        ident = web_analytics._Identity()
        await ident.load(conn, 0)
    finally:
        await conn.close()
    assert ident.session("s", None, now) == ("key", "sk-near")
    assert ident.session("s", "sk-own", now) == ("key", "sk-own")   # свой ключ важнее


# ---------- S4: ночная разметка ----------

async def test_sweep_marks_visit_that_sends_dnt_and_machine_clicks(make_client):
    """Скрипт с браузерным UA шлёт машинные клики и просит «не отслеживать»
    (флаг dnt липкий — хватит одного запроса с заголовком). Раньше один флаг
    освобождал визит целиком; теперь помечается «behavior:intervals» — и визит,
    и все его события."""
    c = make_client(sid=False)
    c.get("/", headers=UA)
    puid = c.cookies.get("msm_puid")
    now_ms = int(time.time() * 1000)
    clicks = [{"event": "click", "ts": now_ms + i * 10, "puid": puid,
               "session_key": SK_A, "props": {"x": 0.1, "y": 0.1}} for i in range(20)]
    r = c.post("/api/events", json=clicks, headers=UA)      # без заголовка: хранится
    assert r.json() == {"accepted": 20}
    _search(c, headers={**UA, "DNT": "1"})                   # визит просит «не отслеживать»
    assert _rows("SELECT dnt FROM web_visits") == [(1,)]

    db = _db()
    try:
        assert await web_insights.behavior_sweep(db) == 1
    finally:
        await db.aclose()
    assert _rows("SELECT is_bot, bot_reason, dnt FROM web_visits") == [
        (1, "behavior:intervals", 1)]
    assert set(_rows("SELECT DISTINCT is_bot, bot_reason FROM web_events")) == {
        (1, "behavior:intervals")}


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
async def test_sweep_keeps_do_not_track_visit_with_twins_and_verdicts(make_client, dnt_header):
    """Настоящий браузер с «не отслеживать»: у визита есть близнецы и реакции,
    событий поведения нет — пометки нет. Реакции — не поведение: восемь «То»
    через миллисекунду друг за другом не считаются машинным профилем."""
    headers = {**UA, **dnt_header}
    c = make_client(sid=False)
    _search(c, headers=headers)
    hit = _search(c, headers=headers)
    now_ms = int(time.time() * 1000)
    verdicts = [{"event": "verdict_hit", "ts": now_ms + i, "props": {
        "search_id": hit["search_id"], "video_id": f"v{i:010d}"}} for i in range(8)]   # 11 символов
    r = c.post("/api/events", json=verdicts, headers=headers)
    assert r.json() == {"accepted": 8}
    assert _rows("SELECT src, COUNT(*) FROM web_events GROUP BY src ORDER BY src") == [
        ("client", 8), ("server", 2)]
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(8,)]

    db = _db()
    try:
        assert await web_insights.behavior_sweep(db) == 0
    finally:
        await db.aclose()
    assert _rows("SELECT is_bot, bot_reason, dnt FROM web_visits") == [(0, None, 1)]


async def test_sweep_still_marks_script_without_client_events(make_client):
    """Без «не отслеживать» визит из одних серверных событий — по-прежнему
    скрипт: правило «нет клиентских событий» никуда не делось."""
    c = make_client()
    _search(c, headers=UA)
    db = _db()
    try:
        assert await web_insights.behavior_sweep(db) == 1
    finally:
        await db.aclose()
    assert _rows("SELECT is_bot, bot_reason, dnt FROM web_visits") == [
        (1, "behavior:no_events", 0)]
