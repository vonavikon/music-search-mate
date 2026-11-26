"""«То / Не то» от браузера с «не отслеживать» (решение владельца, п. 30 бэклога).

Фронт уважает Sec-GPC/DNT: аналитика поведения выключена целиком (msmTrack
молчит). Реакция — часть работы поиска, поэтому уходит всегда: в app.js её
шлёт msmTrackEssential — сразу, одна на запрос и в обход общего буфера (у
буфера свой лимит батчей, реакция не должна пропадать, когда его съели
события поведения). При включённом сборе конверт несёт идентификаторы
посетителя (puid, session_key, session_start_ts, event_uid), при «не
отслеживать» — ни одного. Сервер принимает её как у всех: строка
web_feedback, оценка в Langfuse, сброс кеша по «Не то».

Правила сервера (25.11.2026, ревью п. 30):
S1. Запрос с Sec-GPC/DNT: событие поведения не хранится и не уходит в GA4 —
    что бы ни прислал фронт (страница не всегда видит сигнал браузера);
    реакция хранится, но puid / session_key / session_start_ts / event_uid
    у неё стираются. Связка с поиском и сброс кеша — как у всех.
S2. Батч из одних реакций считается отдельными счётчиками
    (WEB_EVENTS_VERDICT_*_HOURLY), прочие — общими, как раньше. Тело больше
    64 КБ — 413 до разбора. Отказ батчу из реакций — одно WARNING с
    уровнем и именем реакции.
S5. Браузеру с Sec-GPC/DNT не выдаётся кука посетителя msm_puid; msm_sid
    выдаётся (лимиты, связка реакции с поиском).
S3 и S4 (идентичность в «Цифрах», ночная разметка) — test_insights_identity.py.

Уровни проверки (без сети — сокеты закрыты фикстурой, движок замокан,
аналитика в tmp):
1. статика app.js: контракт msmTrackEssential, ровно две реакции, гейт
   GPC/DNT, других отправителей нет;
2. сервер: S1 — хранение и связка, S2 — счётчики и 413, S5 — куки;
3. GA4-мост: из запроса DNT-браузера не попадает ни одно имя.
"""
import asyncio
import json
import logging
import os
import re
import socket
import sqlite3
import time
import types
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import analytics as web_analytics
from web import ga4 as web_ga4
from web import sessions as web_sessions

VID = "abc12345678"          # 11 символов [A-Za-z0-9_-]
_BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/605.1.15 (KHTML, like Gecko) "
               "Version/17.1 Safari/605.1.15")
PUID = "b" * 32
SRC = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"

# оба сигнала, которые читает msmDntOff во фронте и _dnt_off на сервере
DNT_HEADERS = [pytest.param({"DNT": "1"}, id="dnt"),
               pytest.param({"Sec-GPC": "1"}, id="gpc")]

# что путь без отслеживания не имеет права читать: кука посетителя, ключи
# сессии в sessionStorage и сами поля конверта
IDENTIFIER_SOURCES = (
    "msmCookiePuid", "document.cookie", "sessionStorage", "sesStore",
    "MSM_SK_KEY", "MSM_ST_KEY", "msm_sk", "msm_st", "msmKey", "msmStartTs",
    "msmUuid", "puid", "session_key", "session_start_ts", "event_uid",
)

FEEDBACK_COLS = "search_id, session_id, video_id, verdict, intent, chain_pos, lang"
TRACE_COL = ", trace_id"

# потолок тела /api/events (S2): байт больше — 413
MAX_BODY = 65536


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
        raise OSError("network is disabled in tests/web/test_feedback_dnt.py")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)


@pytest.fixture
def engine(monkeypatch):
    state = {"calls": 0, "out": _out()}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"] += 1
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


# всё щедро: тесты лимитов включают свой уровень (None в make_client —
# снять переменную, то есть значение по умолчанию)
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

# значения по умолчанию (S2): общий счётчик и счётчик реакций
GENERAL_LIMITS = {"WEB_EVENTS_BATCHES_PER_HOUR": None, "WEB_EVENTS_IP_HOURLY": None,
                  "WEB_EVENTS_SUBNET_HOURLY": None}
VERDICT_LIMITS = {"WEB_EVENTS_VERDICT_SESSION_HOURLY": None,
                  "WEB_EVENTS_VERDICT_IP_HOURLY": None,
                  "WEB_EVENTS_VERDICT_SUBNET_HOURLY": None}

GA4_KEYS = ("WEB_GA4_MEASUREMENT_ID", "WEB_GA4_API_SECRET", "WEB_GA4_ENABLED")


@pytest.fixture(autouse=True)
def _ga4_clean(monkeypatch):
    """Мост выключен без ключей (синглтон модуля не течёт между тестами);
    после теста глобалы моста обнулены, даже если их менял сам тест."""
    for key in GA4_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield
    web_ga4._enabled = False
    web_ga4._measurement_id = ""
    web_ga4._api_secret = ""
    web_ga4._task = None
    web_ga4._queue = None
    web_ga4._wake = None


@pytest.fixture
def make_client(monkeypatch, engine):
    """Приложение с запущенным жизненным циклом (хранилища живут в app.state).

    _make(env=..., sid=True, client_addr=None): env — переопределения поверх
    ENV (None — снять переменную, то есть значение по умолчанию); sid=False —
    без готовой куки msm_sid, её выдаёт сам сайт (для тестов кук);
    client_addr — прямой адрес клиента (127.0.0.1 — доверенный прокси, тогда
    читается X-Forwarded-For). Несколько клиентов в одном тесте — несколько
    посетителей одной базы."""
    made = []

    def _make(env=None, sid=True, client_addr=None):
        # правило 25.11.2026: приложение не собираем, пока движок не подменён
        assert web_pipeline.search_candidates.__name__ == "fake_search", (
            "движок поиска не подменён — приложение не собираем")
        for key, value in ENV.items():
            monkeypatch.setenv(key, value)
        for key, value in (env or {}).items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, str(value))
        c = TestClient(web_app.create_app(),
                       **({"client": client_addr} if client_addr else {}))
        c.__enter__()
        if sid:
            c.cookies.set("msm_sid", uuid.uuid4().hex)
        made.append(c)
        return c

    yield _make
    for c in reversed(made):
        c.__exit__(None, None, None)


@pytest.fixture
def seen_metrics(monkeypatch):
    seen = {"feedback": [], "invalidated": []}
    monkeypatch.setattr(web_app.metrics, "observe_feedback",
                        lambda v, i: seen["feedback"].append((v, i)))
    monkeypatch.setattr(web_app.metrics, "observe_cache_invalidation",
                        lambda cache, reason: seen["invalidated"].append((cache, reason)))
    return seen


@pytest.fixture
def scores(monkeypatch):
    """Подмена оценки Langfuse с детерминированным ожиданием.

    Обработчик сдаёт оценку в пул потоков (run_in_executor) и отвечает, не
    дожидаясь её. Счётчик сдач оборачивает run_in_executor: после ответа
    число сдач уже известно, и wait() ждёт только, пока выполнится каждая —
    без фиксированной паузы и без окна, в котором «хвост» мог бы опоздать."""
    box = types.SimpleNamespace(calls=[], submitted=[])

    def fake_score(*args):
        box.calls.append(args)

    monkeypatch.setattr(web_app, "score_feedback", fake_score)

    real = asyncio.BaseEventLoop.run_in_executor

    def counting(self, executor, func, /, *args, **kwargs):
        if func is fake_score:
            box.submitted.append(args)
        return real(self, executor, func, *args, **kwargs)

    monkeypatch.setattr(asyncio.BaseEventLoop, "run_in_executor", counting)

    def wait(timeout=5.0):
        deadline = time.time() + timeout
        while len(box.calls) < len(box.submitted) and time.time() < deadline:
            time.sleep(0.01)
        return list(box.calls), len(box.submitted)

    box.wait = wait
    return box


def _q() -> str:
    """Уникальный запрос: кеш поиска живёт в файле и переживает тесты."""
    return "song " + uuid.uuid4().hex[:10]


def _db_path() -> Path:
    return Path(os.environ["WEB_DATA_DIR"]) / "web-events.db"


def _rows(query: str, params=()) -> list:
    """Чтение web-events.db вторым соединением (WAL: коммиты приложения видны)."""
    con = sqlite3.connect(_db_path())
    try:
        return con.execute(query, params).fetchall()
    finally:
        con.close()


async def _count(table: str) -> int:
    """Число строк таблицы аналитики. Хранилище открывается лениво: если ни одно
    событие не записалось, файла с таблицами ещё нет — тогда поднимаем пустую
    схему своим подключением в петле теста (как делают тесты test_insights.py)."""
    db = web_analytics.WebEventsDB(_db_path(), salt="s")
    try:
        async with (await db._db()).execute(f"SELECT COUNT(*) FROM {table}") as cur:
            return (await cur.fetchone())[0]
    finally:
        await db.aclose()


def _search(c, q=None, headers=None, **params) -> dict:
    r = c.get("/api/search", params={"q": q or _q(), **params}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _item(kind: str, **props) -> dict:
    """Ровно то, что шлёт msmTrackEssential при «не отслеживать» (app.js):
    без puid / session_key / session_start_ts / event_uid."""
    return {"event": kind, "ts": int(time.time() * 1000), "props": props}


def _full_item(kind: str, **props) -> dict:
    """То же событие от обычного браузера: полный конверт msmTrack."""
    return {"event": kind, "ts": int(time.time() * 1000), "puid": PUID,
            "session_key": "sk-1", "session_start_ts": 1760000000,
            "event_uid": "e-1", "props": props}


def _envelope(kind: str, **props) -> list:
    """Батч из одного события — так уходит реакция."""
    return [_item(kind, **props)]


def _full(kind: str, **props) -> list:
    return [_full_item(kind, **props)]


def _post(c, body, headers=None):
    return c.post("/api/events", json=body, headers=headers)


CLICK = [{"event": "click", "props": {}}]                      # общий батч
VERDICT = [{"event": "verdict_hit", "props": {"video_id": VID}}]  # только реакция


def _body_of_size(total: int) -> bytes:
    """Валидный JSON-батч ровно total байт: восемь кликов, вес в props.pad
    (у каждого события props меньше потолка 8192 — событие хранится)."""
    n = 8
    base = json.dumps([{"event": "click", "props": {"pad": ""}} for _ in range(n)])
    each, extra = divmod(total - len(base), n)
    pads = [each] * n
    pads[0] += extra
    return json.dumps([{"event": "click", "props": {"pad": "a" * p}} for p in pads]).encode()


def _warnings(caplog) -> list:
    return [r.getMessage() for r in caplog.records
            if r.name == "web.app" and r.levelno == logging.WARNING]


# ---------- 1. статика app.js ----------

def _src() -> str:
    return SRC.read_text(encoding="utf-8")


def _fn_src(head: str) -> str:
    """Стрелка от строки объявления до следующего объявления того же уровня,
    без блок-комментариев."""
    src = _src()
    start = src.index(head)
    end = src.index("\n  const ", start + len(head))
    return re.sub(r"/\*.*?\*/", "", src[start:end], flags=re.S)


def _body(fn: str) -> str:
    """Код стрелки сразу после «=> {»."""
    return fn.split("=> {", 1)[1].strip()


# четыре поля, которые msmTrackEssential ставит только при включённом сборе
IDENTIFIER_LINES = {
    "puid": "item.puid = msmCookiePuid();",
    "session_key": "item.session_key = msmKey;",
    "session_start_ts": "item.session_start_ts = msmStartTs;",
    "event_uid": "item.event_uid = msmUuid();",
}


def test_essential_sender_declared_next_to_batcher():
    """msmTrackEssential объявлен: после msmTrack, до msmSend — в одном блоке
    отправки аналитики."""
    src = _src()
    assert "const msmTrackEssential = (event, props)" in src
    track = src.index("const msmTrack = (event, props)")
    essential = src.index("const msmTrackEssential = (event, props)")
    send = src.index("const msmSend = (batch)")
    assert track < essential < send


def test_only_two_verdict_calls_use_essential_sender():
    """На msmTrackEssential переведены ровно две реакции — «То» и «Не то»;
    через прежний msmTrack они не уходят, прочие события не переведены."""
    src = _src()
    assert src.count("msmTrackEssential('verdict_hit'") == 1
    assert src.count("msmTrackEssential('verdict_miss'") == 1
    assert "msmTrack('verdict_" not in src
    assert len(re.findall(r"msmTrackEssential\(", src)) == 2


def test_essential_always_one_request_identifiers_only_when_tracked():
    """Контракт msmTrackEssential: каждый вызов — сразу один POST с keepalive
    и массивом ровно из одного события {event, ts, props}, в обход буфера.
    Идентификаторы посетителя (puid, session_key, session_start_ts, event_uid)
    дополняются только при включённом сборе; при «не отслеживать» путь их не
    читает. Ни повторов, ни таймеров, ни исключений наружу."""
    fn = _fn_src("const msmTrackEssential = (event, props)")
    body = _body(fn)
    gate = re.search(r"if \(msmOn\) \{\n(.*?)\n {6}\}\n", body, flags=re.S)
    assert gate, "нет блока «if (msmOn) { ... }»"
    inside, outside = gate.group(1), body[:gate.start()] + body[gate.end():]

    assert "const item = { event: event, ts: Date.now(), props: props || {} };" in outside
    for name, line in IDENTIFIER_LINES.items():
        assert inside.count(line) == 1, name      # при сборе — ставятся...
        assert line not in outside                # ...и только при сборе
    # вне блока ни одного источника идентификаторов и ни одной записи в item
    leaked = [name for name in IDENTIFIER_SOURCES if name in outside]
    assert leaked == [], "путь без отслеживания читает: %s" % ", ".join(leaked)
    assert not re.search(r"\bitem\.\w+\s*=", outside)

    assert body.count("fetch(MSM_EVENT_URL, {") == 1     # один запрос на вызов
    fetch_at = outside.index("fetch(MSM_EVENT_URL, {")   # и он — вне блока
    tail = outside[fetch_at:]
    assert "method: 'POST'" in tail
    assert "keepalive: true" in tail
    assert "headers: { 'Content-Type': 'application/json' }" in tail
    assert "body: JSON.stringify([item])," in tail       # одно событие на запрос
    assert ").catch(" in tail   # отказ сети/не-2xx не даёт необработанного promise
    # (строку о неудачном запросе печатает сам браузер — это не ошибка страницы)
    # никаких других ветвлений по сбору: запрос уходит при любом msmOn
    assert "msmOn" not in outside and "return" not in outside

    for token in ("msmBuf", "msmSend", "msmFlush", "msmFlushLeave",
                  "sendBeacon", "setTimeout", "setInterval", "msmTrack("):
        assert token not in body, token
    assert body.startswith("try {")
    assert body.endswith("} catch (e) {  }\n  };")


def test_tracking_off_gate_untouched_and_no_other_sender():
    """Гейт GPC/DNT на месте и один на всю страницу; msmTrack при выключенном
    сборе молчит. У /api/events три отправителя: msmTrackEssential и батч
    msmSend (ровно два вызова, оба за гейтом) с запасным sendBeacon в
    msmFlushLeave. Адрес эндпоинта — ровно одним литералом, в константе
    MSM_EVENT_URL: отправитель с литералом '/api/events' мимо счёта не пройдёт."""
    src = _src()
    assert "globalPrivacyControl" in src and "doNotTrack" in src
    assert "let msmOn = !msmDntOff();" in src
    assert len(re.findall(r"\bmsmOn\s*=[^=]", src)) == 1
    assert _body(_fn_src("const msmTrack = (event, props)")).startswith(
        "if (!msmOn) return;")

    assert len(re.findall(r"\bmsmSend\(", src)) == 2      # ровно два вызова
    for name in ("msmFlush", "msmFlushLeave"):
        assert _body(_fn_src("const %s = " % name)).startswith("if (!msmOn"), name
    assert len(re.findall(r"fetch\(MSM_EVENT_URL,", src)) == 2
    assert len(re.findall(r"sendBeacon\(MSM_EVENT_URL,", src)) == 1
    assert src.count("/api/events") == 1
    assert "const MSM_EVENT_URL = '/api/events';" in src


# ---------- 2. сервер: реакция от DNT-браузера ----------

def _miss_flow(make_client, headers, envelope):
    """Отдельный посетитель: живой поиск, затем «Не то» на его результат.
    Возвращает то, что записалось, — поиску и посетителю этого прогона."""
    c = make_client()
    res = _search(c, q=_q(), headers=headers)
    r = _post(c, envelope("verdict_miss", search_id=res["search_id"],
                          video_id=VID, intent="this_track", chain_pos=0),
              headers=headers)
    assert r.status_code == 200 and r.json() == {"accepted": 1}
    return {
        "sid": c.cookies.get("msm_sid"),
        "search_id": res["search_id"],
        "feedback": _rows("SELECT " + FEEDBACK_COLS + TRACE_COL + " FROM web_feedback "
                          "WHERE search_id=?", (res["search_id"],)),
        "event": _rows("SELECT event, src, search_id, props FROM web_events "
                       "WHERE event='verdict_miss' AND search_id=?",
                       (res["search_id"],)),
    }


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_dnt_verdict_recorded_like_normal_browser(monkeypatch, engine, dnt_header, make_client):
    """Тот же путь (поиск + «Не то») от обычного браузера и от браузера с
    «не отслеживать»: строка web_feedback совпадает во всех полях, кроме
    самих поиска и сессии; трейс живого поиска записан в обоих случаях."""
    headers = {"User-Agent": _BROWSER_UA, **dnt_header}
    normal = _miss_flow(make_client, {"User-Agent": _BROWSER_UA}, _full)
    dnt = _miss_flow(make_client, headers, _envelope)

    for flow in (normal, dnt):
        assert len(flow["feedback"]) == 1
        search_id, sid, vid, verdict, intent, chain, lang, trace = flow["feedback"][0]
        assert search_id == flow["search_id"] and sid == flow["sid"]
        assert (vid, verdict, intent, chain, lang) == (VID, "miss", "this_track", 0, "ru")
        assert isinstance(trace, str) and len(trace) == 32   # трейс живого поиска
    assert dnt["feedback"][0][2:7] == normal["feedback"][0][2:7]

    # само событие: клиентское, с номером поиска в колонке и теми же props
    for flow in (normal, dnt):
        assert len(flow["event"]) == 1
        event, src, search_id, props_json = flow["event"][0]
        assert (event, src, search_id) == ("verdict_miss", "client", flow["search_id"])
        assert '"video_id": "abc12345678"' in props_json
    # идентификаторы в колонках — ровно те, что прислал фронт
    sql = ("SELECT uid, session_key, session_start_ts, event_uid FROM web_events "
           "WHERE event='verdict_miss' AND search_id=?")
    assert _rows(sql, (dnt["search_id"],)) == [(None, None, None, None)]
    assert _rows(sql, (normal["search_id"],)) == [(PUID, "sk-1", 1760000000, "e-1")]


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_dnt_miss_removes_cached_answer(monkeypatch, engine, seen_metrics, dnt_header, make_client):
    """«Не то» от DNT-браузера на ответ из кеша: реакция записана, запись кеша
    удалена, следующий такой же поиск снова идёт через движок."""
    headers = {"User-Agent": _BROWSER_UA, **dnt_header}
    c = make_client()
    q = _q()
    first = _search(c, q=q, headers=headers)
    hit = _search(c, q=q, headers=headers)
    assert hit.get("cache") is True and hit["search_id"] != first["search_id"]

    r = _post(c, _envelope("verdict_miss", search_id=hit["search_id"],
                           video_id=VID, intent="this_track", chain_pos=0),
              headers=headers)
    assert r.status_code == 200 and r.json() == {"accepted": 1}

    assert _rows("SELECT " + FEEDBACK_COLS + TRACE_COL + " FROM web_feedback") == [
        (hit["search_id"], c.cookies.get("msm_sid"), VID, "miss", "this_track", 0, "ru", None)]
    assert seen_metrics["feedback"] == [("miss", "this_track")]
    assert seen_metrics["invalidated"] == [("search", "feedback")]
    after = _search(c, q=q, headers=headers)
    assert after.get("cache") is not True and engine["calls"] == 2


def test_dnt_verdict_scored_in_langfuse(monkeypatch, engine, scores, make_client):
    """Оценка на трейсе поиска ставится и без идентификаторов: ровно один
    вызов, с местом трека и его номером; вторая попытка не сдаётся."""
    c = make_client()
    res = _search(c, headers={"DNT": "1"})
    r = _post(c, _envelope("verdict_hit", search_id=res["search_id"],
                           video_id=VID, intent="this_track", chain_pos=3),
              headers={"DNT": "1"})
    assert r.status_code == 200
    calls, submitted = scores.wait()
    assert submitted == 1 and len(calls) == 1
    trace_id, hit, rank, vid = calls[0]
    assert len(trace_id) == 32 and hit is True and rank == 3 and vid == VID


@pytest.mark.parametrize("variant", [
    pytest.param("absent", id="fields-absent"),   # фронт не шлёт полей вовсе
    pytest.param("empty", id="fields-empty"),     # те же поля пустыми значениями
])
def test_essential_envelope_without_identifiers_accepted(monkeypatch, engine, variant, make_client):
    """Конверт без puid / session_key / session_start_ts / event_uid (хоть
    без полей, хоть пустыми) принят: 200, реакция записана и связана, в колонках
    идентификаторов NULL. Без ts берётся серверное время."""
    c = make_client()
    res = _search(c, headers={"DNT": "1"})
    item = {"event": "verdict_hit", "props": {
        "search_id": res["search_id"], "video_id": VID, "intent": "this_track", "chain_pos": 0}}
    if variant == "empty":
        item.update(puid="", session_key="", session_start_ts=None, event_uid=None)
    r = _post(c, [item], headers={"DNT": "1"})
    assert r.status_code == 200 and r.json() == {"accepted": 1}
    assert _rows("SELECT verdict FROM web_feedback") == [("hit",)]
    fresh, *row = _rows("SELECT ABS(ts - strftime('%s', 'now')) < 60, event, src, "
                        "search_id, uid, session_key, session_start_ts, event_uid "
                        "FROM web_events WHERE event='verdict_hit'")[0]
    assert fresh == 1                            # без ts — серверное время
    assert tuple(row) == ("verdict_hit", "client", res["search_id"],
                          None, None, None, None)


def test_dnt_verdict_of_other_session_is_rejected(monkeypatch, engine, seen_metrics, make_client):
    """Без идентификаторов привязка держится только на куке сессии — и держится:
    реакция DNT-браузера за чужой поиск не записывается и кеш не трогает."""
    headers = {"DNT": "1"}
    c = make_client()
    q = _q()
    _search(c, q=q, headers=headers)
    hit = _search(c, q=q, headers=headers)
    assert hit.get("cache") is True

    c.cookies.set("msm_sid", uuid.uuid4().hex)   # другой посетитель
    r = _post(c, _envelope("verdict_miss", search_id=hit["search_id"], video_id=VID),
              headers=headers)
    assert r.status_code == 200 and r.json() == {"accepted": 1}
    assert _rows("SELECT COUNT(*) FROM web_feedback") == [(0,)]
    assert seen_metrics["feedback"] == [] and seen_metrics["invalidated"] == []
    assert _rows("SELECT search_id FROM web_events WHERE event='verdict_miss'") == [(None,)]
    assert _search(c, q=q, headers=headers).get("cache") is True


def test_dnt_visit_keeps_flag_after_verdict(monkeypatch, engine, make_client):
    """Визит DNT-браузера остаётся с dnt=1 и после его реакции: ночная разметка
    по-прежнему не считает такой визит скриптом (web/insights.py)."""
    c = make_client()
    res = _search(c, headers={"Sec-GPC": "1"})
    _post(c, _envelope("verdict_hit", search_id=res["search_id"], video_id=VID),
          headers={"Sec-GPC": "1"})
    assert _rows("SELECT dnt FROM web_visits") == [(1,)]


# ---------- 2a. S1: что хранится от запроса с «не отслеживать» ----------

@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_dnt_drops_behaviour_and_deidentifies_verdicts(
        monkeypatch, engine, dnt_header, make_client):
    """Запрос с Sec-GPC/DNT принёс общий батч с идентификаторами (страница не
    видит сигнал браузера): события поведения не хранятся; реакции хранятся
    связанными с поиском и без puid / session_key / session_start_ts /
    event_uid, что бы ни прислал клиент. Визит — с dnt=1 и только с близнецом
    и реакциями. В GA4 не попадает ничего."""
    ga4_calls = []
    monkeypatch.setattr(web_app.ga4, "enqueue", lambda ev: ga4_calls.append(ev["name"]))
    headers = {"User-Agent": _BROWSER_UA, **dnt_header}
    c = make_client()
    res = _search(c, headers=headers)
    r = _post(c, [
        _full_item("page_view", vw=1280, vh=800),
        _full_item("session_start", entry="organic"),
        _full_item("search_done", status="ok"),       # имя есть и у близнеца
        _full_item("verdict_hit", search_id=res["search_id"], video_id=VID,
                   intent="this_track", chain_pos=0),
        {"event": "verdict_miss", "ts": int(time.time() * 1000), "puid": PUID,
         "session_key": "sk-1", "session_start_ts": 1760000000, "event_uid": "e-2",
         "props": {"video_id": VID}},
    ], headers=headers)
    assert r.status_code == 200 and r.json() == {"accepted": 2}

    sql = ("SELECT event, uid, session_key, session_start_ts, event_uid, src "
           "FROM web_events ORDER BY id")
    assert _rows(sql) == [
        ("search_done", c.cookies.get("msm_sid"), None, None, None, "server"),
        ("verdict_hit", None, None, None, None, "client"),
        ("verdict_miss", None, None, None, None, "client"),
    ]
    assert _rows("SELECT search_id FROM web_events WHERE event='verdict_hit'") == [
        (res["search_id"],)]
    assert _rows("SELECT verdict FROM web_feedback") == [("hit",)]
    assert _rows("SELECT dnt, events FROM web_visits") == [(1, 3)]
    assert ga4_calls == []


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
async def test_dnt_behaviour_only_batch_stores_nothing(monkeypatch, engine, dnt_header, make_client):
    """Батч без реакций от запроса с «не отслеживать» не пишет ни события, ни
    визит (хранилище при этом вообще не открывается); ответ — принято 0."""
    c = make_client()
    r = _post(c, [_full_item("page_view"), _full_item("click", x=0.5)], headers=dnt_header)
    assert r.status_code == 200 and r.json() == {"accepted": 0}
    assert not _db_path().exists() or await _count("web_events") == 0
    assert await _count("web_visits") == 0


def test_dnt_mixed_batch_counts_as_verdict_batch(monkeypatch, engine, make_client):
    """Смешанный батч от DNT-браузера после S1 состоит из одних реакций —
    и считается счётчиком реакций, не общим: общий (тут ужат до одного) не
    тронут, и батч без реакций ещё проходит."""
    c = make_client(env={"WEB_EVENTS_BATCHES_PER_HOUR": "1"})
    headers = {"DNT": "1"}
    mixed = [{"event": "click", "props": {}},
             {"event": "verdict_hit", "props": {"video_id": VID}}]
    for _ in range(3):
        assert _post(c, mixed, headers=headers).json() == {"accepted": 1}
    assert _post(c, CLICK, headers=headers).json() == {"accepted": 0}
    assert _post(c, CLICK, headers=headers).status_code == 429


# ---------- 2b. S2: счётчики батчей и потолок тела ----------

def test_general_budget_does_not_touch_verdict_batches(monkeypatch, engine, make_client):
    """Значения по умолчанию: 61-й общий батч за час — 429, а батчи реакций
    после этого принимаются; общий счётчик по-прежнему закрыт."""
    c = make_client(env=GENERAL_LIMITS | VERDICT_LIMITS)
    for _ in range(60):
        assert _post(c, CLICK).status_code == 200
    assert _post(c, CLICK).status_code == 429          # 61-й общий
    for _ in range(3):
        assert _post(c, VERDICT).json() == {"accepted": 1}
    assert _post(c, CLICK).status_code == 429


def test_mixed_batch_counts_against_general_limiters(monkeypatch, engine, make_client, caplog):
    """Смешанный батч (реакция + клик) — общий: общий счётчик (3) съедают
    именно они, счётчик реакций (2) они не трогают. Ответ 429 у батча из
    реакций — тот же, что у общего."""
    c = make_client(env={"WEB_EVENTS_BATCHES_PER_HOUR": "3",
                         "WEB_EVENTS_VERDICT_SESSION_HOURLY": "2"})
    mixed = [{"event": "verdict_hit", "props": {"video_id": VID}},
             {"event": "click", "props": {}}]
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert _post(c, mixed).json() == {"accepted": 2}
        general_429 = _post(c, mixed)
        assert general_429.status_code == 429          # четвёртый смешанный
        assert _post(c, VERDICT).json() == {"accepted": 1}   # реакции свободны
        assert _post(c, VERDICT).json() == {"accepted": 1}
        verdict_429 = _post(c, VERDICT)
        assert _post(c, CLICK).status_code == 429      # общий по-прежнему закрыт
    assert verdict_429.status_code == 429
    assert verdict_429.json() == general_429.json() == {
        "detail": "Слишком много запросов, подождите немного и попробуйте снова."}
    # общий 429 молчит (как раньше), батч из реакций — одно WARNING с уровнем
    assert len(_warnings(caplog)) == 1
    assert "level=session" in _warnings(caplog)[0] and "verdict_hit" in _warnings(caplog)[0]


def test_verdict_budget_241st_is_429_with_one_warning(
        monkeypatch, engine, make_client, caplog):
    """Счётчик реакций по умолчанию — 240: 241-й батч реакций за час получает
    429 и ровно одно WARNING с уровнем и именем реакции, без текста поиска;
    тело ответа — как у общего отказа."""
    c = make_client(env=VERDICT_LIMITS, client_addr=("127.0.0.1", 50000))
    search_id = "c" * 32
    verdict = [{"event": "verdict_hit", "props": {"search_id": search_id, "video_id": VID}}]

    def xff(i):       # каждый запрос со своего адреса: уровни ip и подсети не мешают
        return {"X-Forwarded-For": f"10.{i // 250}.{i % 250}.7"}

    with caplog.at_level(logging.WARNING):
        for i in range(240):
            assert _post(c, verdict, headers=xff(i)).status_code == 200, i
        refused = _post(c, verdict, headers=xff(240))
    assert refused.status_code == 429 and refused.json() == {
        "detail": "Слишком много запросов, подождите немного и попробуйте снова."}
    warned = _warnings(caplog)
    assert len(warned) == 1
    assert "level=session" in warned[0] and "verdict_hit" in warned[0]
    assert search_id not in warned[0] and VID not in warned[0]
    assert _rows("SELECT COUNT(*) FROM web_events WHERE event='verdict_hit'") == [(240,)]

    # отказ по уровню ip: счётчик ужат до 5, сессия каждый раз новая
    same_ip = {"X-Forwarded-For": "11.0.0.9"}
    with caplog.at_level(logging.WARNING):
        c2 = make_client(env={"WEB_EVENTS_VERDICT_IP_HOURLY": "5"},
                         client_addr=("127.0.0.1", 50000))
        for i in range(5):
            assert _post(c2, VERDICT, headers=same_ip | {"Cookie": f"msm_sid={i:032x}"}).status_code == 200
        refused = _post(c2, VERDICT, headers=same_ip | {"Cookie": "msm_sid=" + "f" * 32})
    assert refused.status_code == 429
    warned = _warnings(caplog)
    assert len(warned) == 2 and "level=ip" in warned[1] and "verdict_hit" in warned[1]

    # отказ по уровню подсети: ужат до 3, сессии и адреса разные внутри одной /24
    with caplog.at_level(logging.WARNING):
        c3 = make_client(env={"WEB_EVENTS_VERDICT_SUBNET_HOURLY": "3"},
                         client_addr=("127.0.0.1", 50000))
        for i in range(3):
            assert _post(c3, VERDICT, headers={
                "X-Forwarded-For": f"9.9.3.{i}", "Cookie": f"msm_sid={i:032x}"}).status_code == 200
        refused = _post(c3, VERDICT, headers={
            "X-Forwarded-For": "9.9.3.99", "Cookie": "msm_sid=" + "e" * 32})
    assert refused.status_code == 429
    warned = _warnings(caplog)
    assert len(warned) == 3 and "level=subnet" in warned[2] and "verdict_hit" in warned[2]


def test_oversized_body_is_413_before_any_parse(monkeypatch, engine, make_client):
    """Тело больше 64 КБ — 413 до разбора: мусор вместо JSON не даёт 400, слот
    счётчика не тратится. Заявленный Content-Length отказывает, не читая тело;
    без Content-Length (chunked) потолок держит чтение. Ровно 64 КБ — принято."""
    reads = []                                   # сколько раз читали тело
    real_read = web_app._body_up_to

    async def spy_read(request, limit):
        reads.append(limit)
        return await real_read(request, limit)

    monkeypatch.setattr(web_app, "_body_up_to", spy_read)
    c = make_client(env={"WEB_EVENTS_BATCHES_PER_HOUR": "2"})
    json_type = {"Content-Type": "application/json"}
    too_large = {"detail": "body too large"}

    over = c.post("/api/events", content=b"x" * (MAX_BODY + 1), headers=json_type)
    assert over.status_code == 413 and over.json() == too_large
    assert reads == []                           # по Content-Length — без чтения

    at_limit = _body_of_size(MAX_BODY)
    assert len(at_limit) == MAX_BODY
    r = c.post("/api/events", content=at_limit, headers=json_type)
    assert r.status_code == 200 and r.json() == {"accepted": 8}
    assert reads == [MAX_BODY]

    def chunks():
        yield b"x" * 40000
        yield b"x" * 40000

    chunked = c.post("/api/events", content=chunks(), headers=json_type)
    assert chunked.status_code == 413 and chunked.json() == too_large
    assert len(reads) == 2                       # здесь тело пришлось читать

    assert _post(c, CLICK).status_code == 200      # второй общий слот свободен
    assert _post(c, CLICK).status_code == 429      # а третьего нет
    assert _rows("SELECT COUNT(*) FROM web_events") == [(9,)]


def test_flood_with_both_budgets_burnt_is_refused_without_reading(
        monkeypatch, engine, make_client):
    """Страж потока (25.11.2026, ревью лида). Тип батча известен только после
    разбора, поэтому запрос сверх лимитов всё равно читал и разбирал тело, до
    64 КБ каждый. Клиент, сгоревший по адресу в обеих семьях счётчиков,
    получает 429 до чтения тела (даже с переразмеренным телом: 429, а не
    413). Пока открыта хоть одна семья, тело читается как раньше."""
    reads = []                                   # сколько раз читали тело
    real_read = web_app._body_up_to

    async def spy_read(request, limit):
        reads.append(limit)
        return await real_read(request, limit)

    monkeypatch.setattr(web_app, "_body_up_to", spy_read)
    json_type = {"Content-Type": "application/json"}
    limited = {"detail": "Слишком много запросов, подождите немного и попробуйте снова."}

    c = make_client(env={"WEB_EVENTS_IP_HOURLY": "2", "WEB_EVENTS_VERDICT_IP_HOURLY": "2"})
    for _ in range(2):
        assert _post(c, CLICK).status_code == 200      # общая семья по адресу сгорела
    for _ in range(2):
        assert _post(c, VERDICT).status_code == 200    # и семья реакций тоже
    n_reads = len(reads)
    refused = c.post("/api/events", content=b"x" * (MAX_BODY + 1), headers=json_type)
    assert refused.status_code == 429 and refused.json() == limited   # страж раньше размера
    assert _post(c, VERDICT).status_code == 429
    assert _post(c, CLICK).status_code == 429
    assert len(reads) == n_reads                 # ни одно из трёх тел не читано

    # открыта одна семья (реакций): общий батч сверх лимита читается и лишь
    # затем получает 429, а реакция проходит
    c2 = make_client(env={"WEB_EVENTS_IP_HOURLY": "1"})
    assert _post(c2, CLICK).status_code == 200
    assert _post(c2, CLICK).status_code == 429
    assert _post(c2, VERDICT).json() == {"accepted": 1}   # реакция без номера поиска хранится счётчиком
    assert len(reads) == n_reads + 3


# ---------- 2c. S5: куки браузера с «не отслеживать» ----------

def _cookie_names(response) -> list:
    return [h.split("=", 1)[0] for h in response.headers.get_list("set-cookie")]


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_no_visitor_cookie_for_do_not_track_browser(monkeypatch, engine, dnt_header, make_client):
    """Браузеру с Sec-GPC/DNT выдаётся только msm_sid (лимиты и связка
    реакции); msm_puid не выдаётся ни первым ответом, ни позже. Тот же
    браузер без сигнала куку посетителя получает, сессию сохраняет."""
    headers = {"User-Agent": _BROWSER_UA, **dnt_header}
    c = make_client(sid=False)
    first = c.get("/", headers=headers)
    assert first.status_code == 200
    assert _cookie_names(first) == ["msm_sid"]
    sid = c.cookies.get("msm_sid")
    assert sid and "msm_puid" not in c.cookies

    again = c.get("/", headers=headers)
    assert _cookie_names(again) == [] and "msm_puid" not in c.cookies

    later = c.get("/", headers={"User-Agent": _BROWSER_UA})
    assert _cookie_names(later) == ["msm_puid"]
    assert c.cookies.get("msm_sid") == sid and len(c.cookies.get("msm_puid", "")) == 32


def test_both_cookies_for_ordinary_browser(monkeypatch, engine, make_client):
    """Без сигнала первый ответ выдаёт обе куки; повторно — ни одной."""
    c = make_client(sid=False)
    first = c.get("/", headers={"User-Agent": _BROWSER_UA})
    assert _cookie_names(first) == ["msm_sid", "msm_puid"]
    assert _cookie_names(c.get("/", headers={"User-Agent": _BROWSER_UA})) == []


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_earlier_visitor_cookie_is_not_reissued_under_do_not_track(
        monkeypatch, engine, dnt_header, make_client):
    """Кука посетителя, выданная раньше, не перевыдаётся и не стирается; серверные
    близнецы того же визита помнят её (uid), реакции при «не отслеживать» — нет."""
    c = make_client(sid=False)
    c.get("/", headers={"User-Agent": _BROWSER_UA})
    puid = c.cookies.get("msm_puid")
    headers = {"User-Agent": _BROWSER_UA, **dnt_header}
    assert _cookie_names(c.get("/", headers=headers)) == []
    assert c.cookies.get("msm_puid") == puid

    res = _search(c, headers=headers)
    _post(c, _envelope("verdict_hit", search_id=res["search_id"], video_id=VID),
          headers=headers)
    assert _rows("SELECT event, uid FROM web_events ORDER BY id") == [
        ("search_done", puid), ("verdict_hit", None)]


@pytest.mark.parametrize("signal", [pytest.param(b"dnt", id="dnt"),
                                    pytest.param(b"sec-gpc", id="gpc")])
async def test_signal_is_seen_even_after_the_cookie_header(signal):
    """Прямой вызов middleware с заголовками в порядке «кука, потом сигнал»:
    выход по кукам не должен прятать сигнал — кука посетителя не выдаётся,
    msm_sid перевыдается только недостающая."""
    seen = {}

    async def app(scope, receive, send):
        seen["state"] = dict(scope["state"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive():         # middleware тело не читает
        return {"type": "http.request", "body": b""}

    async def send(message):
        seen.setdefault("messages", []).append(message)

    sid = uuid.uuid4().hex
    scope = {"type": "http", "path": "/", "headers": [
        (b"cookie", f"msm_sid={sid}".encode()), (signal, b"1")]}
    await web_sessions.SessionCookieMiddleware(app)(scope, receive, send)
    assert seen["state"]["msm_sid"] == sid
    assert len(seen["state"]["msm_puid"]) == 32       # только в памяти
    assert seen["messages"][0]["headers"] == []       # перевыдавать нечего


@pytest.mark.parametrize("value, expected", [
    pytest.param(b"1", True, id="bytes-1"),
    pytest.param(b" 1 ", True, id="bytes-spaces"),
    pytest.param("1", True, id="str-1"),
    pytest.param(b"true", False, id="bytes-true"),
    pytest.param(b"0", False, id="bytes-0"),
    pytest.param(b"", False, id="bytes-empty"),
    pytest.param(None, False, id="absent"),
])
def test_signal_rule_is_exactly_one(value, expected):
    """Сигнал — ровно значение 1 (пробелы по краям не считаются); «true», «0»
    и пустое значение — не сигнал. Правило одно для обоих заголовков и для
    обоих читателей (кука посетителя и _dnt_off)."""
    assert web_sessions.asks_not_to_track(value, None) is expected
    assert web_sessions.asks_not_to_track(None, value) is expected
    assert web_sessions.asks_not_to_track(None, None) is False


@pytest.mark.parametrize("header", [pytest.param({"DNT": "true"}, id="dnt-true"),
                                    pytest.param({"Sec-GPC": "0"}, id="gpc-0")])
def test_other_header_values_are_not_a_signal(monkeypatch, engine, make_client, header):
    """Значение не 1 — обычный браузер: выдаются обе куки."""
    c = make_client(sid=False)
    first = c.get("/", headers={"User-Agent": _BROWSER_UA, **header})
    assert _cookie_names(first) == ["msm_sid", "msm_puid"]


# ---------- 3. GA4-мост: из DNT-запроса — ничего ----------

GA4_NAMES = sorted(web_ga4.GA4_EVENT_NAMES)


def _ga4_batch(item=_full_item) -> list:
    """Все имена подмножества GA4 (из самого списка моста) и два мимо него."""
    names = ["page_view", *GA4_NAMES, "click"]
    return [item(name) for name in names]


# сколько событий батча выше доживёт до хранения в запросе с «не отслеживать»
DNT_KEPT = sum(1 for name in ["page_view", *GA4_NAMES, "click"]
               if name in web_app.web_feedback.EVENTS)


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_dnt_request_enqueues_nothing_to_ga4(monkeypatch, engine, dnt_header, make_client):
    """Запрос с DNT / Sec-GPC: enqueue не вызван ни разу — ни для реакций, ни
    для имён воронки, даже если конверт принёс puid и session_key (гейт по
    сигналу браузера, а не по отсутствию полей). Хранятся только реакции.
    Обычный запрос — как раньше."""
    calls = []
    monkeypatch.setattr(web_app.ga4, "enqueue", lambda ev: calls.append(ev["name"]))
    assert web_app.ga4 is web_ga4   # обработчик зовёт enqueue этого же модуля
    c = make_client()
    ua = {"User-Agent": _BROWSER_UA}
    batch = _ga4_batch()
    assert _post(c, batch, headers={**ua, **dnt_header}).json() == {"accepted": DNT_KEPT}
    assert _post(c, _envelope("verdict_hit", chain_pos=0),
                 headers={**ua, **dnt_header}).json() == {"accepted": 1}
    assert calls == []
    # сами события при этом сохранены — только реакции
    assert _rows("SELECT event FROM web_events WHERE src='client' ORDER BY id") == [
        ("verdict_hit",), ("verdict_hit",)]

    assert _post(c, batch, headers=ua).json() == {"accepted": len(batch)}
    assert calls == GA4_NAMES


@pytest.mark.parametrize("dnt_header", DNT_HEADERS)
def test_dnt_server_twin_stays_out_of_ga4(monkeypatch, engine, dnt_header, make_client):
    """Серверный близнец поиска (search_done, пишется самим сайтом) из DNT-запроса
    в мост не попадает: иначе сторонняя система получала бы sid сессии посетителя,
    который просил не отслеживать (ревью 24.11.2026). Обычный запрос — как раньше."""
    calls = []
    monkeypatch.setattr(web_app.ga4, "enqueue", lambda ev: calls.append(ev["name"]))
    c = make_client()
    res = _search(c, headers={**{"User-Agent": _BROWSER_UA}, **dnt_header})
    assert res["status"] == "ok"
    assert calls == []
    assert _rows("SELECT COUNT(*) FROM web_events WHERE src='server'")[0][0] >= 1
    _search(c, headers={"User-Agent": _BROWSER_UA})
    assert calls and set(calls) <= set(GA4_NAMES)


def test_dnt_batch_stays_out_of_real_ga4_queue(monkeypatch, engine, make_client):
    """Настоящий мост (включён ключами, сеть подменена): из DNT-запроса в его
    очередь не попадает ни одно событие; из обычного — подмножество, как
    раньше. Конверт без идентификаторов не проходит и в обычном запросе:
    мосту не из чего собрать client_id."""
    monkeypatch.setenv("WEB_GA4_MEASUREMENT_ID", "G-TEST12345")
    monkeypatch.setenv("WEB_GA4_API_SECRET", "test-secret-1234567890")
    posted = []

    async def fake_post(url, payload):
        posted.append(payload)
        return True
    monkeypatch.setattr(web_ga4, "_post_json", fake_post)
    c = make_client()
    assert web_ga4._enabled and web_ga4._queue is not None
    ua = {"User-Agent": _BROWSER_UA}
    n = len(_ga4_batch())

    assert _post(c, _ga4_batch(), headers={**ua, "DNT": "1"}).json() == {"accepted": DNT_KEPT}
    assert _post(c, _ga4_batch(_item), headers={**ua, "Sec-GPC": "1"}).json() == {
        "accepted": DNT_KEPT}
    assert web_ga4._queue.qsize() == 0 and posted == []

    assert _post(c, _ga4_batch(_item), headers=ua).json() == {"accepted": n}
    assert web_ga4._queue.qsize() == 0 and posted == []   # нет client_id — мимо моста
    assert _post(c, _ga4_batch(), headers=ua).json() == {"accepted": n}
    asyncio.run(web_ga4.flush_pending())
    assert web_ga4._queue.qsize() == 0
    assert [e["name"] for e in posted[0]["events"]] == GA4_NAMES
    assert len(posted) == 1 and posted[0]["client_id"] == PUID
