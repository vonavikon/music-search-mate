"""Тесты раунда 4: сессии msm_sid, лестница лимитов, /api/events (конверт v2),
/api/stats, локализация SSE-стадий, дневной web-бюджет (tests/web/). Без сети:
движок замокан, аналитика — в tmp (conftest.py)."""
import json
import logging
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from web import analytics as web_analytics
from web import sessions as web_sessions


# ---------- заготовки ----------

def _cand(vid="abc12345678"):
    return Candidate(vid, "Artist - Track", "Artist - Topic", 240, 1000, 0.9,
                     source="youtube")


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates: пишет аргументы (вкл. тип bothub), отдаёт out."""
    state = {"out": _out(), "raise": None, "calls": [], "stages": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"].append({
            "description": description,
            "bothub_type": type(bothub).__name__,
        })
        if state["stages"]:
            progress = on_progress or (lambda *a, **kw: None)
            for stage, text in state["stages"]:
                await progress(stage, text)
        if state["raise"] is not None:
            raise state["raise"]
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


def _client(monkeypatch, client_addr=None, **env):
    """Приложение с заданными env-ручками лимитов; движок замокан отдельно.

    client_addr — прямой адрес TestClient (по умолчанию «testclient»; для
    тестов X-Forwarded-For подставляем реальный IP, например 127.0.0.1)."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            # лестница по умолчанию выключена — каждый тест включает свой уровень
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    if client_addr is not None:
        return TestClient(web_app.create_app(), client=client_addr)
    return TestClient(web_app.create_app())


def _parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith("event: "):
            continue  # именованный кадр (event: cand — очередь обложек)
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


# ---------- сессия msm_sid ----------

def test_session_cookie_issued_once_and_sticky(monkeypatch):
    with _client(monkeypatch) as c:
        # A4: /api/health куку не выдаёт (мониторы не плодят сессии),
        # поэтому выдачу проверяем на корне сайта
        r0 = c.get("/api/health")
        assert "set-cookie" not in r0.headers
        r1 = c.get("/")
        cookie = r1.headers.get("set-cookie", "")
        assert "msm_sid=" in cookie
        assert "httponly" in cookie.lower()
        assert "samesite=lax" in cookie.lower()
        assert "max-age=2592000" in cookie.lower()
        sid = c.cookies.get("msm_sid")
        assert sid
        r2 = c.get("/api/health")
        assert "set-cookie" not in r2.headers  # перевыдачи нет — sid липнет
        assert c.cookies.get("msm_sid") == sid


def test_parse_sid_garbage_rejected():
    assert web_sessions.parse_sid("msm_sid=not-a-uuid-at-all") is None
    assert web_sessions.parse_sid(f"msm_sid={'a' * 100}") is None
    good = web_sessions.parse_sid("msm_sid=0123456789abcdef0123456789abcdef")
    assert good == "0123456789abcdef0123456789abcdef"
    assert web_sessions.parse_sid("msm_sid=01234567-89ab-cdef-0123-456789abcdef") \
        == "01234567-89ab-cdef-0123-456789abcdef"


# ---------- лестница лимитов ----------

def test_subnet_key_versions():
    assert web_app._subnet_key("192.168.1.77") == "192.168.1.0/24"
    assert web_app._subnet_key("2001:db8:1:2:3::1") == "2001:db8:1::/48"
    assert web_app._subnet_key("testclient") == "host:testclient"  # не IP — как есть


def test_session_limit_level(monkeypatch, engine):
    """Сессия 20 -> 2 через env: третий поиск той же сессии — 429 с retry_after.

    Запросы разные: повтор того же текста теперь бесплатный кеш-хит
    (web/search_cache.py) и слота не сжигает — лимит проверяем на промахах."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_SESSION_RATE_LIMIT_PER_HOUR="2") as c:
        codes = [c.get("/api/search", params={"q": f"q{i}"}).status_code
                 for i in range(3)]
        assert codes == [200, 200, 429]
        r = c.get("/api/search", params={"q": "ещё"})
        assert r.json()["retry_after"] >= 1
        assert int(r.headers["retry-after"]) >= 1
        assert r.headers["x-ratelimit-remaining"] == "0"


def test_ip_limit_shared_across_sessions(monkeypatch, engine):
    """IP-уровень общий для разных сессий (два клиента = две msm_sid, один адрес)."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "2")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    with TestClient(app) as c1:
        assert c1.get("/api/search", params={"q": "x"}).status_code == 200
        assert c1.get("/api/search", params={"q": "y"}).status_code == 200
        sid1 = c1.cookies.get("msm_sid")
    # второй TestClient того же приложения: новая cookie-сессия, но тот же
    # клиентский адрес testclient -> IP-уровень исчерпан
    with TestClient(app) as c2:
        assert c2.get("/api/search", params={"q": "z"}).status_code == 429
        assert c2.cookies.get("msm_sid") != sid1


def test_subnet_limit_blocks_fourth_ip(monkeypatch, engine):
    """/24: четвёртый адрес той же подсети — 429, другая подсеть — свободна.

    Адреса в X-Forwarded-For учитываются, потому что прямой peer 127.0.0.1
    входит в доверенные прокси по умолчанию (WEB_TRUSTED_PROXIES).

    Запросы разные: одинаковый текст повторно вышел бы из кеша бесплатно,
    не потратив слот подсети."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_SUBNET_RATE_LIMIT_PER_HOUR="3",
                 client_addr=("127.0.0.1", 50000)) as c:
        ok = [c.get("/api/search", params={"q": f"трек {n}"},
                    headers={"X-Forwarded-For": f"1.2.3.{n}"}).status_code
              for n in (4, 5, 6)]
        assert ok == [200, 200, 200]
        assert c.get("/api/search", params={"q": "трек 99"},
                     headers={"X-Forwarded-For": "1.2.3.99"}).status_code == 429
        assert c.get("/api/search", params={"q": "другой"},
                     headers={"X-Forwarded-For": "9.9.9.1"}).status_code == 200


def test_remaining_is_min_across_levels(monkeypatch, engine):
    """remaining = минимум по уровням: ip=10, session=10, subnet=5 -> 4."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="10",
                 WEB_SESSION_RATE_LIMIT_PER_HOUR="10",
                 WEB_SUBNET_RATE_LIMIT_PER_HOUR="5") as c:
        r = c.get("/api/search", params={"q": "metallica"})
        assert r.status_code == 200
        assert r.headers["x-ratelimit-remaining"] == "4"
        assert r.json()["remaining"] == 4


def test_429_retry_after_seconds(monkeypatch, engine):
    """429 несёт retry_after (сек до окна) в JSON и заголовке Retry-After.
    Второй запрос ДРУГОЙ (волна 12): повтор того же q теперь отдаётся из
    кеша до лестницы даже при исчерпанном лимите (тест ниже)."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="1") as c:
        r1 = c.get("/api/search", params={"q": "x"})
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-remaining"] == "0"
        r2 = c.get("/api/search", params={"q": "y"})
        assert r2.status_code == 429
        body = r2.json()
        assert isinstance(body["retry_after"], int) and body["retry_after"] >= 1
        assert int(r2.headers["retry-after"]) == body["retry_after"]
        assert body["remaining"] == 0


def test_cache_repeat_served_even_when_ladder_exhausted(monkeypatch, engine):
    """Волна 12, фикс лида: проба кеша стоит ДО лестницы — при исчерпанном
    лимите повтор СВОЕГО запроса отдаётся из кеша (200, cache: true),
    слот не сжигается; SSE-ветка делает то же одним stage-событием."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="1") as c:
        r1 = c.get("/api/search", params={"q": "хит"})
        assert r1.status_code == 200
        r2 = c.get("/api/search", params={"q": "хит"})
        assert r2.status_code == 200
        assert r2.json().get("cache") is True
        # лимит исчерпан, но чужой новый запрос всё ещё 429
        r3 = c.get("/api/search", params={"q": "другой"})
        assert r3.status_code == 429
        # и SSE-повтор тоже отдаётся из кеша, не 429
        with c.stream("GET", "/api/search/stream",
                      params={"q": "хит"}) as sse:
            assert sse.status_code == 200
            body = "".join(chunk for chunk in sse.iter_text())
        assert '"cache": true' in body or '"cache":true' in body


# ---------- стандарт владельца «3 запроса максимум для всех» ----------

def test_ladder_defaults_three_per_hour(monkeypatch, engine):
    """Дефолты env лестницы (переменные НЕ заданы): сессия 3/ч, IP 3/ч —
    четвёртый поиск отклоняется, remaining после первого = 2 (минимум по
    уровням с дефолтами 3/3; подсеть 15 не узкое место)."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    for k in ("WEB_RATE_LIMIT_PER_HOUR", "WEB_SESSION_RATE_LIMIT_PER_HOUR",
              "WEB_SUBNET_RATE_LIMIT_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    with TestClient(web_app.create_app()) as c:
        codes = [c.get("/api/search", params={"q": f"трек {i}"}).status_code
                 for i in range(3)]
        assert codes == [200, 200, 200]
        assert c.get("/api/search", params={"q": "четвёртый"}).status_code == 429


def test_ladder_default_subnet_fifteen(monkeypatch, engine):
    """Дефолт подсети 15/ч: 16-й поиск из того же /24 (каждый раз свежие
    сессия и IP, чтобы мешали только уровнем сети) — 429; другая подсеть
    свободна. Доверенный peer 127.0.0.1 учитывает X-Forwarded-For."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    for k in ("WEB_RATE_LIMIT_PER_HOUR", "WEB_SESSION_RATE_LIMIT_PER_HOUR",
              "WEB_SUBNET_RATE_LIMIT_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    with TestClient(web_app.create_app(),
                    client=("127.0.0.1", 50000)) as c:
        for i in range(15):  # 15 поисков из одного /24 проходят
            r = c.get("/api/search", params={"q": f"трек {i}"},
                      headers={"X-Forwarded-For": f"1.2.3.{i}",
                               # свежая сессия на каждый запрос: уровни
                               # сессии/IP не мешают, проверяем только подсеть
                               "Cookie": f"msm_sid={i:032x}"})
            assert r.status_code == 200, i
        # 16-й из того же /24 — отказ уровнем сети
        assert c.get("/api/search", params={"q": "шестнадцатый"},
                     headers={"X-Forwarded-For": "1.2.3.99",
                              "Cookie": f"msm_sid={15:032x}"}).status_code == 429
        # другая подсеть — свободна
        assert c.get("/api/search", params={"q": "другая сеть"},
                     headers={"X-Forwarded-For": "9.9.9.1",
                              "Cookie": f"msm_sid={16:032x}"}).status_code == 200


def test_429_notification_localized_detail_and_retry_after_in_body(monkeypatch, engine):
    """Оповещение при исчерпании попыток (владелец: «продумать оповещение
    когда попытки кончались»): 429 и у обычного /api/search, и у SSE
    /api/search/stream (до старта потока) несёт человекопонятный
    локализованный detail и retry_after>0 В ТЕЛЕ ответа — не только в
    заголовке Retry-After; remaining=0 (фронт поле пока прячет, API
    обратносовместим)."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_SESSION_RATE_LIMIT_PER_HOUR="3") as c:
        for i in range(3):  # исчерпали три попытки
            assert c.get("/api/search", params={"q": f"q{i}"}).status_code == 200
        r = c.get("/api/search", params={"q": "ещё"})
        assert r.status_code == 429
        body = r.json()
        assert body["detail"] == "Слишком много запросов, подождите немного и попробуйте снова."
        assert isinstance(body["retry_after"], int) and body["retry_after"] > 0
        assert body["remaining"] == 0
        assert int(r.headers["retry-after"]) == body["retry_after"]
        # SSE-поиск: тот же 429-JSON ДО старта потока (стрим не начат),
        # EN-локализация — фронт показывает текст и «подожди N сек»
        rs = c.get("/api/search/stream", params={"q": "ещё", "lang": "en"})
        assert rs.status_code == 429
        sbody = rs.json()
        assert sbody["detail"] == "Too many searches, please wait and try again."
        assert isinstance(sbody["retry_after"], int) and sbody["retry_after"] > 0
        assert sbody["remaining"] == 0
        assert int(rs.headers["retry-after"]) == sbody["retry_after"]


# ---------- X-Forwarded-For: доверие только доверенным прокси ----------

def test_client_ip_trust_rules():
    """Юнит-правила _client_ip: peer не в trusted — XFF мимо; peer в
    trusted — самый правый НЕ-прокси элемент XFF; XFF из одних прокси —
    peer. Обход по левому/правому краю исключён."""

    class _Req:
        def __init__(self, host, xff=""):
            self.client = type("C", (), {"host": host})()
            self.headers = {"x-forwarded-for": xff} if xff else {}

    trusted = web_app._parse_trusted_proxies("127.0.0.1,::1")
    # прямой клиент (не прокси): подложенный XFF игнорируется
    assert web_app._client_ip(_Req("203.0.113.5", "1.2.3.4"), trusted) == "203.0.113.5"
    # доверенный прокси: берём самого правого не-прокси в XFF
    assert web_app._client_ip(_Req("127.0.0.1", "9.9.9.9"), trusted) == "9.9.9.9"
    assert web_app._client_ip(_Req("127.0.0.1", "spoofed,8.8.8.8"), trusted) == "8.8.8.8"
    assert web_app._client_ip(_Req("::1", "1.1.1.1, 2.2.2.2"), trusted) == "2.2.2.2"
    # весь XFF — внутренние хопы наших прокси: считаем по peer
    assert web_app._client_ip(_Req("127.0.0.1", "127.0.0.1,::1"), trusted) == "127.0.0.1"
    # без XFF — прямой адрес; пустой/мусорный список trusted — тоже прямой
    assert web_app._client_ip(_Req("127.0.0.1"), trusted) == "127.0.0.1"
    assert web_app._client_ip(_Req("127.0.0.1", "9.9.9.9"), frozenset()) == "127.0.0.1"
    # волна 60: парсер отдаёт TrustedProxies (точные IP + CIDR); оба
    # адреса входят, посторонний — нет
    _t = web_app._parse_trusted_proxies(" 10.0.0.1 , 10.0.0.2 , 172.16.0.0/12")
    assert "10.0.0.1" in _t and "10.0.0.2" in _t
    assert "172.19.0.4" in _t and "8.8.8.8" not in _t
    assert not web_app._parse_trusted_proxies("")   # пусто = никому не верим


def test_xff_ignored_when_peer_not_trusted(monkeypatch, engine):
    """Прямой запрос с XFF «1.2.3.4», peer НЕ в trusted — спуф игнорируется:
    все запросы (с любыми XFF и без) сидят в одной корзине реального адреса."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="2",
                 WEB_TRUSTED_PROXIES="10.0.0.9",  # прокси другой — мы не за ним
                 client_addr=("127.0.0.1", 50000)) as c:
        codes = [c.get("/api/search", params={"q": f"q{i}"},
                       headers={"X-Forwarded-For": f"1.2.3.{i}"}).status_code
                 for i in range(3)]
        assert codes == [200, 200, 429]  # чужие XFF не разъехались по корзинам
        # без XFF — та же корзина реального 127.0.0.1 (уже исчерпана)
        assert c.get("/api/search", params={"q": "без xff"}).status_code == 429


def test_xff_used_when_peer_trusted(monkeypatch, engine):
    """Peer 127.0.0.1 в trusted (дефолт): XFF «9.9.9.9» — лимит считается
    по 9.9.9.9, а другой XFF — отдельная свободная корзина."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="2",
                 WEB_TRUSTED_PROXIES="127.0.0.1,::1",
                 client_addr=("127.0.0.1", 50000)) as c:
        xff = {"X-Forwarded-For": "9.9.9.9"}
        assert c.get("/api/search", params={"q": "a"}, headers=xff).status_code == 200
        assert c.get("/api/search", params={"q": "b"}, headers=xff).status_code == 200
        assert c.get("/api/search", params={"q": "c"}, headers=xff).status_code == 429
        # реальный клиент за прокси другой — его корзина свободна
        assert c.get("/api/search", params={"q": "d"},
                     headers={"X-Forwarded-For": "8.8.8.8"}).status_code == 200


def test_xff_rightmost_non_trusted_wins(monkeypatch, engine):
    """Peer 127.0.0.1 + XFF «spoofed,8.8.8.8»: прокси дописывает реального
    клиента справа — считается 8.8.8.8, левую спуф-часть не читаем."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, WEB_RATE_LIMIT_PER_HOUR="2",
                 client_addr=("127.0.0.1", 50000)) as c:  # trusted — дефолт
        xff = {"X-Forwarded-For": "spoofed,8.8.8.8"}
        assert c.get("/api/search", params={"q": "a"}, headers=xff).status_code == 200
        assert c.get("/api/search", params={"q": "b"}, headers=xff).status_code == 200
        assert c.get("/api/search", params={"q": "c"}, headers=xff).status_code == 429
        assert c.get("/api/search", params={"q": "d"},
                     headers={"X-Forwarded-For": "7.7.7.7"}).status_code == 200


# ---------- /api/events (конверт v2) ----------

def test_events_batch_accepted(monkeypatch):
    """Конверт v2: event/ts(ms)/puid/session_key/session_start_ts/event_uid/
    props; незнакомые поля молча игнорируются."""
    with _client(monkeypatch) as c:
        r = c.post("/api/events", json=[
            {"event": "page_view", "ts": 1731280000000, "puid": "a" * 32,
             "session_key": "sess-key-1", "session_start_ts": 1731279990,
             "event_uid": "ev-001", "props": {"theme": "light"},
             "unknown_field": "ignored"},
            {"event": "search_start", "ts": 1731280065500,
             "props": {}},
        ])
        assert r.status_code == 200
        assert r.json() == {"accepted": 2}


def test_events_unknown_and_malformed_dropped_silently(monkeypatch):
    """Неизвестные имена и мусорные элементы отбрасываются молча — не 500."""
    with _client(monkeypatch) as c:
        r = c.post("/api/events", json=[
            {"event": "click", "props": {"x": 1}},      # валидно
            {"event": "seek", "props": {"to": 45}},     # имя выведено из allowlist v2
            {"event": "hax0r", "props": {}},            # неизвестное имя
            {"props": {"event": "click"}},              # нет поля event
            "garbage",                                  # не объект
            {"event": "click", "props": "not-a-dict"},  # props не словарь
            {"event": "ghost_seen"},                    # без props — валидно
        ])
        assert r.status_code == 200
        assert r.json() == {"accepted": 2}


def test_events_batch_over_50_rejected(monkeypatch):
    with _client(monkeypatch) as c:
        r = c.post("/api/events",
                   json=[{"event": "click", "props": {}} for _ in range(51)])
        assert r.status_code == 400


def test_events_wrapped_form_accepted(monkeypatch):
    """Обёртка {"events": [...]} принимается наравне с голым списком."""
    with _client(monkeypatch) as c:
        r = c.post("/api/events", json={"events": [{"event": "chip_click"}]})
        assert r.status_code == 200
        assert r.json() == {"accepted": 1}


def test_events_bad_body_400(monkeypatch):
    with _client(monkeypatch) as c:
        assert c.post("/api/events", content=b"not json",
                      headers={"content-type": "application/json"}).status_code == 400
        assert c.post("/api/events", json=[]).status_code == 400
        assert c.post("/api/events", json={"events": "nope"}).status_code == 400


def test_events_batches_rate_limited(monkeypatch):
    """60 батчей/час на сессию (тут ужато до 2 через env)."""
    with _client(monkeypatch, WEB_EVENTS_BATCHES_PER_HOUR="2") as c:
        for _ in range(2):
            assert c.post("/api/events",
                          json=[{"event": "click"}]).status_code == 200
        assert c.post("/api/events",
                      json=[{"event": "click"}]).status_code == 429


def test_events_subnet_rate_limited(monkeypatch):
    """Уровень подсети /api/events: ротация куки и IP внутри одной /24
    (каждый батч — свежая сессия и адрес, уровни sid/ip не мешают)
    упирается в сетевой потолок — 429 тем же форматом; другая подсеть
    свободна. Доверенный peer 127.0.0.1 учитывает X-Forwarded-For
    (по умолчанию 600/ч — тут ужато до 3 через env)."""
    with _client(monkeypatch, WEB_EVENTS_SUBNET_HOURLY="3",
                 client_addr=("127.0.0.1", 50000)) as c:
        for i in range(3):  # три батча из одного /24 проходят
            r = c.post("/api/events", json=[{"event": "click"}],
                       headers={"X-Forwarded-For": f"1.2.3.{i}",
                                "Cookie": f"msm_sid={i:032x}"})
            assert r.status_code == 200, i
        # четвёртый из того же /24 — отказ уровнем сети
        assert c.post("/api/events", json=[{"event": "click"}],
                      headers={"X-Forwarded-For": "1.2.3.99",
                               "Cookie": f"msm_sid={99:032x}"}).status_code == 429
        # другая подсеть — свободна
        assert c.post("/api/events", json=[{"event": "click"}],
                      headers={"X-Forwarded-For": "9.9.9.1",
                               "Cookie": f"msm_sid={100:032x}"}).status_code == 200


# ---------- app-логи веб-процесса ----------

def test_create_app_configures_root_logging():
    """create_app поднимает basicConfig на голом root-логгере (uvicorn-процесс
    без bot/main.py: INFO пропадал, WARNING шёл голой строкой через
    lastResort) — уровень INFO и формат как у бота; уже настроенный логгер
    (pytest, uvicorn --log-config) не трогается."""
    root = logging.getLogger()
    # уже настроенный (в pytest у root есть хендлеры) — create_app не добавляет
    before = root.handlers[:]
    web_app.create_app()
    assert root.handlers == before
    # голый root (как в uvicorn-процессе) — basicConfig добавляет хендлер
    saved_handlers, saved_level = root.handlers, root.level
    root.handlers = []
    try:
        web_app.create_app()
        assert root.handlers, "root logger must get a handler via basicConfig"
        assert root.level <= logging.INFO
        fmt = root.handlers[0].formatter
        assert fmt is not None
        assert fmt._fmt == "%(asctime)s %(levelname)s %(name)s: %(message)s"
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)


# ---------- /api/stats ----------

def _local_client(monkeypatch, **env):
    """TestClient с прямым адресом 127.0.0.1 (владелец за localhost)."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return TestClient(web_app.create_app(), client=("127.0.0.1", 50000))


def test_stats_localhost_summary(monkeypatch):
    with _local_client(monkeypatch) as c:
        base = int(time.time() * 1000)  # клиентские ts (ms), живое время
        batch = [
            {"event": "page_view", "ts": base, "props": {}},
            {"event": "search_start", "ts": base + 65500, "props": {}},
            {"event": "search_done", "ts": base + 70000,
             "props": {"status": "ok", "took_ms": 1200}},
            {"event": "search_done", "ts": base + 71000,
             "props": {"status": "clarify"}},
            {"event": "verdict_hit", "ts": base + 72000, "props": {}},
            {"event": "ghost_seen", "ts": base + 73000,
             "props": {"phrase": "дип перпл кинг оф дримс"}},
            {"event": "ghost_seen", "ts": base + 74000,
             "props": {"phrase": "музыка из мадагаскара"}},
            {"event": "ghost_seen", "ts": base + 75000,
             "props": {"phrase": "дип перпл кинг оф дримс"}},
            {"event": "no_such_event", "ts": base + 76000, "props": {}},
        ]
        assert c.post("/api/events", json=batch).json()["accepted"] == 8
        r = c.get("/api/stats")
        assert r.status_code == 200
        s = r.json()
        assert s["events"]["24h"]["page_view"] == 1
        assert s["events"]["7d"]["ghost_seen"] == 3
        assert s["sessions"]["24h"] == 1  # все события одной cookie-сессии
        f = s["funnel"]["24h"]
        assert f["search_start"] == 1
        assert f["search_done"] == {"ok": 1, "clarify": 1}
        assert f["verdict_hit"] == 1 and f["verdict_miss"] == 0
        # среднее время page_view -> search_start: (base+65500-base)/1000
        assert s["avg_page_view_to_search_sec"]["24h"] == 65.5
        # доля clarify: 1 из 2 search_done
        assert s["clarify_share"]["24h"] == 0.5
        top = s["top_ghost_phrases_7d"]
        assert top[0] == {"phrase": "дип перпл кинг оф дримс", "count": 2}
        assert s["web_searches_today"] == 0  # поисков в этом тесте не было


def test_stats_forbidden_from_outside(monkeypatch):
    """Прямой адрес не localhost (дефолт testclient) — 403, без выжимки."""
    with _client(monkeypatch) as c:
        c.post("/api/events", json=[{"event": "click"}])
        r = c.get("/api/stats")
        assert r.status_code == 403
        assert "events" not in r.json()


def test_stats_avg_uses_client_envelope_ts(monkeypatch):
    """Дельта page_view -> search_start считается по клиентскому ts конверта
    (ms epoch); элемент без ts жив — сервер подставляет своё время приёма
    (в среднее не должен вносить мусора: считаем только явные ts —
    проверяем дельтой ровно 30с на валидной паре)."""
    with _local_client(monkeypatch) as c:
        base = int(time.time() * 1000)
        c.post("/api/events", json=[
            {"event": "page_view", "ts": base, "props": {}},
            {"event": "search_start", "ts": base + 30000, "props": {}},
        ])
        s = c.get("/api/stats").json()
        assert s["avg_page_view_to_search_sec"]["24h"] == 30.0


def test_ip_hash_daily_and_no_raw_ip():
    """Хеш IP зависит от дня (дневная соль) и не содержит сам IP."""
    db = web_analytics.WebEventsDB(Path("/nonexistent/web-events.db"), salt="s")
    h1 = db.ip_hash("1.2.3.4")
    assert h1 == db.ip_hash("1.2.3.4")
    assert len(h1) == 64 and "1.2.3.4" not in h1
    # другой день — другой хеш: подменяем дату средствами аналитики
    orig = web_analytics._utc_today
    try:
        web_analytics._utc_today = lambda: "2000-01-01"
        assert db.ip_hash("1.2.3.4") != h1
    finally:
        web_analytics._utc_today = orig


# ---------- SSE: локализация стадий ----------

def test_sse_stages_localized_en(monkeypatch, engine):
    """lang=en: фиксированные RU-тексты движка переведены, параметры подставлены."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    engine["stages"] = [
        ("intro", "Понял, копаю…"),
        ("intro", "Ищу: металлика, мастер оф пампец."),  # intro-формат движка
        # пул стартовых статусов движка (llm_search._START_PHRASES, этап 1
        # апгрейда пайплайна) — весь пул, локализация каждой фразы
        ("search", "Изучаю запрос…"),
        ("search", "Проверяю каталог…"),
        ("search", "Сверяю источники…"),
        ("search", "Ищу по описанию…"),
        ("search", "Собираю варианты…"),
        ("search", "Смотрю дискографии…"),
        ("search", "Фильтрую находки…"),
        ("search", "Уточняю детали…"),
        ("search", "Проверяю релизы…"),
        ("search", "Ищу совпадения…"),
        ("search", "Сопоставляю описания…"),
        ("search", "Открываю справочник…"),
        ("search", "Ищу на YouTube…"),
        ("search", "Ищу… нашёл 7"),
        ("filter", "Отобрано 5 вариантов"),
        ("filter", "Уточняю данные треков…"),
        ("rank", "Сравниваю кандидатов…"),
        ("custom", "Странная стадия"),  # непокрытый текст — как есть
    ]
    with _client(monkeypatch) as c:
        r = c.get("/api/search/stream", params={"q": "x", "lang": "en"})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    texts = [e["text"] for e in events if e["type"] == "stage"]
    assert texts == ["Got it, digging…",
                     "Searching: металлика, мастер оф пампец.",
                     "Studying the request…",
                     "Checking the catalog…",
                     "Cross-checking sources…",
                     "Searching by description…",
                     "Collecting options…",
                     "Looking through discographies…",
                     "Filtering finds…",
                     "Nailing down details…",
                     "Checking releases…",
                     "Looking for matches…",
                     "Matching descriptions…",
                     "Opening the reference…",
                     "Searching YouTube…",
                     "Searching… found 7", "Shortlisted 5 options",
                     "Refining track details…", "Comparing candidates…",
                     "Странная стадия"]
    result = events[-1]
    assert result["type"] == "result" and "remaining" in result
    assert r.headers["x-ratelimit-remaining"] == str(result["remaining"])


def test_sse_stages_ru_passthrough(monkeypatch, engine):
    """lang=ru: тексты движка идут без изменений."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    engine["stages"] = [("search", "Ищу на YouTube…"),
                        ("filter", "Отобрано 3 варианта")]
    with _client(monkeypatch) as c:
        r = c.get("/api/search/stream", params={"q": "x", "lang": "ru"})
    texts = [e["text"] for e in _parse_sse(r.text) if e["type"] == "stage"]
    assert texts == ["Ищу на YouTube…", "Отобрано 3 варианта"]


# ---------- дневной web-бюджет ----------

def test_budget_exhaustion_flag_and_stub_llm(monkeypatch, engine):
    """Потолок GLOBAL_DAILY_SEARCH_BUDGET=2: третий поиск без смены статуса,
    но с budget_exhausted и заглушкой вместо LLM (движок деградирует сам)."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, GLOBAL_DAILY_SEARCH_BUDGET="2") as c:
        b1 = c.get("/api/search", params={"q": "a"}).json()
        b2 = c.get("/api/search", params={"q": "b"}).json()
        assert "budget_exhausted" not in b1 and "budget_exhausted" not in b2
        assert b1["status"] == "ok"
        b3 = c.get("/api/search", params={"q": "c"}).json()
        assert b3["status"] == "ok"  # статус ответа не меняется
        assert b3["budget_exhausted"] is True
        # движку отдали заглушку (0 сетевых LLM-вызовов), а не настоящий клиент
        assert engine["calls"][2]["bothub_type"] == "_NoBudgetLLM"
        assert engine["calls"][0]["bothub_type"] == "BothubClient"


def test_budget_sse_pause_stage(monkeypatch, engine):
    """SSE при исчерпании: стадия про паузу ИИ-части (локализована) + флаг в result."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    with _client(monkeypatch, GLOBAL_DAILY_SEARCH_BUDGET="1") as c:
        assert "budget_exhausted" not in c.get(
            "/api/search", params={"q": "a"}).json()
        r = c.get("/api/search/stream", params={"q": "b", "lang": "en"})
    events = _parse_sse(r.text)
    stages = [e["text"] for e in events if e["type"] == "stage"]
    assert stages == ["Sorry, the daily limit is used up"]
    result = events[-1]
    assert result["type"] == "result"
    assert result["budget_exhausted"] is True
