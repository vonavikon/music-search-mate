"""Тесты тех-метрик (волна 45-3, web/metrics.py): /metrics за IP-гейтом
WEB_METRICS_ALLOW, маршрутные метки ТОЛЬКО шаблонами (без сырых path),
инкременты счётчиков живыми запросами, set_function-гейджи переживают
скрейп, observe-хуки не бросают. Реестр прометея глобален на процесс —
тесты сравнивают значения сэмплов до/после, а не абсолютные числа.

Волна 53: honeypot-серии (msm_honeypot_*) и порог behavior-гейта
(msm_behavior_threshold) собираются _SecurityCollector при каждом скрейпе;
сбой honeypot.snapshot() пропускает семейство, не роняя экспортёр."""
import asyncio

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, generate_latest

import web.app as web_app
from web import metrics as web_metrics


def _make_client(monkeypatch, client=("127.0.0.1", 50000), **env):
    """Приложение как в test_api.py (пустые ключи, лестница выключена),
    но с управляемым адресом клиента TestClient (гейт /metrics смотрит на
    scope['client'][0]) и произвольным env поверх."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    app = web_app.create_app()
    return TestClient(app, client=client)


def _sample_total(text: str, metric: str, **labels) -> float:
    """Значение сэмпла metric{все labels} из текста экспорта (0, если серии
    ещё нет — счётчик с метками появляется при первом инкременте)."""
    want = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    for line in text.splitlines():
        if line.startswith(metric + "{") and want in line:
            return float(line.rsplit(" ", 1)[1])
    return 0.0


# ---------- /metrics: IP-гейт ----------

def test_metrics_allowed_for_localhost(monkeypatch):
    """Дефолт WEB_METRICS_ALLOW='127.0.0.1,::1': локальный клиент видит
    экспорт; текст содержит msm_http_requests_total (после живого запроса)."""
    with _make_client(monkeypatch) as c:
        assert c.get("/api/health").status_code == 200
        r = c.get("/metrics")
    assert r.status_code == 200
    assert "msm_http_requests_total" in r.text
    assert "msm_http_request_duration_seconds" in r.text


def test_metrics_off_not_mounted(monkeypatch):
    """WEB_METRICS_ALLOW='off' — маршрут не монтируется вовсе: 404, а не 403
    (Langfuse-паттерн: выключено = не существует)."""
    with _make_client(monkeypatch, WEB_METRICS_ALLOW="off") as c:
        assert c.get("/metrics").status_code == 404


def test_metrics_empty_not_mounted(monkeypatch):
    """Пустое WEB_METRICS_ALLOW — то же «выключено» (404)."""
    with _make_client(monkeypatch, WEB_METRICS_ALLOW="") as c:
        assert c.get("/metrics").status_code == 404


def test_metrics_foreign_ip_forbidden(monkeypatch):
    """Чужой адрес (scope['client'][0] вне гейта) — 403, экспорт не отдаётся."""
    with _make_client(monkeypatch,
                      client=("203.0.113.7", 44444)) as c:
        r = c.get("/metrics")
    assert r.status_code == 403
    assert "msm_http_requests_total" not in r.text


def test_metrics_cidr_allow(monkeypatch):
    """WEB_METRICS_ALLOW поддерживает CIDR: адрес из сети — 200."""
    with _make_client(monkeypatch, WEB_METRICS_ALLOW="10.0.0.0/8",
                      client=("10.1.2.3", 44444)) as c:
        assert c.get("/metrics").status_code == 200


# ---------- счётчики: шаблоны маршрутов и рост ----------

def test_api_health_increments_requests_total(monkeypatch):
    """/api/health через TestClient растит msm_http_requests_total ровно на 1
    с route='api_health' (метод/статус в соседних метках)."""
    with _make_client(monkeypatch) as c:
        before = generate_latest(REGISTRY).decode()
        assert c.get("/api/health").status_code == 200
        after = generate_latest(REGISTRY).decode()
    b = _sample_total(before, "msm_http_requests_total",
                      route="api_health", method="get", status="200")
    a = _sample_total(after, "msm_http_requests_total",
                      route="api_health", method="get", status="200")
    assert a == b + 1


def test_route_is_template_never_raw_path(monkeypatch):
    """Запросы с query-строкой не проецируются в метку route: во всём
    экспорте ни одного '?' внутри меток msm_http_requests_total, а
    /api/search/stream матчится отдельным шаблоном (не api_search).
    Пустой q -> 400 ДО любого кеша/движка — сети нет."""
    with _make_client(monkeypatch) as c:
        c.get("/api/health?x=1&y=%20")
        assert c.get("/api/search/stream").status_code == 400
        after = generate_latest(REGISTRY).decode()
    for line in after.splitlines():
        if line.startswith("msm_http_requests_total"):
            assert "?" not in line.split(" ")[0], line
    assert _sample_total(after, "msm_http_requests_total",
                         route="api_search_stream") > 0


def test_route_name_mapping():
    """Словарь префиксов -> 12 фиксированных шаблонов (сырой path никогда)."""
    assert web_metrics.route_name("/") == "root"
    assert web_metrics.route_name("/api/health") == "api_health"
    assert web_metrics.route_name("/api/search") == "api_search"
    assert web_metrics.route_name("/api/search/stream") == "api_search_stream"
    assert web_metrics.route_name("/api/stream/abc12345678") == "api_stream"
    assert web_metrics.route_name("/api/download/abc12345678") == "api_download"
    assert web_metrics.route_name("/api/fact") == "api_fact"
    assert web_metrics.route_name("/api/lyrics") == "api_lyrics"
    assert web_metrics.route_name("/api/events") == "api_events"
    assert web_metrics.route_name("/api/stats") == "api_stats"
    assert web_metrics.route_name("/app.js") == "static"
    assert web_metrics.route_name("/api/unknown-endpoint") == "static"
    assert web_metrics.route_name("/api/searchx") == "static"


# ---------- set_function-гейджи и безопасность observe ----------

def test_set_function_gauges_survive_scrape(monkeypatch):
    """Гейджи с set_function (брейкеры, yt-dlp-счётчики) читают глобалы
    движка ТОЛЬКО при скрейпе и не роняют его; до скрейпа их существование
    ничего не вызывает (сам запрос /metrics и есть первый скрейп)."""
    with _make_client(monkeypatch) as c:
        r = c.get("/metrics")
    assert r.status_code == 200
    assert "msm_circuit_open" in r.text
    assert "msm_ytdlp_total" in r.text
    # значения 0/1 без исключений — скрейп прошёл
    assert 'msm_circuit_open{breaker="bothub"}' in r.text


def test_observe_helpers_never_raise():
    """Завет кешей для метрик: любой observe глотает свои сбои (мусорные
    метки не бросают наружу) и не требует setup/подписчиков."""
    web_metrics.observe_sse("result")
    web_metrics.observe_external("llm", "ok", 0.1)
    web_metrics.observe_stage("llm1_extract", 0.5)
    web_metrics.observe_cache("search", "hit")
    web_metrics.observe_cache(None, "hit")  # невалидная метка — молча
    web_metrics.observe_search("ok", True)
    web_metrics.observe_resolve("ok", False)
    web_metrics.observe_download("ok")
    web_metrics.observe_stream("ok", "fast")
    web_metrics.observe_prepare(0.1, "engine")
    web_metrics.observe_fact("ok", True)
    web_metrics.observe_lyrics(True, False)
    web_metrics.observe_http("root", "get", 200, 0.01)
    web_metrics.observe_search_latency("similar", 1250.0)
    web_metrics.observe_search_latency(None, 40.0)  # интент отсутствует — unknown
    web_metrics.observe_cand_batch()
    web_metrics.ytdlp_waiting_inc()
    web_metrics.ytdlp_waiting_dec()
    web_metrics.ytdlp_active_inc()
    web_metrics.ytdlp_active_dec()


def test_hooks_emit_without_subscriber_errors():
    """Нейтральные хуки движка (observability) не бросают ни с подписчиком,
    ни с падающим подписчиком — метрика не имеет права уронить сайт."""
    from services import observability as obs
    obs.emit_stage("yt_search", 0.1)
    obs.emit_external("lastfm", "ok", 0.2)
    obs.emit_gauge("ytdlp_active", 1)
    obs.emit_gauge("ytdlp_active", -1)

    def _boom(*_args):
        raise RuntimeError("subscriber is broken")

    obs.STAGE_HOOKS.append(_boom)
    try:
        obs.emit_stage("yt_search", 0.1)  # падающий подписчик не роняет хук
    finally:
        obs.STAGE_HOOKS.remove(_boom)


# ---------- латентность по интентам + живучесть тапа (этап 1 апгрейда) ----------

def test_search_latency_series_by_intent():
    """msm_search_latency_ms{intent}: гистограмма с миллисекундной решёткой
    (та же геометрия, что у _duration-соседей, до 150000 — не +Inf);
    отсутствующий интент ответа падает в unknown."""
    web_metrics.observe_search_latency("similar", 1250.0)
    web_metrics.observe_search_latency(None, 40.0)
    web_metrics.observe_search_latency("", 40.0)
    text = generate_latest(REGISTRY).decode()
    assert _sample_total(text, "msm_search_latency_ms_count",
                         intent="similar") >= 1
    assert _sample_total(text, "msm_search_latency_ms_count",
                         intent="unknown") >= 2
    # верх решётки внутри экспорта (мс, а не секунды)
    assert 'msm_search_latency_ms_bucket{intent="similar",le="150000.0"}' in text


def test_search_latency_observed_live_and_cache_hit(monkeypatch):
    """/api/search наблюдает msm_search_latency_ms{intent} и на живом поиске,
    и на кеш-хите повтора (intent несёт ответ пайплайна; запись кеша — тот же
    intent). Метки cache_hit нет: пары статусов смотрит msm_searches_total."""
    from services.llm_search import Candidate, SearchOut
    import web.pipeline as web_pipeline

    async def fake_search(description, bothub, **kw):
        return SearchOut(intent="similar", signals={}, queries=["q"], assoc=[],
                         candidates=[Candidate("abc12345678", "A - T",
                                               "A - Topic", 240, 1000, 0.9,
                                               source="youtube")],
                         best_index=0, confidence="high")

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    with _make_client(monkeypatch) as c:
        before = _sample_total(generate_latest(REGISTRY).decode(),
                               "msm_search_latency_ms_count", intent="similar")
        r1 = c.get("/api/search", params={"q": "x"})
        r2 = c.get("/api/search", params={"q": "x"})  # чистый повтор — кеш-хит
        after = _sample_total(generate_latest(REGISTRY).decode(),
                              "msm_search_latency_ms_count", intent="similar")
    assert r1.json()["status"] == "ok"
    assert r2.json().get("cache") is True
    assert after == before + 2


def test_cand_tap_deliver_counts_batches():
    """Тап очереди (web/pipeline._cand_tap_deliver) инкрементирует
    msm_cand_batches_total на каждой пачке, дошедшей до подписчика живого
    поиска; пустая пачка и пачка без слушателей не считаются. Счётчик
    безметочный — читаем _sample_value (безметочные серии, как honeypot)."""
    import web.pipeline as web_pipeline

    def _sink(cands):  # до emit-доставки тест не доходит: loop=None
        return None

    lst = web_pipeline._CandListener(frozenset({"tap-q"}), None, _sink)
    web_pipeline._tap_listeners.append(lst)
    try:
        before = _sample_value(generate_latest(REGISTRY).decode(),
                               "msm_cand_batches_total")
        web_pipeline._cand_tap_deliver(
            "tap-q", [{"video_id": "abc12345678", "title": "T",
                       "channel": "A - Topic"}])
        web_pipeline._cand_tap_deliver("tap-q", [])  # пустая — не считается
        web_pipeline._cand_tap_deliver(  # чужой запрос: слушателей нет
            "other-q", [{"video_id": "z9"}])
        after = _sample_value(generate_latest(REGISTRY).decode(),
                              "msm_cand_batches_total")
    finally:
        web_pipeline._tap_listeners.remove(lst)
    assert after == before + 1
    assert lst.batches == 1


# ---------- honeypot + behavior (волна 53, security-коллектор) ----------

def _sample_value(text: str, metric: str, **labels) -> float:
    """Значение сэмпла metric из текста экспорта, с метками ИЛИ без них
    (msm_honeypot_hits_total безметочный, в отличие от соседей-счётчиков);
    0.0, если серии нет. HELP/TYPE-строки не матчатся: у сэмпла head это
    ровно имя (или имя{метки}), без '# HELP'."""
    want = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    for line in text.splitlines():
        head, _, value = line.rpartition(" ")
        if not head or not value:
            continue
        if want:
            if head.startswith(metric + "{") and want in head:
                return float(value)
        elif head == metric:
            return float(value)
    return 0.0


def _record_honeypot_hits(*hits: tuple[str, str]) -> None:
    """record_hit-флоу как в test_honeypot.py: init в WEB_DATA_DIR (conftest
    autouse уводит в tmp), записи, close. Singleton web.honeypot один на
    процесс, счётчики чистим с обеих сторон (образец: autouse-фикстура
    test_honeypot.py), после флоу они остаются для exposition()."""
    from web import honeypot

    async def flow():
        await honeypot.init()
        for ip, path in hits:
            await honeypot.record_hit(ip, path)
        await honeypot.close()

    honeypot._reset()
    asyncio.run(flow())


def _honeypot_teardown() -> None:
    from web import honeypot
    honeypot._reset()


def test_exposition_includes_honeypot_series():
    """После record_hit exposition() содержит msm_honeypot_hits_total ==
    snapshot().hits_total и msm_honeypot_hits{path} по каждому пути."""
    from web import honeypot

    try:
        _record_honeypot_hits(("203.0.113.60", "/wp-login.php"),
                              ("203.0.113.61", "/.env"))
        snap = honeypot.snapshot()
        assert snap["hits_total"] == 2
        text = web_metrics.exposition().decode()
        assert _sample_value(text, "msm_honeypot_hits_total") == 2.0
        assert _sample_value(text, "msm_honeypot_hits",
                             path="/wp-login.php") == 1.0
        assert _sample_value(text, "msm_honeypot_hits", path="/.env") == 1.0
        # пути-приманки конечны: сырых путей в экспорте нет вовсе, серия
        # только по фактически записанным путям
        assert _sample_value(text, "msm_honeypot_hits",
                             path="/phpmyadmin/") == 0.0
    finally:
        _honeypot_teardown()


def test_honeypot_metrics_served_behind_gate(monkeypatch):
    """Живой запрос в приманку через ПОЛНОЕ приложение (роутер уже включён
    лидом): /wp-login.php -> пустой 404, /metrics за тем же IP-гейтом отдаёт
    подросшие msm_honeypot_* (коллектор читает snapshot при скрейпе)."""
    try:
        with _make_client(monkeypatch) as c:
            before = _sample_value(c.get("/metrics").text,
                                   "msm_honeypot_hits_total")
            trap = c.get("/wp-login.php")
            assert trap.status_code == 404
            assert trap.text == ""
            after = c.get("/metrics").text
        assert _sample_value(after, "msm_honeypot_hits_total") == before + 1
        assert _sample_value(after, "msm_honeypot_hits",
                             path="/wp-login.php") >= 1.0
    finally:
        _honeypot_teardown()


def test_exposition_survives_honeypot_snapshot_failure(monkeypatch):
    """honeypot.snapshot() бросил -> семейства msm_honeypot_* в экспорте
    нет вовсе (серия пропускается), но exposition() не падает и остальное
    (msm_behavior_threshold) отдаётся: метрика не роняет сайт."""
    from web import honeypot

    def _boom():
        raise RuntimeError("snapshot is broken")

    monkeypatch.setattr(honeypot, "snapshot", _boom)
    text = web_metrics.exposition().decode()
    assert "msm_honeypot" not in text
    assert "msm_behavior_threshold" in text
    assert _sample_value(text, "msm_behavior_threshold") > 0


def test_behavior_threshold_metric_follows_env(monkeypatch):
    """msm_behavior_threshold = WEB_BEHAVIOR_TIGHTEN_SCORE на момент
    exposition(): читается при каждом скрейпе и равен ДЕЙСТВУЮЩЕМУ порогу
    гейта (санитарные границы web/behavior.py), а не сырой env."""
    monkeypatch.setenv("WEB_BEHAVIOR_TIGHTEN_SCORE", "1.25")
    assert _sample_value(web_metrics.exposition().decode(),
                         "msm_behavior_threshold") == 1.25
    monkeypatch.setenv("WEB_BEHAVIOR_TIGHTEN_SCORE", "9")  # клампится в 1.7
    assert _sample_value(web_metrics.exposition().decode(),
                         "msm_behavior_threshold") == 1.7
    monkeypatch.delenv("WEB_BEHAVIOR_TIGHTEN_SCORE", raising=False)
    assert _sample_value(web_metrics.exposition().decode(),
                         "msm_behavior_threshold") == 0.8


def test_security_counters_pow_and_behavior(monkeypatch):
    """Волна 53-3 хвост: msm_pow_* и msm_behavior_tighten_total присутствуют
    и растут от реальных вызовов pow (выдача/verify); серии глотают
    исключения, экспортёр не падает."""
    import asyncio
    import hashlib
    from prometheus_client import REGISTRY
    from web import pow as web_pow

    monkeypatch.setenv("WEB_POW_BITS", "8")

    def _solve(ch):
        n = 0
        while n < 300000:
            h = hashlib.sha256(f"{ch['salt']}:{n}".encode()).hexdigest()
            if int(h, 16) < (1 << (256 - ch["bits"])):
                return n
            n += 1
        return None

    async def _flow():
        web_pow._reset()
        await web_pow.init()
        ch = await web_pow.issue("10.9.9.9")
        n = _solve(ch)
        assert n is not None
        await web_pow.verify("10.9.9.8", f"{ch['salt']}:{n + 1}")  # неверный
        return await web_pow.verify("10.9.9.9", f"{ch['salt']}:{n}")

    assert asyncio.run(_flow()) is True
    text = web_metrics.exposition()
    if isinstance(text, bytes):
        text = text.decode()
    for name in ("msm_pow_issued_total", "msm_pow_verified_total",
                 "msm_pow_rejected_total", "msm_behavior_tighten_total"):
        assert name in text
    assert REGISTRY.get_sample_value("msm_pow_issued_total") >= 1
    assert REGISTRY.get_sample_value("msm_pow_verified_total") >= 1
    assert REGISTRY.get_sample_value("msm_pow_rejected_total") >= 1
