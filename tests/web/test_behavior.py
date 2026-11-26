"""Тесты поведенческого гейта в реальном времени (web/behavior.py, волна 53).

Синтетические профили набираются напрямую через WebEventsDB.insert_events
(формат строк v2, как test_insights.py): человек (интервалы 1-5с, скролл/
клики), машина (ровные 50мс, 40 событий), пустой профиль, чистый API-скрипт
(только серверные близнецы), ротация puid при одном IP. Кеш проверяется
счётчиком вызовов _load_events (второй вердикт не читает sqlite). Без сети:
база в tmp (conftest.py), кеш модуля сбрасывается перед каждым тестом.
Соединения WebEventsDB закрывает фикстура и на упавшем тесте: живой поток
aiosqlite держит процесс pytest на выходе.
"""
import time

import pytest

from web import analytics as web_analytics
from web import behavior as web_behavior

UID_HUMAN = "c" * 32
UID_BOT = "d" * 32
SID_API = "e" * 32
UID_ROT1 = "1" * 32
UID_ROT2 = "2" * 32
IP_HASH = "f" * 64


def _row(ts, event, uid=None, ip=IP_HASH, sid="sidX", src="client"):
    """Строка v2 для insert_events (props не нужны скорингу)."""
    return (ts, sid, ip, event, "{}", uid, "sk1", None, None, None,
            src, 0, None, ts)


def _human_rows(now: float) -> list[tuple]:
    """Человек: интервалы 1.1-4.5с (цикл), полный живой набор событий
    (клики, скролл, плей, шэринг)."""
    gaps = [1.1, 2.3, 3.7, 1.9, 4.5, 2.8]
    names = ["page_view", "session_start", "click", "search_start",
             "ghost_seen", "search_done", "verdict_hit", "play_start",
             "scroll_depth", "share_click", "click", "scroll_depth"]
    rows = []
    ts = now - 120.0
    for i in range(28):
        rows.append(_row(ts, names[i % len(names)], uid=UID_HUMAN))
        ts += gaps[i % len(gaps)]
    return rows


def _machine_rows(now: float, n=40, step=0.05) -> list[tuple]:
    """Машина: ровные step-интервалы (50мс), только клики. События лежат
    в интервале [now-5, now-3]: «сейчас» для параметра now."""
    return [_row(now - 5.0 + i * step, "click", uid=UID_BOT)
            for i in range(n)]


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Кеш модуля глобальный: без сброса вердикт прошлого теста подтекал бы
    в следующий (тот же uid, тот же TTL)."""
    web_behavior.reset_cache()


@pytest.fixture
async def make_db(tmp_path):
    """Фабрика баз с гарантированным aclose() в teardown (и на упавшем
    тесте): незакрытый aiosqlite висит потоком и не даёт pytest выйти."""
    made = []

    async def _make(rows, name="behavior.db"):
        db = web_analytics.WebEventsDB(tmp_path / name, salt="s")
        made.append(db)
        if rows:
            await db.insert_events(rows)
        return db

    yield _make
    for db in made:
        await db.aclose()


@pytest.fixture
def load_counter(monkeypatch):
    """Счётчик обращений к sqlite: оборачивает _load_events, вердикт из кеша
    счётчик не трогает."""
    box = {"n": 0}
    orig = web_behavior._load_events

    async def counting(*args, **kwargs):
        box["n"] += 1
        return await orig(*args, **kwargs)

    monkeypatch.setattr(web_behavior, "_load_events", counting)
    return box


# ---------- базовые вердикты ----------

async def test_human_profile_is_ok(make_db):
    """Живой профиль: интервалы секунды, есть скролл/клики/плей -> ok
    без единственной причины."""
    db = await make_db(_human_rows(time.time()))
    v = await web_behavior.verdict(db, uid=UID_HUMAN)
    assert v["action"] == "ok"
    assert v["score"] < 0.8
    assert v["reasons"] == []


async def test_machine_50ms_tightens_with_reasons(make_db):
    """40 кликов ровно каждые 50мс -> tighten, причины названы."""
    db = await make_db(_machine_rows(time.time()))
    v = await web_behavior.verdict(db, uid=UID_BOT)
    assert v["action"] == "tighten"
    assert v["score"] >= 0.8
    joined = " ".join(v["reasons"])
    assert "short_intervals" in joined
    assert "machine_regular" in joined


async def test_empty_profile_is_ok(make_db):
    """Пустой профиль (файла БД может даже не быть) -> ok, score 0."""
    db = await make_db([])
    v = await web_behavior.verdict(db, uid=UID_HUMAN)
    assert v == {"action": "ok", "score": 0.0, "reasons": []}
    # и совсем без идентификаторов: вердикт без чтения БД
    v2 = await web_behavior.verdict(db)
    assert v2["action"] == "ok"


async def test_fast_finger_and_autoclicker_extension_stay_ok(make_db):
    """Ложные срабатывания запрещены: быстрые клики 150-360мс С джиттером
    (быстрый палец / автокликер-расширение) дают максимум high_frequency
    0.35 < порога 0.8 -> ok."""
    now = time.time()
    gaps = [0.15, 0.31, 0.22, 0.28, 0.19, 0.36]
    rows = []
    ts = now - 15.0
    for i in range(45):
        rows.append(_row(ts, "click" if i % 3 else "scroll_depth",
                         uid=UID_HUMAN))
        ts += gaps[i % len(gaps)]
    db = await make_db(rows)
    v = await web_behavior.verdict(db, uid=UID_HUMAN)
    assert v["action"] == "ok"
    assert v["score"] <= 0.5  # мог сработать только high_frequency


async def test_pure_api_script_tightens(make_db):
    """Скрипт без JS: только серверные близнецы (uid=sid), ровные 80мс.
    short + regular + no_client (+ частота) -> tighten."""
    now = time.time()
    rows = [_row(now - 5.0 + i * 0.08, "search_done", uid=SID_API,
                 sid=SID_API, src="server") for i in range(30)]
    db = await make_db(rows)
    v = await web_behavior.verdict(db, uid=SID_API)
    assert v["action"] == "tighten"
    joined = " ".join(v["reasons"])
    assert "no_client_events" in joined
    assert "short_intervals" in joined


async def test_ip_hash_profile_sees_puid_rotation(make_db):
    """Ротация puid при том же IP: вердикт по ip_hash видит все 40 событий
    через 50мс одним профилем (OR-семантика меток) -> tighten."""
    now = time.time()
    rows = []
    for i in range(40):
        uid = UID_ROT1 if i % 2 else UID_ROT2
        rows.append(_row(now - 5.0 + i * 0.05, "search_start", uid=uid))
    db = await make_db(rows)
    v = await web_behavior.verdict(db, ip_hash=IP_HASH)
    assert v["action"] == "tighten"
    assert v["score"] >= 0.8


# ---------- окно и env-пороги ----------

async def test_window_filters_old_events(make_db):
    """Машинный шторм ~30 минут назад (запас 5с от границы): вне дефолтного
    окна 10м -> ok; окно 30м видит его -> tighten."""
    base = time.time() - 30 * 60 + 10  # события уйдут в [now-1795, now-1793]
    db = await make_db(_machine_rows(base))
    v10 = await web_behavior.verdict(db, uid=UID_BOT, window_minutes=10)
    assert v10["action"] == "ok"
    v30 = await web_behavior.verdict(db, uid=UID_BOT, window_minutes=30)
    assert v30["action"] == "tighten"


async def test_threshold_env_tunes_gate(make_db, monkeypatch):
    """WEB_BEHAVIOR_TIGHTEN_SCORE=1.6: машина (score 0.9) остаётся ok."""
    monkeypatch.setenv("WEB_BEHAVIOR_TIGHTEN_SCORE", "1.6")
    db = await make_db(_machine_rows(time.time()))
    v = await web_behavior.verdict(db, uid=UID_BOT)
    assert v["action"] == "ok"
    assert 0.0 < v["score"] < 1.6  # сигналы посчитаны, порог не пробит


# ---------- кеш вердиктов ----------

async def test_cache_second_verdict_skips_db(make_db, load_counter):
    """Второй вердикт по тому же субъекту берётся из кеша: _load_events
    вызван один раз на два вызова; разные субъекты мимо кеша друг друга."""
    now = time.time()
    db = await make_db(_machine_rows(now) + _human_rows(now))
    v1 = await web_behavior.verdict(db, uid=UID_BOT)
    v2 = await web_behavior.verdict(db, uid=UID_BOT)
    assert v1["action"] == "tighten"
    assert v2 == v1  # кеш отдаёт тот же вердикт дословно
    assert load_counter["n"] == 1
    vh = await web_behavior.verdict(db, uid=UID_HUMAN)  # другой ключ
    assert vh["action"] == "ok"
    assert load_counter["n"] == 2
    again = await web_behavior.verdict(db, uid=UID_BOT)  # всё ещё в кеше
    assert again["action"] == "tighten"
    assert load_counter["n"] == 2


async def test_cache_ttl_zero_disables_caching(make_db, monkeypatch,
                                               load_counter):
    """WEB_BEHAVIOR_CACHE_TTL=0: каждый вердикт читает БД."""
    monkeypatch.setenv("WEB_BEHAVIOR_CACHE_TTL", "0")
    db = await make_db(_machine_rows(time.time()))
    await web_behavior.verdict(db, uid=UID_BOT)
    await web_behavior.verdict(db, uid=UID_BOT)
    assert load_counter["n"] == 2


async def test_cache_size_cap_evicts_oldest(make_db, monkeypatch,
                                            load_counter):
    """Потолок размера 1: второй субъект вытесняет первого, повтор первого
    снова читает БД."""
    monkeypatch.setenv("WEB_BEHAVIOR_CACHE_SIZE", "1")
    now = time.time()
    db = await make_db(_machine_rows(now) + _human_rows(now))
    await web_behavior.verdict(db, uid=UID_BOT)    # load 1, в кеше
    await web_behavior.verdict(db, uid=UID_HUMAN)  # load 2, вытеснил бота
    await web_behavior.verdict(db, uid=UID_BOT)    # load 3: снова мимо
    assert load_counter["n"] == 3


async def test_cached_verdict_is_copy_not_shared_ref(make_db, load_counter):
    """Вызывающий может мутировать результат (включая список reasons):
    кеш этого не замечает."""
    db = await make_db(_machine_rows(time.time()))
    v1 = await web_behavior.verdict(db, uid=UID_BOT)
    v1["reasons"].append("caller noise")
    v1["score"] = 99.0
    v2 = await web_behavior.verdict(db, uid=UID_BOT)
    assert v2["score"] < 1.7
    assert "caller noise" not in " ".join(v2["reasons"])
