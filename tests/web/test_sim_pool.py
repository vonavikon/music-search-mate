"""Мгновенный путь «Похожее» из пула (зеркало bot/handler.py::
_try_sim_from_pool): ok-поиск отдаёт фронту reference (артист/трек
референса similar-поиска) и сохраняет его рядом с пулом сессии;
повторное «Похожее» с тем же референсом (sim_ref_artist) в окне
WEB_REFINE_POOL_TTL_SEC (дефолт 900с = окно бота _SIM_REUSE_WINDOW) берёт
ПЕРВОГО непоказанного кандидата пула без LLM#1/ytsearch/ранга (2-3с
обогащения карточки вместо 25-38с полного поиска).

Уровни проверки:
1. reference в ok-ответе и в сторе пула: с референсом -> дикт {artist,
   track} в ответе и (pool, ts, intent, ref_key, reference) в сторе;
   без референса -> поля нет, ref_key "" (путь никогда не сработает);
2. pool-hit: тот же артист + exclude показанного -> ok мгновенно,
   search_candidates НЕ вызван второй раз, sim_pool=true, reference
   волны в ответе, finalists/reasoning не выдумываются, счётчик
   msm_sim_pool_hits_total растёт; сверка по _ref_key (регистр/края);
   волна идёт по пулу дальше (кандидат 3 после 2), пул не перезаписывается;
3. деградации в честный полный поиск (не ошибка, без 400/429): другой
   артист, TTL 900с истёк (запись снимается ленивой чисткой), пул
   исчерпан (все id в exclude), sim_ref_artist пуст, старая 3-элементная
   запись стора без референса, мусорный sim_ref_artist (sanitize);
4. метки демоута ранжирующего хвоста (25.11.2026): референс поиска лежит
   в конце пула с высоким баллом и не выдаётся следующим никогда, live-версия
   выдаётся только когда студийных непоказанных не осталось; метки ездят
   туда-обратно (_pool_dict/_pool_cand), записи стора без меток читаются
   как обычные.
"""
import asyncio
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetadataService

VID = "aaaaaaaaaa1"  # 11 символов [A-Za-z0-9_-], как валидный exclude

REF = {"artist": "Moby", "track": "Natural Blues"}


def _sid() -> str:
    """Валидная для middleware сессия (uuid4.hex, как выдаёт cookie)."""
    return uuid.uuid4().hex


def _vid(n: int) -> str:
    return f"{VID[:10]}{n}"


def _cand(n: int, channel: str = "Artist - Topic") -> Candidate:
    return Candidate(_vid(n), f"Artist - Track {n}", channel,
                     200, 1000, 0.9 - n * 0.01, source="youtube")


def _ok_out(cands, intent: str = "similar",
            reference: dict | None = None) -> SearchOut:
    return SearchOut(intent=intent, signals={}, queries=["q"], assoc=[],
                     candidates=cands, best_index=0, confidence="high",
                     reference=reference or {})


@pytest.fixture(autouse=True)
def _clean_pool_store():
    """Стор модульный и переживает тесты: каждый стартует с чистого."""
    web_pipeline._refine_pools.clear()
    yield
    web_pipeline._refine_pools.clear()


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates (полная сигнатура движка); счётчик
    calls = платил ли полный поиск."""
    state = {"out": SearchOut(intent="similar", signals={}, queries=["q"],
                              assoc=[], candidates=[], best_index=-1,
                              confidence="high"),
             "calls": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          restart_streak=0, on_progress=None,
                          metadata_svc=None, trace=None):
        state["calls"].append({
            "description": description,
            "excluded_ids": excluded_ids,
        })
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети (как test_api.py / test_refine_pool.py)."""
    state = {"meta": None}

    async def fake_resolve(self, info, video_id):
        return state["meta"]

    monkeypatch.setattr(MetadataService, "resolve", fake_resolve)
    return state


@pytest.fixture
def client(monkeypatch):
    """Приложение без ключей и с выключенной лестницей лимитов."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    with TestClient(web_app.create_app()) as c:
        yield c


def _client_with_sid(client, sid: str) -> TestClient:
    client.cookies.set("msm_sid", sid)
    return client


def _seed_sim_pool(c, engine, n: int = 5, q: str = "похожее на moby") -> str:
    """Полный ok-поиск с референсом Moby: пул сессии записан, победитель
    (кандидат 1) показан. q варьируется тестами с повторным посевом: чистый
    поиск без miss-параметров кешируется, одинаковый q взял бы кеш-хит и
    пул не написал бы вовсе."""
    sid = _sid()
    client = _client_with_sid(c, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, n + 1)], reference=REF)
    assert client.get("/api/search", params={"q": q}).status_code == 200
    assert sid in web_pipeline._refine_pools
    return sid


# ---------- 1. reference в ответе и в сторе ----------

def test_ok_response_carries_reference(client, engine, card_meta):
    """ok-поиск с референсом отдаёт reference {artist, track} фронту
    (бот хранит out.reference в сторе, веб теперь в JSON); без референса
    поля нет, как раньше. Пул сохранён 5-кортежем: ref_key референса
    и дикт для ответа рядом с pool/ts/intent."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)], reference=REF)
    r = c.get("/api/search", params={"q": "похожее на moby"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["reference"] == {"artist": "Moby", "track": "Natural Blues"}
    pool, ts, intent, ref_key, ref = web_pipeline._refine_pools[sid]
    assert len(pool) == 5
    assert intent == "similar"
    assert isinstance(ts, float)
    assert ref_key == web_pipeline._ref_key("Moby")
    assert ref == {"artist": "Moby", "track": "Natural Blues"}
    # поиск без референса: поля в ответе нет, ключ пула "" (путь выключен)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)],
                            intent="this_track")
    r2 = c.get("/api/search", params={"q": "procol harum"})
    assert r2.status_code == 200
    assert "reference" not in r2.json()
    entry = web_pipeline._refine_pools[sid]
    assert entry[3] == "" and entry[4] is None


def test_build_response_reference_only_on_ok():
    """Юнит-контракт build_response: reference только у ok (победитель
    показан, фронт хранит референс волны); pick_list/clarify без карточки
    референс не несут, даже если движок его вернул."""
    out = _ok_out([_cand(1)], reference=REF)
    assert web_pipeline.build_response(out)["reference"] == REF
    out = SearchOut(intent="similar", signals={}, queries=["q"], assoc=[],
                    candidates=[_cand(1)], best_index=-1, confidence="low",
                    reference=REF)
    assert "reference" not in web_pipeline.build_response(out)


# ---------- 2. pool-hit ----------

def test_sim_pool_hit_without_full_search(client, engine, card_meta):
    """(а) повторное «Похожее» тем же артистом + exclude показанного id:
    ok мгновенно из пула, search_candidates НЕ вызван (мок-счётчик пуст),
    sim_pool=true, reference волны в ответе, intent/confidence из пула,
    finalists/reasoning не выдуманы, кеш повторов минован, счётчик
    msm_sim_pool_hits_total вырос на 1."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()  # посев позади: дальше смотрим только волну
    before = REGISTRY.get_sample_value("msm_sim_pool_hits_total") or 0.0
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": _vid(1),  # показанная карточка-победитель
    })
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["sim_pool"] is True
    assert body["card"]["video_id"] == _vid(2)  # ПЕРВЫЙ непоказанный
    assert body["card"]["title"] == "Artist - Track 2"
    assert body["reference"] == {"artist": "Moby", "track": "Natural Blues"}
    assert body["intent"] == "similar"   # интент пула
    assert body["confidence"] == "medium"  # в пуле не хранится
    assert "finalists" not in body and "reasoning" not in body
    assert not body.get("cache")  # кеш повторов запрос миновал
    assert engine["calls"] == []   # движок молчал: выдача бесплатна
    after = REGISTRY.get_sample_value("msm_sim_pool_hits_total") or 0.0
    assert after == before + 1


def test_sim_pool_hit_ref_key_normalized(client, engine, card_meta):
    """Сверка референса через _ref_key, как у бота: регистр, края и «ё»
    не ломают попадание («  MOBY  » тем же пулом матчится)."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "  MOBY ",
        "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert r.json()["sim_pool"] is True
    assert engine["calls"] == []


def test_sim_pool_wave_walks_candidates(client, engine, card_meta):
    """Волна продолжается: второй и третий «Похожее» идут по тому же пулу
    (кандидаты 2 и 3), пул выдачей НЕ перезаписывается (ts не двигается):
    показанное копится в exclude фронта, стор остаётся от посева."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    ts_before = web_pipeline._refine_pools[sid][1]
    r2 = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": f"{_vid(1)},{_vid(2)}",
    })
    assert r2.json()["card"]["video_id"] == _vid(3)
    r3 = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": ",".join(_vid(i) for i in (1, 2, 3)),
    })
    assert r3.json()["card"]["video_id"] == _vid(4)
    assert engine["calls"] == []
    assert web_pipeline._refine_pools[sid][1] == ts_before


# ---------- 3. деградации в полный поиск ----------

def test_sim_pool_other_artist_full_search(client, engine, card_meta):
    """(б) другой референс: нужен настоящий поиск соседей, пул Moby
    не подходит; движок вызван, sim_pool в ответе нет."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    engine["out"] = _ok_out([_cand(i, channel="Daft Punk - Topic")
                             for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на daft punk", "sim_ref_artist": "Daft Punk",
        "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1


def test_sim_pool_ttl_expired_full_search(client, engine, card_meta):
    """(в) окно 900с истекло: полный поиск; просроченная запись снимается
    ленивой чисткой на чтении (прямой вызов шва, паттерн refine-тестов)."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    pool, ts, intent, ref_key, ref = web_pipeline._refine_pools[sid]
    web_pipeline._refine_pools[sid] = (pool, time.time() - 901.0,
                                       intent, ref_key, ref)
    engine["calls"].clear()
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1
    # деградация отработала; пул уже свежий (полный поиск переписал)
    assert web_pipeline._refine_pools[sid][0][0]["video_id"] == _vid(6)
    # чистка на чтении: прямой вызов шва со старой записью
    sid2 = _seed_sim_pool(client, engine, q="похожее на moby снова")
    entry = web_pipeline._refine_pools[sid2]
    web_pipeline._refine_pools[sid2] = (entry[0], time.time() - 901.0,
                                        entry[2], entry[3], entry[4])
    pipe = client.app.state.pipeline
    out = asyncio.run(pipe._sim_from_pool(sid2, "Moby", {_vid(1)}, "ru"))
    assert out is None
    assert sid2 not in web_pipeline._refine_pools


def test_sim_pool_exhausted_full_search(client, engine, card_meta):
    """(г) пул исчерпан: все video_id в exclude, показывать нечего ->
    полный поиск (новый сосед берёт свою волну)."""
    sid = _seed_sim_pool(client, engine, n=3)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": ",".join(_vid(i) for i in (1, 2, 3)),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1


def test_sim_pool_empty_param_path_off(client, engine, card_meta):
    """(д) sim_ref_artist пуст: путь выключен, обычный полный поиск
    (пул при этом жив; только никто не спросил из него)."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на moby", "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1


def test_sim_pool_garbage_param_full_search(client, engine, card_meta):
    """(е) мусорный sim_ref_artist (C0-управление + Unicode-Cf) не валит
    запрос: sanitize вычищает до пустоты, путь выключен, полный поиск,
    без 400/422; референс с мусором вокруг имени чистится до имени."""
    sid = _seed_sim_pool(client, engine)
    c = _client_with_sid(client, sid)
    engine["calls"].clear()
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "\x00\x1f\u200b",
        "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1
    # имя с мусором вокруг: чистка сохраняет имя, попадание работает
    r2 = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "\x00Mo\u200bby\x1f",
        "exclude": _vid(1),
    })
    assert r2.status_code == 200
    assert r2.json()["sim_pool"] is True


def test_sim_pool_old_tuple_record_full_search(client, engine, card_meta):
    """Совместимость стора: старая 3-элементная запись (без ref_key и
    reference) не роняет путь и в него не попадает: честный полный
    поиск, без исключений о длине кортежа."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    web_pipeline._refine_pools[sid] = (
        [{"video_id": _vid(i), "title": f"Artist - Track {i}",
          "channel": "Artist - Topic", "duration": 200, "views": 1,
          "score": 0.9, "source": "youtube", "canonical_year": "",
          "canonical_album": "", "rationale": ""} for i in (1, 2, 3)],
        time.time(), "similar")
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": _vid(1),
    })
    assert r.status_code == 200
    assert "sim_pool" not in r.json()
    assert len(engine["calls"]) == 1


# ---------- 4. метки демоута: референс и live не становятся «следующим» ----------

def _tagged(n: int, **tags) -> Candidate:
    """Кандидат с метками хвоста ранжирования движка (Candidate.ref_banned /
    live_demoted) и высоким баллом: бан и демоут двигают позицию, не балл."""
    c = _cand(n)
    for key, value in tags.items():
        setattr(c, key, value)
    return c


def test_pool_dict_round_trip_keeps_demotion_tags():
    """Метрики ездят через стор пула; у обычного кандидата обе False;
    запись стора без ключей (старая) читается как «не демоут»."""
    c = _tagged(7, ref_banned=True, live_demoted=True)
    back = web_pipeline._pool_cand(web_pipeline._pool_dict(c))
    assert back.ref_banned is True and back.live_demoted is True
    plain = web_pipeline._pool_dict(_cand(1))
    assert plain["ref_banned"] is False and plain["live_demoted"] is False
    old = {k: v for k, v in plain.items() if k not in ("ref_banned", "live_demoted")}
    restored = web_pipeline._pool_cand(old)
    assert restored.ref_banned is False and restored.live_demoted is False


def test_sim_pool_never_answers_with_the_reference(client, engine, card_meta):
    """(а) в пуле остались только референсы: до правки путь выдавал трек
    референса следующим («похожее на X» показывало сам X, петля из жалобы
    владельца 24.11). Теперь честный полный поиск, движок вызван."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out(
        [_cand(1), _cand(2), _tagged(9, ref_banned=True)], reference=REF)
    assert c.get("/api/search", params={"q": "похожее на moby"}).status_code == 200
    assert [d["ref_banned"] for d in web_pipeline._refine_pools[sid][0]] == [False, False, True]
    engine["calls"].clear()
    engine["out"] = _ok_out([_cand(i, channel="Daft Punk - Topic")
                             for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": ",".join(_vid(i) for i in (1, 2)),
    })
    assert r.status_code == 200
    body = r.json()
    assert "sim_pool" not in body
    assert body["card"]["video_id"] != _vid(9)
    assert len(engine["calls"]) == 1


def test_sim_pool_skips_reference_between_shown(client, engine, card_meta):
    """(б) референс стоит в пуле раньше непоказанного обычного кандидата:
    следующим идёт обычный, без полного поиска."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(1), _tagged(9, ref_banned=True), _cand(2)],
                            reference=REF)
    assert c.get("/api/search", params={"q": "похожее на moby"}).status_code == 200
    engine["calls"].clear()
    r = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby", "exclude": _vid(1),
    })
    body = r.json()
    assert body["sim_pool"] is True and body["card"]["video_id"] == _vid(2)
    assert engine["calls"] == []


def test_sim_pool_live_only_when_no_studio_left(client, engine, card_meta):
    """(в) live-версия с баллом выше студийной не выдаётся, пока в пуле есть
    непоказанные студийные; когда их не осталось, отдаётся (оговорка
    владельца: live выдаётся, только когда студийной записи нет)."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    live = _tagged(8, live_demoted=True)
    live.score = 0.95
    engine["out"] = _ok_out([_cand(1), live, _cand(2)], reference=REF)
    assert c.get("/api/search", params={"q": "похожее на moby"}).status_code == 200
    engine["calls"].clear()
    first = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby", "exclude": _vid(1),
    }).json()
    assert first["sim_pool"] is True and first["card"]["video_id"] == _vid(2)
    second = c.get("/api/search", params={
        "q": "похожее на moby", "sim_ref_artist": "Moby",
        "exclude": ",".join(_vid(i) for i in (1, 2)),
    }).json()
    assert second["sim_pool"] is True and second["card"]["video_id"] == _vid(8)
    assert engine["calls"] == []
