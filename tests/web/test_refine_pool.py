"""Пул уточнения «Не то» (этап D3 плана docs/web-pipeline-upgrade-plan.md,
вариант «б» разведки test_rerank_investigation.py): веб сохраняет топ
кандидатов успешного поиска (in-process стор по msm_sid) и на refine=1
ре-ранжирует сохранённый пул движковым rerank_pool (один LLM#2, без
LLM#1 и ytsearch), а не платит полную цену «Не то».

Уровни проверки:
1. стор: после ok-поиска пул сохранён (сериализуемые дикты полей
   Candidate, максимум 20, intent рядом), unsuccessful исходы (clarify/
   blocked/degraded/empty) пул не оставляют;
2. refine=1 при живом пуле: rerank_pool вызван, search_candidates НЕ
   вызван, ответ собирается штатно (карточка ok, как у полного пути);
3. деградации: пул пуст или после исключений осталось меньше трёх,
   TTL истёк (дефолт 900с; env WEB_REFINE_POOL_TTL_SEC расширяет),
   rerank промолчал, refine без сохранённого пула, мусорный refine:
   везде честный полный поиск, без 400/429;
4. исключения: отвергнутый video_id отсутствует в пуле, переданном
   rerank; локальная копия _pool_title_keys равна движковому _title_keys
   на реальных названиях (гейт названий, паттерн проверки _ref_key);
5. фронт app.js (строчные проверки, паттерн test_front_layout.py):
   miss-ветка шлёт refine: 1, buildApiUrl кладёт его в query.
"""
import asyncio
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import (
    Candidate,
    SearchOut,
    _title_keys as engine_title_keys,
)
from services.metadata import MetadataService

VID = "aaaaaaaaaa1"  # 11 символов [A-Za-z0-9_-], как валидный exclude

_APP_JS = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"


def _sid() -> str:
    """Валидная для middleware сессия (uuid4.hex, как выдаёт cookie)."""
    return uuid.uuid4().hex


def _cand(n: int, channel: str = "Artist - Topic", title: str = None) -> Candidate:
    return Candidate(f"{VID[:10]}{n}", title or f"Artist - Track {n}",
                     channel, 200, 1000, 0.9 - n * 0.01, source="youtube")


def _ok_out(cands, intent: str = "this_track") -> SearchOut:
    return SearchOut(intent=intent, signals={}, queries=["q"], assoc=[],
                     candidates=cands, best_index=0, confidence="high")


@pytest.fixture(autouse=True)
def _clean_pool_store():
    """Стор модульный и переживает тесты: каждый стартует с чистым."""
    web_pipeline._refine_pools.clear()
    yield
    web_pipeline._refine_pools.clear()


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates (полная сигнатура движка)."""
    state = {"out": SearchOut(intent="this_track", signals={}, queries=["q"],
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
def rerank(monkeypatch):
    """Подмена rerank_pool: фиксирует пул/исключения/intent, отдаёт
    state['out'] (None по умолчанию = ранг промолчал)."""
    state = {"out": None, "calls": []}

    async def fake_rerank(description, bothub, pool, excluded_ids=None,
                          reference=None, intent=None, trace=None):
        state["calls"].append({
            "description": description,
            "pool": list(pool),
            "excluded_ids": excluded_ids,
            "reference": reference,
            "intent": intent,
        })
        return state["out"]

    monkeypatch.setattr(web_pipeline, "rerank_pool", fake_rerank)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети (как test_api.py)."""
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


# ---------- 1. стор ----------

def test_ok_search_saves_pool(client, engine, card_meta):
    """(а) успешный поиск (ok, кандидаты не пусты) оставляет пул сессии:
    сериализуемые дикты ровно тех полей, что перечислены в дизайне, не
    длиннее 20, с ts и intent исходного поиска."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)])
    r = c.get("/api/search", params={"q": "procol harum"})
    assert r.status_code == 200
    assert sid in web_pipeline._refine_pools
    # [:3]: the entry also carries ref_key/reference for the sim-pool path
    pool, ts, intent = web_pipeline._refine_pools[sid][:3]
    assert len(pool) == 5
    assert intent == "this_track"
    assert isinstance(ts, float)
    first = pool[0]
    # ref_banned / live_demoted (25.11.2026): метки демоута ранжирующего
    # хвоста, их читает мгновенный «Похожее» из пула
    assert set(first) == {"video_id", "title", "channel", "duration", "views",
                          "score", "source", "canonical_year",
                          "canonical_album", "rationale",
                          "ref_banned", "live_demoted"}
    assert first["ref_banned"] is False and first["live_demoted"] is False
    assert first["video_id"] == f"{VID[:10]}1"
    assert first["source"] == "youtube"
    assert isinstance(first["duration"], int) and isinstance(first["views"], int)
    assert isinstance(first["score"], float)


def test_pool_capped_at_20(client, engine, card_meta):
    """Длинный урожай режется до 20 кандидатов: rerank больше не читает,
    стор не распухает от одной сессии."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 31)])
    assert c.get("/api/search", params={"q": "test"}).status_code == 200
    assert len(web_pipeline._refine_pools[sid][0]) == 20


def test_unsuccessful_search_keeps_pool_empty(client, engine, card_meta):
    """Неудачные исходы пул не оставляют: clarify, blocked, degraded и
    пустой список кандидатов стартовать уточнение не с чего."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    cases = [
        SearchOut(intent="this_track", signals={}, queries=["q"], assoc=[],
                  candidates=[_cand(1)], best_index=-1, confidence="low",
                  need_clarify=True, clarify_question="какая?"),
        SearchOut(intent="this_track", signals={}, queries=["q"], assoc=[],
                  candidates=[_cand(1)], best_index=-1, confidence="low",
                  block="destructive"),
        SearchOut(intent=None, signals={}, queries=["q"], assoc=[],
                  candidates=[_cand(1)], best_index=0, confidence="low",
                  degraded=True),
        SearchOut(intent="this_track", signals={}, queries=["q"], assoc=[],
                  candidates=[], best_index=-1, confidence="low"),
    ]
    for out in cases:
        web_pipeline._refine_pools.clear()
        engine["out"] = out
        assert c.get("/api/search", params={"q": "test"}).status_code == 200
        assert sid not in web_pipeline._refine_pools, out


def test_pool_without_session_not_saved(client, engine, card_meta):
    """Пустой sid (юнит-уровень: прямой вызов без сессии) не оставляет
    записи. Через HTTP «анонимно» не бывает: middleware выдаёт msm_sid
    первому визиту, и такой свежей сессии пул пишется уже под её sid
    (следующее «Не то» этой сессии уже уточнится)."""
    web_pipeline._refine_pool_save("", _ok_out([_cand(1)]))
    assert web_pipeline._refine_pools == {}
    engine["out"] = _ok_out([_cand(1)])
    assert client.get("/api/search", params={"q": "test"}).status_code == 200
    fresh_sid = client.cookies.get("msm_sid")
    assert fresh_sid and fresh_sid in web_pipeline._refine_pools


# ---------- 2. refine=1 при живом пуле ----------

def test_refine_reranks_pool_without_full_search(client, engine, rerank,
                                                 card_meta):
    """(б) refine=1 при живом пуле: вызван ТОЛЬКО rerank_pool (полный
    search_candidates не платит за LLM#1/ytsearch), rerank получил q,
    intent пула и reference=None; ответ собирается штатно: карточка ok
    с победителем ре-ранга, как у полного пути."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)], intent="similar")
    assert c.get("/api/search", params={"q": "похожее на moby"}).status_code == 200
    engine["calls"].clear()  # посев позади: дальше смотрим только уточнение
    winner = Candidate("bbbbbbbbbb1", "Moby - Natural Blues",
                       "Moby - Topic", 250, 2000, 0.95, source="youtube")
    rerank["out"] = _ok_out([winner, _cand(2), _cand(3)], intent="similar")
    r = c.get("/api/search", params={"q": "похожее на moby", "refine": "1"})
    assert r.status_code == 200
    assert len(rerank["calls"]) == 1
    assert engine["calls"] == []  # ровно один поиск до уточнения
    assert not r.json().get("cache")  # кеш повторов refine минует
    call = rerank["calls"][0]
    assert call["description"] == "похожее на moby"
    assert call["intent"] == "similar"  # интент пула, не дефолт
    assert call["reference"] is None
    body = r.json()
    assert body["status"] == "ok"
    assert body["card"]["video_id"] == "bbbbbbbbbb1"
    assert body["card"]["title"] == "Moby - Natural Blues"
    assert body["finalists"][0]["video_id"] == "bbbbbbbbbb1"


def test_refine_rerank_silent_full_search(client, engine, rerank, card_meta):
    """rerank_pool вернул None (ранг промолчал) = полный поиск: движок
    вызван, ответ 200, пул после полного поиска обновлён."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)])
    assert c.get("/api/search", params={"q": "test"}).status_code == 200
    engine["calls"].clear()
    rerank["out"] = None
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert len(rerank["calls"]) == 1
    assert len(engine["calls"]) == 1  # полный поиск после молчания ранга
    assert r.json()["status"] == "ok"
    # пул обновлён свежим полным поиском
    assert web_pipeline._refine_pools[sid][0][0]["video_id"] == f"{VID[:10]}6"


def test_refine_rerank_error_full_search(client, engine, rerank, card_meta,
                                         monkeypatch):
    """Сбой rerank_pool (сеть/исключение) не роняет уточнение: полный
    поиск и 200, ошибка только в лог."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)])
    assert c.get("/api/search", params={"q": "test"}).status_code == 200
    engine["calls"].clear()

    async def broken_rerank(*args, **kwargs):
        raise RuntimeError("rank exploded")

    monkeypatch.setattr(web_pipeline, "rerank_pool", broken_rerank)
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(engine["calls"]) == 1


# ---------- 3. деградации ----------

def test_refine_pool_below_three_full_search(client, engine, rerank,
                                             card_meta):
    """(в) после исключений осталось меньше трёх = полный поиск:
    rerank_pool даже не вызывается, движок видит miss-параметры."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    # 3 кандидата одного артиста: excluded_artist выметает все три
    web_pipeline._refine_pools[sid] = (
        [{"video_id": f"{VID[:10]}{i}", "title": f"Artist - Track {i}",
          "channel": "Wrong - Topic", "duration": 200, "views": 1,
          "score": 0.9, "source": "youtube", "canonical_year": "",
          "canonical_album": "", "rationale": ""} for i in (1, 2, 3)],
        time.time(), "similar")
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={
        "q": "test", "refine": "1",
        "excluded_artist": "Wrong - Topic",
    })
    assert r.status_code == 200
    assert rerank["calls"] == []
    assert len(engine["calls"]) == 1
    assert engine["calls"][0]["excluded_ids"] is None
    assert r.json()["status"] == "ok"


def test_refine_pool_ttl_expired_full_search(client, engine, rerank,
                                             card_meta):
    """(г) TTL дефолта 900с истёк = полный поиск; просроченная запись
    снимается ленивой чисткой прямо на чтении (прямой вызов шва: полный
    поиск после деградации сам переписал бы пул свежими кандидатами)."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    web_pipeline._refine_pools[sid] = (_pool_dicts(5),
                                        time.time() - 901.0, "similar")
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert rerank["calls"] == []
    assert len(engine["calls"]) == 1
    # деградация отработала; пул уже свежий (полный поиск переписал)
    assert web_pipeline._refine_pools[sid][0][0]["video_id"] == f"{VID[:10]}6"
    # чистка на чтении: прямой вызов шва с просроченной записью
    sid2 = _sid()
    web_pipeline._refine_pools[sid2] = (_pool_dicts(5),
                                         time.time() - 901.0, "similar")
    pipe = client.app.state.pipeline
    out = asyncio.run(pipe._rerank_from_pool("test", sid2, None, None,
                                             None, None, False))
    assert out is None
    assert sid2 not in web_pipeline._refine_pools


def test_refine_pool_ttl_env_extends(client, engine, rerank, card_meta,
                                     monkeypatch):
    """WEB_REFINE_POOL_TTL_SEC расширяет жизнь пула: тот же возраст 901с
    при TTL 3600 ещё жив, уточнение идёт в rerank без полного поиска.
    env читается на обращении, не на импорте."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    web_pipeline._refine_pools[sid] = (_pool_dicts(5),
                                        time.time() - 901.0, "similar")
    monkeypatch.setenv("WEB_REFINE_POOL_TTL_SEC", "3600")
    winner = Candidate("bbbbbbbbbb1", "Artist - Other", "Artist - Topic",
                       200, 1000, 0.9, source="youtube")
    rerank["out"] = _ok_out([winner, _cand(2), _cand(3)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert len(rerank["calls"]) == 1
    assert engine["calls"] == []
    assert r.json()["card"]["video_id"] == "bbbbbbbbbb1"


def test_refine_ttl_env_garbage_uses_default(client, engine, rerank,
                                              card_meta, monkeypatch):
    """Мусор в WEB_REFINE_POOL_TTL_SEC тихо даёт дефолт 900с: пул
    возрастом 901с мёртв, полный поиск."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    web_pipeline._refine_pools[sid] = (_pool_dicts(5),
                                        time.time() - 901.0, "similar")
    monkeypatch.setenv("WEB_REFINE_POOL_TTL_SEC", "soon")
    engine["out"] = _ok_out([_cand(i) for i in range(6, 9)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert rerank["calls"] == []
    assert len(engine["calls"]) == 1


def test_refine_without_pool_full_search(client, engine, rerank, card_meta):
    """(е) refine=1 без сохранённого пула = полный поиск с первого раза:
    ни 400, ни 429, ни вызова rerank; после успешного исхода пул
    появляется и следующий refine уже идёт в rerank."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)])
    r = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r.status_code == 200
    assert r.status_code not in (400, 429)
    assert rerank["calls"] == []
    assert len(engine["calls"]) == 1
    assert sid in web_pipeline._refine_pools
    # второй refine по свежему пулу уже быстрый
    winner = Candidate("bbbbbbbbbb1", "Artist - Next", "Artist - Topic",
                       200, 1000, 0.9, source="youtube")
    rerank["out"] = _ok_out([winner, _cand(2), _cand(3)])
    r2 = c.get("/api/search", params={"q": "test", "refine": "1"})
    assert r2.status_code == 200
    assert len(rerank["calls"]) == 1
    assert len(engine["calls"]) == 1


def test_refine_garbage_flag_is_zero(client, engine, rerank, card_meta):
    """Мусор в refine («abc») тихо даёт 0: обычный полный поиск без
    422/400, rerank не зовётся; повтор такого же запроса честно берётся
    из кеша точных повторов (мусорный флаг ключ кеша не обходит)."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    engine["out"] = _ok_out([_cand(i) for i in range(1, 6)])
    r = c.get("/api/search", params={"q": "test", "refine": "abc"})
    assert r.status_code == 200
    assert rerank["calls"] == []
    assert len(engine["calls"]) == 1
    r2 = c.get("/api/search", params={"q": "test", "refine": "abc"})
    assert r2.status_code == 200
    assert r2.json().get("cache") is True
    assert len(engine["calls"]) == 1  # повтор из кеша, движок молчит


# ---------- 4. исключения из пула ----------

def test_refine_excluded_ids_absent_in_rerank_pool(client, engine, rerank,
                                                   card_meta):
    """(д) отвергнутые video_id отсутствуют в пуле, переданном rerank:
    вычитание до ранга, повторно показанной карточки не будет."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    web_pipeline._refine_pools[sid] = (_pool_dicts(6), time.time(), "similar")
    winner = Candidate("bbbbbbbbbb1", "Artist - Next", "Artist - Topic",
                       200, 1000, 0.9, source="youtube")
    rerank["out"] = _ok_out([winner, _cand(2), _cand(3)])
    rejected = f"{VID[:10]}2,{VID[:10]}4"
    r = c.get("/api/search", params={"q": "test", "refine": "1",
                                     "exclude": rejected})
    assert r.status_code == 200
    pool_ids = [c.video_id for c in rerank["calls"][0]["pool"]]
    assert f"{VID[:10]}2" not in pool_ids
    assert f"{VID[:10]}4" not in pool_ids
    assert len(pool_ids) == 4  # 6 минус два отвергнутых


def test_refine_excludes_artist_and_title_from_pool(client, engine, rerank,
                                                    card_meta):
    """Гейты движка в пуле: excluded_artist выметает канал минус
    « - Topic», excluded_title ловит ту же песню с другого канала
    (каналонезависимые ключи заголовка)."""
    sid = _sid()
    c = _client_with_sid(client, sid)
    pool = [
        _pool_dict_of(_cand(1, channel="Wrong - Topic")),
        _pool_dict_of(Candidate(f"{VID[:10]}2", "Bootleg - Same Song",
                                "Bootleg Chan", 200, 10, 0.5,
                                source="youtube")),
        _pool_dict_of(Candidate(f"{VID[:10]}3", "Другая песня",
                                "Artist - Topic", 200, 10, 0.5,
                                source="youtube")),
        _pool_dict_of(Candidate(f"{VID[:10]}4", "Ещё песня",
                                "Artist - Topic", 200, 10, 0.5,
                                source="youtube")),
        _pool_dict_of(Candidate(f"{VID[:10]}5", "Третья песня",
                                "Artist - Topic", 200, 10, 0.5,
                                source="youtube")),
    ]
    web_pipeline._refine_pools[sid] = (pool, time.time(), "similar")
    winner = Candidate("bbbbbbbbbb1", "Artist - Next", "Artist - Topic",
                       200, 1000, 0.9, source="youtube")
    rerank["out"] = _ok_out([winner, _cand(3), _cand(4)])
    r = c.get("/api/search", params={
        "q": "test", "refine": "1",
        "excluded_artist": "Wrong - Topic",
        "excluded_title": "Same Song (2007 Remaster)",
    })
    assert r.status_code == 200
    pool_ids = [c.video_id for c in rerank["calls"][0]["pool"]]
    assert f"{VID[:10]}1" not in pool_ids   # артист отвергнут
    assert f"{VID[:10]}2" not in pool_ids   # та же песня с другого канала
    assert pool_ids == [f"{VID[:10]}3", f"{VID[:10]}4", f"{VID[:10]}5"]


def test_pool_title_keys_copy_equals_engine():
    """Локальная копия _pool_title_keys даёт те же ключи, что движковый
    _title_keys, на реальных YouTube-названиях: расхождение = молча
    неработающий гейт названий в пуле (паттерн проверки _ref_key)."""
    titles = [
        "A Whiter Shade of Pale (2007 Remaster)",
        "PROCOL HARUM - A Whiter Shade of Pale",
        "Song [Beat-Club 1967]",
        "Artist - Track (Official Video) [HD]",
        "Кино - Группа крови",
        "Moby - Natural Blues (Official Audio)",
        "Daft Punk - Harder, Better, Faster, Stronger",
        "Track",
        "",
    ]
    for t in titles:
        assert web_pipeline._pool_title_keys(t) == engine_title_keys(t), t


# ---------- 5. фронт: miss-ветка шлёт refine=1 ----------

def test_appjs_miss_branch_sets_refine():
    """(ж) miss-ветка app.js передаёт refine: 1 в doSearch (единственный
    источник флага: ручной ввод и «Найти похожее» его не ставят)."""
    src = _app_js()
    assert src.count("refine: 1,") == 1
    # флаг стоит в miss-ветке, рядом с restartStreak
    idx = src.find("restartStreak: state.missStreak,")
    assert idx > 0
    window = src[idx:idx + 120]
    assert "refine: 1" in window


def test_appjs_build_api_url_sends_refine():
    """buildApiUrl кладёт refine=1 в query только когда флаг установлен:
    остальные вызовы (без opts.refine) параметр не несут."""
    src = _app_js()
    assert src.count("p.set('refine', '1')") == 1
    assert "if (opts.refine)" in src


def test_appjs_no_refine_comments():
    """app.js без комментариев про refine: фронтовой файл живёт по своим
    правилам (жёсткое правило этапа), только код."""
    for line in _app_js().splitlines():
        if "refine" in line:
            assert "//" not in line, line


# ---------- helpers ----------

def _pool_dicts(n: int) -> list:
    return [_pool_dict_of(_cand(i)) for i in range(1, n + 1)]


def _pool_dict_of(c: Candidate) -> dict:
    return {
        "video_id": c.video_id,
        "title": c.title,
        "channel": c.channel,
        "duration": int(c.duration or 0),
        "views": int(c.views or 0),
        "score": float(c.score or 0.0),
        "source": c.source or "youtube",
        "canonical_year": c.canonical_year or "",
        "canonical_album": c.canonical_album or "",
        "rationale": c.rationale or "",
    }


def _app_js() -> str:
    return _APP_JS.read_text(encoding="utf-8")
