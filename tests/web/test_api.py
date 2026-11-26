"""Тесты веб-API (tests/web/). Без сети: движок и метаданные замоканы."""
import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut


def _cand(vid="abc12345678", title="Artist - Track", channel="Artist - Topic",
          duration=240, views=1000, score=0.9, source="youtube",
          year="", album=""):
    return Candidate(vid, title, channel, duration, views, score,
                     source=source, canonical_year=year, canonical_album=album)


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates: записывает аргументы, возвращает заготовленный SearchOut."""
    state = {"out": _out(), "raise": None, "calls": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          on_progress=None, metadata_svc=None, trace=None):
        state["calls"].append({
            "description": description,
            "context": context,
            "excluded_ids": excluded_ids,
            "metadata_svc": metadata_svc,
        })
        if state["raise"] is not None:
            raise state["raise"]
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Подмена каскада карточки (Last.fm/iTunes): без сети."""
    state = {"meta": None}

    async def fake_resolve(self, info, video_id):
        return state["meta"]

    monkeypatch.setattr("services.metadata.MetadataService.resolve", fake_resolve)
    return state


@pytest.fixture
def client(monkeypatch):
    """Приложение с пустыми ключами (детерминированный /api/health) и без рейт-лимитов."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    # вся лестница выключена: дефолты 3/ч (стандарт «3 запроса максимум»)
    # мешали бы тестам с несколькими разными поисками
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    with TestClient(app) as c:
        yield c


# ---------- /api/health ----------

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["llm"] is False   # BOTHUB_API_KEY пуст
    assert body["lastfm"] is False


def test_health_llm_flag(monkeypatch, engine, card_meta):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "some-key")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    with TestClient(web_app.create_app()) as c:
        body = c.get("/api/health").json()
    assert body["llm"] is True and body["lastfm"] is False


# ---------- /api/search: маппинг статусов ----------

def test_search_ok(client, engine, card_meta):
    engine["out"] = _out(candidates=[_cand(year="1998", album="Debut")], best_index=0)
    r = client.get("/api/search", params={"q": "французский рэп 90х"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["confidence"] == "high"
    assert body["intent"] == "this_track"
    assert body["question"] == "" and body["picks"] == []
    card = body["card"]
    assert card["video_id"] == "abc12345678"
    assert card["duration"] == 240 and card["views"] == 1000
    assert card["score"] == 0.9 and card["source"] == "youtube"
    assert card["year"] == "1998" and card["album"] == "Debut"
    # enrichment не дал artist -> канал без "- Topic"; artwork -> ytimg fallback
    assert card["artist"] == "Artist"
    assert card["artwork_url"] == "https://i.ytimg.com/vi/abc12345678/hqdefault.jpg"
    assert isinstance(body["took_ms"], int) and body["took_ms"] >= 0
    # новые поля анимации: единственный кандидат -> finalists длины 1 (победитель)
    assert len(body["finalists"]) == 1
    assert body["finalists"][0]["video_id"] == card["video_id"]
    assert body["reasoning"]["queries"] == ["q"]
    assert body["reasoning"]["intent"] == "this_track"


def test_search_ok_with_meta(client, engine, card_meta):
    card_meta["meta"] = MetaOut(artist="Fonky Family", track="Mystère",
                                album="Si Dieu Veut", year="1998",
                                bio="Французская рэп-группа из Марселя. " * 30,
                                artwork_url="https://itunes/x600.jpg")
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    body = client.get("/api/search", params={"q": "mystere"}).json()
    card = body["card"]
    assert card["artist"] == "Fonky Family"
    assert card["artwork_url"] == "https://itunes/x600.jpg"
    assert card["album"] == "Si Dieu Veut" and card["year"] == "1998"
    # в.27, п.8 владельца: потолок bio поднят 600 -> 900 (+300; в.19 было 240);
    # в.38, п.6: био режется по границе предложения - строка из «...Марселя. »*30
    # кончается на целой точке (без «…»; здесь 25 полных предложений, 874 симв.);
    # словный фолбэк + «…» остаётся страховкой патологического одного
    # гигантского предложения. Био здесь русское — перевода не требуется
    # (BOTHUB_API_KEY пуст, да и текст не англ.)
    assert len(card["bio"]) <= 901 and card["bio"].endswith((".", "…"))


def test_search_clarify(client, engine, card_meta):
    engine["out"] = _out(need_clarify=True, clarify_question="Похожее на что?")
    body = client.get("/api/search", params={"q": "похожее"}).json()
    assert body["status"] == "clarify"
    assert body["question"] == "Похожее на что?"
    assert body["card"] is None and body["picks"] == []


def test_search_blocked(client, engine, card_meta):
    engine["out"] = _out(block="drugs")
    body = client.get("/api/search", params={"q": "как приготовить"}).json()
    assert body["status"] == "blocked"
    assert body["card"] is None and body["question"] == ""


def test_search_degraded(client, engine, card_meta):
    engine["out"] = _out(candidates=[_cand(vid=f"v{i}") for i in range(12)],
                         best_index=0, degraded=True, confidence="low")
    body = client.get("/api/search", params={"q": "beatles"}).json()
    assert body["status"] == "degraded"
    assert body["card"] is None
    assert len(body["picks"]) == 8  # максимум 8
    assert set(body["picks"][0]) == {"video_id", "title", "channel", "duration", "artwork_url"}
    # анимационные поля — только для ok/pick_list; в degraded их нет
    assert "finalists" not in body and "reasoning" not in body


def test_search_empty(client, engine, card_meta):
    engine["out"] = _out(candidates=[], best_index=-1)
    body = client.get("/api/search", params={"q": "несуществующий трек"}).json()
    assert body["status"] == "empty"
    assert body["card"] is None and body["picks"] == []


def test_search_pick_list(client, engine, card_meta):
    engine["out"] = _out(candidates=[_cand(vid=f"p{i}", score=0.3) for i in range(10)],
                         best_index=-1)
    body = client.get("/api/search", params={"q": "российская электроника"}).json()
    assert body["status"] == "pick_list"
    assert body["card"] is None
    assert len(body["picks"]) == 8


# ---------- finalists / reasoning (материал анимации перебора обложек) ----------

def test_search_ok_finalists_order_and_max3(client, engine, card_meta):
    """Победитель ПЕРВЫМ, затем 2 сильнейших остальных по убыванию score; максимум 3."""
    engine["out"] = _out(candidates=[
        _cand(vid="a0", score=0.7),
        _cand(vid="a1", score=0.95),
        _cand(vid="a2", score=0.9),   # победитель — не самый высокий score в списке
        _cand(vid="a3", score=0.6),
    ], best_index=2)
    body = client.get("/api/search", params={"q": "metallica"}).json()
    assert body["status"] == "ok"
    finals = body["finalists"]
    # победитель a2, затем остальные по score: a1 (0.95), a0 (0.7); a3 (0.6) отброшен
    assert [f["video_id"] for f in finals] == ["a2", "a1", "a0"]
    assert all(set(f) == {"video_id", "title", "channel", "artwork_url"} for f in finals)
    assert finals[0]["artwork_url"] == "https://i.ytimg.com/vi/a2/hqdefault.jpg"


def test_search_ok_finalists_single_candidate(client, engine, card_meta):
    """Ровно 1 кандидат -> finalists длины 1 (фронт пропустит перебор)."""
    engine["out"] = _out(candidates=[_cand(vid="only1")], best_index=0)
    body = client.get("/api/search", params={"q": "one"}).json()
    assert len(body["finalists"]) == 1
    assert body["finalists"][0]["video_id"] == "only1"


def test_search_ok_finalists_artwork_cascade(client, engine, card_meta):
    """Обложка финалистов — тем же каскадом, что card: meta у победителя, ytimg у остальных."""
    card_meta["meta"] = MetaOut(artist="Metallica", track="One", album="", year="",
                                bio="", artwork_url="https://itunes/x600.jpg")
    engine["out"] = _out(candidates=[_cand(vid="w0"), _cand(vid="w1", score=0.5)],
                         best_index=0)
    body = client.get("/api/search", params={"q": "one"}).json()
    finals = body["finalists"]
    assert finals[0]["artwork_url"] == "https://itunes/x600.jpg"
    assert finals[1]["artwork_url"] == "https://i.ytimg.com/vi/w1/hqdefault.jpg"


def test_search_ok_reasoning_fields(client, engine, card_meta):
    """reasoning: первые 4 queries, intent, verdict из out.verdict."""
    engine["out"] = _out(candidates=[_cand()], best_index=0,
                         queries=[f"q{i}" for i in range(6)],
                         verdict="Master of Puppets — трек Metallica, 1986.")
    body = client.get("/api/search", params={"q": "metallica"}).json()
    r = body["reasoning"]
    assert r["queries"] == ["q0", "q1", "q2", "q3"]
    assert r["intent"] == "this_track"
    assert r["verdict"] == "Master of Puppets — трек Metallica, 1986."


def test_search_ok_reasoning_verdict_fallback_rationale(client, engine, card_meta):
    """verdict пуст -> rationale победителя (Candidate.rationale)."""
    winner = _cand(vid="b0")
    winner.rationale = "точное совпадение трека"
    engine["out"] = _out(candidates=[winner, _cand(vid="b1", score=0.4)], best_index=0)
    body = client.get("/api/search", params={"q": "x"}).json()
    assert body["reasoning"]["verdict"] == "точное совпадение трека"


def test_search_ok_reasoning_verdict_empty_string(client, engine, card_meta):
    """Нет ни verdict, ни rationale -> пустая строка (не null); intent=None -> ''.

    Второй запрос — ДРУГОЙ текст: повтор того же q теперь вышел бы из кеша
    поиска (web/search_cache.py) и не увидел подмену intent."""
    engine["out"] = _out(candidates=[_cand()], best_index=0)
    body = client.get("/api/search", params={"q": "x"}).json()
    v = body["reasoning"]["verdict"]
    assert v == "" and isinstance(v, str)
    engine["out"] = _out(candidates=[_cand()], best_index=0, intent=None)
    body = client.get("/api/search", params={"q": "y"}).json()
    assert body["reasoning"]["intent"] == ""


def test_search_pick_list_reasoning_no_finalists(client, engine, card_meta):
    """pick_list: reasoning есть (queries/intent), finalists нет — победителя нет."""
    engine["out"] = _out(candidates=[_cand(vid=f"p{i}", score=0.3) for i in range(10)],
                         best_index=-1,
                         queries=[f"q{i}" for i in range(5)])
    body = client.get("/api/search", params={"q": "электроника"}).json()
    assert body["status"] == "pick_list"
    assert body["reasoning"]["queries"] == ["q0", "q1", "q2", "q3"]
    assert body["reasoning"]["intent"] == "this_track"
    assert body["reasoning"]["verdict"] == ""  # победителя нет -> rationale не от кого взять
    assert "finalists" not in body


def test_search_soundcloud_no_ytimg(client, engine, card_meta):
    engine["out"] = _out(candidates=[_cand(source="soundcloud", vid="sc-1")], best_index=0)
    body = client.get("/api/search", params={"q": "sc track"}).json()
    assert body["card"]["artwork_url"] == ""  # ytimg для soundcloud не подходит


# ---------- clean_title: маркетинговые хвосты YouTube в названиях ----------

def test_clean_title_strips_marketing_suffixes():
    """Живой пример владельца с карточки: «Modjo - Chillin' (Official Video)».

    Видеометки в круглых и квадратных скобках в конце названия вырезаются
    регистронезависимо."""
    cases = [
        ("Modjo - Chillin' (Official Video)", "Modjo - Chillin'"),
        ("Modjo - Chillin' (Official Music Video)", "Modjo - Chillin'"),
        ("X [Official Video]", "X"),
        ("X (Official Audio)", "X"),
        ("X (Audio)", "X"),
        ("X (Lyric Video)", "X"),
        ("X (Official Visualizer)", "X"),
        ("X (Visualizer)", "X"),
        ("X (HD)", "X"),
        ("X (4K)", "X"),
        ("X (Official Video/Lyric)", "X"),
        ("X (Vertical Video)", "X"),
        ("X (official video)", "X"),   # регистр неважен
    ]
    for raw, clean in cases:
        assert web_pipeline.clean_title(raw) == clean, raw


def test_clean_title_keeps_content_suffixes():
    """Содержательные пометки — НЕ маркетинг: остаются в названии."""
    keeps = [
        "X (Remastered 2011)",
        "X (Remastered)",
        "X (Live)",
        "X (Live at Wembley 1990)",
        "X (Deluxe)",
        "X (Extended)",
        "X (2011 Remaster)",
        "X (Bonus Track)",
        "X (Deluxe Edition)",
        # маркетинг не в конце: за ним содержательная пометка — не трогаем
        "X (HD) (Live)",
    ]
    for title in keeps:
        assert web_pipeline.clean_title(title) == title, title


def test_clean_title_chains_whitespace_and_empty():
    """Цепочки суффиксов срезаются до корня; пробелы чистятся; название
    целиком из суффикса — вернуть исходное, а не пустоту."""
    assert web_pipeline.clean_title("Y [Official Audio] (HD)") == "Y"
    assert web_pipeline.clean_title("Y (Official Video)  (4K)") == "Y"
    assert web_pipeline.clean_title("  Y   (Visualizer) ") == "Y"  # края + двойные
    assert web_pipeline.clean_title("Artist -  Double  Space (Visualizer)") == \
        "Artist - Double Space"
    assert web_pipeline.clean_title("(Official Video)") == "(Official Video)"
    assert web_pipeline.clean_title("") == ""


def test_clean_title_russian_safe():
    """Русские названия без видеометок не меняются вовсе."""
    assert web_pipeline.clean_title("Кино - Группа крови") == "Кино - Группа крови"
    assert web_pipeline.clean_title("Земфира - Прогулка (Live)") == \
        "Земфира - Прогулка (Live)"
    assert web_pipeline.clean_title("Би-2 - Полковнику никто не пишет (Official Video)") == \
        "Би-2 - Полковнику никто не пишет"


def test_search_titles_cleaned_in_card_picks_finalists(client, engine, card_meta):
    """Замечание владельца «названия порой кривые»: чистые title во всех
    местах показа — card, finalists (ok) и picks (pick_list); канал не трогаем."""
    engine["out"] = _out(candidates=[
        _cand(vid="m0", title="Modjo - Chillin' (Official Video)"),
        _cand(vid="m1", title="Modjo - Lady (Hear Me Tonight) (Official Music Video)",
              score=0.5),
    ], best_index=0)
    body = client.get("/api/search", params={"q": "modjo chilling"}).json()
    assert body["status"] == "ok"
    assert body["card"]["title"] == "Modjo - Chillin'"
    assert [f["title"] for f in body["finalists"]] == \
        ["Modjo - Chillin'", "Modjo - Lady (Hear Me Tonight)"]
    assert body["card"]["channel"] == "Artist - Topic"  # канал как был
    # pick_list — те же чистые названия в picks
    engine["out"] = _out(candidates=[
        _cand(vid="p1", title="X (Official Audio)"), _cand(vid="p2")], best_index=-1)
    body = client.get("/api/search", params={"q": "другой запрос"}).json()
    assert body["status"] == "pick_list"
    assert body["picks"][0]["title"] == "X"
    assert body["picks"][1]["title"] == "Artist - Track"


# ---------- прокидывание параметров в движок ----------

def test_search_exclude_and_context(client, engine, card_meta):
    engine["out"] = _out(candidates=[], best_index=-1)
    # exclude — только 11-символьные video_id (волна 27): фронт шлёт id
    # карточек; пустые элементы (запятые подряд) парсер движка пропускает
    r = client.get("/api/search", params={"q": "ещё", "context": "Daft Punk",
                                          "exclude": "aaaaaaaaaa1, bbbbbbbbbb2,,cccccccccc3"})
    assert r.status_code == 200
    call = engine["calls"][0]
    assert call["excluded_ids"] == {"aaaaaaaaaa1", "bbbbbbbbbb2", "cccccccccc3"}
    # формат контекста движка (как recent_context в handler.py)
    assert call["context"] == [{"description": "Daft Punk", "intent": None,
                                "best_title": "", "ts": call["context"][0]["ts"],
                                "outcome": "none"}]
    assert isinstance(call["metadata_svc"], object)  # движок получает сервис


def test_search_no_context_no_exclude(client, engine, card_meta):
    engine["out"] = _out(candidates=[], best_index=-1)
    client.get("/api/search", params={"q": "test"})
    call = engine["calls"][0]
    assert call["context"] is None and call["excluded_ids"] is None


# ---------- валидация и ошибки ----------

def test_search_empty_q_400(client, engine):
    r = client.get("/api/search", params={"q": "   "})
    assert r.status_code == 400 and "detail" in r.json()


def test_search_missing_q_400(client, engine):
    r = client.get("/api/search")
    assert r.status_code == 400


def test_search_too_long_q_400(client, engine):
    """Потолок запроса 150 символов (владелец 05.11, анти-абьюз; было 500):
    151 отбивается валидатором, ровно 150 доходит до движка."""
    r = client.get("/api/search", params={"q": "a" * 151})
    assert r.status_code == 400 and "detail" in r.json()
    assert engine["calls"] == []
    r = client.get("/api/search", params={"q": "трек " + "а" * 145})
    assert r.status_code == 200
    assert len(engine["calls"]) == 1


def test_search_lang_en(client, engine):
    r = client.get("/api/search", params={"q": "", "lang": "en"})
    assert r.status_code == 400
    assert r.json()["detail"] == "Empty query. Describe what to search for."


def test_search_lang_ru_default(client, engine):
    r = client.get("/api/search", params={"q": ""})
    assert r.status_code == 400
    assert r.json()["detail"] == "Пустой запрос. Опишите, что искать."


def test_search_internal_error_500(client, engine, card_meta):
    engine["raise"] = RuntimeError("boom")
    r = client.get("/api/search", params={"q": "anything"})
    assert r.status_code == 500
    assert "detail" in r.json() and "boom" not in r.json()["detail"]


def test_search_timeout_503(client, engine, card_meta, monkeypatch):
    async def slow(description, bothub, **kw):
        await asyncio.sleep(0.3)
        return _out()

    monkeypatch.setattr(web_pipeline, "search_candidates", slow)
    monkeypatch.setattr(web_app, "SEARCH_TIMEOUT_SEC", 0.05)
    r = client.get("/api/search", params={"q": "slow"})
    assert r.status_code == 503 and "detail" in r.json()


# ---------- rate limit ----------

def test_rate_limit(monkeypatch, engine, card_meta):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "3")
    # уровни сессии/подсети выключены: проверяем именно IP-уровень
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    engine["out"] = _out(candidates=[], best_index=-1)
    with TestClient(web_app.create_app()) as c:
        codes = [c.get("/api/search", params={"q": "x"}).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        assert "detail" in c.get("/api/search", params={"q": "x"}).json()


def test_rate_limit_not_shared_between_apps(monkeypatch, engine, card_meta):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "2")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    engine["out"] = _out(candidates=[], best_index=-1)
    with TestClient(web_app.create_app()) as c1:
        assert c1.get("/api/search", params={"q": "x"}).status_code == 200
        assert c1.get("/api/search", params={"q": "x"}).status_code == 200
        assert c1.get("/api/search", params={"q": "x"}).status_code == 429
    # новый инстанс приложения = новое окно
    with TestClient(web_app.create_app()) as c2:
        assert c2.get("/api/search", params={"q": "x"}).status_code == 200


# ---------- статика ----------

def test_static_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Music Search Mate" in r.text


def test_api_not_shadowed_by_static(client, engine):
    r = client.get("/api/search", params={"q": ""})
    assert r.status_code == 400  # api отвечает, а не раздаёт index.html


# ---------- SSE: серверная отмена поиска при уходе клиента ----------

def test_sse_client_disconnect_cancels_search(monkeypatch, caplog):
    """Уход клиента с SSE-стрима отменяет поиск на сервере (task.cancel()
    вместо работы до конца и оплаты LLM); в лог — «search cancelled q_len=N».

    Обрываем поток «вручную»: прямой ASGI-вызов, receive отдаёт
    http.disconnect после первого события тела. Слот лестницы при этом
    не возвращается: второй поиск того же IP — 429 (отменённый поиск =
    потраченные лимиты)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_CLEANUP_INTERVAL_SEC", "0")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "1")  # IP-уровень: слот один
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    state = {"cancelled": False}

    class _FakePipe:
        async def search(self, q, context="", exclude="", on_progress=None,
                         excluded_artist="", excluded_title="",
                         restart_streak=0, session_id="", on_trace=None,
                         on_track=None, lang="ru", on_candidates=None):
            # on_track — коллбек «лучший выбран» (волна 15): долгий поиск
            # до выбора не доходит, параметр просто принимается;
            # on_candidates — очередь обложек (вариант «Б»): здесь не звётся
            if on_progress:
                await on_progress("search", "Ищу на YouTube…")  # событие №1
            try:
                await asyncio.sleep(30)  # «долгий платный» поиск
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.pipeline = _FakePipe()
            base_scope = {"type": "http", "asgi": {"version": "3.0"},
                          "http_version": "1.1", "method": "GET",
                          "scheme": "http", "server": ("testserver", 80),
                          "client": ("127.0.0.1", 50000), "root_path": "",
                          "path": "/api/search/stream",
                          "headers": [(b"host", b"testserver")]}
            bodies = []
            disconnect = asyncio.Event()
            req_seen = False

            async def receive():
                nonlocal req_seen
                if not req_seen:
                    req_seen = True
                    return {"type": "http.request", "body": b"",
                            "more_body": False}
                await disconnect.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                bodies.append(message)
                if message["type"] == "http.response.body" and message.get("body"):
                    disconnect.set()  # клиент ушёл, получив первое событие

            await app(dict(base_scope, query_string=b"q=metallica"),
                      receive, send)
            # если отмену поймал стриминговый task-group, задача дорабатывает
            # отмену асинхронно — даём циклу доделать (не дольше пары секунд)
            for _ in range(200):
                if state["cancelled"]:
                    break
                await asyncio.sleep(0.01)

            # слот лестницы НЕ вернули: тот же IP — 429 на новом поиске
            status = {"code": None}

            async def receive2():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send2(message):
                if message["type"] == "http.response.start":
                    status["code"] = message["status"]

            await app(dict(base_scope, path="/api/search",
                           query_string=b"q=again"), receive2, send2)
            return b"".join(m.get("body", b"") for m in bodies
                            if m["type"] == "http.response.body"), status["code"]

    with caplog.at_level(logging.INFO, logger="web.app"):
        body, second = asyncio.run(scenario())
    assert b'"type": "stage"' in body          # первое событие клиент получил
    assert b'"type": "result"' not in body     # результата не дождались
    assert state["cancelled"] is True          # поиск реально отменён на сервере
    assert "search cancelled q_len=9" in caplog.text  # len("metallica")
    assert second == 429                       # лимит отменённого не вернули


def test_search_cancelled_closes_trace_with_cancelled(monkeypatch):
    """Конвейер: отмена поиска закрывает трейс Langfuse решением "cancelled"
    (отменённый поиск оплачен, но это не ошибка и не результат)."""
    finishes = []

    class _StubTrace:
        def __init__(self, *args, **kwargs):
            self.tagged = []

        def tag(self, tags):
            self.tagged.extend(tags)

        def finish(self, output=None):
            finishes.append(output)

    async def slow_search(*args, **kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr(web_pipeline, "SearchTrace", _StubTrace)
    monkeypatch.setattr(web_pipeline, "search_candidates", slow_search)
    # пустые ключи: _tracing.init остаётся выключенным, трейс — стаб
    for key in ("BOT_TOKEN", "BOTHUB_API_KEY", "WEB_LANGFUSE_PUBLIC_KEY",
                "WEB_LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(key, "")

    async def scenario():
        pipe = web_pipeline.WebPipeline(web_pipeline._build_config())
        try:
            task = asyncio.ensure_future(pipe.search("большой запрос"))
            await asyncio.sleep(0.05)  # трейс создан, поиск «работает»
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        finally:
            await pipe.aclose()

    asyncio.run(scenario())
    assert finishes == [{"decision": "cancelled"}]
