"""Тесты живой очереди кандидатов в SSE /api/search/stream (вариант «Б»
владельца): событие event: cand с пачками {v,t,a,art}, которые движок
перебирает, — фронт показывает «очередь перелистывающихся обложек» и в конце
выводит обложку-победителя в центр.

Контракт (для фронт-агента, дословно):
- кадр  «event: cand\\ndata: {"cands":[{...},...]}\\n\\n» — data в одну строку,
  JSON без ensure_ascii (юникод как есть);
- элемент {"v": video_id, "t": title, "a": artist, "art": url|null};
- пачки летят по мере поступления (каждый завершившийся YouTube-запрос из
  queries + отранжированный топ после ранжирования, победитель первым);
- дедуп по v на весь поиск, суммарно максимум CAND_QUEUE_MAX=16 записей;
- ТОЛЬКО до result/error: после финала генератор ничего не отдаёт;
- стадийные события и финальный result не меняются (старый фронт на
  onmessage именованные события не получает вовсе).

Здесь без сети: пайплайн замокан на двух уровнях — эндпоинт-тесты подменяют
WebPipeline.search (две пачки с дублем и перебором лимита), пайплайн-тесты
гоняют настоящий механизм очереди (шов services.llm_search.search_metadata +
тап services.search._extract_one) по мини-движку с той же формой вызовов,
что у services/pipelines/legacy.py.
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
import services.search as services_search
from services.llm_search import Candidate, SearchOut
from services.metadata import MetaOut, MetadataService

VID = "E0ozmU9cJDg"  # 11 символов, как живые video_id


# ---------- общие фикстуры/хелперы (стиль test_album_tracks.py) ----------

@pytest.fixture
def no_meta(monkeypatch):
    """Каскад карточки без сети (пайплайн-тесты зовут настоящий
    WebPipeline.search: путь обогащения победителя не должен ходить в сеть)."""
    async def fake_resolve(self, info, video_id):
        return MetaOut(artist="Artist", track="Song", artwork_url="")

    monkeypatch.setattr(MetadataService, "resolve", fake_resolve)


@pytest.fixture
def pipe_env(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    # пустые ключи трейсинга: _tracing.init остаётся выключенным (как
    # test_api.py), никаких сетевых шпилек Langfuse из пайплайн-тестов
    for key in ("WEB_LANGFUSE_PUBLIC_KEY", "WEB_LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(key, "")


def _client(monkeypatch):
    """Приложение с лестницей выключенной и пустыми ключами."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    return TestClient(web_app.create_app())


def _frames(text: str) -> list:
    """SSE-текст -> [(первая строка кадра, payload-словарь|None), ...]."""
    out = []
    for chunk in text.split("\n\n"):
        if not chunk.strip():
            continue
        lines = chunk.splitlines()
        head = lines[0]
        data = next((l for l in lines if l.startswith("data: ")), None)
        payload = json.loads(data[len("data: "):]) if data else None
        out.append((head, payload))
    return out


def _out():
    return SearchOut(intent="this_track", signals={}, queries=["q"], assoc=[],
                     candidates=[Candidate(VID, "Artist - Song", "Artist - Topic",
                                           100, 1, 0.9, source="youtube")],
                     best_index=0, confidence="high")


# ---------- 1. эндпоинт: две пачки, дедуп, лимит 16, формат, порядок ----------

def test_stream_cand_events_dedup_limit_and_format(monkeypatch):
    """Две пачки от пайплайна -> два event: cand; дубль по v не отправляется,
    суммарно не больше 16; поля ровно {v,t,a,art}; кадры только между стадией
    и result, после result ничего нет."""

    async def fake_search(self, q, context="", exclude="", on_progress=None,
                          excluded_artist="", excluded_title="",
                          restart_streak=0, session_id="", on_trace=None,
                          on_track=None, lang="ru", on_candidates=None):
        assert on_candidates is not None  # эндпоинт подписался очередью
        if on_progress:
            await on_progress("intro", "Понял, копаю…")
        # пачка 1: 8 кандидатов
        await on_candidates([{"v": f"AAAAAAAAAA{i}", "t": f"T{i}",
                               "a": "Artist", "art": None} for i in range(1, 9)])
        # пачка 2: дубль первого + 11 новых -> уникальных 19, лимит 16
        await on_candidates(
            [{"v": "AAAAAAAAAA1", "t": "T1", "a": "Artist", "art": None}] +
            [{"v": f"BBBBBBBBBB{i:02d}", "t": f"U{i}", "a": "Artist",
              "art": f"https://i.ytimg.com/vi/BBBBBBBBBB{i:02d}/hqdefault.jpg"}
             for i in range(1, 12)])
        await on_track(VID, "Artist - Song")
        return web_pipeline.build_response(_out())

    monkeypatch.setattr(web_pipeline.WebPipeline, "search", fake_search)
    with _client(monkeypatch) as c:
        text = c.get("/api/search/stream", params={"q": "song"}).text

    frames = _frames(text)
    heads = [h for h, _ in frames]
    # порядок: стадия -> пачки -> track -> result, result — последний кадр
    assert heads[0] == "data: " + json.dumps({"type": "stage", "text": "Понял, копаю…"},
                                             ensure_ascii=False)
    cand_idx = [i for i, (h, _) in enumerate(frames) if h == "event: cand"]
    assert len(cand_idx) == 2
    assert 0 < cand_idx[0] < cand_idx[1] < len(frames) - 1
    assert heads[-1].startswith("data: ") and '"type": "result"' in heads[-1]

    cands = []
    for i in cand_idx:
        head, payload = frames[i]
        assert head == "event: cand"
        assert set(payload.keys()) == {"cands"}
        cands.extend(payload["cands"])
    # дедуп по v: дубль из второй пачки не прошёл; лимит: 16, хвост срезан
    assert len(cands) == web_app.CAND_QUEUE_MAX == 16
    vs = [c["v"] for c in cands]
    assert len(set(vs)) == 16
    assert "BBBBBBBBBB09" not in vs and "BBBBBBBBBB10" not in vs
    # формат полей: ровно v/t/a/art, значения первой пачки едут как есть
    for i, c in enumerate(cands[:8], start=1):
        assert c == {"v": f"AAAAAAAAAA{i}", "t": f"T{i}",
                     "a": "Artist", "art": None}
    assert cands[8] == {"v": "BBBBBBBBBB01", "t": "U1", "a": "Artist",
                        "art": "https://i.ytimg.com/vi/BBBBBBBBBB01/hqdefault.jpg"}
    # старые события не переименованы: у stage/track/result НЕТ строки event:
    for h, _ in frames:
        if h != "event: cand":
            assert h.startswith("data: ")


def test_stream_cand_later_batches_fully_dropped_after_limit(monkeypatch):
    """Лимит исчерпан первой пачкой — вторая не даёт НИ ОДНОЙ записи: пустой
    кадр event: cand не отправляется вовсе (фронт без мусорных пустышек)."""

    async def fake_search(self, q, context="", exclude="", on_progress=None,
                          excluded_artist="", excluded_title="",
                          restart_streak=0, session_id="", on_trace=None,
                          on_track=None, lang="ru", on_candidates=None):
        await on_candidates([{"v": f"CCCCCCCCCC{i}", "t": "t", "a": "a",
                              "art": None} for i in range(web_app.CAND_QUEUE_MAX)])
        await on_candidates([{"v": "CCCCCCCCCC1", "t": "t", "a": "a", "art": None},
                             {"v": "DDDDDDDDDD1", "t": "t", "a": "a", "art": None}])
        return web_pipeline.build_response(_out())

    monkeypatch.setattr(web_pipeline.WebPipeline, "search", fake_search)
    with _client(monkeypatch) as c:
        text = c.get("/api/search/stream", params={"q": "song"}).text
    cand_frames = [p for h, p in _frames(text) if h == "event: cand"]
    assert len(cand_frames) == 1
    assert len(cand_frames[0]["cands"]) == web_app.CAND_QUEUE_MAX
    assert "DDDDDDDDDD1" not in text  # после исчерпания лимита новых нет


# ---------- 2. обратная совместимость: без колбэка поток прежний ----------

def test_stream_without_candidate_batches_unchanged(monkeypatch):
    """Пайплайн, который очередью не пользуется (старый путь / degraded):
    ни одного event: cand, последовательность кадров та же, что до фичи."""

    async def fake_search(self, q, context="", exclude="", on_progress=None,
                          excluded_artist="", excluded_title="",
                          restart_streak=0, session_id="", on_trace=None,
                          on_track=None, lang="ru", on_candidates=None):
        await on_progress("intro", "Понял, копаю…")
        await on_track(VID, "Artist - Song")
        return web_pipeline.build_response(_out())

    monkeypatch.setattr(web_pipeline.WebPipeline, "search", fake_search)
    with _client(monkeypatch) as c:
        text = c.get("/api/search/stream", params={"q": "song"}).text
    assert "event:" not in text  # ни одного именованного события
    kinds = [p.get("type") for _, p in _frames(text)]
    assert kinds == ["stage", "track", "result"]
    assert '"type": "result"' in text


def test_stream_cache_hit_sends_no_cand_events(monkeypatch):
    """Кеш-хит — только готовый result, очередь не заводится (повтор
    мгновенный, обложкам перелистывать нечего)."""
    calls = {"n": 0}

    async def fake_search(self, q, context="", exclude="", on_progress=None,
                          excluded_artist="", excluded_title="",
                          restart_streak=0, session_id="", on_trace=None,
                          on_track=None, lang="ru", on_candidates=None):
        calls["n"] += 1
        await on_progress("intro", "Понял, копаю…")
        return web_pipeline.build_response(_out())

    monkeypatch.setattr(web_pipeline.WebPipeline, "search", fake_search)
    with _client(monkeypatch) as c:
        first = c.get("/api/search/stream", params={"q": "repeat me"}).text
        second = c.get("/api/search/stream", params={"q": "repeat me"}).text
    assert calls["n"] == 1                     # второй запрос — из кеша
    assert '"cache": true' in second
    assert "event: cand" not in second
    kinds = [p.get("type") for _, p in _frames(second)]
    assert kinds == ["result"]
    assert '"type": "stage"' in first          # живой путь стадию нёс как раньше


# ---------- 3. пайплайн: настоящий механизм очереди (шов + тап) ----------

_RAW_BY_QUERY = {
    "query one": [
        {"video_id": "aaaaaaaaaa1", "title": "Song One [Official Audio]",
         "channel": "Artist - Topic", "duration": 100, "views": 1},
        {"video_id": "aaaaaaaaaa2", "title": "Song Two", "channel": "ArtistVEVO",
         "duration": 200, "views": 2},
    ],
    "query two": [
        {"video_id": "bbbbbbbbbb1", "title": "Other Song (HD)",
         "channel": "Other Channel", "duration": 300, "views": 3},
    ],
}


def _mini_engine(monkeypatch, side_task: bool = False):
    """Мини-движок с формой вызовов legacy.py: _search_youtube лениво берёт
    search_metadata из шва services.llm_search, а та гоняет каждый запрос
    через services.search._extract_one в executor-потоке (там живёт тап).
    side_task=True зовёт шов в create_task — как yt-dlp probe движка."""
    monkeypatch.setattr(web_pipeline, "_CAND_EXTRACT_ONE_ORIG",
                        lambda q, per_query: [dict(r) for r in _RAW_BY_QUERY[q]])

    async def fake_engine_sm(queries, per_query=20, on_progress=None):
        loop = asyncio.get_running_loop()
        merged = []
        for q in queries:
            batch = await loop.run_in_executor(
                None, services_search._extract_one, q, per_query)
            merged.extend(batch)
            await asyncio.sleep(0)  # флеш доставки тапа в цикл
        return merged

    async def call_sm():
        from services.llm_search import search_metadata  # шов, как legacy.py
        return await search_metadata(list(_RAW_BY_QUERY), per_query=20)

    async def fake_search_candidates(description, bothub, **kw):
        raw = await (asyncio.create_task(call_sm()) if side_task else call_sm())
        cands = [Candidate(r["video_id"], r["title"], r["channel"],
                           r["duration"], r["views"], float(i), source="youtube")
                 for i, r in enumerate(raw)]
        cands.append(Candidate("sc000000001", "SC Song", "SC Artist",
                               50, 5, 99.0, source="soundcloud"))
        return SearchOut(intent="this_track", signals={},
                         queries=list(_RAW_BY_QUERY), assoc=[],
                         candidates=cands, best_index=2, confidence="high")

    monkeypatch.setattr(web_pipeline, "_engine_search_metadata", fake_engine_sm)
    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search_candidates)


def _run_pipe_search(on_candidates):
    async def scenario():
        pipe = web_pipeline.WebPipeline(web_pipeline._build_config())
        try:
            return await pipe.search("find song", on_candidates=on_candidates)
        finally:
            await pipe.aclose()
    return asyncio.run(scenario())


def test_pipeline_tap_delivers_per_query_batches(monkeypatch, pipe_env, no_meta):
    """Механизм очереди: по пачке на каждый завершившийся запрос (в порядке
    завершения) + отранжированный топ после LLM#2 (победитель первым);
    формат {v,t,a,art}: t — clean_title, a — канал без «- Topic»/VEVO,
    art — ytimg; у SoundCloud art=null. Ответ поиска не меняется."""
    web_pipeline._install_cand_tap()
    _mini_engine(monkeypatch)
    got: list = []

    async def collect(cands):
        got.append(cands)

    resp = _run_pipe_search(collect)

    assert [len(b) for b in got] == [2, 1, 4]  # query one, query two, ranked
    first = got[0]
    assert first[0] == {"v": "aaaaaaaaaa1", "t": "Song One",
                        "a": "Artist",
                        "art": "https://i.ytimg.com/vi/aaaaaaaaaa1/hqdefault.jpg"}
    assert first[1]["a"] == "Artist"          # ArtistVEVO -> без суффикса
    assert got[1][0] == {"v": "bbbbbbbbbb1", "t": "Other Song",
                         "a": "Other Channel",
                         "art": "https://i.ytimg.com/vi/bbbbbbbbbb1/hqdefault.jpg"}
    ranked = got[2]
    assert ranked[0]["v"] == "bbbbbbbbbb1"    # победитель (best_index=2) первым
    assert ranked[1]["v"] == "sc000000001"    # сильнейший из остальных по score
    assert ranked[1]["art"] is None           # SoundCloud без честной обложки
    # сам ответ поиска не тронут механизмом очереди
    assert resp["status"] == "ok"
    assert resp["card"]["video_id"] == "bbbbbbbbbb1"


def test_pipeline_fallback_merged_batch_when_tap_silent(monkeypatch, pipe_env,
                                                        no_meta):
    """Тап не сработал (рефакторинг _extract_one / мок) — шов отдаёт ОДНУ
    объединённую пачку из итогового пула: очередь жива и без пер-запросных
    событий."""
    web_pipeline._install_cand_tap()

    async def silent_engine_sm(queries, per_query=20, on_progress=None):
        return [dict(r) for r in _RAW_BY_QUERY["query one"]] + \
               [dict(r) for r in _RAW_BY_QUERY["query two"]]

    async def fake_search_candidates(description, bothub, **kw):
        # как legacy.py: через ШОВ services.llm_search.search_metadata (обёртка
        # делегирует в молчащий движковый мок — тап не вызывается ни разу)
        from services.llm_search import search_metadata as sm
        raw = await sm(list(_RAW_BY_QUERY), per_query=20)
        cands = [Candidate(r["video_id"], r["title"], r["channel"],
                           100, 1, 1.0, source="youtube") for r in raw]
        return SearchOut(intent="this_track", signals={},
                         queries=list(_RAW_BY_QUERY), assoc=[],
                         candidates=cands, best_index=0, confidence="high")

    monkeypatch.setattr(web_pipeline, "_engine_search_metadata", silent_engine_sm)
    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search_candidates)
    got: list = []

    async def collect(cands):
        got.append(cands)

    resp = _run_pipe_search(collect)
    assert [len(b) for b in got] == [3, 3]    # объединённый пул + ранжированный топ
    assert {c["v"] for c in got[0]} == {"aaaaaaaaaa1", "aaaaaaaaaa2", "bbbbbbbbbb1"}
    assert resp["status"] == "ok"


def test_pipeline_side_task_searches_are_not_streamed(monkeypatch, pipe_env,
                                                      no_meta):
    """Side-поиски движка (yt-dlp probe в create_task) очереди не получают:
    sink привязан к задаче живого поиска, чужие пачки не утекают."""
    web_pipeline._install_cand_tap()
    _mini_engine(monkeypatch, side_task=True)
    got: list = []

    async def collect(cands):
        got.append(cands)

    resp = _run_pipe_search(collect)
    assert [len(b) for b in got] == [4]       # только ранжированный топ
    assert got[0][0]["v"] == "bbbbbbbbbb1"
    assert resp["status"] == "ok"


def test_pipeline_subscriber_failure_never_breaks_search(monkeypatch, pipe_env,
                                                         no_meta):
    """Колбэк очереди бросает — поиск отвечает как ни в чём не бывало:
    обложки не имеют права уронить поиск (в т.ч. доставка из executor-потока)."""
    web_pipeline._install_cand_tap()
    _mini_engine(monkeypatch)
    boom = {"armed": True}

    async def angry(cands):
        if boom["armed"]:
            boom["armed"] = False
            raise RuntimeError("queue subscriber boom")

    resp = _run_pipe_search(angry)
    assert resp["status"] == "ok"
    assert resp["card"]["video_id"] == "bbbbbbbbbb1"
