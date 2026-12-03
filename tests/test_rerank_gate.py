"""Near-zero score gate in rerank_pool.

Refinement re-ranks the pool left by the previous search with a single
ranking model call and no new YouTube search. When the model scores every
candidate at or near zero, the pool has nothing usable. Without a gate,
equal scores leave the order to the video_id sort and an irrelevant
candidate can come first.

The gate reuses the regular-search rule (_near_zero_scores: best score
strictly below 0.25 and the next three strictly below 0.05). When it fires,
rerank_pool returns None, logs "rerank pool: nothing usable" and tags the
trace with rerank-gate. None sends both callers (the web refine seam and
the bot _handle_refine) to a full search.

Network access is blocked by the autouse fixture _no_network
(tests/conftest.py).
"""
import copy
import logging
import time
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import User

import bot.handler as handler
from services import tracing
from services.llm_search import Candidate, SearchOut, rerank_pool
from services.tracing import SearchTrace

_DESC = "Emotional Oranges - West Coast Love"
_SHOW = "-CLoMjSil30"        # video of a virtual show; it must not be shown
_GATE_LOG = "rerank pool: nothing usable"
_REUSE_LOG = "rerank pool: in="     # log line of a successful rerank

# Recorded ranking answer: ten candidates in the order the model saw them,
# with the model's reply. The answer is inline, no stored copy is used.
# Views of the first two candidates are rounded placeholders; the titles of
# the last two are restored from the ids in the model's reply.
_PROD = {
    "candidates": [
        {"video_id": "7QYH0ni7oGw", "title": "Lies You Tell",
         "channel": "Emotional Oranges", "duration": 203, "views": 9000000,
         "is_noise": False},
        {"video_id": "ofIyRpGnvq0", "title": "Emotional Oranges - Motion [Official Music Video]",
         "channel": "Emotional Oranges", "duration": 221, "views": 5000000,
         "is_noise": False},
        {"video_id": "-CLoMjSil30", "title":
         "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios",
         "channel": "Emotional Oranges", "duration": 647, "views": 62157,
         "is_noise": False},
        {"video_id": "9IfPc0MxPUA", "title": "Bounce",
         "channel": "Emotional Oranges", "duration": 173, "views": 909251,
         "is_noise": False},
        {"video_id": "1jFl__v2MKA", "title": "West Coast Love - Stuck",
         "channel": "RickyJamesQ", "duration": 245, "views": 362,
         "is_noise": False},
        {"video_id": "7_07tp3QR2Y", "title": "Regina George - 🎶Emotional Oranges - West Coast Love",
         "channel": "ZHANLUEJI", "duration": 84, "views": 735,
         "is_noise": False},
        {"video_id": "DA1c3aM1Za8", "title": "【中文歌詞】 Emotional Oranges - West Coast Love",
         "channel": "takeaglimpse", "duration": 214, "views": 887,
         "is_noise": False},
        {"video_id": "HUrqdGG6TJU", "title":
         "Emotional Oranges - West Coast Loveㅣ[2025년 A.S.A 정기공연]",
         "channel": "인하공전 A.S.A", "duration": 192, "views": 61,
         "is_noise": False},
        {"video_id": "MDDvdIGBqGE", "title":
         "emotional oranges - west coast love (tradução/legendado)",
         "channel": "lyrics translate", "duration": 210, "views": 120,
         "is_noise": False},
        {"video_id": "MHp_fC7yrqM", "title": "West Coast Love",
         "channel": "Someone Else", "duration": 200, "views": 50,
         "is_noise": False},
    ],
    "rank": {
        "ranked": [
            {"video_id": "7_07tp3QR2Y", "score": 0.0, "rationale": "noise, short clip"},
            {"video_id": "DA1c3aM1Za8", "score": 0.0, "rationale": "noise, lyrics video"},
            {"video_id": "HUrqdGG6TJU", "score": 0.0, "rationale": "noise, live cover"},
            {"video_id": "MDDvdIGBqGE", "score": 0.0, "rationale": "noise, translated lyrics"},
            {"video_id": "MHp_fC7yrqM", "score": 0.0, "rationale": "wrong artist and track"},
            {"video_id": "1jFl__v2MKA", "score": 0.0, "rationale": "wrong artist, mashup"},
            {"video_id": "7QYH0ni7oGw", "score": 0.0, "rationale": "wrong track"},
            {"video_id": "ofIyRpGnvq0", "score": 0.0, "rationale": "wrong track"},
            {"video_id": "-CLoMjSil30", "score": 0.0, "rationale": "wrong format, virtual show"},
            {"video_id": "9IfPc0MxPUA", "score": 0.0, "rationale": "wrong track"},
        ],
        "best_index": 0,
        "confidence": "low",
        "verdict": "Emotional Oranges — West Coast Love. Оригинальная студийная запись не найдена среди кандидатов.",
        "need_clarify": False,
        "clarify_question": "",
    },
}
_PROD_IDS = [c["video_id"] for c in _PROD["candidates"]]


class _FakeObs:
    """Child trace observation (model generation, step)."""

    def __init__(self, name, **kw):
        self.name, self.kw, self.finished, self.ended = name, kw, None, False

    def update(self, output=None, **kw):
        self.finished = {"output": output, **kw}

    def end(self):
        self.ended = True


class _FakeRoot(_FakeObs):
    """Trace root: collects updates (tags arrive through metadata)."""

    def __init__(self, name):
        super().__init__(name)
        self.children, self.updated = [], {}

    def start_observation(self, **kw):
        child = _FakeObs(kw.get("name"), **kw)
        self.children.append(child)
        return child

    def update(self, output=None, **kw):
        self.updated.update(output=output, **kw)


class _FakeClient:
    """Fake client for tracing.init(_inject=...): no network, no SDK."""

    def __init__(self):
        self.traces = []

    def start_observation(self, **kw):
        root = _FakeRoot(kw.get("name"))
        self.traces.append((kw, root))
        return root

    def create_score(self, **kw):
        pass

    def shutdown(self):
        pass


@pytest.fixture
def traced():
    """Real SearchTrace over the fake client (pattern as in
    tests/test_tracing.py). The web tag is set the same way the web refine
    seam sets it before refinement."""
    tracing.shutdown()
    fake = _FakeClient()
    assert tracing.init(_inject=fake) is True
    trace = SearchTrace("ab" * 16, 42, None, _DESC)
    assert fake.traces, "корень трейса не создан: не импортируется SDK langfuse"
    root = fake.traces[0][1]
    trace.tag(["web"])
    yield trace, root
    trace.finish(output={})
    tracing.shutdown()


@pytest.fixture
def web_pipeline():
    """Web pipeline module. It is absent in a clean clone, so the web tests are skipped."""
    return pytest.importorskip("web.pipeline")


@pytest.fixture
def search_calls(web_pipeline, monkeypatch):
    """Stub for the full search_candidates (full engine signature): records
    calls and returns a result with the studio recording on top."""
    calls = []

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          restart_streak=0, on_progress=None, metadata_svc=None,
                          trace=None):
        calls.append({"description": description, "excluded_ids": excluded_ids})
        return _full_out()

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return calls


@pytest.fixture
async def web_pipe(web_pipeline, monkeypatch, fake_config):
    """Web pipeline built directly, without the application.

    tests/web/test_refine_pool.py drives the seam through TestClient and
    create_app(): the lifespan reads .env (WebPipeline.from_env calls
    _build_config with load_dotenv) and opens SQLite. This file lies outside
    tests/web, so the autouse fixtures of that folder (WEB_DATA_DIR in a
    temporary directory, empty LANGFUSE_*) do not apply to it. The pipeline
    is built on fake_config instead: the same WebPipeline.search with
    refine=True, but without .env and without databases. The card cascade
    is replaced with a no-op."""
    import services.llm_search as llm_ns
    import services.search as search_ns

    # The constructor installs a process-wide tap on the live candidate queue
    # (it overwrites services.search._extract_one and the engine's
    # search_metadata). Register these names with monkeypatch first so that
    # the process is restored after the test.
    for owner, name in ((web_pipeline, "_cand_tap_installed"),
                        (web_pipeline, "_CAND_EXTRACT_ONE_ORIG"),
                        (search_ns, "_extract_one"), (search_ns, "_msm_cand_orig"),
                        (llm_ns, "search_metadata")):
        monkeypatch.setattr(owner, name, getattr(owner, name, None), raising=False)
    monkeypatch.setattr(web_pipeline, "_refine_pools", {})

    pipe = web_pipeline.WebPipeline(fake_config)

    async def _no_meta(info, video_id):
        return None

    monkeypatch.setattr(pipe._metadata, "resolve", _no_meta)
    yield pipe
    await pipe.aclose()


@pytest.fixture
def bot_msg(monkeypatch, fake_config):
    """Bot message built like _drive_message in tests/test_handler_anchor.py:
    MagicMock update and context over real dicts. The duplicate guard and the
    limit counters are clean: a repeat record from another test or counters
    of a local database would stop the path to the search."""
    update = MagicMock()
    update.effective_user = User(id=_UID, is_bot=False, first_name="Test")
    update.effective_chat = MagicMock()
    update.effective_chat.id = _CHAT
    update.effective_chat.type = "private"
    update.message.text = _COMMENT
    status = AsyncMock()
    update.message.reply_text = AsyncMock(return_value=status)
    context = MagicMock()
    context.bot_data = {"cfg": fake_config, "media": MagicMock(),
                        "bothub": MagicMock(), "metadata": MagicMock()}
    context.chat_data = {}
    monkeypatch.setattr(handler, "_recent_descs", {})
    monkeypatch.setattr(handler, "get_usage", AsyncMock(return_value={
        "searches": 0, "urls": 0, "sends": 0, "facts": 0, "bytes_sent": 0}))
    monkeypatch.setattr(handler, "get_global_usage",
                        AsyncMock(return_value={"searches": 0}))
    return update, context, status


# ---------- helpers ----------

def _prod_pool() -> list:
    """Recorded candidate pool as Candidate objects."""
    return [Candidate(c["video_id"], c["title"], c["channel"], c["duration"],
                      c["views"], is_noise=c["is_noise"])
            for c in _PROD["candidates"]]


def _prod_rank() -> dict:
    """Fresh copy of the recorded answer: _clean_rank_ids edits the dict in place."""
    return copy.deepcopy(_PROD["rank"])


def _rank(scored) -> dict:
    """Model answer built from (video_id, score) pairs."""
    return {
        "ranked": [{"video_id": vid, "score": sc, "rationale": "ok"}
                   for vid, sc in scored],
        "best_index": 0,
        "confidence": "high",
        "verdict": "Подходит.",
        "need_clarify": False,
        "clarify_question": "",
    }


def _pool(n: int) -> list:
    """Synthetic pool: n uploads with ids synth000001 and up."""
    return [Candidate(f"synth0000{i:02d}", f"Artist - Track {i}", "Artist - Topic",
                      200, 1000) for i in range(1, n + 1)]


def _synth(scored) -> dict:
    """Model answer for the synthetic pool: scored = [(candidate number, score)]."""
    return _rank([(f"synth0000{i:02d}", sc) for i, sc in scored])


def _prompt_ids(prompt: str) -> list:
    """Candidate ids in the order the model saw them."""
    return [line.split("video_id=", 1)[1].split(" |", 1)[0]
            for line in prompt.splitlines() if "video_id=" in line]


async def _rerank(bothub, pool, answer, **kw):
    """rerank_pool over the pool with a model answer (answer: answer dict, or
    None when the model is silent). Returns (result, chat_json mock)."""
    with patch.object(bothub, "chat_json") as mock_chat:
        mock_chat.return_value = answer
        out = await rerank_pool(_DESC, bothub, pool, intent="this_track", **kw)
    return out, mock_chat


# The first search showed a card and the user rejected it; ten recorded
# candidates follow it in the pool. The rejected card is excluded before the
# model call, so the model sees exactly those ten.
_REJECTED = "reject00001"
_STUDIO = "studi000001"      # studio recording: the winner of the full search

_UID = 123
_CHAT = 4463                # own chat id: the duplicate guard keys on chat and text
_COMMENT = "нужна оригинальная студийная версия"


def _first_search_out() -> SearchOut:
    """First search result: the shown card on top, then the pool."""
    shown = Candidate(_REJECTED, "Emotional Oranges - West Coast Love (Lyric Video)",
                      "EO Fans", 214, 12000, 0.8)
    return SearchOut(intent="this_track", signals={}, queries=[_DESC], assoc=[],
                     candidates=[shown] + _prod_pool(), best_index=0,
                     confidence="medium")


def _full_out() -> SearchOut:
    """Full search result: the studio recording on top."""
    return SearchOut(intent="this_track", signals={}, queries=[_DESC], assoc=[],
                     candidates=[
                         Candidate(_STUDIO, "Emotional Oranges - West Coast Love",
                                   "Emotional Oranges - Topic", 214, 5_000_000, 0.9),
                         Candidate("studi000002", "West Coast Love (Audio)",
                                   "Emotional Oranges - Topic", 214, 1_000, 0.4),
                     ],
                     best_index=0, confidence="high")


# ---------- recorded answer ----------

async def test_prod_answer_returns_none_and_calls_the_model_once(bothub_client):
    """Ten zeros of the recorded answer: the gate fires, rerank_pool returns
    None, the model is called exactly once and sees the ten candidates in the
    recorded order."""
    out, mock_chat = await _rerank(bothub_client, _prod_pool(), _prod_rank())

    assert out is None
    assert mock_chat.await_count == 1
    assert mock_chat.await_args.kwargs["gen_name"] == "llm-rerank"
    assert _prompt_ids(mock_chat.await_args.args[1]) == _PROD_IDS


async def test_without_the_gate_the_prod_pool_picks_the_virtual_show(bothub_client):
    """Same answer with the gate off: the virtual show wins. The patch of
    _near_zero_scores also affects rerank_pool, so the gate sits on the
    function shared with the regular search. All scores are equal, the order
    is decided by video_id, and the hyphen in the show id sorts before digits
    and letters."""
    with patch("services.llm_search._near_zero_scores", return_value=False):
        out, _ = await _rerank(bothub_client, _prod_pool(), _prod_rank())

    assert out is not None and len(out.candidates) == 10
    assert out.candidates[out.best_index].video_id == _SHOW


# ---------- near-zero top, bounds, log line ----------

@pytest.mark.parametrize("scored, best, nxt", [
    ([(1, 0.07), (2, 0.0), (3, 0.0), (4, 0.0)],
     "0.07", "[0.0, 0.0, 0.0]"),                          # best 0.07, the rest zeros
    ([(1, 0.0), (2, 0.04), (3, 0.24), (4, 0.04), (5, 0.04)],
     "0.24", "[0.04, 0.04, 0.04]"),        # best 0.24, next three 0.04 each
    ([(1, 0.15), (2, 0.0), (3, 0.0), (4, 0.0)],
     "0.15", "[0.0, 0.0, 0.0]"),                    # best 0.15, the rest zeros
    ([(1, 0.07), (2, 0.0), (3, 0.0)],
     "0.07", "[0.0, 0.0]"),                                 # smallest pool, three candidates
], ids=["best-0.07", "best-0.24-next-0.04", "pendulum-0.15", "pool-of-three"])
async def test_near_zero_top_returns_none(bothub_client, caplog, scored, best, nxt):
    """The whole top is dead: None, one model call, and a gate line in the
    log with the best score and the next three. The second case has the
    model answer unsorted: the gate looks at sorted scores."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, mock_chat = await _rerank(bothub_client, _pool(len(scored)), _synth(scored))

    assert out is None
    assert mock_chat.await_count == 1
    gate = [r.getMessage() for r in caplog.records
            if r.getMessage().startswith(_GATE_LOG)]
    assert gate == [f"{_GATE_LOG} (best={best}, next {nxt}) -> full search"]
    assert _REUSE_LOG not in caplog.text          # no rerank success line is logged


@pytest.mark.parametrize("scored, winner, score", [
    ([(1, 0.25), (2, 0.0), (3, 0.0), (4, 0.0)], "synth000001", 0.25),   # best exactly 0.25
    ([(1, 0.10), (2, 0.05), (3, 0.0), (4, 0.0)], "synth000001", 0.10),   # next exactly 0.05
], ids=["best-equals-0.25", "next-equals-0.05"])
async def test_gate_bounds_are_strict(bothub_client, caplog, scored, winner, score):
    """Matches _near_zero_scores: the comparisons are strict (best < 0.25,
    each of the next three < 0.05), so exactly on the bound the gate does not
    fire."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, _ = await _rerank(bothub_client, _pool(4), _synth(scored))

    assert out is not None
    best = out.candidates[out.best_index]
    assert best.video_id == winner and best.score == pytest.approx(score)
    assert _GATE_LOG not in caplog.text and _REUSE_LOG in caplog.text


# ---------- living neighbor, one good candidate ----------

async def test_living_neighbor_lifts_the_gate(bothub_client, caplog):
    """Best 0.10 is under the bound, but an alive 0.40 neighbor follows: the
    top is alive and the result is returned as before. The winner is the
    0.40 candidate (third in the model answer)."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, _ = await _rerank(bothub_client, _pool(5),
                               _synth([(1, 0.10), (2, 0.0), (3, 0.40), (4, 0.0)]))

    assert out is not None and out.best_index == 0
    best = out.candidates[0]
    assert best.video_id == "synth000003" and best.score == pytest.approx(0.40)
    assert _GATE_LOG not in caplog.text and _REUSE_LOG in caplog.text


async def test_one_good_candidate_passes(bothub_client):
    """One good candidate (0.9) among zeros: a result is returned and it is the best one."""
    out, mock_chat = await _rerank(bothub_client, _pool(4),
                                   _synth([(1, 0.0), (2, 0.0), (3, 0.9), (4, 0.0)]))

    assert out is not None and mock_chat.await_count == 1
    best = out.candidates[out.best_index]
    assert best.video_id == "synth000003" and best.score == pytest.approx(0.9)
    assert [c.video_id for c in out.candidates] == [
        "synth000003", "synth000001", "synth000002", "synth000004"]


# ---------- trace tag ----------

async def test_gate_tags_the_trace(traced, bothub_client):
    """Gate fired: the rerank-gate tag is added to the existing tags."""
    trace, root = traced
    out, _ = await _rerank(bothub_client, _prod_pool(), _prod_rank(), trace=trace)

    assert out is None
    assert root.updated.get("metadata") == {"tags": ["web", "rerank-gate"]}


async def test_no_gate_tag_without_the_gate(traced, bothub_client):
    """Gate did not fire: the tags stay as they were, no rerank-gate."""
    trace, root = traced
    out, _ = await _rerank(bothub_client, _pool(4),
                           _synth([(1, 0.0), (2, 0.0), (3, 0.9), (4, 0.0)]),
                           trace=trace)

    assert out is not None
    assert root.updated.get("metadata") == {"tags": ["web"]}


async def test_silent_model_is_none_without_the_gate_signs(traced, bothub_client,
                                                           caplog):
    """Silent model: also None, but this is not the gate: no log line and
    no tag."""
    trace, root = traced
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, mock_chat = await _rerank(bothub_client, _prod_pool(), None, trace=trace)

    assert out is None and mock_chat.await_count == 1
    assert _GATE_LOG not in caplog.text and _REUSE_LOG not in caplog.text
    assert root.updated.get("metadata") == {"tags": ["web"]}


# ---------- exclusions before the model call ----------

async def test_excluded_ids_never_reach_the_model(bothub_client):
    """Exclusions are subtracted before the model call: the rejected
    candidate appears neither in the prompt (the rest are renumbered from
    zero) nor in the result."""
    excluded = "9IfPc0MxPUA"
    kept = [v for v in _PROD_IDS if v != excluded]
    out, mock_chat = await _rerank(
        bothub_client, _prod_pool(),
        _rank([(v, 0.9 if v == kept[0] else 0.0) for v in kept]),
        excluded_ids={excluded})

    assert mock_chat.await_count == 1
    prompt = mock_chat.await_args.args[1]
    assert _prompt_ids(prompt) == kept
    assert excluded not in prompt and "\n9. video_id=" not in prompt
    assert out is not None
    ids = [c.video_id for c in out.candidates]
    assert excluded not in ids and len(ids) == 9
    assert out.candidates[out.best_index].video_id == kept[0]


# ---------- web: the refine seam runs a full search ----------

async def test_web_refine_seam_runs_full_search_when_rerank_returns_none(
        web_pipeline, web_pipe, search_calls, monkeypatch):
    """Web refine seam: rerank_pool returned None, so the full
    search_candidates is called, the response is built from its result and
    the session pool is rewritten."""
    rerank_calls = []

    async def fake_rerank(description, bothub, pool, excluded_ids=None,
                          reference=None, intent=None, trace=None):
        rerank_calls.append({"description": description, "intent": intent,
                             "excluded_ids": excluded_ids,
                             "pool": [c.video_id for c in pool]})
        return None

    monkeypatch.setattr(web_pipeline, "rerank_pool", fake_rerank)
    sid = "d" * 32
    web_pipeline._refine_pool_save(sid, _first_search_out())

    resp = await web_pipe.search(_DESC, exclude=_REJECTED, session_id=sid,
                                 refine=True)

    # the refinement reached the rerank with the pool minus the rejected card
    assert rerank_calls == [{
        "description": _DESC, "intent": "this_track",
        "excluded_ids": {_REJECTED}, "pool": _PROD_IDS}]
    # and went to the full search with the same exclusions
    assert search_calls == [{"description": _DESC, "excluded_ids": {_REJECTED}}]
    assert resp["status"] == "ok" and resp["card"]["video_id"] == _STUDIO
    assert web_pipeline._refine_pools[sid][0][0]["video_id"] == _STUDIO


@pytest.mark.parametrize("gate_off", [False, True],
                         ids=["with-gate", "gate-off-before-the-fix"])
async def test_web_refine_with_the_prod_answer(web_pipeline, web_pipe,
                                               search_calls, monkeypatch, caplog,
                                               gate_off):
    """Recorded answer end to end through the web refine seam: the real
    rerank_pool and the recorded model answer. With the gate the site runs a
    full search and shows its winner. Without the gate it shows the virtual
    show and no full search runs."""
    model_calls = []

    async def fake_chat(system, user, max_tokens=2000, trace=None,
                        gen_name="llm", model=None):
        model_calls.append((gen_name, user))
        return _prod_rank()

    monkeypatch.setattr(web_pipe._bothub, "chat_json", fake_chat)
    sid = "e" * 32
    web_pipeline._refine_pool_save(sid, _first_search_out())
    gate = (patch("services.llm_search._near_zero_scores", return_value=False)
            if gate_off else nullcontext())

    with gate, caplog.at_level(logging.INFO, logger="bot.llm_search"):
        resp = await web_pipe.search(_DESC, exclude=_REJECTED, session_id=sid,
                                     refine=True)

    # one model call, reranking of the pool only, with the ten recorded
    # candidates
    assert [gen for gen, _ in model_calls] == ["llm-rerank"]
    assert _prompt_ids(model_calls[0][1]) == _PROD_IDS
    assert resp["status"] == "ok"
    if gate_off:
        assert search_calls == []
        assert resp["card"]["video_id"] == _SHOW
        assert _GATE_LOG not in caplog.text
    else:
        assert search_calls == [{"description": _DESC, "excluded_ids": {_REJECTED}}]
        assert resp["card"]["video_id"] == _STUDIO
        assert _SHOW not in [f["video_id"] for f in resp["finalists"]]
        assert _GATE_LOG in caplog.text


# ---------- bot: _handle_refine runs a full search ----------

def _combined() -> str:
    """Refinement description: the original query and the user's correction."""
    return (f"ORIGINAL_QUERY: {_DESC}\n\n"
            f"REFINEMENT: {_COMMENT}\n\n"
            "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте приоритет "
            "за REFINEMENT)")


def _refine_state(rejected=()) -> dict:
    """Refinement state as built by the refine callback of the card
    (bot/handler.py, kind == "rf"): original query, rejected ids and the
    pool of the first search."""
    return {"query_id": 7, "desc": _DESC, "rejected_ids": set(rejected),
            "ts": time.monotonic(),
            "candidates": _first_search_out().candidates,
            "reference": {}, "intent": "this_track"}


async def test_bot_refine_runs_full_search_when_rerank_returns_none(
        fake_config, bot_msg, monkeypatch):
    """_handle_refine: rerank_pool returned None, so _do_search (full
    search) is called with the combined description and the exclusions, and
    its result goes to the user."""
    update, context, status = bot_msg
    rerank = AsyncMock(return_value=None)
    do_search = AsyncMock(return_value=_full_out())
    finish = AsyncMock()
    monkeypatch.setattr(handler, "rerank_pool", rerank)
    monkeypatch.setattr(handler, "_do_search", do_search)
    monkeypatch.setattr(handler, "_finish_search", finish)
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))

    await handler._handle_refine(update, context, _COMMENT, _refine_state({_REJECTED}))

    # the pool was reranked, with the same exclusions
    assert rerank.await_count == 1
    assert rerank.await_args.args[0] == _combined()
    assert rerank.await_args.kwargs["excluded_ids"] == {_REJECTED}
    # full search: same update, same status, same description, same exclusions
    do_search.assert_awaited_once()
    call = do_search.await_args
    assert call.args == (update, context, status, _combined())
    assert call.kwargs == {"excluded_ids": {_REJECTED}}
    # the result of the full search went to the user
    finish.assert_awaited_once()
    assert finish.await_args.args[3] is do_search.return_value


async def test_bot_refine_closes_the_pool_trace_when_rerank_gives_up(
        fake_config, bot_msg, monkeypatch):
    """When rerank_pool returns None, the trace of the pool path is finished
    with the decision pool-degraded instead of staying open: the full search
    below runs under its own trace. Without the finish the list is empty."""
    update, context, status = bot_msg
    closed = []

    class _Recording(SearchTrace):
        def finish(self, output=None):
            closed.append(output)
            super().finish(output)

    monkeypatch.setattr(handler, "SearchTrace", _Recording)
    monkeypatch.setattr(handler, "rerank_pool", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_do_search", AsyncMock(return_value=_full_out()))
    monkeypatch.setattr(handler, "_finish_search", AsyncMock())
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))

    await handler._handle_refine(update, context, _COMMENT, _refine_state({_REJECTED}))

    assert closed == [{"decision": "pool-degraded"}]


@pytest.mark.parametrize("gate_off", [False, True],
                         ids=["with-gate", "gate-off-before-the-fix"])
async def test_bot_refine_with_the_prod_answer(fake_config, bothub_client, bot_msg,
                                               monkeypatch, caplog, gate_off):
    """Recorded answer end to end through handle_message: the real
    rerank_pool, the recorded model answer and the real _do_search (only
    search_candidates is stubbed). With the gate the bot runs a full search
    and returns its result. Without the gate it returns the virtual show and
    no full search runs."""
    update, context, _status = bot_msg
    context.bot_data["bothub"] = bothub_client
    context.chat_data["refine"] = _refine_state({_REJECTED})
    search = AsyncMock(return_value=_full_out())
    finish = AsyncMock()
    monkeypatch.setattr(handler, "count_recent", AsyncMock(return_value=0))
    monkeypatch.setattr(handler, "recent_context", AsyncMock(return_value=[]))
    monkeypatch.setattr(handler, "search_candidates", search)
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))
    monkeypatch.setattr(handler, "_finish_search", finish)
    gate = (patch("services.llm_search._near_zero_scores", return_value=False)
            if gate_off else nullcontext())

    with gate, patch.object(bothub_client, "chat_json") as chat, \
            caplog.at_level(logging.INFO, logger="bot.llm_search"):
        chat.return_value = _prod_rank()
        await handler.handle_message(update, context)

    # one model call, reranking of the pool only, with the ten recorded candidates
    assert chat.await_count == 1
    assert chat.await_args.kwargs["gen_name"] == "llm-rerank"
    assert _prompt_ids(chat.await_args.args[1]) == _PROD_IDS
    finish.assert_awaited_once()
    delivered = finish.await_args.args[3]        # SearchOut sent to the user
    if gate_off:
        search.assert_not_awaited()
        assert delivered.candidates[delivered.best_index].video_id == _SHOW
        assert _GATE_LOG not in caplog.text
    else:
        search.assert_awaited_once()
        assert search.await_args.args[0] == _combined()
        assert search.await_args.kwargs["excluded_ids"] == {_REJECTED}
        assert delivered is search.return_value
        assert delivered.candidates[delivered.best_index].video_id == _STUDIO
        assert _GATE_LOG in caplog.text
