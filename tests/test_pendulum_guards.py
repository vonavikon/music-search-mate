"""Guards from the 14.11 Pendulum incident («9,000 Miles», 14:26).

Two engine fixes:
  - live demotion sees the CHANNEL now: a candidate from a fused
    official-live channel («pendulumlive») with a CLEAN title dodged the
    title-only live detector and won the pick. The detector is EXTENDED
    (title marker OR live channel), not duplicated: a fused single word
    longer than 6 chars ending in "live" (pendulumlive,
    foofighterslive). Word-phrase channels («Saturday Night Live», «Live
    from the...») never match; the title marker («... (Live at ...)»)
    keeps working;
  - the search choke gained a near-zero gate: LLM#2 answered (verdict,
    confidence high) with best 0.15 over a 0.00 top-3 — the strictly-zero
    sec4 guard needed ALL scores <= 0 and the broken pick shipped as ok.
    Now best < _NEAR_ZERO_BEST_MAX with the whole top-3 below
    _NEAR_ZERO_TOP3_MAX clarifies instead; an alive neighbor (0.4+) lifts
    the gate.

The demotion tests run FromSourcePipeline directly (live demotion lives in
the shared _rank_and_decide helper — the same pattern as the audit-11.11
demotion tests in test_from_source_pipeline.py); the choke tests stub
services.llm_search.route exactly like test_search_choke.py. No network.
"""
import time
from unittest.mock import patch

import pytest

from services.llm_search import (
    Candidate,
    SearchOut,
    _EMPTY_RESULT_CLARIFY,
    _has_noise,
    _near_zero_scores,
    search_candidates,
)
from services.pipelines.base import PipelineContext
from services.pipelines.from_source import FromSourcePipeline
from services.pipelines.legacy import _is_live_channel


@pytest.fixture(autouse=True)
def _no_ytdlp_network():
    """Same guard as test_from_source_pipeline.py: the enrich step must not
    touch the network (candidates here are fake)."""
    with patch("services.search._extract_info_no_dl", return_value=None):
        yield


# ════ live channel rule (unit: the fused-tail channel test) ════

@pytest.mark.parametrize("channel,expected", [
    ("pendulumlive", True),          # the incident channel itself
    ("PendulumLive ", True),         # case/whitespace normalized
    ("foofighterslive", True),       # the other typical official-live fuse
    ("Saturday Night Live", False),  # word phrase: the SNL show, not a live fuse
    ("Live from the BBC", False),    # live FIRST, no live tail
    ("live", False),                 # the bare word (<= 6 chars)
    ("nflive", False),               # 6 chars exactly: not longer
    ("", False),
])
def test_live_channel_rule_fused_tail_only(channel, expected):
    """Only a fused single word > 6 chars ending in 'live' is a live
    channel; word phrases and short/bare variants stay studio."""
    assert _is_live_channel(channel) is expected


def test_has_noise_channel_gate_follows_wanted():
    """_has_noise marks a live-channel candidate exactly like a live-TITLE
    marker: noise by default, kept clean when the user explicitly asked
    for a live version (wanted); word-phrase channels stay clean always."""
    assert _has_noise("Pendulum - 9,000 Miles", set(), "pendulumlive") is True
    assert _has_noise("Pendulum - 9,000 Miles", {"live"}, "pendulumlive") is False
    assert _has_noise("Pendulum - 9,000 Miles", set(), "Saturday Night Live") is False
    assert _has_noise("Pendulum - 9,000 Miles", None, "Live from the BBC") is False


# ════ live demotion through the shared rank helper (incident 14.11) ════

def _extract_json(intent="from_source", queries=None):
    """LLM#1 extract — a fake parsed dict (from_source flavor, the
    test_from_source_pipeline.py pattern)."""
    return {
        "intro": "Ищем: трек из фильма или рекламы.",
        "intent": intent,
        "signals": {"language": "ru", "era": None, "vocal": None,
                    "genre": None, "mood": None},
        "target": {"artist": None, "track": None},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": queries or ["soundtrack query 1", "soundtrack query 2"],
    }


def _rank_json(ranked):
    """LLM#2 rank — a fake parsed dict with the given per-candidate scores."""
    return {
        "ranked": ranked,
        "best_index": 0,
        "confidence": "high",
        "verdict": "Вот эта композиция.",
        "need_clarify": False,
        "clarify_question": "",
    }


async def _run(bothub_client, extract, entries, rank):
    """Run FromSourcePipeline DIRECTLY on a PipelineContext (the pattern of
    the live-demotion tests in test_from_source_pipeline.py) and return the
    SearchOut."""
    captured = {}

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        captured.setdefault("calls", []).append(gen_name)
        if gen_name == "llm-rank":
            return rank
        raise AssertionError(f"unexpected LLM call: {gen_name}")

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        with patch("services.llm_search.search_metadata") as mock_yt:
            async def cap(queries, per_query=20, on_progress=None):
                return entries
            mock_yt.side_effect = cap
            ctx = PipelineContext(
                description="музыка из фильма Разгон",
                bothub=bothub_client,
                extract=extract,
                t_start=time.perf_counter(),
                t_extract=0.05,
            )
            return await FromSourcePipeline().run(ctx)


@pytest.mark.asyncio
async def test_live_channel_candidate_sinks_below_studio(bothub_client, caplog):
    """The incident shape: «9,000 Miles» from the «pendulumlive» channel —
    title WITHOUT the word live — scored 1.0 from LLM#2. The channel signal
    marks it live and the demotion sinks it below the studio record."""
    entries = [
        {"video_id": "v1", "title": "Pendulum - 9,000 Miles (Audio)",
         "channel": "pendulumlive", "duration": 260, "views": 900_000_000},
        {"video_id": "v2", "title": "Pendulum - 9,000 Miles",
         "channel": "Pendulum - Topic", "duration": 250, "views": 100_000},
    ]
    rank = _rank_json(ranked=[
        {"video_id": "v1", "score": 1.0, "rationale": "гигавьюзы"},
        {"video_id": "v2", "score": 0.85, "rationale": "студийная"},
    ])
    out = await _run(bothub_client, _extract_json(), entries, rank)
    assert out.candidates[out.best_index].video_id == "v2"   # studio wins
    assert out.candidates[-1].video_id == "v1"               # live at the tail
    live = next(c for c in out.candidates if c.video_id == "v1")
    assert live.is_noise is True                             # channel-marked


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["Saturday Night Live", "Live from the BBC"])
async def test_word_phrase_live_channel_not_demoted(bothub_client, channel):
    """False-positive guard: «Saturday Night Live» (and any 'Live from ...'
    channel) is a word phrase, not a fused official-live channel — its
    clean-title candidate is NOT marked live and keeps the LLM's pick."""
    entries = [
        {"video_id": "v1", "title": "Foo Fighters - Everlong",
         "channel": channel, "duration": 250, "views": 900_000_000},
        {"video_id": "v2", "title": "Foo Fighters - Everlong Official Video",
         "channel": "Foo Fighters", "duration": 250, "views": 100_000},
    ]
    rank = _rank_json(ranked=[
        {"video_id": "v1", "score": 0.9, "rationale": "выступление"},
        {"video_id": "v2", "score": 0.6, "rationale": "запасной"},
    ])
    out = await _run(bothub_client, _extract_json(), entries, rank)
    assert out.candidates[out.best_index].video_id == "v1"
    assert next(c for c in out.candidates if c.video_id == "v1").is_noise is False


@pytest.mark.asyncio
async def test_title_live_marker_still_demotes(bothub_client):
    """The pre-existing title path keeps working after the channel
    extension: '(Live at Wembley)' in the title, plain studio channel."""
    entries = [
        {"video_id": "v1", "title": "Band - Hit Song (Live at Wembley)",
         "channel": "Band Official", "duration": 300, "views": 900_000_000},
        {"video_id": "v2", "title": "Band - Hit Song",
         "channel": "Band - Topic", "duration": 250, "views": 100_000},
    ]
    rank = _rank_json(ranked=[
        {"video_id": "v1", "score": 1.0, "rationale": "гигавьюзы"},
        {"video_id": "v2", "score": 0.85, "rationale": "студийная"},
    ])
    out = await _run(bothub_client, _extract_json(), entries, rank)
    assert out.candidates[out.best_index].video_id == "v2"
    assert out.candidates[-1].video_id == "v1"


# ════ near-zero rank gate (the 14.11 «ok with a dead top» case) ════

def _extract(intent="this_track"):
    """LLM#1 extract — an already-parsed dict (the test_search_choke.py
    pattern)."""
    return {
        "intro": "",
        "intent": intent,
        "signals": {},
        "sonic": {},
        "target": {"artist": None, "track": None},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": ["test query 1", "test query 2"],
    }


class _StubPipeline:
    """route() stand-in: run() returns the SearchOut crafted by the test."""

    def __init__(self, out):
        self._out = out

    async def run(self, ctx):
        return self._out


def _ranked_out(intent="this_track", scores=(0.15, 0.0, 0.0, 0.0), verdict="Вот она."):
    """A pipeline-shaped SearchOut with per-candidate scores (v0, v1, ...)."""
    cands = [Candidate(f"v{i}", f"Track {i}", f"Channel {i}", 200, 1000, s)
             for i, s in enumerate(scores)]
    return SearchOut(intent=intent, signals={}, queries=["test query 1"], assoc=[],
                     candidates=cands, best_index=0, confidence="high",
                     verdict=verdict)


async def _run_choke(bothub_client, extract, out):
    """search_candidates with LLM#1 mocked to `extract` and route() mocked to
    a pipeline returning `out` (the test_search_choke.py seam)."""

    async def fake_chat(*args, **kwargs):
        return extract

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        with patch("services.llm_search.route", return_value=_StubPipeline(out)):
            return await search_candidates("дай трек 9000 miles", bothub_client)


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["this_track", "similar", "mood", "from_source"])
async def test_near_zero_top_clarifies(bothub_client, intent, caplog):
    """The incident shape: best 0.15 over a 0.00 top-3 with a non-empty
    verdict and confidence high — strictly-zero sec4 does not fire (0.15 >
    0); the near-zero gate must clarify instead of shipping the pick."""
    import logging
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _run_choke(bothub_client, _extract(intent=intent),
                               _ranked_out(intent=intent))
    assert out.candidates == [] and out.best_index == -1
    assert out.need_clarify and out.clarify_question == _EMPTY_RESULT_CLARIFY
    assert "rank near-zero top -> clarify" in caplog.text


@pytest.mark.asyncio
async def test_confident_best_above_threshold_stays(bothub_client):
    """best 0.30 is above _NEAR_ZERO_BEST_MAX: the rank genuinely liked
    something, the list and the pick pass untouched."""
    out = await _run_choke(bothub_client, _extract(),
                           _ranked_out(scores=(0.30, 0.10, 0.05, 0.00)))
    assert [c.video_id for c in out.candidates] == ["v0", "v1", "v2", "v3"]
    assert out.candidates[out.best_index].video_id == "v0"
    assert not out.need_clarify


@pytest.mark.asyncio
async def test_near_zero_best_with_alive_neighbor_stays(bothub_client):
    """best pick 0.15 but the top-3 carries a live 0.40 neighbor — the top
    is NOT dead, the gate lifts and the answer ships as before."""
    out = await _run_choke(bothub_client, _extract(),
                           _ranked_out(scores=(0.15, 0.40, 0.00, 0.00)))
    assert len(out.candidates) == 4
    assert out.candidates[out.best_index].video_id == "v0"
    assert not out.need_clarify


@pytest.mark.asyncio
async def test_near_zero_without_verdict_is_preview_fallback(bothub_client):
    """verdict EMPTY = rank never answered; the default-ish low scores are
    the legitimate preview fallback — no clarify (the sec4 contract)."""
    out = await _run_choke(bothub_client, _extract(),
                           _ranked_out(verdict=""))
    assert len(out.candidates) == 4 and not out.need_clarify


@pytest.mark.asyncio
async def test_near_zero_surprise_untouched(bothub_client):
    """surprise never calls LLM#2 and is out of the gate's intent list: a
    near-zero verdict-carrying out passes unchanged."""
    out = await _run_choke(bothub_client, _extract(intent="surprise"),
                           _ranked_out(intent="surprise"))
    assert len(out.candidates) == 4 and out.best_index == 0
    assert not out.need_clarify


def test_near_zero_scores_unit():
    """The gate helper against the incident numbers (best 0.15 / top-3 all
    0.00) and the two counter-shapes."""
    mk = lambda s: [Candidate(f"v{i}", "t", "c", 1, 1, x) for i, x in enumerate(s)]
    assert _near_zero_scores(mk([0.15, 0.0, 0.0, 0.0])) is True    # Pendulum
    assert _near_zero_scores(mk([0.30, 0.10, 0.05, 0.00])) is False  # alive best
    assert _near_zero_scores(mk([0.15, 0.40, 0.0, 0.0])) is False   # alive top-3
