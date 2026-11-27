"""The choke point of search_candidates judges a rescued pool as this_track
(wave 44, backlog 42; found by the author of the typo rescue).

The similar pipeline answers a misspelled artist + title with the real song
as intent this_track (services/pipelines/_typo_rescue.py) and marks it with
signals["typo_rescue"]. search_candidates derives its guards from the
ORIGINAL LLM#1 intent («similar»): the same-record collapse keeps two copies
of a record for «similar», and the official-upload preference is a «similar»
rule too. Without the re-routing the person saw two uploads of the song they
asked for; a normal exact search keeps every upload as a download fallback.
"""
import logging
from unittest.mock import patch

import pytest

from services import llm_search as engine
from services.llm_search import Candidate, SearchOut, search_candidates
from services.tracing import SearchTrace

DESC = "Musical otange west coast love"

# LLM#1 of prod 25.11 15:29 UTC: the misspelled name read as a reference
# artist, the title words read as a mood.
_EXTRACT = {
    "intro": "Ищу: west coast love song, похожая на Musical Otange.",
    "intent": "similar",
    "signals": {"language": "en", "genre": "west coast", "mood": "love"},
    "target": {"artist": None, "track": None, "variant": None},
    "reference": {"artist": "Musical Otange", "track": None, "source": None,
                  "original": None},
    "sonic": {},
    "association_candidates": [],
    "queries": ["YG Go Loko", "Ty Dolla Sign Or Nah"],
    "mood_tags": [],
    "block": None,
}

# YouTube on the phrase as typed (lead's probe 27.11): ids and titles are
# real, channels, durations and views are plausible.
_PROBE = [
    {"video_id": "oPRyE6bzOcI", "title": "WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL ACADEMY",
     "channel": "JINHEE", "duration": 60, "views": 900000},
    {"video_id": "-aJaxP7iEWU", "title": "Cover | Emotional Oranges - West Coast Love (Cover by NATTY)",
     "channel": "NATTY", "duration": 200, "views": 800000},
    {"video_id": "V8HZ8ytCN6s", "title": "[LIVE BITE] Emotional Oranges - West Coast Love I Wonderwall Stageㅣ4K",
     "channel": "Wonderwall", "duration": 240, "views": 700000},
    {"video_id": "_8fBFa873a8", "title": "Emotional Oranges - West Coast Love | BUMBLE.B Choreography | INTRO Da",
     "channel": "BUMBLE.B", "duration": 200, "views": 600000},
    {"video_id": "PaSON7HvFao", "title": "Emotional Oranges - West Coast Love (Audio)",
     "channel": "Emotional Oranges", "duration": 201, "views": 30000000},
    {"video_id": "975aULBa04g", "title": "[MR/Inst] Emotional Oranges - West Coast Love",
     "channel": "MR INST", "duration": 201, "views": 100000},
    {"video_id": "IlkG7Zo5SwA", "title": "Emotional Oranges - West Coast Love (Lyric Video)",
     "channel": "Emotional Oranges", "duration": 201, "views": 12000000},
    {"video_id": "FygnMAL5Wvg", "title": "West coast love - Emotional orange",
     "channel": "Fan Upload", "duration": 199, "views": 500},
]

# The exact search «Emotional Oranges - west coast love»: five uploads of
# one record, all clean (no noise marks).
_COPIES = [
    {"video_id": "PaSON7HvFao", "title": "Emotional Oranges - West Coast Love (Audio)",
     "channel": "Emotional Oranges", "duration": 201, "views": 30000000},
    {"video_id": "IlkG7Zo5SwA", "title": "Emotional Oranges - West Coast Love (Lyric Video)",
     "channel": "Emotional Oranges", "duration": 201, "views": 12000000},
    {"video_id": "zz000000003", "title": "Emotional Oranges - West Coast Love",
     "channel": "Emotional Oranges - Topic", "duration": 201, "views": 9000000},
    {"video_id": "zz000000004", "title": "Emotional Oranges - West Coast Love",
     "channel": "EmotionalOrangesVEVO", "duration": 201, "views": 8000000},
    {"video_id": "zz000000005", "title": "Emotional Oranges - West Coast Love (Official Music Video)",
     "channel": "Emotional Oranges", "duration": 202, "views": 4000000},
]


class _TraceTagSpy(SearchTrace):
    """Records every tag(): tracing is not initialized here."""

    def __init__(self, description):
        super().__init__("a" * 32, 1, 2, description)
        self.tags = []

    def tag(self, tags):
        self.tags.extend(tags)
        super().tag(tags)


async def _search(bothub_client, neighbors, caplog):
    """One search through search_candidates with every external layer
    mocked: LLM#1 answers the prod extract, YouTube answers the probe and
    then the exact-search copies, the reference has `neighbors`."""
    calls = []

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        if gen_name == "llm-extract":
            return dict(_EXTRACT)
        if gen_name == "llm-rank":
            # the ordinary «similar» path: the model likes the first candidate
            calls.append(("rank", user))
            return {"ranked": [{"video_id": c["video_id"], "score": 0.9 - 0.1 * i,
                                "rationale": "x"} for i, c in enumerate(_COPIES)],
                    "best_index": 0, "confidence": "medium", "verdict": "ok",
                    "need_clarify": False, "clarify_question": ""}
        raise AssertionError(f"unexpected model call {gen_name}")

    async def fake_search(queries, per_query=20, on_progress=None, **kwargs):
        calls.append((tuple(queries), kwargs.get("allow_soundcloud", True)))
        if list(queries) == [DESC]:
            return [dict(c) for c in _PROBE]
        return [dict(c) for c in _COPIES]

    async def fake_resolve(reference, metadata_svc, trace=None, bothub=None):
        return {"artist": "Musical Otange", "track": "", "source": "llm",
                "neighbors": neighbors}

    async def fake_enrich(cands, metadata_svc=None, top_n=5):
        return [dict(c) for c in cands]

    caplog.set_level(logging.INFO, logger="bot.llm_search")
    trace = _TraceTagSpy(DESC)
    with patch_chat(bothub_client, fake_chat), \
            patch("services.llm_search.search_metadata", side_effect=fake_search), \
            patch("services.llm_search._resolve_reference", side_effect=fake_resolve), \
            patch("services.llm_search.enrich_candidates", side_effect=fake_enrich):
        out = await search_candidates(DESC, bothub_client, trace=trace)
    return out, calls, trace


def patch_chat(client, fake):
    return patch.object(client, "chat_json", side_effect=fake)


async def test_rescued_pool_is_judged_as_this_track(bothub_client, caplog):
    """No neighbours: the rescue fires, the result is a this_track find and
    the choke point keeps every upload the filter kept (four: the lyric video
    is flagged noise and sorts last), as a normal exact search does. Without
    the re-routing the «similar» collapse kept two of them."""
    out, calls, trace = await _search(bothub_client, [], caplog)

    assert out.intent == "this_track"
    assert out.need_clarify is False
    assert out.candidates[out.best_index].video_id == "PaSON7HvFao"
    assert len(out.candidates) == 4
    assert out.signals["typo_rescue"]["artist"] == "Emotional Oranges"
    assert "typo-rescue" in trace.tags
    assert "pipeline re-routed the search: similar -> this_track (typo rescue)" in caplog.text
    assert "same-record collapse" not in caplog.text
    # the probe was the phrase as typed, before the exact search, YouTube alone
    assert calls[0] == ((DESC,), False)


async def test_ordinary_similar_search_keeps_its_own_rules(bothub_client, caplog):
    """Control: neighbours exist, no rescue, no re-routing. The search stays
    «similar» and its own guard (the diversity collapse) ran as before."""
    out, calls, trace = await _search(bothub_client, ["Ty Dolla $sign"], caplog)

    assert out.intent == "similar"
    assert "typo_rescue" not in (out.signals or {})
    assert "typo-rescue" not in trace.tags
    assert "pipeline re-routed" not in caplog.text
    assert calls[0][0] != (DESC,), "the probe must not run when the artist has neighbours"
    assert "similar diversity: dropped" in caplog.text
    assert len(out.candidates) == 1


# ═════ the re-routing condition itself (review mutation M21) ═════

class _StubPipeline:
    """Stands in for the similar pipeline: answers with intent this_track
    and five uploads of one record, with or without the rescue marker."""

    def __init__(self, signals):
        self.signals = signals

    async def run(self, ctx):
        cands = [Candidate(c["video_id"], c["title"], c["channel"], c["duration"],
                           c["views"], 1.0 - 0.1 * i)
                 for i, c in enumerate(_COPIES)]
        return SearchOut(intent="this_track", signals=dict(self.signals),
                         queries=[DESC], assoc=[], candidates=cands,
                         best_index=0, confidence="medium", verdict="stub",
                         reference={}, target={})


async def _run_stub(bothub_client, signals, caplog):
    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        assert gen_name == "llm-extract", f"unexpected model call {gen_name}"
        return dict(_EXTRACT)

    caplog.set_level(logging.INFO, logger="bot.llm_search")
    with patch_chat(bothub_client, fake_chat), \
            patch("services.llm_search.route", return_value=_StubPipeline(signals)):
        return await search_candidates(DESC, bothub_client)


async def test_changed_intent_with_the_marker_is_judged_by_the_new_intent(
        bothub_client, caplog):
    """intent this_track plus signals["typo_rescue"]: the pool is judged as
    an exact find, every upload stays."""
    out = await _run_stub(bothub_client, {"typo_rescue": {"artist": "X"}}, caplog)
    assert out.intent == "this_track"
    assert len(out.candidates) == len(_COPIES)
    assert "pipeline re-routed the search" in caplog.text


@pytest.mark.parametrize("signals", [
    {}, {"typo_rescue": "yes"}, {"typo_rescue": None}, {"other": 1}],
    ids=["empty", "string", "none", "other-key"])
async def test_changed_intent_without_a_real_marker_keeps_the_old_rules(
        bothub_client, caplog, signals):
    """The intent changed but the marker is absent or not a dict: no
    re-routing, the «similar» rules apply (the collapse keeps two)."""
    out = await _run_stub(bothub_client, signals, caplog)
    assert len(out.candidates) == 2
    assert "pipeline re-routed the search" not in caplog.text
    assert "same-record collapse" in caplog.text
