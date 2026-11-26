"""The rank tail keeps the LLM's pick (backlog 31, third pass: 25.11.2026).

The tail of _rank_and_decide (services/pipelines/legacy.py) re-sorts the
pool up to three times — the reference ban, the live demotion, the sonic
boost — and used to re-point best_index BY LIST POSITION after each sort.
Two consequences, both measured on the tree before this pass:

  - whenever a reference or a live video scored ABOVE the LLM's pick, the
    pick's old index landed on a different track ([bfan 0.85, aoff 0.80
    pick, cv3 0.70, yref 0.95] answered cv3);
  - with a live video in the pool the live demotion re-sorted by score
    without the reference flag, so the banned reference came back to the
    head of the list, and in a pool of just a live video and the reference
    it took the pick.

Contract under test:
  A. the pick is tracked by identity (the candidate object) through every
     tail sort;
  B. one key for every tail sort: (is_reference, is_live, -score, video_id);
  C. after each sort the pick settles, in order: a pick that is a
     reference steps down to the first non-reference; else a pick that is
     live steps down to the first candidate that is neither a reference nor
     live; else it keeps its own slot (a pool of nothing but live
     recordings still delivers — the owner's escape clause);
  D. the sonic boost: same key; the pick is the first candidate that is
     neither a reference nor live, falling back to the first non-reference,
     else unchanged (the boosted neighbour may take the lead);
  E. the choke-point re-sorts keep the tail's blocks: studio records, then
     live recordings, then the reference — the reference stays last. (The
     artist-scope guard keeps its own invariant on top: a match of the
     scope artist outranks every non-match, live or not.)
  F. the rerank path builds untagged copies.

Every test but the last runs the REAL pipeline (SimilarPipeline, once
ThisTrackPipeline) with LLM#1, LLM#2 and YouTube faked — the style of
tests/test_official_preference.py. No network. The replay of a stored
answer is covered in tests/test_search_repeat_cache.py.
"""
import logging
from unittest.mock import patch

import pytest

from services.llm_search import Candidate, rerank_pool, search_candidates


@pytest.fixture(autouse=True)
def _no_ytdlp_network():
    """The enrich step must not touch the network (the candidates here are
    fake)."""
    with patch("services.search._extract_info_no_dl", return_value=None):
        yield


_MOBY = {"artist": "Moby", "track": "Porcelain"}
_TEXT = "похожее на эпичный оркестровый трек"

# pool pieces: (video_id, title, channel). Unrelated performers, and none of
# t1/t2/t3 has an official upload in the pool: the official preference guard
# of the choke point has nothing to act on unless a test says so.
T1 = ("t1", "Ivan Torrent - Human Legacy", "Ivan Torrent Fans")
T2 = ("t2", "Audiomachine - Blackheart", "Epic Music Lovers")
T3 = ("t3", "Brand X - Anthem", "Brand X Fans")
LIVE = ("zlive", "Crimson Sky - Horizon (Live)", "Crimson Sky")
LIVE2 = ("zlive2", "Other Band - Song (Live)", "Other Band")
REF = ("yref", "Porcelain", "Moby - Topic")
REF2 = ("yref2", "Honey", "Moby - Topic")
# one performer, a fan edit and the official upload (the live pair of 24.11)
FAN = ("bfan", "Two Steps From Hell - Heart of Courage (Extended Version)",
       "afrosmaximus")
OFF = ("aoff", "Two Steps From Hell - Heart of Courage", "Two Steps From Hell")
OFF_TOPIC = ("aoff", "Two Steps From Hell - Heart of Courage",
             "Two Steps From Hell - Topic")
V3 = ("cv3", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic")
NB = ("nb", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic")


def _p(piece, score):
    """A pool line: the piece plus its LLM#2 score."""
    return piece + (score,)


async def _search(bothub_client, pool, pick, *, reference=None, variant=None,
                  neighbors=None, intent="similar", target=None, text=_TEXT):
    """search_candidates over the real pipeline. `pool` is the LLM#2 list in
    that order, `pick` its best_index (by video_id). `neighbors` makes the
    reference resolve to those getSimilar neighbours (the sonic boost).
    YouTube returns the pool; views decrease with the LLM#2 order, so the
    filter's order is deterministic."""
    ids = [line[0] for line in pool]

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        if gen_name == "llm-extract":
            return {"intro": "", "intent": intent, "signals": {"language": "ru"},
                    "target": target or {"artist": None, "track": None,
                                         "variant": variant},
                    "reference": dict(reference or {}),
                    "association_candidates": [], "queries": ["epic orchestral music"]}
        return {"ranked": [{"video_id": line[0], "score": line[3], "rationale": "ok"}
                           for line in pool],
                "best_index": ids.index(pick), "confidence": "high", "verdict": "ok",
                "need_clarify": False, "clarify_question": ""}

    async def cap(queries, per_query=20, on_progress=None):
        return [] if per_query == 3 else [
            {"video_id": v, "title": t, "channel": c, "duration": 300,
             "views": 10_000_000 // (i + 1)}
            for i, (v, t, c, _) in enumerate(pool)]

    async def fake_enrich(cands, metadata_svc=None, top_n=5):
        return [dict(c) for c in cands[:top_n]] + list(cands[top_n:])

    async def fake_resolve(reference, metadata_svc, trace=None, bothub=None):
        return {"artist": (reference or {}).get("artist") or "", "track": "",
                "source": "llm", "neighbors": list(neighbors or []),
                "source_title": ""}

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat), \
         patch("services.llm_search.search_metadata", side_effect=cap), \
         patch("services.llm_search.enrich_candidates", side_effect=fake_enrich), \
         patch("services.llm_search._resolve_reference", side_effect=fake_resolve), \
         patch("services.pipelines.this_track.FUZZY_SHORTCUT_MIN", 1.1):
        return await search_candidates(text, bothub_client)


def _final(out):
    """([(video_id, score), ...] of the final list, the pick's video_id)."""
    return ([(c.video_id, round(c.score, 2)) for c in out.candidates],
            out.candidates[out.best_index].video_id)


def _tags(out):
    return {c.video_id: (c.ref_banned, c.live_demoted) for c in out.candidates}


# ════ the three probes, as measured on the tree before this pass ════

@pytest.mark.asyncio
async def test_probe1_reference_and_live_above_the_pick(bothub_client):
    """[t1 0.85 pick, t2 0.80, zlive 0.90, yref 0.95], reference Moby, no
    performer pair. Before: the banned reference headed the list and the
    pick was t2."""
    out = await _search(bothub_client,
                        [_p(T1, 0.85), _p(T2, 0.80), _p(LIVE, 0.90), _p(REF, 0.95)],
                        "t1", reference=_MOBY)

    assert _final(out) == ([("t1", 0.85), ("t2", 0.80), ("zlive", 0.90),
                            ("yref", 0.95)], "t1")
    assert _tags(out) == {"t1": (False, False), "t2": (False, False),
                          "zlive": (False, True), "yref": (True, False)}


@pytest.mark.asyncio
@pytest.mark.parametrize("pick", ["zlive", "yref"])
async def test_probe2_a_live_video_and_the_reference_only(bothub_client, pick):
    """[zlive 0.90, yref 0.95] and nothing else, whichever the LLM picked.
    Before: order [yref, zlive], pick yref — the banned reference WAS the
    answer (the only non-live candidate, it received the pick)."""
    out = await _search(bothub_client, [_p(LIVE, 0.90), _p(REF, 0.95)], pick,
                        reference=_MOBY)

    assert _final(out) == ([("zlive", 0.90), ("yref", 0.95)], "zlive")


@pytest.mark.asyncio
async def test_probe3_pick_below_the_reference(bothub_client):
    """[bfan 0.85, aoff 0.80, cv3 0.70, yref 0.95], LLM best_index=1 (aoff).
    Before: right after the rank tail the pick was cv3. (The fan edit and
    the official are one performer, so the choke point's official
    preference guard also clamps the fan edit to 0.78 — the pick is still
    the LLM's.)"""
    out = await _search(bothub_client,
                        [_p(FAN, 0.85), _p(OFF, 0.80), _p(V3, 0.70), _p(REF, 0.95)],
                        "aoff", reference=_MOBY)

    assert _final(out) == ([("aoff", 0.80), ("bfan", 0.78), ("cv3", 0.70),
                            ("yref", 0.95)], "aoff")


@pytest.mark.asyncio
async def test_probe3_without_a_performer_pair(bothub_client):
    """The same shape with no official upload anywhere: the rank tail alone
    is responsible for the pick (before: cv3, the 0.70 candidate)."""
    out = await _search(bothub_client,
                        [_p(T1, 0.85), _p(T2, 0.80), _p(T3, 0.70), _p(REF, 0.95)],
                        "t2", reference=_MOBY)

    assert _final(out) == ([("t1", 0.85), ("t2", 0.80), ("t3", 0.70),
                            ("yref", 0.95)], "t2")


# ════ rule C: where the pick settles ════

@pytest.mark.asyncio
@pytest.mark.parametrize("pick, expected_pick", [
    ("t1", "t1"),      # the old positional fallback happened to land right
    ("t2", "t2"),      # before: answered t1
    ("yref2", "t1"),   # the LLM picked the second reference: before, answered t2
])
async def test_two_references_above_the_pick(bothub_client, pick, expected_pick):
    """[r1 0.95, r2 0.90, t1 0.85, t2 0.80] -> [t1, t2, r1, r2]; the pick is
    the LLM's — unless the LLM picked a reference, which steps down to the
    first non-reference."""
    out = await _search(bothub_client,
                        [_p(REF, 0.95), _p(REF2, 0.90), _p(T1, 0.85), _p(T2, 0.80)],
                        pick, reference=_MOBY)

    assert _final(out) == ([("t1", 0.85), ("t2", 0.80), ("yref", 0.95),
                            ("yref2", 0.90)], expected_pick)
    assert _tags(out)["yref2"] == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("live_in_pool", [False, True])
async def test_the_llm_picked_the_reference_itself(bothub_client, live_in_pool):
    """[yref 0.95 pick, t1 0.85, t2 0.80] -> [t1, t2, yref], pick t1. With a
    live video in the pool as well the reference must not take the pick
    back (before: it did)."""
    pool = [_p(REF, 0.95), _p(T1, 0.85)] + ([_p(LIVE, 0.90)] if live_in_pool else []) \
        + [_p(T2, 0.80)]
    out = await _search(bothub_client, pool, "yref", reference=_MOBY)

    tail = [("zlive", 0.90), ("yref", 0.95)] if live_in_pool else [("yref", 0.95)]
    assert _final(out) == ([("t1", 0.85), ("t2", 0.80)] + tail, "t1")


@pytest.mark.asyncio
async def test_the_llm_picked_a_live_video(bothub_client):
    """A live video with studio records present: live last, the pick is the
    first studio record. The live video is deliberately NOT the top scorer
    ([t1 0.95, zlive 0.90 pick, t2 0.80]): the old positional index landed
    on t2."""
    out = await _search(bothub_client, [_p(T1, 0.95), _p(LIVE, 0.90), _p(T2, 0.80)],
                        "zlive")

    assert _final(out) == ([("t1", 0.95), ("t2", 0.80), ("zlive", 0.90)], "t1")
    assert _tags(out)["zlive"] == (False, True)


@pytest.mark.asyncio
async def test_only_live_candidates_still_deliver(bothub_client, caplog):
    """The escape clause: nothing but live recordings — no demotion runs,
    the live one the LLM picked still delivers."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, [_p(LIVE, 0.90), _p(LIVE2, 0.80)], "zlive")

    assert _final(out) == ([("zlive", 0.90), ("zlive2", 0.80)], "zlive")
    assert _tags(out) == {"zlive": (False, False), "zlive2": (False, False)}
    assert "live demotion" not in caplog.text


# ════ rule D: the sonic boost ════

@pytest.mark.asyncio
async def test_sonic_boost_neighbour_leads_reference_last_live_below_studio(
        bothub_client):
    """A getSimilar neighbour (0.75 + 0.20 = 0.95) takes the lead; the
    reference is last; the live video (0.86, above the studio record's
    0.85) stays below the studio record — before, the boost's re-sort
    lifted it over that record."""
    out = await _search(bothub_client,
                        [_p(REF, 0.95), _p(T2, 0.85), _p(LIVE, 0.86), _p(NB, 0.75)],
                        "t2", reference=_MOBY, neighbors=["Ivan Torrent"])

    assert _final(out) == ([("nb", 0.95), ("t2", 0.85), ("zlive", 0.86),
                            ("yref", 0.95)], "nb")


@pytest.mark.asyncio
async def test_sonic_boost_a_live_neighbour_does_not_take_the_lead(bothub_client):
    """The boosted neighbour is a LIVE video (0.80 + 0.20 = 1.00, the top
    score of the pool). It still cannot take the lead: the pick is the
    first candidate that is neither a reference nor live. Before: the
    boosted live video led the list and was the pick, the reference sat
    second."""
    live_nb = ("lnb", "Ivan Torrent - Human Legacy (Live)", "Ivan Torrent - Topic")
    out = await _search(bothub_client,
                        [_p(REF, 0.95), _p(T2, 0.85), _p(live_nb, 0.80)],
                        "t2", reference=_MOBY, neighbors=["Ivan Torrent"])

    assert _final(out) == ([("t2", 0.85), ("lnb", 1.0), ("yref", 0.95)], "t2")


# ════ rule E: the choke point keeps what the tail demoted last ════

@pytest.mark.asyncio
async def test_official_first_guard_with_a_banned_reference(bothub_client):
    """The official-first guard fires (one record, a Topic upload under a
    fan cut): the fan is clamped to 0.75 and the pick is the official, as
    before — but the banned reference (0.95) no longer jumps to the head."""
    out = await _search(bothub_client,
                        [_p(FAN, 0.85), _p(OFF_TOPIC, 0.80), _p(REF, 0.95)],
                        "bfan", reference=_MOBY)

    assert _final(out) == ([("aoff", 0.80), ("bfan", 0.75), ("yref", 0.95)], "aoff")


@pytest.mark.asyncio
async def test_official_first_guard_reference_last_below_a_live_video(bothub_client):
    """The official-first guard fires with BOTH a banned reference and a
    live video in the pool. Its re-sort keeps the tail's blocks — the live
    video below the studio records, the reference the very last — although
    the reference outscored the live video (0.95 over 0.70): one "demoted"
    block ordered by score would put the reference ahead of it."""
    out = await _search(bothub_client,
                        [_p(FAN, 0.85), _p(OFF_TOPIC, 0.80), _p(LIVE, 0.70),
                         _p(REF, 0.95)],
                        "bfan", reference=_MOBY)

    assert _final(out) == ([("aoff", 0.80), ("bfan", 0.75), ("zlive", 0.70),
                            ("yref", 0.95)], "aoff")


@pytest.mark.asyncio
async def test_official_preference_guard_reference_last_below_a_live_video(
        bothub_client):
    """The official preference guard fires instead (the official upload is
    on the artist's own channel: only that guard recognises it) with a
    banned reference and a live video in the pool: the same block order —
    the live video below the studio records, the reference the very last.
    The guard ordered one "demoted" block by score until 25.11: [aoff 0.80,
    bfan 0.78, yref 0.95, zlive 0.70]."""
    out = await _search(bothub_client,
                        [_p(FAN, 0.85), _p(OFF, 0.80), _p(LIVE, 0.70), _p(REF, 0.95)],
                        "bfan", reference=_MOBY)

    assert _final(out) == ([("aoff", 0.80), ("bfan", 0.78), ("zlive", 0.70),
                            ("yref", 0.95)], "aoff")


@pytest.mark.asyncio
async def test_official_first_hand_off_never_lands_on_a_tail_demoted_upload(
        bothub_client):
    """Every candidate IS the reference (the LLM picked a fan cut of it).
    The official-first guard clamps the fan cut under the official upload
    and hands the demoted pick's slot to «the record's new leader» — the
    official upload of the reference, which the rank tail demoted. No
    non-demoted leader exists: the slot stays on the LLM's pick."""
    fan_cut = ("fcut", "Moby - Porcelain (Fan Cut)", "Fan Cuts")
    official = ("moff", "Moby - Porcelain", "Moby - Topic")
    out = await _search(bothub_client, [_p(fan_cut, 0.85), _p(official, 0.80)],
                        "fcut", reference=_MOBY)

    assert _final(out) == ([("moff", 0.80), ("fcut", 0.75)], "fcut")
    assert _tags(out) == {"moff": (True, False), "fcut": (True, False)}


@pytest.mark.asyncio
async def test_variant_guard_with_a_banned_reference(bothub_client):
    """«slowed» requested. The reference and the clamped original tie at
    0.70 and «yref» sorts before «zorig»: a plain (-score, video_id) sort
    put the reference ahead of the original. The requested variant wins
    either way; the reference must still be last."""
    original = ("zorig", "Ivan Torrent - Human Legacy", "Ivan Torrent Fans")
    slowed = ("vslow", "Ivan Torrent - Human Legacy (Slowed)", "Ivan Torrent Fans")
    out = await _search(bothub_client,
                        [_p(REF, 0.95), _p(original, 0.85), _p(slowed, 0.75)],
                        "zorig", reference=_MOBY, variant="slowed")

    assert _final(out) == ([("vslow", 0.75), ("zorig", 0.70), ("yref", 0.70)], "vslow")


@pytest.mark.asyncio
async def test_artist_scope_a_live_match_follows_the_studio_matches(bothub_client):
    """this_track for a bare artist («Depeche Mode»; the scope guard is the
    third choke-point re-sort). The pool: another band's track (0.70), a
    live video of the band (0.60, the LLM's pick) and a studio song of the
    band (0.55). The pick is the studio song either way (the guard follows
    it by video_id) — but before, the guard's re-sort lifted the live video
    to the head of the list: [dm1 0.60, dm2 0.55, x1 0.50]."""
    other = ("x1", "Some Other Band - Song", "Other Band")
    live_dm = ("dm1", "Depeche Mode - Enjoy the Silence (Live)", "Depeche Mode - Topic")
    studio_dm = ("dm2", "Depeche Mode - Personal Jesus", "Depeche Mode - Topic")
    out = await _search(bothub_client,
                        [_p(other, 0.70), _p(live_dm, 0.60), _p(studio_dm, 0.55)],
                        "dm1", intent="this_track",
                        target={"artist": "Depeche Mode", "track": None},
                        text="найди песни depeche mode")

    assert out.scope_artist == "Depeche Mode"
    assert _final(out) == ([("dm2", 0.55), ("dm1", 0.60), ("x1", 0.50)], "dm2")
    assert _tags(out)["dm1"] == (False, True)


@pytest.mark.asyncio
async def test_artist_scope_the_band_own_upload_wins_over_another_band(bothub_client):
    """The scope guard's own invariant outlives the tail order: a match of
    the scope artist outranks every non-match, live or not. The band's only
    upload in the pool is a live video (the LLM's pick); the rank tail
    hands the pick to the other band's track, and the guard gives it to
    the band's video — as before this pass. (With a plain "demoted last"
    key the other band's track sorted first and became the answer.)"""
    other = ("x1", "Some Other Band - Song", "Other Band")
    live_dm = ("dm1", "Depeche Mode - Enjoy the Silence (Live)", "Depeche Mode - Topic")
    out = await _search(bothub_client, [_p(other, 0.70), _p(live_dm, 0.60)],
                        "dm1", intent="this_track",
                        target={"artist": "Depeche Mode", "track": None},
                        text="найди песни depeche mode")

    assert _final(out) == ([("dm1", 0.60), ("x1", 0.55)], "dm1")


# ════ rule F: the rerank path ════

@pytest.mark.asyncio
async def test_rerank_pool_builds_untagged_copies(bothub_client):
    """rerank_pool (the refinement path of the bot and the site) rebuilds
    every candidate with Candidate(...): the rank-tail tags are not among
    the fields it passes, so a tail-demoted candidate arrives there WITHOUT
    stale tags, and nothing downstream can read a tag off its output."""
    pool = [Candidate("v1", "Moby - Porcelain", "Moby - Topic", 300, 10, 0.95,
                      ref_banned=True),
            Candidate("v2", "Band - Hit (Live)", "Band", 300, 10, 0.90,
                      is_noise=True, live_demoted=True),
            Candidate("v3", "Ivan Torrent - Human Legacy", "Ivan Torrent Fans",
                      300, 10, 0.85)]

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        return {"ranked": [{"video_id": c.video_id, "score": c.score, "rationale": "ok"}
                           for c in pool],
                "best_index": 0, "confidence": "high", "verdict": "ok",
                "need_clarify": False, "clarify_question": ""}

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        out = await rerank_pool("похожее на Moby - Porcelain", bothub_client, pool,
                                reference=_MOBY)

    assert out is not None
    assert {c.video_id for c in out.candidates} == {"v1", "v2", "v3"}
    assert all(c is not p for c in out.candidates for p in pool)       # copies
    assert not any(c.ref_banned or c.live_demoted for c in out.candidates)
