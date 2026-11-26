"""Official preference for «похожее» (owner's decision 24.11.2026, backlog 31).

Live case 24.11: «similar to Europa Universalis 4 Conflict in Caribbean
Soundtrack - DejvCz» crowned «Two Steps From Hell - Heart of Courage
(Extended Version)» from the fan channel «afrosmaximus» while the official
«Two Steps From Hell - Heart of Courage» sat lower in the same pool. The
official-first guard groups by RECORD; this guard groups by PERFORMER and,
for intent="similar" only, clamps a performer's other uploads that score up
to 0.10 above the performer's best official original.

Contract under test (services/llm_search.py, after the review of 24.11):
  - official_preference_guard(out, intent, query_text, variant): the intent
    gate ("similar" after _normalize_intent), the 0.10 gap window, the
    clamp to max(0.0, best official - 0.02), the re-sort, the best_index
    hand-off to the official, one INFO line per run;
  - it runs in the search_candidates choke point AFTER the official-first
    guard (which keeps its 0.05 clamp when it fires first) and BEFORE the
    variant-first guard (a requested variant still wins);
  - what the rank tail demoted BY POSITION — the banned reference, live
    recordings, tagged ref_banned / live_demoted in pipelines/legacy.py —
    keeps its score, so it takes no part in the guard, stays last through
    the re-sort and never receives the no-repeat shift;
  - the re-sort keeps the incoming order of every tie the guard did not
    create (the zero-score tail demote_same_source built must not shuffle);
  - the ANCHOR side is official by CHANNEL evidence only (Topic / VEVO /
    channel naming the performer — never «official» in the title) AND an
    original recording (no variant marker, not flagged as noise);
  - the user's wording naming an edit version the rank tail has no
    canonical variant for (covers, karaoke, «расширенная версия»...) keeps
    the guard out;
  - performer key precedence: canonical_artist, then the title prefix
    before the first dash, then the channel minus " - Topic"/VEVO; an
    empty key never groups;
  - the one new sentence lives in _RANK_RULES_SIMILAR alone.

Conventions mirror tests/test_music_quality_guards.py and
tests/test_search_choke.py: BothubClient.chat_json patched with a fake
(extract + rank dicts, already parsed), search_metadata patched, the choke
point driven either through the real SimilarPipeline or through a stubbed
route(). No network.
"""
import logging
from unittest.mock import patch

import pytest

from services.llm_search import (
    _RANK_RULES_FROM_SOURCE,
    _RANK_RULES_MOOD,
    _RANK_RULES_SIMILAR,
    _RANK_RULES_STRICT,
    SYSTEM_EXTRACT,
    SYSTEM_RANK,
    SYSTEM_RANK_FROM_SOURCE,
    SYSTEM_RANK_MOOD,
    SYSTEM_RANK_SIMILAR,
    SYSTEM_RANK_STRICT,
    Candidate,
    SearchOut,
    search_candidates,
)


@pytest.fixture(autouse=True)
def _no_ytdlp_network():
    """Same guard as tests/test_similar_pipeline.py: the enrich step must
    not touch the network (the candidates here are fake, so nothing is
    enriched and canonical_artist stays empty unless a test simulates it)."""
    with patch("services.search._extract_info_no_dl", return_value=None):
        yield


# ════ the live pair ════

_FAN_T = "Two Steps From Hell - Heart of Courage (Extended Version)"
_FAN_CH = "afrosmaximus"
_OFF_T = "Two Steps From Hell - Heart of Courage"
_OFF_CH = "Two Steps From Hell"          # the artist's own channel: no
                                         # Topic/VEVO marker, never enriched here

_LOG = "official preference (similar)"
_LOG_1_1 = (_LOG + ": 1 candidate(s) clamped below official upload(s) "
            "in 1 group(s)")

_RULE = ("При прочих равных официальная запись исполнителя (канал Topic или "
         "VEVO, канал с именем исполнителя, «official» в названии) лучше "
         "любительской заливки, ремикса и расширенной версии.")

_TEXT = "похожее на эпичный оркестровый трек"
_CHOKE_TEXT = "похожее на трек Instant Crush"

# pool pieces shared by the end-to-end tests: (video_id, title, channel, views)
_FAN_E = ("bfan", _FAN_T, _FAN_CH, 2_000_000)
_OFF_E = ("aoff", _OFF_T, _OFF_CH, 40_000_000)
_V3 = ("cv3", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic", 9_000_000)
_LIVE = ("zlive", "Audiomachine - Guardians of Freedom (Live)",
         "AudiomachineVEVO", 50_000_000)
_REF = ("yref", "Porcelain", "Moby - Topic", 30_000_000)
_MOBY = {"artist": "Moby", "track": "Porcelain"}


def _c(vid, title, channel, score, canonical_artist="", duration=240,
       views=100_000, is_noise=False, ref_banned=False, live_demoted=False):
    c = Candidate(vid, title, channel, duration, views, score)
    c.canonical_artist = canonical_artist
    c.is_noise = is_noise
    c.ref_banned = ref_banned          # set by the rank tail's reference ban
    c.live_demoted = live_demoted      # set by the rank tail's live demotion
    return c


def _fan(vid="zfan", score=0.85, title=_FAN_T, channel=_FAN_CH):
    return _c(vid, title, channel, score)


def _off(vid="aoff", score=0.80, title=_OFF_T, channel=_OFF_CH):
    return _c(vid, title, channel, score)


def _out(cands, best_index=0, intent="similar"):
    """A pipeline-shaped SearchOut carrying exactly the crafted pool."""
    return SearchOut(intent=intent, signals={}, queries=["test query"],
                     assoc=[], candidates=cands, best_index=best_index,
                     confidence="high", verdict="ok")


def _guard():
    """The public guard (lazy import: each test fails on its own assertion
    if the name ever disappears, not on collection)."""
    from services.llm_search import official_preference_guard
    return official_preference_guard


def _log_lines(caplog):
    return [r.getMessage() for r in caplog.records
            if _LOG in r.getMessage()]


def _order(out):
    """[(video_id, score), ...] of the final list, scores rounded to the
    guard's own 4 decimals."""
    return [(c.video_id, round(c.score, 4)) for c in out.candidates]


def _recent(titles):
    """A store read answering «these bests were delivered lately»."""
    async def fake(user_id, limit=20):
        return list(titles)
    return fake


def _entry(e):
    vid, title, channel, views = e
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": 300, "views": views}


# ════ 1. end to end through the real SimilarPipeline ════

async def _search(bothub_client, entries, scored, pick=None, intent="similar",
                  reference=None, text=_TEXT, recent=None, canonical=None):
    """search_candidates over the real pipeline. LLM#1 answers `intent`
    with `reference` (the resolve probe, per_query=3, finds nothing);
    YouTube returns `entries`; LLM#2 answers `scored` and picks `pick` (the
    first by default). `canonical` simulates the enrich layer (video_id ->
    canonical_artist). `recent` switches on the bot-style no-repeat path:
    user_id=42 and these titles delivered lately."""
    ids = [v for v, _ in scored]

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        if gen_name == "llm-extract":
            return {"intro": "", "intent": intent,
                    "signals": {"language": "ru"},
                    "target": {"artist": None, "track": None},
                    "reference": dict(reference or {}),
                    "association_candidates": [],
                    "queries": ["epic orchestral trailer music"]}
        return {"ranked": [{"video_id": v, "score": s, "rationale": "ok"}
                           for v, s in scored],
                "best_index": ids.index(pick or ids[0]), "confidence": "high",
                "verdict": "ok", "need_clarify": False, "clarify_question": ""}

    async def cap(queries, per_query=20, on_progress=None):
        return [] if per_query == 3 else [_entry(e) for e in entries]

    async def fake_enrich(cands, metadata_svc=None, top_n=5):
        """The enrich layer's effect and nothing else (no ytdlp, no Last.fm):
        the top slice comes back as copies carrying canonical_artist."""
        return [dict(c, canonical_artist=(canonical or {}).get(c["video_id"], ""))
                for c in cands[:top_n]] + list(cands[top_n:])

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat), \
         patch("services.llm_search.search_metadata", side_effect=cap), \
         patch("services.llm_search.enrich_candidates", side_effect=fake_enrich), \
         patch("services.store.get_recent_best_titles", new=_recent(recent or [])):
        return await search_candidates(text, bothub_client,
                                       user_id=42 if recent is not None else None)


@pytest.mark.asyncio
async def test_live_pair_official_leads_and_fan_extended_is_clamped(
        bothub_client, caplog):
    """The 24.11 pair: the fan «(Extended Version)» at 0.85 over the official
    upload on the artist's own channel at 0.80 (not enriched, so the
    official-first guard has no official to anchor on) -> the official heads
    the list, the fan is clamped to 0.80 - 0.02 = 0.78, best_index sits on
    the official, exactly one INFO line reports it."""
    entries = [_FAN_E, _OFF_E]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, [("bfan", 0.85), ("aoff", 0.80)])

    assert [c.video_id for c in out.candidates] == ["aoff", "bfan"]
    official, fan = out.candidates
    assert official.score == pytest.approx(0.80)      # the official is untouched
    assert fan.score == pytest.approx(0.78)
    assert out.candidates[out.best_index].video_id == "aoff"
    assert _log_lines(caplog) == [_LOG_1_1]
    assert "official-first guard" not in caplog.text   # the old guard had no official


@pytest.mark.asyncio
async def test_same_performer_other_record_official_still_leads(
        bothub_client, caplog):
    """The point of grouping by PERFORMER: the fan upload and the official
    upload are DIFFERENT records here (no token overlap), so the
    official-first guard cannot pair them; the performer guard does."""
    entries = [_FAN_E,
               ("off1", "Two Steps From Hell - Strength of a Thousand Men",
                "Two Steps From Hell - Topic", 30_000_000)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, [("bfan", 0.85), ("off1", 0.80)])

    assert [c.video_id for c in out.candidates] == ["off1", "bfan"]
    assert out.candidates[1].score == pytest.approx(0.78)
    assert out.candidates[out.best_index].video_id == "off1"
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
async def test_studio_upload_stays_above_the_only_official_live_video(
        bothub_client, caplog):
    """The guard is for the ORIGINAL recording. When the performer's only
    official upload in the pool is a live video, it is no anchor: the rank
    tail's live demotion stands and the studio upload keeps the lead and
    the pick, scores untouched."""
    entries = [_FAN_E, ("live1", "Two Steps From Hell - Heart of Courage (Live)",
                        _OFF_CH, 50_000_000)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, [("bfan", 0.85), ("live1", 0.80)])

    assert [c.video_id for c in out.candidates] == ["bfan", "live1"]
    assert [c.score for c in out.candidates] == [0.85, 0.80]
    assert out.candidates[out.best_index].video_id == "bfan"
    assert _log_lines(caplog) == []


# --- the rank tail's positional demotions survive the guard (review, item 1) ---

@pytest.mark.asyncio
async def test_banned_reference_stays_last(bothub_client, caplog):
    """The reference ban moves the reference to the tail BY POSITION and
    keeps its score: a re-sort by score pulled «Porcelain» (0.95) straight
    back to the head of the answer."""
    entries = [_FAN_E, _OFF_E, _V3, _REF]
    scored = [("bfan", 0.85), ("aoff", 0.80), ("cv3", 0.70), ("yref", 0.95)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, scored, reference=_MOBY)

    assert _order(out) == [("aoff", 0.80), ("bfan", 0.78), ("cv3", 0.70),
                           ("yref", 0.95)]
    assert out.candidates[out.best_index].video_id == "aoff"
    assert out.candidates[-1].ref_banned is True
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
async def test_live_upload_stays_last(bothub_client, caplog):
    """The live demotion sank the live video below the studio records by
    position; the guard's re-sort lifted it over the weaker studio ones."""
    entries = [_FAN_E, _OFF_E, _V3, _LIVE]
    scored = [("bfan", 0.85), ("aoff", 0.80), ("cv3", 0.70), ("zlive", 0.75)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, scored)

    assert _order(out) == [("aoff", 0.80), ("bfan", 0.78), ("cv3", 0.70),
                           ("zlive", 0.75)]
    assert out.candidates[out.best_index].video_id == "aoff"
    assert out.candidates[-1].live_demoted is True
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
async def test_review_repro_reference_and_live_upload_stay_last(
        bothub_client, caplog):
    """The review's pool verbatim: the fan upload (best) over the official,
    a third candidate, a live video at 0.90 and the reference at 0.95. Both
    demoted uploads stay last with their scores, the official leads."""
    entries = [_FAN_E, _OFF_E, _V3, _LIVE, _REF]
    scored = [("bfan", 0.85), ("aoff", 0.80), ("cv3", 0.70),
              ("zlive", 0.90), ("yref", 0.95)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, entries, scored, reference=_MOBY)

    order = [c.video_id for c in out.candidates]
    assert order[:3] == ["aoff", "bfan", "cv3"]
    assert set(order[3:]) == {"yref", "zlive"}        # both stay last
    assert {c.video_id: c.score for c in out.candidates} == pytest.approx(
        {"aoff": 0.80, "bfan": 0.78, "cv3": 0.70, "yref": 0.95, "zlive": 0.90})
    assert out.candidates[out.best_index].video_id == "aoff"
    tags = {c.video_id: (c.ref_banned, c.live_demoted) for c in out.candidates}
    assert tags["yref"] == (True, False) and tags["zlive"] == (False, True)


@pytest.mark.asyncio
async def test_same_source_tail_keeps_its_zero_score_order(bothub_client):
    """wave 36 (demote_same_source) sends the reference's own source to the
    END of the pool before the rank; the ranker leaves those tracks at 0.0
    and their order must survive the guard's re-sort (the video_ids are
    deliberately NOT in alphabetical order). The reference names no artist,
    so no reference-ban sort runs in front of the guard."""
    reference = {"artist": None, "track": "Conflict in the Caribbean",
                 "source": "Europa Universalis 4"}
    own_source = [
        ("zeu1", "Europa Universalis IV Main Theme", "Paradox Interactive", 900_000),
        ("aeu2", "Pain is Salvation | Europa Universalis 5 OST",
         "HakanGlanteVEVO", 800_000),
        ("meu3", "Europa Universalis 4 Conflict in Caribbean Soundtrack",
         "DejvCz", 700_000),
    ]
    scored = [("bfan", 0.85), ("aoff", 0.80), ("cv3", 0.70),
              ("zeu1", 0.0), ("aeu2", 0.0), ("meu3", 0.0)]
    out = await _search(bothub_client, [_FAN_E, _OFF_E, _V3] + own_source,
                        scored, reference=reference)

    assert [c.video_id for c in out.candidates] == [
        "aoff", "bfan", "cv3", "zeu1", "aeu2", "meu3"]
    assert out.candidates[out.best_index].video_id == "aoff"


@pytest.mark.asyncio
async def test_no_repeat_shift_never_picks_the_reference(bothub_client, caplog):
    """Bot-style flow (user_id, the official delivered lately): the only
    fresh candidate above the 0.45 trust bar is the banned reference — the
    shift used to crown it. It keeps the honest repeat instead."""
    weak = ("cv3", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic", 9_000_000)
    scored = [("bfan", 0.85), ("aoff", 0.80), ("cv3", 0.30), ("yref", 0.95)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, [_FAN_E, _OFF_E, weak, _REF], scored,
                            reference=_MOBY, recent=[_OFF_T])

    assert [c.video_id for c in out.candidates] == ["aoff", "bfan", "cv3", "yref"]
    assert out.candidates[out.best_index].video_id == "aoff"
    assert "no-repeat" in caplog.text and "keeping the honest repeat" in caplog.text


# --- a banned upload is never the anchor (review, item 2) ---

@pytest.mark.asyncio
async def test_banned_upload_is_never_the_anchor_enriched(bothub_client, caplog):
    """The review's enriched repro. The fan upload carries the performer
    through canonical_artist; the performer's Topic upload in the pool IS
    the reference itself (banned to the tail by the rank tail). It used to
    become the anchor, the fan was clamped under it and the pick landed on
    the reference (match_score 0.0). The fan stays the answer, as before
    the guard existed."""
    lab1 = ("lab1", "Strength of a Thousand Men", "Colossal Trailer Music", 1_000_000)
    banned = ("zref", "Heart of Courage", "Two Steps From Hell - Topic", 40_000_000)
    scored = [("lab1", 0.85), ("cv3", 0.70), ("zref", 0.80)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(
            bothub_client, [lab1, _V3, banned], scored,
            reference={"artist": "Two Steps From Hell", "track": "Heart of Courage"},
            canonical={"lab1": "Two Steps From Hell"})

    assert _order(out) == [("lab1", 0.85), ("cv3", 0.70), ("zref", 0.80)]
    assert out.candidates[out.best_index].video_id == "lab1"
    assert out.candidates[-1].ref_banned is True
    assert _log_lines(caplog) == []


@pytest.mark.asyncio
async def test_banned_upload_sharing_the_folded_key_is_no_anchor(
        bothub_client, caplog):
    """The review's non-enriched repro: «ACDC - Thunderstruck» folds to the
    same performer key as the banned «AC/DC - Topic» upload. Same key, but
    a banned upload is never grouped, so never an anchor."""
    fan = ("bfan", "ACDC - Thunderstruck", "ACDC Fans", 1_000_000)
    banned = ("zref", "Thunderstruck", "AC/DC - Topic", 40_000_000)
    scored = [("bfan", 0.85), ("zref", 0.80)]
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, [fan, banned], scored,
                            reference={"artist": "AC/DC", "track": "Thunderstruck"})

    assert _order(out) == [("bfan", 0.85), ("zref", 0.80)]
    assert out.candidates[out.best_index].video_id == "bfan"
    assert out.candidates[-1].ref_banned is True
    assert _log_lines(caplog) == []


# --- only an original recording anchors (review, item 4) ---

@pytest.mark.asyncio
async def test_official_instrumental_is_no_anchor(bothub_client, caplog):
    """The review's repro: a fan's studio upload at 0.85 over the official
    Topic upload of the INSTRUMENTAL of another song at 0.80. The studio
    upload stays first, as before the guard existed."""
    studio = ("bfan", _OFF_T, "Trailer Music Fans", 2_000_000)
    instrumental = ("aoff", "Two Steps From Hell - Strength of a Thousand Men (Instrumental)",
                    "Two Steps From Hell - Topic", 40_000_000)
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, [studio, instrumental],
                            [("bfan", 0.85), ("aoff", 0.80)])

    assert _order(out) == [("bfan", 0.85), ("aoff", 0.80)]
    assert out.candidates[out.best_index].video_id == "bfan"
    assert _log_lines(caplog) == []


# --- the user's wording outranks the guard (review, item 6) ---

@pytest.mark.asyncio
async def test_query_asking_for_covers_disables_the_guard(bothub_client, caplog):
    """The review's repro: «похожее на эпичное, только каверы». The cover at
    0.85 stays above the official upload of another record at 0.80."""
    cover = ("bcov", "Two Steps From Hell - Victory (Cover)", "Cover Band", 2_000_000)
    official = ("aoff", "Two Steps From Hell - Strength of a Thousand Men",
                "Two Steps From Hell - Topic", 40_000_000)
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _search(bothub_client, [cover, official],
                            [("bcov", 0.85), ("aoff", 0.80)],
                            text="похожее на эпичное, только каверы")

    assert _order(out) == [("bcov", 0.85), ("aoff", 0.80)]
    assert out.candidates[out.best_index].video_id == "bcov"
    assert _log_lines(caplog) == []


# ════ 2. the choke point: wiring, gates, order ════

class _StubPipeline:
    """route() stand-in: run() returns the SearchOut crafted by the test
    (the choke point's own seam, as in tests/test_search_choke.py)."""

    def __init__(self, out):
        self._out = out

    async def run(self, ctx):
        return self._out


async def _choke(bothub_client, out, intent="similar", variant=None,
                 user_id=None, text=_CHOKE_TEXT):
    """search_candidates with LLM#1 mocked to `intent` (optionally a
    requested `variant`) and route() mocked to a pipeline returning `out`."""
    extract = {"intro": "", "intent": intent, "signals": {}, "sonic": {},
               "target": {"artist": None, "track": None, "variant": variant},
               "reference": {"artist": None, "track": None},
               "association_candidates": [], "queries": ["test query 1"]}

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        return extract

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat), \
         patch("services.llm_search.route", return_value=_StubPipeline(out)):
        return await search_candidates(text, bothub_client, user_id=user_id)


@pytest.mark.asyncio
async def test_choke_clamps_close_fan_below_official_and_logs_once(
        bothub_client, caplog):
    """The guard is wired into search_candidates for intent=similar: the
    pool arrives fan-first, leaves official-first, and the pick moves to
    the official."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, _out([_fan(), _off()]))

    assert [c.video_id for c in out.candidates] == ["aoff", "zfan"]
    assert [c.score for c in out.candidates] == pytest.approx([0.80, 0.78])
    assert out.candidates[out.best_index].video_id == "aoff"
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["this_track", "from_source", "mood", "surprise"])
async def test_choke_other_intents_untouched(bothub_client, caplog, intent):
    """The same pool under every other intent: order, scores and the pick
    stand exactly as ranked (other intents legitimately prefer live/remix
    uploads; from_source covers its analog chain too, whose SearchOut.intent
    stays from_source). The variant spelling «similar_tracks» is the
    in-test control: it normalizes to similar and does clamp."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        other = await _choke(bothub_client, _out([_fan(), _off()], intent=intent),
                             intent=intent)

    assert [c.video_id for c in other.candidates] == ["zfan", "aoff"]
    assert [c.score for c in other.candidates] == [0.85, 0.80]
    assert other.best_index == 0
    assert _log_lines(caplog) == []

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        same = await _choke(bothub_client, _out([_fan(), _off()], intent="similar_tracks"),
                            intent="similar_tracks")
    assert [c.video_id for c in same.candidates] == ["aoff", "zfan"]
    assert same.candidates[1].score == pytest.approx(0.78)
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
async def test_choke_runs_after_the_official_first_guard(bothub_client, caplog):
    """Order in the tail: when the official IS recognizable without
    enrichment (a Topic channel) and shares the record, the official-first
    guard fires first with its own 0.05 clamp and the performer guard has
    nothing left to do (no second clamp, no second log line). Were the
    performer guard to run first, the fan would land at 0.78 under a
    «official preference» line instead."""
    topic_official = _off("aoff", 0.80, channel="Two Steps From Hell - Topic")
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, _out([_fan(), topic_official]))

    assert [c.video_id for c in out.candidates] == ["aoff", "zfan"]
    assert out.candidates[1].score == pytest.approx(0.75)    # 0.80 - 0.05
    assert out.candidates[out.best_index].video_id == "aoff"
    assert "official-first guard: demoted 1 fan copie(s)" in caplog.text
    assert _log_lines(caplog) == []


@pytest.mark.asyncio
async def test_choke_variant_guard_keeps_the_last_word(bothub_client, caplog):
    """The user asked for the extended version: the performer guard clamps
    the fan edit under the original (0.78), and the variant guard that runs
    AFTER it presses the original below the requested edit — the edit leads
    again and is the pick."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, _out([_fan(), _off()]),
                           variant="extended")

    assert [c.video_id for c in out.candidates] == ["zfan", "aoff"]
    assert out.candidates[0].score == pytest.approx(0.78)
    assert out.candidates[1].score == pytest.approx(0.73)    # 0.78 - 0.05
    assert out.candidates[out.best_index].video_id == "zfan"
    assert _log_lines(caplog) == [_LOG_1_1]
    assert "variant guard: demoted 1 non-matching" in caplog.text


@pytest.mark.asyncio
async def test_choke_wording_gate_is_fed_from_the_query(bothub_client, caplog):
    """The choke point hands the guard the user's text: a wording that asks
    for covers keeps it out even though the pool itself names no version."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, _out([_fan(), _off()]),
                           text="похожее на эпичное, только каверы")

    assert _order(out) == [("zfan", 0.85), ("aoff", 0.80)]
    assert out.best_index == 0
    assert _log_lines(caplog) == []


@pytest.mark.asyncio
async def test_choke_keeps_tail_demoted_last_and_untouched(bothub_client, caplog):
    """The review's repro pool as the choke point receives it: the rank
    tail already placed the live video and the banned reference last (by
    position, scores untouched). The guard clamps the fan and leaves the
    two exactly where they were — last, scores untouched (the demoted block
    orders by those scores: 0.95 before 0.90)."""
    out = _out([
        _fan("bfan"), _off("aoff"),
        _c("cv3", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic", 0.70),
        _c("zlive", "Audiomachine - Guardians of Freedom (Live)",
           "AudiomachineVEVO", 0.90, is_noise=True, live_demoted=True),
        _c("yref", "Porcelain", "Moby - Topic", 0.95, ref_banned=True),
    ])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, out)

    assert [c.video_id for c in out.candidates][:3] == ["aoff", "bfan", "cv3"]
    assert {c.video_id: c.score for c in out.candidates} == pytest.approx(
        {"aoff": 0.80, "bfan": 0.78, "cv3": 0.70, "zlive": 0.90, "yref": 0.95})
    assert out.candidates[out.best_index].video_id == "aoff"
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.asyncio
@pytest.mark.parametrize("demoted", ["banned", "live"])
async def test_choke_no_repeat_shift_skips_tail_demoted(bothub_client, caplog,
                                                        demoted):
    """The no-repeat shift of the choke point: the official was delivered
    lately, the only fresh candidate above the trust bar is a tail-demoted
    upload (the banned reference / a live video) — it must not take the
    slot; the honest repeat stands. Nothing is clamped here, so the shift
    is the only thing that acts."""
    tail = (_c("yref", "Porcelain", "Moby - Topic", 0.95, ref_banned=True)
            if demoted == "banned" else
            _c("zlive", "Two Steps From Hell - Victory (Live)", _OFF_CH, 0.95,
               is_noise=True, live_demoted=True))
    out = _out([_off("aoff", 0.80), _fan("bfan", 0.78),
                _c("cv3", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic", 0.30),
                tail])
    with patch("services.store.get_recent_best_titles", new=_recent([_OFF_T])), \
         caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await _choke(bothub_client, out, user_id=42)

    assert out.candidates[out.best_index].video_id == "aoff"
    assert "no-repeat" in caplog.text and "keeping the honest repeat" in caplog.text
    assert _log_lines(caplog) == []      # the guard itself had nothing to do


# ════ 3. the guard itself: window, grouping, best_index ════

@pytest.mark.parametrize("fan_score, off_score, clamps, fan_after", [
    (0.90, 0.80, True, 0.78),      # exactly 0.10: the official is close
    # 0.10, but 0.10000000000000009 and 0.10000000000000003 in binary:
    (0.93, 0.83, True, 0.81),      # without the rounding both would read
    (0.52, 0.42, True, 0.40),      # as "wider than the window": no clamp
    (0.81, 0.80, True, 0.78),      # a hair above
    (0.91, 0.80, False, 0.91),     # 0.11: the fan legitimately won
    (0.951, 0.85, False, 0.951),   # 0.101: the rounding does not widen the window
    (0.95, 0.80, False, 0.95),     # the live-looking clear win
    (0.80, 0.80, False, 0.80),     # nothing above the official
    (0.79, 0.80, False, 0.79),
])
def test_gap_window(fan_score, off_score, clamps, fan_after, caplog):
    guard = _guard()
    out = _out([_fan(score=fan_score), _off(score=off_score)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        moved = guard(out, "similar")

    assert moved == (1 if clamps else 0)
    scores = {c.video_id: c.score for c in out.candidates}
    assert scores["zfan"] == pytest.approx(fan_after)
    assert scores["aoff"] == pytest.approx(off_score)
    # a run that moved re-sorts; a no-op leaves the list exactly as it came
    assert [c.video_id for c in out.candidates] == (
        ["aoff", "zfan"] if clamps else ["zfan", "aoff"])
    assert (out.candidates[out.best_index].video_id == "aoff") is clamps
    assert len(_log_lines(caplog)) == (1 if clamps else 0)


def test_gap_over_threshold_fan_keeps_its_win_with_a_control(caplog):
    """A fan more than 0.10 above its official keeps both the lead and the
    pick, while in the SAME run a close pair of another performer is
    clamped: the wide-gap group was left alone by decision, not because
    the guard slept."""
    guard = _guard()
    out = _out([_fan("zfan", 0.95), _c("cfan", _FAN_T.replace("Two Steps From Hell", "Audiomachine"),
                                       "Trailer Music Fans", 0.85),
                _off("aoff", 0.80),
                _c("coff", "Audiomachine - Heart of Courage", "Audiomachine - Topic", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        moved = guard(out, "similar")

    assert moved == 1
    assert _order(out) == [("zfan", 0.95), ("aoff", 0.80), ("coff", 0.80),
                           ("cfan", 0.78)]
    assert out.candidates[out.best_index].video_id == "zfan"
    assert _log_lines(caplog) == [_LOG_1_1]


@pytest.mark.parametrize("pair", [
    # no official in the group: two fan uploads of one performer
    (["afan1", "Audiomachine - Guardians of Freedom", "Trailer Music Fans", 0.86],
     ["afan2", "Audiomachine - Blackheart", "Epic Music Lovers", 0.82]),
    # official only: two official uploads of one performer
    (["boff1", "Audiomachine - Guardians of Freedom", "Audiomachine - Topic", 0.86],
     ["boff2", "Audiomachine - Blackheart", "AudiomachineVEVO", 0.82]),
])
def test_fan_only_and_official_only_groups_untouched(pair, caplog):
    """A group needs BOTH sides. Each untouched pair (Audiomachine) rides
    in the same run as the live pair (Two Steps From Hell — the control
    that does move)."""
    guard = _guard()
    a, b = pair
    out = _out([_c(*a), _fan("zfan", 0.85), _c(*b), _off("aoff", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        moved = guard(out, "similar")

    assert moved == 1
    assert _order(out) == [(a[0], a[3]), (b[0], b[3]), ("aoff", 0.80),
                           ("zfan", 0.78)]
    assert out.best_index == 0                      # the unclamped leader keeps the slot
    assert _log_lines(caplog) == [_LOG_1_1]


def test_official_of_another_performer_never_clamps(caplog):
    """Minimal pair, identical scores: a fan upload of performer A is NOT
    clamped by an official upload of performer B; make that official an
    upload of A and the same fan is clamped."""
    guard = _guard()
    fan_a = _c("zfan", "Audiomachine - Guardians of Freedom (Extended Version)",
               "Trailer Music Fans", 0.85)
    official_b = _off("aoff", 0.80)

    other = _out([fan_a, official_b])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(other, "similar") == 0
    assert _order(other) == [("zfan", 0.85), ("aoff", 0.80)]
    assert other.best_index == 0
    assert _log_lines(caplog) == []

    same = _out([fan_a, _c("aoff", "Audiomachine - Protectors of the Earth",
                           "Audiomachine - Topic", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(same, "similar") == 1
    assert _order(same) == [("aoff", 0.80), ("zfan", 0.78)]


def test_every_fan_above_off_top_clamps_and_ties_break_by_video_id(caplog):
    """Two fan edits of one performer above its official: BOTH clamp to the
    same score and order by video_id, whatever their original order."""
    guard = _guard()
    out = _out([
        _c("zfan2", "Two Steps From Hell - Victory (Extended Version)",
           "EpicTrailerEdits", 0.84),
        _c("mfan1", "Two Steps From Hell - Strength of a Thousand Men (Extended)",
           _FAN_CH, 0.83),
        _off("aoff", 0.80),
    ])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        moved = guard(out, "similar")

    assert moved == 2
    assert _order(out) == [("aoff", 0.80), ("mfan1", 0.78), ("zfan2", 0.78)]
    assert out.candidates[out.best_index].video_id == "aoff"
    assert _log_lines(caplog) == [_LOG + ": 2 candidate(s) clamped below "
                                  "official upload(s) in 1 group(s)"]


def test_ties_the_guard_did_not_create_keep_their_order(caplog):
    """The re-sort is stable for everything it did not re-score: equal
    scores keep their incoming order (video_id breaks ties only among the
    clamped uploads)."""
    guard = _guard()
    out = _out([
        _fan("zfan", 0.85),                                        # clamped to 0.78
        _c("wthird", "Ivan Torrent - Human Legacy", "Ivan Torrent - Topic", 0.78),
        _c("mthird", "Audiomachine - Guardians of Freedom", "Audiomachine - Topic", 0.78),
        _c("afourth", "Brand X - Some Song", "Some Channel", 0.0),
        _c("bfourth", "Brand X - Another Song", "Some Channel", 0.0),
        _off("aoff", 0.80),
    ])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert [c.video_id for c in out.candidates] == [
        "aoff", "wthird", "mthird", "zfan", "afourth", "bfourth"]


def test_two_groups_reported_in_one_line(caplog):
    """Two performers, one close pair each: two clamps in two groups, one
    INFO line for the whole run."""
    guard = _guard()
    out = _out([_fan("zfan", 0.85),
                _c("cfan", "Audiomachine - Guardians of Freedom (Extended Version)",
                   "Trailer Music Fans", 0.84),
                _off("aoff", 0.80),
                _c("coff", "Audiomachine - Protectors of the Earth",
                   "Audiomachine - Topic", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        moved = guard(out, "similar")

    assert moved == 2
    assert [c.video_id for c in out.candidates] == ["aoff", "coff", "cfan", "zfan"]
    assert _log_lines(caplog) == [_LOG + ": 2 candidate(s) clamped below "
                                  "official upload(s) in 2 group(s)"]


def test_best_index_follows_the_clamped_pick_to_the_official(caplog):
    """The ranker's pick was the clamped fan: its slot goes to the official
    of the same performer, even when a candidate of another performer
    scores higher. A pick that was not clamped keeps following its own
    video_id."""
    guard = _guard()
    other_performer = _c("xoff", "Audiomachine - Guardians of Freedom",
                         "Audiomachine - Topic", 0.90)

    out = _out([other_performer, _fan(), _off()], best_index=1)
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        guard(out, "similar")
    assert [c.video_id for c in out.candidates] == ["xoff", "aoff", "zfan"]
    assert out.candidates[out.best_index].video_id == "aoff"

    out = _out([other_performer, _fan(), _off()], best_index=0)
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        guard(out, "similar")
    assert out.candidates[out.best_index].video_id == "xoff"

    # the pick was a fan BELOW the official (never clamped): it stays the pick
    out = _out([_c("chigh", "Two Steps From Hell - Victory (Extended Version)",
                   "afrosmaximus", 0.81),
                _off("aoff", 0.80),
                _c("blow", "Two Steps From Hell - Strength of a Thousand Men (Extended)",
                   "afrosmaximus", 0.79)], best_index=2)
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert [c.video_id for c in out.candidates] == ["aoff", "blow", "chigh"]
    assert out.candidates[out.best_index].video_id == "blow"


def test_unclamped_fan_tied_with_the_official_does_not_take_the_slot(caplog):
    """A fan sitting EXACTLY on the official's score is not above it, so it
    is not clamped and may come first in the list; the clamped pick's slot
    still goes to the official, never to that tied fan."""
    guard = _guard()
    out = _out([_fan("zfan", 0.85),
                _c("afan", "Two Steps From Hell - Victory (Extended Version)",
                   _FAN_CH, 0.80),
                _off("moff", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert [c.video_id for c in out.candidates] == ["afan", "moff", "zfan"]
    assert out.candidates[out.best_index].video_id == "moff"


def test_empty_performer_key_never_groups(caplog):
    """Nothing to group by — a title naming nobody on a nameless channel,
    next to an official upload of a compilation shelf: the pool stands."""
    guard = _guard()
    out = _out([
        _c("zfan", "Heart of Courage (Extended Version)", "", 0.85),
        _c("aoff", "Heart of Courage", "Various Artists - Topic", 0.80),
    ])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 0
    assert _order(out) == [("zfan", 0.85), ("aoff", 0.80)]
    assert _log_lines(caplog) == []


@pytest.mark.parametrize("pool_size", [0, 1])
def test_pool_without_two_sides_is_a_no_op(pool_size):
    """An empty pool and a lone official upload (a group with an anchor and
    nothing beside it) go through the main path and come back untouched,
    pick included."""
    guard = _guard()
    cands = [_off()][:pool_size]
    out = _out(cands, best_index=0 if cands else -1)
    assert guard(out, "similar") == 0
    assert _order(out) == [("aoff", 0.80)] * pool_size
    assert out.best_index == (0 if cands else -1)


@pytest.mark.parametrize("intent", ["this_track", "from_source", "mood",
                                    "surprise", None, "unknown_intent"])
def test_guard_gate_on_the_public_function(intent):
    """The gate lives in the public function itself: any intent but
    "similar" (normalized like the router) returns 0 and leaves the pool,
    its order and its pick untouched. The variant spelling normalizes to
    similar and does act."""
    guard = _guard()
    out = _out([_fan(), _off()])
    assert guard(out, intent) == 0
    assert _order(out) == [("zfan", 0.85), ("aoff", 0.80)]
    assert out.best_index == 0
    assert guard(_out([_fan(), _off()]), " SIMILAR_TRACKS ") == 1


def test_prefix_less_unenriched_fan_upload_is_not_grouped(caplog):
    """The boundary of the grouping rule: the PERFORMER KEY groups, never
    the record. A fan upload whose title names nobody («Heart of Courage
    (Extended Version)» on «afrosmaximus») carries its uploader as its key
    and so shares no group with «Heart of Courage» on «Two Steps From
    Hell». The same upload enriched with the real artist does —
    canonical_artist is the first evidence."""
    guard = _guard()
    title, official = "Heart of Courage (Extended Version)", _off()

    out = _out([_c("zfan", title, _FAN_CH, 0.85), official])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 0
    assert _order(out) == [("zfan", 0.85), ("aoff", 0.80)]
    assert _log_lines(caplog) == []

    enriched = _c("zfan", title, _FAN_CH, 0.85, canonical_artist=_OFF_CH)
    out = _out([enriched, official])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert _order(out) == [("aoff", 0.80), ("zfan", 0.78)]


def test_clamp_never_goes_below_zero(caplog):
    """An official the ranker did not score sits at 0.0: the clamp lands on
    0.0, never on -0.02, and the official still comes first."""
    guard = _guard()
    out = _out([_c("xoff", "Audiomachine - Guardians of Freedom",
                   "Audiomachine - Topic", 0.30),
                _fan("bfan", 0.05), _off("aoff", 0.0)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert _order(out) == [("xoff", 0.30), ("aoff", 0.0), ("bfan", 0.0)]
    assert all(c.score >= 0.0 for c in out.candidates)
    assert out.best_index == 0


# --- tail-demoted uploads take no part in the guard (review, items 1 and 2) ---

def test_banned_upload_is_never_grouped_anchored_or_clamped(caplog):
    """The banned reference shares the performer key with the fan upload
    and scores above it: it is not an anchor, so the fan is not clamped,
    and the pick stays where it was."""
    guard = _guard()
    banned = _c("yref", "Heart of Courage", "Two Steps From Hell - Topic", 0.95,
                ref_banned=True)

    out = _out([_fan("bfan"), banned])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 0
    assert _order(out) == [("bfan", 0.85), ("yref", 0.95)]
    assert out.best_index == 0
    assert _log_lines(caplog) == []


def test_live_demoted_upload_is_neither_clamped_nor_a_veto(caplog):
    """A live recording the rank tail sank keeps its raw score. It is not a
    clamp target, and it must not count as the group's best «other» upload
    either — otherwise its 0.95 would read as a wide gap and spare the
    studio fan upload next to it."""
    guard = _guard()
    live = _c("zlive", "Two Steps From Hell - Victory (Live)", _FAN_CH, 0.95,
              is_noise=True, live_demoted=True)
    out = _out([_fan("bfan", 0.85), _off("aoff", 0.80), live])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert _order(out) == [("aoff", 0.80), ("bfan", 0.78), ("zlive", 0.95)]
    assert out.candidates[out.best_index].video_id == "aoff"


def test_a_demoted_pick_is_never_followed(caplog):
    """Defensive branch: should the pick itself be a tail-demoted upload
    (the rank tail never leaves it so), the re-sort does not follow it —
    the slot index stays and the demoted upload never becomes the pick."""
    guard = _guard()
    live = _c("zlive", "Two Steps From Hell - Victory (Live)", _FAN_CH, 0.95,
              is_noise=True, live_demoted=True)
    out = _out([live, _fan("bfan", 0.85), _off("aoff", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert [c.video_id for c in out.candidates] == ["aoff", "bfan", "zlive"]
    assert out.best_index == 0
    assert out.candidates[out.best_index].video_id == "aoff"


def test_official_live_upload_is_never_the_anchor(caplog):
    """The guard exists for the ORIGINAL recording. An official LIVE upload
    (the artist's channel, a live title) is official by its channel, yet it
    is never the anchor and never a clamp target."""
    from services.llm_search import _is_official_channel, _is_original_upload

    flagged = _c("live", "Two Steps From Hell - Heart of Courage (Live)",
                 _OFF_CH, 0.80, is_noise=True, live_demoted=True)
    assert _is_official_channel(flagged)           # official evidence...
    assert not _is_original_upload(flagged)        # ...but not an original
    # not flagged as live by the filter (an explicitly requested version)
    # nor by the rank tail: the variant marker alone disqualifies it
    unflagged = _c("live", "Two Steps From Hell - Heart of Courage (Live)",
                   _OFF_CH, 0.80)
    assert not _is_original_upload(unflagged)

    guard = _guard()
    for live in (flagged, unflagged):
        out = _out([_fan(), live])
        with caplog.at_level(logging.INFO, logger="bot.llm_search"):
            assert guard(out, "similar") == 0
        assert _order(out) == [("zfan", 0.85), ("live", 0.80)]
        assert out.best_index == 0
        assert _log_lines(caplog) == []

    # next to a studio official: the live video is no clamp target either
    out = _out([_fan("bfan", 0.85),
                _c("blive", "Two Steps From Hell - Strength of a Thousand Men (Live)",
                   _OFF_CH, 0.82, is_noise=True, live_demoted=True),
                _off("moff", 0.80)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert guard(out, "similar") == 1
    assert _order(out) == [("moff", 0.80), ("bfan", 0.78), ("blive", 0.82)]
    assert out.candidates[out.best_index].video_id == "moff"


# ════ 4. officialness: channel evidence, original recordings ════

def test_channel_evidence_enriched_topic_vevo():
    """The channel evidences the brief names hold for this guard: an
    enriched candidate whose canonical artist is its channel, a ' - Topic'
    channel with no enrichment, a VEVO channel. A compilation pseudo-artist
    equal to the channel names no performer."""
    from services.llm_search import _is_official_channel

    assert _is_official_channel(_c("a", "Lose My Mind", "Don Toliver", 0.5,
                                   canonical_artist="Don Toliver"))
    assert _is_official_channel(_c("a", "Heart of Courage", "Two Steps From Hell - Topic", 0.5))
    assert _is_official_channel(_c("a", "Heart of Courage", "TwoStepsFromHellVEVO", 0.5))
    assert not _is_official_channel(_c("a", "Now 1", "Various Artists", 0.5,
                                       canonical_artist="Various Artists"))


def test_fan_channel_is_never_official():
    """A fan channel stays a fan channel whatever the title claims, and a
    channel merely CONTAINING the performer's name is not the performer."""
    from services.llm_search import _is_official_channel

    for cand in (_c("a", "Heart of Courage (Extended Version)", _FAN_CH, 0.5),
                 _fan(),
                 _c("a", _OFF_T, "Two Steps From Hell Fans", 0.5),
                 _c("a", _OFF_T, "TwoStepsFromHellFans", 0.5)):
        assert not _is_official_channel(cand)


def test_channel_naming_the_performer_counts_without_enrichment():
    """The evidence the official-first guard lacks: the title prefix IS the
    channel (Topic/VEVO stripped, spaces ignored), read without enrichment.
    It lifts only this guard — the official-first guard's detector keeps
    its old answer for the same candidate."""
    from services.llm_search import _is_official_channel, _is_official_upload

    artist_channel = _off()
    assert not _is_official_upload(artist_channel)       # the old guard: not official
    assert _is_official_channel(artist_channel)          # this guard: official

    assert _is_official_channel(_c("a", _OFF_T, "TwoStepsFromHell", 0.5))
    assert _is_official_channel(_c("a", _OFF_T, "TwoStepsFromHellVEVO", 0.5))

    # the left side must NAME a performer: an upload label never does
    assert not _is_official_channel(_c("a", "OST - Main Theme", "OST", 0.5))
    assert not _is_official_channel(_c("a", "Lyric Video - Heart of Courage",
                                       "Lyric Video", 0.5))
    # and a fan upload whose title names the performer stays a fan upload
    assert not _is_official_channel(_c("a", _OFF_T, _FAN_CH, 0.5))


def test_official_in_the_title_is_no_evidence_for_this_guard(caplog):
    """Review item 5: for THIS guard officialness rests on the channel
    only. «Queen - Bohemian Rhapsody (Official Video)» on «Queen Official
    Tribute» must not anchor over «Queen - We Will Rock You» on «Rock
    Classics». The official-first guard's detector is not changed: it
    still reads the word in the title."""
    from services.llm_search import _is_official_channel, _is_official_upload

    tribute = _c("atrib", "Queen - Bohemian Rhapsody (Official Video)",
                 "Queen Official Tribute", 0.80)
    assert _is_official_upload(tribute)          # the official-first guard's detector: unchanged
    assert not _is_official_channel(tribute)     # this guard: channel evidence only

    out = _out([_c("bfan", "Queen - We Will Rock You", "Rock Classics", 0.85), tribute])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert _guard()(out, "similar") == 0
    assert _order(out) == [("bfan", 0.85), ("atrib", 0.80)]
    assert out.best_index == 0
    assert _log_lines(caplog) == []


@pytest.mark.parametrize("title, is_noise", [
    # edits the filter flags as noise
    ("Two Steps From Hell - Strength of a Thousand Men (Instrumental)", True),
    ("Two Steps From Hell - Strength of a Thousand Men (Karaoke)", True),
    ("Two Steps From Hell - Strength of a Thousand Men (Slowed)", True),
    # an edit the filter does NOT flag: only the variant marker tells
    ("Two Steps From Hell - Strength of a Thousand Men (Extended Version)", False),
])
def test_only_an_original_recording_anchors(title, is_noise, caplog):
    """Review item 4: an anchor must be an original recording. The official
    Topic upload of an instrumental / karaoke / slowed / extended edit is
    official by its channel, yet it must not pull a fan's studio upload of
    another song under it."""
    from services.llm_search import _is_official_channel, _is_original_upload

    edit = _c("aoff", title, "Two Steps From Hell - Topic", 0.80, is_noise=is_noise)
    assert _is_official_channel(edit)            # official by its channel...
    assert not _is_original_upload(edit)         # ...but not an original recording
    assert _is_original_upload(_c("aoff", "Two Steps From Hell - Strength of a Thousand Men",
                                  "Two Steps From Hell - Topic", 0.80))

    out = _out([_c("bfan", _OFF_T, "Trailer Music Fans", 0.85), edit])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        assert _guard()(out, "similar") == 0
    assert _order(out) == [("bfan", 0.85), ("aoff", 0.80)]
    assert out.best_index == 0
    assert _log_lines(caplog) == []


# ════ 5. the user's wording names an edit version (review, item 6) ════

@pytest.mark.parametrize("text", [
    "похожее на эпичное, только каверы",
    "similar tracks, covers only",
    "похожее, караоке",
    "похожее, минусовка",
    "похожее, мэшап",
    "similar, mashup",
    "похожее на эпичное, расширенная версия",
    "похожее, концертная версия",
    "similar, unplugged",
    "похожее, live-версия",
    "похожее, на пианино",
])
def test_wording_naming_an_edit_version_disables_the_guard(text):
    """The wording names an edit the variant machinery has no canonical
    variant for (target.variant empty): nothing after the guard would
    correct the pool, so the guard stays out and the wording wins."""
    guard = _guard()
    out = _out([_fan(), _off()])
    assert guard(out, "similar", query_text=text, variant="") == 0
    assert _order(out) == [("zfan", 0.85), ("aoff", 0.80)]
    assert out.best_index == 0


def test_wording_gate_needs_the_missing_canonical_variant():
    """A KNOWN variant (the text override resolves it into target.variant)
    keeps the guard on — the variant-first guard then has the last word.
    A wording without any version word is no gate either."""
    guard = _guard()
    slowed = _c("zfan", "Two Steps From Hell - Heart of Courage (Slowed)",
                _FAN_CH, 0.85)
    out = _out([slowed, _off()])
    assert guard(out, "similar", query_text="похожее на эпичное, только slowed",
                 variant="slowed") == 1
    assert out.candidates[out.best_index].video_id == "aoff"   # before the variant guard runs
    assert guard(_out([_fan(), _off()]), "similar",
                 query_text=_TEXT, variant="") == 1


# ════ 6. performer key ════

def test_performer_key_precedence():
    """canonical_artist > the title prefix before the first dash > the
    channel minus ' - Topic'/VEVO; a name made of upload labels is no
    performer and yields ""."""
    from services.llm_search import _performer_key

    tsfh = _performer_key(_off())
    assert tsfh == "twostepsfromhell"                   # _ref_key, spaces folded (VEVO squashing)

    # 1. the enriched canonical artist wins over title and channel
    assert _performer_key(_c("a", "Sonny Hayes - Lose My Mind", "F4STR", 0.5,
                             canonical_artist="Don Toliver")) == "dontoliver"
    assert _performer_key(_c("a", "Heart of Courage", _OFF_CH, 0.5,
                             canonical_artist="Two Steps From Hell")) == tsfh

    # 2. the title prefix when there is no canonical artist
    assert _performer_key(_fan()) == tsfh
    assert _performer_key(_fan(title="Two Steps From Hell — Victory", channel="fan")) == tsfh

    # 3. the channel when the title names nobody
    assert _performer_key(_c("a", "Heart of Courage", "Two Steps From Hell - Topic", 0.5)) == tsfh
    assert _performer_key(_c("a", "Heart of Courage", "TwoStepsFromHellVEVO", 0.5)) == tsfh
    assert _performer_key(_c("a", "OST - Main Theme", "Hans Zimmer - Topic", 0.5)) == "hanszimmer"
    assert _performer_key(_c("a", "01 - Kashmir", "Led Zeppelin - Topic", 0.5)) == "ledzeppelin"
    assert _performer_key(_c("a", "Официальный клип - Пачка сигарет", "Кино", 0.5)) == "кино"

    # a fan channel is a performer key of its own — never the performer's
    assert _performer_key(_c("a", "Heart of Courage (Extended Version)", _FAN_CH, 0.5)) == "afrosmaximus"

    # nothing names a performer: "" (never grouped)
    for keyless in (_c("a", "Heart of Courage", "", 0.5),
                    _c("a", "Various Artists - Time", "Various Artists - Topic", 0.5,
                       canonical_artist="Various Artists"),
                    _c("a", "Time", "Various Artists - Topic", 0.5),
                    _c("a", "CD 1 - Track 01", "Music", 0.5),
                    _c("a", "VA - Now Thats What I Call Music", "VA", 0.5)):
        assert _performer_key(keyless) == ""


# ════ 7. the prompt ════

def test_similar_rank_prompt_prefers_the_official_recording():
    """ONE sentence in _RANK_RULES_SIMILAR: the official recording beats a
    fan upload, a remix and an extended version, other things equal — and
    it lives in the similar prompt alone (the legacy combined prompt stays
    verbatim)."""
    assert _RANK_RULES_SIMILAR.count(_RULE) == 1
    assert _RULE in SYSTEM_RANK_SIMILAR
    for untouched in (SYSTEM_RANK_STRICT, SYSTEM_RANK_FROM_SOURCE,
                      SYSTEM_RANK_MOOD, SYSTEM_RANK, SYSTEM_EXTRACT):
        assert _RULE not in untouched
        assert "официальная запись исполнителя" not in untouched
