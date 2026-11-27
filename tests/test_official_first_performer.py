"""Official-first guard judged against the wanted performer (2026-11-26).

Prod, 25.11 11:48 MSK: «Emotional Oranges - West Coast Love» on the site
delivered «Emotional Oranges» by Release (another song, channel «Release -
Topic»). The confident-match shortcut had picked the right upload at 1.00;
the official-first guard then (a) grouped the Release video into the record
of «Emotional Oranges - West Coast Love» (its two tokens are a strict subset
of the larger title — the subset rule meant «the track minus the artist
credit», but here the smaller side was the credit alone), (b) took the only
Topic channel of that group — Release's — for «the official upload»,
(c) demoted every West Coast Love upload under it (the artist's own plain
channel is no official evidence on the shortcut path) and handed the pick
to it.

Conventions as in tests/test_music_quality_guards.py: chat_json mocked with
side_effect, search_metadata patched; the enrich step goes through the real
code up to the yt-dlp entry point, replaced by the shared conftest fixture
no_ytdlp_network (this module's pytestmark).
"""
import pytest
from unittest.mock import patch

from services.llm_search import (
    _group_title_tokens,
    _is_official_for,
    _same_record_titles,
    _wanted_performer,
    search_candidates,
)

pytestmark = pytest.mark.usefixtures("no_ytdlp_network")


def _c(vid, title, channel, duration=240, views=100000):
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": duration, "views": views}


def _extract(artist, track, queries):
    """LLM#1 extract for this_track with a named target."""
    return {
        "intro": "Ищу...",
        "intent": "this_track",
        "signals": {"language": "english", "era": None, "vocal": None,
                    "genre": None, "mood": None},
        "target": {"artist": artist, "track": track},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": queries,
    }


def _rank(scored, best_index=0):
    return {
        "ranked": [{"video_id": vid, "score": sc, "rationale": "ok"}
                   for vid, sc in scored],
        "best_index": best_index,
        "confidence": "high",
        "verdict": "Подходит.",
        "need_clarify": False,
        "clarify_question": "",
    }


# The prod pool, as the site saw it on 25.11: the real upload on the
# artist's own plain channel, fan uploads, and the other song by Release.
_WCL = "Emotional Oranges - West Coast Love"
_POOL = [
    _c("PaSON7HvFao", _WCL + " (Audio)", "Emotional Oranges", 215, 7_125_885),
    _c("GMnSKIz6TQ4", "Emotional Oranges", "Release - Topic", 200, 10_000),
    _c("JH_cBV25D6U", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 2_720),
    _c("MDDvdIGBqGE", "emotional oranges - west coast love (tradução/legendado)", "flames", 219, 17_232),
    _c("-aJaxP7iEWU", _WCL + " (Cover by NATTY)", "KISS OF LIFE", 146, 963_624),
    _c("wv_FnSw1iY4", _WCL + " live in Berlin", "Concerts That Make Me Woah", 234, 25_111),
    _c("S0FtunH5TMo", _WCL + " [ Lyrics Decoded ] | OFFSHORE", "OFFSHORE", 220, 21_223),
    _c("-CLoMjSil30", "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios",
       "Emotional Oranges", 647, 62_182),
]


# ---------- record identity: the artist credit is not the track ----------

def _same(a, b):
    return _same_record_titles(a, _group_title_tokens(a), b, _group_title_tokens(b))


def test_artist_credit_alone_is_another_record():
    """The incident pair: «Emotional Oranges» (the song by Release) is NOT
    the record of «Emotional Oranges - West Coast Love», although its
    tokens are a 2-token strict subset of the larger title."""
    assert not _same("Emotional Oranges", _WCL + " (Audio)")
    assert not _same(_WCL + " (Audio)", "Emotional Oranges")   # symmetric


def test_track_without_the_credit_is_the_same_record():
    """The rule's own case is untouched: the smaller side is the TRACK."""
    assert _same("Come Clean (Official Video)", "Hilary Duff - Come Clean")
    assert _same("Fancy Footwork : by Step up 3 (HD)", "Chromeo - Fancy Footwork")


def test_ost_source_bracket_still_groups_the_f1_pair():
    """F1 incident B: the fan cut and the official are one record."""
    assert _same("Sonny Hayes - Lose My Mind",
                 "Lose My Mind (feat. Doja Cat) (From F1® The Movie)")


def test_equal_and_disjoint_titles():
    assert _same(_WCL, "West Coast Love (Audio) - Emotional Oranges")
    assert not _same(_WCL, "Emotional Oranges - Lies You Tell")
    # the prefix names no performer: no credit, the plain subset rule holds
    assert _same("Brooks Was Here", "OST - Brooks Was Here")


# ---------- officialness against the wanted performer ----------

_WANTED = "emotionaloranges"


def test_topic_channel_of_another_performer_is_not_this_records_official():
    """A YouTube Music channel is official for ITS artist: «Release - Topic»
    is not an official upload of an Emotional Oranges record."""
    from services.llm_search import Candidate
    other = Candidate("GMnSKIz6TQ4", "Emotional Oranges", "Release - Topic", 200, 10)
    assert not _is_official_for(other, _WANTED)


def test_artists_own_plain_channel_is_official():
    from services.llm_search import Candidate
    own = Candidate("PaSON7HvFao", _WCL + " (Audio)", "Emotional Oranges", 215, 7_125_885)
    assert _is_official_for(own, _WANTED)
    assert _is_official_for(Candidate("x", _WCL, "EmotionalOrangesVEVO", 200, 10), _WANTED)
    assert _is_official_for(Candidate("x", _WCL, "Emotional Oranges - Topic", 200, 10), _WANTED)


def test_without_a_wanted_performer_the_old_rule_holds():
    """No wanted performer (other intents): the verdict is the old one —
    any Topic/VEVO channel is official evidence."""
    from services.llm_search import Candidate, _is_official_upload
    other = Candidate("GMnSKIz6TQ4", "Emotional Oranges", "Release - Topic", 200, 10)
    assert _is_official_for(other, "") is True
    own = Candidate("PaSON7HvFao", _WCL + " (Audio)", "Emotional Oranges", 215, 10)
    assert _is_official_for(own, "") == _is_official_upload(own)


def test_wanted_performer_only_for_this_track():
    from services.llm_search import SearchOut
    from services.llm_search import Candidate

    def out(intent, artist):
        return SearchOut(intent=intent, signals={}, queries=[], assoc=[],
                         target={"artist": artist, "track": "West Coast Love"},
                         candidates=[], best_index=-1, confidence="low", intro="", trace=None)
    assert _wanted_performer(out("this_track", "Emotional Oranges"), "this_track") == _WANTED
    assert _wanted_performer(out("similar", "Emotional Oranges"), "similar") == ""
    assert _wanted_performer(out("this_track", None), "this_track") == ""
    assert _wanted_performer(out("this_track", "OST"), "this_track") == ""   # names no performer
    assert Candidate  # import used above keeps lint quiet


# ---------- end to end ----------

async def test_west_coast_love_shortcut_pick_survives_the_guard(bothub_client, caplog):
    """The prod sequence: the shortcut picks the real upload at 1.00, the
    guard leaves it alone — before the fix every West Coast Love upload was
    demoted under the Release video and the pick went to it."""
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [_extract("Emotional Oranges", "West Coast Love",
                                          ["Emotional Oranges West Coast Love"])]
        with patch("services.llm_search.search_metadata", return_value=_POOL):
            out = await search_candidates(_WCL, bothub_client)

    assert mock_chat.call_count == 1                      # the shortcut: no LLM#2
    best = out.candidates[out.best_index]
    assert best.video_id == "PaSON7HvFao"
    assert best.score == pytest.approx(1.0)
    assert out.confidence == "high"
    assert "official-first guard" not in caplog.text
    release = next(c for c in out.candidates if c.video_id == "GMnSKIz6TQ4")
    assert release.score == pytest.approx(0.353, abs=1e-3)   # untouched, and no head of anything


async def test_other_performers_topic_upload_does_not_take_the_pick(bothub_client):
    """Same failure without the subset rule: another artist's song with the
    SAME title on a Topic channel used to outrank the wanted artist's own
    plain-channel upload (the only «official» in the group)."""
    entries = [
        _c("own", _WCL + " (Audio)", "Emotional Oranges", 215, 7_000_000),
        _c("other", "West Coast Love", "Some Other Band - Topic", 210, 50_000_000),
    ]
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [_extract("Emotional Oranges", "West Coast Love",
                                          ["Emotional Oranges West Coast Love"])]
        with patch("services.llm_search.search_metadata", return_value=entries):
            out = await search_candidates(_WCL, bothub_client)

    assert out.candidates[out.best_index].video_id == "own"
    assert out.candidates[out.best_index].score == pytest.approx(1.0)


async def test_wanted_performers_topic_upload_still_beats_a_fan_cut(bothub_client):
    """this_track through the LLM rank: the fan cut above the wanted
    artist's Topic upload is demoted below it, as before (F1 incident B)."""
    entries = [
        _c("fan1", "Sonny Hayes - Lose My Mind", "F4STR", 230, 900000),
        _c("off1", "Lose My Mind (feat. Doja Cat) (From F1® The Movie)",
           "Don Toliver - Topic", 210, 50_000_000),
    ]
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [
            _extract("Don Toliver", "Lose My Mind", ["Don Toliver Lose My Mind"]),
            _rank([("fan1", 0.9), ("off1", 0.5)], best_index=0),
        ]
        with patch("services.llm_search.search_metadata", return_value=entries):
            out = await search_candidates("Don Toliver - Lose My Mind", bothub_client)

    assert out.candidates[out.best_index].video_id == "off1"
    off = next(c for c in out.candidates if c.video_id == "off1")
    fan = next(c for c in out.candidates if c.video_id == "fan1")
    # this_track's own tail lifts the wanted artist's Topic upload to 1.0; the
    # fan cut ends below it
    assert fan.score < off.score


async def test_other_intents_keep_the_topic_rule(bothub_client):
    """from_source names no wanted performer: another performer's Topic
    upload is official evidence exactly as before."""
    entries = [
        _c("fan1", "Lose My Mind (From F1® The Movie)", "F1 Edits", 230, 900000),
        _c("off1", "Lose My Mind", "Don Toliver - Topic", 210, 50_000_000),
    ]
    extract = _extract(None, None, ["рок из фильма f1"])
    extract["intent"] = "from_source"
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [extract, _rank([("fan1", 0.85), ("off1", 0.6)], best_index=0)]
        with patch("services.llm_search.search_metadata", return_value=entries):
            out = await search_candidates("рок из фильма f1", bothub_client)

    assert out.candidates[out.best_index].video_id == "off1"
