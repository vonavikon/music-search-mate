"""Repair of malformed video ids in LLM#2 answers (2026-11-26).

Prod, 26.11 14:33 MSK: «valentino rap song» on the site ended with a clarify.
The ranker's answer carried the right song at 1.0, but its id field held the
input list line: "video_id": "2. video_id=trU-S53fK04". No candidate matched,
every score became 0 and the pool zeroed out. Two weeks of traces: 5 of 312
rank answers start with an id that is not a clean 11 characters.

Conventions as in tests/test_music_quality_guards.py."""
from unittest.mock import patch

import pytest

from services.llm_search import (
    Candidate,
    _clean_rank_ids,
    _match_video_id,
    rerank_pool,
    search_candidates,
)

# Шаг enrich идёт по настоящему коду до точки входа yt-dlp: молчаливый
# YoutubeDL (общая фикстура conftest), extract_info -> None.
pytestmark = pytest.mark.usefixtures("no_ytdlp_network")

_ID = "trU-S53fK04"


def _rank(scored, best_index=0):
    """LLM#2 rank; scored is [(video_id, score)] and the id goes in verbatim."""
    return {
        "ranked": [{"video_id": vid, "score": sc, "rationale": "ok"}
                   for vid, sc in scored],
        "best_index": best_index,
        "confidence": "high",
        "verdict": "Подходит.",
        "need_clarify": False,
        "clarify_question": "",
    }


# ---------- the helper ----------

@pytest.mark.parametrize("raw, want", [
    ("2. video_id=" + _ID, _ID),                      # the prod answer
    ("video_id=" + _ID, _ID),
    (_ID + " (Official Music Video)", _ID),
    ("  " + _ID + "  ", _ID),
    (_ID, _ID),                                       # already clean
])
def test_list_line_in_the_id_field_is_repaired(raw, want):
    out = _clean_rank_ids(_rank([(raw, 0.9)]))
    assert out["ranked"][0]["video_id"] == want


def test_values_without_exactly_one_id_stay_as_they_were():
    """A SoundCloud numeric id, a doubled id, junk: nothing to choose from."""
    rank = _rank([("2116411533", 0.9), ("abcDEF123-_ xyzGHI789-_", 0.5),
                  ("no id here at all", 0.4), ("", 0.3)])
    assert [r["video_id"] for r in _clean_rank_ids(rank)["ranked"]] == [
        "2116411533", "abcDEF123-_ xyzGHI789-_", "no id here at all", ""]


def test_shapes_that_are_not_a_rank_answer_pass_through():
    for odd in (None, {}, {"ranked": "no"}, {"ranked": [None, "x", {"video_id": 42}, {"score": 1}]}):
        assert _clean_rank_ids(odd) is odd
    assert _clean_rank_ids({"ranked": [None, {"video_id": "3. video_id=" + _ID}]})["ranked"][1]["video_id"] == _ID


def test_the_repaired_id_matches_its_candidate():
    cands = [Candidate(_ID, "24kGoldn - Valentino", "24kGoldn", 200, 10)]
    assert _match_video_id("2. video_id=" + _ID, cands) is None       # before: no match
    cleaned = _clean_rank_ids(_rank([("2. video_id=" + _ID, 1.0)]))
    assert _match_video_id(cleaned["ranked"][0]["video_id"], cands) == _ID


# ---------- end to end ----------

def _c(vid, title, channel, duration=240, views=100000):
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": duration, "views": views}


def _extract(track, queries):
    """LLM#1 for the prod case: a track name, no artist named."""
    return {
        "intro": "Ищу...", "intent": "this_track",
        "signals": {"language": "english", "era": None, "vocal": None,
                    "genre": "rap", "mood": None},
        "target": {"artist": None, "track": track},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": queries,
    }


_RIGHT = "trU-S53fK04"       # 24kGoldn - Valentino: the model's #1 in the prod answer
_OTHER = "otheR0000001"
# Neither channel fuzzy-matches the track name: no confident shortcut, the
# pick is the LLM's.
_ENTRIES = [
    _c(_RIGHT, "24kGoldn - Valentino (Official Music Video)", "24kGoldn", 212, 800_000_000),
    _c(_OTHER, "Valentino (Remix)", "Lil Xx", 200, 9000),
]
def _answer():
    """A fresh rank answer every time: the repair normalizes the dict in place."""
    return _rank([("2. video_id=" + _RIGHT, 1.0), (_OTHER, 0.3)], best_index=0)


async def test_search_keeps_the_models_pick_when_its_id_holds_the_list_line(bothub_client, caplog):
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [_extract("Valentino", ["Valentino rap song"]), _answer()]
        with patch("services.llm_search.search_metadata", return_value=_ENTRIES):
            out = await search_candidates("valentino rap song", bothub_client)

    best = out.candidates[out.best_index]
    assert out.need_clarify is False
    assert best.video_id == _RIGHT and best.score == pytest.approx(1.0)
    assert best.rationale == "ok"                                 # the model's record is attached
    assert "rank video_id malformed" in caplog.text


async def test_without_the_repair_the_models_record_never_attaches(bothub_client, caplog):
    """The prod failure. With the repair switched off the id matches no
    candidate: the model's score and rationale are lost, and the right
    upload stays on top only because it leads the list. On prod every score
    was 0, the near-zero gate wiped the pool and the visitor got a clarify
    while the model's #1 was the right song."""
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.side_effect = [_extract("Valentino", ["Valentino rap song"]), _answer()]
        with patch("services.llm_search.search_metadata", return_value=_ENTRIES):
            with patch("services.llm_search._clean_rank_ids", lambda r: r):
                out = await search_candidates("valentino rap song", bothub_client)

    right = next(c for c in out.candidates if c.video_id == _RIGHT)
    assert right.rationale == ""
    assert "rank video_id malformed" not in caplog.text


async def test_pool_rerank_repairs_the_id_too(bothub_client):
    pool = [Candidate("a1111111111", "Valentino", "24kGoldn", 200, 10),
            Candidate("b1111111111", "Savršena", "Valentino", 200, 10),
            Candidate("c1111111111", "Deep Down Low", "Valentino Khan", 200, 10)]
    with patch.object(bothub_client, "chat_json") as mock_chat:
        mock_chat.return_value = _rank([("1. video_id=a1111111111", 1.0),
                                        ("b1111111111", 0.3), ("c1111111111", 0.2)])
        out = await rerank_pool("valentino rap song", bothub_client, pool, intent="this_track")

    best = out.candidates[out.best_index]
    assert best.video_id == "a1111111111" and best.score == pytest.approx(1.0)
