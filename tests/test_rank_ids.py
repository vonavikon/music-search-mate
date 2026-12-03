"""A ranker answer with a broken video_id: a line number instead of the
identifier, or an identifier with an extra character glued to it. In traces
over 14 days this is 2.1% of scores (35 of 1684); a bare line number loses
the score of its candidate.
"""
import pytest

from services.llm_search import _clean_rank_ids

IDS = ["abcDEF12345", "qRs-TUvWXy0", "zzzzzzzzz02", "zzzzzzzzz03",
       "zzzzzzzzz04", "zzzzzzzzz05"]


def _rank(*vids):
    return {"ranked": [{"video_id": v, "score": 1.0 - i * 0.1, "rationale": "x"}
                       for i, v in enumerate(vids)], "best_index": 0}


@pytest.mark.parametrize("value, want", [
    ("5", IDS[5]),          # a bare line number: the lines are numbered from zero
    ("0", IDS[0]),
    ("3.", IDS[3]),
    ("row 3", IDS[3]),
    ("#2", IDS[2]),
    ("2. video_id=abcDEF12345I", IDS[0]),   # an extra character glued to the identifier
    ("5qRs-TUvWXy0", IDS[1]),             # an extra character in front
    ("1. video_id=qRs-TUvWXy07", IDS[1]),
    ("9", "9"),             # outside the list: stays as is
])
def test_row_number_and_glued_id_resolve_to_the_candidate(value, want):
    rank = _clean_rank_ids(_rank(value), IDS)
    assert rank["ranked"][0]["video_id"] == want


def test_bare_number_stays_without_the_candidate_list():
    """Without the candidate list a line number has nothing to be replaced by:
    it stays as is, and an explicit identifier inside the line is extracted
    as usual."""
    rank = _clean_rank_ids(_rank("5", "2. video_id=abcDEF12345"))
    assert [r["video_id"] for r in rank["ranked"]] == ["5", "abcDEF12345"]


def test_clean_ids_and_garbage_are_untouched():
    rank = _clean_rank_ids(_rank(IDS[2], "not an id", ""), IDS)
    assert [r["video_id"] for r in rank["ranked"]] == [IDS[2], "not an id", ""]
    assert _clean_rank_ids({"no": "ranked"}) == {"no": "ranked"}
