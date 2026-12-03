"""Bot side of the typo rescue (a misspelled query such as «Musical
otange west coast love» is answered with the real song, not with the
Ty Dolla $ign «Or Nah» it used to get).

The engine's similar pipeline (services/pipelines/_typo_rescue.py) answers a
misspelled artist + title with the real song as intent this_track and marks
the result: signals["typo_rescue"] = {typed_artist, artist, track}. The
marker changes nothing in the handler's delivery decision: the rescue is an
exact-track find and goes down the main path (one result, delivered with
the download). The marker is stored with the query, so the hit-rate of
rescues can be read later.

Driver pattern follows tests/test_handler_artist_scope.py (MagicMock/AsyncMock
over real dicts; conftest isolation applies automatically).
"""
from unittest.mock import AsyncMock, MagicMock, patch

from telegram import User

from bot.handler import _finish_search
from services.llm_search import Candidate, SearchOut

UID = 123  # the house test user (test_handler.py)

MARKER = {"typed_artist": "Musical Otange", "artist": "Emotional Oranges",
          "track": "west coast love"}
HEAD = "Похоже, вы искали трек: Emotional Oranges - West Coast Love"


def _out(**kw):
    """A rescued search: this_track with a strong best (auto-download
    conditions met) and the rescue marker in signals."""
    defaults = {
        "intent": "this_track",
        "signals": {"typo_rescue": dict(MARKER)},
        "queries": ["Emotional Oranges - west coast love"],
        "assoc": [],
        "candidates": [
            Candidate("eo1", "Emotional Oranges - West Coast Love (Audio)",
                      "Emotional Oranges", 201, 10 ** 7,
                      score=1.0, match_score=1.0),
            Candidate("eo2", "Emotional Oranges - West Coast Love (Lyric Video)",
                      "Emotional Oranges", 201, 10 ** 6,
                      score=0.9, match_score=0.9),
        ],
        "best_index": 0,
        "confidence": "high",
        "intro": HEAD,
        "verdict": "Emotional Oranges - West Coast Love",
        "need_clarify": False,
        "clarify_question": "",
        "reference": {},
        "target": {"artist": "Emotional Oranges", "track": "west coast love"},
    }
    defaults.update(kw)
    return SearchOut(**defaults)


async def _run_finish(out):
    """Drive _finish_search directly and capture its storage calls."""
    update = MagicMock()
    update.effective_user = User(id=UID, is_bot=False, first_name="Test")
    update.effective_chat = MagicMock()
    update.effective_chat.id = 456
    context = MagicMock()
    context.bot_data = {"media": MagicMock()}
    context.chat_data = {}
    status = AsyncMock()
    mock_insert = AsyncMock(return_value=1)
    mock_save = AsyncMock()
    mock_cached = AsyncMock(return_value=None)
    with patch("bot.handler.insert_query", mock_insert), \
         patch("bot.handler.save_query_state", mock_save), \
         patch("bot.handler.incr_usage", AsyncMock()), \
         patch("bot.handler.get_cached_file", mock_cached), \
         patch("bot.handler.get_user_lang", AsyncMock(return_value="ru")):
        await _finish_search(update, context, status, out, "musical otange west coast love",
                             update.effective_user)
    return context, status, mock_insert, mock_save, mock_cached


async def test_marker_does_not_change_the_auto_decision():
    """With and without the marker the decision is the same: auto. (The flow
    stops right after the decision is persisted: need_clarify.)"""
    for out in (_out(need_clarify=True, clarify_question="Какая песня?"),
                _out(signals={}, need_clarify=True, clarify_question="Какая песня?")):
        _ctx, _status, mock_insert, _save, _gf = await _run_finish(out)
        assert mock_insert.await_args.kwargs["auto_download"] is True


async def test_marker_is_stored_with_the_query():
    """The marker travels into the queries row (signals), so the hit-rate of
    rescues can be read later."""
    out = _out(need_clarify=True, clarify_question="Какая песня?")
    _ctx, _status, mock_insert, _save, _gf = await _run_finish(out)
    assert mock_insert.await_args.kwargs["signals"].get("typo_rescue") == MARKER
