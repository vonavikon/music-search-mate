"""Indicator loops (the "typing" / "uploading" chat action and the status pulse)
must never outlive the handler that started them.

Prod, 22-23.11: six _upload_action loops outlived _send_track (a raise before the
first listed cancel) and sent upload_document every 4.5 s for a day and a half:
Telegram flood control, about 4000 tracebacks a day, "uploading..." stuck in the
chats. Every test here fails on the old code (a loop is found still pending)."""
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Chat, Message, Update, User

import bot.handler as handler
import bot.main as main
from services.llm_search import Candidate

FAST = 0.01  # sec: loop interval in tests (prod: 4.5 and 2.2)


def _text_update(text="test", user_id=123, chat_id=456):
    user = User(id=user_id, is_bot=False, first_name="Test")
    chat = Chat(id=chat_id, type="private")
    msg = Message(message_id=1, date=datetime.now(timezone.utc), chat=chat,
                  from_user=user, text=text)
    return Update(update_id=1, message=msg)


@contextmanager
def _store_stubbed():
    """_send_track reads the file_id cache (SQLite): stubbed, wiring only."""
    with patch("bot.handler.get_cached_file", AsyncMock(return_value=None)), \
         patch("bot.handler.cache_file", AsyncMock()):
        yield


def _live_loops(*names):
    """Indicator tasks that are still pending (matched by coroutine name)."""
    return [t for t in asyncio.all_tasks()
            if t is not asyncio.current_task() and not t.done()
            and any(n in repr(t.get_coro()) for n in names)]


async def _settle():
    """A done callback runs one loop pass later, the cancel it issues one more."""
    for _ in range(4):
        await asyncio.sleep(0)


async def _as_own_task(coro):
    """In prod PTB runs every update as its own task: the tie fires when THAT
    task finishes, so the handler must not be awaited inline here."""
    return await asyncio.create_task(coro)


def _send_track_args(app):
    track = Candidate("v1", "Test Track", "Test Artist", 200, 1000,
                      url="https://a.example/v1")
    context = MagicMock()
    context.bot_data = {"metadata": MagicMock()}
    context.chat_data = {}
    context.bot.send_chat_action = AsyncMock()
    update = _text_update()
    update.set_bot(app.bot)
    return update, context, AsyncMock(), MagicMock(), 1, 0, [track], track, "high"


def _search_args():
    context = MagicMock()
    context.bot_data = {"bothub": MagicMock()}
    context.chat_data = {}
    context.bot.send_chat_action = AsyncMock()
    return _text_update("some song"), context, AsyncMock(), "some song"


async def _block_then(end, seen, *loop_names):
    """Stand-in for an await that takes a while: look at the loops while the
    handler is still inside it, then end the handler the given way."""
    async def _awaited(*_args, **_kwargs):
        await asyncio.sleep(0.3)
        seen.append(len(_live_loops(*loop_names)))
        end()
    return _awaited


# ═══ the tie: a loop dies with the handler task, however it ended ═══

async def _forever():
    while True:
        await asyncio.sleep(3600)


@pytest.mark.asyncio
async def test_tie_cancels_the_loop_when_the_handler_raises():
    started = []

    async def handler_like():
        started.append(asyncio.create_task(_forever()))
        handler._tie_to_current_task(started[0])
        await asyncio.sleep(0)  # the loop really got to run
        raise RuntimeError("an exit that cancels nothing")

    with pytest.raises(RuntimeError, match="cancels nothing"):
        await asyncio.create_task(handler_like())
    await _settle()
    assert started[0].cancelled()


@pytest.mark.asyncio
async def test_tie_leaves_the_loop_alone_while_the_handler_runs():
    started = []
    gate = asyncio.Event()

    async def handler_like():
        started.append(asyncio.create_task(_forever()))
        handler._tie_to_current_task(started[0])
        await gate.wait()

    handler_task = asyncio.create_task(handler_like())
    await _settle()
    assert not started[0].done()  # alive for exactly as long as the handler
    gate.set()
    await handler_task
    await _settle()
    assert started[0].cancelled()


def test_tie_without_a_running_loop_is_a_noop():
    task = MagicMock()
    handler._tie_to_current_task(task)  # nothing to tie to: must not raise
    task.cancel.assert_not_called()


# ═══ _send_track: the upload indicator ═══

@pytest.mark.asyncio
async def test_upload_loop_dies_with_send_track_when_it_raises(app, db_path):
    """The 22.11 leak: an await before the first listed cancel raised."""
    args = _send_track_args(app)
    with _store_stubbed(), \
         patch("bot.handler._is_degraded",
               new=AsyncMock(side_effect=RuntimeError("db down"))):
        with pytest.raises(RuntimeError, match="db down"):
            await _as_own_task(handler._send_track(*args))

    await _settle()
    assert _live_loops("_upload_action") == []


@pytest.mark.asyncio
async def test_upload_loop_stops_by_itself_at_the_lifetime_cap(app, db_path):
    """A handler that never ends must not keep the chat "uploading" forever."""
    args = _send_track_args(app)
    context = args[1]
    seen = []

    def _end():
        raise RuntimeError("end of the test")

    with _store_stubbed(), \
         patch("bot.handler._is_degraded", new=await _block_then(_end, seen, "_upload_action")), \
         patch("bot.handler._INDICATOR_MAX_LIFETIME", 0.1), \
         patch("bot.handler._INDICATOR_ACTION_INTERVAL", FAST):
        with pytest.raises(RuntimeError, match="end of the test"):
            await _as_own_task(handler._send_track(*args))

    assert seen == [0]  # gone while the handler was still inside its await
    sends = context.bot.send_chat_action.await_count
    assert 1 <= sends <= 30  # the capped 0.1 s at 0.01 s intervals, not forever


# ═══ _do_search: the typing indicator and the status pulse ═══

@pytest.mark.asyncio
async def test_search_loops_die_with_the_search_when_it_raises(app, db_path):
    args = _search_args()
    with patch("bot.handler.recent_context", new=AsyncMock(return_value=[])), \
         patch("bot.handler._check_limits",
               new=AsyncMock(side_effect=RuntimeError("db down"))):
        with pytest.raises(RuntimeError, match="db down"):
            await _as_own_task(handler._do_search(*args))

    await _settle()
    assert _live_loops("_action_loop", "_pulse") == []


@pytest.mark.asyncio
async def test_search_loops_stop_by_themselves_at_the_lifetime_cap(app, db_path):
    args = _search_args()
    seen = []

    def _end():
        raise RuntimeError("end of the test")

    with patch("bot.handler.recent_context", new=AsyncMock(return_value=[])), \
         patch("bot.handler._check_limits",
               new=await _block_then(_end, seen, "_action_loop", "_pulse")), \
         patch("bot.handler._INDICATOR_MAX_LIFETIME", 0.1), \
         patch("bot.handler._INDICATOR_ACTION_INTERVAL", FAST), \
         patch("bot.handler._INDICATOR_PULSE_INTERVAL", FAST):
        with pytest.raises(RuntimeError, match="end of the test"):
            await _as_own_task(handler._do_search(*args))

    assert seen == [0]


# ═══ the watchdog sees the loops now ═══

def test_watchdog_counts_indicator_loops_and_warns_on_a_pile(caplog):
    in_loop = ("<coroutine object _send_track.<locals>._upload_action() running at "
               "/app/bot/handler.py:1996>")
    assert main._is_indicator_loop(in_loop)
    assert main._is_indicator_loop("<coroutine object _do_search.<locals>._action_loop() running at x>")
    assert main._is_indicator_loop("<coroutine object _do_search.<locals>._pulse() running at x>")
    assert not main._is_indicator_loop("<coroutine object _network_watchdog() running at x>")
    assert not main._is_indicator_loop(
        "<coroutine object Application.create_task.<locals>.create_task_callback() running at x>")

    with caplog.at_level("WARNING", logger="bot.main"):
        main._report_indicator_loops(main._INDICATOR_LOOPS_WARN)        # busy, not a leak
        main._report_indicator_loops(main._INDICATOR_LOOPS_WARN + 1)    # a pile
    warned = [r.getMessage() for r in caplog.records if "live indicator loops" in r.getMessage()]
    assert len(warned) == 1
    assert str(main._INDICATOR_LOOPS_WARN + 1) in warned[0]
