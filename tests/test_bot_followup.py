"""Bot: the error handler, the "Audio" button under a link card and the
failure notice. No network: discrete checks.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import User
from telegram.error import BadRequest, NetworkError

from bot import handler as H
from bot import main as bot_main
from bot.handler import handle_callback


@pytest.fixture(autouse=True)
def _fresh_dl_state():
    """The repeat-press registries are module-level: clear them before and after the test."""
    H._dl_inflight.clear()
    H._dl_done.clear()
    yield
    H._dl_inflight.clear()
    H._dl_done.clear()


def _audio_press(sent: bool, fake_config):
    """A press of the "Audio" button under a link card; _send_track is replaced."""
    cq = MagicMock()
    cq.data = "dl:aud:vurl1234567"
    cq.answer = AsyncMock()
    cq.edit_message_text = AsyncMock()
    cq.message.reply_text = AsyncMock()
    update = MagicMock()
    update.callback_query = cq
    update.effective_user = User(id=123, is_bot=False, first_name="Test")
    update.effective_chat.id = 456
    context = MagicMock()
    context.bot_data = {"cfg": fake_config, "media": MagicMock()}
    context.chat_data = {"url:vurl1234567": {"url": "https://youtu.be/vurl1234567",
                                             "title": "Some Track", "channel": "Ch"}}
    return update, context, cq, AsyncMock(return_value=sent)


def _pressing(send):
    """Store and send patched for the duration of the presses."""
    return patch.multiple("bot.handler", insert_query=AsyncMock(return_value=1),
                          save_query_state=AsyncMock(), incr_usage=AsyncMock(),
                          insert_event=AsyncMock(), _send_track=send)


@pytest.mark.asyncio
async def test_repeat_audio_press_does_not_download_again(fake_config):
    """A repeated press gives no second file: after a send the same track in
    the same chat is not downloaded again for two minutes."""
    update, context, cq, send = _audio_press(sent=True, fake_config=fake_config)
    with _pressing(send):
        for _ in range(3):
            await handle_callback(update, context)
    assert send.await_count == 1
    assert H._dl_inflight == set()


@pytest.mark.asyncio
async def test_audio_press_retry_allowed_after_a_failed_send(fake_config):
    """The send failed: a repeated press is an honest retry."""
    update, context, cq, send = _audio_press(sent=False, fake_config=fake_config)
    with _pressing(send):
        await handle_callback(update, context)
        await handle_callback(update, context)
    assert send.await_count == 2


@pytest.mark.asyncio
async def test_bad_request_is_not_counted_as_a_network_storm(caplog):
    """BadRequest inherits NetworkError and must not fall into the network
    error branch: that would grow the network storm counter (15 per minute
    give a self-restart) and mask real network failures."""
    bot_main._NET_STORM["count"] = 0
    await bot_main.handle_error(None, SimpleNamespace(error=BadRequest("Query is too old")))
    assert bot_main._NET_STORM["count"] == 0
    await bot_main.handle_error(None, SimpleNamespace(error=NetworkError("connection reset")))
    assert bot_main._NET_STORM["count"] == 1


@pytest.mark.asyncio
async def test_fail_notice_survives_a_broken_status():
    """The failure notice does not raise when the status is already deleted or
    the chat is unavailable: a raise here would make the caller skip the
    cancellation of the send indicator."""
    status = MagicMock()
    status.edit_text = AsyncMock(side_effect=RuntimeError("message to edit not found"))
    update = MagicMock()
    update.effective_user = User(id=123, is_bot=False, first_name="Test")
    track = MagicMock()
    track.title = "Some Track"
    with patch("bot.handler._t", AsyncMock(return_value="Не получилось")):
        await H._dl_fail_notice(update, status, track)
    status.edit_text.assert_awaited_once()
