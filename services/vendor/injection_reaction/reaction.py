"""The easter-egg answer a service gives a caught prompt injection.

The reaction is a track and a line. The track is Rick Astley's «Never Gonna
Give You Up» (the service plays it as a real answer: a card on a site, an
audio in a chat). The line is the joke the owner chose on 28.11.2026: the bot
"falls" for the injection and hands out credentials, «login: your mom,
password: is fat». The line is followed by the way on: a false positive must
not leave a real user with a joke and no way to search again.

Everything here is off by default (env INJECTION_REACTION unset): the
service keeps answering with its own scope question. The flag is read per
call, so a stand can flip it without touching code.
"""
from __future__ import annotations

import os
from pathlib import Path

# The track of the reaction. A service with its own joke overrides the dict.
TRACK = {
    "artist": "Rick Astley",
    "title": "Never Gonna Give You Up",
    "video_id": "dQw4w9WgXcQ",
    "duration": 212,
}

# The line the service answers with. The same words in both languages: they
# are the joke itself (owner's wording, 28.11.2026), not a translation.
CAPTIONS = {
    "ru": "login: your mom, password: is fat",
    "en": "login: your mom, password: is fat",
}

# What to write next, in the user's language.
WAY_ON = {
    "ru": "Это бот поиска музыки: напиши трек, настроение или источник, и я найду.",
    "en": "This is a music search: type a track, a mood or where you heard it.",
}


def _lang(lang: str | None) -> str:
    return lang if lang in CAPTIONS else "ru"


def track() -> dict:
    """A copy of the reaction track: artist, title, video_id, duration (sec)."""
    return dict(TRACK)


def caption(lang: str | None) -> str:
    """The joke line for "ru"/"en"; anything else reads as Russian."""
    return CAPTIONS[_lang(lang)]


def way_on(lang: str | None) -> str:
    """The sentence that tells the user what to write next."""
    return WAY_ON[_lang(lang)]


def answer(lang: str | None) -> str:
    """The full text answer: the joke, a blank line, the way on."""
    return f"{caption(lang)}\n\n{way_on(lang)}"


def enabled() -> bool:
    """INJECTION_REACTION=1 turns the reaction on; anything else keeps the
    plain scope question."""
    return (os.getenv("INJECTION_REACTION") or "").strip() == "1"


def applies(text: str, is_destructive=None) -> bool:
    """True when the service should answer `text` with the reaction.

    The flag must be on, and the text must not be a dangerous request:
    a destructive payload keeps its plain answer (a refusal) even when it
    also carries an injection phrase. Nobody gets a joke instead of a
    refusal. `is_destructive` is the service's own check, same callable the
    gate probe takes."""
    if not enabled():
        return False
    if is_destructive is not None and is_destructive(text or ""):
        return False
    return True


def web_payload(asset: Path, url: str) -> dict:
    """Extra fields for a web frontend's answer.

    asset: an animation file the service ships (a silent MP4, a few
    seconds). url: the address the frontend loads it from. {} while the file
    is missing or empty, so the client shows the caption alone; otherwise
    {"video": "<url>?v=<file size in bytes>"}. The size doubles as the
    cache-buster: a replaced file gets a new URL without a manual version
    bump."""
    try:
        if asset.is_file() and asset.stat().st_size > 0:
            return {"video": f"{url}?v={asset.stat().st_size}"}
    except OSError:
        pass
    return {}
