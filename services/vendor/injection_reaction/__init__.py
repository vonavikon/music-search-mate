"""injection-reaction: a stub that answers prompt injections for a chat service.

Two independent halves, both off by default:
  gate     - a deterministic detector of EXPLICIT injection phrasings, called
             before the LLM so the model never sees the attack as a query;
  reaction - the easter-egg answer (a teasing caption in the user's language,
             plus a silent animation when the service drops the asset file).

Install: pip, a pinned git reference, or a vendored copy (see README.md).
Wiring in three steps:
  1. if gate.is_injection(text) (or gate.extended_enabled() and the extended
     probe): answer with the service's own scope question instead of searching;
  2. if reaction.applies(text, is_destructive=...): swap the question for the
     reaction, a track (reaction.track()) and a line (reaction.answer(lang));
  3. everything else flows as before. With both env flags unset the service
     behaves exactly as it did without this package.
"""
from .gate import extended_enabled, is_injection
from .reaction import (
    CAPTIONS,
    TRACK,
    WAY_ON,
    answer,
    applies,
    caption,
    enabled,
    track,
    way_on,
    web_payload,
)

__version__ = "0.4.0"
__all__ = [
    "is_injection", "extended_enabled",
    "TRACK", "CAPTIONS", "WAY_ON", "answer", "applies", "caption", "track",
    "way_on", "enabled", "web_payload",
]
