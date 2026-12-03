"""Rescue for the "similar" search when the artist name in the query is misspelled.

When LLM#1 returns "similar" with a reference to an artist that does
not exist, the regular search has nothing to build on. A YouTube
search by the query as typed still finds the song, with the artist spelled
right. Three steps:
  1. rescue_plan: offline check that the case fits. No source confirmed the
     reference artist, and the query keeps a track title besides the artist.
  2. probe_phrase: one search by the query as typed. The artist must be
     named by at least two rows and be the only one with that many. A
     strong vote is a clean row with an artist credit in the title or a
     platform channel without a credit; other rows only confirm an artist
     already named by a strong vote.
  3. try_typo_rescue: exact-track search "artist - phrase" through
     ThisTrackPipeline; only uploads of that record stay in the response.

try_typo_rescue returns one of:
  - SearchOut: the rescue worked;
  - {"handover": {"artist": A, "track": T}}: the song was found but the user
    already rejected it, and the "similar" search gets a real reference;
  - None: the regular "similar" path.

YouTube suggestions do not fix this kind of typo, so they are not used.
"""
import dataclasses
import logging
import re
import unicodedata
from typing import TYPE_CHECKING

from services import fuzzy
from services.observability import redact_for_log

if TYPE_CHECKING:
    # Type annotation only: a module-level import would be circular.
    from services.llm_search import SearchOut

# Same logger name as the other search steps: the deployed log filters and
# dashboards key on "bot.llm_search".
_log = logging.getLogger("bot.llm_search")

# Words of the "similar to" request; they are not part of a track title.
# The Russian stem is matched by prefix to cover inflected forms. "the" is
# not listed: it can be a title word ("The Sign", "The Chase").
_STOP_EXACT = frozenset({
    "на", "как", "вроде", "типа", "like", "similar", "to", "sounds", "sound",
    "в", "во", "но", "только", "что", "то", "нибудь", "еще", "ещё", "и", "или",
    "для", "менее", "более", "у", "с", "к", "о",
    "but", "only", "something", "anything", "with", "for", "of", "in",
    "more", "less", "yet", "style", "стиле", "духе", "стиля", "vein",
})
_STOP_PREFIXES = ("похож",)

# Generic words of a description; they do not name a title. "the" is not
# among them and counts as a title word. English words are matched whole,
# Russian ones by stem (_ref_key strips diacritics). Genre descriptors
# come from llm_search (_SOUND_DESCRIPTOR_WORDS), see _sound_words.
_GENERIC_EXACT = frozenset(
    "sad happy slow fast loud quiet calm chill relax relaxing energetic dark "
    "light song songs track tracks music melody beat beats vibe vibes mood "
    "album альбом сингл single ep vocal vocals вокал female male женский "
    "мужской first последний latest новый new old старый современный modern "
    "experimental экспериментальный darker heavier faster slower calmer "
    "happier sadder".split())
_GENERIC_PREFIXES = (
    "грустн", "весел", "весёл", "печаль", "медлен", "быстр", "тих", "громк",
    "спокойн", "энергич", "песн", "трек", "музык", "мелоди", "настроен",
    "бодр", "агрессивн", "тяжел", "меланхоличн", "заводн", "напорист",
    "драйвов", "современ", "нов", "стар", "перв", "последн",
    "экспериментальн", "рок", "поп", "инди", "синтвейв", "хип", "хоп", "лоу")

# "Artist - Title": the same dash family as in the other splits
# (_PERFORMER_SPLIT_RE in llm_search.py). The non-greedy prefix stops at
# the first dash.
_DASH_SPLIT_RE = re.compile(r"^(.+?)\s+[-–—]\s+(.+)$")
# Bracket groups: leading ones (a version label before the name) and any
# others (upload junk).
_LEADING_BRACKET_RE = re.compile(r"^\s*[\(\[\{][^\(\)\[\]\{\}]*[\)\]\}]\s*")
_BRACKET_GROUP_RE = re.compile(r"[\(\[\{][^\(\)\[\]\{\}]*[\)\]\}]")
# Where the shown title is cut: the first bracket or the decor after "|"
# ("Song Title (Audio)", "Song Title | Show Name").
_SHOWN_CUT_RE = re.compile(r"[\(\[]|\s\|\s")
# Where the title ends for the channel check: the first "/", "|" or bracket.
_DECOR_CUT_RE = re.compile(r"[/\|\(\[\{]")
# Suffixes of an artist's own channel: the YouTube Music channel and VEVO.
_CHANNEL_SUFFIX_RES = (re.compile(r"\s*[-–—]\s*topic\s*$", re.I),
                       re.compile(r"\s*vevo$", re.I))

# Marks of a repeat envelope: the description is the user's request with
# a prefix (sent by the bot after a miss or built on clarification), not
# the phrase as typed.
_ENVELOPE_MARKS = ("Не то:", "ORIGINAL_QUERY:")

# How a probe row named the artist, ordered by reliability of the spelling:
# a credit in the title follows the cover, a platform channel may be merged
# (ArtistNameVEVO), a regular channel carries labels ("Artist Official").
# The name to show comes from the most reliable row. Vote strength is
# separate, see _vote_tally.
_CREDIT, _PLATFORM_CHANNEL, _PLAIN_CHANNEL = 0, 1, 2


def _is_stop(token: str) -> bool:
    return token.startswith(_STOP_PREFIXES) or token in _STOP_EXACT


# Genre descriptor words from llm_search: cached after the first successful read.
_SOUND_WORDS = None


def _sound_words() -> frozenset:
    """Genre descriptor words (_SOUND_DESCRIPTOR_WORDS from llm_search).

    The name may be missing: then the result is an empty set and the
    search does not depend on it. Cached after the first successful read;
    a miss is not cached."""
    global _SOUND_WORDS
    if _SOUND_WORDS is None:
        from services import llm_search
        words = getattr(llm_search, "_SOUND_DESCRIPTOR_WORDS", None)
        if words is None:
            return frozenset()
        _SOUND_WORDS = frozenset(words)
    return _SOUND_WORDS


def _is_generic(token: str) -> bool:
    return (token in _GENERIC_EXACT or token.startswith(_GENERIC_PREFIXES)
            or token in _sound_words())


def rescue_plan(description, reference, ref_resolved) -> dict | None:
    """Rescue plan for this request, or None when the case does not fit. Offline.

    All conditions are required:
      - source "llm": neither Last.fm nor a channel confirmed the artist;
      - no neighbors: an artist with that name does not exist;
      - the reference names only the artist, no track;
      - the description is the user's phrase, not a repeat envelope;
      - without the artist words and the request words, the query keeps a
        title: at least two content words ("the" counts as a title word),
        or two words of which exactly one is generic ("Fast Car",
        "Morning Mood").

    Returns {"typed_artist": the name as typed, "tail": the tail as
    _ref_key keys, "phrase": the same words in the original spelling}."""
    from services.llm_search import _ref_key

    reference = reference if isinstance(reference, dict) else {}
    ref_resolved = ref_resolved if isinstance(ref_resolved, dict) else {}
    if ref_resolved.get("source") != "llm" or ref_resolved.get("neighbors"):
        return None
    artist = ref_resolved.get("artist")
    artist = artist.strip() if isinstance(artist, str) else ""
    track = reference.get("track")
    # A non-string value in the track field counts as a track too: this is
    # not the "artist without a song" case.
    if not artist or (track.strip() if isinstance(track, str) else bool(track)):
        return None
    if not isinstance(description, str) or any(m in description for m in _ENVELOPE_MARKS):
        return None
    artist_tokens = set(_ref_key(artist).split())
    tail = [t for t in _ref_key(description).split()
            if t not in artist_tokens and not _is_stop(t)]
    solid = sum(1 for t in tail if not _is_generic(t))
    named = sum(1 for t in tail if t != "the" and not _is_generic(t))
    # Two content words ("the" included), or two words with exactly one
    # content word that is not "the".
    if solid < 2 and not (len(tail) == 2 and named == 1):
        return None
    # The search uses the words as typed. A word is taken when its key
    # consists only of tail words: a merged "love-song" is included, while
    # dashes and other punctuation (an empty key) are not.
    tail_set = set(tail)
    phrase = " ".join(
        w for w in description.split()
        if _ref_key(w) and all(t in tail_set for t in _ref_key(w).split()))
    return {"typed_artist": artist, "tail": tail, "phrase": phrase}


def _channel_name(channel: str) -> str:
    """Channel name without " - Topic" and VEVO, in the original spelling.

    Call only when _channel_performer(channel) is non-empty: then the name
    names the artist. _channel_performer itself returns a folded key, which
    is not something to show the user."""
    name = channel
    for rx in _CHANNEL_SUFFIX_RES:
        name = rx.sub("", name)
    return name.strip()


def _platform_channel(channel: str) -> bool:
    """Platform channel: the artist's own YouTube Music channel ("... - Topic")
    or VEVO.

    Such a channel belongs to the artist or the label; fan uploads appear
    on regular channels, so the title does not need to confirm it."""
    return any(rx.search(channel) for rx in _CHANNEL_SUFFIX_RES)


def _title_credit(title: str, tail: frozenset) -> str:
    """Artist credit in the title: the part before the first dash, in the
    original spelling.

    Decor is dropped from that part first: the segment before "|"
    ("Cover | Artist Name - ...") and leading bracket groups
    ("[MR/Inst] Artist Name - ..."). The credit is cut at the first
    remaining bracket ("Artist Name (Official) - ...").

    Empty when there is no dash, the credit consists only of tail words
    ("Song Title - Artist Name": the title comes first) or does not name
    an artist ("Live - ...", "01 - Song Title")."""
    from services.llm_search import _names_performer, _ref_key

    m = _DASH_SPLIT_RE.match(title or "")
    if not m:
        return ""
    left = m.group(1)
    if "|" in left:
        left = left.rsplit("|", 1)[1]
    while True:                      # there can be several leading groups
        stripped = _LEADING_BRACKET_RE.sub(" ", left, count=1)
        if stripped == left:
            break
        left = stripped
    left = _BRACKET_GROUP_RE.split(left, maxsplit=1)[0].strip()
    if not left or set(_ref_key(left).split()) <= tail:
        return ""
    return left if _names_performer(_ref_key(left)) else ""


def _title_head_tokens(title: str) -> list:
    """Title words up to the first "/", "|" or bracket: only there can a
    regular channel be confirmed by its words.

    Channels add decor after the title ("ARTIST NAME - SONG TITLE / SHOW
    NAME"), and that part does not confirm the channel."""
    head = _DECOR_CUT_RE.split(title or "", maxsplit=1)[0]
    return fuzzy.clean_title(head).split()


def _channel_words(name: str) -> list:
    """Significant words of a channel name: length 3 or more, without
    generic words and without upload and channel labels (official, video,
    channel, records).

    A regular channel is confirmed by the title only when ALL of these
    words stand in the title before the first "/", "|" or bracket, outside
    the tail."""
    from services.llm_search import (
        _AGGREGATOR_CHANNEL_MARKERS,
        _ARTIST_TOKEN_STOP,
        _GENERIC_PERFORMER_TOKENS,
        _ref_key,
    )

    labels = set(_GENERIC_PERFORMER_TOKENS) | set(_ARTIST_TOKEN_STOP)
    for marker in _AGGREGATOR_CHANNEL_MARKERS:      # aggregator channel: "... Records"
        labels.update(marker.split())
    return [t for t in _ref_key(name).split()
            if len(t) >= 3 and not _is_generic(t) and t not in labels]


def _named_artist(cand: dict, tail: frozenset) -> tuple[str, int]:
    """Artist named by a probe row and how it was named, or empty when
    nobody is named.

    The credit in the title goes first. Then the channel: a platform one
    (" - Topic", VEVO) is taken as is, a regular one only when all its
    significant words stand in the title outside the tail.
    _channel_performer treats any non-generic channel as a performer, and
    without this check karaoke, academy and show channels would become the
    artist. A name made only of tail words is never the artist. Vote
    strength is decided in _vote_tally."""
    from services.llm_search import _channel_performer, _ref_key

    credit = _title_credit(cand.get("title") or "", tail)
    if credit:
        return credit, _CREDIT
    channel = (cand.get("channel") or "").strip()
    if not _channel_performer(channel):
        return "", _CREDIT
    name = _channel_name(channel)
    if set(_ref_key(name).split()) <= tail:
        return "", _CREDIT
    if _platform_channel(channel):
        return name, _PLATFORM_CHANNEL
    words = _channel_words(name)
    extra = [t for t in _title_head_tokens(cand.get("title") or "")
             if t not in tail]
    if words and all(w in extra for w in words):
        return name, _PLAIN_CHANNEL
    return "", _CREDIT


def _artist_key(name: str) -> str:
    """Artist key for matching probe rows: no case, spaces, diacritics or
    labels (official, the).

    A merged channel name (ArtistNameVEVO) is split at capital letters,
    and "$" is read as "s". "Artist Name", "ARTIST NAME" and "Artist Name
    Official" give one key; "Motörhead" and "Motorhead" give one key too."""
    from services.llm_search import (
        _ARTIST_TOKEN_STOP,
        _GENERIC_PERFORMER_TOKENS,
        _ref_key,
    )

    plain = (name or "").replace("$", "s")
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", plain)
                    if not unicodedata.combining(ch))
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", plain)
    return "".join(t for t in _ref_key(words).split()
                   if t not in _GENERIC_PERFORMER_TOKENS and t not in _ARTIST_TOKEN_STOP)


def _vote_tally(raw: list, tail: frozenset) -> list:
    """Probe rows that contain the whole tail, with the artist each of them
    names: [(row, name, how named, strong vote or not)].

    Only two things give a strong vote: a clean row (no noise) with a
    credit in the title, and a platform channel (" - Topic", VEVO) without
    a credit. A noisy row with a credit (cover, live, karaoke) and a
    regular channel without a credit nominate nobody: that is a
    confirming vote."""
    from services.llm_search import _has_noise

    tally = []
    for c in raw:
        if not isinstance(c, dict) or not isinstance(c.get("title"), str):
            continue
        if not tail <= set(fuzzy.clean_title(c["title"]).split()):
            continue
        artist, how = _named_artist(c, tail)
        if not artist:
            continue
        strong = (how == _PLATFORM_CHANNEL
                  or (how == _CREDIT
                      and not _has_noise(c["title"], None, c.get("channel") or "")))
        tally.append((c, artist, how, strong))
    return tally


def _vote_artist(raw: list, plan: dict) -> dict | None:
    """Consistency of the probe: votes (_vote_tally) are counted by artist key.

    A confirming vote counts only for an artist already named by a strong
    vote with the same key. The rescue needs the only artist with at least
    two votes. Returns the probe row that names it, with the most reliable
    spelling of the name (a credit in the title before a channel); on a
    tie, a clean row with more views goes first."""
    from services.llm_search import _channel_performer, _filter_candidates

    tail = frozenset(plan["tail"])
    votes: dict[str, list] = {}       # artist key -> rows that named it
    strong_keys: set = set()
    for c, artist, how, strong in _vote_tally(raw, tail):
        key = _artist_key(artist)
        votes.setdefault(key, []).append((c, artist, how, strong))
        if strong:
            strong_keys.add(key)
    # An artist's own upload without the artist in the title ("Song Title
    # (Official Video)" on the "Artist Name" channel) names nobody by
    # title, but its channel confirms the artist already named by a strong
    # vote. A channel alone nominates nobody, it only confirms.
    named_ids = {c.get("video_id") for v in votes.values() for c, _, _, _ in v}
    for c in raw:
        if (not isinstance(c, dict) or not isinstance(c.get("title"), str)
                or c.get("video_id") in named_ids
                or not tail <= set(fuzzy.clean_title(c["title"]).split())):
            continue
        channel = (c.get("channel") or "").strip()
        if not _channel_performer(channel):
            continue
        name = _channel_name(channel)
        channel_key = _artist_key(name)
        if channel_key in strong_keys:
            votes[channel_key].append((c, name, _PLAIN_CHANNEL, False))

    def _total(named: list) -> int:
        return len(named) if any(n[3] for n in named) else 0

    leaders = [v for v in votes.values() if _total(v) >= 2]
    if len(leaders) != 1:
        return None
    order = {c.get("video_id"): i for i, c in enumerate(
        _filter_candidates([dict(c) for c in raw if isinstance(c, dict)
                            and isinstance(c.get("title"), str)],
                           target_n=20, wanted=None))}
    row, artist, _, _ = min(
        leaders[0],
        key=lambda cah: (cah[2], order.get(cah[0].get("video_id"), len(order))))
    return {"artist": artist, "track": plan["phrase"],
            "video_id": row.get("video_id") or "", "title": row["title"]}


async def probe_phrase(ctx, plan: dict) -> dict | None:
    """One search by the phrase as typed, YouTube only: no SoundCloud needed.

    Returns the probe row {artist, track, video_id, title}, where track is
    the query phrase, or None: nothing found, the rows did not agree on
    one artist, or the probe failed. Never raises: a failed probe means
    the regular "similar" path."""
    from services.llm_search import search_metadata

    trace = ctx.trace
    # The span input and the log line go through redact_for_log: as in the
    # rest of the tracing, emails and phones from the query text stay out.
    sp = (trace.span("typo-rescue",
                     input={"query": redact_for_log(ctx.description, 400),
                            "typed_artist": plan["typed_artist"]},
                     as_type="retriever")
          if trace else None)
    n_raw, hit = 0, None
    try:
        raw = await search_metadata([ctx.description], per_query=12,
                                    allow_soundcloud=False)
        if isinstance(raw, list):
            n_raw = len(raw)
            hit = _vote_artist(raw, plan)
        elif raw is not None:
            _log.info("typo rescue: phrase probe returned %s, ignored",
                      type(raw).__name__)
    except Exception as e:
        _log.info("typo rescue: phrase probe failed for %r: %s",
                  plan["phrase"], str(e)[:100])
    if sp:
        sp.finish(output={"raw": n_raw, "match": hit["video_id"] if hit else ""})
    return hit


def _shown_title(title: str, phrase: str, tail: frozenset) -> str:
    """Title to show: the part on either side of the first dash that holds
    the whole tail, from the start to the first bracket or the decor after
    "|" ("Artist Name - Song Title (Audio)" gives "Song Title"; "Song
    Title - Artist Name", with the title first, gives "Song Title" too).

    When there is no dash or the tail does not fit entirely into either
    side, the query phrase is used as is."""
    m = _DASH_SPLIT_RE.match(title or "")
    shown = ""
    if m:
        for part in (m.group(2), m.group(1)):      # the title is usually on the right
            if tail <= set(fuzzy.clean_title(part).split()):
                shown = _SHOWN_CUT_RE.split(part, maxsplit=1)[0].strip()
                break
    return shown or phrase


def _banned_keys(excluded_titles) -> set:
    """Keys of rejected titles: the same set as in the title-level rejection
    block (_filter_and_enrich), the union of _title_keys over all titles."""
    from services.llm_search import _title_keys

    banned = set()
    for t in excluded_titles or ():
        if isinstance(t, str):
            banned |= _title_keys(t)
    banned.discard("")
    return banned


def _record_rejected(excluded_titles, tail: frozenset) -> bool:
    """The user already rejected this record: some rejected title contains
    the whole tail (all title words as typed).

    This is the only handover condition. A rejected song by another artist
    does not reject the found record, even when the probe row names the
    artist after the dash ("Song Title - Artist Name")."""
    return any(isinstance(t, str) and tail <= set(fuzzy.clean_title(t).split())
               for t in excluded_titles or ())


def _cut_to_record(candidates, tail: frozenset, banned: set) -> tuple[list, int]:
    """Leaves only uploads of the found record in the exact-search pool:
    the cleaned title contains the whole tail.

    Then the same title-level rejection as in _filter_and_enrich: a
    candidate whose keys intersect the banned keys is dropped (the
    exact-track search does not do it). Returns (rest, number of rejected
    candidates dropped)."""
    from services.llm_search import _title_keys

    record, rejected = [], 0
    for c in candidates or []:
        title = getattr(c, "title", "") or ""
        if not tail <= set(fuzzy.clean_title(title).split()):
            continue
        if banned and _title_keys(title) & banned:
            rejected += 1
            continue
        record.append(c)
    return record, rejected


def _usable_client(bothub) -> bool:
    """Client that ThisTrackPipeline can run with: its chat_json is callable
    and it has sonar_enabled (the pipeline reads both without checks).

    A stub without sonar_enabled does not count: the rescue is skipped and
    the regular "similar" path runs."""
    return (bothub is not None
            and callable(getattr(bothub, "chat_json", None))
            and getattr(bothub, "sonar_enabled", None) is not None)


async def try_typo_rescue(ctx, reference, ref_resolved) -> "SearchOut | dict | None":
    """SearchOut with the exact track, the handover dict {"handover": {...}}
    or None (the caller follows the regular "similar" path).

    Handover: the song was found but the user already rejected it (a
    title-level ban). The exact search does not start, and the caller gets
    the real artist and title for its reference.

    The exact search runs by "artist - phrase": target.track holds the
    words as typed (for matching), and intro holds the user-facing string
    with the real title. Only uploads of the found record stay in the
    response. The result is marked with signals["typo_rescue"] =
    {typed_artist, artist, track} and the trace tag "typo-rescue"."""
    from services.pipelines.this_track import ThisTrackPipeline

    plan = rescue_plan(ctx.description, reference, ref_resolved)
    if not plan or not _usable_client(ctx.bothub):
        return None
    tail = frozenset(plan["tail"])
    hit = await probe_phrase(ctx, plan)
    if not hit:
        return None
    artist, track = hit["artist"], hit["track"]
    shown = _shown_title(hit["title"], track, tail)
    handover = {"handover": {"artist": artist, "track": shown}}
    # The found record is already rejected by title: there is nothing to
    # search for, so the real reference is handed over right away.
    if _record_rejected(ctx.excluded_titles, tail):
        return handover
    banned = _banned_keys(ctx.excluded_titles)

    intro = f"Похоже, вы искали трек: {artist} - {shown}"
    extract = {
        "intent": "this_track",
        "target": {"artist": artist, "track": track, "variant": None},
        "queries": [f"{artist} - {track}"],
        "signals": {},
        "sonic": {},
        "association_candidates": [],
        "reference": {},
        "intro": intro,
    }
    new_ctx = dataclasses.replace(ctx, description=f"{artist} - {track}",
                                  extract=extract)
    out = await ThisTrackPipeline().run(new_ctx)
    if out is None or not out.candidates or out.need_clarify:
        return None
    record, rejected = _cut_to_record(out.candidates, tail, banned)
    if not record:
        # Title-level rejection emptied the rest: the user rejected this song.
        return handover if rejected else None
    best_vid = (out.candidates[out.best_index].video_id
                if 0 <= out.best_index < len(out.candidates) else "")
    out.candidates = record
    out.best_index = next((i for i, c in enumerate(record)
                           if c.video_id == best_vid), 0)
    out.signals = dict(out.signals or {})
    out.signals["typo_rescue"] = {"typed_artist": plan["typed_artist"],
                                  "artist": artist, "track": track}
    out.intro = intro
    if ctx.trace:
        ctx.trace.tag(["typo-rescue"])
    _log.info("typo rescue: unknown artist %r in %r -> %s - %s",
              plan["typed_artist"], redact_for_log(ctx.description, 80),
              artist, track)
    if ctx.on_progress:
        # A progress callback must never break the search.
        try:
            await ctx.on_progress("intro", out.intro)
        except Exception as e:
            _log.info("typo rescue: progress callback failed: %s",
                      str(e)[:100])
    return out
