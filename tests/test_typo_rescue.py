"""Typo rescue: a misspelled artist name in a request for similar music.

The reference names an artist that does not exist (no neighbors, no channel), so the
ordinary similar search would run on tracks invented by the extraction step and the
user would get an unrelated song. The rescue runs one search with the phrase as
typed, which names the real artist, then a search for the exact track.

What is recorded and what is synthetic:
  - _DESC, _EXTRACT and _RESOLVED: recorded;
  - _EXACT: the pool of the correct search, with channels (the same pool as in
    tests/test_official_first_performer.py);
  - _PROBE: search results for the phrase as typed, titles and ids are recorded.
    Channels, durations and views were not recorded: two rows take them from
    _EXACT, the other six have synthetic values marked in the list;
  - _SIMILAR: invented uploads of the songs named by the extraction step, used
    by the ordinary similar path only.

Everything runs offline. Outgoing connections are blocked by the autouse fixture
_no_network in tests/conftest.py, the yt-dlp refinement step by the shared
no_ytdlp_network fixture (pytestmark below). YouTube and the ranking step are
replaced with mocks (the style of tests/test_official_first_performer.py and
tests/test_similar_pipeline.py).
"""
import copy
import errno
import logging
import socket
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import services.llm_search as llm_search
import services.pipelines._typo_rescue as typo_rescue
from services.llm_search import (
    SYSTEM_RANK_STRICT,
    Candidate,
    SearchOut,
    _ref_key,
    search_candidates,
)
from services.pipelines._typo_rescue import (
    _artist_key,
    _banned_keys,
    _channel_words,
    _cut_to_record,
    _named_artist,
    _record_rejected,
    _shown_title,
    _vote_artist,
    _vote_tally,
    rescue_plan,
    try_typo_rescue,
)
from services.pipelines.base import PipelineContext
from services.pipelines.similar import SimilarPipeline
from services.pipelines.this_track import ThisTrackPipeline
from services.tracing import SearchTrace

# ---------- recorded case ----------

_DESC = "Musical otange west coast love"

_EXTRACT = {
    "intro": "Ищу: west coast love song, похожая на Musical Otange.",
    "intent": "similar",
    "signals": {"language": "en", "era": None, "vocal": None,
                "genre": "west coast", "mood": "love"},
    "target": {"artist": None, "track": None, "variant": None},
    "reference": {"artist": "Musical Otange", "track": None,
                  "source": None, "original": None},
    "sonic": {"tempo": "medium", "instrumentation": "synth, bass, drum machine",
              "dynamics": "smooth, laid-back", "vocal_timbre": "smooth"},
    "association_candidates": [
        {"artist": "YG", "track": "Go Loko",
         "rationale": "modern West Coast rapper with melodic love songs"},
        {"artist": "Ty Dolla $ign", "track": "Or Nah",
         "rationale": "signature West Coast vocalist known for smooth R&B/rap love tracks"},
        {"artist": "DJ Quik", "track": "Hand in Hand",
         "rationale": "classic West Coast G-funk producer with smooth, melodic love songs"},
        {"artist": "The Game", "track": "All Eyez",
         "rationale": "West Coast rapper with tracks dedicated to love and relationships"},
    ],
    "queries": ["YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
                "The Game All Eyez ft. Jeremih"],
    "mood_tags": [],
    "block": None,
}

# Nobody confirmed the reference artist, and it has no neighbors.
_RESOLVED = {"artist": "Musical Otange", "track": "", "source": "llm", "neighbors": []}

_HEAD = "Похоже, вы искали трек: Emotional Oranges - West Coast Love"
_MARKER = {"typed_artist": "Musical Otange", "artist": "Emotional Oranges",
           "track": "west coast love"}


def _c(vid, title, channel, duration=240, views=100_000):
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": duration, "views": views}


# Pool of the correct search: the official upload on the artist's channel, fan uploads,
# and an unrelated song from the Release channel.
_WCL = "Emotional Oranges - West Coast Love"
_AUDIO_TITLE = _WCL + " (Audio)"
_EXACT = [
    _c("PaSON7HvFao", _AUDIO_TITLE, "Emotional Oranges", 215, 7_125_885),
    _c("GMnSKIz6TQ4", "Emotional Oranges", "Release - Topic", 200, 10_000),
    _c("JH_cBV25D6U", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 2_720),
    _c("MDDvdIGBqGE", "emotional oranges - west coast love (tradução/legendado)",
       "flames", 219, 17_232),
    _c("-aJaxP7iEWU", _WCL + " (Cover by NATTY)", "KISS OF LIFE", 146, 963_624),
    _c("wv_FnSw1iY4", _WCL + " live in Berlin", "Concerts That Make Me Woah",
       234, 25_111),
    _c("S0FtunH5TMo", _WCL + " [ Lyrics Decoded ] | OFFSHORE", "OFFSHORE",
       220, 21_223),
    _c("-CLoMjSil30", "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios",
       "Emotional Oranges", 647, 62_182),
]
# Uploads of the found record in this pool. The virtual show and the unrelated Release
# song are not part of the record.
_RECORD = {"PaSON7HvFao", "JH_cBV25D6U", "MDDvdIGBqGE", "-aJaxP7iEWU",
           "wv_FnSw1iY4", "S0FtunH5TMo"}
_SHOW_TITLE = "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios"

# Probe results for the phrase as typed. Rows marked below have synthetic channel,
# duration and views.
_PROBE = [
    _c("oPRyE6bzOcI",
       "WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL ACADEMY",
       "MUL ACADEMY", 200, 3_000_000),                     # synthetic
    _c("-aJaxP7iEWU",
       "Cover | Emotional Oranges - West Coast Love (Cover by NATTY)",
       "KISS OF LIFE", 146, 963_624),
    _c("V8HZ8ytCN6s",
       "[LIVE BITE] Emotional Oranges - West Coast Love I Wonderwall Stageㅣ4K",
       "Wonderwall Stage", 230, 500_000),                  # synthetic
    _c("_8fBFa873a8", "Emotional Oranges - West Coast Love | BUMBLE.B Choreography | INTRO Da",
       "BUMBLE.B", 220, 1_500_000),                        # synthetic
    _c("PaSON7HvFao", _AUDIO_TITLE, "Emotional Oranges", 215, 7_125_885),
    _c("975aULBa04g", "[MR/Inst] Emotional Oranges - West Coast Love",
       "Karaoke MR", 215, 50_000),                         # synthetic
    _c("IlkG7Zo5SwA", "Emotional Oranges - West Coast Love (Lyric Video)",
       "Lyric Station", 218, 800_000),                     # synthetic
    _c("FygnMAL5Wvg", "West coast love - Emotional orange",
       "westcoastvibes", 214, 20_000),                     # synthetic
]


def _probe_row(vid, **kw):
    """Probe row with its recorded title; fields can be overridden."""
    row = dict(next(c for c in _PROBE if c["video_id"] == vid))
    row.update(kw)
    return row


# Ordinary similar path: invented uploads of the songs named by the extraction step.
_SIMILAR = [
    _c("OrNah000001", "Ty Dolla $ign - Or Nah (ft. The Weeknd, Wiz Khalifa & DJ Mustard)",
       "Ty Dolla $ign", 251, 520_000_000),
    _c("GoLoko00001", "YG - Go Loko (Official Music Video) ft. Ty Dolla $ign, Jon Z",
       "YG", 241, 210_000_000),
    _c("HandInHand1", "DJ Quik - Hand in Hand", "DJ Quik", 262, 4_900_000),
    _c("AllEyez0001", "The Game - All Eyez (feat. Jeremih)", "The Game", 231, 31_000_000),
]

_EXACT_QUERY = "Emotional Oranges - west coast love"
_EXACT_QUERIES = (_EXACT_QUERY, f'"{_EXACT_QUERY}" topic', f'"{_EXACT_QUERY}"',
                  f"{_EXACT_QUERY} -cover -live -karaoke -remix")
_LLM_QUERIES = tuple(_EXTRACT["queries"])

# Each search_metadata call is recorded as (queries, per_query, allow_soundcloud).
_PROBE_CALL = ((_DESC,), 12, False)              # probe: YouTube only
_SIMILAR_CALL = (_LLM_QUERIES, 20, None)         # the ordinary search leaves it unset
_EXACT_CALL = (_EXACT_QUERIES, 20, None)

# Real reference after the handover, with the neighbors of the real artist.
_REAL_REFERENCE = {"artist": "Emotional Oranges", "track": "West Coast Love",
                   "source": None, "original": None}
_REAL_RESOLVED = dict(_REAL_REFERENCE, source="lastfm-track-search",
                      neighbors=["Masego", "Raveena", "SiR"])
_NEIGHBOR_CALL = (tuple(_REAL_RESOLVED["neighbors"]), 20, None)
_HANDOVER_LOG = ("typo rescue: the found record is rejected, handing over to "
                 "similar with the real reference")


# ---------- helpers ----------

# The refinement step runs offline through the shared no_ytdlp_network fixture in
# tests/conftest.py: a silent yt_dlp.YoutubeDL whose extract_info returns None, while
# _extract_info_no_dl itself stays real.
pytestmark = pytest.mark.usefixtures("no_ytdlp_network")


class _SpanRec:
    """One recorded span: name, input and how it was closed."""

    def __init__(self, name, input=None, as_type="span"):
        self.name, self.input, self.as_type, self.output = name, input, as_type, None

    def finish(self, output=None, **kwargs):
        self.output = output


class _TraceSpy(SearchTrace):
    """Real SearchTrace that records tag() and span() calls.

    Tracing is not enabled (no keys, no client), so the other methods are no-ops.
    """

    def __init__(self, description):
        super().__init__("a" * 32, 1, 2, description)
        self.tags: list[str] = []
        self.spans: list[_SpanRec] = []

    def span(self, name, input=None, as_type="span", **kwargs):
        rec = _SpanRec(name, input, as_type)
        self.spans.append(rec)
        return rec

    def tag(self, tags):
        self.tags.extend(tags)
        super().tag(tags)

    def rescue_span(self):
        return next((s for s in self.spans if s.name == "typo-rescue"), None)


def _rank(vids, best=0, confidence="high", need_clarify=False, first_score=0.9):
    """Ranking reply for a list of ids.

    Scores decrease from first_score; the best item is at position best.
    """
    step = first_score / max(len(vids), 1)
    return {
        "ranked": [{"video_id": v, "score": round(max(first_score - i * step, 0.05), 3),
                    "rationale": "ok"} for i, v in enumerate(vids)],
        "best_index": best,
        "confidence": confidence,
        "verdict": "Подходит.",
        "need_clarify": need_clarify,
        "clarify_question": "Какая песня?" if need_clarify else "",
    }


_UNSET = object()


def _youtube(description, calls, *, probe, exact, similar, probe_result=_UNSET):
    """Mock search_metadata routed by query.

    A query equal to the description (the rescue probe) returns the probe rows,
    exact-track queries return the correct pool, everything else (the ordinary
    similar path) returns the invented songs. probe_result replaces the probe
    answer: an exception is raised, any other value (None included) is returned as
    is.
    """
    async def fake_search(queries, per_query=20, on_progress=None, **kwargs):
        calls.append((tuple(queries), per_query, kwargs.get("allow_soundcloud")))
        if list(queries) == [description]:
            if isinstance(probe_result, Exception):
                raise probe_result
            if probe_result is not _UNSET:
                return copy.deepcopy(probe_result)
            return [dict(c) for c in probe]
        if any(_EXACT_QUERY in q for q in queries):
            return [dict(c) for c in exact]
        return [dict(c) for c in similar]
    return fake_search


def _chat(extract, chats, *, exact_rank=None):
    """Mock bothub.chat_json.

    The extraction call returns extract. The ranking call ranks the pool of the path
    being asked about (the system prompt tells the paths apart).
    """
    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        chats.append(gen_name)
        if gen_name == "llm-extract":
            return copy.deepcopy(extract)
        if system is SYSTEM_RANK_STRICT:
            return (exact_rank or _rank([c["video_id"] for c in _EXACT]))
        return _rank([c["video_id"] for c in _SIMILAR])
    return fake_chat


async def _run(bothub_client, description, extract, *, resolved=None, resolve=None,
               probe=_PROBE, exact=_EXACT, similar=_SIMILAR, probe_result=_UNSET,
               probe_error=None, exact_rank=None, progress=None, rank_tail=None,
               stub_chat=True, **ctx_kwargs):
    """Run SimilarPipeline directly.

    Resolve is replaced: the given `resolve` function, or `resolved` by default.
    YouTube and the ranking step are mocked. Returns out, the list of searches, the
    list of LLM calls, the references passed to resolve, and the trace. probe_error
    makes the probe raise. rank_tail replaces the shared ranking tail
    (_rank_and_decide from services/pipelines/legacy.py). Other keyword arguments go
    to PipelineContext; bothub defaults to the fixture client. A stub client gets
    its chat_json replaced while stub_chat is True.
    """
    resolved = dict(_RESOLVED if resolved is None else resolved)
    calls, chats, resolves = [], [], []

    async def recording_resolve(reference, metadata_svc, trace=None, bothub=None):
        resolves.append(copy.deepcopy(reference))
        if resolve is not None:
            return await resolve(reference, metadata_svc, trace=trace, bothub=bothub)
        return dict(resolved)

    spy = _TraceSpy(description)
    bothub = ctx_kwargs.setdefault("bothub", bothub_client)
    ctx = PipelineContext(description=description, extract=copy.deepcopy(extract),
                          on_progress=progress, trace=spy, **ctx_kwargs)
    fake_chat = _chat(extract, chats, exact_rank=exact_rank)
    if stub_chat and bothub is not None and bothub is not bothub_client:
        bothub.chat_json = fake_chat          # the stub gets its chat_json replaced
    tail_patch = (patch("services.pipelines.similar._rank_and_decide", rank_tail)
                  if rank_tail is not None else nullcontext())
    if probe_error is not None:
        probe_result = probe_error
    with patch("services.llm_search.search_metadata",
               side_effect=_youtube(description, calls, probe=probe, exact=exact,
                                    similar=similar, probe_result=probe_result)), \
         patch("services.llm_search._resolve_reference", side_effect=recording_resolve), \
         patch.object(bothub_client, "chat_json", side_effect=fake_chat), \
         tail_patch:
        out = await SimilarPipeline().run(ctx)
    return SimpleNamespace(out=out, searches=calls, chats=chats, spy=spy,
                           resolves=resolves)


def _real_resolve(real):
    """Resolve: the misspelled reference gets _RESOLVED, the real one gets `real`."""
    async def resolve(reference, metadata_svc, trace=None, bothub=None):
        return dict(_RESOLVED) if reference["artist"] == "Musical Otange" else dict(real)
    return resolve


def queries_of(h):
    """Query lists only, in call order."""
    return [q for q, _, _ in h.searches]


def spy_has_no_rescue(spy):
    """No span and no tag: the rescue never started."""
    return spy.rescue_span() is None and "typo-rescue" not in spy.tags


def kept_ordinary(h):
    """Ordinary similar path with no trace of the rescue.

    One search with the extraction queries, intent similar, no marker.
    """
    return (h.searches == [_SIMILAR_CALL] and h.out.intent == "similar"
            and "typo_rescue" not in h.out.signals and spy_has_no_rescue(h.spy))


def probed_and_kept_ordinary(h):
    """Probe ran, rescue did not happen: the ordinary path follows without a marker."""
    return (h.searches == [_PROBE_CALL, _SIMILAR_CALL] and h.out.intent == "similar"
            and "typo_rescue" not in h.out.signals
            and h.spy.rescue_span() is not None and "typo-rescue" not in h.spy.tags)


def ids_of(out):
    return [c.video_id for c in out.candidates]


_PLAN = rescue_plan(_DESC, _EXTRACT["reference"], _RESOLVED)
_TAIL = frozenset(_PLAN["tail"])


# ══════ network guard ══════

def test_network_is_blocked(_no_network):
    """The guard itself (shared by the suite: tests/conftest.py::_no_network).

    A connect or name lookup raises instead of reaching the network and is counted.
    A real socket is created and closed; the attempts are cleared afterwards (this
    checks the guard, it is not a violation).
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(ConnectionRefusedError, match="connect 127.0.0.1:9"):
            sock.connect(("127.0.0.1", 9))
        assert sock.connect_ex(("127.0.0.1", 9)) == errno.ECONNREFUSED
    finally:
        sock.close()
    with pytest.raises(ConnectionRefusedError, match="create_connection 127.0.0.1:9"):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(socket.gaierror, match="getaddrinfo www.youtube.com:443"):
        socket.getaddrinfo("www.youtube.com", 443)

    assert _no_network == [
        "connect 127.0.0.1:9", "connect_ex 127.0.0.1:9",
        "create_connection 127.0.0.1:9", "getaddrinfo www.youtube.com:443"]
    _no_network.clear()


# ══════ recorded case ══════

async def test_prod_misspelled_artist_finds_the_real_song(bothub_client, caplog):
    """End-to-end misspelled-artist case through search_candidates.

    Resolve runs for real: without Last.fm it gives the recorded result (source
    "llm", no neighbors). The best candidate is the official upload of the wanted
    song, not the unrelated track from _SIMILAR.
    """
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    calls, chats, progress = [], [], []

    async def on_progress(stage, text):
        progress.append((stage, text))

    async def fake_search(queries, per_query=20, on_progress=None, **kwargs):
        calls.append((tuple(queries), per_query, kwargs.get("allow_soundcloud")))
        if list(queries) == [_DESC]:
            return [dict(c) for c in _PROBE]
        if any(_EXACT_QUERY in q for q in queries):
            return [dict(c) for c in _EXACT]
        return [dict(c) for c in _SIMILAR]

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        chats.append(gen_name)
        if gen_name == "llm-extract":
            return copy.deepcopy(_EXTRACT)
        return _rank([c["video_id"] for c in _SIMILAR])

    spy = _TraceSpy(_DESC)
    with patch("services.llm_search.search_metadata", side_effect=fake_search), \
         patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        out = await search_candidates(_DESC, bothub_client, trace=spy,
                                      on_progress=on_progress)

    assert out.intent == "this_track"
    best = out.candidates[out.best_index]
    assert best.video_id == "PaSON7HvFao" and best.title == _AUDIO_TITLE
    assert out.signals["typo_rescue"] == _MARKER
    assert out.intro == _HEAD
    assert out.target == {"artist": "Emotional Oranges", "track": "west coast love",
                          "variant": None}
    assert not out.need_clarify
    # The first search uses the phrase as typed and YouTube only (the short search does
    # not need SoundCloud), then comes the exact track. No similar search runs.
    assert calls[0] == _PROBE_CALL
    assert calls == [_PROBE_CALL, _EXACT_CALL]
    # The pool holds only uploads of the found record.
    assert set(ids_of(out)) == _RECORD and out.best_index == 0
    assert "Ty Dolla" not in {c.channel for c in out.candidates}
    # Trace: the "typo-rescue" span and tag.
    sp = spy.rescue_span()
    assert sp is not None and sp.as_type == "retriever"
    assert sp.input == {"query": _DESC, "typed_artist": "Musical Otange"}
    assert sp.output == {"raw": 8, "match": "PaSON7HvFao"}
    assert "typo-rescue" in spy.tags
    # Progress and the log line.
    assert ("intro", _HEAD) in progress
    assert ("typo rescue: unknown artist 'Musical Otange' in 'Musical otange "
            "west coast love' -> Emotional Oranges - west coast love") in caplog.text
    assert chats[0] == "llm-extract"


async def test_prod_case_on_the_pipeline_level(bothub_client):
    """The same at the pipeline level: resolve is replaced with the recorded result."""
    h = await _run(bothub_client, _DESC, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]
    assert set(ids_of(h.out)) == _RECORD


def test_real_probe_two_strong_votes_and_four_confirming():
    """Vote tally on the recorded probe rows.

    Two strong votes: the official upload and the "[MR/Inst]" karaoke row, which the
    noise pattern does not mark. Four confirming votes: cover, live, choreography,
    lyric video. The "MUL ACADEMY" channel does not vote: decor after a slash does
    not confirm a channel.
    """
    strong = {row["video_id"]: artist for row, artist, _how, is_strong
              in _vote_tally(_PROBE, _TAIL) if is_strong}
    confirming = {row["video_id"]: artist for row, artist, _how, is_strong
                  in _vote_tally(_PROBE, _TAIL) if not is_strong}
    assert strong == {"PaSON7HvFao": "Emotional Oranges",
                      "975aULBa04g": "Emotional Oranges"}
    assert confirming == {"-aJaxP7iEWU": "Emotional Oranges",
                          "V8HZ8ytCN6s": "Emotional Oranges",
                          "_8fBFa873a8": "Emotional Oranges",
                          "IlkG7Zo5SwA": "Emotional Oranges"}
    # Without a vote: the dance-channel row (noise, no credit, unconfirmed channel) and
    # the fan upload with the title first.
    assert not (set(strong) | set(confirming)) & {"oPRyE6bzOcI", "FygnMAL5Wvg"}
    hit = _vote_artist(_PROBE, _PLAN)
    assert hit["artist"] == "Emotional Oranges"
    assert hit["video_id"] == "PaSON7HvFao" and hit["title"] == _AUDIO_TITLE


# ══════ when the rescue does not start ══════

async def test_artist_with_neighbors_keeps_the_similar_flow(bothub_client):
    """The artist has neighbors: it exists, so no probe runs."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=["Ty Dolla $ign"]))
    assert h.out.intent == "similar"
    assert "typo_rescue" not in h.out.signals
    assert h.out.intro == _EXTRACT["intro"]
    # A neighbor is in the queries and there was no phrase search. Up to three
    # named-track queries go before the neighbors (here every extraction query names a
    # track); the neighbor takes the fourth place.
    assert h.searches == [(("YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
                            "Ty Dolla $ign", "The Game All Eyez ft. Jeremih"), 20, None)]
    assert spy_has_no_rescue(h.spy)


async def test_artist_confirmed_by_a_channel_keeps_the_similar_flow(bothub_client):
    """Source "ytdlp-channel", no neighbors: a channel confirmed the artist."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, source="ytdlp-channel"))
    assert kept_ordinary(h)


async def test_reference_with_a_track_keeps_the_similar_flow(bothub_client):
    """The reference has a track: this is not an artist without a song title."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["track"] = "West Coast Love"
    h = await _run(bothub_client, _DESC, extract,
                   resolved=dict(_RESOLVED, track="West Coast Love"))
    assert kept_ordinary(h)


async def test_short_tail_keeps_the_similar_flow(bothub_client):
    """Only one word follows the artist in the request: the tail is too short."""
    h = await _run(bothub_client, "похожее на Musical otange love", _EXTRACT)
    assert kept_ordinary(h)


async def test_tail_of_generic_words_only_keeps_the_similar_flow(bothub_client):
    """Tail of generic words only: there is no title."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["artist"] = "unknown band"
    resolved = dict(_RESOLVED, artist="unknown band")
    h = await _run(bothub_client, "similar to unknown band sad songs", extract,
                   resolved=resolved)
    assert kept_ordinary(h)


@pytest.mark.parametrize("title_word", ["californication", "teardrops"])
async def test_one_word_tail_costs_no_extra_search(bothub_client, title_word):
    """A one-word tail is out of contract: no plan is built and no extra search runs."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["artist"] = "Zqx Band"
    resolved = dict(_RESOLVED, artist="Zqx Band")
    h = await _run(bothub_client, f"похожее на Zqx Band {title_word}", extract,
                   resolved=resolved)
    assert kept_ordinary(h)


# ══════ when the rescue fails or gets in the way ══════

async def test_probe_with_wrong_songs_falls_back_to_similar(bothub_client):
    """The probe returned unrelated songs: the ordinary similar path runs.

    Exactly one probe runs, search_metadata is called twice in total.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_SIMILAR)
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert h.chats == ["llm-rank"]
    assert h.spy.rescue_span().output == {"raw": 4, "match": ""}


async def test_failing_probe_falls_back_to_similar(bothub_client, caplog):
    """The probe raised: the search does not fail, the ordinary path runs."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe_error=RuntimeError("ytsearch failed"))
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert "typo rescue: phrase probe failed" in caplog.text
    assert h.spy.rescue_span().output == {"raw": 0, "match": ""}


async def test_failing_probe_processing_keeps_the_ordinary_flow(bothub_client, caplog):
    """All probe processing sits inside a try.

    The candidate filter raises on the probe rows. The error is swallowed and the
    ordinary path goes on with the same filter.
    """
    from services.llm_search import _filter_candidates as real_filter
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    calls = []

    def flaky(raw, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("duration")
        return real_filter(raw, *args, **kwargs)

    with patch("services.llm_search._filter_candidates", side_effect=flaky):
        h = await _run(bothub_client, _DESC, _EXTRACT)
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert "typo rescue: phrase probe failed" in caplog.text


@pytest.mark.parametrize("junk", [None, {"entries": []}, "west coast love"])
async def test_probe_answer_that_is_not_a_list_keeps_the_ordinary_flow(
        bothub_client, caplog, junk):
    """The probe returned None, a dict or a string: the ordinary path runs.

    A non-list is dropped instead of breaking the search.
    """
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT, probe_result=junk)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 0, "match": ""}
    if junk is not None:
        assert (f"typo rescue: phrase probe returned {type(junk).__name__}, "
                "ignored") in caplog.text


async def test_russian_phrase_is_rescued(bothub_client):
    """The request phrase wrapped in request words.

    Those words are cut off and the track stays as typed by the user.
    """
    desc = "похожее на Musical otange west coast love"
    h = await _run(bothub_client, desc, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD
    assert h.searches == [((desc,), 12, False), _EXACT_CALL]


async def test_empty_exact_search_falls_back_to_similar(bothub_client):
    """The exact-track search returned nothing: fallback to the ordinary path."""
    h = await _run(bothub_client, _DESC, _EXTRACT, exact=[])
    assert h.out.intent == "similar"
    assert h.out.intro == _EXTRACT["intro"]
    assert h.searches == [_PROBE_CALL, _EXACT_CALL, _SIMILAR_CALL]
    assert h.chats == ["llm-rank"]            # only the similar ranking
    assert "typo_rescue" not in h.out.signals
    assert "typo-rescue" not in h.spy.tags


async def test_exact_pool_without_the_record_falls_back(bothub_client):
    """The exact search answered but holds no upload of the found record.

    No rescue: the ordinary path runs.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   exact=[_EXACT[1], _EXACT[7]])
    assert h.out.intent == "similar"
    assert h.searches == [_PROBE_CALL, _EXACT_CALL, _SIMILAR_CALL]
    assert "typo_rescue" not in h.out.signals


async def test_rank_clarify_on_the_exact_track_falls_back(bothub_client):
    """The ranking step asked for clarification on the exact track.

    The caller goes the ordinary similar path, the clarification does not surface.
    """
    without_official = [c for c in _EXACT if c["video_id"] != "PaSON7HvFao"]
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   exact=[dict(c, views=c["views"] // 10) for c in without_official],
                   exact_rank=_rank([c["video_id"] for c in without_official],
                                    need_clarify=True))
    assert h.out.intent == "similar"
    assert not h.out.need_clarify
    assert "typo_rescue" not in h.out.signals


async def test_failing_progress_does_not_break_the_rescue(bothub_client):
    """on_progress raises: the rescue still returns a result.

    Progress reporting must never break the search.
    """
    seen = []

    async def progress(stage, text):
        seen.append((stage, text))
        if stage == "intro":
            raise RuntimeError("chat closed")

    h = await _run(bothub_client, _DESC, _EXTRACT, progress=progress)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.intro == _HEAD
    assert seen[-1] == ("intro", _HEAD)


# ══════ artist name: title credit first, channel second ══════

@pytest.mark.parametrize("title, channel, want", [
    # title credit, channel does not matter
    ("[MR/Inst] Emotional Oranges - West Coast Love", "Karaoke MR", "Emotional Oranges"),
    ("[LIVE BITE] Emotional Oranges - West Coast Love I Wonderwall Stage",
     "Wonderwall Stage", "Emotional Oranges"),
    ("Cover | Emotional Oranges - West Coast Love (Cover by NATTY)",
     "KISS OF LIFE", "Emotional Oranges"),
    ("Emotional Oranges - West Coast Love | A COLORS SHOW", "COLORS", "Emotional Oranges"),
    ("Emotional Oranges (Official) - West Coast Love", "", "Emotional Oranges"),
    ("Emotional Oranges - West Coast Love", "Music Daily", "Emotional Oranges"),
    ("Emotional Oranges — West Coast Love", "Музыка", "Emotional Oranges"),
    # no credit: title first, or no dash
    ("West coast love - Emotional orange", "westcoastvibes", ""),
    ("West Coast Love", "Emotional Oranges - Topic", "Emotional Oranges"),
    ("West Coast Love", "EmotionalOrangesVEVO", "EmotionalOranges"),
    ("West Coast Love", "West Coast Love - Topic", ""),              # made of tail words only
    ("West Coast Love", "Various Artists - Topic", ""),       # pseudo-artist
    ("West Coast Love", "Music Daily", ""),                   # channel not confirmed by title
    ("West Coast Love", "Emotional Vibes", ""),               # a generic word does not count
    ("Emotional West Coast Love", "Emotional Oranges", ""),   # every channel word is required
    ("West Coast Love (Official Video)", "Emotional Oranges", ""),   # no words outside the tail
    ("West Coast Love (feat. Someone) | A COLORS SHOW", "COLORS", ""),   # a show label is decor
    # decor after "/": the channel is confirmed by the title before the slash only
    ("WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL ACADEMY",
     "MUL ACADEMY", ""),
    ("WEST COAST LOVE - EMOTIANAL ORANGE / GROUP B / MUL ACADEMY",
     "MUL ACADEMY", ""),
    ("Emotional Oranges West Coast Love", "Music Daily", ""),
    ("Emotional Oranges West Coast Love", "Emotional Oranges", "Emotional Oranges"),
    ("Emotional Oranges 'West Coast Love'", "Emotional Oranges Official",
     "Emotional Oranges Official"),                           # a label does not block it
    ("Live - West Coast Love", "", ""),                       # the credit names no artist
])
def test_what_a_probe_row_names(title, channel, want):
    assert _named_artist({"title": title, "channel": channel}, _TAIL)[0] == want


def test_artist_key_ignores_case_spacing_and_labels():
    """Rows are compared by key: case, spacing and labels do not split one artist."""
    keys = {_artist_key(n) for n in (
        "Emotional Oranges", "EMOTIONAL ORANGES", "EmotionalOranges",
        "Emotional Oranges Official", "The Weeknd", "TheWeeknd")}
    assert keys == {"emotionaloranges", "weeknd"}


@pytest.mark.parametrize("spellings, key", [
    (("Motörhead", "Motorhead", "MOTÖRHEAD"), "motorhead"),
    (("Mötley Crüe", "Motley Crue"), "motleycrue"),
    (("Beyoncé", "Beyonce"), "beyonce"),
    (("Ty Dolla $ign", "Ty Dolla Sign"), "tydollasign"),
    (("A$AP Rocky", "ASAP Rocky"), "asaprocky"),
    (("Ke$ha", "Kesha"), "kesha"),
])
def test_artist_key_folds_diacritics_and_the_dollar_sign(spellings, key):
    """Diacritics fold and "$" reads as "s".

    Motörhead and Motorhead, Ty Dolla $ign and Ty Dolla Sign: differently spelled
    rows of one song do not split the votes.
    """
    assert {_artist_key(s) for s in spellings} == {key}


def test_channel_words_are_long_and_neither_generic_nor_labels():
    """Channel words are at least 3 characters long and not generic or labels.

    A channel with no such word (only generic words, labels or short ones)
    is not confirmed by the title.
    """
    assert _channel_words("Emotional Oranges Official") == ["emotional", "oranges"]
    assert _channel_words("Emotional Oranges HD Channel") == ["emotional", "oranges"]
    assert _channel_words("Music Daily") == ["daily"]
    assert _channel_words("Chill Vibes") == []
    assert _channel_words("U2") == []
    assert _channel_words("Official HD Channel") == []


@pytest.mark.parametrize("without_official", [False, True])
async def test_karaoke_upload_first_gives_the_artist_from_the_title(
        bothub_client, without_official):
    """A karaoke upload comes first in the probe.

    The official one has fewer views or is absent: the artist comes from the title,
    not from the karaoke channel.
    """
    probe = [dict(c) for c in _PROBE]
    if without_official:
        probe = [c for c in probe if c["video_id"] != "PaSON7HvFao"]
    else:
        next(c for c in probe if c["video_id"] == "PaSON7HvFao")["views"] = 20_000
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.spy.rescue_span().output["match"] == "975aULBa04g"


@pytest.mark.parametrize("fan", [
    _c("v1", "West Coast Love (Official Audio)", "Vibe Music", 214, 900_000),
    _c("v2", "West Coast Love | A COLORS SHOW", "COLORS", 214, 900_000),
    _c("v3", "West Coast Love (Official Audio)", "Music Daily", 214, 900_000),
])
async def test_unconfirmed_channel_is_not_taken_for_the_artist(bothub_client, fan):
    """Two rows on one channel, with no artist in the title.

    A channel that the title does not confirm (a show label included) does not
    become the artist.
    """
    twin = dict(fan, video_id=fan["video_id"] + "b", views=800_000)
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[fan, twin])
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 2, "match": ""}


async def test_show_label_channel_loses_to_the_title_credit(bothub_client):
    """A row with a show label is named by the title credit, not by the show channel.

    The show label does not reach the line shown to the user either.
    """
    probe = [_c("c1", "Emotional Oranges - West Coast Love | A COLORS SHOW",
                "COLORS", 214, 500_000),
             _c("c2", "Emotional Oranges - West Coast Love", "COLORS", 214, 400_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_leading_bracket_groups_do_not_hide_the_credit(bothub_client):
    """Leading bracket groups are dropped when there is no channel.

    Rows like "[MR/Inst] Emotional Oranges - ..." and "[Instrumental] Emotional
    Oranges - ..." both name the artist.
    """
    probe = [_probe_row("975aULBa04g", channel=""),
             _c("k2", "[Instrumental] Emotional Oranges - West Coast Love",
                "", 215, 40_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


async def test_cover_prefix_does_not_hide_the_credit(bothub_client):
    """The segment before "|" is decor: the credit after "Cover |" is found."""
    probe = [_probe_row("-aJaxP7iEWU", channel=""),
             _c("c2", "Cover | Emotional Oranges - West Coast Love", "", 214, 5_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


_NOISY_CREDIT_ROWS = [_probe_row("-aJaxP7iEWU"), _probe_row("IlkG7Zo5SwA"),
                     _probe_row("FygnMAL5Wvg")]


async def test_noisy_rows_alone_elect_nobody(bothub_client):
    """Noisy rows with a credit (cover, lyric video) elect nobody.

    There is no strong vote, so there is no rescue.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_NOISY_CREDIT_ROWS)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


async def test_noisy_rows_add_votes_to_a_strong_artist(bothub_client):
    """Noisy rows confirm the artist already named by a strong vote.

    One clean credited row plus a cover and a lyric video give three votes.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=_NOISY_CREDIT_ROWS + [_probe_row("PaSON7HvFao")])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_platform_channels_need_no_title_confirmation(bothub_client):
    """Topic and VEVO are platform artist channels: the title need not confirm them.

    The title has no dash, so the request phrase is shown as is.
    """
    probe = [_c("p1", "West Coast Love", "Emotional Oranges - Topic", 214, 300_000),
             _c("p2", "West Coast Love", "EmotionalOrangesVEVO", 214, 200_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == "Похоже, вы искали трек: Emotional Oranges - west coast love"


async def test_own_upload_without_the_artist_in_the_title_confirms_its_topic_channel(
        bothub_client):
    """An own upload without the artist in the title, next to a Topic upload.

    The platform row gives the strong vote, the plain channel confirms it. This row
    shape occurs in real search pools.
    """
    own = _c("t1", "West Coast Love (Official Video)", "Emotional Oranges", 214, 300_000)
    topic = _c("t2", "West Coast Love", "Emotional Oranges - Topic", 214, 200_000)
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[own, topic])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER

    # Without a strong vote the channel elects nobody: two such uploads alone give no
    # rescue.
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[own, dict(own, video_id="t3", views=250_000)])
    assert probed_and_kept_ordinary(h)


async def test_plain_channel_row_only_confirms_an_already_named_artist(bothub_client):
    """An uncredited row on a plain channel only confirms an already named artist.

    The strong vote must have the same key. Two such rows alone elect nobody.
    """
    plain = _c("p1", "Emotional Oranges West Coast Love", "Emotional Oranges",
               214, 500_000)
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[plain, dict(plain, video_id="p1b", views=400_000)])
    assert probed_and_kept_ordinary(h)
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[plain, _probe_row("PaSON7HvFao")])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


async def test_own_channel_named_like_the_artist_confirms(bothub_client):
    """A plain channel with the same key as the strong vote confirms the artist.

    The title may hold only part of the channel name words (an own upload). A
    channel with another name does not confirm, and one strong vote is not enough.
    """
    probe = [_probe_row("PaSON7HvFao"),
             _c("p1", "Emotional West Coast Love", "Emotional Oranges", 214, 500_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER

    probe = [_probe_row("PaSON7HvFao"),
             _c("p1", "Emotional West Coast Love", "Emotional Vibes", 214, 500_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


async def test_credit_and_channel_spellings_count_as_one_artist(bothub_client):
    """A title credit and a labeled channel ("Official") give the same key.

    A strong vote plus a confirmation is enough. The shown name comes from the
    credited row, not from the channel with the label.
    """
    probe = [_c("n1", "Emotional Oranges West Coast Love",
                "Emotional Oranges Official", 214, 500_000),
             _c("n2", "Emotional Oranges - West Coast Love",
                "EmotionalOrangesVEVO", 214, 400_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_clip_and_unknown_duration_still_vote(bothub_client):
    """Duration does not matter for a vote.

    A 45-second clip and a row without duration also name the artist.
    """
    probe = [_c("x1", "[MR/Inst] Emotional Oranges - West Coast Love",
                "Karaoke MR", 45, 5_000_000),
             _c("x2", "Emotional Oranges - West Coast Love (Lyric Video)",
                "Lyric Station", 0, 4_000_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_differently_spelled_rows_are_one_artist(bothub_client):
    """Rows spelled differently (Motörhead and Motorhead) do not split the votes."""
    ace = {"tail": ["ace", "of", "spades"], "phrase": "ace of spades"}
    hit = _vote_artist([
        _c("d1", "Motörhead - Ace of Spades", "Motörhead", 271, 90_000_000),
        _c("d2", "Motorhead - Ace of Spades (Lyrics)", "Lyric Station", 270, 5_000_000)],
        ace)
    assert hit["artist"] == "Motörhead" and hit["video_id"] == "d1"
    or_nah = {"tail": ["or", "nah"], "phrase": "or nah"}
    hit = _vote_artist([
        _c("y1", "Ty Dolla $ign - Or Nah (ft. The Weeknd)", "Ty Dolla $ign", 251, 500_000_000),
        _c("y2", "Ty Dolla Sign - Or Nah (Lyrics)", "Lyrics", 250, 1_000_000)],
        or_nah)
    assert hit["artist"] == "Ty Dolla $ign" and hit["video_id"] == "y1"


_DANCE_ROWS = [
    _probe_row("oPRyE6bzOcI", duration=200, views=3_000_000),
    _c("MUL00000002", "WEST COAST LOVE - EMOTIANAL ORANGE / GROUP B / MUL ACADEMY",
       "MUL ACADEMY", 200, 2_000_000),
]


@pytest.mark.parametrize("credit_rows, want", [
    (["PaSON7HvFao"], "similar"),            # one strong vote: short of two
    (["PaSON7HvFao", "IlkG7Zo5SwA"], "this_track"),   # the credit wins
], ids=["one-credit-row", "two-credit-rows"])
async def test_decor_after_the_slash_does_not_confirm_a_channel(
        bothub_client, credit_rows, want):
    """A fan channel never wins against credited rows.

    The fan channel has two uploads where its name sits in the decor after the title
    ("... / MUL ACADEMY"); the credited rows are one or two.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=_DANCE_ROWS + [_probe_row(v) for v in credit_rows])
    if want == "similar":
        assert probed_and_kept_ordinary(h)
    else:
        assert h.out.intent == "this_track"
        assert h.out.signals["typo_rescue"] == _MARKER


_COVERS = [_c(f"cx{i}", "Singer X - West Coast Love (Cover)", "Singer X", 214,
              400_000 + i) for i in range(3)]


@pytest.mark.parametrize("credit_rows, want", [
    (["PaSON7HvFao"], "similar"),            # the cover singer does not win
    (["PaSON7HvFao", "IlkG7Zo5SwA"], "this_track"),   # the original wins
], ids=["one-credit-row", "two-credit-rows"])
async def test_covers_do_not_elect_the_cover_singer(bothub_client, credit_rows, want):
    """The cover singer does not win against one original row.

    Three covers are credited to the cover singer. Against two original rows the
    original wins.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[_probe_row(v) for v in credit_rows] + _COVERS)
    if want == "similar":
        assert probed_and_kept_ordinary(h)
        assert h.spy.rescue_span().output["match"] == ""
    else:
        assert h.out.intent == "this_track"
        assert h.out.signals["typo_rescue"] == _MARKER


async def test_rows_without_the_whole_tail_do_not_vote(bothub_client):
    """Only rows with the whole tail vote.

    Two uploads of another song next to one row of the found record decide nothing.
    """
    probe = [_c("o1", "Ty Dolla $ign - Or Nah (Official Video)", "Ty Dolla $ign", 251, 5_000_000),
             _c("o2", "Ty Dolla $ign - Or Nah (Lyric Video)", "Ty Dolla $ign", 250, 4_000_000),
             _probe_row("PaSON7HvFao")]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


@pytest.mark.parametrize("single", [
    _probe_row("PaSON7HvFao"),
    _probe_row("-aJaxP7iEWU"),
    _probe_row("FygnMAL5Wvg"),
])
async def test_one_row_names_nobody(bothub_client, single):
    """A single credited row decides nothing."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[single])
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 1, "match": ""}


_OTHER_SINGERS = [
    _c("s1", "Lana Del Rey - West Coast Love (Official Video)", "LanaDelReyVEVO",
       260, 3_000_000),
    _c("s2", "Some Singer - West Coast Love", "Some Singer - Topic", 230, 900_000),
]


@pytest.mark.parametrize("twice", [False, True])
async def test_two_artists_with_the_same_count_name_nobody(bothub_client, twice):
    """Two different credits with an equal count: nobody is elected.

    The count is one row or two rows per artist.
    """
    probe = _OTHER_SINGERS + [_probe_row("PaSON7HvFao", views=40_000)]
    if twice:
        probe += [dict(_OTHER_SINGERS[0], video_id="s1b",
                       title="Lana Del Rey - West Coast Love"),
                  dict(_OTHER_SINGERS[1], video_id="s2b",
                       title="Some Singer - West Coast Love (Audio)")]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


# ══════ a rejected song does not come back, handover of the real reference ══════

def test_cut_to_record_keeps_the_record_and_drops_rejected_titles():
    """Pool cut: only uploads of the found record stay.

    The cleaned title holds the whole tail. Rows rejected by title are dropped by
    the same check as in _filter_and_enrich.
    """
    pool = [Candidate("a", _AUDIO_TITLE, "Emotional Oranges", 215, 1),
            Candidate("b", _SHOW_TITLE, "Emotional Oranges", 647, 1),
            Candidate("c", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 1),
            Candidate("d", "Emotional Oranges", "Release - Topic", 200, 1)]
    record, rejected = _cut_to_record(pool, _TAIL, set())
    assert [c.video_id for c in record] == ["a", "c"] and rejected == 0
    # the user rejected the found song by its card title
    record, rejected = _cut_to_record(pool, _TAIL, _banned_keys({_AUDIO_TITLE}))
    assert record == [] and rejected == 2
    # a ban on another song leaves the found record alone
    record, rejected = _cut_to_record(pool, _TAIL, _banned_keys({"Emotional Oranges"}))
    assert [c.video_id for c in record] == ["a", "c"] and rejected == 0


@pytest.mark.parametrize("title, want", [
    ("Emotional Oranges - West Coast Love (Audio)", "West Coast Love"),
    ("[MR/Inst] Emotional Oranges - West Coast Love", "West Coast Love"),
    ("Emotional Oranges — West Coast Love [Official Lyric Video]", "West Coast Love"),
    ("West Coast Love - Emotional Oranges", "West Coast Love"),       # title first
    ("Emotional Oranges - West Coast Love | A COLORS SHOW", "West Coast Love"),   # the show label is cut
    ("West Coast Love", "west coast love"),                 # no dash: the phrase as is
    ("Emotional Oranges - (Audio)", "west coast love"),     # empty after the cut
    ("Emotional Oranges - West Coast", "west coast love"),  # the tail is not whole on either side
])
def test_shown_title(title, want):
    assert _shown_title(title, "west coast love", _TAIL) == want


def test_record_is_rejected_when_a_rejected_title_holds_the_whole_tail():
    """The record is rejected when one of the rejected titles holds the whole tail.

    This holds even for a row with the title first. Another song does not count.
    """
    assert _record_rejected({_AUDIO_TITLE}, _TAIL)
    assert _record_rejected({"West Coast Love - Emotional Oranges"}, _TAIL)
    assert _record_rejected({"Emotional Oranges - West Coast Love (Lyrics)"}, _TAIL)
    assert not _record_rejected({"Emotional Oranges"}, _TAIL)
    assert not _record_rejected({"Emotional Oranges - West Coast Love"},
                                frozenset(["west", "coast", "love", "song"]))
    assert not _record_rejected(None, _TAIL)
    assert not _record_rejected(set(), _TAIL)


async def test_rejected_record_is_handed_over_with_the_real_reference(
        bothub_client, caplog):
    """excluded_titles holds the found song: the rescue does not return it.

    The site sends the card title on every "not it" tap. The similar search runs
    with the real reference and without extraction queries; no exact search is
    needed.
    """
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT, resolve=_real_resolve(_REAL_RESOLVED),
                   excluded_titles={_AUDIO_TITLE})
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert "typo_rescue" not in h.out.signals
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]
    assert h.resolves == [_EXTRACT["reference"], _REAL_REFERENCE]
    assert _HANDOVER_LOG in caplog.text
    assert "typo-rescue" not in h.spy.tags


async def test_empty_pool_after_the_title_rejection_is_a_handover(bothub_client):
    """An empty remainder after the exact search is a handover, not None.

    Title rejection emptied it. Called directly with the probe, the early rejection
    check and the exact search mocked: otherwise the branch is unreachable, the
    rejection is usually seen before the search.
    """
    async def fake_run(self, ctx):
        return SearchOut(intent="this_track", signals={}, queries=[], assoc=[],
                         candidates=[Candidate("a", _AUDIO_TITLE, "Emotional Oranges", 215, 1),
                                     Candidate("c", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 1)],
                         best_index=0, confidence="high")

    ctx = PipelineContext(description=_DESC, extract=copy.deepcopy(_EXTRACT),
                          bothub=bothub_client, trace=_TraceSpy(_DESC),
                          excluded_titles={_AUDIO_TITLE})
    hit = {"artist": "Emotional Oranges", "track": "west coast love",
           "video_id": "x", "title": "West Coast Love - Emotional Oranges"}
    with patch("services.pipelines._typo_rescue.probe_phrase",
               AsyncMock(return_value=hit)), \
         patch("services.pipelines._typo_rescue._record_rejected", return_value=False), \
         patch.object(ThisTrackPipeline, "run", fake_run):
        out = await try_typo_rescue(ctx, _EXTRACT["reference"], dict(_RESOLVED))
    assert out == {"handover": {"artist": "Emotional Oranges", "track": "West Coast Love"}}


async def test_handover_without_neighbors_keeps_the_llm_queries(bothub_client):
    """The real artist has no neighbors: the extraction queries stay.

    The reference is still the real one.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolve=_real_resolve(dict(_REAL_REFERENCE, source="llm", neighbors=[])),
                   excluded_titles={_AUDIO_TITLE})
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]


_SITE_MISS = dict(resolve=_real_resolve(_REAL_RESOLVED), excluded_titles={_AUDIO_TITLE})


@pytest.mark.parametrize("streak", [2, 3])
async def test_handover_starts_the_neighbor_window_from_zero(bothub_client, streak):
    """Handover at streak 2 and 3: the neighbor window starts from zero.

    The misses were counted for a name that does not exist. The search is not empty
    and holds neighbors from window zero. Without the reset the third miss would
    move the window past the neighbor list and the search would find nothing.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, restart_streak=streak, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]
    assert h.out.candidates and not h.out.need_clarify


@pytest.mark.parametrize("neighbors", [[], ["Emotional Oranges"]],
                         ids=["no-neighbors", "self-only"])
async def test_handover_with_an_empty_window_keeps_the_llm_queries(bothub_client, neighbors):
    """An empty neighbor window: the extraction queries stay, whatever the streak.

    The window is empty with no neighbors or with the artist alone.
    """
    real = dict(_REAL_REFERENCE, source="llm", neighbors=neighbors)
    h = await _run(bothub_client, _DESC, _EXTRACT, resolve=_real_resolve(real),
                   excluded_titles={_AUDIO_TITLE}, restart_streak=3)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]
    assert h.out.candidates and not h.out.need_clarify


async def test_handover_with_every_leading_neighbour_rejected_keeps_the_llm_queries(
        bothub_client):
    """Every neighbor query rejected by the echo guard: the extraction queries stay.

    The user taps "not it" on the song and on three of its neighbors (the
    first window is rejected). Otherwise the list would be empty and the
    search would find nothing.
    """
    rejected = {_ref_key(n) for n in _REAL_RESOLVED["neighbors"][:3]}   # the first window
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_artists=rejected, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]
    assert h.out.candidates and not h.out.need_clarify


async def test_ordinary_flow_with_every_neighbour_rejected_is_unchanged(bothub_client):
    """Without a handover the list emptied by the echo guard stays empty.

    Only the handover refills it. The echo guard runs only on a restart (a rejected
    title is present).
    """
    rejected = {_ref_key(n) for n in _REAL_RESOLVED["neighbors"]}
    rejected |= {_ref_key(a) for a in ("YG", "Ty Dolla $ign", "Ty Dolla Sign", "DJ Quik", "The Game")}
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=list(_REAL_RESOLVED["neighbors"])),
                   excluded_artists=rejected, excluded_titles={"Some Other Song"})
    assert queries_of(h) == [()]


@pytest.mark.parametrize("streak, want", [
    (1, ("YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
         "Raveena", "SiR", "The Game All Eyez ft. Jeremih")),
    (3, _LLM_QUERIES),
], ids=["streak-1", "streak-3"])
async def test_ordinary_similar_flow_keeps_the_streak_rotation(bothub_client, streak, want):
    """Without a handover the neighbor window shifts by streak.

    Up to three named-track queries go before the neighbors (see
    tests/test_similar_named_tracks.py); without neighbors the extraction order is
    unchanged.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=list(_REAL_RESOLVED["neighbors"])),
                   restart_streak=streak)
    assert queries_of(h) == [want]
    assert spy_has_no_rescue(h.spy)


# Probe rows on a platform channel, with the artist after the dash.
_TITLE_FIRST = [
    _c("t1", "West Coast Love - Emotional Oranges", "Emotional Oranges - Topic",
       214, 900_000),
    _c("t2", "West Coast Love - Emotional Oranges (Audio)", "Emotional Oranges - Topic",
       214, 800_000),
]


async def test_title_first_probe_rows_still_recognize_the_rejection(bothub_client):
    """The probe rows name the artist after the dash.

    The rejected record is still recognized: the rejected title holds the whole
    tail, and the exact search does not start.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_TITLE_FIRST, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]


async def test_rejected_other_song_does_not_turn_title_first_rows_into_a_handover(
        bothub_client):
    """A rejected other song and title-first probe rows give an ordinary rescue.

    The handover has one condition, and the rejected title does not hold the whole
    tail.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_TITLE_FIRST,
                   resolve=_real_resolve(_REAL_RESOLVED),
                   excluded_titles={"Emotional Oranges"})
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]


async def test_rejection_of_another_song_keeps_the_rescue(bothub_client):
    """excluded_titles with another song: an ordinary rescue.

    The other song does not get into the answer.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_titles={"Emotional Oranges"})
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]
    assert set(ids_of(h.out)) == _RECORD


async def test_rejected_uploads_never_leak_through_the_rescue(bothub_client):
    """excluded_ids holds all official uploads.

    Videos marked by the user never come back, even when the ranking puts another
    upload of the same song first.
    """
    official = {"PaSON7HvFao", "-CLoMjSil30"}
    same_song = ["JH_cBV25D6U", "MDDvdIGBqGE", "S0FtunH5TMo", "-aJaxP7iEWU",
                 "wv_FnSw1iY4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids=official,
                   exact_rank=_rank(same_song + ["GMnSKIz6TQ4"], first_score=0.6))
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.candidates[h.out.best_index].video_id == "JH_cBV25D6U"
    assert set(ids_of(h.out)) == set(same_song)
    assert not (official & set(ids_of(h.out)))


# ══════ the pool is cut to the found record ══════

async def test_best_outside_the_record_moves_to_the_first_kept(bothub_client):
    """The official upload is excluded by id, so ranking runs.

    The model puts another song first. Only uploads of the found record stay in the
    pool, and the best one is the first of them.
    """
    order = ["GMnSKIz6TQ4", "JH_cBV25D6U", "MDDvdIGBqGE", "-CLoMjSil30",
             "S0FtunH5TMo", "-aJaxP7iEWU", "wv_FnSw1iY4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids={"PaSON7HvFao"},
                   exact_rank=_rank(order))
    assert h.out.intent == "this_track"
    assert set(ids_of(h.out)) == _RECORD - {"PaSON7HvFao"}
    assert h.out.best_index == 0
    assert h.out.candidates[0].video_id == "JH_cBV25D6U"


async def test_best_keeps_its_upload_when_the_pool_is_cut(bothub_client):
    """The model picked a record upload not first in the list.

    The best index moves to the same video_id. Record uploads the model did not
    score stay in the pool after the scored ones.
    """
    order = ["-CLoMjSil30", "JH_cBV25D6U", "MDDvdIGBqGE", "GMnSKIz6TQ4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids={"PaSON7HvFao"},
                   exact_rank=_rank(order, best=2))
    assert ids_of(h.out)[:2] == ["JH_cBV25D6U", "MDDvdIGBqGE"]
    assert set(ids_of(h.out)) == _RECORD - {"PaSON7HvFao"}
    assert h.out.best_index == 1
    assert h.out.candidates[h.out.best_index].video_id == "MDDvdIGBqGE"


# ══════ LLM client and the repeat envelope ══════

async def test_without_an_llm_client_the_rescue_is_skipped(bothub_client):
    """No LLM client: the exact search cannot run, so there is nothing to probe.

    The ordinary path runs as usual, with the ranking tail replaced.
    """
    async def fake_rank_tail(ctx, f, queries, filtered, *args, **kwargs):
        return SearchOut(intent=f.intent, signals={}, queries=list(queries), assoc=[],
                         candidates=[], best_index=-1, confidence="low")

    h = await _run(bothub_client, _DESC, _EXTRACT, rank_tail=fake_rank_tail,
                   bothub=None)
    assert h.out.intent == "similar"
    assert h.out.queries == _EXTRACT["queries"]
    assert kept_ordinary(h)


async def test_client_stub_without_sonar_flag_skips_the_rescue(bothub_client):
    """A client stub without sonar_enabled: the rescue is skipped without a failure.

    ThisTrackPipeline reads the attribute unchecked. The ordinary path runs with
    this stub.
    """
    h = await _run(bothub_client, _DESC, _EXTRACT, bothub=SimpleNamespace())
    assert kept_ordinary(h)


async def test_client_stub_without_chat_json_skips_the_rescue(bothub_client):
    """A stub without chat_json does not count as a client: the rescue is skipped.

    The ordinary path is checked with the ranking tail replaced, as it needs a real
    client.
    """
    async def fake_rank_tail(ctx, f, queries, filtered, *args, **kwargs):
        return SearchOut(intent=f.intent, signals={}, queries=list(queries), assoc=[],
                         candidates=[], best_index=-1, confidence="low")

    h = await _run(bothub_client, _DESC, _EXTRACT, rank_tail=fake_rank_tail,
                   bothub=SimpleNamespace(sonar_enabled=False), stub_chat=False)
    assert kept_ordinary(h)


async def test_missing_sound_descriptor_words_do_not_break_the_search(
        bothub_client, monkeypatch):
    """A missing _SOUND_DESCRIPTOR_WORDS does not break the search.

    The rescue module falls back to an empty set. The constant belongs to another
    module and can be renamed; its use inside llm_search is replaced here, so only
    the dependency of the rescue module is checked.
    """
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    monkeypatch.setattr(llm_search, "_is_sound_descriptor", lambda track: False)
    monkeypatch.setattr(typo_rescue, "_SOUND_WORDS", None)
    h = await _run(bothub_client, _DESC, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert typo_rescue._SOUND_WORDS is None            # a miss is not cached


def test_sound_words_are_cached_after_the_first_success(monkeypatch):
    """Sound descriptor words are cached after the first successful read.

    While the name is missing the set is empty and the cache stays unfilled. Once
    the name appears it is read and stays cached, even if the name is removed again.
    """
    monkeypatch.setattr(typo_rescue, "_SOUND_WORDS", None)
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    assert typo_rescue._sound_words() == frozenset()
    assert typo_rescue._SOUND_WORDS is None
    monkeypatch.setattr(llm_search, "_SOUND_DESCRIPTOR_WORDS", frozenset({"blues"}),
                        raising=False)
    assert typo_rescue._sound_words() == frozenset({"blues"})
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    assert typo_rescue._sound_words() == frozenset({"blues"})


_RESTART_DESC = (_DESC + "\nНе то: " + _AUDIO_TITLE + "; " + _SHOW_TITLE)
_REFINE_DESC = ("ORIGINAL_QUERY: " + _DESC + "\n\nREFINEMENT: вообще другое\n\n"
                "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте "
                "приоритет за REFINEMENT)")


@pytest.mark.parametrize("desc", [_RESTART_DESC, _REFINE_DESC])
async def test_repeat_envelope_builds_no_plan(bothub_client, desc):
    """Repeat envelopes build no plan: the phrase as typed is different there.

    The «Не то: ...» (RU: "Not it: ...") envelope is sent by the bot, the
    "ORIGINAL_QUERY: ..." form is built on refinement. No probe runs.
    """
    assert rescue_plan(desc, _EXTRACT["reference"], _RESOLVED) is None
    h = await _run(bothub_client, desc, _EXTRACT)
    assert kept_ordinary(h)


# ══════ pure function ══════

_REF = {"artist": "Musical Otange", "track": None}
_UNKNOWN = ({"artist": "unknown band", "track": None},
            {"artist": "unknown band", "track": "", "source": "llm", "neighbors": []})


@pytest.mark.parametrize("description, reference, resolved, want", [
    # recorded case
    ("Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # Russian request wording: request words are cut off
    ("похожее на Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # words as typed by the user
    ("Musical otange West  Coast   Love!", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "West Coast Love!"}),
    # a generic word stays in the tail next to two content words
    ("вроде Musical otange west coast love song", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love", "song"],
      "phrase": "west coast love song"}),
    # request connectives are cut off, the title is intact
    ("что-то вроде Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # the artist was confirmed by a channel
    ("Musical otange west coast love", _REF,
     dict(_RESOLVED, source="ytdlp-channel"), None),
    # the artist has neighbors
    ("Musical otange west coast love", _REF,
     dict(_RESOLVED, neighbors=["Ty Dolla $ign"]), None),
    # the reference has a track
    ("Musical otange west coast love", dict(_REF, track="West Coast Love"),
     dict(_RESOLVED, track="West Coast Love"), None),
    # short tail: one content word
    ("похожее на Musical otange love", _REF, _RESOLVED, None),
    # tail of generic words only
    ("similar to unknown band sad songs", *_UNKNOWN, None),
    # nothing follows the artist
    ("like Musical otange", _REF, _RESOLVED, None),
    # a comparative and a connective: fewer than two content words
    ("похожее на Musical otange но бодрее", _REF, _RESOLVED, None),
    ("similar to Musical otange new album", _REF, _RESOLVED, None),
    # genre words from _SOUND_DESCRIPTOR_WORDS are generic
    ("похожее на Musical otange jazz funk", _REF, _RESOLVED, None),
])
def test_rescue_plan_table(description, reference, resolved, want):
    assert rescue_plan(description, reference, resolved) == want


def _typed(artist, description):
    """Plan for a "<artist> <title>" request with a misspelled artist name.

    The reference is artist-only and has no neighbors.
    """
    reference = {"artist": artist, "track": None}
    resolved = {"artist": artist, "track": "", "source": "llm", "neighbors": []}
    return rescue_plan(description, reference, resolved)


@pytest.mark.parametrize("artist, description, want", [
    # two-word title, one generic word
    ("Tracey Chapmen", "похожее на Tracey Chapmen fast car",
     {"typed_artist": "Tracey Chapmen", "tail": ["fast", "car"], "phrase": "fast car"}),
    # the article "the" counts as a title word
    ("Ace of Base", "похожее на Ace of Base the sign",
     {"typed_artist": "Ace of Base", "tail": ["the", "sign"], "phrase": "the sign"}),
    ("Simon and Garfunkel", "похожее на Simon and Garfunkel the sound of silence",
     {"typed_artist": "Simon and Garfunkel", "tail": ["the", "silence"],
      "phrase": "the silence"}),
    ("Bruce Springstin", "похожее на Bruce Springstin dancing in the dark",
     {"typed_artist": "Bruce Springstin", "tail": ["dancing", "the", "dark"],
      "phrase": "dancing the dark"}),      # the preposition "in" is dropped from the phrase
    # "the" plus one generic word do not make a content title
    ("Glenn Miller", "похожее на Glenn Miller in the mood", None),
    ("Grieg", "похожее на Grieg morning mood",
     {"typed_artist": "Grieg", "tail": ["morning", "mood"], "phrase": "morning mood"}),
])
def test_tail_rule_counts_the_and_allows_one_generic_word(artist, description, want):
    """Tail rule: "the" is a title word; a two-word title may hold one generic word."""
    assert _typed(artist, description) == want


def test_rescue_plan_tolerates_odd_inputs():
    assert rescue_plan(_DESC, _REF, None) is None                    # no resolve
    assert rescue_plan(_DESC, _REF, {}) is None                      # no source
    assert rescue_plan(None, _REF, _RESOLVED) is None                # no description
    assert rescue_plan(_DESC, _REF, dict(_RESOLVED, artist="  ")) is None
    assert rescue_plan(_DESC, _REF, dict(_RESOLVED, artist=None)) is None
    # a non-string in the track field: not an artist-without-song case
    assert rescue_plan(_DESC, {"artist": "Musical Otange", "track": ["x"]},
                       _RESOLVED) is None


# Typical request wordings for a "similar to X" ask.
# The artist has no neighbors, so the probe condition holds and the words alone decide.
_PHRASES = [
    "похожее на {X}", "похожие на {X} треки", "как {X}", "в духе {X}", "в стиле {X}",
    "похожее на {X} но бодрее", "похожее на {X} но спокойнее", "как {X} только тяжелее",
    "похожее на {X} но быстрее", "вроде {X} но веселее", "похожее на {X} только грустнее",
    "похожее на {X} но женский вокал", "как {X} но на русском", "похожее на {X} для тренировки",
    "как {X} для бега", "похожая на {X} для вечера", "в духе {X} для работы",
    "похожее на {X} новый альбом", "похожее на {X} первый альбом", "как {X} старые песни",
    "похожее на {X} что-нибудь новое", "ещё как {X}", "похожее на {X} и что-то ещё",
    "похожее на {X} но менее поп", "похожее на {X} но более экспериментальное",
    "похожее на {X} грустные песни", "похожее на {X} спокойная музыка",
    "как {X} лоу-фай", "похожее на {X} инди рок", "похожее на {X} хип-хоп",
    "похожее на {X} саундтрек", "как {X} но современнее",
    "similar to {X}", "songs like {X}", "music like {X}", "like {X} but heavier",
    "like {X} but darker", "similar to {X} but faster", "something like {X} but calmer",
    "like {X} with female vocals", "music like {X} for running", "like {X} for the gym",
    "like {X} but in spanish", "similar to {X} new album", "like {X} first album",
    "anything like {X}", "something in the vein of {X}", "like {X} lofi hip hop",
    "similar to {X} synthwave", "like {X} 80s style", "like {X} old stuff",
    "similar to {X} but more experimental", "like {X} sad songs",
    "like {X} west coast", "like {X} night drive",
]


def test_ordinary_phrasings_stay_quiet():
    """Typical request wordings: a plan is built for 7 of the 55 phrases only.

    The recorded case still gets its plan.
    """
    artist = "Zqx Band"
    resolved = dict(_RESOLVED, artist=artist)
    fired = [t for t in _PHRASES
             if rescue_plan(t.format(X=artist), {"artist": artist, "track": None}, resolved)]
    assert len(_PHRASES) == 55
    assert sorted(t.format(X="X") for t in fired) == sorted([
        "like X lofi hip hop", "like X west coast", "like X night drive",
        "как X лоу-фай", "music like X for running", "like X for the gym",
        "like X old stuff"])
    assert _PLAN["tail"] == ["west", "coast", "love"]


def _dice_tracks():
    """Real track titles from the dice pool (web/dice_pool.py, read only).

    Unique (artist, track) pairs.
    """
    # The test always runs where web/dice_pool.py is present; it is skipped only where
    # the module is absent.
    dice_pool = pytest.importorskip("web.dice_pool",
                                   reason="нет web/dice_pool.py (публичное зеркало)")
    return sorted({(str(t["artist"]), str(t["track"]))
                   for pool in dice_pool.DICE_TRACKS.values() for t in pool
                   if isinstance(t, dict) and t.get("artist") and t.get("track")})


def test_real_titles_stay_rescuable():
    """At most three real multi-word titles may be lost by the tail rule.

    One-word titles are out of contract and not counted.
    """
    tracks = _dice_tracks()
    multi = [(a, t) for a, t in tracks if len(_ref_key(t).split()) >= 2]
    lost = [(a, t) for a, t in multi if _typed(a, f"похожее на {a} {t}") is None]
    assert len(multi) > 200, len(multi)
    assert len(lost) <= 3, lost
