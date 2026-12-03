"""Offline run of the whole engine on pools restored from traces, and the
pools themselves: a helper for the tests of the official upload against
the fan upload.

One helper: search_candidates with LLM#1/LLM#2 stubbed (the rank answers
are taken from the traces), the YouTube search and the enrichment stubbed
(yt-dlp extract_info without the network). Returns SearchOut after all
choke-point guards. No network is needed.
"""
import time
from unittest.mock import patch


def entry(vid, title, channel, duration, views, **extra):
    d = {"video_id": vid, "title": title, "channel": channel,
         "duration": duration, "views": views}
    d.update(extra)
    return d


def ranked(scores):
    """The LLM#2 answer of the same shape as in the traces: a list of (vid, score)."""
    return {
        "ranked": [{"video_id": v, "score": s, "rationale": "trace"} for v, s in scores],
        "best_index": 0,
        "confidence": "high",
        "verdict": "Подпись к выбранному треку.",
        "need_clarify": False,
        "clarify_question": "",
    }


async def run_search(bothub_client, description, extract, entries, rank,
                     enrich_artist_from_channel=True, calls=None):
    """The whole engine: extract -> route -> pipeline -> guards. The enrichment
    of the top-5 returns artist=<channel> (the channel is the artist in 425 of
    the 454 enriched rows of a prod export), track=<title>, when
    enrich_artist_from_channel is set. calls: the list where the names of the
    LLM calls go (llm-extract, llm-rank)."""
    calls_ = []

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        calls_.append(gen_name)
        if gen_name == "llm-extract":
            return extract
        if gen_name == "llm-rank":
            return rank
        raise AssertionError(f"unexpected LLM call: {gen_name}")

    def fake_extract_info(url):
        vid = url.rsplit("v=", 1)[-1]
        c = next((x for x in entries if x["video_id"] == vid), None)
        if c is None:
            return None
        info = {"track": c["title"], "title": c["title"]}
        if enrich_artist_from_channel:
            info["artist"] = c["channel"].removesuffix(" - Topic").strip()
        return info

    bothub_client._sonar_model = ""          # no fact search: the deterministic layer only
    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        with patch("services.llm_search.search_metadata") as mock_yt:
            async def cap(queries, per_query=20, on_progress=None):
                return list(entries)
            mock_yt.side_effect = cap
            with patch("services.search._extract_info_no_dl", side_effect=fake_extract_info):
                from services.llm_search import search_candidates
                out = await search_candidates(description, bothub_client)
    if calls is not None:
        calls.extend(calls_)
    return out


def picked(out):
    c = out.candidates[out.best_index]
    return c.video_id, c.channel, c.title


def order(out):
    return [(c.video_id, round(c.score, 3)) for c in out.candidates[:5]]


# ---------- cases from the traces ----------
def _this_track(artist, track, queries, description, **signals):
    return dict(description=description, extract={
        "intro": "", "intent": "this_track",
        "signals": dict({"language": "english"}, **signals),
        "target": {"artist": artist, "track": track},
        "reference": {}, "association_candidates": [], "queries": queries,
    })


# --- case 2: «Shine On You Crazy Diamond», site (this_track) ---
# Visible in the input: Jellyfish Records 1.0, David Gilmour 0.5, PULSE 0.9.
# Behind the cut (by the model's rationales): R0sw2CgysWY 0.8 «official label,
# studio audio», 7Tc6RM7ZkWQ 0.7 «remastered live, Pink Floyd».
_SHINE_ON = _this_track(
    "Pink Floyd", "Shine", ["pink floyd dhine", "Pink Floyd Shine On You Crazy Diamond"],
    "pink floyd dhine", genre="progressive rock")
_SHINE_ON_POOL = [
    entry("cWGE9Gi0bB0", "Pink Floyd - Shine On You Crazy Diamond [Official Music Video]",
          "Jellyfish Records", 803, 60_000_000),
    entry("5uiVpxDuAhc", "David Gilmour - Shine On You Crazy Diamond feat. Crosby & Nash "
          "(Remember That Night)", "David Gilmour", 672, 32_774_550),
    entry("4oK1Jco6JFM", "Pink Floyd - Shine On You Crazy Diamond (Parts 1-5 & 7) "
          "[PULSE Restored & Re-Edited]", "Pink Floyd", 805, 20_789_995),
    # hypothesis: an official studio upload (the artist's channel / Topic)
    entry("R0sw2CgysWY", "Pink Floyd - Shine On You Crazy Diamond", "Pink Floyd - Topic",
          804, 5_000_000),
    entry("7Tc6RM7ZkWQ", "Pink Floyd - Shine On You Crazy Diamond (Live at Wembley 1974)",
          "Pink Floyd", 750, 3_000_000),
    entry("7H9rCRuZ3K4", "Pink Floyd - Shine On You Crazy Diamond (vinyl rip)", "VinylHeaven",
          806, 900_000),
]
_SHINE_ON_RANK = ranked([
    ("cWGE9Gi0bB0", 1.0), ("4oK1Jco6JFM", 0.9), ("R0sw2CgysWY", 0.8), ("7Tc6RM7ZkWQ", 0.7),
    ("7H9rCRuZ3K4", 0.6), ("5uiVpxDuAhc", 0.5)])



_HEART = dict(
    description="similar to Klaus Badelt Pirates of the Caribbean - Soundtr 02 - The Medallion Calls",
    extract={
        "intro": "", "intent": "similar",
        "signals": {"language": "english", "era": "2000s", "vocal": "instrumental",
                    "genre": "soundtrack", "mood": "epic"},
        "sonic": {"tempo": "medium", "dynamics": "crescendo"},
        "target": {},
        "reference": {"artist": "Klaus Badelt", "track": "The Medallion Calls"},
        "association_candidates": [], "queries": ["Two Steps From Hell Heart of Courage"],
    })
_HEART_POOL = [
    entry("UDVtMYqUAyw", "Interstellar Main Theme - Extra Extended - Soundtrack by  Hans Zimmer",
          "Cinémavore", 776, 40_000_000),
    entry("XYKUeZQbMF0", "Two Steps From Hell - Heart of Courage (Extended Version)",
          "afrosmaximus", 493, 35_000_000),
    entry("8kooIgKESYE", "Hans Zimmer - Interstellar theme song video", "Kacsó Péter", 523, 45_975_639),
    entry("H6EceDF5ltc", "TWO STEPS FROM HELL - VICTORY (WWII Cinematic)", "Jim_Kirk1", 350, 22_000_000),
    # hypothesis: an official upload on the artist's channel
    entry("off00000002", "Two Steps From Hell - Heart of Courage", "Two Steps From Hell", 352, 60_000_000),
]
_HEART_RANK = ranked([
    ("XYKUeZQbMF0", 0.95), ("8kooIgKESYE", 0.85), ("UDVtMYqUAyw", 0.8), ("H6EceDF5ltc", 0.75),
    ("off00000002", 0.8)])


