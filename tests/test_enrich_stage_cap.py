"""Общий потолок времени на проверку кандидатов (_ENRICH_STAGE_TIMEOUT в
services/search.py, волна 35).

Проверяет поведение, добавленное потолком:
  - один медленный кандидат не держит стадию дольше потолка;
  - кандидат, срезанный посередине, сохраняет уже собранное;
  - ошибка одного кандидата не роняет стадию;
  - срабатывание потолка попадает в журнал (только счётчики, без id).
"""
import asyncio
import logging
import time
from unittest.mock import patch

import pytest

from services.search import enrich_candidates


def _cand(vid: str) -> dict:
    return {"video_id": vid, "title": f"Track {vid}", "channel": "Artist - Topic",
            "duration": 200, "views": 1000, "source": "youtube",
            "url": f"https://www.youtube.com/watch?v={vid}"}


def _set_cap(monkeypatch, seconds: float) -> None:
    from services import search as S
    monkeypatch.setattr(S, "_ENRICH_STAGE_TIMEOUT", seconds, raising=False)


class _SlowLastFm:
    """metadata_svc stand-in: the track lookup hangs longer than the cap."""
    _lastfm_key = "test-key"

    async def _lastfm_getinfo(self, artist, track):
        await asyncio.sleep(1.0)
        return {"artist": artist, "track": track, "genre": "rock"}

    async def _artist_toptags(self, artist):
        return "rock"


@pytest.mark.asyncio
async def test_enrich_stage_cap_slow_candidate_does_not_hold_stage(monkeypatch):
    """One hung extract_info: the stage returns at the cap, the other candidates
    are enriched, the slow one goes on without metadata, the order is kept."""
    _set_cap(monkeypatch, 0.2)
    candidates = [_cand(f"id{i}") for i in range(3)]

    def _fake(url: str):
        if url.endswith("id1"):
            time.sleep(1.0)          # longer than the cap
        return {"artist": "Artist Name", "track": "Track"}

    with patch("services.search._extract_info_no_dl", side_effect=_fake):
        t0 = time.perf_counter()
        result = await enrich_candidates(candidates, metadata_svc=None, top_n=3)
        took = time.perf_counter() - t0

    assert took < 0.8, f"stage waited for the slow candidate: {took:.2f}s"
    assert [c["video_id"] for c in result] == ["id0", "id1", "id2"]
    assert result[0]["canonical_artist"] == "Artist Name"
    assert "canonical_artist" not in result[1]      # cut off by the cap
    assert result[2]["canonical_artist"] == "Artist Name"


@pytest.mark.asyncio
async def test_enrich_stage_cap_keeps_partial_metadata(monkeypatch):
    """yt-dlp answered, Last.fm hangs: at the cap the candidate keeps the
    yt-dlp fields (canonical_artist, categories) and lacks the Last.fm genre."""
    _set_cap(monkeypatch, 0.2)
    info = {"artist": "Artist Name", "track": "Track", "categories": ["Music"]}
    with patch("services.search._extract_info_no_dl", return_value=info):
        result = await enrich_candidates([_cand("id0")], metadata_svc=_SlowLastFm(), top_n=1)
    assert result[0]["canonical_artist"] == "Artist Name"
    assert result[0]["categories"] == ["Music"]
    assert "canonical_genre" not in result[0]


@pytest.mark.asyncio
async def test_enrich_one_candidate_error_does_not_break_stage():
    """A malformed candidate (no url, no video_id) must not fail the whole
    enrichment: the rest is enriched, the broken one is returned as is."""
    broken = {"title": "No id", "channel": "Artist"}
    with patch("services.search._extract_info_no_dl",
               return_value={"artist": "Artist Name", "track": "Track"}):
        result = await enrich_candidates([broken, _cand("id1")], metadata_svc=None, top_n=2)
    assert len(result) == 2
    assert result[0] == broken
    assert result[1]["canonical_artist"] == "Artist Name"


@pytest.mark.asyncio
async def test_enrich_stage_cap_is_logged(monkeypatch, caplog):
    """The cap hit is visible in the log as a WARNING with counts only."""
    _set_cap(monkeypatch, 0.1)
    with caplog.at_level(logging.WARNING, logger="services.search"):
        with patch("services.search._extract_info_no_dl",
                   side_effect=lambda url: time.sleep(1.0)):
            result = await enrich_candidates([_cand("id0"), _cand("id1")],
                                             metadata_svc=None, top_n=2)
    assert len(result) == 2
    assert "enrich stage cap: 2 of 2 candidate(s) not enriched" in caplog.text
    assert "id0" not in caplog.text


class _HangingLastFm:
    """Last.fm stand-in that never answers; remembers whether it was cancelled."""
    _lastfm_key = "test-key"

    def __init__(self):
        self.cancelled = 0

    async def _lastfm_getinfo(self, artist, track):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    async def _artist_toptags(self, artist):
        return ""


@pytest.mark.asyncio
async def test_enrich_stage_outer_cancel_stops_children():
    """Cancelling the search itself (client left the stream) stops the
    per-candidate tasks too: same contract asyncio.gather gave before."""
    from unittest.mock import patch
    meta = _HangingLastFm()
    with patch("services.search._extract_info_no_dl", return_value={"artist": "A", "track": "T"}):
        outer = asyncio.ensure_future(enrich_candidates([_cand("id0")], metadata_svc=meta, top_n=1))
        await asyncio.sleep(0.05)          # the candidate reached the Last.fm await
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        await asyncio.sleep(0.05)
    assert meta.cancelled == 1
