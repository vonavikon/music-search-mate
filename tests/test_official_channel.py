"""An official upload against a fan upload. Enrichment repeats the channel in
canonical_artist for fan uploads, which must not let the official-first
guard count the fan copy as official. With a known performer of the request
a channel that names somebody else is official only with the title credit;
in the official preference guard a canonical that merely repeats the
channel yields to the title credit. The pools reproduce recorded search
results; no network is needed.
"""
import logging
from types import SimpleNamespace as C

import pytest

import agent_official_cases as K

from services.llm_search import _is_official_for, _performer_key

pytestmark = pytest.mark.usefixtures("no_ytdlp_network")


@pytest.mark.asyncio
async def test_fan_upload_sinks_below_the_official_channel(bothub_client, caplog):
    """this_track: the Jellyfish Records channel with «Official Music Video»
    in the title is not an official upload of the Pink Floyd record."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await K.run_search(bothub_client, K._SHINE_ON["description"],
                                 K._SHINE_ON["extract"], K._SHINE_ON_POOL,
                                 K._SHINE_ON_RANK)
    assert K.picked(out)[0] != "cWGE9Gi0bB0"
    assert "official-first guard: demoted 1 fan cop" in caplog.text
    assert K.picked(out)[1] in ("Pink Floyd", "Pink Floyd - Topic")
    scores = {c.video_id: c.score for c in out.candidates}
    # the fan upload sinks under the BEST official upload (0.9 - 0.05), not
    # under all of them: the studio Topic upload at 0.8 stays below it
    assert scores["cWGE9Gi0bB0"] == 0.85
    assert scores["cWGE9Gi0bB0"] < max(scores["4oK1Jco6JFM"], scores["R0sw2CgysWY"])


@pytest.mark.asyncio
async def test_similar_groups_an_enriched_fan_copy_with_the_official_record(bothub_client,
                                                                             caplog):
    """similar: an enriched fan upload (canonical_artist repeats the channel)
    is grouped with the official record of the performer, so the preference
    guard fires at a gap of 0.10 or less: at 0.90 against 0.95 the official
    record wins. At a 0.15 gap the order stands: the guard stays a tie
    protection, the decision belongs to the ranker."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out = await K.run_search(bothub_client, K._HEART["description"],
                                 K._HEART["extract"], K._HEART_POOL,
                                 K._HEART_RANK)
    assert K.picked(out)[0] == "XYKUeZQbMF0"
    assert "official preference (similar)" not in caplog.text
    close = K.ranked([("XYKUeZQbMF0", 0.95), ("8kooIgKESYE", 0.85),
                      ("UDVtMYqUAyw", 0.8), ("H6EceDF5ltc", 0.75),
                      ("off00000002", 0.9)])
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out2 = await K.run_search(bothub_client, K._HEART["description"],
                                  K._HEART["extract"], K._HEART_POOL, close)
    assert K.picked(out2)[0] == "off00000002"
    assert "official preference (similar): 1 candidate(s) clamped" in caplog.text


def test_performer_key_of_an_enriched_fan_upload():
    """A canonical_artist that merely repeats the channel does not hide the
    performer from the title credit; a real canonical keeps its priority."""
    fan = C(title="Two Steps From Hell - Heart of Courage (Extended Version)",
            channel="afrosmaximus", canonical_artist="afrosmaximus")
    assert _performer_key(fan) == "twostepsfromhell"
    real = C(title="Sonny Hayes - Lose My Mind", channel="F4STR",
             canonical_artist="Don Toliver")
    assert _performer_key(real) == "dontoliver"


@pytest.mark.parametrize("channel,title,wanted", [
    # a co-author's channel stays an official upload of the record
    ("Sia", "David Guetta feat. Sia - Titanium (Official Video)", "davidguetta"),
    # «Artist Official» and «ArtistMusic» read as the performer's channel
    ("Kodaline Official", "Kodaline - All I Want", "kodaline"),
    ("jackjohnsonmusic", "Jack Johnson - Upside Down", "jackjohnson"),
    # the performer's Topic and VEVO
    ("Kodaline - Topic", "All I Want", "kodaline"),
    ("KodalineVEVO", "Kodaline - All I Want", "kodaline"),
])
def test_official_channels_stay_official(channel, title, wanted):
    assert _is_official_for(C(channel=channel, title=title, canonical_artist=channel),
                            wanted) is True


@pytest.mark.parametrize("channel,title,canon", [
    ("Runawayz14", "Kodaline - All I Want [13 Reasons Why]", "Runawayz14"),
    ("Jellyfish Records", "Pink Floyd - Shine On You Crazy Diamond [Official Music Video]",
     "Jellyfish Records"),
    ("Release - Topic", "Emotional Oranges", "Release"),
    ("SomeFanChannel", "All I Want", "SomeFanChannel"),
])
def test_fan_channels_are_not_official_for_the_wanted_performer(channel, title, canon):
    assert _is_official_for(C(channel=channel, title=title, canonical_artist=canon),
                            "kodaline") is False


def test_fan_channel_without_a_wanted_performer_keeps_the_old_verdict():
    """Without a performer of the request the guard decides on the group alone."""
    cand = C(channel="Runawayz14", title="Kodaline - All I Want [13 Reasons Why]",
             canonical_artist="Runawayz14")
    assert _is_official_for(cand, "") is True
