"""One word that is both an artist and a song (2026-11-27, «valentino»).

Prod, 26.11: the query «valentino». LLM#1 answered intent this_track with
target {artist: Valentino, track: null}, which is the «songs of this artist
only» mode: the ranker was told «Исполнитель-запрос: Valentino (все
кандидаты должны быть его песнями...)», scored «24kGoldn - Valentino
(Official Music Video)» (53M views, the first YouTube candidate) 0.0 with
the rationale «другой исполнитель» and picked the Serbian song «Valentino -
Savršena». The visitor then typed «valentino rap song»: he wanted the song.
Owner decision (variant A): with such a word the ranker is not ordered «his
songs only» and chooses from both.

The live acceptance of 27.11 (real YouTube and model) and the independent
reviews added the rules below, all pinned here:
  - the word itself is ALWAYS searched: LLM#1 does not always put the bare
    word into its queries (two of five runs), and the song then stayed out
    of the pool;
  - the ambiguous mode is only for an artist who is NOT world-famous
    (Last.fm listeners under _AMBIGUOUS_FAME_LISTENERS): «rush», «kiss»,
    «genesis», «ghost», «poison» are bands a person means, a foreign song
    with such a title just sits high in the pool by views;
  - a bare title that cleans to the word («Valentino» on «24kGoldn -
    Topic») is a foreign song too (review finding Н3), the artist's own
    bare upload is not, and neither is an upload by a shelf or a label
    («7clouds», «Top Hits Collection», «HI FI Centar Official», О3);
  - signals that are not a dict never break the search (review finding Н6);
  - the helper reads the ten candidates the ranker sees (_RANK_INPUT_N),
    not three: in the live diagnosis YouTube answered the bare word with a
    Latin pool and the song 24kGoldn stood ninth;
  - О1: a namesake song inside the scope of a WELL-KNOWN band is flagged
    [чужой?] and sunk by the scope guarantee. A dashed title names its
    performer: when the credit is not the scope artist («Ayra Starr - Rush»
    under «Rush»), _scope_match answers False now. The side effect is
    pinned too: a reversed fan upload of the band's own song on a foreign
    channel has the same shape and is not a match either;
  - О2: a temporary Last.fm failure (any non-200 but 404) is not cached
    for the day; a real miss (404, an error in the body) is, as before.

Contract under test:
  - _same_named_song (llm_search): a one-word query that IS the scope
    artist, and one of the first _RANK_INPUT_N filtered candidates is the
    word titled by ANOTHER performer, through an «Artist - Track» credit
    or a bare title on another performer's channel;
  - ThisTrackPipeline.run: the word goes first in the queries (O4: it takes
    a guaranteed slot of search_metadata's window of three, LLM#1's third
    query gives way); the helper's dict removes scope_artist from signals,
    adds signals["ambiguous_word"], logs ONE decision line and tags the
    trace «ambiguous-word» when the fame gate lets it through (О5: zero
    listeners mean «not known»); SearchOut.scope_artist is still reported;
  - _format_for_rank: the dict replaces the «Исполнитель-запрос:» line with
    _AMBIGUOUS_NOTE, no candidate is flagged [чужой?], the key never
    reaches the Сигналы join; without the key the message is the old one,
    and the namesake songs of another artist carry [чужой?];
  - search_candidates: the artist-scope pool guarantee is skipped in the
    ambiguous mode, the model's choice is final; in the scope of a
    well-known band it drops or sinks the namesake song.

Offline: the suite-wide autouse fixture _no_network (tests/conftest.py)
blocks every connect, datagram and name resolution of the AF_INET and
AF_INET6 families and fails a test whose attempt was swallowed; both LLM
answers, Last.fm and the YouTube pool are mocks; the enrich step stops at
the yt-dlp entry point (the shared no_ytdlp_network, the pytestmark below).
The pool and both answers are the recorded prod data;
answers A and B were recorded on the pool of the 27.11 local run, so some
of their ids match no candidate of the prod pool (ignored) and the prod
candidates they do not name score 0. Mocking follows
tests/test_artist_scope.py and tests/test_rank_id_repair.py.
"""
import logging
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from services import fuzzy
from services.llm_search import (
    _AMBIGUOUS_NOTE,
    _artist_credit,
    _format_for_rank,
    _MAX_QUERIES,
    _RANK_INPUT_N,
    _ref_key,
    _same_named_song,
    _scope_match,
    Candidate,
    SearchOut,
    search_candidates,
)
from services.pipelines.this_track import _AMBIGUOUS_FAME_LISTENERS
from services.tracing import SearchTrace

# Enrich step offline: the shared conftest fixture no_ytdlp_network replaces
# the yt-dlp entry point (extract_info -> None); _extract_info_no_dl itself
# stays real.
pytestmark = pytest.mark.usefixtures("no_ytdlp_network")

_SONG = "24kGoldn - Valentino"          # песня, которую хотел человек
_SONG_ID = "trU-S53fK04"                # 24kGoldn - Valentino
_OLLY_ID = "P321QQV-jmw"                # Olly Alexander, MNEK - Valentino
_SAVRSENA_ID = "cDBNeakypWg"            # Valentino - Savršena
_BARE_ID = "zzBARE0001"                 # голый «Valentino» на «24kGoldn - Topic»

# Строка ровно в том виде, в каком её задал ведущий по итогам живой приёмки
# 27.11. Текст менять нельзя, тире внутри оставлено. Константа движка с
# именами прода должна давать её байт в байт.
_THE_NOTE = (
    "Одно слово в запросе — и имя исполнителя Valentino, и название песни другого "
    "исполнителя (24kGoldn - Valentino). Человек набрал только это слово. Реально два "
    "прочтения: песня с таким названием и песни исполнителя, которого зовут именно "
    "Valentino. Кандидаты, у которых это слово лишь часть имени исполнителя, и всё прочее "
    "не подходят: ставь им 0. Между двумя прочтениями выбирай по известности и просмотрам, "
    "не обнуляй песню только за другого исполнителя.")

# Замеры слушателей Last.fm 27.11. False: не всемирно известный, для него
# неоднозначный режим открывается; True: известный, остаётся прежнее
# поведение. Те же числа лежат в комментарии у _AMBIGUOUS_FAME_LISTENERS.
_MEASURED = {
    "Valentino": (110_642, False),
    "Leningrad": (97_567, False),
    "Valentino Khan": (251_028, False),
    "Rush": (1_886_297, True),
    "Genesis": (2_119_568, True),
    "Kiss": (3_366_182, True),
    "Ghost": (1_744_446, True),
    "Poison": (1_250_957, True),
    "Future": (3_406_631, True),
    "24kGoldn": (1_279_567, True),
}
_VALENTINO_LISTENERS = _MEASURED["Valentino"][0]

# Пул в том виде, в каком его видела модель ранжирования на проде 26.11
# (трейс 5cc040eba6ad4d388890b778900d0349, песня стояла на месте 0). Порядок
# уже как после фильтра: без шума, по просмотрам.
_PROD_ORDER = [
    {"video_id": _SONG_ID, "title": "24kGoldn - Valentino (Official Music Video)",
     "channel": "24kGoldn", "duration": 166, "views": 53443716, "is_noise": False},
    {"video_id": _SAVRSENA_ID, "title": "Valentino - Savršena",
     "channel": "Valentino", "duration": 175, "views": 42380739, "is_noise": False},
    {"video_id": "xZ9FUQmfUmE", "title": "Valentino -   Samo Sklopi Okice (Official Video)",
     "channel": "HI FI Centar Official", "duration": 178, "views": 19155992,
     "is_noise": False},
    {"video_id": "4Tz4Yky9MRA", "title": "Ničim izazvan - O tebi",
     "channel": "Nicim Izazvan", "duration": 234, "views": 13168158, "is_noise": False},
    {"video_id": "f4XXbHmccqQ", "title": "SAJFER - O TEBI feat. FILIP MITROVIC",
     "channel": "KODEKS", "duration": 132, "views": 12020424, "is_noise": False},
    {"video_id": _OLLY_ID, "title": "Olly Alexander, MNEK - Valentino (Official Video)",
     "channel": "Olly Alexander", "duration": 200, "views": 11051226, "is_noise": False},
    {"video_id": "Fcq0HU6As_c", "title": "Valentino - Ferrari feat. Gliga",
     "channel": "Valentino", "duration": 200, "views": 4200492, "is_noise": False},
    {"video_id": "quKlgMKST64",
     "title": "FILIP MITROVIC - NE PRICAM NIKOM O TEBI (OFFICIAL VIDEO)",
     "channel": "Filip Mitrovic", "duration": 210, "views": 2783151, "is_noise": False},
    {"video_id": "VVlTQkWAOIU", "title": "Djani - Pesma o tebi (Official Video || 2025)",
     "channel": "Radiša Trajković - Đani", "duration": 215, "views": 1548605,
     "is_noise": False},
    {"video_id": "kgvdiWd3bck", "title": "Valentino - Ponekad",
     "channel": "Valentino", "duration": 190, "views": 900000, "is_noise": False},
]

# четыре песни без слова Valentino в названии и не с канала Valentino
_FOREIGN_IDS = ("4Tz4Yky9MRA", "f4XXbHmccqQ", "quKlgMKST64", "VVlTQkWAOIU")
# четыре песни самого Valentino, в порядке пула
_ARTIST_IDS = (_SAVRSENA_ID, "xZ9FUQmfUmE", "Fcq0HU6As_c", "kgvdiWd3bck")


def _entry(title, vid="zz000000001", channel="Some Channel", is_noise=False,
           views=10):
    """One candidate in the shape the filter leaves behind."""
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": 170, "views": views, "is_noise": is_noise}


def _bare(channel, title="Valentino", vid=_BARE_ID, views=90_000_000):
    """A bare upload of YouTube Music: the title is the word alone."""
    return _entry(title, vid=vid, channel=channel, views=views)


@pytest.fixture(autouse=True)
def _engine_logs(caplog):
    """The engine's INFO lines are what the tests read."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    return caplog


# ════ помощники ════

def _pool(song_at=None, without=()):
    """A fresh copy of the prod pool. song_at=k lifts k other candidates
    above the song by views, so the filter puts the song at index k (it
    sorts non-noise candidates by views); without drops candidates by id."""
    pool = [dict(c) for c in _PROD_ORDER if c["video_id"] not in without]
    if song_at is not None:
        others = [c for c in pool if c["video_id"] != _SONG_ID]
        for c in others[:song_at]:
            c["views"] = 10 ** 9
    return pool


def _extract(artist="Valentino", track=None, queries=None, signals=None):
    """LLM#1 as on prod for «valentino»: intent this_track and an artist-only
    target. Intent and target are from the prod trace; intro, signals and
    queries are a plain reconstruction. A fresh dict every time: the search
    writes into the extract (extract["signals"])."""
    return {
        "intro": "Ищу: Valentino.",
        "intent": "this_track",
        "signals": signals if signals is not None else {
            "language": "en", "era": None, "vocal": None, "genre": None, "mood": None},
        "target": {"artist": artist, "track": track},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": list(queries if queries is not None else
                        ["Valentino", "Valentino songs"]),
    }


def _rank(ranked, best_index=0, verdict=""):
    """LLM#2 rank over explicit (video_id, score, rationale) triples."""
    return {
        "ranked": [{"video_id": vid, "score": score, "rationale": why}
                   for vid, score, why in ranked],
        "best_index": best_index,
        "confidence": "high",
        "verdict": verdict,
        "need_clarify": False,
        "clarify_question": "",
    }


# Ответ Б, первая редация строки, настоящая модель: победила песня.
_ANSWER_B = [
    (_SONG_ID, 1.0, "точное совпадение названия, высокая известность"),
    (_OLLY_ID, 0.9, "точное совпадение названия"),
    (_SAVRSENA_ID, 0.8, "исполнитель Valentino, высокая известность"),
    ("xZ9FUQmfUmE", 0.7, "исполнитель Valentino"),
    ("Fcq0HU6As_c", 0.6, "исполнитель Valentino"),
    ("yfQCSnvRuz0", 0.0, "не релевантно"),
    ("bDZDSG8o4c4", 0.0, "не релевантно"),
    ("0N0wDiW9LmU", 0.0, "не релевантно"),
    ("RJVbu8q_c24", 0.0, "не релевантно"),
    ("rL4a7aC-zwU", 0.0, "не релевантно"),
]

# Ответ А, строка «только его песни», как на проде: победила песня
# исполнителя, обе чужие песни с названием «Valentino» обнулены.
_ANSWER_A = [
    (_SAVRSENA_ID, 1.0, "точное совпадение исполнителя, оригинал"),
    ("xZ9FUQmfUmE", 0.95, "точное совпадение исполнителя, оригинал"),
    ("Fcq0HU6As_c", 0.9, "точное совпадение исполнителя, оригинал"),
    (_SONG_ID, 0.0, "трек Valentino, другой исполнитель"),
    (_OLLY_ID, 0.0, "трек Valentino, другой исполнитель"),
    ("yfQCSnvRuz0", 0.0, "чужой исполнитель"),
    ("bDZDSG8o4c4", 0.0, "чужой исполнитель"),
    ("0N0wDiW9LmU", 0.0, "чужой исполнитель"),
    ("RJVbu8q_c24", 0.0, "чужой исполнитель"),
    ("rL4a7aC-zwU", 0.0, "чужой исполнитель"),
]


class _Meta:
    """The metadata service as the this_track pipeline uses it: the enrich
    step reads _lastfm_key (empty: no Last.fm layer there), the fame gate
    reads artist_listeners. `listeners` is a number, None, or an exception
    to raise; `calls` collects the artists asked about."""

    _lastfm_key = ""

    def __init__(self, listeners=_VALENTINO_LISTENERS):
        self._listeners = listeners
        self.calls: list[str] = []

    async def artist_listeners(self, artist):
        self.calls.append(artist)
        if isinstance(self._listeners, Exception):
            raise self._listeners
        return self._listeners


class _MetaWithoutListeners:
    """A metadata service of an older build: no artist_listeners at all."""
    _lastfm_key = ""


class _TraceTagSpy(SearchTrace):
    """Records every tag() call (as tests/test_this_track_pipeline.py does):
    tracing is not initialized, the rest of SearchTrace is a safe no-op."""

    def __init__(self, description):
        super().__init__("a" * 32, 1, 2, description)
        self.tags: list[str] = []

    def tag(self, tags):
        self.tags.extend(tags)
        super().tag(tags)


_DEFAULT_META = object()   # служба по умолчанию: слушатели Valentino


async def _run(bothub_client, description, pool, answer, extract=None,
               metadata=_DEFAULT_META):
    """One search with every external layer mocked: LLM#1 answers `extract`
    (the prod extract by default), LLM#2 answers `answer`, YouTube returns
    `pool`, Last.fm answers through a fresh _Meta with the listeners of
    Valentino. `metadata=None` runs the search without a metadata service,
    any other object is passed as it is. Returns (SearchOut, run); run
    carries the rank input, the queries YouTube was asked and the trace."""
    xtr = _extract() if extract is None else extract
    meta = _Meta() if metadata is _DEFAULT_META else metadata
    seen = {"gens": []}

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        seen["gens"].append(gen_name)
        if gen_name == "llm-rank":
            seen["rank_input"] = user
        return xtr if gen_name == "llm-extract" else _rank(answer)

    async def fake_youtube(queries, per_query=20, on_progress=None, **kwargs):
        seen["queries"] = list(queries)
        return pool

    trace = _TraceTagSpy(description)
    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        with patch("services.llm_search.search_metadata", side_effect=fake_youtube):
            out = await search_candidates(description, bothub_client,
                                          metadata_svc=meta, trace=trace)
    assert seen["gens"] == ["llm-extract", "llm-rank"], seen["gens"]
    run = SimpleNamespace(rank_input=seen.get("rank_input", ""),
                          queries=seen.get("queries"), trace=trace)
    return out, run


def _lines(text, *needles):
    """The lines of a rank input that carry every one of `needles`."""
    return [line for line in text.splitlines()
            if all(needle in line for needle in needles)]


def _scope_kept(out, run, caplog, artist="Valentino"):
    """The previous behavior, asserted whole: no dict, no note, no tag, the
    scope line and the markers for the ranker, the pool guarantee at work,
    and the scope still reported to the handler."""
    assert _THE_NOTE not in run.rank_input
    assert f"Исполнитель-запрос: {artist}" in run.rank_input
    assert "[чужой?]" in run.rank_input
    assert "ambiguous_word" not in out.signals
    assert out.signals.get("scope_artist") == artist
    assert "ambiguous-word" not in run.trace.tags
    assert out.scope_artist == artist
    assert re.search(r"artist scope: \d+/\d+ candidates match " + repr(artist),
                     caplog.text), "the pool guarantee ran"
    assert "guarantee skipped" not in caplog.text
    assert "-> ranker chooses" not in caplog.text


def _mode_on(out, run, caplog):
    """The ambiguous mode, asserted whole."""
    assert _THE_NOTE in run.rank_input
    assert "Исполнитель-запрос" not in run.rank_input
    assert "[чужой?]" not in run.rank_input
    assert "scope_artist" not in out.signals
    assert out.signals["ambiguous_word"]["song"] == _SONG
    assert out.scope_artist == "Valentino"
    assert "ambiguous-word" in run.trace.tags
    assert ("ambiguous word: 'valentino' is both artist and song "
            "(24kGoldn - Valentino) -> ranker chooses") in caplog.text
    assert "artist scope: guarantee skipped" in caplog.text


# ════ 1. помощник: пул прода ════

def test_helper_finds_the_song_on_the_prod_pool():
    """The song is the first candidate: the dict names the artist and the
    song as the raw title reads it, up to the first bracket."""
    got = _same_named_song("valentino", "Valentino", _pool())
    assert got == {"word": "valentino", "artist": "Valentino",
                   "song": _SONG, "video_id": _SONG_ID}


def test_helper_ignores_case_and_punctuation_of_the_word():
    """The word is compared normalized: case and punctuation do not matter."""
    assert _same_named_song("Valentino", "Valentino", _pool())["song"] == _SONG
    assert _same_named_song("  VALENTINO! ", "Valentino", _pool())["song"] == _SONG


def test_scope_match_rejects_a_namesake_song_by_its_credit():
    """(O1) A dashed title names its performer. When the credit is not the
    scope artist, the word in the title is the name of SOMEBODY ELSE'S song
    and _scope_match answers False. Before the credit rule the third
    evidence (the word in the title) took «Ayra Starr - Rush» for a song of
    Rush, and the scope guarantee left the namesake song in place."""
    for scope, title, channel in [
        ("Valentino", "24kGoldn - Valentino (Official Music Video)", "24kGoldn"),
        ("Valentino", "Olly Alexander, MNEK - Valentino (Official Video)", "Olly Alexander"),
        ("Rush", "Ayra Starr - Rush (Official Music Video)", "Ayra Starr"),
        ("Depeche Mode", "Enjoy the Silence - Depeche Mode (Cover)", "Cover Nation"),
    ]:
        assert _scope_match({"title": title, "channel": channel}, scope) is False, title


def test_scope_match_still_takes_the_artists_own_songs():
    """(O1) The credit rule costs the artist's own songs nothing: by the
    channel, by the credit (with a guest, with «&»), by the enriched artist."""
    for cand, scope in [
        ({"title": "Rush - Tom Sawyer (Official Video)", "channel": "Rush"}, "Rush"),
        ({"title": "Depeche Mode - Enjoy the Silence", "channel": "Mute Records"}, "Depeche Mode"),
        ({"title": "depeche mode - Enjoy the Silence (Cover)", "channel": "Cover Nation"},
         "Depeche Mode"),
        ({"title": "Valentino feat. Gliga - Valentino", "channel": "Valentino"}, "Valentino"),
        ({"title": "Simon & Garfunkel - The Sound of Silence", "channel": "Fan Uploads"},
         "Simon & Garfunkel"),
        ({"title": "Some Song", "channel": "Any", "canonical_artist": "Depeche Mode"},
         "Depeche Mode"),
        ({"title": "Enjoy the Silence", "channel": "Depeche Mode - Topic"}, "Depeche Mode"),
    ]:
        assert _scope_match(cand, scope) is True, cand["title"]


def test_scope_match_side_effect_a_reversed_upload_on_a_foreign_channel():
    """(O1, the side effect the lead asked to check) A fan upload of the
    artist's own song under a reversed title «Song - Artist» has the same
    shape as a namesake song: on a foreign channel it is no longer a match.
    On the artist's own channel the first evidence (the channel) still
    answers True."""
    reversed_upload = {"title": "Tom Sawyer - Rush", "channel": "Fan Uploads"}
    assert _scope_match(reversed_upload, "Rush") is False
    assert _scope_match(dict(reversed_upload, channel="Rush"), "Rush") is True


def test_the_bare_namesake_is_alien_for_the_scope_and_the_helper_reads_the_channel():
    """(27.11, третий круг ревью) Голая одноимённая загрузка на чужом канале
    платформы больше не «своя» для области исполнителя: в неоднозначном
    режиме защиты области нет, поэтому помощник по-прежнему читает канал
    сам; в обычном режиме такая загрузка получает [чужой?] и топится."""
    bare = {"title": "Valentino", "channel": "24kGoldn - Topic"}
    assert _scope_match(bare, "Valentino") is False
    assert _scope_match(dict(bare, channel="Valentino - Topic"), "Valentino") is True
    got = _same_named_song("valentino", "Valentino", [dict(bare, video_id=_BARE_ID)])
    assert got["song"] == _SONG


# ════ 2. помощник: на каком месте песня ════

def _own_ahead(n):
    """`n` songs of Valentino that the filter puts above everything."""
    return [_entry(f"Valentino - Pesma {i}", vid=f"o00000000{i:02d}",
                   channel="Valentino", views=10 ** 9 - i) for i in range(n)]


def _window_pool(place):
    """The prod pool with `place` songs of the artist ahead of the namesake
    song by views: the filter puts the song at index `place`."""
    return _own_ahead(place) + _pool()


@pytest.mark.parametrize("place", [0, 1, 2, 9])
def test_helper_finds_the_song_inside_the_ranker_window(place):
    got = _same_named_song("valentino", "Valentino", _window_pool(place))
    assert got is not None and got["video_id"] == _SONG_ID


def test_helper_does_not_look_past_the_ranker_window():
    """The window is _RANK_INPUT_N, the ten candidates the ranker itself
    sees. Live diagnosis 27.11: YouTube answered the bare word with a Latin
    pool and the song 24kGoldn stood ninth; with the old window of three it
    was out of reach."""
    assert _RANK_INPUT_N == 10
    assert _same_named_song("valentino", "Valentino", _window_pool(10)) is None


@pytest.mark.parametrize("place", [0, 9])
async def test_pipeline_sees_the_song_inside_the_ranker_window(bothub_client, caplog, place):
    """Through the real filter order: the song on the first or on the tenth
    place turns the mode on and is the last line the ranker reads."""
    out, run = await _run(bothub_client, "valentino", _window_pool(place), _ANSWER_B)
    _mode_on(out, run, caplog)
    assert out.signals["ambiguous_word"]["video_id"] == _SONG_ID
    assert f"video_id={_SONG_ID}" in run.rank_input


async def test_pipeline_keeps_the_artist_scope_past_the_ranker_window(bothub_client, caplog):
    """The same pool, the song on the eleventh place: the ranker does not
    see it, the helper does not either, the old note stays."""
    out, run = await _run(bothub_client, "valentino", _window_pool(10), _ANSWER_B)
    assert _THE_NOTE not in run.rank_input
    assert f"video_id={_SONG_ID}" not in run.rank_input
    assert "Исполнитель-запрос: Valentino" in run.rank_input
    assert "ambiguous_word" not in out.signals
    assert "ambiguous-word" not in run.trace.tags
    assert out.scope_artist == "Valentino"
    assert "ambiguous word: 'valentino' is both artist and song" not in caplog.text


# ════ 3. помощник: когда срабатывать нельзя ════

@pytest.mark.parametrize("description, artist", [
    ("valentino rap song", "Valentino"),              # два слова
    ("24kGoldn valentino", "Valentino"),              # два слова
    ("valentino", "Valentino Bosna i Hercegovina"),   # модель назвала не это слово
    ("", "Valentino"),                                # пустой запрос
    (None, "Valentino"),                              # пустой запрос
    ("valentino", ""),                                # исполнителя нет
])
def test_helper_needs_the_one_word_that_is_the_artist(description, artist):
    assert _same_named_song(description, artist, _pool()) is None


@pytest.mark.parametrize("candidate", [
    _entry("Someone - Blue (Official Video)", channel="Someone"),      # заголовок с тире
    _entry("Blue", channel="Someone - Topic", views=10 ** 6),          # голый заголовок
])
def test_a_query_of_two_words_never_fires_even_when_it_names_the_artist(candidate):
    """(the survived mutation M07 of the review) The first gate is «exactly
    one word», not «at most two». With «Blue Night» as the artist the
    two-word query «blue night» IS the artist by key, and the title
    condition would pass for the word «blue»: only the word count stops
    it."""
    assert _same_named_song("blue night", "Blue Night", [candidate]) is None


def test_helper_skips_a_noise_candidate():
    """A noise-flagged upload of the song is no evidence; the next candidate
    of the window is read instead."""
    noisy = _entry("24kGoldn - Valentino (Lyric Video)", vid="zz000000002",
                   channel="24kGoldn", is_noise=True)
    own = _entry("Valentino - Savršena", vid=_SAVRSENA_ID, channel="Valentino")
    assert _same_named_song("valentino", "Valentino", [noisy, own]) is None
    later = _entry("24kGoldn - Valentino (Official Music Video)", vid=_SONG_ID,
                   channel="24kGoldn")
    assert _same_named_song("valentino", "Valentino", [noisy, later])["video_id"] == _SONG_ID


def test_helper_skips_a_noise_flagged_bare_upload():
    noisy = _bare("24kGoldn - Topic", title="Valentino (Lyric Video)")
    noisy["is_noise"] = True
    assert _same_named_song("valentino", "Valentino", [noisy]) is None


@pytest.mark.parametrize("title", [
    # «Valentino - Valentino» зелёный по построению: название без кредита
    # пусто, такого кандидата отбрасывает первое условие. Проверка своего
    # кредита реальна для имён, которые normalize и _ref_key пишут по-разному,
    # она разобрана ниже отдельным тестом.
    "Valentino - Valentino",
    "Valentino - Valentino (Official Video)",
    "Valentino -   Samo Sklopi Okice (Official Video)",  # песня самого Valentino
])
def test_helper_needs_another_artists_credit_in_the_title(title):
    assert _same_named_song("valentino", "Valentino",
                            [_entry(title, channel="Valentino")]) is None


@pytest.mark.parametrize("description, artist, title", [
    ("елка", "Ёлка", "Ёлка - Елка (Official Video)"),
    ("strasse", "Straße", "Straße - Strasse (Official Video)"),
])
def test_own_credit_check_is_reachable_and_decides(description, artist, title):
    """The own-credit check is not dead code. normalize (the title tokens)
    and _ref_key (the artist key) spell «ё» and «ß» differently, so for
    these names the title minus the credit IS the query word: only the
    own-credit check can tell the artist's self-titled song from a foreign
    one. The two assertions before the last one prove the case reaches the
    check."""
    word = fuzzy.normalize(description)
    assert _ref_key(artist) == word                      # слово это исполнитель
    toks = frozenset(fuzzy.clean_title(title).split())
    assert toks - _artist_credit(title) == {word}        # первое условие пройдено
    assert _same_named_song(description, artist, [_entry(title, channel=artist)]) is None


def test_helper_names_the_song_up_to_the_first_bracket():
    for title, want in [
        ("24kGoldn - Valentino [Official Music Video]", _SONG),
        ("24kGoldn - Valentino (feat. Iann Dior)", _SONG),
        ("Olly Alexander, MNEK - Valentino (Official Video)",
         "Olly Alexander, MNEK - Valentino"),
        ("24kGoldn – Valentino (Official Video)", _SONG),   # среднее тире в названии
    ]:
        assert _same_named_song("valentino", "Valentino", [_entry(title)])["song"] == want


def test_helper_does_not_know_a_song_with_a_guest_after_the_title():
    """The rule is narrow on purpose (the contract's condition): the title
    minus the credit must be the one word. «Valentino (feat. ...)» passes,
    «Valentino feat. ...» does not, and the artist scope stays for such an
    upload."""
    for title in ("24kGoldn - Valentino feat. Iann Dior (Official Video)",
                  "24kGoldn - Valentino ft. Iann Dior",
                  "24kGoldn - (Valentino)"):
        assert _same_named_song("valentino", "Valentino", [_entry(title)]) is None, title


# ════ 4. помощник: голый заголовок без тире (находка Н3) ════

def test_helper_bare_title_on_another_artists_topic_channel():
    """YouTube Music uploads carry the bare track title: «Valentino» on
    «24kGoldn - Topic». The song line is built from the channel and the
    word."""
    got = _same_named_song("valentino", "Valentino", [_bare("24kGoldn - Topic")])
    assert got == {"word": "valentino", "artist": "Valentino",
                   "song": _SONG, "video_id": _BARE_ID}


@pytest.mark.parametrize("channel", [
    "24kGoldn - Topic",     # канал YouTube Music
    "24kGoldn - topic",     # суффикс в любом регистре
    "24kGoldnVEVO",         # VEVO
    "24kGoldn",             # обычный канал чужого исполнителя
])
def test_helper_strips_the_channel_of_topic_and_vevo(channel):
    assert _same_named_song("valentino", "Valentino", [_bare(channel)])["song"] == _SONG


@pytest.mark.parametrize("title", [
    "Valentino",
    "Valentino (Official Audio)",
    "Valentino [Official Audio]",
    "VALENTINO HD",
])
def test_helper_reads_the_bare_title_after_cleaning(title):
    got = _same_named_song("valentino", "Valentino", [_bare("24kGoldn - Topic", title=title)])
    assert got["song"] == _SONG


@pytest.mark.parametrize("channel", [
    "Valentino - Topic",    # собственная загрузка на канале YouTube Music
    "Valentino",            # собственный обычный канал
    "ValentinoVEVO",
    "VALENTINO - topic",
])
def test_helper_does_not_take_the_artists_own_bare_upload_for_a_foreign_song(channel):
    for title in ("Valentino", "Valentino (Official Video)"):
        assert _same_named_song("valentino", "Valentino",
                                [_bare(channel, title=title)]) is None


@pytest.mark.parametrize("channel", ["Various Artists", "Official", "VEVO", ""])
def test_helper_needs_a_channel_that_names_someone(channel):
    """A channel that names no performer proves nothing."""
    assert _same_named_song("valentino", "Valentino", [_bare(channel)]) is None


@pytest.mark.parametrize("channel", [
    "7clouds", "7Clouds",                  # известная полка
    "Top Hits Collection", "Hit Channel",  # маркеры агрегатора
])
def test_helper_an_aggregator_channel_is_not_a_foreign_performer(channel):
    """(O3) A shelf uploads everybody: its bare «Valentino» proves nothing
    about a foreign performer."""
    assert _same_named_song("valentino", "Valentino", [_bare(channel)]) is None


@pytest.mark.parametrize("channel", ["HI FI Centar Official", "Valentino Records", "Some Label Music"])
def test_helper_a_label_channel_is_not_a_foreign_performer(channel):
    """(O3) The lead's example «HI FI Centar Official» is Valentino's label:
    a label word in the channel name means the channel is not a performer."""
    assert _same_named_song("valentino", "Valentino", [_bare(channel)]) is None


def test_helper_a_label_without_a_label_word_is_known_by_the_pool():
    """(O3) A label whose name carries no label word («HI FI Centar») is
    recognized by the pool: the same channel uploads the artist's own
    songs, so it is his label. Alone, with nothing to go on, such an
    upload still counts as a foreign song: by name the channel is
    indistinguishable from a performer."""
    label = _bare("HI FI Centar")
    own_on_label = _entry("Valentino -   Samo Sklopi Okice (Official Video)",
                          vid="x0000000009", channel="HI FI Centar", views=1000)
    assert _same_named_song("valentino", "Valentino", [label, own_on_label]) is None
    assert _same_named_song("valentino", "Valentino", [label])["song"] == "HI FI Centar - Valentino"


@pytest.mark.parametrize("channel", ["Top Hits Collection", "HI FI Centar Official", "7clouds"])
async def test_pipeline_ignores_a_bare_title_on_a_shelf_or_a_label(bothub_client, caplog, channel):
    """(O3) The bare «Valentino» (90M views) on a shelf or a label heads
    the pool: the mode does not turn on, Last.fm is not asked."""
    meta = _Meta()
    pool = [_bare(channel)] + _pool()[1:3]
    out, run = await _run(bothub_client, "valentino", pool, _ANSWER_B, metadata=meta)
    _scope_kept(out, run, caplog)
    assert "is both artist and song" not in caplog.text
    assert meta.calls == []


@pytest.mark.parametrize("title", ["Dior", "Valentino Khan", "Valentino Savršena (Official Video)"])
def test_helper_needs_the_bare_title_to_be_exactly_the_word(title):
    """A bare title is not enough: after cleaning it must be the word alone."""
    assert _same_named_song("valentino", "Valentino",
                            [_bare("24kGoldn - Topic", title=title)]) is None


@pytest.mark.parametrize("place", [0, 9])
def test_helper_bare_title_counts_inside_the_ranker_window(place):
    pool = _own_ahead(place) + [_bare("24kGoldn - Topic", views=53443716)]
    got = _same_named_song("valentino", "Valentino", pool)
    assert got is not None and got["video_id"] == _BARE_ID


def test_helper_bare_title_does_not_count_past_the_ranker_window():
    assert _same_named_song("valentino", "Valentino",
                            _own_ahead(10) + [_bare("24kGoldn - Topic", views=53443716)]) is None


def test_helper_takes_the_dashed_copy_over_a_bare_one_only_by_place():
    """Both shapes inside the window: the first by place wins."""
    dashed = _entry("24kGoldn - Valentino (Official Music Video)", vid=_SONG_ID, channel="24kGoldn")
    bare = _bare("24kGoldn - Topic")
    assert _same_named_song("valentino", "Valentino", [dashed, bare])["video_id"] == _SONG_ID
    assert _same_named_song("valentino", "Valentino", [bare, dashed])["video_id"] == _BARE_ID


async def test_pipeline_sees_the_bare_title_first_in_the_pool(bothub_client, caplog):
    """The reviewer's scenario (finding Н3): the bare «Valentino» (90M
    views) is first and the artist's own songs follow. The bare upload
    alone turns the mode on and is the song the ranker is told about:
    before the bare branch the helper read dashed titles only, and the
    ranker got the scope line."""
    pool = [_bare("24kGoldn - Topic")] + _pool()[1:3] + [_pool()[0]]
    out, run = await _run(bothub_client, "valentino", pool, _ANSWER_B)
    _mode_on(out, run, caplog)
    assert out.signals["ambiguous_word"]["video_id"] == _BARE_ID
    assert _lines(run.rank_input, "video_id=" + _BARE_ID) == [
        "0. video_id=zzBARE0001 | Valentino | 24kGoldn - Topic | dur=170s | views=90000000"]


async def test_pipeline_ignores_the_artists_own_bare_upload(bothub_client, caplog):
    """The same pool with the artist's own bare upload first and no foreign
    song anywhere in it: the artist scope stays, and Last.fm is not asked."""
    meta = _Meta()
    pool = [_bare("Valentino - Topic")] + _pool()[1:3]
    out, run = await _run(bothub_client, "valentino", pool, _ANSWER_B, metadata=meta)
    _scope_kept(out, run, caplog)
    assert "is both artist and song" not in caplog.text
    assert meta.calls == []


# ════ 5. вход ранжирования со словарём ════

def test_format_for_rank_ambiguous_word_replaces_the_scope_note():
    """The dict renders the given line with the artist and the song; no
    «Исполнитель-запрос:», no [чужой?] on any candidate (the foreign
    Serbian songs included), and the key stays out of the Сигналы join."""
    out = _format_for_rank("valentino", {"ambiguous_word": _same_named_song(
        "valentino", "Valentino", _pool())}, _pool())
    assert _lines(out, "Одно слово в запросе") == [_THE_NOTE]
    assert "Исполнитель-запрос" not in out
    assert "[чужой?]" not in out
    assert _lines(out, "Сигналы:") == ["Сигналы: —"]
    # сами кандидаты на месте, все десять, без пометок
    assert len(_lines(out, "video_id=")) == len(_PROD_ORDER)


def test_the_constant_is_the_text_given_by_the_lead():
    """The engine's constant with the prod names is the given line, and the
    dash inside it is the em dash the lead kept on purpose."""
    rendered = _AMBIGUOUS_NOTE.format(artist="Valentino", song=_SONG)
    assert rendered == _THE_NOTE
    assert rendered.count("\u2014") == 1 and "\u2014" in rendered[15:30]


def test_the_note_names_the_artist_in_both_places():
    """The {artist} field stands in the text twice: the first line and the
    second reading both name the artist the query is about."""
    text = _format_for_rank("leningrad", {"ambiguous_word": {
        "word": "leningrad", "artist": "Leningrad", "song": "Someone - Leningrad"}}, [])
    assert _lines(text, "Одно слово в запросе") == [_THE_NOTE.replace(
        "Valentino", "Leningrad").replace("24kGoldn - Leningrad", "Someone - Leningrad")]
    assert "Valentino" not in text


def test_format_for_rank_ambiguous_word_wins_over_a_leftover_scope():
    """Both keys in one dict (a caller that did not drop scope_artist):
    the note still wins and nobody is flagged."""
    out = _format_for_rank("valentino", {
        "scope_artist": "Valentino",
        "ambiguous_word": {"word": "valentino", "artist": "Valentino", "song": _SONG},
    }, _pool())
    assert _THE_NOTE in out
    assert "Исполнитель-запрос" not in out
    assert "[чужой?]" not in out


# ════ 6. вход ранжирования без словаря ════

def test_format_for_rank_scope_note_and_markers():
    out = _format_for_rank(
        "valentino", {"scope_artist": "Valentino", "language": "en"}, _pool())
    assert _THE_NOTE not in out
    assert _lines(out, "Исполнитель-запрос: Valentino") == [
        "Исполнитель-запрос: Valentino (все кандидаты должны быть его песнями, "
        "РАЗНЫЕ песни; метка [чужой?] = не этот исполнитель)"]
    # [чужой?] на четырёх чужих песнях и (O1) на обеих одноимённых песнях
    # других исполнителей: их кредит называет не Valentino
    marked = {line.split("video_id=")[1].split(" | ")[0]
              for line in _lines(out, "[чужой?]", "video_id=")}
    assert marked == set(_FOREIGN_IDS) | {_SONG_ID, _OLLY_ID}
    assert _lines(out, "Сигналы:") == ["Сигналы: language=en"]


# ════ 7. сквозной запуск: само слово всегда ищется ════

async def test_the_word_itself_is_searched_first(bothub_client, caplog):
    """Live acceptance 27.11: twice of five LLM#1 left the bare word out of
    its queries, and the song stayed out of the pool."""
    queries = ["Valentino songs", "Valentino hits"]
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(queries=queries))
    assert run.queries == ["valentino"] + queries
    assert out.queries == ["valentino"] + queries
    assert ("ambiguous word: 'valentino' is missing from the queries -> put first"
            in caplog.text)
    _mode_on(out, run, caplog)


@pytest.mark.parametrize("present", ["Valentino", "VALENTINO!", "valentino  "])
async def test_the_word_is_not_repeated_when_a_query_is_already_the_word(
        bothub_client, caplog, present):
    queries = ["Valentino songs", present]
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(queries=queries))
    assert run.queries == queries
    assert "put first" not in caplog.text
    _mode_on(out, run, caplog)


@pytest.mark.parametrize("description, artist, queries", [
    ("valentino rap song", "Valentino", ["Valentino rap song"]),   # слово лишь часть запроса
    ("blue night", "Blue Night", ["Blue Night songs"]),            # ровно два слова, и это имя исполнителя
])
async def test_a_query_of_two_words_is_left_alone(bothub_client, caplog,
                                                  description, artist, queries):
    out, run = await _run(bothub_client, description, _pool(), _ANSWER_B,
                          extract=_extract(artist=artist, queries=queries))
    assert run.queries == queries
    assert "put first" not in caplog.text


async def test_the_word_is_not_added_when_the_target_has_a_track(bothub_client):
    """LLM#1 filled target.track: this is an exact-track search, the word
    does not jump the queue of its queries."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(track="Savršena",
                                           queries=["Valentino Savršena"]))
    assert run.queries[0] == "Valentino Savršena"
    assert "valentino" not in run.queries


async def test_the_word_is_not_added_when_it_is_not_the_target_artist(bothub_client, caplog):
    """The word of the one-word query is not the artist LLM#1 named (a
    wrong reading): the word is not the artist's name, nothing goes first."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(artist="Madonna", queries=["Madonna songs"]))
    assert run.queries == ["Madonna songs"]
    assert "put first" not in caplog.text


async def test_the_word_goes_first_and_the_list_keeps_the_cap_of_eight(bothub_client):
    """Formally the list is trimmed to _MAX_QUERIES: the word first, the
    eighth query of LLM#1 drops out of the list."""
    queries = [f"Valentino hit {i}" for i in range(_MAX_QUERIES)]
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(queries=queries))
    assert run.queries == ["valentino"] + queries[:-1]
    assert len(run.queries) == _MAX_QUERIES


async def test_the_word_takes_the_guaranteed_slot_of_the_third_query(monkeypatch):
    """(O4) What the insertion really costs, on the real search_metadata with
    a fake yt-dlp layer. The queries run through a window of three, and no
    new one starts once the pool of 48 is full (twenty results a query). The
    word takes a guaranteed slot: LLM#1's third query is started only after
    an earlier one has answered and is cut by the early exit. Without the
    word that third query sits in the window and its results reach the pool.
    It is the third query that gives way, not a «broad tail»."""
    import asyncio
    import time as _time

    import services.search as search_mod
    from services.llm_search import search_metadata
    from services.pipelines.this_track import ThisTrackPipeline

    llm_queries = ["Valentino songs", "Valentino hits", "Valentino best tracks"]
    slow = llm_queries[2]
    slugs: dict[str, int] = {}

    def fake_extract_one(query, per_query):
        slug = slugs.setdefault(query, len(slugs))
        if query == slow:
            _time.sleep(0.4)          # longer than the drain grace below
        return [{"video_id": f"v{slug}x{i}", "title": f"{query} hit {i}",
                 "channel": "C", "duration": 200, "views": 10, "url": "u"}
                for i in range(20)]

    async def no_soundcloud(query, per_query):
        return []

    monkeypatch.setattr(search_mod, "_extract_one", fake_extract_one)
    monkeypatch.setattr(search_mod, "_extract_one_sc", no_soundcloud)
    monkeypatch.setattr(search_mod, "_DRAIN_GRACE", 0.05)

    def _reached(pool, query):
        return sum(1 for c in pool if c["title"].startswith(query + " hit"))

    async def pool_of(queries):
        pool = await search_metadata(queries, per_query=20, allow_soundcloud=False)
        await asyncio.sleep(0.5)     # let the cancelled worker thread finish
        return pool

    with_word = await pool_of(ThisTrackPipeline._word_first(
        list(llm_queries), "valentino", {"artist": "Valentino", "track": None}))
    assert (_reached(with_word, "valentino"), _reached(with_word, llm_queries[0]),
            _reached(with_word, llm_queries[1])) == (20, 20, 20)
    assert _reached(with_word, slow) == 0, \
        "the third query of LLM#1 was cut by the early exit"

    without = await pool_of(list(llm_queries))
    assert _reached(without, slow) == 20, \
        "without the word the third query sits in the window"


# ════ 8. сквозной запуск: пропуск по известности ════

@pytest.mark.parametrize("artist, listeners, famous",
                         [(a, n, f) for a, (n, f) in _MEASURED.items()])
def test_the_threshold_separates_the_measured_names(artist, listeners, famous):
    """The constant against the Last.fm measurements of 27.11."""
    assert (listeners >= _AMBIGUOUS_FAME_LISTENERS) is famous


@pytest.mark.parametrize("listeners, on, line", [
    (499_999, True, "-> ranker chooses"),
    (_VALENTINO_LISTENERS, True, "-> ranker chooses"),
    (500_000, False, "ambiguous word: 'valentino' is a well-known artist "
                     "(500000 listeners), artist scope kept"),          # ровно порог
    (500_001, False, "ambiguous word: 'valentino' is a well-known artist "
                     "(500001 listeners), artist scope kept"),
    (None, False, "ambiguous word: 'valentino' is both artist and song "
                  "(24kGoldn - Valentino), listeners unknown -> artist scope kept"),
], ids=["below", "valentino", "threshold", "above", "unknown"])
async def test_fame_gate_by_listeners(bothub_client, caplog, listeners, on, line):
    meta = _Meta(listeners)
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B, metadata=meta)
    assert meta.calls == ["Valentino"]
    assert line in caplog.text
    if on:
        _mode_on(out, run, caplog)
    else:
        _scope_kept(out, run, caplog)


async def test_fame_gate_when_the_method_raises(bothub_client, caplog):
    """A failure of the auxiliary layer is «not known»: the previous
    behavior, no crash."""
    meta = _Meta(RuntimeError("lastfm down"))
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B, metadata=meta)
    assert meta.calls == ["Valentino"]
    _scope_kept(out, run, caplog)
    assert "listeners unknown -> artist scope kept" in caplog.text


async def test_fame_gate_without_a_metadata_service(bothub_client, caplog):
    """A caller that passes no service at all: the previous behavior."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B, metadata=None)
    _scope_kept(out, run, caplog)
    assert "listeners unknown -> artist scope kept" in caplog.text


async def test_fame_gate_with_a_service_of_an_older_build(bothub_client, caplog):
    """A service without the new method (an older build, a test stub): the
    search does not crash and keeps the previous behavior."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          metadata=_MetaWithoutListeners())
    _scope_kept(out, run, caplog)
    assert "listeners unknown -> artist scope kept" in caplog.text


@pytest.mark.parametrize("answer", [0, -5, True, "110642 listeners"],
                         ids=["zero", "negative", "bool", "string"])
async def test_fame_gate_zero_or_garbage_listeners_mean_not_known(bothub_client, caplog, answer):
    """(O5) Zero is not a fame measure but the absence of one: an artist
    without listeners has never been measured, the mode must not turn on
    on such a number. The same for a negative number, a boolean and
    anything that is not a number at all: the previous behavior, no crash
    on the comparison with the threshold."""
    meta = _Meta(answer)
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B, metadata=meta)
    assert meta.calls == ["Valentino"]
    _scope_kept(out, run, caplog)
    assert "listeners unknown -> artist scope kept" in caplog.text


async def test_lastfm_is_not_asked_without_a_foreign_song(bothub_client, caplog):
    """The control pool (no foreign «Valentino» song): the helper does not
    fire, so Last.fm is not asked at all."""
    meta = _Meta()
    answer = [("4Tz4Yky9MRA", 0.95, "чужой исполнитель с высокой оценкой"),
              (_SAVRSENA_ID, 0.90, "точное совпадение исполнителя, оригинал"),
              ("xZ9FUQmfUmE", 0.80, "точное совпадение исполнителя, оригинал"),
              ("Fcq0HU6As_c", 0.70, "исполнитель Valentino"),
              ("kgvdiWd3bck", 0.60, "исполнитель Valentino")]
    out, run = await _run(bothub_client, "valentino",
                          _pool(without=(_SONG_ID, _OLLY_ID)), answer, metadata=meta)
    assert meta.calls == []
    _scope_kept(out, run, caplog)


# ════ 8b. известная группа и одноимённая песня (О1) ════

# Пулы ложных срабатываний из ревью: «rush» и «ghost» означают группу, а
# одноимённые песни чужих исполнителей стоят вверху по просмотрам.
_AYRA_ID = "a0000000001"           # Ayra Starr - Rush, 230 млн просмотров
_RUSH_SONGS = [
    ("a0000000002", "Rush - Tom Sawyer (Official Video)", 180_000_000),
    ("a0000000003", "Rush - Limelight (Official Video)", 90_000_000),
    ("a0000000004", "Rush - The Spirit Of Radio (Official Video)", 80_000_000),
    ("a0000000005", "Rush - Closer To The Heart", 40_000_000),
    ("a0000000006", "Rush - Freewill", 30_000_000),
]
_GHOST_SONGS = [
    ("b0000000003", "Ghost - Mary On A Cross (Official Music Video)", 420_000_000),
    ("b0000000004", "Ghost - Dance Macabre (Official Music Video)", 200_000_000),
    ("b0000000005", "Ghost - Square Hammer (Official Music Video)", 150_000_000),
    ("b0000000006", "Ghost - Cirice (Official Music Video)", 120_000_000),
    ("b0000000007", "Ghost - Spillways", 60_000_000),
]


def _band_pool(artist, own_songs, namesakes):
    """The band's `own_songs` and the `namesakes` [(vid, title, channel, views)]
    by another artist, in the filter's order (by views)."""
    own = [_entry(title, vid=vid, channel=artist, views=views) for vid, title, views in own_songs]
    foreign = [_entry(title, vid=vid, channel=channel, views=views)
               for vid, title, channel, views in namesakes]
    return sorted(own + foreign, key=lambda c: -c["views"])


def _band_answer(pool, namesake_ids, namesake_score):
    """A model answer: the band's songs descend from 0.95, every namesake
    song gets `namesake_score` (1.0: the model picked it)."""
    own = 0
    ranked = []
    for c in pool:
        if c["video_id"] in namesake_ids:
            ranked.append((c["video_id"], namesake_score, "совпадение названия"))
        else:
            ranked.append((c["video_id"], round(0.95 - 0.1 * own, 2), "исполнитель"))
            own += 1
    return ranked


_AYRA = (_AYRA_ID, "Ayra Starr - Rush (Official Music Video)", "Ayra Starr", 230_000_000)
_ELLA = ("b0000000001", "Ella Henderson - Ghost (Official Video)", "Ella Henderson", 650_000_000)
_BIEBER = ("b0000000002", "Justin Bieber - Ghost (Official Video)", "Justin Bieber", 500_000_000)


@pytest.mark.parametrize("query, artist, own_songs, namesakes, namesake_score, line", [
    ("rush", "Rush", _RUSH_SONGS, [_AYRA], 1.0,
     "dropped 1 non-match(es), 5 left"),                      # пять совпадений: чужую выбрасывает
    ("ghost", "Ghost", _GHOST_SONGS, [_ELLA, _BIEBER], 0.9,
     "dropped 2 non-match(es), 5 left"),                      # обе одноимённые
    ("rush", "Rush", _RUSH_SONGS[:4], [_AYRA], 1.0,
     "demoted 1 non-match(es) below the matches"),            # четыре совпадения: топит
    ("rush", "Rush", _RUSH_SONGS, [_AYRA], 0.0,
     "dropped 1 non-match(es), 5 left"),                      # модель и сама её обнулила
], ids=["rush-drop", "ghost-two-namesakes", "rush-demote", "model-obeyed"])
async def test_namesake_song_in_a_famous_bands_scope_is_flagged_and_sunk(
        bothub_client, caplog, query, artist, own_songs, namesakes, namesake_score, line):
    """(O1) The reviewer's hole. The fame gate keeps the artist scope for a
    well-known band, and the scope guarantee used to count the namesake
    song as the band's own (the word is in the title): no [чужой?], no
    demotion, and a model that liked the namesake had it delivered. Now the
    credit («Ayra Starr - ...») tells the song is somebody else's: it is
    flagged for the ranker and the guarantee drops or sinks it, whatever
    the model scored it. The word itself is still searched first."""
    pool = _band_pool(artist, own_songs, namesakes)
    namesake_ids = {n[0] for n in namesakes}
    meta = _Meta(_MEASURED[artist][0])
    out, run = await _run(bothub_client, query, pool,
                          _band_answer(pool, namesake_ids, namesake_score),
                          extract=_extract(artist=artist, queries=[f"{artist} best songs"]),
                          metadata=meta)

    assert run.queries[0] == query and len(run.queries) == 2
    assert (f"ambiguous word: {query!r} is a well-known artist "
            f"({_MEASURED[artist][0]} listeners), artist scope kept") in caplog.text
    assert _THE_NOTE not in run.rank_input
    assert f"Исполнитель-запрос: {artist}" in run.rank_input
    assert "ambiguous_word" not in out.signals
    assert "ambiguous-word" not in run.trace.tags
    assert out.scope_artist == artist
    # метка [чужой?] на каждой одноимённой песне и ни на одной песне группы
    for vid in namesake_ids:
        (marked,) = _lines(run.rank_input, "video_id=" + vid)
        assert marked.endswith(" [чужой?]"), marked
    for vid, _title, _views in own_songs:
        assert "[чужой?]" not in _lines(run.rank_input, "video_id=" + vid)[0]
    # защита области: чужие песни выброшены или прижаты под все песни группы
    assert f"artist scope: {line}" in caplog.text
    kept = [c.video_id for c in out.candidates]
    own_kept = [vid for vid, _t, _v in own_songs if vid in kept]
    assert kept[:len(own_kept)] == own_kept
    assert out.candidates[out.best_index].video_id == own_songs[0][0]
    if line.startswith("dropped"):
        assert kept == own_kept
    else:
        assert kept[-1] in namesake_ids
        sunk = next(c for c in out.candidates if c.video_id in namesake_ids)
        assert sunk.score == pytest.approx(0.60)     # слабейшее совпадение 0.65 минус 0.05


# ════ 9. сквозной запуск: модель выбирает ════

async def test_search_lets_the_ranker_choose_the_song(bothub_client, caplog):
    """The prod query and pool, answer B: the song is the best candidate,
    the ranker was asked with the new line, the scope guard stood back."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B)

    assert out.need_clarify is False
    assert out.candidates[out.best_index].video_id == _SONG_ID
    assert out.candidates[out.best_index].score == pytest.approx(1.0)
    _mode_on(out, run, caplog)
    assert out.signals["ambiguous_word"]["video_id"] == _SONG_ID
    # защита области пропущена: совпадений шесть (порог выбрасывания пять),
    # она выбросила бы четыре чужие песни, а они остались в пуле
    assert len(out.candidates) == len(_PROD_ORDER)


async def test_search_keeps_the_models_artist_pick(bothub_client, caplog):
    """The same search with answer A (the model chose the artist anyway):
    no crash, the model's choice is final, the foreign songs stay in the
    pool instead of being dropped by the scope guard."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_A)

    assert out.need_clarify is False
    assert out.candidates[out.best_index].video_id == _SAVRSENA_ID
    assert out.candidates[out.best_index].score == pytest.approx(1.0)
    _mode_on(out, run, caplog)
    assert len(out.candidates) == len(_PROD_ORDER)


@pytest.mark.parametrize("case", ["on", "word-first", "famous"])
async def test_one_search_logs_one_decision_line(bothub_client, caplog, case):
    """One search writes exactly one «ambiguous word» decision line (and,
    when the word was missing from the queries, one line about putting it
    first, before the decision). The dashboards read these lines: a
    duplicated or a forgotten one is visible here."""
    if case == "famous":
        description, artist, listeners = "rush", "Rush", _MEASURED["Rush"][0]
        pool = _band_pool("Rush", _RUSH_SONGS, [_AYRA])
        answer = _band_answer(pool, {_AYRA_ID}, 0.0)
        queries = ["Rush", "Rush best songs"]
    else:
        description, artist, listeners = "valentino", "Valentino", _VALENTINO_LISTENERS
        pool, answer = _pool(), _ANSWER_B
        queries = ["Valentino songs"] if case == "word-first" else ["Valentino", "Valentino songs"]
    out, run = await _run(bothub_client, description, pool, answer,
                          extract=_extract(artist=artist, queries=queries),
                          metadata=_Meta(listeners))
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("ambiguous word")]
    decision = {
        "on": "ambiguous word: 'valentino' is both artist and song (24kGoldn - Valentino) -> ranker chooses",
        "word-first": "ambiguous word: 'valentino' is both artist and song (24kGoldn - Valentino) -> ranker chooses",
        "famous": "ambiguous word: 'rush' is a well-known artist (1886297 listeners), artist scope kept",
    }[case]
    expected = ([] if case != "word-first" else
                ["ambiguous word: 'valentino' is missing from the queries -> put first"]) + [decision]
    assert lines == expected


# ════ 10. выжившая мутация M17: у target заполнен трек ════

async def test_no_ambiguous_mode_when_the_target_has_a_track(bothub_client, caplog):
    """(the survived mutation M17 of the review) The word IS the artist
    and the foreign song IS in the pool, but LLM#1 filled target.track:
    this is an exact-track search. No dict, no note, no tag, and Last.fm
    is not asked."""
    meta = _Meta()
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(track="Savršena",
                                           queries=["Valentino Savršena"]),
                          metadata=meta)
    assert "ambiguous_word" not in out.signals
    assert _THE_NOTE not in run.rank_input
    assert "ambiguous-word" not in run.trace.tags
    assert out.scope_artist == ""
    assert meta.calls == []


# ════ 11. управление: у головы пула нет такой песни ════

async def test_control_keeps_the_scope_note_and_the_pool_guarantee(bothub_client, caplog):
    """«valentino» again, but neither foreign «Valentino» song is in the
    pool: the ranker gets the old note, and the scope guard demotes a
    foreign candidate the model scored above every song of the artist."""
    answer = [
        ("4Tz4Yky9MRA", 0.95, "чужой исполнитель с высокой оценкой"),
        (_SAVRSENA_ID, 0.90, "точное совпадение исполнителя, оригинал"),
        ("xZ9FUQmfUmE", 0.80, "точное совпадение исполнителя, оригинал"),
        ("Fcq0HU6As_c", 0.70, "исполнитель Valentino"),
        ("kgvdiWd3bck", 0.60, "исполнитель Valentino"),
    ]
    out, run = await _run(
        bothub_client, "valentino", _pool(without=(_SONG_ID, _OLLY_ID)), answer)

    _scope_kept(out, run, caplog)
    assert "artist scope: 4/8 candidates match 'Valentino'" in caplog.text
    # совпадений четыре, меньше порога выбрасывания: чужой лучший прижат
    # на 0.05 под слабейшим совпадением (0.60 - 0.05), слот уходит первой
    # песне исполнителя
    by_id = {c.video_id: c for c in out.candidates}
    assert len(out.candidates) == len(_PROD_ORDER) - 2
    assert by_id["4Tz4Yky9MRA"].score == pytest.approx(0.55)
    assert [c.video_id for c in out.candidates[:4]] == list(_ARTIST_IDS)
    assert out.candidates[out.best_index].video_id == _SAVRSENA_ID


# ════ 12. не-словарь signals (находка Н6) ════

@pytest.mark.parametrize("bad", [["en"], ("en",), "en"], ids=["list", "tuple", "str"])
async def test_non_dict_signals_in_the_extract_do_not_break_the_search(
        bothub_client, caplog, bad):
    """LLM#1 put a list (a tuple, a string) where the signals dict belongs.
    Before the fix the head died on `signals["scope_artist"] = ...`; now an
    empty dict is used, the line is logged, and the pipeline receives a
    dict (the ranker input has its Сигналы line)."""
    out, run = await _run(bothub_client, "valentino", _pool(), _ANSWER_B,
                          extract=_extract(signals=bad))
    assert isinstance(out.signals, dict)
    assert out.need_clarify is False and out.candidates
    assert (f"extract: signals is {type(bad).__name__}, not a dict -> "
            "an empty dict is used") in caplog.text
    assert _lines(run.rank_input, "Сигналы:") == ["Сигналы: —"]


async def test_non_dict_signals_do_not_break_a_search_without_a_scope(bothub_client, caplog):
    """The same garbage on a search that never enters the scope block (the
    target has a track): the head still hands the pipeline a dict, and the
    ranker input is built. (The scope block writes its own dict back into
    the extract, so the previous test alone does not prove it.)"""
    out, run = await _run(
        bothub_client, "valentino", _pool(), _ANSWER_B,
        extract=_extract(track="No Such Song", queries=["Valentino No Such Song"],
                         signals=["en"]))
    assert out.scope_artist == ""
    assert isinstance(out.signals, dict) and out.candidates
    assert "extract: signals is list, not a dict -> an empty dict is used" in caplog.text
    assert _lines(run.rank_input, "Сигналы:") == ["Сигналы: —"]


class _StubPipeline:
    """A pipeline stand-in: answers with the given SearchOut."""

    def __init__(self, out):
        self._out = out

    async def run(self, ctx):
        return self._out


def _stub_out(signals):
    cand = Candidate(_SAVRSENA_ID, "Valentino - Savršena", "Valentino", 175, 10 ** 6,
                     score=0.9)
    return SearchOut(intent="this_track", signals=signals, queries=["Valentino"],
                     assoc=[], candidates=[cand], best_index=0, confidence="high",
                     verdict="Valentino - Savršena",
                     target={"artist": "Valentino", "track": None})


@pytest.mark.parametrize("bad", [None, ["x"], "x"], ids=["none", "list", "str"])
async def test_non_dict_signals_from_a_pipeline_do_not_break_the_choke_point(
        bothub_client, caplog, bad):
    """A pipeline answered with something that is not a dict in signals
    (the stub stands for any pipeline that might). The choke point used to
    die on `out.signals.get(...)`; now it is an empty dict and one log
    line."""

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        return _extract()

    with patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        with patch("services.llm_search.route", return_value=_StubPipeline(_stub_out(bad))):
            out = await search_candidates("valentino", bothub_client)
    assert out.signals == {}
    assert out.candidates[out.best_index].video_id == _SAVRSENA_ID
    assert out.scope_artist == "Valentino"
    assert (f"pipeline returned {type(bad).__name__} in signals, not a dict -> "
            "an empty dict is used") in caplog.text
