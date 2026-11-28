"""Похожее с условием: названные моделью треки ведут выдачу (28.11.2026).

Запрос владельца «что то в стиле ac dc но на русском»: LLM#1 назвал четыре
русских трека в association_candidates, а в YouTube отправил строки «артист +
жанр». Соседи AC/DC из Last.fm заняли три запроса из семи, их популярные
видео заполнили пул, и один и тот же запрос то находил русский трек, то
отвечал «нет треков на русском». Теперь запрос «артист + жанр» становится
запросом названного трека, а названные треки получают место в начале пула
(_wanted_survival): ранжир видит их при любых просмотрах соседей.

Проверки без сети, по образцу tests/test_similar_pipeline.py: BothubClient
чат подменён заглушкой, search_metadata подменён в services.llm_search."""
import pytest
from unittest.mock import patch

from services.llm_search import search_candidates
from services.pipelines.legacy import _fields_from_extract
from services.pipelines.similar import (
    lead_named_tracks,
    named_first,
    named_tracks,
    with_named_tracks,
)

pytestmark = pytest.mark.usefixtures("no_ytdlp_network")

ASSOC = [
    {"artist": "Ария", "track": "Улица Роз", "rationale": "русский хэви-метал"},
    {"artist": "Круиз", "track": "Крутится волчок", "rationale": "хард-рок"},
    {"artist": "Чёрный Кофе", "track": "Владимирская Русь", "rationale": "тяжёлый рок"},
    {"artist": "Парк Горького", "track": "Bang", "rationale": "хард-рок"},
]
GENERIC = ["Ария хард рок", "Круиз группа хард рок", "Чёрный Кофе рок", "Парк Горького Bang"]
NEIGHBORS = ["Airbourne", "Aerosmith", "Motörhead"]


def _extract(assoc=None, queries=None, reference=None):
    return {
        "intro": "Ищу: русскоязычный рок, похожий по звучанию на AC/DC.",
        "intent": "similar",
        "signals": {"language": "ru", "era": None, "vocal": "male", "genre": "hard rock", "mood": None},
        "target": {"artist": None, "track": None},
        "reference": reference or {"artist": "AC/DC", "track": None, "source": None, "original": None},
        "sonic": {"tempo": "быстрый", "instrumentation": "гитары", "dynamics": "громко", "vocal_timbre": "высокий"},
        "association_candidates": ASSOC if assoc is None else assoc,
        "queries": GENERIC if queries is None else queries,
    }


def _fields(extract=None):
    return _fields_from_extract(extract or _extract())


_WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
          "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee").split()


def _entry(i, views, title=None, channel=None, duration=240):
    """Заглушка видео; у популярных названия разные словами, а не номером:
    _norm_title сводит «Part 1» и «Part 10» к одному ключу."""
    return {"video_id": f"e{i}", "title": title or f"Hard Rock Anthem {_WORDS[i]}",
            "channel": channel or f"Band {_WORDS[i]}", "duration": duration, "views": views}


def _rank_ids(rank_user):
    """Порядок кандидатов, который увидел ранжир (строки «N. video_id=...»)."""
    return [line.split("video_id=")[1].split()[0] for line in rank_user.splitlines()
            if "video_id=" in line]


NAMED_RAW = [
    _entry(90, 5_000, "Ария - Улица Роз", "Ария - Topic"),
    _entry(91, 4_000, "Круиз - Крутится волчок (1981)", "Круиз"),
    _entry(92, 3_000, "Чёрный Кофе - Владимирская Русь", "Чёрный Кофе - Topic"),
    _entry(93, 2_000, "Парк Горького - Bang", "Парк Горького - Topic"),
]
POPULAR_RAW = [_entry(i, 900_000 - i * 1_000) for i in range(25)]


class _MetaSvc:
    """Соседи AC/DC знает Last.fm; трек не назван, поиска по треку нет."""

    _lastfm_key = "k"

    def __init__(self, neighbors=None):
        self._neighbors = NEIGHBORS if neighbors is None else neighbors
        self.calls = []

    async def track_search(self, track, limit=8):
        self.calls.append(("track_search", track))
        return []

    async def similar_artists(self, artist, limit=10):
        self.calls.append(("getSimilar", artist))
        return self._neighbors if artist.lower() == "ac/dc" else []


def _chat(captured, extract):
    async def fake_chat(system, user, max_tokens=None, trace=None, gen_name="llm", model=None):
        if gen_name == "llm-extract":
            return extract
        captured["rank_user"] = user
        return {"ranked": [{"video_id": "e0", "score": 0.9, "rationale": "похоже"},
                           {"video_id": "e1", "score": 0.5, "rationale": "дальше"}],
                "best_index": 0, "confidence": "high", "verdict": "Вот этот.",
                "need_clarify": False, "clarify_question": ""}
    return fake_chat


def _run(extract, raw, svc=None, **kwargs):
    captured = {}

    async def go(bothub_client):
        with patch.object(bothub_client, "chat_json", side_effect=_chat(captured, extract)):
            with patch("services.llm_search.search_metadata") as mock_yt:
                async def cap(queries, per_query=20, on_progress=None):
                    if per_query == 20:
                        captured["queries"] = list(queries)
                    return list(raw)
                mock_yt.side_effect = cap
                out = await search_candidates(
                    "что то в стиле ac dc но на русском", bothub_client,
                    metadata_svc=svc or _MetaSvc(), **kwargs)
        return out

    return captured, go


# ════ helpers ════

def test_named_tracks_are_pairs_without_the_reference():
    named = named_tracks(_fields(), {"artist": "AC/DC"})
    assert named == [("Ария", "Улица Роз"), ("Круиз", "Крутится волчок"),
                     ("Чёрный Кофе", "Владимирская Русь"), ("Парк Горького", "Bang")]


def test_named_tracks_drop_the_reference_and_duplicates():
    extract = _extract(assoc=[
        {"artist": "AC/DC", "track": "Back in Black"},
        {"artist": "Ария", "track": "Улица Роз"},
        {"artist": "ария", "track": "улица роз"},
        {"artist": "Чёрный Кофе", "track": ""},
        {"artist": "", "track": "Пластинка"},
        "не словарь",
    ], reference={"artist": "AC/DC", "track": "Highway to Hell"})
    named = named_tracks(_fields(extract), {"artist": "AC/DC"})
    assert named == [("Ария", "Улица Роз")]


def test_named_tracks_ban_the_reference_by_its_canonical_name():
    """Референс в extract написан с опечаткой, Last.fm вернул канон: песни
    референса не становятся запросами. Латинское написание имени детектор
    ключей не узнаёт, такой кандидат топит запрет референса в хвосте
    ранжира (по каноническому артисту)."""
    extract = _extract(assoc=[{"artist": "Ария", "track": "Потерянный рай"},
                              {"artist": "Круиз", "track": "Крутится волчок"}],
                       reference={"artist": "Ариа", "track": None})
    assert named_tracks(_fields(extract), {"artist": "Ария"}) == [("Круиз", "Крутится волчок")]


def test_generic_artist_query_becomes_the_named_track_one_for_one():
    queries = NEIGHBORS + GENERIC
    assert with_named_tracks(queries, named_tracks(_fields(), {"artist": "AC/DC"})) == [
        "Airbourne", "Aerosmith", "Motörhead",
        "Ария - Улица Роз", "Круиз - Крутится волчок",
        "Чёрный Кофе - Владимирская Русь", "Парк Горького Bang",
    ]


def test_queries_that_already_name_tracks_and_neighbors_stay():
    """Модель уже дала конкретные треки: список не меняется ни на букву."""
    specific = ["Ария Улица Роз", "Круиз Крутится волчок", "Чёрный Кофе Владимирская Русь"]
    named = named_tracks(_fields(), {"artist": "AC/DC"})
    assert with_named_tracks(NEIGHBORS + specific, named) == NEIGHBORS + specific
    assert with_named_tracks(["Airbourne", "Ария", "hard rock russian"], named) == [
        "Airbourne", "Ария", "hard rock russian"]


def test_dollar_sign_in_an_artist_name_is_spelled_out_on_both_sides():
    """Ty Dolla $ign: _ref_key роняет «$», а модель в запросе пишет имя
    буквами. Обе стороны нормируются одинаково: запрос узнаётся как
    названный трек, загрузка «Ty Dolla $ign - Or Nah» узнаётся в пуле."""
    named = [("Ty Dolla $ign", "Or Nah")]
    assert with_named_tracks(["Ty Dolla $ign west coast"], named) == ["Ty Dolla $ign - Or Nah"]
    assert named_first(["The Game All Eyez", "Ty Dolla Sign Or Nah"], ["YG"], named) == [
        "Ty Dolla Sign Or Nah", "YG", "The Game All Eyez"]
    raw = POPULAR_RAW + [_entry(90, 300, "Ty Dolla $ign - Or Nah (feat. ...) [Official Video]", "TyDolla$ign")]
    out = lead_named_tracks(raw, _top20(raw), named)
    assert out[0]["video_id"] == "e90"


def test_named_track_queries_go_before_the_neighbors_three_at_most():
    """Реально выполняются первые запросы списка: треки вперёд, не больше
    трёх, за ними соседи, потом остаток запросов LLM#1. Без соседей порядок
    LLM#1 не трогают: переставлять нечего."""
    llm = ["Airbourne хард рок", "Camouflage The Great Commandment",
           "Mesh Trust You", "Iris Annie Would I Lie to You", "Red Flag Russian Radio"]
    named = [("Camouflage", "The Great Commandment"), ("Mesh", "Trust You"),
             ("Iris", "Annie Would I Lie to You"), ("Red Flag", "Russian Radio")]
    assert named_first(llm, ["Dave Gahan", "Recoil"], named) == [
        "Camouflage The Great Commandment", "Mesh Trust You", "Iris Annie Would I Lie to You",
        "Dave Gahan", "Recoil", "Airbourne хард рок", "Red Flag Russian Radio"]
    # один запрос не называют дважды, соседи с именем названного артиста остаются соседями
    assert named_first(["Кино Пачка сигарет"], ["Кино", "ДДТ"], [("Кино", "Пачка сигарет")]) == [
        "Кино Пачка сигарет", "Кино", "ДДТ"]


def test_second_generic_query_of_one_artist_stays_when_one_track_is_named():
    named = [("Кино", "Пачка сигарет")]
    assert with_named_tracks(["Кино грустная песня", "Кино рок"], named) == [
        "Кино - Пачка сигарет", "Кино рок"]


def _top20(raw):
    from services.llm_search import _filter_candidates
    return _filter_candidates(list(raw), target_n=20)


def test_one_upload_per_named_track_leads_the_rest_keep_their_order():
    """Четыре загрузки одной песни не занимают весь авангард: ведёт одна,
    студийная и с большими просмотрами; у второй названной песни своё место."""
    raw = POPULAR_RAW + [
        _entry(90, 5_000, "Ария - Улица Роз (cover by ПМЖ-77)", "ПМЖ-77"),
        _entry(91, 6_000, "АРИЯ — Улица Роз (LIVE 2025)", "AriaRussia"),
        _entry(92, 4_000, "АРИЯ — Улица Роз (1988)", "AriaRussia"),
        _entry(93, 7_000, "Ария - Улица роз (HD)", "фанат"),
        _entry(94, 3_000, "Круиз - Крутится волчок (Версия 1982 г.)", "volga9478"),
    ]
    out = lead_named_tracks(raw, _top20(raw), named_tracks(_fields(), {"artist": "AC/DC"}))
    assert [c["video_id"] for c in out[:2]] == ["e93", "e94"]
    assert [c["video_id"] for c in out[2:]] == [c["video_id"] for c in _top20(raw)]
    assert out[1]["is_noise"] is False


def test_plain_upload_wins_over_a_version_with_extra_words():
    """«Extended Dance Mix» не считается шумом, но это не та запись:
    обычная загрузка ведёт, даже если у микса больше просмотров."""
    raw = POPULAR_RAW + [
        _entry(90, 9_000_000, "Camouflage - The Great Commandment (Extended Dance Mix)", "x"),
        _entry(91, 800, "The Great Commandment", "Camouflage - Topic"),
        _entry(92, 700, "Camouflage - The Great Commandment", "Camouflage"),
    ]
    out = lead_named_tracks(raw, _top20(raw), [("Camouflage", "The Great Commandment")])
    assert out[0]["video_id"] == "e91"


def test_bare_track_title_counts_only_next_to_the_artist():
    """«Улица роз» в исполнении другого артиста с 9 млн просмотров не
    поднимается (дальше в пуле она идёт там, куда её ставят просмотры); та
    же песня на канале «Ария - Topic» поднимается."""
    raw = POPULAR_RAW + [
        _entry(90, 9_000_000, "Улица роз", "Silantiy Barsukov"),
        _entry(91, 500, "Улица Роз", "Ария - Topic"),
        _entry(92, 800, "Крутится волчок", "Круиз - Topic"),
    ]
    named = named_tracks(_fields(), {"artist": "AC/DC"})
    out = lead_named_tracks(raw, _top20(raw), named)
    assert [c["video_id"] for c in out[:2]] == ["e91", "e92"]


def test_short_track_title_needs_the_full_key():
    """Песня «Bang»: чужое видео с одним этим словом не подходит."""
    raw = POPULAR_RAW + [
        _entry(90, 9_000_000, "Bang", "Other Singer"),
        _entry(91, 400, "Парк Горького - Bang", "Парк Горького - Topic"),
    ]
    named = [("Парк Горького", "Bang")]
    out = lead_named_tracks(raw, _top20(raw), named)
    assert [c["video_id"] for c in out[:1]] == ["e91"]


def test_clip_trailer_and_noise_flags():
    """30-секундный фрагмент и трейлер не поднимаются; кавер поднимается,
    когда другого нет, и помечен как шум, как это делает сам фильтр."""
    raw = POPULAR_RAW + [
        _entry(90, 9_000_000, "Ария - Улица Роз (фрагмент)", "фанат", duration=30),
        _entry(91, 8_000_000, "Ария - Улица Роз (Official Trailer)", "Movie Trailers"),
        _entry(92, 300, "Ария - Улица Роз (karaoke)", "фанат"),
    ]
    out = lead_named_tracks(raw, _top20(raw), [("Ария", "Улица Роз")])
    assert [c["video_id"] for c in out[:1]] == ["e92"]
    assert out[0]["is_noise"] is True


def test_nothing_matches_leaves_the_pool_as_it_was():
    raw = POPULAR_RAW + [_entry(90, 5_000, "Совсем другая песня", "Кто-то")]
    filtered = _top20(raw)
    assert lead_named_tracks(raw, filtered, [("Ария", "Улица Роз")]) is filtered


# ════ e2e ════

@pytest.mark.asyncio
async def test_named_tracks_reach_the_ranker_under_a_condition(bothub_client):
    """Четыре названных трека с маленькими просмотрами против 25 популярных
    видео соседей: без гарантии их нет и в пуле из 20. Теперь они в начале,
    ранжир видит их первыми, запросы к YouTube называет их."""
    captured, go = _run(_extract(), POPULAR_RAW + NAMED_RAW)
    out = await go(bothub_client)

    assert captured["queries"] == [
        "Ария - Улица Роз", "Круиз - Крутится волчок",
        "Чёрный Кофе - Владимирская Русь",
        "Airbourne", "Aerosmith", "Motörhead", "Парк Горького Bang",
    ]
    assert _rank_ids(captured["rank_user"])[:4] == ["e90", "e91", "e92", "e93"]
    # названные подняты из raw в начало (4 перед прежними 20): ранжир видит
    # их и шесть популярных, а не десять популярных
    assert len(out.candidates) == 24


@pytest.mark.asyncio
async def test_pool_is_untouched_without_named_tracks(bothub_client):
    """Без association_candidates поток прежний: пул по просмотрам, запросы
    LLM#1 как есть."""
    extract = _extract(assoc=[], queries=["Ария хард рок", "Круиз группа хард рок"])
    captured, go = _run(extract, POPULAR_RAW + NAMED_RAW)
    out = await go(bothub_client)
    assert captured["queries"] == NEIGHBORS + ["Ария хард рок", "Круиз группа хард рок"]
    assert _rank_ids(captured["rank_user"])[:4] == ["e0", "e1", "e2", "e3"]
    assert "Улица Роз" not in captured["rank_user"]
    assert len(out.candidates) == 20


@pytest.mark.asyncio
async def test_descriptor_reference_keeps_the_old_flow(bothub_client):
    """«как moby blues»: ответ это блюзовые треки самого Moby, кандидаты
    «похожих» не выдвигаются."""
    extract = _extract(
        assoc=[{"artist": "The Black Keys", "track": "The Lengths"}],
        queries=["Moby Natural Blues", "Moby Honey"],
        reference={"artist": "Moby", "track": "blues", "source": None, "original": None})
    raw = [_entry(80, 9_000, "Moby - Natural Blues", "Moby - Topic"),
           _entry(81, 8_000, "The Black Keys - The Lengths", "The Black Keys - Topic")] + POPULAR_RAW
    captured, go = _run(extract, raw, svc=_MetaSvc(neighbors=[]))
    out = await go(bothub_client)
    assert captured["queries"] == ["Moby Natural Blues", "Moby Honey"]
    assert out.candidates[0].video_id == "e0"


@pytest.mark.asyncio
async def test_rejected_named_track_does_not_return(bothub_client):
    """После «Не то» на названный трек его запрос снят защитой от эха, сам
    трек исключён по названию, остальные названные ведут."""
    captured, go = _run(
        _extract(), POPULAR_RAW + NAMED_RAW,
        excluded_titles={"Ария - Улица Роз"}, restart_streak=0)
    out = await go(bothub_client)
    assert "Ария - Улица Роз" not in captured["queries"]
    assert "Круиз - Крутится волчок" in captured["queries"]
    assert "e90" not in [c.video_id for c in out.candidates]
    assert _rank_ids(captured["rank_user"])[:3] == ["e91", "e92", "e93"]
