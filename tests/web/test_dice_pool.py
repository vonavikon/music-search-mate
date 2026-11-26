"""Кубик «Удиви меня» из готового списка (волна 35, web/dice_pool.py и
web/pipeline.py::_dice_from_pool).

Уровни проверки:
1. выбор трека: неизвестная фраза -> None; показанные пропускаются; когда
   показаны все, выбирается из всего списка; выбор равновероятный;
2. конвейер: включённая фраза отдаётся списком без движка, фраза без
   треков и мусорный номер -> обычный полный поиск; исключения «Не то»
   работают и для списка; карточку собирает штатное обогащение победителя;
   on_track уходит до обогащения; метрика растёт;
3. эндпоинты (/api/search и поток) проверяются в test_dice_api.py после
   проводки параметра в web/app.py.
"""
import types

import pytest

import web.metrics as web_metrics
import web.pipeline as web_pipeline
from web import dice_pool
from services.llm_search import SearchOut
from services.metadata import MetaOut, MetadataService


def _t(vid: str, artist: str, track: str) -> dict:
    return {"video_id": vid, "artist": artist, "track": track,
            "title": f"{artist} - {track} (Official Audio)",
            "channel": f"{artist} - Topic", "duration": 180, "views": 10}


POOL = {
    (1, "ru"): (_t("aaaaaaaaaa1", "Artist A", "Track One"),
                _t("aaaaaaaaaa2", "Artist B", "Track Two"),
                _t("aaaaaaaaaa3", "Artist C", "Track Three")),
    (1, "en"): (_t("cccccccccc1", "Artist D", "Track Four"),),
    (2, "en"): (_t("dddddddddd1", "Artist E", "Track Five"),),
}


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(dice_pool, "DICE_TRACKS",
                        {k: tuple(dict(t) for t in v) for k, v in POOL.items()})


@pytest.fixture
def engine(monkeypatch):
    """Подмена полного поиска движка (полная сигнатура)."""
    state = {"out": SearchOut(intent="this_track", signals={}, queries=["q"],
                              assoc=[], candidates=[], best_index=-1,
                              confidence="high"),
             "calls": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          restart_streak=0, on_progress=None,
                          metadata_svc=None, trace=None):
        state["calls"].append({"description": description})
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


def _pipe() -> web_pipeline.WebPipeline:
    """WebPipeline без тяжёлого __init__: для пути кубика нужны только
    счётчик бюджета и обогащение победителя; пустые ключи трассировки —
    чтобы проверка падения в полный поиск доходила до конца без Langfuse."""
    pipe = object.__new__(web_pipeline.WebPipeline)
    pipe._metadata = None
    pipe._bothub = None
    pipe._meta = None
    pipe._shared = None
    pipe._no_llm = False
    pipe._cfg = types.SimpleNamespace(bothub_api_key="", langfuse_public_key="",
                                      langfuse_secret_key="", langfuse_host="")
    pipe._usage = None
    pipe._budget = 0
    return pipe


# ---------- 1. выбор трека ----------

def test_pick_unknown_prompt_or_lang(pool):
    assert dice_pool.dice_pick(99, "ru") is None          # фразы нет в списке
    assert dice_pool.dice_pick(2, "ru") is None           # фраза есть, языка нет
    assert dice_pool.dice_pick("abc", "ru") is None       # мусор вместо номера
    assert dice_pool.dice_pick(None, "ru") is None
    assert dice_pool.dice_prompts("ru") == [1]
    assert dice_pool.dice_prompts("en") == [1, 2]


def test_pick_falls_back_to_russian_list(pool):
    """Неизвестный язык (мусор в lang) читает русский набор, не пустоту."""
    assert dice_pool.dice_pick(1, "fr")["video_id"].startswith("aaaaaaaaaa")


def test_pick_skips_shown_and_repeats_only_when_exhausted(pool):
    """Показанные не повторяются, пока есть непоказанные; когда показаны
    все, выбирается из всего списка."""
    seen = set()
    for _ in range(3):
        pick = dice_pool.dice_pick(1, "ru", seen)
        assert pick["video_id"] not in seen
        seen.add(pick["video_id"])
    assert seen == {"aaaaaaaaaa1", "aaaaaaaaaa2", "aaaaaaaaaa3"}
    assert dice_pool.dice_pick(1, "ru", seen)["video_id"] in seen
    assert dice_pool.dice_pick(1, "ru", ["", "  ", None, "мусор"])["video_id"]


def test_pick_is_uniform_across_tracks(pool):
    """Честный рандом: на длинной серии каждый трек выпадает."""
    counts = {"aaaaaaaaaa1": 0, "aaaaaaaaaa2": 0, "aaaaaaaaaa3": 0}
    for _ in range(600):
        counts[dice_pool.dice_pick(1, "ru")["video_id"]] += 1
    assert all(n > 120 for n in counts.values()), counts


def test_pick_returns_list_entry_unchanged(pool):
    """Возвращается запись списка целиком, с полями релиза."""
    pick = dice_pool.dice_pick(1, "en")
    assert pick["artist"] == "Artist D" and pick["track"] == "Track Four"
    assert pick["title"].endswith("(Official Audio)") and pick["duration"] == 180


# ---------- 2. конвейер ----------

async def test_dice_prompt_served_without_engine(pool, engine):
    pipe = _pipe()
    resp = await pipe.search("фраза кубика", dice_prompt=1)
    assert resp["status"] == "ok" and resp["dice_pool"] is True
    assert resp["dice_prompt"] == 1 and resp["intent"] == "surprise"
    assert resp["confidence"] == "medium" and resp["picks"] == []
    assert resp["card"]["video_id"].startswith("aaaaaaaaaa")
    assert "finalists" not in resp and "reasoning" not in resp
    assert engine["calls"] == []   # движок не вызывался


async def test_dice_uses_language(pool, engine):
    pipe = _pipe()
    ru = await pipe.search("фраза", lang="ru", dice_prompt=1)
    en = await pipe.search("phrase", lang="en", dice_prompt=1)
    assert ru["card"]["video_id"].startswith("aaaaaaaaaa")
    assert en["card"]["video_id"] == "cccccccccc1"


async def test_dice_respects_exclusions(pool, engine):
    """exclude («Не то» и история показов) убирает треки из выбора."""
    pipe = _pipe()
    resp = await pipe.search("фраза", exclude="aaaaaaaaaa1,aaaaaaaaaa2",
                             dice_prompt=1)
    assert resp["card"]["video_id"] == "aaaaaaaaaa3"


@pytest.mark.parametrize("prompt", [7, 0, -1, "abc", None])
async def test_dice_without_tracks_or_garbage_runs_full_search(
        pool, engine, prompt):
    """Фразы без треков и мусорный номер: честный полный поиск, не пустой
    ответ кубика и не ошибка."""
    pipe = _pipe()
    resp = await pipe.search("фраза", dice_prompt=prompt)
    assert "dice_pool" not in resp and resp["status"] == "empty"
    assert len(engine["calls"]) == 1
    assert await pipe._dice_from_pool(7, None, "ru", None) is None


async def test_dice_card_falls_back_to_release_names(pool, engine):
    """Каскад метаданных ничего не дал: карточка собирается из названия
    ролика, пометка «Official Audio» в ней не остаётся."""
    pipe = _pipe()
    resp = await pipe.search("phrase", lang="en", dice_prompt=1)   # en-набор: один трек
    card = resp["card"]
    assert card["video_id"] == "cccccccccc1"
    assert card["artist"] == "Artist D"
    assert "Track Four" in card["title"] and "Official" not in card["title"]
    assert card["duration"] == 180 and card["views"] == 10


async def test_dice_card_uses_cached_metadata(pool, engine, monkeypatch, tmp_path):
    """Есть запись в кеше карточки: исполнитель и альбом из неё."""
    from web.meta_cache import MetaCache

    async def _noop(artist, track, metadata_svc):
        return ""
    monkeypatch.setattr(web_pipeline, "canonize_artist", _noop)
    local = MetaCache(tmp_path)
    await local.put_track("cccccccccc1",
                          {"artist": "Artist D", "track": "Track Four",
                           "album": "Album Y"}, ["1", "2"])
    pipe = _pipe()
    pipe._meta = local
    resp = await pipe.search("phrase", lang="en", dice_prompt=1)
    assert resp["card"]["video_id"] == "cccccccccc1"
    assert resp["card"]["artist"] == "Artist D" and resp["card"]["album"] == "Album Y"
    await local.close()


async def test_dice_on_track_fires_before_enrichment(pool, engine, monkeypatch):
    order = []

    async def on_track(video_id, title):
        order.append(("track", video_id))

    async def fake_enrich(self, cand, lang, llm_on=True):
        order.append(("enrich", cand.video_id))
        return MetaOut(artist="Artist A", track="Track One"), None, None

    monkeypatch.setattr(web_pipeline.WebPipeline, "_enrich_winner", fake_enrich)
    pipe = _pipe()
    resp = await pipe.search("фраза", exclude="aaaaaaaaaa2,aaaaaaaaaa3",
                             dice_prompt=1, on_track=on_track)
    assert order == [("track", "aaaaaaaaaa1"), ("enrich", "aaaaaaaaaa1")]
    assert resp["card"]["video_id"] == "aaaaaaaaaa1"


async def test_dice_metric_and_search_latency_grow(pool, engine, monkeypatch):
    seen = {"dice": 0, "latency": []}
    monkeypatch.setattr(web_metrics, "observe_dice_pool_hit",
                        lambda: seen.__setitem__("dice", seen["dice"] + 1))
    monkeypatch.setattr(web_metrics, "observe_search_latency",
                        lambda intent, ms: seen["latency"].append(intent))
    pipe = _pipe()
    await pipe.search("фраза", dice_prompt=1)
    assert seen["dice"] == 1 and seen["latency"] == ["surprise"]
    await pipe.search("фраза", dice_prompt=7)   # полного поиска метка не касается
    assert seen["dice"] == 1 and seen["latency"] == ["surprise"]


async def test_dice_is_free_for_daily_budget(pool, engine):
    """Выдача из списка не расходует дневной бюджет поисков: счётчик читается
    (он нужен guard'у перевода био), слот не занимается."""
    calls = []

    class Usage:
        async def searches_today(self):
            calls.append("today")
            return 0

        async def incr_searches(self):
            calls.append("incr")

    pipe = _pipe()
    pipe._usage = Usage()
    pipe._budget = 10
    await pipe.search("фраза", dice_prompt=1)
    assert calls == ["today"]
