"""Этап 2г (docs/web-pipeline-upgrade-plan.md, п.2г): канонизация
исполнителей саундтреков и чистка каналов в веб-сборке карточки.

web/pipeline.py зовёт движковые чистильщики ровно как бот в карточках
(bot/handler.py): clean_channel_name ДО каскада (чистый канал уходит и в
channel, и в uploader, плюс id), canonize_artist(meta.artist, meta.track,
metadata_svc) после живого resolve и на кеш-хитах; пустой ответ ничего не
меняет, сбой глотается. Движковые функции здесь мокаются на предсказуемое
значение: точка входа тестов - веб-слой (поля, порядок, пути кеша), сам
движок тестируется своими наборами. Без сети: resolve/album_tracks
замоканы, MusicBrainz молчит общей фикстурой conftest.
"""
import pytest

import web.pipeline as web_pipeline
from services.llm_search import Candidate
from services.metadata import MetaOut, MetadataService
from web.meta_cache import MetaCache

VID = "abc12345678"
OLD_VID = "old0000000A"


def _cand(channel="Pixies - Topic", title="Pixies - Where Is My Mind?",
          video_id=VID) -> Candidate:
    return Candidate(video_id, title, channel, 267, 10**6, 0.9,
                     source="youtube")


def _canon(monkeypatch, reply):
    """Подмена web.pipeline.canonize_artist (импортированное имя): пишет
    вызовы (artist, track, metadata_svc), отвечает reply (строка) или
    поднимает reply (исключение): предсказуемое значение без движка."""
    calls = []

    async def fake(artist, track, metadata_svc):
        calls.append((artist, track, metadata_svc))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(web_pipeline, "canonize_artist", fake)
    return calls


def _pipeline(monkeypatch) -> web_pipeline.WebPipeline:
    """WebPipeline офлайн (паттерн test_meta_cache._album_pipeline):
    ключи движка пусты до from_env, долговременный кеш выключен
    (None): проверяем живой путь сборки карточки."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    return web_pipeline.WebPipeline.from_env()


def _resolve(monkeypatch, meta_out, seen=None):
    """Подмена каскада: resolve всегда отвечает meta_out (или None);
    seen-словарь копит info-dictы вызовов (проверка чистки канала)."""

    async def fake_resolve(self, info, video_id):
        if seen is not None:
            seen.update(info)
            seen["_video_id"] = video_id
        return meta_out

    monkeypatch.setattr(MetadataService, "resolve", fake_resolve)


# ---------- чистка канала name_clean до каскада ----------

async def test_channel_cleaned_before_cascade(monkeypatch):
    """Канал чистится ДО каскада и уходит в оба поля (channel и uploader)
    плюс id: та же форма info, что у бота в ранней карточке: «Pixies
    Official» -> «Pixies», иначе Last.fm промахивается по мусорному суффиксу."""
    seen: dict = {}
    _resolve(monkeypatch, MetaOut(artist="Pixies", track="Where Is My Mind?"),
             seen)
    pipeline = _pipeline(monkeypatch)
    meta = await pipeline._card_meta(_cand(channel="Pixies Official"))
    assert seen["channel"] == "Pixies"
    assert seen["uploader"] == "Pixies"
    assert seen["title"] == "Pixies - Where Is My Mind?"
    assert seen["id"] == VID and seen["_video_id"] == VID
    assert meta.artist == "Pixies"
    await pipeline.aclose()


async def test_channel_none_feeds_unknown_artist(monkeypatch):
    """None-канал (SoundCloud-кандидат без канала и т.п.): name_clean
    отдаёт маркер «Unknown Artist» в channel и uploader: каскад по нему
    не ходит, обработки None отдельно не нужно (or "" как у бота)."""
    seen: dict = {}
    _resolve(monkeypatch, None, seen)
    pipeline = _pipeline(monkeypatch)
    assert await pipeline._card_meta(_cand(channel=None)) is None
    assert seen["channel"] == "Unknown Artist"
    assert seen["uploader"] == "Unknown Artist"
    await pipeline.aclose()


# ---------- канонизация саундтрек-исполнителя ----------

async def test_soundtrack_artist_canonized_live(monkeypatch):
    """Живой путь: сплит посадил фильм в слот артиста: canonize_artist
    (движок, замокан на «Pixies») подменяет артиста в карточке; вызов
    ровно ботовый: (meta.artist, meta.track, metadata_svc)."""
    _resolve(monkeypatch, MetaOut(artist="Fight Club (1999)",
                                  track="Where Is My Mind?",
                                  bio="Dust Brothers biography text"))
    calls = _canon(monkeypatch, "Pixies")
    pipeline = _pipeline(monkeypatch)
    meta, tracks, album_info = await pipeline._enrich_winner(_cand(), "en")
    card = web_pipeline._card_json(_cand(), meta, tracks, album_info)
    assert meta.artist == "Pixies"
    assert card["artist"] == "Pixies"
    assert card["bio"] == "Dust Brothers biography text"  # остальное живо
    assert len(calls) == 1
    assert calls[0][0] == "Fight Club (1999)"
    assert calls[0][1] == "Where Is My Mind?"
    assert calls[0][2] is pipeline._metadata
    await pipeline.aclose()


async def test_canonical_artist_written_to_meta_cache(monkeypatch, tmp_path):
    """Кеш хранит уже канонизированное: base в meta_track ложится с
    «Pixies» (канонизация ДО снапшота base, как put_track бота после
    canonize_artist); био L2 пишется под каноническим ключом."""
    _resolve(monkeypatch, MetaOut(artist="Fight Club (1999)",
                                  track="Where Is My Mind?",
                                  bio="Dust Brothers biography"))
    _canon(monkeypatch, "Pixies")
    pipeline = _pipeline(monkeypatch)
    cache = MetaCache(tmp_path)
    pipeline._meta = cache
    meta, _, _ = await pipeline._enrich_winner(_cand(), "en")
    assert meta.artist == "Pixies"
    got = await cache.get_track(VID)
    assert got["base"]["artist"] == "Pixies"
    assert got["base"]["track"] == "Where Is My Mind?"
    await cache.close()
    await pipeline.aclose()


async def test_cache_hit_canonizes_legacy_rows(monkeypatch, tmp_path):
    """Кеш-хит канонизируется при чтении (как бот в кеш-карточках): строка
    до этапа 2г с фильмом в артисте доканонизируется БЕЗ живого каскада
    (resolve подменён на AssertionError)."""
    _resolve(monkeypatch, None)  # живой путь не должен зваться
    calls = _canon(monkeypatch, "Pixies")
    pipeline = _pipeline(monkeypatch)
    cache = MetaCache(tmp_path)
    pipeline._meta = cache
    await cache.put_track(OLD_VID, {"artist": "Fight Club (1999)",
                                    "track": "Where Is My Mind?"}, None)
    meta, tracks, album_info = await pipeline._enrich_winner(
        _cand(video_id=OLD_VID), "en")
    assert meta.artist == "Pixies"
    assert tracks is None and album_info is None  # хит без album-источников
    card = web_pipeline._card_json(_cand(video_id=OLD_VID), meta,
                                   tracks, album_info)
    assert card["artist"] == "Pixies"
    assert len(calls) == 1
    assert calls[0][0] == "Fight Club (1999)"
    await cache.close()
    await pipeline.aclose()


async def test_canon_empty_or_failure_leaves_artist(monkeypatch):
    """Пустой ответ движка (обычный артист: быстрый путь без сети) и сбой
    canonize_artist ничего не меняют: артист каскада остаётся, карточка
    не падает (try/except c debug-логом, как у бота)."""
    film_meta = MetaOut(artist="Fight Club (1999)",
                        track="Where Is My Mind?")
    _resolve(monkeypatch, film_meta)
    for reply in ("", RuntimeError("lastfm unreachable")):
        _canon(monkeypatch, reply)
        pipeline = _pipeline(monkeypatch)
        meta, _, _ = await pipeline._enrich_winner(_cand(), "en")
        card = web_pipeline._card_json(_cand(), meta, None, None)
        assert meta.artist == "Fight Club (1999)"
        assert card["artist"] == "Fight Club (1999)"
        await pipeline.aclose()


# ---------- None-пути ----------

async def test_none_paths_do_not_crash(monkeypatch):
    """Каскад промолчал (None): канонизация пропускается, карточка
    собирается по фолбэкам; None-поля MetaOut проходят в вызов как есть
    (движок нормализует сам); None-кандидат: тихий пропуск."""
    _resolve(monkeypatch, None)
    calls = _canon(monkeypatch, "")
    pipeline = _pipeline(monkeypatch)

    meta, tracks, album_info = await pipeline._card_meta_cached(_cand())
    assert meta is None and tracks is None and album_info is None
    assert calls == []  # None-карточку не канонизируем
    card = web_pipeline._card_json(_cand(), None)
    assert card["artist"] == "Pixies"  # фолбэк: канал без «- Topic»
    assert card["bio"] == ""
    assert card["artwork_url"] == f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"

    m = MetaOut(artist=None, track=None)
    await pipeline._canon_card_artist(m, _cand())
    assert calls == [(None, None, pipeline._metadata)]
    assert m.artist is None  # пустой ответ движка ничего не подменил

    await pipeline._canon_card_artist(MetaOut(artist="A", track="B"), None)
    assert len(calls) == 1  # None-кандидат пропущен
    await pipeline.aclose()
