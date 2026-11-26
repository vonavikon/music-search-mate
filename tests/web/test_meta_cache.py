"""Юнит-тесты долговременного кеша метаданных (web/meta_cache.py, волна 28).

Без сети и без приложения: MetaCache пишет в tmp_path (общий conftest
уводит WEB_DATA_DIR, но этим тестам достаточно собственного каталога —
путь к базе кеш строит сам из data_dir). Сырые строки (last_seen/hits)
проверяются вторым aiosqlite-соединением: WAL разрешает читателя и
писателя при открытом соединении кеша (как test_search_cache.py).
Каждый тест создаёт экземпляры с ЯВНЫМИ ttl/cap: env машины
(META_CACHE_TTL_DAYS и пр.) не должен влиять на проверки.
"""
import asyncio
import os
import time

import aiosqlite

import web.pipeline as web_pipeline
from services.llm_search import Candidate
from services.metadata import MetaOut, MetadataService
from web.meta_cache import MetaCache, normalize_key

DB_NAME = "meta-cache.db"
DAY = 86400.0


def _db_path(tmp_path) -> str:
    return str(tmp_path / DB_NAME)


def _cache(tmp_path, **kw) -> MetaCache:
    kw.setdefault("ttl_days", 360)
    kw.setdefault("lyrics_neg_ttl_days", 45)
    return MetaCache(tmp_path, **kw)


async def _exec(tmp_path, sql: str, params=()) -> None:
    """Прямая запись в таблицы кеша (подмена last_seen в тестах TTL/LRU)."""
    async with aiosqlite.connect(_db_path(tmp_path)) as db:
        await db.execute(sql, params)
        await db.commit()


async def _fetchone(tmp_path, sql: str, params=()):
    async with aiosqlite.connect(_db_path(tmp_path)) as db:
        async with db.execute(sql, params) as cur:
            return await cur.fetchone()


def _run(coro):
    return asyncio.run(coro)


# ---------- 1. roundtrip по всем четырём таблицам ----------

def test_put_get_roundtrip_all_tables(tmp_path):
    """put/get по meta_track / meta_artist / meta_fact / meta_lyrics:
    значения возвращаются дословно; био бывает ЧАСТИЧНЫМ (только ru);
    негативная лирика (provider='none') — честный хит без текста."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        base = {"title": "One", "artist": "Metallica", "channel":
                "Metallica - Topic", "duration": 267, "views": 10**8,
                "year": 1988, "album": "...And Justice for All",
                "artwork_url": "https://i.ytimg.com/x.jpg"}
        tracks = [{"n": 1, "t": "Blackened", "d": 296},
                  {"n": 2, "t": "One", "d": 267}]
        await cache.put_track("dQw4w9WgXcQ", base, tracks)
        got = await cache.get_track("dQw4w9WgXcQ")
        assert got == {"base": base, "tracks": tracks, "plays": 0}
        # без треклиста: tracks NULL в базе -> None в ответе
        await cache.put_track("plain000000", {"title": "Single"})
        assert (await cache.get_track("plain000000"))["tracks"] is None
        assert await cache.get_track("ghost0000000") is None

        # био: сначала только ru (перевод куплен, оригинала нет)
        await cache.put_bio("Кино", "ru", "Группа из Ленинграда")
        assert await cache.get_bio("Кино") == {"en": None,
                                               "ru": "Группа из Ленинграда"}
        # ключ нормализуется: другой регистр дописывает второй язык
        await cache.put_bio("КИНО", "en", "Soviet rock band")
        assert await cache.get_bio("кино ") == {"en": "Soviet rock band",
                                                "ru": "Группа из Ленинграда"}
        assert await cache.get_bio("Нет такого") is None

        # факт: ключ нормализован, языки раздельны
        await cache.put_fact("Metallica", "One", "ru", "«One» 1988 года")
        assert await cache.get_fact("metallica", "one", "ru") == "«One» 1988 года"
        assert await cache.get_fact("Metallica", "One", "en") is None

        # лирика: позитивная (synced + plain) и негативная (нет текста)
        await cache.put_lyrics("Metallica", "One", "[00:12.50] строка",
                               "строка", duration_sec=267)
        lyr = await cache.get_lyrics("Metallica", "One")
        assert lyr == {"synced": "[00:12.50] строка", "plain": "строка",
                       "provider": "lrclib", "created_ts": lyr["created_ts"]}
        assert isinstance(lyr["created_ts"], float)
        await cache.put_lyrics("Nirvana", "Polly", None, None,
                               provider="none")
        neg = await cache.get_lyrics("Nirvana", "Polly")
        assert neg == {"synced": None, "plain": None, "provider": "none",
                       "created_ts": neg["created_ts"]}
        assert await cache.get_lyrics("Nirvana", "About a Girl") is None
        await cache.close()

    _run(flow())


# ---------- 2. put_track с tracks=None ----------

def test_put_track_tracks_none_keeps_tracklist(tmp_path):
    """tracks=None — частичное обновление: треклист не трогаем, base
    перезаписываем; явный [] затирает; plays переживает put."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        await cache.put_track("v1", {"title": "Альбом"},
                              [{"n": 1, "t": "A", "d": 100}])
        await cache.put_track("v1", {"title": "Альбом v2"}, None)
        got = await cache.get_track("v1")
        assert got["base"] == {"title": "Альбом v2"}
        assert got["tracks"] == [{"n": 1, "t": "A", "d": 100}]
        assert await cache.bump_plays("v1") == 1
        await cache.put_track("v1", {"title": "Альбом v3"})
        got = await cache.get_track("v1")
        assert got["plays"] == 1          # счётчик дороже свежего JSON
        assert got["tracks"] == [{"n": 1, "t": "A", "d": 100}]
        await cache.put_track("v1", {"title": "Сингл"}, [])  # явный пустой
        assert (await cache.get_track("v1"))["tracks"] == []
        await cache.close()

    _run(flow())


# ---------- 3. TTL: общий 360, негативная лирика 45 ----------

def test_ttl_expired_rows_removed(tmp_path):
    """Старение подменой last_seen напрямую в базе: просроченные удаляются
    и лениво при get (точечная ветка), и стартовой чисткой init() нового
    экземпляра; негативная лирика живёт по своему TTL (45), обычная — 360."""
    cache = _cache(tmp_path)  # ttl_days=360, lyrics_neg_ttl_days=45

    async def flow():
        await cache.init()
        await cache.put_track("v1", {"title": "T"})
        await cache.put_bio("Metallica", "en", "bio")
        await cache.put_fact("Metallica", "One", "ru", "факт")
        await cache.put_lyrics("Metallica", "One", "[00:01] l", "l")
        await cache.put_lyrics("Nirvana", "Polly", None, None, "none")

        now = time.time()
        old, mid = now - 361 * DAY, now - 46 * DAY
        await _exec(tmp_path, "UPDATE meta_track SET last_seen=?", (old,))
        await _exec(tmp_path, "UPDATE meta_artist SET last_seen=?", (old,))
        await _exec(tmp_path, "UPDATE meta_fact SET last_seen=?", (old,))
        await _exec(tmp_path,
                    "UPDATE meta_lyrics SET last_seen=? WHERE provider<>'none'",
                    (mid,))
        await _exec(tmp_path,
                    "UPDATE meta_lyrics SET last_seen=? WHERE provider='none'",
                    (mid,))

        # ленивая ветка get: точечная просрочка — промах + удаление строки
        assert await cache.get_track("v1") is None
        assert await cache.get_lyrics("Nirvana", "Polly") is None
        # 46 дней < 360: позитивная лирика жива
        assert (await cache.get_lyrics("Metallica", "One"))["plain"] == "l"
        await cache.close()

        # стартовая чистка init() нового экземпляра сносит остальное старьё
        cache2 = _cache(tmp_path)
        await cache2.init()
        st = await cache2.stats()
        got_bio = await cache2.get_bio("Metallica")
        got_lyr = await cache2.get_lyrics("Metallica", "One")
        await cache2.close()
        return st, got_bio, got_lyr

    st, got_bio, got_lyr = _run(flow())
    assert st["entries"]["meta_track"] == 0   # удалён ленивым get
    assert st["entries"]["meta_artist"] == 0  # удалён стартовой чисткой
    assert st["entries"]["meta_fact"] == 0
    assert st["entries"]["meta_lyrics"] == 1  # негативная снесена, позитив жив
    assert got_bio is None
    assert got_lyr is not None and got_lyr["plain"] == "l"


# ---------- 4. LRU-потолок ----------

def test_ceiling_lru_shrinks_db_and_keeps_fresh(tmp_path):
    """Маленький MAX_BYTES + много старых записей: при записи база
    ужалась ниже 80% потолка, строки моложе 7 дней выжили, старые снесены."""
    cap = 192 * 1024
    cache = _cache(tmp_path, max_bytes=cap)

    async def flow():
        await cache.init()
        pad = "x" * 900
        old = time.time() - 8 * DAY
        for i in range(500):  # ~0.5МБ — потолок 192КБ пробит давно
            await cache.put_track(f"old{i:04d}", {"title": f"t{i}", "pad": pad})
        # всё написанное стареет напрямую (моложе 7 дней ничего нет)
        await _exec(tmp_path,
                    "UPDATE meta_track SET last_seen=? WHERE video_id LIKE 'old%'",
                    (old,))
        # свежие записи: LRU их трогать не имеет права
        for i in range(5):
            await cache.put_track(f"new{i}", {"title": f"new{i}", "pad": pad})
        st = await cache.stats()
        old_left = await _fetchone(
            tmp_path, "SELECT COUNT(*) FROM meta_track "
            "WHERE video_id LIKE 'old%'")
        fresh = await cache.get_track("new4")
        await cache.close()
        return st, old_left, fresh

    st, old_left, fresh = _run(flow())
    assert old_left[0] == 0            # старьё снесено пачками
    assert st["entries"]["meta_track"] == 5
    assert fresh is not None and fresh["base"]["title"] == "new4"
    # база ужалась: главный файл ниже 90% потолка (после VACUUM — сильно ниже)
    assert os.path.getsize(_db_path(tmp_path)) < cap * 0.9
    assert st["bytes"] < cap * 0.9


# ---------- 5. hits / last_seen растут при get ----------

def test_hits_and_last_seen_grow_on_get(tmp_path):
    """Каждый get продлевает last_seen и (где колонка есть) растит hits —
    популярное живёт дальше TTL/LRU-чисток."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        await cache.put_track("v1", {"title": "T"}, [{"n": 1, "t": "A", "d": 1}])
        await cache.put_bio("Metallica", "en", "b")
        await cache.put_fact("Metallica", "One", "ru", "f")
        t0 = await _fetchone(tmp_path,
                             "SELECT hits, last_seen FROM meta_track")
        b0 = await _fetchone(tmp_path, "SELECT hits FROM meta_artist")
        f0 = await _fetchone(tmp_path, "SELECT last_seen FROM meta_fact")
        await asyncio.sleep(0.02)
        await cache.get_track("v1")
        await cache.get_track("v1")
        await cache.get_bio("Metallica")
        await cache.get_fact("Metallica", "One", "ru")
        t1 = await _fetchone(tmp_path,
                             "SELECT hits, last_seen FROM meta_track")
        b1 = await _fetchone(tmp_path, "SELECT hits FROM meta_artist")
        f1 = await _fetchone(tmp_path, "SELECT last_seen FROM meta_fact")
        await cache.close()
        return (t0, b0, f0, t1, b1, f1)

    t0, b0, f0, t1, b1, f1 = _run(flow())
    assert t0 == (0, t0[1])
    assert t1[0] == 2            # hits: +1 на каждый get
    assert t1[1] > t0[1]         # last_seen продлён
    assert (b0[0], b1[0]) == (0, 1)
    assert f1[0] > f0[0]         # у фактов колонки hits нет — только last_seen


# ---------- 6. bump_plays / top_played ----------

def test_bump_plays_and_top_played(tmp_path):
    """plays++ возвращает новое значение; top_played — по убыванию, без
    нулевых; bump неизвестного видео — 0 и без создания строки."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        for vid in ("a", "b", "c"):
            await cache.put_track(vid, {"title": vid})
        first = await cache.bump_plays("a")
        second = await cache.bump_plays("a")
        b = await cache.bump_plays("b")
        ghost = await cache.bump_plays("ghost")
        top2 = await cache.top_played(2)
        top_all = await cache.top_played()
        got = await cache.get_track("a")
        rows = await _fetchone(tmp_path,
                               "SELECT COUNT(*) FROM meta_track "
                               "WHERE video_id='ghost'")
        await cache.close()
        return first, second, b, ghost, top2, top_all, got, rows

    first, second, b, ghost, top2, top_all, got, rows = _run(flow())
    assert (first, second, b) == (1, 2, 1)
    assert ghost == 0 and rows[0] == 0    # строки-призраки не создаются
    assert top2 == [("a", 2), ("b", 1)]
    assert ("c", 0) not in top_all        # нулевые неинтересны
    assert got["plays"] == 2


# ---------- 7. normalize_key ----------

def test_normalize_key_variants():
    """NFKC + casefold + strip + сжатие пробелов: поверхностные варианты
    записи сходятся в один ключ."""
    assert normalize_key("  Metallica  ") == "metallica"
    # полноразрядные формы (NFKC): «Ｍｅｔａｌｌｉｃａ» == «metallica»
    assert normalize_key("Ｍｅｔａｌｌｉｃａ") == normalize_key("Metallica")
    # композиция диакритики: e + акут == é
    assert normalize_key("Cafe\u0301") == normalize_key("café")
    # внутренние пробелы любого рода сжимаются в один
    assert normalize_key("Rage\t Against  the\nMachine") == \
        normalize_key("rage against the machine")
    assert normalize_key("КИНО") == "кино"   # кириллица складывается тоже


# ---------- 8. конкурентные записи ----------

def test_concurrent_puts_do_not_break_db(tmp_path):
    """Несколько задач пишут одновременно (одиночное aiosqlite-соединение
    сериализует операции в своём потоке): ни одна запись не теряется,
    upsert одного ключа из разных задач оставляет валидную строку."""
    cache = _cache(tmp_path, max_bytes=100 * 1024 ** 3)  # потолок не мешает

    async def worker(n: int) -> bool:
        for i in range(20):
            await cache.put_track(f"v{n}_{i}", {"title": f"t{n}/{i}", "i": i})
            await cache.put_bio(f"Artist {n}", "en", f"bio {n}")
            await cache.put_bio(f"ARTIST  {n}", "ru", f"био {n}")
            if i % 5 == 0:
                await cache.put_fact(f"Artist {n}", f"Track {i}", "ru", "факт")
        return True

    async def flow():
        await cache.init()
        ok = await asyncio.gather(*(worker(n) for n in range(6)))
        # гонка upsert на один и тот же video_id из разных задач
        await asyncio.gather(*(cache.put_track("shared", {"title": f"u{n}"})
                               for n in range(6)))
        st = await cache.stats()
        shared = await cache.get_track("shared")
        bio = await cache.get_bio("artist 3")
        await cache.close()
        return ok, st, shared, bio

    ok, st, shared, bio = _run(flow())
    assert all(ok)
    assert st["entries"]["meta_track"] == 6 * 20 + 1
    assert st["entries"]["meta_artist"] == 6          # ключи схлопнулись
    assert st["entries"]["meta_fact"] == 6 * 4        # i=0,5,10,15
    assert shared is not None and shared["base"]["title"].startswith("u")
    assert bio == {"en": "bio 3", "ru": "био 3"}


# ---------- stats ----------

def test_stats_entries_and_bytes(tmp_path):
    """stats(): counts по таблицам + честный размер файла базы (после
    чекпойнта WAL), файл существует и ненулевой."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        await cache.put_track("v1", {"title": "T", "pad": "y" * 500})
        await cache.put_bio("A", "en", "bio")
        st = await cache.stats()
        await cache.close()
        return st

    st = _run(flow())
    assert st["entries"]["meta_track"] == 1
    assert st["entries"]["meta_artist"] == 1
    assert st["entries"]["meta_fact"] == 0
    assert st["entries"]["meta_lyrics"] == 0
    assert isinstance(st["bytes"], int) and st["bytes"] > 0
    assert st["bytes"] == os.path.getsize(_db_path(tmp_path))


# ---------- в.33, п.6: album_label / album_tracks_total ----------

def test_track_album_fields_roundtrip_and_legacy_rows(tmp_path):
    """в.33, п.6: расширенные поля альбома живут в base_json БЕЗ миграции
    схемы (старые строки просто без полей): put -> get возвращает их
    дословно; запись до в.33 читается .get()-ом — None, ничего не падает."""
    cache = _cache(tmp_path)

    async def flow():
        await cache.init()
        await cache.put_track("v1", {"artist": "Metallica",
                                     "album": "Master of Puppets",
                                     "album_label": "Elektra Records",
                                     "album_tracks_total": 8})
        got = await cache.get_track("v1")
        assert got["base"]["album_label"] == "Elektra Records"
        assert got["base"]["album_tracks_total"] == 8
        # старая (до в.33) запись: полей нет — .get() молча даёт None
        await cache.put_track("old1", {"artist": "Metallica",
                                       "album": "Ride the Lightning"})
        old = await cache.get_track("old1")
        assert old["base"].get("album_label") is None
        assert old["base"].get("album_tracks_total") is None
        await cache.close()

    _run(flow())


def _album_cand() -> Candidate:
    """Кандидат-победитель для хелперов пайплайна (как test_album_tracks.py)."""
    return Candidate("abc12345678", "Metallica - Master of Puppets",
                     "Metallica - Topic", 515, 1000, 0.9, source="youtube")


def _album_pipeline(monkeypatch, tmp_path, mb, lfm_tracks):
    """WebPipeline без сети (паттерн фикстур test_album_tracks.py): каскад
    resolve / Last.fm album_tracks / MusicBrainz _mb_release_info замоканы,
    долговременный кеш — реальный MetaCache в tmp_path: после первого захода
    карточка выходит из него же (проверка повтора без переспроса MB)."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")

    async def fake_resolve(self, info, video_id):
        return MetaOut(artist="Metallica", track="Master of Puppets",
                       album="Master of Puppets", year="1986",
                       bio="Американская трэш-метал-группа.",
                       artwork_url="https://itunes/x600.jpg")

    async def fake_album_tracks(self, artist, album):
        return list(lfm_tracks)

    monkeypatch.setattr(MetadataService, "resolve", fake_resolve)
    monkeypatch.setattr(MetadataService, "album_tracks", fake_album_tracks)
    monkeypatch.setattr(web_pipeline, "_mb_release_info", mb)
    pipeline = web_pipeline.WebPipeline.from_env()
    cache = MetaCache(tmp_path)
    pipeline._meta = cache
    return pipeline, cache


def test_pipeline_album_info_from_mb_and_cache(tmp_path, monkeypatch):
    """в.33, п.6: живой путь — лейбл из MusicBrainz, «всего треков» — len
    ПОЛНОГО трек-листа Last.fm (MB-число только фолбэк; панель карточки
    режется до 15, total — честные все треки альбома); поля пишутся в кеш
    ОДНИМ put_track с base; повторный заход — кеш-хит: поля из base_json,
    MusicBrainz не переспрашивается (label уже в кеше)."""
    state = {"mb_calls": 0}

    async def fake_mb(artist, album):
        state["mb_calls"] += 1
        assert (artist, album) == ("Metallica", "Master of Puppets")
        return "Elektra Records", 9  # проигрывает живому len(raw)=20

    lfm = [{"rank": i, "name": f"Track {i}", "duration": 100 + i}
           for i in range(1, 21)]  # 20 треков: панель порежет до 15
    pipeline, cache = _album_pipeline(monkeypatch, tmp_path, fake_mb, lfm)

    async def flow():
        meta, tracks, info = await pipeline._enrich_winner(_album_cand(), "en")
        card = web_pipeline._card_json(_album_cand(), meta, tracks, info)
        assert info == {"label": "Elektra Records", "total": 20}
        assert len(card["tracks"]) == 15           # панель — обрезанная
        assert card["album_tracks_total"] == 20    # «всего» — весь альбом
        assert card["album_label"] == "Elektra Records"
        # повторный заход: кеш-хит отдаёт поля из base_json, MB молчит
        _, tracks2, info2 = await pipeline._enrich_winner(_album_cand(), "en")
        assert info2 == {"label": "Elektra Records", "total": 20}
        assert tracks2 == tracks
        got = await cache.get_track("abc12345678")  # поля легли в base_json
        assert got["base"]["album_label"] == "Elektra Records"
        assert got["base"]["album_tracks_total"] == 20
        await cache.close()
        await pipeline.aclose()
        return state["mb_calls"]

    assert _run(flow()) == 1  # MB спрошен ровно один раз


def test_pipeline_album_info_missing_label_card_valid(tmp_path, monkeypatch):
    """в.33, п.6: «лейбл не найден» (MB молчит/нет релиза) — album_label нет,
    карточка валидна; без трек-листа Last.fm нет и total: album_info None,
    полей просто нет (как до волны 33), ошибка наружу не выходит."""
    async def silent_mb(artist, album):
        return None, None

    # А: Last.fm трек-лист дал, MB молчит — есть только total (len трек-листа)
    pipeline, cache = _album_pipeline(
        monkeypatch, tmp_path, silent_mb,
        [{"rank": 1, "name": "One", "duration": 267}])

    async def flow_a():
        meta, tracks, info = await pipeline._enrich_winner(_album_cand(), "en")
        card = web_pipeline._card_json(_album_cand(), meta, tracks, info)
        await cache.close()
        await pipeline.aclose()
        return info, card

    info, card = _run(flow_a())
    assert info == {"total": 1}
    assert "album_label" not in card
    assert card["album_tracks_total"] == 1
    assert card["tracks"][0]["t"] == "One"

    # Б: оба источника молчали — полей нет вовсе, карточка живая
    # (кеш — отдельный подкаталог: база части А не должна давать хит)
    pipeline2, cache2 = _album_pipeline(monkeypatch, tmp_path / "b",
                                        silent_mb, [])

    async def flow_b():
        meta, tracks, info = await pipeline2._enrich_winner(_album_cand(), "en")
        card = web_pipeline._card_json(_album_cand(), meta, tracks, info)
        await cache2.close()
        await pipeline2.aclose()
        return info, card

    info2, card2 = _run(flow_b())
    assert info2 is None
    assert "album_label" not in card2
    assert "album_tracks_total" not in card2
    assert "tracks" not in card2
    assert card2["album"] == "Master of Puppets"  # карточка валидна
    assert card2["artist"] == "Metallica"
