"""Фолбэк битых шареных ссылок ?v=<id> (волна 51): видео удалено с YouTube.

Две части:
1. Сервер: GET /api/meta/<videoId> — публичные части кеша меты (тот же
   каскад, что og-теги /t/<id>: meta_track -> resolve_cache -> ytimg-фолбэк
   обложки). Чистое чтение кешей: маршруту не нужны ни движок, ни лимиты.
   Фикстуры как в test_og.py: кеши сеются ДО старта lifespan прямым
   sqlite3, сети в тестах нет.
2. Фронт (строчные проверки app.js, паттерн test_front_layout.py): в ветке
   ошибки resolve шареной ссылки запрашивается /api/meta/<id>, по ответу
   рисуется блок «Видео больше не доступно» с кнопкой «Искать заново»
   (doSearch, как кнопка похожих); тексты — только через T-словарь RU+EN.
"""
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.resolve_cache as web_resolve_cache
from web.meta_cache import _SCHEMA as _META_SCHEMA

VID = "dQw4w9WgXcQ"  # ровно 11 символов [A-Za-z0-9_-]
VID2 = "abcdefghijk"  # id без записи в кешах

_APP_JS = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"


@pytest.fixture
def make_client(monkeypatch):
    """Как make_client в test_og.py: движковые ключи пустые — /api/meta их
    не зван вовсе; кеш меты сеется ДО старта lifespan."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")

    def _make():
        return TestClient(web_app.create_app())

    return _make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def _seed_meta_track(vid: str, artist: str = "", track: str = "",
                     artwork_url: str = "") -> None:
    """meta_track ДО старта приложения (как _seed_meta_track в test_og.py):
    прямой sqlite3, TTL-чистка last_seen=сейчас не тронет."""
    data_dir = Path(os.environ["WEB_DATA_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in (("artist", artist), ("track", track),
                              ("artwork_url", artwork_url)) if v}
    now = time.time()
    db = sqlite3.connect(data_dir / "meta-cache.db")
    try:
        db.executescript(_META_SCHEMA)
        db.execute(
            "INSERT OR REPLACE INTO meta_track (video_id, base_json, "
            "tracks_json, plays, created_ts, last_seen, hits) "
            "VALUES (?,?,NULL,0,?,?,0)",
            (vid, json.dumps(base, ensure_ascii=False), now, now))
        db.commit()
    finally:
        db.close()


def _seed_resolve_card(vid: str, artist: str = "", title: str = "",
                       artwork_url: str = "") -> None:
    """Карточка в resolve-cache.db ДО старта (ключ sha256(vid|'ru') — тот же
    расчёт, что у живого кеша): эмуляция «ссылку открывали, пока видео
    жило; потом видео удалили»."""
    data_dir = Path(os.environ["WEB_DATA_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)
    card = {k: v for k, v in (("artist", artist), ("title", title),
                              ("artwork_url", artwork_url)) if v}
    key = web_resolve_cache.cache_key(vid, "ru")
    now = time.time()
    db = sqlite3.connect(data_dir / "resolve-cache.db")
    try:
        db.executescript(web_resolve_cache._SCHEMA)
        db.execute(
            "INSERT OR REPLACE INTO resolve_cache "
            "(key, lang, card_json, created_ts, hits) VALUES (?,?,?,?,0)",
            (key, "ru", json.dumps(card, ensure_ascii=False), now))
        db.commit()
    finally:
        db.close()


# ---------- сервер: GET /api/meta/<videoId> ----------

def test_meta_from_meta_cache(make_client):
    """meta_track помнит трек — 200 с artist/title и альбомной обложкой
    (artwork_url из кеша, не ytimg)."""
    _seed_meta_track(VID, artist="Rick Astley",
                     track="Never Gonna Give You Up",
                     artwork_url="https://example.com/album.jpg")
    with make_client() as c:
        r = c.get(f"/api/meta/{VID}")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        assert r.json() == {
            "artist": "Rick Astley",
            "title": "Never Gonna Give You Up",
            "artwork_url": "https://example.com/album.jpg",
        }


def test_meta_artwork_fallback_ytimg(make_client):
    """Кеш помнит artist/track, но не обложку — фолбэк ytimg hqdefault
    по videoId (как og-этап А), 200."""
    _seed_meta_track(VID, artist="Artist", track="Track")
    with make_client() as c:
        r = c.get(f"/api/meta/{VID}")
        assert r.status_code == 200
        body = r.json()
        assert body["artist"] == "Artist"
        assert body["title"] == "Track"
        assert body["artwork_url"] == \
            f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"


def test_meta_from_resolve_cache_only(make_client):
    """meta_track пуст, resolve_cache помнит карточку — 200 из него
    (каскад тот же, что у og-тегов /t/<id>)."""
    _seed_resolve_card(VID, artist="Modjo", title="Chillin'",
                       artwork_url="https://example.com/cover.jpg")
    with make_client() as c:
        r = c.get(f"/api/meta/{VID}")
        assert r.status_code == 200
        assert r.json() == {
            "artist": "Modjo",
            "title": "Chillin'",
            "artwork_url": "https://example.com/cover.jpg",
        }


def test_meta_no_record_404(make_client):
    """Кеши не помнят id — 404: фронт показывает блок без «Это был»."""
    with make_client() as c:
        assert c.get(f"/api/meta/{VID2}").status_code == 404


def test_meta_record_without_names_404(make_client):
    """Запись есть, но без artist/track (только обложка) — назвать трек
    нечем, честный 404, а не пустая «Это был: » строка."""
    _seed_meta_track(VID2, artwork_url="https://example.com/art.jpg")
    with make_client() as c:
        assert c.get(f"/api/meta/{VID2}").status_code == 404


def test_meta_invalid_id_404(make_client):
    """Мусорный id (валидация _YT_ID_RE, как /api/resolve и /t/) — 404,
    без обращения к кешам."""
    with make_client() as c:
        for bad in ("short", f"{VID}.", f"{VID}/", f"{VID}x", f"{VID}<",
                    "dQw4w9Wg cQ"):
            r = c.get(f"/api/meta/{bad}")
            assert r.status_code == 404, bad


# ---------- фронт: строчные проверки app.js ----------

def _src() -> str:
    return _APP_JS.read_text(encoding="utf-8")


def _segment(src: str, start: str, end: str) -> str:
    s = src.index(start)
    return src[s:src.index(end, s)]


def test_deep_link_error_branch_fetches_meta():
    """Ветка ошибки resolve шареной ссылки (не 429) зовёт /api/meta/<id>:
    запрос собирается с encodeURIComponent, 429-лимит остаётся на прежнем
    deepLinkFail."""
    seg = _segment(_src(), "const deepLinkResolve", "const resultBar")
    assert "deepLinkGone(videoId, q, mySeq)" in seg
    assert "res.status === 429" in seg
    # fieldQ: у видео это тот же q, у ссылки на площадку в поле остаётся
    # сама ссылка (бэклог п. 7)
    assert "deepLinkFail(fieldQ, pickStr" in seg
    gone = _segment(_src(), "const deepLinkGone", "const deepLinkFail")
    assert "'/api/meta/' + encodeURIComponent(videoId)" in gone


def test_gone_block_has_search_again_button():
    """renderGoneBlock: строка «Это был» и кнопка «Искать заново» есть
    только когда кеш помнит artist/title; кнопка подставляет «артист трек»
    в поиск и запускает его (doSearch, паттерн кнопки похожих); в ветке
    без данных — подсказка и фокус строки поиска."""
    seg = _segment(_src(), "const renderGoneBlock", "const deepLinkGone")
    assert "T.goneTitle" in seg
    assert "T.goneWas(was)" in seg
    assert "T.goneHint" in seg
    assert "T.goneSearchAgain" in seg
    assert "doSearch(retry, { input: 'manual', exclude: [videoId] })" in seg
    assert "els.input.value = retry" in seg
    assert "els.input.focus()" in seg


def test_gone_texts_in_both_l10n_dicts():
    """Тексты фолбэка — только через T-словарь, в обоих языках, без
    длинных тире (правило публичной статики)."""
    src = _src()
    for key in ("goneTitle:", "goneWas:", "goneSearchAgain:", "goneHint:"):
        assert len(re.findall(re.escape(key), src)) == 2, key
    ru = _segment(src, "ru: {", "en: {")
    en = _segment(src, "en: {", "const LANG_KEY")
    assert "Видео больше не доступно на YouTube" in ru
    assert "Это был: ' + t" in ru
    assert "Искать заново" in ru
    assert "This video is no longer available on YouTube" in en
    assert "It was: ' + t" in en
    assert "Search again" in en
    for seg in (ru, en):
        assert "—" not in seg


def test_old_alert_path_kept_for_timeouts():
    """Таймаут deep-link не тронут: прежний deepLinkFail(q, T.pickTimeout),
    теперь с fieldQ (для видео это тот же q);
    renderAlert жив для остальных сообщений."""
    src = _src()
    assert "deepLinkFail(fieldQ, T.pickTimeout)" in src
    assert "const renderAlert = (msg)" in src
