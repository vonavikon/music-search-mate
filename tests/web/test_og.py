"""OG-превью шареных ссылок: этап А (/?v=&q=) и этап В (docs/og-preview-concept.md).

Этап А: маршрут GET / в web/app.py (объявлен ДО mount статики) подставляет
в index.html og-мета-теги, когда ссылку открывает краулер мессенджера:
название трека из q + https-обложка ytimg. Сети в тестах нет — og:image
просто строка в HTML, сервер её не запрашивает.

Этап В: пермалинк /t/<videoId> (og из серверного кеша меты + JS-редирект
на /?v=) и своя og-карточка /og/<videoId>.jpg 1200x630 (web/ogimage.py,
Pillow; скачивание обложки подменено — тесты офлайновые). Плюс регресс
q-фикса similar-шаринга в app.js (buildShareBtn строит q из карточки).
"""
import html
import io
import json
import os
import re
import sqlite3
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import web.app as web_app
import web.ogimage as web_ogimage
from web.meta_cache import _SCHEMA as _META_SCHEMA

VID = "dQw4w9WgXcQ"  # ровно 11 символов [A-Za-z0-9_-]
VID2 = "abcdefghijk"  # второй валидный id (другая карточка og-кеша)

_APP_JS = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"
_CANONICAL = "https://musicsearchmate.pro"

_META_RE = re.compile(r'<meta (?:property|name)="([^"]+)" content="([^"]*)">')
_OG_TITLE_FALLBACK = "Find any song by typing what you remember"


@pytest.fixture
def make_client(monkeypatch):
    """Фабрика приложений: env как client в test_api.py (пустые ключи);
    лимиты не трогаем — og-маршруты лестницу поиска не расходуют. Нужна
    отдельно от client: кеш меты сеется ДО старта lifespan."""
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
    """Карточка в meta-cache.db ДО старта приложения: web/meta_cache.py
    открывает существующий файл, TTL чистки не трогает (last_seen=сейчас).
    Прямой sqlite3, без event loop — приложение ещё не создано."""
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


def _art_jpeg(color=(198, 40, 40), size=600) -> bytes:
    """«Альбомная обложка» для подмены скачивания: генерируется Pillow,
    сеть не нужна."""
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buf, format="JPEG")
    return buf.getvalue()


def _metas(text):
    """Все meta-теги документа как dict property/name -> content
    (сырые значения атрибутов, как в исходнике)."""
    return dict(_META_RE.findall(text))


class _HeadParser(HTMLParser):
    """Проверка валидности итогового HTML: og-мета должны лежать в <head>."""

    def __init__(self):
        super().__init__()
        self.in_head = False
        self.head_meta: list[tuple[str, str]] = []
        self.tag_stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "head":
            self.in_head = True
        if tag == "meta" and self.in_head:
            d = dict(attrs)
            key = d.get("property") or d.get("name")
            if key:
                self.head_meta.append((key, d.get("content", "")))

    def handle_endtag(self, tag):
        if tag == "head":
            self.in_head = False


# ---------- валидная ссылка: полный og-блок ----------

def test_valid_link_og_tags(client):
    r = client.get("/", params={"v": VID, "q": "Rick Astley - Never Gonna Give You Up"})
    assert r.status_code == 200
    metas = _metas(r.text)
    assert metas.get("og:title") == "Rick Astley - Never Gonna Give You Up"
    assert metas.get("og:image") == f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"
    assert metas.get("og:image:width") == "480"
    assert metas.get("og:image:height") == "360"
    assert metas.get("og:type") == "music.song"
    assert metas.get("twitter:card") == "summary_large_image"
    assert metas.get("og:site_name") == "Music Search Mate"
    assert metas.get("og:locale") == "ru_RU"
    assert metas.get("og:description")
    # og:url — абсолютный URL самого запроса (& в атрибуте заэкранирован)
    og_url = html.unescape(metas.get("og:url", ""))
    assert og_url.startswith("http://testserver/?")
    assert f"v={VID}" in og_url and "q=" in og_url
    # страница не сломана: титул и разметка index.html на месте
    assert "<title>Find That Song You Can't Name | Music Search Mate</title>" in r.text
    # повторный запрос (кеш index.html в памяти, mtime не менялся) — то же
    r2 = client.get("/", params={"v": VID, "q": "Rick Astley - Never Gonna Give You Up"})
    assert r2.status_code == 200 and _metas(r2.text).get("og:title")


def test_q_truncated_to_120(client):
    r = client.get("/", params={"v": VID, "q": "а" * 500})
    assert r.status_code == 200
    assert _metas(r.text).get("og:title") == "а" * 120


# ---------- безопасность: q — пользовательский ввод ----------

def test_q_injection_escaped(client):
    r = client.get("/", params={"v": VID,
                                "q": '<script>alert(1)</script>"onmouseover=x'})
    assert r.status_code == 200
    # сырого <script> в теле нет — только экранированная форма
    assert "<script>alert" not in r.text
    assert "&lt;script&gt;" in r.text
    # документ валиден: парсер проходит, og-мета внутри <head>
    p = _HeadParser()
    p.feed(r.text)
    p.close()
    metas = dict(p.head_meta)
    assert metas.get("og:title") == '<script>alert(1)</script>"onmouseover=x'
    assert metas.get("og:image") == f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"


# ---------- невалидный v: og-блока нет вовсе ----------

def test_invalid_v_no_og_block(client):
    plain = client.get("/")
    for bad in ("short", "dQw4w9WgXcQ.", "dQw4w9Wg/cQ", "dQw4w9Wg XcQ",
                "dQw4w9WgXcQ<", "dQw4w9WgXcQx"):
        r = client.get("/", params={"v": bad, "q": "Artist - Track"})
        assert r.status_code == 200, bad
        # динамики запроса в og нет: только статичный блок главной (волна 67)
        assert 'property="og:title" content="Find any song by typing what you remember"' in r.text, bad
        assert r.text == plain.text, bad


# ---------- главная без параметров ----------

def test_root_static_og_block(client):
    """Волна 67: главная несёт СТАТИЧНЫЙ og/twitter-блок сайта (EN); раньше
    og был только у пермалинков /t/ и шаринг главной уходил без карточки."""
    r = client.get("/")
    assert r.status_code == 200
    assert 'property="og:type" content="website"' in r.text
    assert 'property="og:image" content="https://musicsearchmate.pro/assets/og-site.jpg"' in r.text
    assert 'property="og:title" content="Find any song by typing what you remember"' in r.text
    assert "<title>Find That Song You Can't Name | Music Search Mate</title>" in r.text


def test_valid_v_no_q_title_fallback(client):
    r = client.get("/", params={"v": VID})
    metas = _metas(r.text)
    assert metas.get("og:title") == _OG_TITLE_FALLBACK
    assert metas.get("og:image") == f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"
    # пустой q — тот же фолбэк, не пустой атрибут
    r2 = client.get("/", params={"v": VID, "q": ""})
    assert _metas(r2.text).get("og:title") == _OG_TITLE_FALLBACK


# ---------- регресс: маршрут не сломал главную ----------

def test_root_still_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "charset=utf-8" in r.headers["content-type"]


# ---------- этап В: пермалинк /t/<videoId> ----------

def test_permalink_og_from_meta_cache(make_client):
    """Кеш меты знает трек — og:title «артист - трек», своя карточка
    /og/<id>.jpg 1200x630, канонический og:url без query."""
    _seed_meta_track(VID, artist="Rick Astley",
                     track="Never Gonna Give You Up",
                     artwork_url="https://example.com/art.jpg")
    with make_client() as c:
        r = c.get(f"/t/{VID}")
        assert r.status_code == 200
        metas = _metas(r.text)
        assert metas.get("og:title") == "Rick Astley - Never Gonna Give You Up"
        assert metas.get("og:image") == f"{_CANONICAL}/og/{VID}.jpg"
        assert metas.get("og:image:width") == "1200"
        assert metas.get("og:image:height") == "630"
        assert metas.get("og:url") == f"{_CANONICAL}/t/{VID}"
        assert metas.get("og:type") == "music.song"
        assert metas.get("twitter:card") == "summary_large_image"
        # волна 36: перенаправление на /?v=<id> делает app.js (встроенный скрипт
        # блокирует политика безопасности script-src 'self', и ссылка
        # открывалась без стилей и логики); ресурсы страницы ищутся от корня
        assert '<base href="/">' in r.text
        # <base> действует только на элементы после себя: он обязан стоять
        # раньше первой таблицы стилей и первого скрипта, иначе они 404
        assert r.text.index('<base href="/">') < r.text.index('rel="stylesheet"')
        assert r.text.index('<base href="/">') < r.text.index('<script')
        assert r.text.index('<base href="/">') < r.text.index('rel="icon"')
        # выполняемых встроенных скриптов (без src) в пермалинке быть не
        # может: политика безопасности их блокирует. Разметка schema.org
        # (type="application/ld+json") не исполняется, она допустима
        assert not re.search(r'<script(?![^>]*\bsrc=)(?![^>]*application/ld\+json)[^>]*>', r.text)
        assert "<title>Find That Song You Can't Name | Music Search Mate</title>" in r.text
        # og-мета действительно в <head> (документ не сломан вставкой)
        p = _HeadParser()
        p.feed(r.text)
        p.close()
        assert dict(p.head_meta).get("og:title") == \
            "Rick Astley - Never Gonna Give You Up"


def test_permalink_no_meta_title_fallback(make_client):
    """Меты для id нет — прежний фолбэк-титул, карточка всё равно своя."""
    with make_client() as c:
        r = c.get(f"/t/{VID}")
        assert r.status_code == 200
        metas = _metas(r.text)
        assert metas.get("og:title") == _OG_TITLE_FALLBACK
        assert metas.get("og:image") == f"{_CANONICAL}/og/{VID}.jpg"
        assert metas.get("og:url") == f"{_CANONICAL}/t/{VID}"


def test_permalink_invalid_id_404(make_client):
    """Пермалинк — чистый маршрут: мусорный id получает честный 404
    (семантика «главная отвечает index.html на что угодно» тут не нужна)."""
    with make_client() as c:
        for bad in ("short", f"{VID}.", f"{VID}/", f"{VID}x", f"{VID}<"):
            r = c.get(f"/t/{bad}")
            assert r.status_code == 404, bad


def test_permalink_redirect_lives_in_app_js():
    """Вторая половина ссылки шэринга: адрес /t/<id> разбирает и меняет сам
    app.js (встроенный скрипт в странице блокирует политика безопасности).
    Первая половина, <base href="/"), проверена выше по ответу сервера."""
    from pathlib import Path

    app_js = (Path(__file__).resolve().parents[2] / "web" / "static"
              / "app.js").read_text(encoding="utf-8")
    assert "/^\\/t\\/([A-Za-z0-9_-]{11})\\/?$/.exec(window.location.pathname)" in app_js
    assert "window.history.replaceState(null, '', '/?v=' + permalink[1]" in app_js


def test_permalink_q_still_works(client):
    """Старый путь /?v=&q= не сломан появлением /t/: ytimg-обложка этапа А,
    og:url от request.url с query."""
    r = client.get("/", params={"v": VID, "q": "Artist - Track"})
    metas = _metas(r.text)
    assert metas.get("og:image") == f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"
    assert html.unescape(metas.get("og:url", "")).startswith("http://testserver/?")


# ---------- этап В: своя og-карточка /og/<videoId>.jpg ----------

def test_og_jpeg_generated_and_cached(make_client, monkeypatch):
    """Первая генерация: обложка из кеша меты скачивается (подмена), ответ
    image/jpeg 1200x630 с недельным Cache-Control, файл в data/ogcache/.
    Повтор — из кеша, без нового скачивания."""
    art = _art_jpeg()
    seen = []

    async def fake_fetch(url):
        seen.append(url)
        return art

    monkeypatch.setattr(web_ogimage, "_fetch_artwork", fake_fetch)
    _seed_meta_track(VID, artist="A", track="T",
                     artwork_url="https://example.com/cover.jpg")
    with make_client() as c:
        r = c.get(f"/og/{VID}.jpg")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        assert r.headers["cache-control"] == "public, max-age=604800"
        with Image.open(io.BytesIO(r.content)) as img:
            assert img.size == (1200, 630)
            assert img.format == "JPEG"
        # обложка взята именно из кеша меты (artwork_url), не ytimg-фолбэк
        assert seen == ["https://example.com/cover.jpg"]
        # кеш-файл создан в WEB_DATA_DIR (volume data/ прода)
        cache_dir = Path(os.environ["WEB_DATA_DIR"]) / "ogcache"
        assert (cache_dir / f"{VID}.jpg").is_file()
        # второй запрос — тот же ответ, скачивание не повторяется
        r2 = c.get(f"/og/{VID}.jpg")
        assert r2.status_code == 200 and r2.content == r.content
        assert seen == ["https://example.com/cover.jpg"]


def test_og_placeholder_when_fetch_fails(make_client, monkeypatch):
    """Сети нет / обложки нет — заглушка (тёмная карточка), короткий кеш;
    файл-заглушка лежит рядом, вечного 404/500 нет."""
    async def fake_fetch(url):
        return None

    monkeypatch.setattr(web_ogimage, "_fetch_artwork", fake_fetch)
    with make_client() as c:
        r = c.get(f"/og/{VID2}.jpg")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        assert r.headers["cache-control"] == "public, max-age=3600"
        with Image.open(io.BytesIO(r.content)) as img:
            assert img.size == (1200, 630)
        cache_dir = Path(os.environ["WEB_DATA_DIR"]) / "ogcache"
        assert (cache_dir / f"{VID2}.placeholder.jpg").is_file()
        assert not (cache_dir / f"{VID2}.jpg").exists()


def test_og_invalid_name_404(make_client):
    """/og/<мусор> — 404: маршрут существует только для своих ссылок."""
    with make_client() as c:
        for bad in ("short.jpg", f"{VID}.png", f"{VID}", ".jpg",
                    f"{VID}x.jpg", "dQw4w9Wg cQ.jpg"):
            r = c.get(f"/og/{bad}")
            assert r.status_code == 404, bad


# ---------- этап В: q-фикс similar-шаринга в app.js ----------

def test_share_btn_q_from_card():
    """buildShareBtn строит q ссылки из самой карточки (artist/title), а не
    только из state.lastQuery: после «Найти похожее» lastQuery хранит
    «похожее на <трек>» и OG-превью показывало эту ерунду. Строковая
    проверка: в теле buildShareBtn нет паттерна «const q = state.lastQuery
    ...» (единственный источник), а artist/title карточки используются."""
    src = _APP_JS.read_text(encoding="utf-8")
    start = src.index("const buildShareBtn")
    end = src.index("const buildServiceLinks", start)
    seg = src[start:end]
    # единственным источником q lastQuery больше не является
    assert not re.search(r"const\s+q\s*=\s*state\.lastQuery", seg)
    # q собирается из полей карточки
    assert "tr.artist" in seg and "tr.title" in seg
    # fallback на lastQuery остаётся (у трека нет ни артиста, ни названия)
    assert "state.lastQuery" in seg
    # ссылка трека — пермалинк /t/<id>: альбомная og-карточка и канонический
    # заголовок из кеша меты, без «похожее на ...» и прочего мусора в query
    assert "'/t/' + encodeURIComponent(tr.videoId)" in seg
    assert "/?v=" not in seg


def test_main_page_og_meta_english():
    """Волна 67: наружные тексты сайта на английском (решение владельца):
    главная несёт полный og/twitter-блок с обложкой og-site.jpg 1200x630,
    описание сниппета без тавтологии «описание... или описание»."""
    from PIL import Image
    html = (Path(__file__).resolve().parents[2] / "web" / "static" / "index.html") \
        .read_text(encoding="utf-8")
    assert "<title>Find That Song You Can't Name | Music Search Mate</title>" in html
    assert 'content="Find the exact song stuck in your head' in html
    assert 'property="og:title" content="Find any song by typing' in html
    assert 'property="og:image" content="https://musicsearchmate.pro/assets/og-site.jpg"' in html
    assert 'name="twitter:card" content="summary_large_image"' in html
    assert "Поиск музыки по свободному описанию" not in html
    cover = Path(__file__).resolve().parents[2] / "web" / "static" / "assets" / "og-site.jpg"
    im = Image.open(cover)
    assert im.size == (1200, 630)


def test_permalink_single_og_block(client):
    """Волна 67: на /t/<id> ровно ОДИН og-блок (трека), статичный блок
    главной снят при инжекте: краулеры читают первый og:title/og:image,
    дубль подменял бы карточку трека обложкой сайта."""
    r = client.get(f"/t/{VID}")
    assert r.status_code == 200
    assert r.text.count('property="og:title"') == 1
    assert r.text.count('property="og:image"') == 1
    # title у /t/ из серверных кешей меты (пустой стенд = фолбэк), не из q
    assert "assets/og-site.jpg" not in r.text
    r2 = client.get("/", params={"v": VID, "q": "Artist - Track"})
    assert r2.text.count('property="og:title"') == 1
    assert "Artist - Track" in r2.text
    assert "assets/og-site.jpg" not in r2.text
