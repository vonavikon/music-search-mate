"""Статичные инфо-страницы и agent-readiness-контент (внешний аудит Ora).

Проверяется то, что видит краулер в сыром HTML: /about, /contact, /privacy
отдаются статией (StaticFiles(html=True)), главная несёт видимый текст без
JS, JSON-LD приложения и организации, sitemap и llms.txt знают новые
страницы, на инфо-страницах нет исполняемых скриптов, кроме собственного infopage.js,
markdown-двойники
существуют и непустые.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app

STATIC_DIR = Path(__file__).resolve().parents[2] / "web" / "static"

INFO_PAGES = ("/about", "/contact", "/privacy")

_SCRIPT_OPEN_RE = re.compile(r"<script\b[^>]*>", re.IGNORECASE)


class _TextExtractor(HTMLParser):
    """Видимый текст HTML: содержимое script/style выбрасывается."""

    def __init__(self):
        super().__init__()
        self._skip = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.chunks.append(data)


def _visible_text(html):
    parser = _TextExtractor()
    parser.feed(html)
    return re.sub(r"\s+", " ", " ".join(parser.chunks)).strip()


def _executable_scripts(html):
    """Открывающие теги <script> без type="application/ld+json"."""
    return [tag for tag in _SCRIPT_OPEN_RE.findall(html)
            if "application/ld+json" not in tag]


@pytest.fixture
def client(monkeypatch):
    """Приложение с пустыми ключами и без рейт-лимитов (как test_api.client):
    нужна только статика, движок не вызывается."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    app = web_app.create_app()
    with TestClient(app) as c:
        yield c


# ---------- инфо-страницы: 200, текст >=500, h1 ----------

@pytest.mark.parametrize("path", INFO_PAGES)
def test_info_page_served(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<h1" in r.text
    assert len(_visible_text(r.text)) >= 500


# ---------- главная: JSON-LD и видимый текст ----------

def test_home_identity_jsonld(client):
    r = client.get("/")
    assert r.status_code == 200
    for needle in ("SoftwareApplication", "Organization", "contactPoint",
                   "workwithkonstantin@gmail.com"):
        assert needle in r.text


def test_home_visible_text(client):
    """Главная — чистый минимум (решение владельца: текст-блока нет);
    полнота текста для агентов/краулеров живёт на /about."""
    r = client.get("/")
    assert r.status_code == 200
    assert "<h1" in r.text
    assert len(_visible_text(r.text)) >= 120
    ra = client.get("/about")
    assert ra.status_code == 200
    assert len(_visible_text(ra.text)) >= 500


# ---------- sitemap / llms.txt ----------

def test_sitemap_has_all_pages(client):
    r = client.get("/sitemap.xml")
    assert r.status_code == 200
    for url in ("https://musicsearchmate.pro/",
                "https://musicsearchmate.pro/about",
                "https://musicsearchmate.pro/contact",
                "https://musicsearchmate.pro/privacy"):
        assert url in r.text


def test_llms_txt_when_to_use(client):
    r = client.get("/llms.txt")
    assert r.status_code == 200
    assert "When to use" in r.text
    assert "When not to use" in r.text


# ---------- инфо-страницы: один собственный скрипт и никаких других ----------
# Раскладка about/index.html (не about.html): StaticFiles(html=True)
# резолвит только index.html в директории, /about отдаётся редиректом на /about/
# Волна 29 (22.11.2026): хедер инфо-страниц 1в1 с главной, тема и звук интерфейса
# требуют одного собственного скрипта. Всё прочее по-прежнему запрещено: ни
# сторонних, ни инлайновых скриптов на статичных страницах быть не должно.
_ALLOWED_INFO_SCRIPT_RE = re.compile(r'^<script src="/infopage\.js(?:\?[^"]*)?" defer>$')


def _unexpected_scripts(html):
    """Исполняемые скрипты сверх разрешённого infopage.js."""
    return [tag for tag in _executable_scripts(html)
            if not _ALLOWED_INFO_SCRIPT_RE.match(tag)]


@pytest.mark.parametrize("path", INFO_PAGES)
def test_info_page_only_own_script(path):
    html = (STATIC_DIR / path.lstrip("/") / "index.html").read_text(
        encoding="utf-8")
    assert _unexpected_scripts(html) == []
    assert len(_executable_scripts(html)) == 1


# ---------- markdown-двойники ----------

@pytest.mark.parametrize("name", ("index", "about", "contact", "privacy"))
def test_markdown_twin_exists(name):
    md = STATIC_DIR / f"{name}.md"
    assert md.is_file()
    assert md.stat().st_size > 0
