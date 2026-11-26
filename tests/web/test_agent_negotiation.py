"""Markdown content negotiation и agent-friendly 404 (внешний аудит
agent-readiness, acceptmarkdown.com).

Клиент с Accept: text/markdown получает .md-двойник страницы из web/static;
HTML-ответ того же пути несёт Vary: Accept. API (включая SSE) отдаёт JSON
как раньше, 404 без markdown-просьбы — прежний JSON {"detail": "Not Found"}.

Нюанс стенда: starlette 1.10 (fastapi==0.162.0 из requirements) в
StaticFiles(html=True) НЕ подставляет .html для пути без расширения —
единственный «страничный» путь с HTML-200 это маршрут «/». Поэтому:
- markdown-переговоры проверяем на уникальной странице __agent_md_test_7741
  (пара .html/.md кладётся в web/static и убирается фикстурой; файлы
  соседней волны index.md/about.md не трогаем и от них не зависим);
- HTML+Vary и markdown «/» — через monkeypatch каталога переговоров
  (_md_static_dir -> tmp с index.md), разрешённый способом тестирования.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app

_STATIC = Path(web_app.__file__).resolve().parent / "static"
_PAGE = "__agent_md_test_7741"  # уникальное имя: не пересекается с чужими волнами
_HTML_TEXT = "<html><body>twin page</body></html>"
_MD_TEXT = "# Test page\n\nmarkdown twin " + "x" * 40 + "\n"
_ROOT_MD_TEXT = "# Music Search Mate\n\nroot markdown twin " + "y" * 40 + "\n"


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Приложение (по образцу test_api/test_abuse: без сети и лимитов) +
    тестовая страница-пара (.html + .md) в web/static; файлы убираются
    всегда, даже при падении теста."""
    html = _STATIC / (_PAGE + ".html")
    md = _STATIC / (_PAGE + ".md")
    html.write_text(_HTML_TEXT, encoding="utf-8")
    md.write_text(_MD_TEXT, encoding="utf-8")
    try:
        for k, v in (("BOT_TOKEN", "test-token"), ("BOTHUB_API_KEY", ""),
                     ("LASTFM_API_KEY", ""), ("WEB_CLEANUP_INTERVAL_SEC", "0"),
                     ("WEB_MEDIA_CACHE_DIR", str(tmp_path / "web-media")),
                     ("WEB_RATE_LIMIT_PER_HOUR", "100000"),
                     ("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000"),
                     ("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")):
            monkeypatch.setenv(k, v)
        with TestClient(web_app.create_app()) as c:
            yield c
    finally:
        html.unlink(missing_ok=True)
        md.unlink(missing_ok=True)


@pytest.fixture
def root_md(monkeypatch, tmp_path):
    """Каталог переговоров «/» подменён на tmp с index.md: детерминированно
    и без файла index.md в реальной статике (он появляется параллельной
    волной — тесты от него не зависят)."""
    fake = tmp_path / "fake-static"
    fake.mkdir()
    (fake / "index.md").write_text(_ROOT_MD_TEXT, encoding="utf-8")
    monkeypatch.setattr(web_app, "_md_static_dir", lambda: fake)


@pytest.fixture
def root_no_md(monkeypatch, tmp_path):
    """То же, но каталог пустой: двойника «/» гарантированно нет."""
    fake = tmp_path / "fake-static-empty"
    fake.mkdir()
    monkeypatch.setattr(web_app, "_md_static_dir", lambda: fake)


# ---------- 1. HTML по умолчанию + Vary ----------

def test_root_html_gets_vary(client, root_md):
    """HTML-ответ пути с .md-двойником несёт Vary: Accept — кеш обязан
    различать представления по заголовку (браузерный ответ не меняется)."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "accept" in r.headers.get("vary", "").lower()


def test_root_without_twin_no_vary(client, root_no_md):
    """Нет .md-двойника — HTML-ответ «/» прежний, без Vary."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "vary" not in r.headers


# ---------- 2. Markdown-переговоры ----------

def test_page_markdown_negotiated(client):
    """Accept: text/markdown -> .md-двойник: 200, text/markdown, тело файла,
    Vary: Accept (короткое замыкание до маршрутизатора)."""
    r = client.get("/" + _PAGE, headers={"Accept": "text/markdown"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.text == _MD_TEXT
    assert "accept" in r.headers.get("vary", "").lower()


def test_page_markdown_accept_case_insensitive(client):
    """Регистр значения Accept не важен (аудит шлёт как угодно)."""
    r = client.get("/" + _PAGE,
                   headers={"Accept": "text/html, Text/Markdown;q=0.9"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.text == _MD_TEXT


def test_root_markdown_negotiated(client, root_md):
    """/ с Accept: text/markdown -> index.md (аудит, проверка 3)."""
    r = client.get("/", headers={"Accept": "text/markdown"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.text == _ROOT_MD_TEXT
    assert "accept" in r.headers.get("vary", "").lower()


def test_page_twin_without_md_request_still_page(client):
    """Файлы-двойники сами по себе ничего не ломают: путь с .html/.md-парой
    при обычном заходе (без markdown-просьбы) не становится markdown."""
    r = client.get("/" + _PAGE + ".html", headers={"Accept": "text/html"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.text == _HTML_TEXT


def test_asset_extension_not_negotiated(client):
    """Ассет с точкой в последнем сегменте в переговорах не участвует:
    /app.js при Accept: text/markdown остаётся JavaScript."""
    r = client.get("/app.js", headers={"Accept": "text/markdown"})
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]


# ---------- 3. API не участвует в переговорах ----------

def test_api_health_json_with_markdown_accept(client):
    """/api/* отдаёт JSON при любом Accept: контракт фронта не меняется."""
    r = client.get("/api/health", headers={"Accept": "text/markdown"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["ok"] is True
    assert "vary" not in r.headers


# ---------- 4-6. 404: markdown агенту, JSON всем остальным ----------

def test_404_markdown_for_agent(client):
    """404 не-API пути при Accept: text/markdown — markdown-тело со ссылками
    на llms.txt/sitemap, не короче 20 символов, с Vary: Accept (аудит,
    проверка 2)."""
    r = client.get("/no-such-path-xyz", headers={"Accept": "text/markdown"})
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("text/markdown")
    assert len(r.text) >= 20
    assert r.text.startswith("# Page not found")
    assert "https://musicsearchmate.pro/llms.txt" in r.text
    assert "https://musicsearchmate.pro/sitemap.xml" in r.text
    assert "https://musicsearchmate.pro/" in r.text
    assert "accept" in r.headers.get("vary", "").lower()


def test_404_json_default(client):
    """Без markdown-просьбы 404 — прежний дефолт FastAPI, бит-в-бит."""
    r = client.get("/no-such-path-xyz")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {"detail": "Not Found"}


def test_api_404_json_even_for_agent(client):
    """API-404 остаётся JSON при любом Accept (контракт фронта и агентов)."""
    r = client.get("/api/no-such", headers={"Accept": "text/markdown"})
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {"detail": "Not Found"}


# ---------- 7. SSE/поисковый маршрут не задет ----------

def test_sse_route_untouched_by_negotiation(client):
    """/api/search/stream при Accept: text/markdown ведёт себя как раньше:
    валидация q (400 JSON) срабатывает ДО старта потока — переговоры на
    /api/* не действуют (дешёвый стабильный кейс, как в test_abuse)."""
    r = client.get("/api/search/stream", params={"q": "a" * 200},
                   headers={"Accept": "text/markdown"})
    assert r.status_code == 400
    assert r.headers["content-type"].startswith("application/json")
    assert "detail" in r.json()
