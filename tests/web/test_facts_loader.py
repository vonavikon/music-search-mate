"""Волна 68: факты из мира музыки в лоадере живого поиска.

Кеш web/static/assets/facts.json (1000+ двуязычных фактов, сгенерированы
Gemini через bothub 16.11, определения-словарные отфильтрованы); фронт
app.js: факт-строка едет рядом со статусом внутри splash (перебор обложек), первый показ
сразу (без задержки), ротация 10с, язык фактa = язык интерфейса, самоостанавливается
когда скелет ушёл; событие facts_shown {h: hash-8} по образцу ghost_seen.
"""
import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_FACTS = _ROOT / "web" / "static" / "assets" / "facts.json"
_APP_JS = (_ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
_HTML = (_ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")


def test_facts_cache_valid_and_big():
    data = json.loads(_FACTS.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) >= 400
    for f in data[:200]:
        assert set(f) == {"ru", "en"}
        assert 20 <= len(f["ru"]) <= 160
        assert 20 <= len(f["en"]) <= 160


def test_facts_cache_no_long_dashes():
    """Волна 68-2: редакторский проход LLM + микро-дроп: в фактах НЕТ
    длинных тире (правило владельца) и слоп-формулировок."""
    data = json.loads(_FACTS.read_text(encoding="utf-8"))
    rx = re.compile("[\u2013\u2014\u2212]")
    assert not [f for f in data if rx.search(f["ru"] + f["en"])]
    for p in ("это высшие", "один из самых", "по всему миру"):
        assert not [f for f in data if p in f["ru"].lower()]


def test_facts_cache_no_definition_style():
    data = json.loads(_FACTS.read_text(encoding="utf-8"))
    rx = re.compile(r"\s[—-]\s(это|сокращение|жанр|стиль|направление|термин)\b", re.I)
    assert not [f for f in data if rx.search(f["ru"])]


def test_front_loader_wiring():
    assert "MSM_FACTS_URL = '/assets/facts.json'" in _APP_JS
    assert "msmFactsStart()" in _APP_JS
    assert "el('span', 'msm-fact')" in _APP_JS
    assert "msm-splash-sk" in _APP_JS and "msmFactRelocate" in _APP_JS
    assert "msmFactPick" in _APP_JS and "Math.random()" in _APP_JS
    assert "msmFactShow();" in _APP_JS and "msmFactShow, 10000" in _APP_JS
    assert "4500" not in _APP_JS and ", 7000" not in _APP_JS
    assert "msmTrack('facts_shown'" in _APP_JS
    assert "lang === 'en' ? f.en : f.ru" in _APP_JS


def test_event_whitelist_and_versions():
    import web.analytics as A
    assert "facts_shown" in A.EVENT_NAMES
    assert "app.js?v=140" in _HTML and "components.css?v=122" in _HTML


def test_youtube_link_on_card():
    """Блок 2 релиза: кнопка-ссылка на оригинальный клип YouTube в ряду
    сервисов карточки (Спотифай/Эпл/YouTube, один стиль msm-card__svclink,
    target=_blank, noopener), клик считаем (svc_click youtube); 21.11
    перенесена из ряда плеера по указанию владельца."""
    import web.analytics as A
    assert "youtube_click" in A.EVENT_NAMES
    assert "SVG_SVC_YOUTUBE" in _APP_JS
    assert "msm-card__svclink" in _APP_JS
    assert "https://www.youtube.com/watch?v=" in _APP_JS
    assert "svc_click', { service: 'youtube' }" in _APP_JS
    html = _HTML
    assert "app.js?v=140" in html and "components.css?v=122" in html
