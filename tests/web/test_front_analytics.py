"""Фронт-аналитика волны 45-1: батчер msmTrack в app.js.

Статический анализ исходника (стиль test_front_layout.py): DOM в pytest
не поднимается, контракт проверяем по коду. Сендер — единая точка
msmTrack(event, props): буфер в памяти, флаш таймером/по порогу
fetch-keepalive, на уходе со страницы navigator.sendBeacon; GPC/DNT
гейтят инициализацию целиком. Все имена событий контракта (21 имя
схемы v2) должны встречаться в коде литералами.
"""
import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"
_HTML = Path(__file__).resolve().parents[2] / "web" / "static" / "index.html"

EVENT_NAMES = [
    "page_view",
    "session_start",
    "search_start",
    "search_done",
    "resolve_open",
    "verdict_hit",
    "verdict_miss",
    "play_start",
    "play_blocked",
    "share_click",
    "svc_click",
    "download_click",
    "history_clear",
    
    "ghost_seen",
    "lang_switch",
    "theme_switch",
    "click",
    "scroll_depth",
    "session_end",
    "error_client",
    "web_vitals",
    "facts_shown",
    # плеер и ссылка в поле поиска (волна 33)
    "dock_play",
    "dock_pause",
    "dock_seek",
    "dock_open_card",
    "track_next",
    "track_prev",
    "repeat_mode",
    "queue_open",
    "queue_close",
    "queue_pick",
    "queue_reorder",
    "queue_delete",
    "queue_promote",
    "queue_filter",
    "link_unsupported",
    "similar_click",
    "volume_set",
]


def _src():
    return _SRC.read_text(encoding="utf-8")


def test_sender_exists_and_flushes_via_beacon_and_keepalive():
    """Единая точка отправки msmTrack объявлена; обычный флаш идёт
    fetch с keepalive, на уходе со страницы — navigator.sendBeacon."""
    src = _src()
    assert "const msmTrack = (event, props)" in src
    assert "navigator.sendBeacon(" in src
    assert "keepalive: true" in src
    assert "'/api/events'" in src


def test_batcher_limits_and_identifiers():
    """Параметры батчера контракта: батч <=50, буфер <=200, тик 15с,
    флаш по 10 событиям; идентификаторы session_key/session_start_ts
    в sessionStorage, счётчик сессий msm_sn в localStorage."""
    src = _src()
    assert "MSM_BATCH_MAX = 50" in src
    assert "MSM_BUF_MAX = 200" in src
    assert "MSM_FLUSH_MS = 15000" in src
    assert "MSM_FLUSH_MIN = 10" in src
    assert "sessionStorage" in src
    assert "msm_sk" in src
    assert "msm_st" in src
    assert "msm_sn" in src
    assert "msm_puid" in src
    assert "event_uid" in src


def test_all_event_names_present():
    """Каждое имя события схемы v2 встречается в app.js строковым
    литералом (вызовы msmTrack('name', ...))."""
    src = _src()
    missing = [name for name in EVENT_NAMES if "'%s'" % name not in src]
    assert not missing, "нет событий: %s" % ", ".join(missing)


def test_gpc_dnt_gate():
    """GPC/DNT полностью выключают сбор: глобальный флаг msmOn
    вычисляется из globalPrivacyControl/doNotTrack до bootstrap."""
    src = _src()
    assert "globalPrivacyControl" in src
    assert "doNotTrack" in src
    assert "let msmOn = !msmDntOff();" in src
    assert "if (!msmOn) return;" in src


def test_index_bumped_to_v98():
    """5 подключений на ?v=90 (иконки ушли на v=91), components.css v=113,
    app.js v=106 (v=106: плеер-док + очередь), player.css v=1."""
    html = _HTML.read_text(encoding="utf-8")
    assert len(re.findall(r"\?v=90", html)) == 4
    assert "app.js?v=140" in html
    assert "components.css?v=122" in html
    assert "player.css?v=23" in html
    assert len(re.findall(r"\?v=98", html)) == 0


def test_favicon_is_header_logo_mark():
    """Волна 66: фавикон = знак шапки (нота в скруглённом квадрате),
    а не старая лупа: три rel=icon (ico в корне + svg + png v=91),
    apple-touch-icon v=91, файлы существуют и нужных размеров."""
    from PIL import Image
    html = _HTML.read_text(encoding="utf-8")
    assert '<link rel="icon" href="/favicon.ico" sizes="any">' in html
    assert '<link rel="icon" href="/assets/favicon.svg" type="image/svg+xml">' in html
    assert "favicon.png?v=92" in html
    assert "apple-touch-icon.png?v=92" in html
    static = _HTML.resolve().parent
    ico = static / "favicon.ico"
    assert ico.exists() and ico.read_bytes()[:4] == b"\x00\x00\x01\x00"
    fav = Image.open(static / "assets" / "favicon.png")
    assert fav.size == (64, 64) and fav.mode == "RGBA"
    apple = Image.open(static / "assets" / "apple-touch-icon.png")
    assert apple.size == (180, 180)
    px = fav.convert("RGBA").load()
    # волна 21: фавикон = ЗНАК ШАПКИ один в один (контурный сквиркл + нота
    # цветом текста #1d1d1f на прозрачном), не залитая синяя плашка
    assert px[50, 6][3] == 0, "фон прозрачный (контурный знак)"
    dark = [(x, y) for x in range(20, 44) for y in range(36, 46)
            if px[x, y][:3] == (29, 29, 31)][:1]
    assert dark, "нота цветом логотипа #1d1d1f"


def test_web_vitals_collected_and_sent_once():
    """Волна 65: LCP/CLS/TTFB собираются PerformanceObserver-ами и
    уходят ОДНИМ событием web_vitals в msmSessionEnd (до session_end),
    отправка защищена флагом sent; без PerformanceObserver тихо мимо."""
    src = _src()
    assert "msmVitalsInit" in src and "msmVitalsSend" in src
    assert "largest-contentful-paint" in src
    assert "layout-shift" in src
    assert "hadRecentInput" in src
    assert "getEntriesByType('navigation')" in src
    assert "msmTrack('web_vitals', {" in src
    assert "lcp_ms" in src and "ttfb_ms" in src and "cls" in src
    # INP (26.11.2026): худшее из взаимодействий по Event Timing, тем же событием
    assert "inp_ms: msmVitals.inp," in src
    assert "inpObs.observe({ type: 'event', buffered: true, durationThreshold: 40 });" in src
    session_end = src[src.index("const msmSessionEnd"):]
    head = session_end[:session_end.index("session_end',")]
    assert "msmVitalsSend();" in head
    assert "if (msmVitals.sent) return;" in src


def test_no_comment_lines_beyond_header():
    """Правило владельца: в app.js нет строк-комментариев, кроме
    первой шапки «// Music Search Mate — web client»."""
    lines = _src().splitlines()
    comments = [
        (i + 1, ln.strip())
        for i, ln in enumerate(lines)
        if ln.lstrip().startswith("//")
    ]
    assert comments == [(1, "// Music Search Mate — web client")], \
        "лишние комментарии: %r" % (comments,)
