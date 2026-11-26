"""Волна 37 (24.11): «То» ставит трек в начало очереди, поиск по очереди.

Поведение проверяет раннер в браузере (docs/prototypes/msm-player-real/
acceptance-merged.cjs, сцена 42). Здесь три уза, которые держат стык:
разметка поля, порядок действий в обработчике «То» и разрешённые имена
событий."""
from pathlib import Path

import web.analytics as web_analytics

_ROOT = Path(__file__).resolve().parents[2]
_HTML = (_ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
_SRC = (_ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")


def test_queue_find_markup():
    """Поле поиска лежит в панели очереди между заголовком и списком и
    закрыто, пока в очереди меньше двух треков; подсказка на двух языках."""
    head = _HTML.index('class="msm-queue__head"')
    find = _HTML.index('class="msm-queue__find is-hidden" id="queueFind"')
    listing = _HTML.index('class="msm-queue__list" id="queueList"')
    assert head < find < listing
    assert 'id="queueSearch" type="search"' in _HTML
    assert 'maxlength="80"' in _HTML[find:listing]
    assert 'id="queueSearchClear"' in _HTML
    assert "queueFindPlaceholder: 'Поиск по очереди'" in _SRC
    assert "queueFindPlaceholder: 'Search queue'" in _SRC


def test_like_promotes_track_before_history_push():
    """В обработчике «То» трек переезжает в начало очереди ДО записи в
    историю: historyPush снимает снимок очереди (rebuildQueue), иначе в нём
    остался бы прежний номер текущего трека."""
    hit = _SRC.index("msmTrackEssential('verdict_hit'")
    promote = _SRC.index("dockPromoteVideo(tr.videoId, tr);", hit)
    push = _SRC.index("historyPush(tr);", hit)
    assert hit < promote < push < hit + 1500


def test_queue_filter_resets_when_one_track_left():
    """Фильтр сбрасывается, когда в очереди остаётся один трек: поле поиска
    тогда скрыто, и скрытая им строка осталась бы без способа её показать."""
    render = _SRC.index("const dockRenderQueue = () => {")
    assert "if (dockQueueFilter && dock.items.length < 2) {" in _SRC[render:render + 1500]


def test_queue_events_reach_storage():
    """Оба новых имени есть в разрешённом списке сервера: без этого
    /api/events их молча выбрасывает, как до 23.11 с событиями плеера."""
    assert {"queue_promote", "queue_filter"} <= web_analytics.EVENT_NAMES
    assert "'queue_promote'" in _SRC and "'queue_filter'" in _SRC
