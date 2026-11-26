"""Волна 38 (24.11): удаление трека из очереди с подтверждением.

Поведение проверяет раннер в браузере (docs/prototypes/msm-player-real/
acceptance-merged.cjs, сцена 43). Здесь узы, которые держат стык: крестик
открывает диалог, удаление и его событие живут в одном месте, Escape
уступает диалогу, тексты на двух языках, поздняя карточка не возвращает
удалённый трек."""
from pathlib import Path

_SRC = (Path(__file__).resolve().parents[2] / "web" / "static" / "app.js").read_text(encoding="utf-8")


def test_cross_opens_confirmation_and_delete_lives_in_one_place():
    """Крестик строки вызывает диалог, а не удаляет; удаление и событие
    queue_delete только внутри dockDeleteVideo (по id трека)."""
    cross = _SRC.index("li.querySelector('.msm-qrow__del').addEventListener('click'")
    block = _SRC[cross:cross + 400]
    assert "dockDeleteAsk(tr, e.currentTarget);" in block
    assert "msmTrack('queue_delete'" not in block
    assert "dock.items.splice" not in block
    assert _SRC.count("msmTrack('queue_delete'") == 1
    deletion = _SRC.index("const dockDeleteVideo = (videoId) => {")
    assert "msmTrack('queue_delete', { pos: i });" in _SRC[deletion:deletion + 400]


def test_confirm_texts_in_both_languages():
    assert "confirmQueueText: 'Удалить «{t}» из очереди?'" in _SRC
    assert 'confirmQueueText: \'Remove "{t}" from the queue?\'' in _SRC
    assert "confirmQueueTextAny: 'Удалить трек из очереди?'" in _SRC
    assert "confirmQueueTextAny: 'Remove this track from the queue?'" in _SRC
    # название вставляется функцией: $& и подобные комбинации в названии не команды
    assert "T.confirmQueueText.replace('{t}', () => (title || String(tr.a || '').trim()))" in _SRC
    # режем по кодовым точкам: половинка эмодзи перед многоточием
    assert "Array.from(dockDisplayTitle(tr))" in _SRC
    assert "textId: 'msm-confirm-queue-text'" in _SRC


def test_queue_escape_yields_to_open_dialog():
    """Слушатель Escape панели очереди стоит в фазе перехвата раньше
    диалогового: без уступки он закрывал бы панель под диалогом."""
    at = _SRC.index("if (els.body.classList.contains('msm-queue-open')) {\n        e.stopImmediatePropagation();")
    assert "if (els.body.querySelector('.msm-dialog')) return;" in _SRC[at - 900:at]
    # удерживаемый Escape не закрывает всё подряд
    assert "if (e.key !== 'Escape' || e.repeat) return;" in _SRC[at - 900:at]


def test_dialog_ignores_scrim_click_right_after_opening():
    """Щит общего диалога не закрывает окно в первые 350 мс и при повторном
    клике серии: второй клик двойного щелчка по кнопке, открывшей диалог,
    приходился по щиту."""
    at = _SRC.index("const openedAt = Date.now();")
    assert "if (Date.now() - openedAt < 350 || e.detail >= 2) {" in _SRC[at:at + 400]


def test_closed_dialog_swallows_the_repeat_click():
    """Повторный клик в то же место, где была кнопка, закрывшая диалог, не
    проходит сквозь окно (второй клик двойного щелчка задевал строку очереди
    или щит панели под ним). Клик в другое место глотать нельзя."""
    at = _SRC.index("const swallowClicks = (ev) => {")
    block = _SRC[at:at + 1200]
    assert "ev.stopPropagation();" in block and "ev.preventDefault();" in block
    assert "Math.abs(ev.clientX - closeClick.x) <= 24" in block
    assert "Date.now() - closeClick.t >= 350" in block
    # guard armed only for pointer clicks that carry coordinates
    assert "if (ev && ev.detail >= 1) {" in _SRC
    # новый диалог снимает защиту прежнего: иначе глоталось бы быстрое «Удалить»
    # в новом окне, кнопки которого стоят на том же месте
    assert "let dialogClickGuard = null;" in _SRC
    guard_open = _SRC.index("if (dialogClickGuard) {")
    assert "document.removeEventListener('click', dialogClickGuard, true);" in _SRC[guard_open:guard_open + 200]


def test_late_card_does_not_revive_deleted_track():
    """Карточка, подготовка которой началась, пока трек был в очереди, не
    возвращает его после удаления: все четыре проверки устаревания в
    applyResponseCore учитывают исчезновение трека из очереди."""
    assert _SRC.count("|| goneFromQueue()) return;") == 4
    # снимок «был в очереди» берётся в момент клика по строке: карточка готовится секунды
    assert "wasInQueue: dock.items.some((x) => x.v === it.v) }" in _SRC
    assert "? opts.wasInQueue : dock.items.some((x) => x.v === tr.videoId);" in _SRC


def test_rows_carry_track_id_for_focus():
    """Фокус внутри списка ищется по id трека: список перерисовывается целиком."""
    assert "li.dataset.v = String(tr.v || '');" in _SRC
