"""Волна 39 (24.11): место для лирики в доке растёт при наведении.

Поведение проверяет раннер в браузере (docs/prototypes/msm-player-real/
acceptance-merged.cjs, сцена 44). Здесь узы, которые держат стык: разметка
карточки, слушатели только для указателей с наведением, «уменьшить
движение», и общая проверка на код, проглоченный комментарием."""
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = (_ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
_HTML = (_ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
_CSS = (_ROOT / "web" / "static" / "styles" / "player.css").read_text(encoding="utf-8")

# строка кода с отступом внутри комментария: так выглядит определение,
# которое закрылось не там и проглотило следующий за ним код
_CODE_LINE = re.compile(r"\n[ \t]+(?:const |let |var |function |async function |class |if \(|return\b|document\.|window\.|await )")


def test_app_js_comments_hold_no_code():
    """24.11 вставка перед разделом «rAF-тик дока» потеряла закрывающие знаки
    комментария: следующий за ним код до чужой */ стал комментарием, синтаксис
    остался верным, а тик дока исчез на странице. Ни один блок-комментарий
    не незамкнут и не содержит строк кода."""
    i, spans = 0, []
    while True:
        a = _SRC.find("/*", i)
        if a < 0:
            break
        b = _SRC.find("*/", a + 2)
        assert b >= 0, "незамкнутый комментарий /* на строке %d" % (_SRC.count("\n", 0, a) + 1,)
        spans.append((a, b))
        i = b + 2
    assert _SRC.count("/*") == len(spans) and _SRC.count("*/") == len(spans)
    swallowed = [_SRC.count("\n", 0, a) + 1 for a, b in spans if _CODE_LINE.search(_SRC[a:b])]
    assert not swallowed, "внутри комментария строки кода, начинающиеся на строках %s" % swallowed


def test_lyrics_box_markup_and_styles():
    assert '<div class="msm-lyricsbox" id="dockLyricsBox" aria-hidden="true">' in _HTML
    assert '<div class="msm-lyricsbox__lines" id="dockLyricsBoxLines"></div>' in _HTML
    closed = _CSS[_CSS.index(".msm-lyricsbox {"):_CSS.index(".msm-lyricsbox.is-open {")]
    assert "pointer-events: none;" in closed and "visibility: hidden;" in closed
    assert "width: min(560px, calc(100vw - 24px));" in closed
    # потолок карточки в переменной: app.js закрепляет высоту открытой
    # карточки как min(прежняя высота, потолок), поэтому при уменьшении окна
    # закрепление не может стать выше потолка
    assert "--msm-lyrbox-max: min(45vh, 320px);" in closed
    assert "max-height: var(--msm-lyrbox-max);" in closed
    assert "overflow-wrap: anywhere;" in _CSS[_CSS.index(".msm-lyricsbox__line {"):]
    reduce = _CSS[_CSS.index("/* при «уменьшить движение» карточка не поднимается"):]
    assert ".msm-lyricsbox.is-open {" in reduce and "transition-property: opacity, visibility;" in reduce


def test_hover_listeners_are_gated():
    """Слушатели наведения вешаются только при (hover: hover), касание
    игнорируется, карточка закрывается с отсрочкой и по пустой очереди."""
    gate = _SRC.index("dockEls.dockLyricsBox && window.matchMedia('(hover: hover)').matches) {")
    block = _SRC[gate:gate + 2600]
    assert "if (e.pointerType === 'touch') return;" in block
    assert "dockLyricsBoxOpen(true);" in block
    assert "dockLyricsBoxArmClose();" in block
    assert "dockHover = true;" in block and "dockExpand();" in block
    assert "window.setTimeout(() => dockLyricsBoxOpen(false), 220)" in _SRC
    hide = _SRC.index("const dockHideAll = () => {")
    assert "dockLyricsBoxOpen(false);" in _SRC[hide:hide + 400]
    assert "dockMiniArm();                 /* как собственный уход из дока" in block


def test_card_review_fixes():
    """Правки по независимому ревью 24.11: простой текст в карточке это строки,
    карточка ставится по расчётной геометрии дока (не по прямому углу во время
    анимации), при смене трека ждёт лирику нового, уход из карточки снова
    взводит таймер свёртки дока."""
    fill = _SRC[_SRC.index("const dockLyricsBoxFill = () => {"):]
    fill = fill[:fill.index("const dockLyricsBoxMark")]
    assert "node.textContent = typeof ln === 'string' ? ln : String((ln && ln.text) || '');" in fill
    place = _SRC[_SRC.index("const dockLyricsBoxPlace = () => {"):]
    place = place[:place.index("const dockLyricsBoxFill")]
    assert "bottomCss + dockEls.dock.offsetHeight + 10" in place
    assert "parseFloat(getComputedStyle(dockEls.dock).bottom) || 0" in place
    assert "dock.lrcSettledKey === dock.lrcKey) dockLyricsBoxOpen(false);" in _SRC
    assert "else dockLyricsBoxHold();" in _SRC   # с 24.11 (проверка в Firefox): ждать, держа высоту
    fetch_ = _SRC[_SRC.index("const lyricsFetch = (key, qs) => {"):]
    fetch_ = fetch_[:fetch_.index("const VOLUME_KEY")]
    assert "if (lyricsInflight[key] === p) delete lyricsInflight[key];" in fetch_
    assert "lyricsInflight[key] === base" not in fetch_


def test_search_chip_does_not_cover_the_card():
    """Чип поиска и карточка с одним z-index: карточка позже в документе."""
    assert _HTML.index('id="searchChip"') < _HTML.index('id="dockLyricsBox"')


def test_card_keeps_height_while_next_lyrics_travel():
    """Проверка в Firefox 24.11.2026: при смене трека карточка очищалась,
    сжималась под курсором, срабатывал pointerleave, и она закрывалась.
    Теперь прежние строки скрыты, но держат высоту, а высота открытой
    карточки закреплена до закрытия.

    Ревью 25.11: закрепление было в пикселях на колонке строк и при
    уменьшении окна вылезало за карточку на док (карточка не выше 45vh, а
    колонка держала прежние 318 px). Теперь закрепляет высоту сама карточка,
    и не выше своего потолка."""
    assert "else dockLyricsBoxHold();" in _SRC
    assert "host.style.visibility = 'hidden';" in _SRC[_SRC.index("const dockLyricsBoxHold = () => {"):]
    fill = _SRC[_SRC.index("const dockLyricsBoxFill = () => {"):]
    fill = fill[:fill.index("const dockLyricsBoxMark")]
    # условие и закрепление проверяются одной строкой: инверсия условия
    # (закреплять закрытую карточку) не проходит
    assert ("if (dock.lrcBoxOpen && host.offsetHeight > 40) {\n"
            "      dockEls.dockLyricsBox.style.minHeight = 'min(' + dockEls.dockLyricsBox.offsetHeight "
            "+ 'px, var(--msm-lyrbox-max))';\n"
            "    }") in fill
    assert "host.style.minHeight" not in _SRC        # колонка строк больше ничего не держит
    assert "host.style.visibility = '';" in fill
    clear = _SRC[_SRC.index("const dockLyricsBoxClear = () => {"):]
    clear = clear[:clear.index("const dockLyricsBoxHold")]
    assert ("host.innerHTML = '';\n"
            "    if (dockEls.dockLyricsBox) dockEls.dockLyricsBox.style.minHeight = '';\n"
            "    host.style.visibility = '';") in clear
