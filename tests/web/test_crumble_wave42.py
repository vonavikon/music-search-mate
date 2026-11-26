"""Волна 42: по «Не то» карточка рассыпается на осколки (заявка владельца 26.11,
пункт 3: слайд вправо не подошёл).

Поведение в браузере проверяет docs/prototypes/msm-player-real/acceptance-merged.cjs
(сцены 39 и 39a). Здесь узы, которые держат договорённости ревью 26.11:
очистка клонов, уборка после полёта (в том числе в скрытой вкладке), отсутствие
блика входа в клонах, «уменьшить движение» и прежние 380 мс до поиска."""
import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC = (_ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
_CSS = (_ROOT / "web" / "static" / "styles" / "components.css").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    i = _SRC.index(f"const {name} = ")
    return _SRC[i:_SRC.index("\n  };", i)]


def test_miss_handler_cumbles_and_keeps_the_next_search_at_380ms():
    handler = _SRC[_SRC.index("missBtn.addEventListener('click', () => {"):]
    handler = handler[:handler.index("hitFlank = makeFlank(hitBtn")]
    assert "crumbleCard(card, missBtn);" in handler
    assert "card.classList.add('is-crumble');" in handler
    assert "window.setTimeout(proceed, 380);" in handler
    # «уменьшить движение»: осколков нет, следующий поиск сразу
    assert handler.index("if (prefersReducedMotion()) { proceed(); return; }") < handler.index("crumbleCard(card, missBtn);")
    # оригинал спрятан на месте: is-drop вместе с is-crumble даёт «без сдвига и перехода»
    assert "card.classList.add('is-drop');" in handler and handler.index("card.classList.add('is-drop');") < handler.index("card.classList.add('is-crumble');")


def test_clones_are_scrubbed_and_cleaned_up():
    fn = _fn("crumbleCard")
    # блик входа в клонах спрятан, а не снят: иначе встаёт полосой посреди осколков,
    # а при снятии сбивается перенос прокрутки по номеру элемента
    assert "tpl.querySelectorAll('.liq-sweep').forEach((n) => { n.style.visibility = 'hidden'; });" in fn
    assert ".liq-sweep').forEach((n) => n.remove())" not in fn
    assert "wrap.inert = true;" in fn and "wrap.setAttribute('aria-hidden', 'true');" in fn
    assert "if (n.hasAttribute('id')) n.removeAttribute('id');" in fn
    assert "/^aria-/.test(n.attributes[i].name)" in fn
    # уборка: по времени, страховкой и при уходе со вкладки; слушатель снимается
    assert "window.setTimeout(finish, CRUMBLE_MS + CRUMBLE_STAGGER_MS + 200);" in fn
    assert "document.addEventListener('visibilitychange', finish, { once: true });" in fn
    assert "document.removeEventListener('visibilitychange', finish);" in fn
    assert "anims.forEach((a) => { try { a.cancel(); } catch (e) { } });" in fn
    # эффект декоративный: не смог — карточка просто исчезла
    assert re.search(r"\} catch \(e\) \{\n\s+/\* эффект декоративный.*?\n\s+if \(wrap\.isConnected\) wrap\.remove\(\);\n\s+return;", fn, re.S)


def test_flight_ends_before_the_next_search():
    ms = re.search(r"const CRUMBLE_MS = (\d+);", _SRC)
    stagger = re.search(r"const CRUMBLE_STAGGER_MS = (\d+);", _SRC)
    assert ms and stagger and int(ms.group(1)) + int(stagger.group(1)) < 380


def test_styles_are_scoped_and_obey_reduced_motion():
    for rule in (".msm-card.is-drop.is-crumble {", ".msm-crumbs {", ".msm-crumbs .msm-crumb {", ".msm-crumbs__frost {"):
        assert rule in _CSS, rule
    wrap = _CSS[_CSS.index(".msm-crumbs {"):]
    wrap = wrap[:wrap.index("}")]
    assert "position: fixed;" in wrap and "pointer-events: none;" in wrap
    # страховка «уменьшить движение»: обёртка скрыта в одном из блоков этого media query
    opener = "@media (prefers-reduced-motion: reduce)"
    starts = [i for i in range(len(_CSS)) if _CSS.startswith(opener, i)]
    assert starts and any(".msm-crumbs { display: none; }" in _CSS[i:_CSS.index("\n}\n", i)] for i in starts)
