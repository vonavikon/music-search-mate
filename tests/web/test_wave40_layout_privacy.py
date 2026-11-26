"""Волна 40 (25.11.2026): шапка на узком телефоне и страница приватности.

Поведение шапки в браузере проверяет docs/prototypes/msm-player-real/
feature-layout-narrow.cjs (раздел C: 320-430 px, главная и результаты, до и
после правки). Здесь узы, которые держат стык: три правила шапки, которых
нельзя тихо лишиться, и рассинхрон двух вариантов страницы приватности
(HTML и её markdown-двойника, который отдаёт middleware)."""
import re
from html.parser import HTMLParser
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_COMPONENTS = (_ROOT / "web" / "static" / "styles" / "components.css").read_text(encoding="utf-8")
_PRIVACY_HTML = (_ROOT / "web" / "static" / "privacy" / "index.html").read_text(encoding="utf-8")
_PRIVACY_MD = (_ROOT / "web" / "static" / "privacy.md").read_text(encoding="utf-8")


def _block(css: str, selector: str) -> str:
    """Правило верхнего уровня (с начала строки): в @media есть свои
    .msm-wordmark и .msm-top__actions, они не считаются."""
    start = css.index("\n" + selector + " {") + 1
    return css[start:css.index("}", start)]


def test_header_buttons_share_the_shortfall_instead_of_overflowing():
    """В результатах поиска в шапке седьмая кнопка (вернуться к поиску). Ряд из
    семи по 44 px не помещался: на 375 и 390 px последняя выходила за край
    плашки, на 360 px и уже стояла вне плашки, страница становилась шире
    окна. Теперь воксмарк отдаёт место первым, кнопки делят нехватку поровну
    и не уже 32 px (высота касания 44 px остаётся)."""
    wordmark = _block(_COMPONENTS, ".msm-wordmark")
    assert "flex: 1 1 0;" in wordmark          # места просит ноль, берёт остаток
    assert "min-width: 0;" in wordmark
    assert "max-width: max-content;" in wordmark   # но не больше своего размера
    actions = _block(_COMPONENTS, ".msm-top__actions")
    assert "flex: 0 1 auto;" in actions and "min-width: 0;" in actions
    assert "flex: none" not in actions
    # два класса в селекторе: правило сильнее «flex: none» у .msm-iconbtn и
    # .msm-langbtn (components.css и player.css), где бы те ни стояли
    kids = _block(_COMPONENTS, ".msm-top .msm-top__actions > *")
    assert "flex: 0 1 auto;" in kids and "min-width: 32px;" in kids
    assert ".msm-top .msm-top__actions > *".count(".") == 2


class _MainText(HTMLParser):
    """Заголовки разделов и текст блоков внутри <main>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_main = False
        self.depth = 0
        self.blocks: list[tuple[str, str]] = []
        self.tag = ""
        self.buf: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "main":
            self.in_main = True
            self.depth = 0
        if not self.in_main:
            return
        if tag in ("h1", "h2", "h3", "p", "li"):
            self.tag, self.buf = tag, []
        elif self.tag and tag not in ("br", "img"):
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.in_main:
            return
        if tag == "main":
            self.in_main = False
            return
        if self.tag and self.depth == 0 and tag == self.tag:
            self.blocks.append((self.tag, " ".join("".join(self.buf).split())))
            self.tag, self.buf = "", []
        elif self.tag and self.depth > 0:
            self.depth -= 1

    def handle_data(self, data: str) -> None:
        if self.tag:
            self.buf.append(data)


def _md_plain(md: str) -> str:
    """Markdown-двойник одной строкой: без решёток, маркеров списка и звёздочек."""
    out = []
    for line in md.splitlines():
        line = re.sub(r"^\s*(?:#{1,6}\s+|-\s+)", "", line)
        line = line.replace("**", "")
        out.append(line)
    return " ".join(" ".join(out).split())


def test_privacy_page_and_its_markdown_twin_say_the_same():
    """Ревью 25.11.2026: раздел про реакции и «Do Not Track» дописали в HTML, а
    markdown-двойник (отдаётся по Accept: text/markdown) остался прежним и
    молчал про «не отслеживать». Каждый заголовок и абзац HTML должны
    присутствовать в двойнике дословно."""
    parser = _MainText()
    parser.feed(_PRIVACY_HTML)
    blocks = parser.blocks
    assert [text for tag, text in blocks if tag == "h2"] == [
        "Cookies", "Search events", "Google Analytics", "Do Not Track",
        "Request limits", "Playback"], "состав разделов страницы приватности изменился"
    md = _md_plain(_PRIVACY_MD)
    missing = [text[:70] for _, text in blocks if text and text not in md]
    assert not missing, "в privacy.md нет текста из index.html: %r" % missing


def test_privacy_page_states_do_not_track_rules():
    """Страница обещает то, что сервер делает с 25.11.2026: при «не
    отслеживать» событий поведения не хранится, кука visitor code не
    выдаётся, реакции доходят без кода посетителя, серверные записи о
    поисках и открытиях треков остаются."""
    for text in (_PRIVACY_HTML, _md_plain(_PRIVACY_MD)):
        assert "Do Not Track" in text and "Global Privacy Control" in text
        assert "the server stores none from such requests" in text
        assert "The visitor code cookie is not set." in text
        assert "reactions «То» and «Не то» are delivered anyway" in text
        assert "Server-side records of searches and of tracks opened are kept regardless of this setting." in text
