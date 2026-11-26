"""Формат B - основной (и единственный) лейаут карточки поиска (волна 43).

Прежде у карточки было два лейаута: A (вертикальная колонка) и B
(?layout=b, горизонтальный ряд «обложка слева + мета-стек»). Волна 43
сделала B безусловным: URL-параметр ?layout=b больше не читается (старые
ссылки с ним работают как обычные - параметр игнорируется), A-ветки
удалены из app.js. Тест - статический анализ исходника (паттерн
test_front_no_dynamic_innerhtml в test_abuse.py): DOM фронтенда в pytest
не поднимается, контракт проверяем по коду.
"""
import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"


def _src():
    return _SRC.read_text(encoding="utf-8")


def test_layout_url_param_not_read():
    """?layout=b (и любой layout=) больше не читается: B безусловный,
    старые ссылки с параметром работают как обычные (игнорируется)."""
    src = _src()
    assert "get('layout')" not in src
    assert "get(\"layout\")" not in src
    assert "state.layB" not in src


def test_card_built_as_b_unconditionally():
    """renderCard собирает ТОЛЬКО горизонтальный ряд B: класс msm-card_layb
    вешается безусловно, A-сборка (msm-card__body) не конструируется."""
    src = _src()
    assert "card.classList.add('msm-card_layb')" in src
    assert "main.appendChild(layRow)" in src
    # A-ветка удалена: тело вертикальной сборки больше не создаётся
    assert "el('div', 'msm-card__body')" not in src
    # ветвления по формату не осталось
    assert not re.search(r"state\.layB\s*\?", src)


def test_skeleton_built_as_b():
    """Скелетон карточки повторяет верх формата B без условий."""
    src = _src()
    assert "sk.classList.add('msm-card_layb')" in src


def test_history_minicards_b():
    """Мини-карточки «Недавних» - горизонтальная сборка B: класс
    msm-history_layb ставится на блок истории безусловно (не toggle)."""
    src = _src()
    assert "historySection.classList.add('msm-history_layb')" in src
    assert "historySection.classList.toggle('msm-history_layb'" not in src
