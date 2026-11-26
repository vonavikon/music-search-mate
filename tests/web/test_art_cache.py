"""Валидация локального кеша обложек /artcache (собирает scripts/build_art_cache.py).

Кеш - артефакт ЛОКАЛЬНОЙ сборки (в git не лежит, на стенд уходит rsync'ом
вне дерева sync.sh), поэтому при отсутствии кеша тесты молча пропускаются:
CI на чистом чекауте их не увидит. После ручного запуска сборки
(``python3 scripts/build_art_cache.py``) прогон обязателен: манифест,
файлы и альбомные метаданные (волна 27: year у каждой записи) сверяются
с диском.
"""
import json
from pathlib import Path

import pytest

ARTCACHE = Path(__file__).resolve().parents[2] / "web" / "static" / "artcache"
MANIFEST = ARTCACHE / "manifest.json"

# Параметры сборки волны 28 (держать синхронно с scripts/build_art_cache.py):
# качество до 1200x1200bb, пул артистов 941, набор 894 -> 2001 (волна 27
# держала 70КБ/32МБ - лимиты подняты решением владельца).
WAVE28_MIN_ITEMS = 2000
FILE_LIMIT = 250 * 1024   # каждый обложка-файл строго меньше 250КБ
TOTAL_LIMIT = 300 * 1024 * 1024  # суммарный размер кеша меньше 300МБ
SMALL_FILE = 15 * 1024    # фолбэки 200x200 не должны оставаться (волна 28)

# Записи без года: альбом удалён из iTunes (источник года), обложка валидна.
# Если пара снова появляется в сторе - сборка сама доливает год и запись
# отсюда можно убрать.
DELISTED_NO_YEAR = {
    ("Sofiya Rotaru", "Я же его любила - Single"),
    ("Sofiya Rotaru", "Одна калина - Single"),
}

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists(), reason="локальный artcache не собран (scripts/build_art_cache.py)"
)


def _entries() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_is_valid_json_list():
    entries = _entries()
    assert isinstance(entries, list) and entries


def test_manifest_grew_by_wave28_target():
    """Волна 28: пул 941 артист, набор расширен 894 -> 2001 обложки."""
    assert len(_entries()) >= WAVE28_MIN_ITEMS


def test_every_entry_has_album_metadata():
    """Альбомные данные для колоды: artist/album непустые, year - int (волна 27).

    Фронт читает полные ключи file/artist/album/genre (web/static/app.js);
    year добавлен волной 27 без переименования существующих полей.
    Исключение - DELISTED_NO_YEAR: альбом удалён из iTunes, года в источнике нет.
    """
    for entry in _entries():
        assert isinstance(entry.get("file"), str) and entry["file"].endswith(".jpg")
        assert str(entry.get("artist", "")).strip(), entry
        assert str(entry.get("album", "")).strip(), entry
        assert "genre" in entry, entry
        if (entry.get("artist"), entry.get("album")) in DELISTED_NO_YEAR:
            continue
        year = entry.get("year")
        assert isinstance(year, int) and 1000 < year < 3000, entry


def test_every_file_exists_jpeg_and_within_limits():
    entries = _entries()
    total = 0
    for entry in entries:
        path = ARTCACHE / entry["file"]
        assert path.is_file(), entry["file"]
        data = path.read_bytes()
        assert data[:3] == b"\xff\xd8\xff", entry["file"]  # JPEG-магия
        assert len(data) < FILE_LIMIT, entry["file"]
        assert len(data) >= SMALL_FILE, entry["file"]  # без фолбэков 200x200
        total += len(data)
    assert total < TOTAL_LIMIT


def test_files_unique_and_no_orphans():
    """Манифест покрывает все jpg кеша один-к-одному (нумерация 000.jpg..)."""
    entries = _entries()
    files = [entry["file"] for entry in entries]
    assert len(files) == len(set(files))
    on_disk = {p.name for p in ARTCACHE.glob("*.jpg")}
    assert set(files) == on_disk
