"""Общие фикстуры веб-тестов.

WEB_DATA_DIR уводит SQLite аналитики (web-events.db + web-events.salt) в
tmp_path каждого теста: тесты никогда не пишут в data/ репозитория.
Autouse-фикстура function-scope срабатывает до создания приложения.
"""
import pytest


@pytest.fixture(autouse=True)
def _web_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_DATA_DIR", str(tmp_path / "web-data"))
    # тестовый http-стенд: Secure-куки (волна 60, всегда в проде) здесь
    # выключены — TestClient не хранит Secure по http и ломал бы цепочки
    # сессий; дефолт-поведение проверяет test_netsec через delenv
    monkeypatch.setenv("WEB_COOKIE_SECURE", "0")


@pytest.fixture(autouse=True)
def _no_real_subprocess(monkeypatch):
    """Реальные подпроцусы запрещены: быстрый путь web/media.py (_run_cmd)
    запускает живой yt-dlp/ffmpeg. Тесты в этой папке мокают движковый слой
    (MediaService.download_audio), а не подпроцессы, — по умолчанию подменяем
    web.media._run_cmd отказом (rc=1): prepare сразу уходит в движковый
    фолбэк, который каждый тест мокает сам. Тесты быстрого пути переопределяют
    _run_cmd своей подменой поверх этой (monkeypatch — LIFO)."""
    async def _refuse(args, timeout):
        return 1, b"real subprocess disabled in web tests"

    monkeypatch.setattr("web.media._run_cmd", _refuse)
    # Серверный prewarm аудио (волна 15) по умолчанию выключен: иначе
    # SSE-тесты с ok-ответом дёргали бы media.prepare -> движковую сеть.
    # Тест самого prewarm включает флаг и мокает prepare точечно.
    monkeypatch.setenv("WEB_AUDIO_PREWARM", "0")


@pytest.fixture(autouse=True)
def _no_musicbrainz(monkeypatch):
    """в.33, п.6: MusicBrainz release-search (лейбл альбома) по умолчанию
    молчит — тесты tests/web офлайновые, как и для остальных источников
    (Last.fm/LLM мокают сами тесты). «Молчит» = полей album_label/
    album_tracks_total нет — прежний контракт карточки; тесты волны 33
    мокают web.pipeline._mb_release_info поверх (monkeypatch — LIFO)."""
    async def _silent(artist, album):
        return None, None

    from web import pipeline as _web_pipeline
    monkeypatch.setattr(_web_pipeline, "_mb_release_info", _silent)


@pytest.fixture(autouse=True)
def _no_langfuse_export(monkeypatch):
    """Ключи langfuse из окружения/.env разработчика не должны поднимать
    экспортёр в тестах: WebPipeline.search/resolve зовёт tracing.init, и
    OTEL-экспортёр долбился бы в мёртвый локальный langfuse
    (127.0.0.1:3100), засоряя вывод тестов. Снимаем LANGFUSE_*/WEB_LANGFUSE_*
    и прижимаем пустой строкой: чистого delenv мало — _build_config() зовёт
    load_dotenv(), который вернул бы ключи из .env (уже выставленные
    переменные он не перекрывает). Пустое значение = трейсинг выключен
    (паттерн LASTFM_API_KEY); прод-путь не меняется."""
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                 "LANGFUSE_HOST", "LANGFUSE_BASE_URL",
                 "LANGFUSE_ENVIRONMENT",
                 "WEB_LANGFUSE_PUBLIC_KEY", "WEB_LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(name, "")
