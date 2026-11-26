"""Тесты лимита и очереди готовок /api/stream (волна 52, security).

«Дорогой маршрут под замок»: (1) почасовой лимит WEB_STREAM_PER_HOUR по IP
(+ подсеть x5 WEB_STREAM_SUBNET_PER_HOUR) жжёт ТОЛЬКО готовки — кеш-промах
определяется дёшево ДО съёма слота (проба поверх WebMedia._audio_path), и
повторное слушание готового файла (включая Range-перемотки) бесплатно; (2)
сами готовки — глобальный семафор WEB_STREAM_PREP_CONCURRENCY с очередью и
потолком ожидания WEB_STREAM_PREP_WAIT_SEC: не дождался — 503 «аудио
готовится». Метрики: msm_stream_prep_inflight/waiting (гейджи),
msm_stream_rejected_total{reason=rate|busy}.

Медиа-слой — FakeMedia (prepare = asyncio.sleep + счётчики одновременности;
_audio_path один-в-один как у WebMedia: Path готового файла или None).
Приложение живое, сети нет (изоляция WEB_DATA_DIR в conftest.py). Запросы —
httpx.ASGITransport в одном event loop: asyncio.gather даёт настоящую
параллельность маршрута (TestClient гоняет запросы по одному).
"""
import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from prometheus_client import REGISTRY

import web.app as web_app
from web import metrics as web_metrics  # noqa: F401 — регает метрики импортом


def _vid(i: int) -> str:
    """Различные валидные video_id (11 символов [0-9a])."""
    return f"{i:010d}a"


class FakeMedia:
    """Подмена app.state.media: готовка = asyncio.sleep(delay) + счётчики.

    Хит «кеша» (id в ready) готовит мгновенно и не считается готовкой — как
    WebMedia.prepare на готовом файле. gauge_snapshots снимает
    msm_stream_prep_inflight в момент каждой готовки: маршрут инкрементит
    гейдж ДО вызова prepare, так что снапшоты видят честную глубину семафора.
    """

    def __init__(self, path, delay: float = 0.15):
        self._path = path
        self.delay = delay
        self.ready: set[str] = set()
        self.calls = 0
        self.inflight = 0
        self.max_inflight = 0
        self.gauge_snapshots: list[float] = []

    def _audio_path(self, video_id: str):
        return self._path if video_id in self.ready else None

    async def prepare(self, video_id: str):
        if video_id in self.ready:  # кеш-хит: мгновенно, без готовки
            return self._path
        self.calls += 1
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        self.gauge_snapshots.append(_sample("msm_stream_prep_inflight"))
        try:
            await asyncio.sleep(self.delay)
            self.ready.add(video_id)
            return self._path
        finally:
            self.inflight -= 1

    def touch(self, video_id: str) -> None:
        pass


def _sample(name: str, **labels) -> float:
    """Значение сэмпла из глобального REGISTRY (0, если серии ещё нет)."""
    return REGISTRY.get_sample_value(name, labels or None) or 0.0


@pytest.fixture
def track(tmp_path):
    """«Готовый аудиофайл» — audio_response делает stat и режет по Range."""
    p = tmp_path / "track.m4a"
    p.write_bytes(b"ab" * 4096)
    return p


def _env(monkeypatch, tmp_path, **env):
    """env-ручки: лестница поиска/скачивания выключена, всё остальное — тест."""
    base = {"BOT_TOKEN": "test-token", "BOTHUB_API_KEY": "",
            "LASTFM_API_KEY": "", "WEB_CLEANUP_INTERVAL_SEC": "0",
            "WEB_MEDIA_CACHE_DIR": str(tmp_path / "web-media"),
            "WEB_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SESSION_RATE_LIMIT_PER_HOUR": "100000",
            "WEB_SUBNET_RATE_LIMIT_PER_HOUR": "100000"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)


@asynccontextmanager
async def _client(monkeypatch, tmp_path, media, **env):
    """Живое приложение + подменённый app.state.media + async-клиент.

    lifespan стартует вручную (app.router.lifespan_context): он же ставит
    настоящий meta_cache (bump_plays в tmp), состояние чистится с выходом.
    """
    _env(monkeypatch, tmp_path, **env)
    app = web_app.create_app()
    async with app.router.lifespan_context(app):
        app.state.media = media
        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test") as client:
            yield client


# ---------- (а) семафор готовок ----------

async def test_prep_semaphore_caps_concurrency(monkeypatch, tmp_path, track):
    """10 ОДНОВРЕМЕННЫХ дорогих запросов: в семафоре максимум 3 готовки
    (WEB_STREAM_PREP_CONCURRENCY), остальные ждут очереди; потолок ожидания
    не сработал — все 10 доиграли до 200, готовок ровно 10."""
    media = FakeMedia(track, delay=0.15)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PREP_CONCURRENCY="3",
                       WEB_STREAM_PREP_WAIT_SEC="10") as c:
        responses = await asyncio.gather(*(
            c.get(f"/api/stream/{_vid(i)}") for i in range(10)))
    assert [r.status_code for r in responses] == [200] * 10
    assert media.calls == 10            # каждый скачал свой трек
    assert media.max_inflight == 3      # семафор пропустил ровно три
    assert max(media.gauge_snapshots) == 3  # msm_stream_prep_inflight честен


async def test_ready_file_served_without_semaphore(monkeypatch, tmp_path,
                                                   track):
    """Отдача ГОТОВОГО файла мимо семафора и лимита: единственный слот занят
    долгой готовкой, но хиты готового не ждут (никаких 503) и готовок не
    плодят (calls == 1)."""
    media = FakeMedia(track, delay=0.4)
    media.ready.add(_vid(0))            # этот трек уже «в кеше»
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PREP_CONCURRENCY="1",
                       WEB_STREAM_PREP_WAIT_SEC="0.05") as c:
        cook = asyncio.create_task(c.get(f"/api/stream/{_vid(1)}"))
        await asyncio.sleep(0.1)        # готовка заняла единственный слот
        hits = await asyncio.gather(*(
            c.get(f"/api/stream/{_vid(0)}") for _ in range(3)))
        assert all(r.status_code == 200 for r in hits)
        assert (await cook).status_code == 200
    assert media.calls == 1             # хиты ничего не готовили


# ---------- (б) потолок ожидания очереди ----------

async def test_prep_queue_ceiling_503(monkeypatch, tmp_path, track):
    """Семафор 1, готовка 0.5с, потолок ожидания 0.05с: один готовит, двое
    не дождались — 503 «аудио готовится, попробуйте через минуту» (RU/EN по
    lang), готовка при этом ровно одна (недождавшиеся не готовят)."""
    media = FakeMedia(track, delay=0.5)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PREP_CONCURRENCY="1",
                       WEB_STREAM_PREP_WAIT_SEC="0.05") as c:
        responses = await asyncio.gather(
            c.get(f"/api/stream/{_vid(0)}"),
            c.get(f"/api/stream/{_vid(1)}?lang=en"),
            c.get(f"/api/stream/{_vid(2)}"))
    assert sorted(r.status_code for r in responses) == [200, 503, 503]
    assert media.calls == 1
    for r in responses:
        if r.status_code != 503:
            continue
        if "lang=en" in str(r.request.url):
            assert r.json()["detail"] == \
                "Audio is being prepared, try again in a minute."
        else:
            assert r.json()["detail"] == \
                "Аудио готовится, попробуйте через минуту."


# ---------- (в) почасовой лимит по IP ----------

async def test_stream_rate_limit_429(monkeypatch, tmp_path, track):
    """WEB_STREAM_PER_HOUR=2: две готовки проходят (X-RateLimit-Remaining
    тает 1 -> 0), третья — 429 с внятным detail/retry_after/remaining=0 и
    заголовками Retry-After/X-RateLimit-Remaining; фейк не готовил третий."""
    media = FakeMedia(track, delay=0.0)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PER_HOUR="2") as c:
        first = await c.get(f"/api/stream/{_vid(0)}")
        assert first.status_code == 200
        assert first.headers["x-ratelimit-remaining"] == "1"
        second = await c.get(f"/api/stream/{_vid(1)}")
        assert second.status_code == 200
        assert second.headers["x-ratelimit-remaining"] == "0"
        third = await c.get(f"/api/stream/{_vid(2)}")
        assert third.status_code == 429
        body = third.json()
        assert body["detail"] == \
            "Слишком много треков за час, подождите немного и попробуйте снова."
        assert body["remaining"] == 0
        assert isinstance(body["retry_after"], int) and body["retry_after"] >= 1
        assert int(third.headers["retry-after"]) == body["retry_after"]
        assert third.headers["x-ratelimit-remaining"] == "0"
        # EN-локализация того же отказа
        en = await c.get(f"/api/stream/{_vid(3)}?lang=en")
        assert en.status_code == 429
        assert en.json()["detail"] == \
            "Too many tracks this hour, please wait and try again."
    assert media.calls == 2             # третий отбился ДО готовки


# ---------- (г) кеш-хиты бесплатны ----------

async def test_stream_cache_hits_free(monkeypatch, tmp_path, track):
    """Лимит 2/ч: повторное слушание и Range-перемотки ГОТОВОГО слотов не
    жгут (remaining на хитах не падает), и после исчерпания лимита хит
    всё равно проходит — проба кеша стоит ДО съёма слота (как у resolve)."""
    media = FakeMedia(track, delay=0.0)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PER_HOUR="2") as c:
        first = await c.get(f"/api/stream/{_vid(0)}")
        assert first.status_code == 200
        assert first.headers["x-ratelimit-remaining"] == "1"
        for _ in range(3):              # слушаю снова + перемотки — бесплатно
            hit = await c.get(f"/api/stream/{_vid(0)}",
                              headers={"Range": "bytes=0-99"})
            assert hit.status_code == 206
            assert hit.headers["x-ratelimit-remaining"] == "1"
        second = await c.get(f"/api/stream/{_vid(1)}")   # вторая готовка
        assert second.status_code == 200
        assert second.headers["x-ratelimit-remaining"] == "0"
        # лимит исчерпан: НОВАЯ готовка — 429, но хит готового проходит
        assert (await c.get(f"/api/stream/{_vid(2)}")).status_code == 429
        assert (await c.get(f"/api/stream/{_vid(0)}")).status_code == 200
    assert media.calls == 2             # готовок ровно две, хиты — мимо


# ---------- (д) метрики очереди ----------

async def test_stream_metrics_rejected_and_gauges(monkeypatch, tmp_path,
                                                  track):
    """msm_stream_rejected_total{reason=rate} растёт на 429, {reason=busy} —
    на 503 (ровно по числу отказов); гейджи msm_stream_prep_inflight/waiting
    после шторма возвращаются в ноль (нет утечки inc без dec)."""
    rate0 = _sample("msm_stream_rejected_total", reason="rate")
    busy0 = _sample("msm_stream_rejected_total", reason="busy")

    media = FakeMedia(track, delay=0.0)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PER_HOUR="1") as c:
        assert (await c.get(f"/api/stream/{_vid(0)}")).status_code == 200
        assert (await c.get(f"/api/stream/{_vid(1)}")).status_code == 429
    assert _sample("msm_stream_rejected_total", reason="rate") == rate0 + 1

    media = FakeMedia(track, delay=0.4)
    async with _client(monkeypatch, tmp_path, media,
                       WEB_STREAM_PER_HOUR="10",
                       WEB_STREAM_PREP_CONCURRENCY="1",
                       WEB_STREAM_PREP_WAIT_SEC="0.05") as c:
        rs = await asyncio.gather(*(
            c.get(f"/api/stream/{_vid(i)}") for i in range(3)))
    assert sorted(r.status_code for r in rs) == [200, 503, 503]
    assert _sample("msm_stream_rejected_total", reason="busy") == busy0 + 2

    assert _sample("msm_stream_prep_inflight") == 0
    assert _sample("msm_stream_prep_waiting") == 0
