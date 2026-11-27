"""Порог почти нуля в rerank_pool (27.11.2026, коммит 6bc107e, бэклог 43).

Прод 25.11: повтор «Emotional Oranges - West Coast Love» на сайте. Уточнение
пошло в rerank_pool (один вызов модели ранжирования по запасу прошлых
кандидатов, без нового поиска на YouTube). Модель поставила всем десяти
оценку 0.0 и написала, что оригинальная студийная запись среди кандидатов не
найдена. Сайт показал запись виртуального концерта: при равных оценках
порядок решает video_id, а идентификатор концерта начинается с дефиса и
сортируется первым.

Теперь после сортировки стоит тот же порог, что в обычном поиске
(_near_zero_scores: лучший скор строго ниже 0.25 И три следующих строго ниже
0.05). Порог сработал: rerank_pool возвращает None, пишет в журнал строку
«rerank pool: nothing usable» и ставит трейсу метку rerank-gate. None для
обоих вызывающих (шов уточнения сайта и _handle_refine бота) означает полный
поиск.

Сеть на время каждого теста запрещена общей autouse-фикстурой _no_network
(tests/conftest.py) на весь набор.
Стиль как в tests/test_rank_id_repair.py.
"""
import copy
import logging
import time
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import User

import bot.handler as handler
from services import tracing
from services.llm_search import Candidate, SearchOut, rerank_pool
from services.tracing import SearchTrace

_DESC = "Emotional Oranges - West Coast Love"
_SHOW = "-CLoMjSil30"        # запись виртуального концерта: её показал сайт
_GATE_LOG = "rerank pool: nothing usable"
_REUSE_LOG = "rerank pool: in="     # строка успешного ре-ранга

# Ответ прода 25.11.2026 08:49:02 UTC (трейс 3c2352834ca84880a86e4406420de04e):
# десять кандидатов в том порядке, в каком их видела модель, и её ответ.
# Копия /tmp/msm-probe-44/rerank_2511.json, файл тест не читает. В трейсе
# скрыты просмотры первых двух кандидатов (там округлённые заглушки), названия
# двух последних восстановлены по идентификаторам из ответа модели.
_PROD = {
    "candidates": [
        {"video_id": "7QYH0ni7oGw", "title": "Lies You Tell",
         "channel": "Emotional Oranges", "duration": 203, "views": 9000000,
         "is_noise": False},
        {"video_id": "ofIyRpGnvq0", "title": "Emotional Oranges - Motion [Official Music Video]",
         "channel": "Emotional Oranges", "duration": 221, "views": 5000000,
         "is_noise": False},
        {"video_id": "-CLoMjSil30", "title":
         "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios",
         "channel": "Emotional Oranges", "duration": 647, "views": 62157,
         "is_noise": False},
        {"video_id": "9IfPc0MxPUA", "title": "Bounce",
         "channel": "Emotional Oranges", "duration": 173, "views": 909251,
         "is_noise": False},
        {"video_id": "1jFl__v2MKA", "title": "West Coast Love - Stuck",
         "channel": "RickyJamesQ", "duration": 245, "views": 362,
         "is_noise": False},
        {"video_id": "7_07tp3QR2Y", "title": "Regina George - 🎶Emotional Oranges - West Coast Love",
         "channel": "ZHANLUEJI", "duration": 84, "views": 735,
         "is_noise": False},
        {"video_id": "DA1c3aM1Za8", "title": "【中文歌詞】 Emotional Oranges - West Coast Love",
         "channel": "takeaglimpse", "duration": 214, "views": 887,
         "is_noise": False},
        {"video_id": "HUrqdGG6TJU", "title":
         "Emotional Oranges - West Coast Loveㅣ[2025년 A.S.A 정기공연]",
         "channel": "인하공전 A.S.A", "duration": 192, "views": 61,
         "is_noise": False},
        {"video_id": "MDDvdIGBqGE", "title":
         "emotional oranges - west coast love (tradução/legendado)",
         "channel": "lyrics translate", "duration": 210, "views": 120,
         "is_noise": False},
        {"video_id": "MHp_fC7yrqM", "title": "West Coast Love",
         "channel": "Someone Else", "duration": 200, "views": 50,
         "is_noise": False},
    ],
    "rank": {
        "ranked": [
            {"video_id": "7_07tp3QR2Y", "score": 0.0, "rationale": "noise, short clip"},
            {"video_id": "DA1c3aM1Za8", "score": 0.0, "rationale": "noise, lyrics video"},
            {"video_id": "HUrqdGG6TJU", "score": 0.0, "rationale": "noise, live cover"},
            {"video_id": "MDDvdIGBqGE", "score": 0.0, "rationale": "noise, translated lyrics"},
            {"video_id": "MHp_fC7yrqM", "score": 0.0, "rationale": "wrong artist and track"},
            {"video_id": "1jFl__v2MKA", "score": 0.0, "rationale": "wrong artist, mashup"},
            {"video_id": "7QYH0ni7oGw", "score": 0.0, "rationale": "wrong track"},
            {"video_id": "ofIyRpGnvq0", "score": 0.0, "rationale": "wrong track"},
            {"video_id": "-CLoMjSil30", "score": 0.0, "rationale": "wrong format, virtual show"},
            {"video_id": "9IfPc0MxPUA", "score": 0.0, "rationale": "wrong track"},
        ],
        "best_index": 0,
        "confidence": "low",
        "verdict": "Emotional Oranges — West Coast Love. Оригинальная студийная запись не найдена среди кандидатов.",
        "need_clarify": False,
        "clarify_question": "",
    },
}
_PROD_IDS = [c["video_id"] for c in _PROD["candidates"]]


class _FakeObs:
    """Дочернее наблюдение трейса (поколение модели, шаг)."""

    def __init__(self, name, **kw):
        self.name, self.kw, self.finished, self.ended = name, kw, None, False

    def update(self, output=None, **kw):
        self.finished = {"output": output, **kw}

    def end(self):
        self.ended = True


class _FakeRoot(_FakeObs):
    """Корень трейса: копит обновления (метки идут через metadata)."""

    def __init__(self, name):
        super().__init__(name)
        self.children, self.updated = [], {}

    def start_observation(self, **kw):
        child = _FakeObs(kw.get("name"), **kw)
        self.children.append(child)
        return child

    def update(self, output=None, **kw):
        self.updated.update(output=output, **kw)


class _FakeClient:
    """Подставной клиент для tracing.init(_inject=...): без сети и без SDK."""

    def __init__(self):
        self.traces = []

    def start_observation(self, **kw):
        root = _FakeRoot(kw.get("name"))
        self.traces.append((kw, root))
        return root

    def create_score(self, **kw):
        pass

    def shutdown(self):
        pass


@pytest.fixture
def traced():
    """Настоящий SearchTrace над подставным клиентом (паттерн
    tests/test_tracing.py). Метка web стоит так же, как её ставит шов сайта
    до уточнения."""
    tracing.shutdown()
    fake = _FakeClient()
    assert tracing.init(_inject=fake) is True
    trace = SearchTrace("ab" * 16, 42, None, _DESC)
    assert fake.traces, "корень трейса не создан: не импортируется SDK langfuse"
    root = fake.traces[0][1]
    trace.tag(["web"])
    yield trace, root
    trace.finish(output={})
    tracing.shutdown()


@pytest.fixture
def web_pipeline():
    """Модуль сайта. В чистом клоне его кода нет: тесты сайта пропускаются."""
    return pytest.importorskip("web.pipeline")


@pytest.fixture
def search_calls(web_pipeline, monkeypatch):
    """Подмена полного поиска search_candidates (полная сигнатура движка):
    фиксирует вызовы, отдаёт результат со студийной записью наверху."""
    calls = []

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          restart_streak=0, on_progress=None, metadata_svc=None,
                          trace=None):
        calls.append({"description": description, "excluded_ids": excluded_ids})
        return _full_out()

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return calls


@pytest.fixture
async def web_pipe(web_pipeline, monkeypatch, fake_config):
    """Пайплайн сайта напрямую, без приложения.

    В tests/web/test_refine_pool.py шов гоняется через TestClient и
    create_app(): lifespan читает .env (WebPipeline.from_env зовёт
    _build_config с load_dotenv) и открывает SQLite. Этот файл лежит вне
    tests/web, autouse-фикстуры той папки (WEB_DATA_DIR во временную папку,
    пустые LANGFUSE_*) на него не действуют. Поэтому пайплайн собран на
    fake_config: тот же WebPipeline.search с refine=True, но без .env и без
    баз. Каскад карточки заменён на молчание."""
    import services.llm_search as llm_ns
    import services.search as search_ns

    # Конструктор ставит на весь процесс тап живой очереди кандидатов
    # (перезаписывает services.search._extract_one и search_metadata движка).
    # Регистрируем эти имена в monkeypatch заранее: после теста процесс
    # вернётся в прежнее состояние.
    for owner, name in ((web_pipeline, "_cand_tap_installed"),
                        (web_pipeline, "_CAND_EXTRACT_ONE_ORIG"),
                        (search_ns, "_extract_one"), (search_ns, "_msm_cand_orig"),
                        (llm_ns, "search_metadata")):
        monkeypatch.setattr(owner, name, getattr(owner, name, None), raising=False)
    monkeypatch.setattr(web_pipeline, "_refine_pools", {})

    pipe = web_pipeline.WebPipeline(fake_config)

    async def _no_meta(info, video_id):
        return None

    monkeypatch.setattr(pipe._metadata, "resolve", _no_meta)
    yield pipe
    await pipe.aclose()


@pytest.fixture
def bot_msg(monkeypatch, fake_config):
    """Сообщение в бота по образцу _drive_message из
    tests/test_handler_anchor.py: MagicMock update и context над настоящими
    словарями. Защита от повторов и счётчики лимитов чистые: иначе запись о
    повторе из чужого теста или счётчики девелоперской базы остановят путь
    до поиска."""
    update = MagicMock()
    update.effective_user = User(id=_UID, is_bot=False, first_name="Test")
    update.effective_chat = MagicMock()
    update.effective_chat.id = _CHAT
    update.effective_chat.type = "private"
    update.message.text = _COMMENT
    status = AsyncMock()
    update.message.reply_text = AsyncMock(return_value=status)
    context = MagicMock()
    context.bot_data = {"cfg": fake_config, "media": MagicMock(),
                        "bothub": MagicMock(), "metadata": MagicMock()}
    context.chat_data = {}
    monkeypatch.setattr(handler, "_recent_descs", {})
    monkeypatch.setattr(handler, "get_usage", AsyncMock(return_value={
        "searches": 0, "urls": 0, "sends": 0, "facts": 0, "bytes_sent": 0}))
    monkeypatch.setattr(handler, "get_global_usage",
                        AsyncMock(return_value={"searches": 0}))
    return update, context, status


# ---------- помощники ----------

def _prod_pool() -> list:
    """Запас кандидатов прода в виде Candidate."""
    return [Candidate(c["video_id"], c["title"], c["channel"], c["duration"],
                      c["views"], is_noise=c["is_noise"])
            for c in _PROD["candidates"]]


def _prod_rank() -> dict:
    """Свежая копия ответа прода: _clean_rank_ids правит словарь на месте."""
    return copy.deepcopy(_PROD["rank"])


def _rank(scored) -> dict:
    """Ответ модели из пар (video_id, score)."""
    return {
        "ranked": [{"video_id": vid, "score": sc, "rationale": "ok"}
                   for vid, sc in scored],
        "best_index": 0,
        "confidence": "high",
        "verdict": "Подходит.",
        "need_clarify": False,
        "clarify_question": "",
    }


def _pool(n: int) -> list:
    """Синтетический запас: n загрузок, идентификаторы synth000001 и дальше."""
    return [Candidate(f"synth0000{i:02d}", f"Artist - Track {i}", "Artist - Topic",
                      200, 1000) for i in range(1, n + 1)]


def _synth(scored) -> dict:
    """Ответ модели на синтетический запас: scored = [(номер кандидата, оценка)]."""
    return _rank([(f"synth0000{i:02d}", sc) for i, sc in scored])


def _prompt_ids(prompt: str) -> list:
    """Идентификаторы кандидатов в том порядке, в каком их увидела модель."""
    return [line.split("video_id=", 1)[1].split(" |", 1)[0]
            for line in prompt.splitlines() if "video_id=" in line]


async def _rerank(bothub, pool, answer, **kw):
    """rerank_pool над запасом с ответом модели (answer = словарь ответа или
    None = модель промолчала). Возвращает (результат, мок chat_json)."""
    with patch.object(bothub, "chat_json") as mock_chat:
        mock_chat.return_value = answer
        out = await rerank_pool(_DESC, bothub, pool, intent="this_track", **kw)
    return out, mock_chat


# Первый поиск показал карточку, её отвергли; за ней в запасе десять
# кандидатов прода. Какую карточку отвергли на проде, в трейсе не видно: здесь
# она исключается до вызова модели, и модель видит ровно тех десять.
_REJECTED = "reject00001"
_STUDIO = "studi000001"      # студийная запись: победитель полного поиска

_UID = 123
_CHAT = 4463                # свой чат: защита от повторов помнит чат и текст
_COMMENT = "нужна оригинальная студийная версия"


def _first_search_out() -> SearchOut:
    """Результат первого поиска: показанная карточка наверху, за ней запас."""
    shown = Candidate(_REJECTED, "Emotional Oranges - West Coast Love (Lyric Video)",
                      "EO Fans", 214, 12000, 0.8)
    return SearchOut(intent="this_track", signals={}, queries=[_DESC], assoc=[],
                     candidates=[shown] + _prod_pool(), best_index=0,
                     confidence="medium")


def _full_out() -> SearchOut:
    """Результат полного поиска: наверху студийная запись."""
    return SearchOut(intent="this_track", signals={}, queries=[_DESC], assoc=[],
                     candidates=[
                         Candidate(_STUDIO, "Emotional Oranges - West Coast Love",
                                   "Emotional Oranges - Topic", 214, 5_000_000, 0.9),
                         Candidate("studi000002", "West Coast Love (Audio)",
                                   "Emotional Oranges - Topic", 214, 1_000, 0.4),
                     ],
                     best_index=0, confidence="high")


# ---------- 1. ответ прода ----------

async def test_prod_answer_returns_none_and_calls_the_model_once(bothub_client):
    """Десять нулей из прода: порог сработал, rerank_pool вернул None, модель
    звалась ровно один раз и видела тех десять кандидатов в порядке трейса."""
    out, mock_chat = await _rerank(bothub_client, _prod_pool(), _prod_rank())

    assert out is None
    assert mock_chat.await_count == 1
    assert mock_chat.await_args.kwargs["gen_name"] == "llm-rerank"
    assert _prompt_ids(mock_chat.await_args.args[1]) == _PROD_IDS


async def test_without_the_gate_the_prod_pool_picks_the_virtual_show(bothub_client):
    """Картина до правки: тот же ответ, порог выключен. Подмена
    _near_zero_scores действует и на rerank_pool: порог стоит именно на общей
    функции обычного поиска. Все оценки равны, порядок решает video_id, дефис
    в идентификаторе концерта сортируется раньше цифр и букв."""
    with patch("services.llm_search._near_zero_scores", return_value=False):
        out, _ = await _rerank(bothub_client, _prod_pool(), _prod_rank())

    assert out is not None and len(out.candidates) == 10
    assert out.candidates[out.best_index].video_id == _SHOW


# ---------- 2. почти ноль, 5. границы, 7. строка журнала ----------

@pytest.mark.parametrize("scored, best, nxt", [
    ([(1, 0.07), (2, 0.0), (3, 0.0), (4, 0.0)],
     "0.07", "[0.0, 0.0, 0.0]"),                          # лучший 0.07, остальные нули
    ([(1, 0.0), (2, 0.04), (3, 0.24), (4, 0.04), (5, 0.04)],
     "0.24", "[0.04, 0.04, 0.04]"),        # лучший 0.24, три следующих по 0.04
    ([(1, 0.15), (2, 0.0), (3, 0.0), (4, 0.0)],
     "0.15", "[0.0, 0.0, 0.0]"),                    # кейс 14.11, Pendulum «9,000 Miles»
    ([(1, 0.07), (2, 0.0), (3, 0.0)],
     "0.07", "[0.0, 0.0]"),                                 # минимальный запас из трёх
], ids=["best-0.07", "best-0.24-next-0.04", "pendulum-0.15", "pool-of-three"])
async def test_near_zero_top_returns_none(bothub_client, caplog, scored, best, nxt):
    """Верх мёртв целиком: None, модель звалась один раз, в журнале строка
    порога с лучшим скором и тремя следующими. Во втором случае порядок
    ответа модели не сортирован: порог смотрит на отсортированные оценки."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, mock_chat = await _rerank(bothub_client, _pool(len(scored)), _synth(scored))

    assert out is None
    assert mock_chat.await_count == 1
    gate = [r.getMessage() for r in caplog.records
            if r.getMessage().startswith(_GATE_LOG)]
    assert gate == [f"{_GATE_LOG} (best={best}, next {nxt}) -> full search"]
    assert _REUSE_LOG not in caplog.text          # строка успешного ре-ранга не пишется


@pytest.mark.parametrize("scored, winner, score", [
    ([(1, 0.25), (2, 0.0), (3, 0.0), (4, 0.0)], "synth000001", 0.25),   # лучший ровно 0.25
    ([(1, 0.10), (2, 0.05), (3, 0.0), (4, 0.0)], "synth000001", 0.10),   # следующий ровно 0.05
], ids=["best-equals-0.25", "next-equals-0.05"])
async def test_gate_bounds_are_strict(bothub_client, caplog, scored, winner, score):
    """Сверено с _near_zero_scores: сравнения строгие (лучший < 0.25, каждый
    из трёх следующих < 0.05), ровно на границе порог не срабатывает."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, _ = await _rerank(bothub_client, _pool(4), _synth(scored))

    assert out is not None
    best = out.candidates[out.best_index]
    assert best.video_id == winner and best.score == pytest.approx(score)
    assert _GATE_LOG not in caplog.text and _REUSE_LOG in caplog.text


# ---------- 3. живой сосед, 4. один хороший ----------

async def test_living_neighbor_lifts_the_gate(bothub_client, caplog):
    """Лучший 0.10 ниже порога, но следом живой 0.40: верх живой, отдаём как
    раньше. Победитель тот, у кого 0.40 (в ответе модели он третий)."""
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, _ = await _rerank(bothub_client, _pool(5),
                               _synth([(1, 0.10), (2, 0.0), (3, 0.40), (4, 0.0)]))

    assert out is not None and out.best_index == 0
    best = out.candidates[0]
    assert best.video_id == "synth000003" and best.score == pytest.approx(0.40)
    assert _GATE_LOG not in caplog.text and _REUSE_LOG in caplog.text


async def test_one_good_candidate_passes(bothub_client):
    """Один хороший (0.9) среди нулей: возвращается результат, лучший он."""
    out, mock_chat = await _rerank(bothub_client, _pool(4),
                                   _synth([(1, 0.0), (2, 0.0), (3, 0.9), (4, 0.0)]))

    assert out is not None and mock_chat.await_count == 1
    best = out.candidates[out.best_index]
    assert best.video_id == "synth000003" and best.score == pytest.approx(0.9)
    assert [c.video_id for c in out.candidates] == [
        "synth000003", "synth000001", "synth000002", "synth000004"]


# ---------- 6. метка трейса ----------

async def test_gate_tags_the_trace(traced, bothub_client):
    """Порог сработал: метка rerank-gate добавляется к прежним меткам."""
    trace, root = traced
    out, _ = await _rerank(bothub_client, _prod_pool(), _prod_rank(), trace=trace)

    assert out is None
    assert root.updated.get("metadata") == {"tags": ["web", "rerank-gate"]}


async def test_no_gate_tag_without_the_gate(traced, bothub_client):
    """Порог не сработал: метки прежние, rerank-gate нет."""
    trace, root = traced
    out, _ = await _rerank(bothub_client, _pool(4),
                           _synth([(1, 0.0), (2, 0.0), (3, 0.9), (4, 0.0)]),
                           trace=trace)

    assert out is not None
    assert root.updated.get("metadata") == {"tags": ["web"]}


async def test_silent_model_is_none_without_the_gate_signs(traced, bothub_client,
                                                           caplog):
    """Модель промолчала: тоже None (прежнее поведение), но это не порог:
    ни строки в журнале, ни метки."""
    trace, root = traced
    with caplog.at_level(logging.INFO, logger="bot.llm_search"):
        out, mock_chat = await _rerank(bothub_client, _prod_pool(), None, trace=trace)

    assert out is None and mock_chat.await_count == 1
    assert _GATE_LOG not in caplog.text and _REUSE_LOG not in caplog.text
    assert root.updated.get("metadata") == {"tags": ["web"]}


# ---------- 9. исключения до вызова модели ----------

async def test_excluded_ids_never_reach_the_model(bothub_client):
    """Исключения вычитаются до вызова модели: отвергнутый кандидат не попадает
    ни в текст запроса (остальные перенумерованы с нуля), ни в результат."""
    excluded = "9IfPc0MxPUA"
    kept = [v for v in _PROD_IDS if v != excluded]
    out, mock_chat = await _rerank(
        bothub_client, _prod_pool(),
        _rank([(v, 0.9 if v == kept[0] else 0.0) for v in kept]),
        excluded_ids={excluded})

    assert mock_chat.await_count == 1
    prompt = mock_chat.await_args.args[1]
    assert _prompt_ids(prompt) == kept
    assert excluded not in prompt and "\n9. video_id=" not in prompt
    assert out is not None
    ids = [c.video_id for c in out.candidates]
    assert excluded not in ids and len(ids) == 9
    assert out.candidates[out.best_index].video_id == kept[0]


# ---------- 8а. сайт: шов уточнения уходит в полный поиск ----------

async def test_web_refine_seam_runs_full_search_when_rerank_returns_none(
        web_pipeline, web_pipe, search_calls, monkeypatch):
    """Шов уточнения сайта: rerank_pool вернул None = вызван полный поиск
    search_candidates, ответ собран из его результата, пул сессии переписан."""
    rerank_calls = []

    async def fake_rerank(description, bothub, pool, excluded_ids=None,
                          reference=None, intent=None, trace=None):
        rerank_calls.append({"description": description, "intent": intent,
                             "excluded_ids": excluded_ids,
                             "pool": [c.video_id for c in pool]})
        return None

    monkeypatch.setattr(web_pipeline, "rerank_pool", fake_rerank)
    sid = "d" * 32
    web_pipeline._refine_pool_save(sid, _first_search_out())

    resp = await web_pipe.search(_DESC, exclude=_REJECTED, session_id=sid,
                                 refine=True)

    # уточнение дошло до ре-ранга запаса минус отвергнутая карточка
    assert rerank_calls == [{
        "description": _DESC, "intent": "this_track",
        "excluded_ids": {_REJECTED}, "pool": _PROD_IDS}]
    # и ушло в полный поиск с теми же исключениями
    assert search_calls == [{"description": _DESC, "excluded_ids": {_REJECTED}}]
    assert resp["status"] == "ok" and resp["card"]["video_id"] == _STUDIO
    assert web_pipeline._refine_pools[sid][0][0]["video_id"] == _STUDIO


@pytest.mark.parametrize("gate_off", [False, True],
                         ids=["with-gate", "gate-off-before-the-fix"])
async def test_web_refine_with_the_prod_answer(web_pipeline, web_pipe,
                                               search_calls, monkeypatch, caplog,
                                               gate_off):
    """Сквозной повтор прода через шов уточнения сайта: настоящий rerank_pool,
    ответ модели из трейса. С порогом сайт уходит в полный поиск и показывает
    его победителя. Без порога (код до правки) показывает виртуальный
    концерт, полного поиска нет."""
    model_calls = []

    async def fake_chat(system, user, max_tokens=2000, trace=None,
                        gen_name="llm", model=None):
        model_calls.append((gen_name, user))
        return _prod_rank()

    monkeypatch.setattr(web_pipe._bothub, "chat_json", fake_chat)
    sid = "e" * 32
    web_pipeline._refine_pool_save(sid, _first_search_out())
    gate = (patch("services.llm_search._near_zero_scores", return_value=False)
            if gate_off else nullcontext())

    with gate, caplog.at_level(logging.INFO, logger="bot.llm_search"):
        resp = await web_pipe.search(_DESC, exclude=_REJECTED, session_id=sid,
                                     refine=True)

    # модель звалась ровно один раз, только ранжирование запаса, с десятью
    # кандидатами прода
    assert [gen for gen, _ in model_calls] == ["llm-rerank"]
    assert _prompt_ids(model_calls[0][1]) == _PROD_IDS
    assert resp["status"] == "ok"
    if gate_off:
        assert search_calls == []
        assert resp["card"]["video_id"] == _SHOW
        assert _GATE_LOG not in caplog.text
    else:
        assert search_calls == [{"description": _DESC, "excluded_ids": {_REJECTED}}]
        assert resp["card"]["video_id"] == _STUDIO
        assert _SHOW not in [f["video_id"] for f in resp["finalists"]]
        assert _GATE_LOG in caplog.text


# ---------- 8б. бот: _handle_refine уходит в полный поиск ----------

def _combined() -> str:
    """Описание уточнения: исходный запрос и правка пользователя."""
    return (f"ORIGINAL_QUERY: {_DESC}\n\n"
            f"REFINEMENT: {_COMMENT}\n\n"
            "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте приоритет "
            "за REFINEMENT)")


def _refine_state(rejected=()) -> dict:
    """Состояние уточнения, каким его собирает колбэк «Уточнить» на карточке
    (bot/handler.py, kind == "rf"): исходный запрос, отвергнутые
    идентификаторы и запас первого поиска."""
    return {"query_id": 7, "desc": _DESC, "rejected_ids": set(rejected),
            "ts": time.monotonic(),
            "candidates": _first_search_out().candidates,
            "reference": {}, "intent": "this_track"}


async def test_bot_refine_runs_full_search_when_rerank_returns_none(
        fake_config, bot_msg, monkeypatch):
    """_handle_refine: rerank_pool вернул None = вызван _do_search (полный
    поиск) с объединённым описанием и исключениями, пользователю уходит его
    результат."""
    update, context, status = bot_msg
    rerank = AsyncMock(return_value=None)
    do_search = AsyncMock(return_value=_full_out())
    finish = AsyncMock()
    monkeypatch.setattr(handler, "rerank_pool", rerank)
    monkeypatch.setattr(handler, "_do_search", do_search)
    monkeypatch.setattr(handler, "_finish_search", finish)
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))

    await handler._handle_refine(update, context, _COMMENT, _refine_state({_REJECTED}))

    # ранжирование запаса было, с теми же исключениями
    assert rerank.await_count == 1
    assert rerank.await_args.args[0] == _combined()
    assert rerank.await_args.kwargs["excluded_ids"] == {_REJECTED}
    # полный поиск: тот же чат, тот же статус, то же описание, те же исключения
    do_search.assert_awaited_once()
    call = do_search.await_args
    assert call.args == (update, context, status, _combined())
    assert call.kwargs == {"excluded_ids": {_REJECTED}}
    # пользователю ушёл результат полного поиска
    finish.assert_awaited_once()
    assert finish.await_args.args[3] is do_search.return_value


async def test_bot_refine_closes_the_pool_trace_when_rerank_gives_up(
        fake_config, bot_msg, monkeypatch):
    """(27.11) Когда rerank_pool вернул None, трейс пути по запасу закрыт
    решением pool-degraded, а не брошен открытым в Langfuse: полный поиск
    ниже идёт под своим собственным трейсом. Без закрытия список пуст."""
    update, context, status = bot_msg
    closed = []

    class _Recording(SearchTrace):
        def finish(self, output=None):
            closed.append(output)
            super().finish(output)

    monkeypatch.setattr(handler, "SearchTrace", _Recording)
    monkeypatch.setattr(handler, "rerank_pool", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_do_search", AsyncMock(return_value=_full_out()))
    monkeypatch.setattr(handler, "_finish_search", AsyncMock())
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))

    await handler._handle_refine(update, context, _COMMENT, _refine_state({_REJECTED}))

    assert closed == [{"decision": "pool-degraded"}]


@pytest.mark.parametrize("gate_off", [False, True],
                         ids=["with-gate", "gate-off-before-the-fix"])
async def test_bot_refine_with_the_prod_answer(fake_config, bothub_client, bot_msg,
                                               monkeypatch, caplog, gate_off):
    """Сквозной повтор прода через handle_message: настоящий rerank_pool,
    ответ модели из трейса, настоящий _do_search (подменён только
    search_candidates). С порогом бот уходит в полный поиск и отдаёт его
    результат. Без порога (код до правки) отдаёт виртуальный концерт,
    полного поиска нет."""
    update, context, _status = bot_msg
    context.bot_data["bothub"] = bothub_client
    context.chat_data["refine"] = _refine_state({_REJECTED})
    search = AsyncMock(return_value=_full_out())
    finish = AsyncMock()
    monkeypatch.setattr(handler, "count_recent", AsyncMock(return_value=0))
    monkeypatch.setattr(handler, "recent_context", AsyncMock(return_value=[]))
    monkeypatch.setattr(handler, "search_candidates", search)
    monkeypatch.setattr(handler, "get_session", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "get_user_lang", AsyncMock(return_value="ru"))
    monkeypatch.setattr(handler, "_finish_search", finish)
    gate = (patch("services.llm_search._near_zero_scores", return_value=False)
            if gate_off else nullcontext())

    with gate, patch.object(bothub_client, "chat_json") as chat, \
            caplog.at_level(logging.INFO, logger="bot.llm_search"):
        chat.return_value = _prod_rank()
        await handler.handle_message(update, context)

    # модель звалась один раз, только ранжирование запаса, с десятью кандидатами прода
    assert chat.await_count == 1
    assert chat.await_args.kwargs["gen_name"] == "llm-rerank"
    assert _prompt_ids(chat.await_args.args[1]) == _PROD_IDS
    finish.assert_awaited_once()
    delivered = finish.await_args.args[3]        # SearchOut, ушедший пользователю
    if gate_off:
        search.assert_not_awaited()
        assert delivered.candidates[delivered.best_index].video_id == _SHOW
        assert _GATE_LOG not in caplog.text
    else:
        search.assert_awaited_once()
        assert search.await_args.args[0] == _combined()
        assert search.await_args.kwargs["excluded_ids"] == {_REJECTED}
        assert delivered is search.return_value
        assert delivered.candidates[delivered.best_index].video_id == _STUDIO
        assert _GATE_LOG in caplog.text
