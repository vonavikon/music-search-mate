"""Фиксация расследования этапа 2в (docs/web-pipeline-upgrade-plan.md):
rerank_pool для уточнений. Разведка решила: веб ничего не меняет, факты
закреплены тестами. Этап D3 РЕАЛИЗОВАЛ вариант «б» из этих материалов:
веб хранит пул успешного поиска по сессии (web/pipeline.py, стор
_refine_pools) и на refine=1 ре-ранжирует его движковым rerank_pool
без LLM#1/ytsearch; тесты ниже остались в силе как
регрессия СТАТУС-КВО ДЛЯ refine=0 (старый фронт, прямые вызовы API).
Поведение самого пула фиксирует tests/web/test_refine_pool.py.

ЧТО ДЕЛАЕТ БОТ (bot/handler.py:1588 _handle_refine):
свободный текст после «Уточнить» при живом refine-стейте
(chat_data["refine"], TTL _REFINE_TTL=600с, handler.py:62) идёт в
services/llm_search.py:1685 rerank_pool: ОДИН вызов LLM#2 поверх пула
прошлого поиска (пул = store["candidates"], handler.py:2992/3027), без
LLM#1 и ytsearch (~12с вместо ~24с). Пул меньше 3 после исключений или
молчание ранга -> None -> фолбэк в полный поиск. Блокирующие слова
(handler.py:61 _REUSE_BLOCKERS: «другое», «вообще»...) значат «новый
поиск». Веб (этап D3) использует ту же экономию БЕЗ свободного текста:
уточнение веба = исключения (video_id/артист/название), q не меняется.

ЧТО ДЕЛАЕТ ВЕБ СЕЙЧАС: «Не то» (app.js miss-ветка) шлёт тот же q
(state.lastQuery) с exclude/excluded_*/restart_streak И refine=1;
сервер при живом пуле сессии идёт в rerank_pool, иначе полный поиск.
Без refine (параметра нет или 0) поведение прежнее: НОВЫЙ ПОЛНЫЙ поиск
(тест 3 ниже). Контекст фронт по-прежнему не шлёт (app.js: state.context
= opts.context || '', и ни один вызов doSearch его не передаёт).

ВЕРДИКТЫ РАЗВЕДКИ (доказательства в тестах ниже):
(а) ОПРОВЕРГНУТО: неявного ре-ранка в search_candidates нет. Контекст
    движок читает ТОЛЬКО как префикс промпта LLM#1 и только для
    референциальных запросов (llm_search.py:1845 + _is_referential);
    дальше при любом раскладе полный каскад: route(intent).run()
    (llm_search.py:1962) заново гонит ytsearch+LLM#2, исключения лишь
    фильтруют СВЕЖИЙ пул.
(в) ФОРМАТ УЖЕ ВЫРОВНЕН и потребляем движком (тест 1); «быстрого пути
    по контексту» в движке не существует. Значения-заглушки
    (outcome="none") по-прежнему мертвы: контекст не шлётся.
(б) РЕАЛИЗОВАНО этапом D3: стор пула в web/pipeline.py, шов
    refine в /api/search(-stream), miss-ветка app.js шлёт refine=1.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import (
    Candidate,
    SearchOut,
    _format_context_block,
    _is_referential,
    rerank_pool as engine_rerank_pool,
)
from services.metadata import MetadataService

VID = "aaaaaaaaaa1"  # 11 символов [A-Za-z0-9_-], как валидный exclude

_PIPELINE_PY = Path(web_pipeline.__file__)


# ---------- фикстуры (паттерн test_miss_exclusions.py) ----------

@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates с полной сигнатурой движка."""
    state = {"out": SearchOut(intent="this_track", signals={}, queries=["q"],
                              assoc=[], candidates=[], best_index=-1,
                              confidence="high"),
             "calls": []}

    async def fake_search(description, bothub, context=None, excluded_ids=None,
                          excluded_artists=None, excluded_titles=None,
                          restart_streak=0, on_progress=None,
                          metadata_svc=None, trace=None):
        state["calls"].append({
            "description": description,
            "context": context,
            "excluded_ids": excluded_ids,
            "excluded_artists": excluded_artists,
            "excluded_titles": excluded_titles,
            "restart_streak": restart_streak,
        })
        return state["out"]

    monkeypatch.setattr(web_pipeline, "search_candidates", fake_search)
    return state


@pytest.fixture
def card_meta(monkeypatch):
    """Каскад карточки без сети."""
    state = {"meta": None}

    async def fake_resolve(self, info, video_id):
        return state["meta"]

    monkeypatch.setattr(MetadataService, "resolve", fake_resolve)
    return state


@pytest.fixture
def client(monkeypatch):
    """Приложение без ключей и с выключенной лестницей лимитов."""
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    with TestClient(web_app.create_app()) as c:
        yield c


# ---------- 1. (в) формат контекста: выровнен и потребляем движком ----------

def test_context_item_renders_in_engine_formatter():
    """_context_item даёт словарь с ключами ровно как строки
    store.recent_context() (services/store.py:494), и движковый
    _format_context_block (единственный читатель контекста в
    search_candidates, llm_search.py:1845) рендерит его без KeyError:
    структурная совместимость веб-контекста с движком уже есть. Плейсхолдер
    outcome="none" честно печатается как «без ответа» (не «не то»):
    семантику miss на сторону сервера сегодня не передать."""
    item = web_pipeline._context_item("Daft Punk")
    assert set(item) == {"description", "intent", "best_title", "ts",
                         "outcome"}
    assert item["description"] == "Daft Punk"
    assert item["intent"] is None and item["best_title"] == ""
    assert item["outcome"] == "none"
    assert isinstance(item["ts"], float)
    block = _format_context_block([item])  # движковый рендер, не копия
    assert "«Daft Punk»" in block
    assert "(исход: без ответа)" in block


# ---------- 2. (а) неявного ре-ранга нет: гейт референциальности ----------

def test_miss_chain_query_not_referential_context_ignored():
    """Доказательство (а)-ОПРОВЕРЖЕНИЕ: q веб- miss-цепочки = ПОВТОР
    исходного запроса (app.js:3038 state.lastQuery). Для самодостаточных
    именных запросов движковый _is_referential = False, значит контекст
    (даже если фронт начнёт его слать) НЕ попадает в промпт LLM#1
    (llm_search.py:1845): «сужения по контексту» для таких запросов не
    существует. Единственная референциальная форма: уточнение БЕЗ
    опоры в тексте («ещё такого же»); веб таких запросов не порождает:
    ручной ввод именует сущность, miss-цепочка повторяет исходный q,
    «Найти похожее» (app.js:5168) шлёт «похожее на X» с опорой внутри."""
    named_miss_q = [
        "Daft Punk",                                   # 2 слова, имя
        "Metallica Nothing Else Matters",              # 4+ слов
        "A Whiter Shade of Pale Procol Harum",
    ]
    for q in named_miss_q:
        assert _is_referential(q) is False, q
    # «Найти похожее» веба (app.js:5168, «похожее на X» / «similar to X»)
    # тоже самодостаточна: опора названа в самом запросе, движку контекст
    # не нужен (и \bпохож\b не матчит «похожее»: только точную форму).
    assert _is_referential("похожее на Daft Punk") is False
    assert _is_referential("similar to Daft Punk") is False
    # живое уточнение БЕЗ опоры в тексте: единственная форма, где
    # движок вплетает контекст в промпт LLM#1
    assert _is_referential("ещё такого же") is True


# ---------- 3. miss-цепочка веба = полный новый поиск ----------

def test_miss_chain_is_full_engine_search_no_pool(client, engine, card_meta):
    """Живой /api/search с параметрами miss-цепочки, но БЕЗ refine
    (refine=0: старый фронт или прямой вызов API; context фронт НЕ
    шлёт): движок видит ПОЛНЫЙ поиск того же q с исключениями
    (context=None), rerank не зовётся. Регрессия статус-кво до этапа
    D3: флаг refine отключён = прежнее поведение, «Не то» платит
    полную цену; быстрый путь включается только явным refine=1
    (его проверки в tests/web/test_refine_pool.py)."""
    engine["out"] = SearchOut(
        intent="this_track", signals={}, queries=["q"], assoc=[],
        candidates=[Candidate(VID, "Artist - Track", "Artist - Topic",
                              200, 1000, 0.9, source="youtube")],
        best_index=0, confidence="high")
    r = client.get("/api/search", params={
        "q": "A Whiter Shade of Pale Procol Harum",
        "exclude": VID,
        "excluded_artist": "Procol Harum - Topic",
        "excluded_title": "A Whiter Shade of Pale (2007 Remaster)",
        "restart_streak": "2",
    })
    assert r.status_code == 200
    call = engine["calls"][0]
    assert call["description"] == "A Whiter Shade of Pale Procol Harum"
    assert call["context"] is None  # фронт не шлёт: движок ищет с нуля
    assert call["excluded_ids"] == {VID}
    assert call["excluded_artists"] == {"procol harum"}
    assert call["restart_streak"] == 2


def test_web_layer_wires_engine_rerank_pool():
    """Трипваер этапа D3 (разведка 2в фиксировала обратное): веб-слой
    теперь прокидывает движковый rerank_pool: импорт указывает ровно на
    функцию services/llm_search.py (не на приватную копию), и модуль
    зовёт её по имени (моки тестов подменяют web.pipeline.rerank_pool).
    Если рефакторинг разорвёт шов (переименование, затеняющая копия),
    тест упадёт и заставит осознанно обновить его и test_refine_pool.py."""
    assert web_pipeline.rerank_pool is engine_rerank_pool
    src = _PIPELINE_PY.read_text(encoding="utf-8")
    assert "rerank_pool(" in src  # вызов живёт в самом модуле
    # локальной копии реализации быть не должно: только движковая
    assert "async def rerank_pool" not in src
