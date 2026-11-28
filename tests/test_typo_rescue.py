"""Спасение поиска «похожее» при опечатке в имени исполнителя (волна 44).

Прод 25.11 15:29 UTC (сессия web-dc8397c8b384): «Musical otange west coast
love» (правильно Emotional Oranges). LLM#1 вернула intent «similar» с
референсом из одного исполнителя, такого исполнителя нет (соседей нет, канал
не найден), поиск пошёл по придуманным LLM песням, и человек получил
Ty Dolla $ign «Or Nah». Выход: один поиск по фразе как написали называет
настоящего исполнителя, дальше идёт точный трек.

Что здесь настоящее, а что условное:
  - описание, extract LLM#1 и результат resolve: прод;
  - _EXACT: настоящий пул правильного поиска «Emotional Oranges - West Coast
    Love» с каналами (тот же, что в tests/test_official_first_performer.py);
  - _PROBE: 8 результатов поиска 27.11 по фразе как написали, заголовки и id
    настоящие. Тот замер был плоским: каналы, длительности и просмотры в нём
    не сохранились. Два результата есть в _EXACT, им взяты значения оттуда.
    У остальных шести эти поля условные, они помечены в списке;
  - _SIMILAR: придуманные загрузки песен, которые назвал LLM#1. Нужны только
    для обычного пути «похожего».

Всё офлайн: исходящие соединения запрещены общей autouse-фикстурой
tests/conftest.py (_no_network, на весь набор), шаг уточнения yt-dlp — общей
no_ytdlp_network (pytestmark ниже), YouTube и LLM#2 заменены моками (стиль
tests/test_official_first_performer.py и tests/test_similar_pipeline.py).
"""
import copy
import errno
import logging
import socket
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import services.llm_search as llm_search
import services.pipelines._typo_rescue as typo_rescue
from services.llm_search import (
    SYSTEM_RANK_STRICT,
    Candidate,
    SearchOut,
    _ref_key,
    search_candidates,
)
from services.pipelines._typo_rescue import (
    _artist_key,
    _banned_keys,
    _channel_words,
    _cut_to_record,
    _named_artist,
    _record_rejected,
    _shown_title,
    _vote_artist,
    _vote_tally,
    rescue_plan,
    try_typo_rescue,
)
from services.pipelines.base import PipelineContext
from services.pipelines.similar import SimilarPipeline
from services.pipelines.this_track import ThisTrackPipeline
from services.tracing import SearchTrace

# ---------- прод 25.11 ----------

_DESC = "Musical otange west coast love"

_EXTRACT = {
    "intro": "Ищу: west coast love song, похожая на Musical Otange.",
    "intent": "similar",
    "signals": {"language": "en", "era": None, "vocal": None,
                "genre": "west coast", "mood": "love"},
    "target": {"artist": None, "track": None, "variant": None},
    "reference": {"artist": "Musical Otange", "track": None,
                  "source": None, "original": None},
    "sonic": {"tempo": "medium", "instrumentation": "synth, bass, drum machine",
              "dynamics": "smooth, laid-back", "vocal_timbre": "smooth"},
    "association_candidates": [
        {"artist": "YG", "track": "Go Loko",
         "rationale": "modern West Coast rapper with melodic love songs"},
        {"artist": "Ty Dolla $ign", "track": "Or Nah",
         "rationale": "signature West Coast vocalist known for smooth R&B/rap love tracks"},
        {"artist": "DJ Quik", "track": "Hand in Hand",
         "rationale": "classic West Coast G-funk producer with smooth, melodic love songs"},
        {"artist": "The Game", "track": "All Eyez",
         "rationale": "West Coast rapper with tracks dedicated to love and relationships"},
    ],
    "queries": ["YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
                "The Game All Eyez ft. Jeremih"],
    "mood_tags": [],
    "block": None,
}

# Референс никто не подтвердил, соседей нет.
_RESOLVED = {"artist": "Musical Otange", "track": "", "source": "llm", "neighbors": []}

_HEAD = "Похоже, вы искали трек: Emotional Oranges - West Coast Love"
_MARKER = {"typed_artist": "Musical Otange", "artist": "Emotional Oranges",
           "track": "west coast love"}


def _c(vid, title, channel, duration=240, views=100_000):
    return {"video_id": vid, "title": title, "channel": channel,
            "duration": duration, "views": views}


# Настоящий пул правильного поиска, как его видел сайт 25.11: официальная
# загрузка на канале исполнителя, фан заливки и чужая песня «Emotional
# Oranges» с канала Release.
_WCL = "Emotional Oranges - West Coast Love"
_AUDIO_TITLE = _WCL + " (Audio)"
_EXACT = [
    _c("PaSON7HvFao", _AUDIO_TITLE, "Emotional Oranges", 215, 7_125_885),
    _c("GMnSKIz6TQ4", "Emotional Oranges", "Release - Topic", 200, 10_000),
    _c("JH_cBV25D6U", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 2_720),
    _c("MDDvdIGBqGE", "emotional oranges - west coast love (tradução/legendado)",
       "flames", 219, 17_232),
    _c("-aJaxP7iEWU", _WCL + " (Cover by NATTY)", "KISS OF LIFE", 146, 963_624),
    _c("wv_FnSw1iY4", _WCL + " live in Berlin", "Concerts That Make Me Woah",
       234, 25_111),
    _c("S0FtunH5TMo", _WCL + " [ Lyrics Decoded ] | OFFSHORE", "OFFSHORE",
       220, 21_223),
    _c("-CLoMjSil30", "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios",
       "Emotional Oranges", 647, 62_182),
]
# Загрузки найденной записи в этом пуле и две чужие позиции: виртуальный
# концерт и песня «Emotional Oranges» с канала Release.
_RECORD = {"PaSON7HvFao", "JH_cBV25D6U", "MDDvdIGBqGE", "-aJaxP7iEWU",
           "wv_FnSw1iY4", "S0FtunH5TMo"}
_SHOW_TITLE = "Emotional Oranges x DHL FAST-TRACK: Virtual Show at Capitol Studios"

# Проба 27.11 по фразе как написали. «Условные» поля придуманы для теста.
_PROBE = [
    _c("oPRyE6bzOcI",
       "WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL ACADEMY",
       "MUL ACADEMY", 200, 3_000_000),                     # условные
    _c("-aJaxP7iEWU",
       "Cover | Emotional Oranges - West Coast Love (Cover by NATTY)",
       "KISS OF LIFE", 146, 963_624),
    _c("V8HZ8ytCN6s",
       "[LIVE BITE] Emotional Oranges - West Coast Love I Wonderwall Stageㅣ4K",
       "Wonderwall Stage", 230, 500_000),                  # условные
    _c("_8fBFa873a8", "Emotional Oranges - West Coast Love | BUMBLE.B Choreography | INTRO Da",
       "BUMBLE.B", 220, 1_500_000),                        # условные
    _c("PaSON7HvFao", _AUDIO_TITLE, "Emotional Oranges", 215, 7_125_885),
    _c("975aULBa04g", "[MR/Inst] Emotional Oranges - West Coast Love",
       "Karaoke MR", 215, 50_000),                         # условные
    _c("IlkG7Zo5SwA", "Emotional Oranges - West Coast Love (Lyric Video)",
       "Lyric Station", 218, 800_000),                     # условные
    _c("FygnMAL5Wvg", "West coast love - Emotional orange",
       "westcoastvibes", 214, 20_000),                     # условные
]


def _probe_row(vid, **kw):
    """Строка пробы с настоящим заголовком, поля можно заменить."""
    row = dict(next(c for c in _PROBE if c["video_id"] == vid))
    row.update(kw)
    return row


# Обычный путь «похожего»: придуманные загрузки песен, которые назвал LLM#1.
_SIMILAR = [
    _c("OrNah000001", "Ty Dolla $ign - Or Nah (ft. The Weeknd, Wiz Khalifa & DJ Mustard)",
       "Ty Dolla $ign", 251, 520_000_000),
    _c("GoLoko00001", "YG - Go Loko (Official Music Video) ft. Ty Dolla $ign, Jon Z",
       "YG", 241, 210_000_000),
    _c("HandInHand1", "DJ Quik - Hand in Hand", "DJ Quik", 262, 4_900_000),
    _c("AllEyez0001", "The Game - All Eyez (feat. Jeremih)", "The Game", 231, 31_000_000),
]

_EXACT_QUERY = "Emotional Oranges - west coast love"
_EXACT_QUERIES = (_EXACT_QUERY, f'"{_EXACT_QUERY}" topic', f'"{_EXACT_QUERY}"',
                  f"{_EXACT_QUERY} -cover -live -karaoke -remix")
_LLM_QUERIES = tuple(_EXTRACT["queries"])

# Вызовы search_metadata записываются как (запросы, per_query, allow_soundcloud).
_PROBE_CALL = ((_DESC,), 12, False)              # проба: только YouTube
_SIMILAR_CALL = (_LLM_QUERIES, 20, None)         # обычный поиск его не указывает
_EXACT_CALL = (_EXACT_QUERIES, 20, None)

# Настоящий референс после передачи: соседи настоящего исполнителя.
_REAL_REFERENCE = {"artist": "Emotional Oranges", "track": "West Coast Love",
                   "source": None, "original": None}
_REAL_RESOLVED = dict(_REAL_REFERENCE, source="lastfm-track-search",
                      neighbors=["Masego", "Raveena", "SiR"])
_NEIGHBOR_CALL = (tuple(_REAL_RESOLVED["neighbors"]), 20, None)
_HANDOVER_LOG = ("typo rescue: the found record is rejected, handing over to "
                 "similar with the real reference")


# ---------- приспособления ----------

# Шаг уточнения офлайн: общая no_ytdlp_network из tests/conftest.py (молчаливый
# yt_dlp.YoutubeDL, extract_info -> None; сам _extract_info_no_dl настоящий).
pytestmark = pytest.mark.usefixtures("no_ytdlp_network")


class _SpanRec:
    """Запись одного спана: имя, вход и то, чем он закрыт."""

    def __init__(self, name, input=None, as_type="span"):
        self.name, self.input, self.as_type, self.output = name, input, as_type, None

    def finish(self, output=None, **kwargs):
        self.output = output


class _TraceSpy(SearchTrace):
    """Настоящий SearchTrace с записью tag() и span(). Трейсинг не включён
    (нет ключей и клиента), так что остальные методы и так ничего не делают."""

    def __init__(self, description):
        super().__init__("a" * 32, 1, 2, description)
        self.tags: list[str] = []
        self.spans: list[_SpanRec] = []

    def span(self, name, input=None, as_type="span", **kwargs):
        rec = _SpanRec(name, input, as_type)
        self.spans.append(rec)
        return rec

    def tag(self, tags):
        self.tags.extend(tags)
        super().tag(tags)

    def rescue_span(self):
        return next((s for s in self.spans if s.name == "typo-rescue"), None)


def _rank(vids, best=0, confidence="high", need_clarify=False, first_score=0.9):
    """Ответ LLM#2 по списку id: оценки убывают от first_score, лучший на
    позиции best этого списка."""
    step = first_score / max(len(vids), 1)
    return {
        "ranked": [{"video_id": v, "score": round(max(first_score - i * step, 0.05), 3),
                    "rationale": "ok"} for i, v in enumerate(vids)],
        "best_index": best,
        "confidence": confidence,
        "verdict": "Подходит.",
        "need_clarify": need_clarify,
        "clarify_question": "Какая песня?" if need_clarify else "",
    }


_UNSET = object()


def _youtube(description, calls, *, probe, exact, similar, probe_result=_UNSET):
    """Мок search_metadata с маршрутизацией по запросу: запрос равен описанию
    (проба спасения) отдаёт пробу, запросы точного трека отдают правильный
    пул, всё прочее (обычный путь «похожего») отдаёт придуманные песни.
    probe_result подменяет ответ пробы: исключение поднимается, любое другое
    значение (в том числе None) возвращается как есть."""
    async def fake_search(queries, per_query=20, on_progress=None, **kwargs):
        calls.append((tuple(queries), per_query, kwargs.get("allow_soundcloud")))
        if list(queries) == [description]:
            if isinstance(probe_result, Exception):
                raise probe_result
            if probe_result is not _UNSET:
                return copy.deepcopy(probe_result)
            return [dict(c) for c in probe]
        if any(_EXACT_QUERY in q for q in queries):
            return [dict(c) for c in exact]
        return [dict(c) for c in similar]
    return fake_search


def _chat(extract, chats, *, exact_rank=None):
    """Мок bothub.chat_json: LLM#1 отдаёт extract, LLM#2 ранжирует пул того
    пути, который спрашивает (системный промпт различает пути)."""
    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        chats.append(gen_name)
        if gen_name == "llm-extract":
            return copy.deepcopy(extract)
        if system is SYSTEM_RANK_STRICT:
            return (exact_rank or _rank([c["video_id"] for c in _EXACT]))
        return _rank([c["video_id"] for c in _SIMILAR])
    return fake_chat


async def _run(bothub_client, description, extract, *, resolved=None, resolve=None,
               probe=_PROBE, exact=_EXACT, similar=_SIMILAR, probe_result=_UNSET,
               probe_error=None, exact_rank=None, progress=None, rank_tail=None,
               stub_chat=True, **ctx_kwargs):
    """SimilarPipeline напрямую. Resolve подменён: своя функция `resolve`
    или `resolved` по умолчанию. YouTube и LLM#2 заменены. Возвращает out,
    список поисков, список вызовов LLM, список референсов, с которыми звали
    resolve, и трейс. probe_error заставляет пробу кинуть исключение.
    rank_tail подменяет общий хвост ранжирования (_rank_and_decide из
    services/pipelines/legacy.py); прочие именованные аргументы уходят в
    PipelineContext, bothub по умолчанию это клиент фикстуры. Заглушке
    клиента chat_json подставляется, пока stub_chat=True."""
    resolved = dict(_RESOLVED if resolved is None else resolved)
    calls, chats, resolves = [], [], []

    async def recording_resolve(reference, metadata_svc, trace=None, bothub=None):
        resolves.append(copy.deepcopy(reference))
        if resolve is not None:
            return await resolve(reference, metadata_svc, trace=trace, bothub=bothub)
        return dict(resolved)

    spy = _TraceSpy(description)
    bothub = ctx_kwargs.setdefault("bothub", bothub_client)
    ctx = PipelineContext(description=description, extract=copy.deepcopy(extract),
                          on_progress=progress, trace=spy, **ctx_kwargs)
    fake_chat = _chat(extract, chats, exact_rank=exact_rank)
    if stub_chat and bothub is not None and bothub is not bothub_client:
        bothub.chat_json = fake_chat          # заглушке подменяем её chat_json
    tail_patch = (patch("services.pipelines.similar._rank_and_decide", rank_tail)
                  if rank_tail is not None else nullcontext())
    if probe_error is not None:
        probe_result = probe_error
    with patch("services.llm_search.search_metadata",
               side_effect=_youtube(description, calls, probe=probe, exact=exact,
                                    similar=similar, probe_result=probe_result)), \
         patch("services.llm_search._resolve_reference", side_effect=recording_resolve), \
         patch.object(bothub_client, "chat_json", side_effect=fake_chat), \
         tail_patch:
        out = await SimilarPipeline().run(ctx)
    return SimpleNamespace(out=out, searches=calls, chats=chats, spy=spy,
                           resolves=resolves)


def _real_resolve(real):
    """Resolve: опечатанному референсу результат прода, настоящему `real`."""
    async def resolve(reference, metadata_svc, trace=None, bothub=None):
        return dict(_RESOLVED) if reference["artist"] == "Musical Otange" else dict(real)
    return resolve


def queries_of(h):
    """Только списки запросов, по порядку вызовов."""
    return [q for q, _, _ in h.searches]


def spy_has_no_rescue(spy):
    """Ни спана, ни метки: спасение даже не начиналось."""
    return spy.rescue_span() is None and "typo-rescue" not in spy.tags


def kept_ordinary(h):
    """Обычный путь «похожего» без следов спасения: один поиск по запросам
    LLM#1, intent similar, без пометки."""
    return (h.searches == [_SIMILAR_CALL] and h.out.intent == "similar"
            and "typo_rescue" not in h.out.signals and spy_has_no_rescue(h.spy))


def probed_and_kept_ordinary(h):
    """Проба была, спасения не вышло: за ней обычный путь без пометки."""
    return (h.searches == [_PROBE_CALL, _SIMILAR_CALL] and h.out.intent == "similar"
            and "typo_rescue" not in h.out.signals
            and h.spy.rescue_span() is not None and "typo-rescue" not in h.spy.tags)


def ids_of(out):
    return [c.video_id for c in out.candidates]


_PLAN = rescue_plan(_DESC, _EXTRACT["reference"], _RESOLVED)
_TAIL = frozenset(_PLAN["tail"])


# ════ 0. защита набора ════

def test_network_is_blocked(_no_network):
    """Сама защита (общая на весь набор: tests/conftest.py::_no_network):
    попытка соединения или разрешения имени падает, а не уходит в сеть, и
    попадает в счётчик. Настоящий сокет создаём — иначе нечему отказывать —
    и закрываем. Попытки чистим: это проверка защиты, а не нарушение."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(ConnectionRefusedError, match="connect 127.0.0.1:9"):
            sock.connect(("127.0.0.1", 9))
        assert sock.connect_ex(("127.0.0.1", 9)) == errno.ECONNREFUSED
    finally:
        sock.close()
    with pytest.raises(ConnectionRefusedError, match="create_connection 127.0.0.1:9"):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(socket.gaierror, match="getaddrinfo www.youtube.com:443"):
        socket.getaddrinfo("www.youtube.com", 443)

    assert _no_network == [
        "connect 127.0.0.1:9", "connect_ex 127.0.0.1:9",
        "create_connection 127.0.0.1:9", "getaddrinfo www.youtube.com:443"]
    _no_network.clear()


# ════ 1. прод ════

async def test_prod_misspelled_artist_finds_the_real_song(bothub_client, caplog):
    """Сквозной прод-случай через search_candidates. Resolve идёт по-настоящему:
    без Last.fm он даёт тот же результат, что и на проде (source «llm»,
    соседей нет). Человек получает «Emotional Oranges - West Coast Love»,
    а не Ty Dolla $ign «Or Nah»."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    calls, chats, progress = [], [], []

    async def on_progress(stage, text):
        progress.append((stage, text))

    async def fake_search(queries, per_query=20, on_progress=None, **kwargs):
        calls.append((tuple(queries), per_query, kwargs.get("allow_soundcloud")))
        if list(queries) == [_DESC]:
            return [dict(c) for c in _PROBE]
        if any(_EXACT_QUERY in q for q in queries):
            return [dict(c) for c in _EXACT]
        return [dict(c) for c in _SIMILAR]

    async def fake_chat(system, user, max_tokens=None, trace=None,
                        gen_name="llm", model=None):
        chats.append(gen_name)
        if gen_name == "llm-extract":
            return copy.deepcopy(_EXTRACT)
        return _rank([c["video_id"] for c in _SIMILAR])

    spy = _TraceSpy(_DESC)
    with patch("services.llm_search.search_metadata", side_effect=fake_search), \
         patch.object(bothub_client, "chat_json", side_effect=fake_chat):
        out = await search_candidates(_DESC, bothub_client, trace=spy,
                                      on_progress=on_progress)

    assert out.intent == "this_track"
    best = out.candidates[out.best_index]
    assert best.video_id == "PaSON7HvFao" and best.title == _AUDIO_TITLE
    assert out.signals["typo_rescue"] == _MARKER
    assert out.intro == _HEAD
    assert out.target == {"artist": "Emotional Oranges", "track": "west coast love",
                          "variant": None}
    assert not out.need_clarify
    # Первый поиск ушёл с фразой как написали и только по YouTube (короткому
    # поиску SoundCloud не нужен), за ним точный трек. Поиска «похожего» не было.
    assert calls[0] == _PROBE_CALL
    assert calls == [_PROBE_CALL, _EXACT_CALL]
    # В пуле только загрузки найденной записи
    assert set(ids_of(out)) == _RECORD and out.best_index == 0
    assert "Ty Dolla" not in {c.channel for c in out.candidates}
    # Трейс: спан «typo-rescue» и метка
    sp = spy.rescue_span()
    assert sp is not None and sp.as_type == "retriever"
    assert sp.input == {"query": _DESC, "typed_artist": "Musical Otange"}
    assert sp.output == {"raw": 8, "match": "PaSON7HvFao"}
    assert "typo-rescue" in spy.tags
    # Прогресс и строка журнала
    assert ("intro", _HEAD) in progress
    assert ("typo rescue: unknown artist 'Musical Otange' in 'Musical otange "
            "west coast love' -> Emotional Oranges - west coast love") in caplog.text
    assert chats[0] == "llm-extract"


async def test_prod_case_on_the_pipeline_level(bothub_client):
    """То же на уровне конвейера: resolve подменён на результат прода."""
    h = await _run(bothub_client, _DESC, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]
    assert set(ids_of(h.out)) == _RECORD


def test_real_probe_two_strong_votes_and_four_confirming():
    """Согласованность на настоящей пробе. Два сильных голоса: официальная
    загрузка и караоке «[MR/Inst]», которую регулярка шума не помечает. Четыре
    подтверждающих: кавер, live, хореография, лирик-видео. «MUL ACADEMY»
    больше не голосует: декор после «/» канал не подтверждает."""
    strong = {row["video_id"]: artist for row, artist, _how, is_strong
              in _vote_tally(_PROBE, _TAIL) if is_strong}
    confirming = {row["video_id"]: artist for row, artist, _how, is_strong
                  in _vote_tally(_PROBE, _TAIL) if not is_strong}
    assert strong == {"PaSON7HvFao": "Emotional Oranges",
                      "975aULBa04g": "Emotional Oranges"}
    assert confirming == {"-aJaxP7iEWU": "Emotional Oranges",
                          "V8HZ8ytCN6s": "Emotional Oranges",
                          "_8fBFa873a8": "Emotional Oranges",
                          "IlkG7Zo5SwA": "Emotional Oranges"}
    # без голоса остались строка танц-канала (шум, кредита нет, канал не
    # подтверждён) и фан заливка с названием впереди
    assert not (set(strong) | set(confirming)) & {"oPRyE6bzOcI", "FygnMAL5Wvg"}
    hit = _vote_artist(_PROBE, _PLAN)
    assert hit["artist"] == "Emotional Oranges"
    assert hit["video_id"] == "PaSON7HvFao" and hit["title"] == _AUDIO_TITLE


# ════ 2-6. когда спасение не начинается ════

async def test_artist_with_neighbors_keeps_the_similar_flow(bothub_client):
    """Соседи есть: исполнитель существует, обычный путь без пробы."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=["Ty Dolla $ign"]))
    assert h.out.intent == "similar"
    assert "typo_rescue" not in h.out.signals
    assert h.out.intro == _EXTRACT["intro"]
    # Сосед в запросах, поиска по фразе не было. С 28.11.2026 перед соседями
    # идут до трёх запросов названных треков (в этом extract каждый запрос
    # LLM#1 называет трек), четвёртый остаётся за соседом.
    assert h.searches == [(("YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
                            "Ty Dolla $ign", "The Game All Eyez ft. Jeremih"), 20, None)]
    assert spy_has_no_rescue(h.spy)


async def test_artist_confirmed_by_a_channel_keeps_the_similar_flow(bothub_client):
    """source «ytdlp-channel», соседей нет: исполнителя подтвердил канал."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, source="ytdlp-channel"))
    assert kept_ordinary(h)


async def test_reference_with_a_track_keeps_the_similar_flow(bothub_client):
    """В референсе есть трек: это не «исполнитель без имени песни»."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["track"] = "West Coast Love"
    h = await _run(bothub_client, _DESC, extract,
                   resolved=dict(_RESOLVED, track="West Coast Love"))
    assert kept_ordinary(h)


async def test_short_tail_keeps_the_similar_flow(bothub_client):
    """«похожее на Musical otange love»: после исполнителя одно слово."""
    h = await _run(bothub_client, "похожее на Musical otange love", _EXTRACT)
    assert kept_ordinary(h)


async def test_tail_of_generic_words_only_keeps_the_similar_flow(bothub_client):
    """«similar to unknown band sad songs»: в хвосте нет ни одного
    содержательного слова, названия тут нет."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["artist"] = "unknown band"
    resolved = dict(_RESOLVED, artist="unknown band")
    h = await _run(bothub_client, "similar to unknown band sad songs", extract,
                   resolved=resolved)
    assert kept_ordinary(h)


@pytest.mark.parametrize("title_word", ["californication", "teardrops"])
async def test_one_word_tail_costs_no_extra_search(bothub_client, title_word):
    """Хвост из одного слова (californication, teardrops) вне контракта: план
    не строится, лишнего обращения к поиску нет."""
    extract = copy.deepcopy(_EXTRACT)
    extract["reference"]["artist"] = "Zqx Band"
    resolved = dict(_RESOLVED, artist="Zqx Band")
    h = await _run(bothub_client, f"похожее на Zqx Band {title_word}", extract,
                   resolved=resolved)
    assert kept_ordinary(h)


# ════ 7-13. когда спасение не удаётся или мешает ════

async def test_probe_with_wrong_songs_falls_back_to_similar(bothub_client):
    """Проба вернула не то (песни Ty Dolla $ign): обычный путь «похожего».
    Проба была ровно одна, всего search_metadata вызван дважды."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_SIMILAR)
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert h.chats == ["llm-rank"]
    assert h.spy.rescue_span().output == {"raw": 4, "match": ""}


async def test_failing_probe_falls_back_to_similar(bothub_client, caplog):
    """Проба кинула исключение: поиск не падает, идёт обычный путь."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe_error=RuntimeError("ytsearch failed"))
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert "typo rescue: phrase probe failed" in caplog.text
    assert h.spy.rescue_span().output == {"raw": 0, "match": ""}


async def test_failing_probe_processing_keeps_the_ordinary_flow(bothub_client, caplog):
    """Вся обработка пробы внутри try: фильтр кандидатов кинул исключение на
    строках пробы. Ошибка проглатывается, обычный путь идёт дальше с тем же
    фильтром."""
    from services.llm_search import _filter_candidates as real_filter
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    calls = []

    def flaky(raw, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("duration")
        return real_filter(raw, *args, **kwargs)

    with patch("services.llm_search._filter_candidates", side_effect=flaky):
        h = await _run(bothub_client, _DESC, _EXTRACT)
    assert probed_and_kept_ordinary(h)
    assert h.out.candidates[h.out.best_index].video_id == "OrNah000001"
    assert "typo rescue: phrase probe failed" in caplog.text


@pytest.mark.parametrize("junk", [None, {"entries": []}, "west coast love"])
async def test_probe_answer_that_is_not_a_list_keeps_the_ordinary_flow(
        bothub_client, caplog, junk):
    """Проба вернула None, словарь или строку: обычный путь без падения.
    Несписок молча отбрасывается, а не роняет поиск."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT, probe_result=junk)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 0, "match": ""}
    if junk is not None:
        assert (f"typo rescue: phrase probe returned {type(junk).__name__}, "
                "ignored") in caplog.text


async def test_russian_phrase_is_rescued(bothub_client):
    """«похожее на Musical otange west coast love»: слова просьбы отрезаны,
    трек остался словами человека."""
    desc = "похожее на Musical otange west coast love"
    h = await _run(bothub_client, desc, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD
    assert h.searches == [((desc,), 12, False), _EXACT_CALL]


async def test_empty_exact_search_falls_back_to_similar(bothub_client):
    """Поиск точного трека ничего не вернул: откат на обычный путь."""
    h = await _run(bothub_client, _DESC, _EXTRACT, exact=[])
    assert h.out.intent == "similar"
    assert h.out.intro == _EXTRACT["intro"]
    assert h.searches == [_PROBE_CALL, _EXACT_CALL, _SIMILAR_CALL]
    assert h.chats == ["llm-rank"]            # только ранж «похожего»
    assert "typo_rescue" not in h.out.signals
    assert "typo-rescue" not in h.spy.tags


async def test_exact_pool_without_the_record_falls_back(bothub_client):
    """Точный поиск ответил, но загрузок найденной записи в ответе нет:
    спасения нет, обычный путь."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   exact=[_EXACT[1], _EXACT[7]])
    assert h.out.intent == "similar"
    assert h.searches == [_PROBE_CALL, _EXACT_CALL, _SIMILAR_CALL]
    assert "typo_rescue" not in h.out.signals


async def test_rank_clarify_on_the_exact_track_falls_back(bothub_client):
    """LLM#2 на точном треке попросила уточнение: вызывающий идёт обычным
    путём «похожего», уточнение не всплывает наружу."""
    without_official = [c for c in _EXACT if c["video_id"] != "PaSON7HvFao"]
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   exact=[dict(c, views=c["views"] // 10) for c in without_official],
                   exact_rank=_rank([c["video_id"] for c in without_official],
                                    need_clarify=True))
    assert h.out.intent == "similar"
    assert not h.out.need_clarify
    assert "typo_rescue" not in h.out.signals


async def test_failing_progress_does_not_break_the_rescue(bothub_client):
    """on_progress кидает исключение: спасение всё равно возвращает
    результат, прогресс никогда не должен ломать поиск."""
    seen = []

    async def progress(stage, text):
        seen.append((stage, text))
        if stage == "intro":
            raise RuntimeError("chat closed")

    h = await _run(bothub_client, _DESC, _EXTRACT, progress=progress)
    assert h.out.intent == "this_track"
    assert h.out.candidates[h.out.best_index].video_id == "PaSON7HvFao"
    assert h.out.intro == _HEAD
    assert seen[-1] == ("intro", _HEAD)


# ════ имя исполнителя: кредит в названии первичен, канал вторичен ════

@pytest.mark.parametrize("title, channel, want", [
    # кредит в названии, канал ни при чём
    ("[MR/Inst] Emotional Oranges - West Coast Love", "Karaoke MR", "Emotional Oranges"),
    ("[LIVE BITE] Emotional Oranges - West Coast Love I Wonderwall Stage",
     "Wonderwall Stage", "Emotional Oranges"),
    ("Cover | Emotional Oranges - West Coast Love (Cover by NATTY)",
     "KISS OF LIFE", "Emotional Oranges"),
    ("Emotional Oranges - West Coast Love | A COLORS SHOW", "COLORS", "Emotional Oranges"),
    ("Emotional Oranges (Official) - West Coast Love", "", "Emotional Oranges"),
    ("Emotional Oranges - West Coast Love", "Music Daily", "Emotional Oranges"),
    ("Emotional Oranges — West Coast Love", "Музыка", "Emotional Oranges"),
    # кредита нет: название впереди либо тире нет
    ("West coast love - Emotional orange", "westcoastvibes", ""),
    ("West Coast Love", "Emotional Oranges - Topic", "Emotional Oranges"),
    ("West Coast Love", "EmotionalOrangesVEVO", "EmotionalOranges"),
    ("West Coast Love", "West Coast Love - Topic", ""),              # имя из одних слов хвоста
    ("West Coast Love", "Various Artists - Topic", ""),       # псевдоисполнитель
    ("West Coast Love", "Music Daily", ""),                   # канал название не подтверждает
    ("West Coast Love", "Emotional Vibes", ""),               # общее слово не в счёт
    ("Emotional West Coast Love", "Emotional Oranges", ""),   # нужно ВСЕ слова канала
    ("West Coast Love (Official Video)", "Emotional Oranges", ""),   # вне хвоста слов нет
    ("West Coast Love (feat. Someone) | A COLORS SHOW", "COLORS", ""),   # подпись шоу это декор
    # декор после «/»: канал подтверждается только названием до косой черты
    ("WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL ACADEMY",
     "MUL ACADEMY", ""),
    ("WEST COAST LOVE - EMOTIANAL ORANGE / GROUP B / MUL ACADEMY",
     "MUL ACADEMY", ""),
    ("Emotional Oranges West Coast Love", "Music Daily", ""),
    ("Emotional Oranges West Coast Love", "Emotional Oranges", "Emotional Oranges"),
    ("Emotional Oranges 'West Coast Love'", "Emotional Oranges Official",
     "Emotional Oranges Official"),                           # ярлык не мешает подтверждению
    ("Live - West Coast Love", "", ""),                       # кредит не называет исполнителя
])
def test_what_a_probe_row_names(title, channel, want):
    assert _named_artist({"title": title, "channel": channel}, _TAIL)[0] == want


def test_artist_key_ignores_case_spacing_and_labels():
    """Строки сверяются по ключу: «Emotional Oranges», «EMOTIONAL ORANGES»,
    «EmotionalOranges» и «Emotional Oranges Official» это один исполнитель."""
    keys = {_artist_key(n) for n in (
        "Emotional Oranges", "EMOTIONAL ORANGES", "EmotionalOranges",
        "Emotional Oranges Official", "The Weeknd", "TheWeeknd")}
    assert keys == {"emotionaloranges", "weeknd"}


@pytest.mark.parametrize("spellings, key", [
    (("Motörhead", "Motorhead", "MOTÖRHEAD"), "motorhead"),
    (("Mötley Crüe", "Motley Crue"), "motleycrue"),
    (("Beyoncé", "Beyonce"), "beyonce"),
    (("Ty Dolla $ign", "Ty Dolla Sign"), "tydollasign"),
    (("A$AP Rocky", "ASAP Rocky"), "asaprocky"),
    (("Ke$ha", "Kesha"), "kesha"),
])
def test_artist_key_folds_diacritics_and_the_dollar_sign(spellings, key):
    """Диакритика сворачивается (Motörhead и Motorhead), «$» читается как
    «s» (Ty Dolla $ign и Ty Dolla Sign): по-разному написанные строки одной
    песни не делят голоса."""
    assert {_artist_key(s) for s in spellings} == {key}


def test_channel_words_are_long_and_neither_generic_nor_labels():
    """Значимые слова канала: длиной от 3, без общих слов и без ярлыков
    загрузки и канала. Канал из одних таких слов названием не
    подтверждается."""
    assert _channel_words("Emotional Oranges Official") == ["emotional", "oranges"]
    assert _channel_words("Emotional Oranges HD Channel") == ["emotional", "oranges"]
    assert _channel_words("Music Daily") == ["daily"]
    assert _channel_words("Chill Vibes") == []
    assert _channel_words("U2") == []
    assert _channel_words("Official HD Channel") == []


@pytest.mark.parametrize("without_official", [False, True])
async def test_karaoke_upload_first_gives_the_artist_from_the_title(
        bothub_client, without_official):
    """Караоке-загрузка в пробе первая (у официальной меньше просмотров или
    её нет): исполнителя даёт название, а не канал «Karaoke MR»."""
    probe = [dict(c) for c in _PROBE]
    if without_official:
        probe = [c for c in probe if c["video_id"] != "PaSON7HvFao"]
    else:
        next(c for c in probe if c["video_id"] == "PaSON7HvFao")["views"] = 20_000
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.spy.rescue_span().output["match"] == "975aULBa04g"


@pytest.mark.parametrize("fan", [
    _c("v1", "West Coast Love (Official Audio)", "Vibe Music", 214, 900_000),
    _c("v2", "West Coast Love | A COLORS SHOW", "COLORS", 214, 900_000),
    _c("v3", "West Coast Love (Official Audio)", "Music Daily", 214, 900_000),
])
async def test_unconfirmed_channel_is_not_taken_for_the_artist(bothub_client, fan):
    """Две строки на одном канале, и в названии исполнителя нет: канал,
    которого название не подтверждает («Vibe Music», «COLORS» из подписи
    шоу, «Music Daily»), исполнителем не становится."""
    twin = dict(fan, video_id=fan["video_id"] + "b", views=800_000)
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[fan, twin])
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 2, "match": ""}


async def test_show_label_channel_loses_to_the_title_credit(bothub_client):
    """«... | A COLORS SHOW»: строку называет кредит в названии, а не канал
    шоу. Подпись шоу не попадает и в строку для человека."""
    probe = [_c("c1", "Emotional Oranges - West Coast Love | A COLORS SHOW",
                "COLORS", 214, 500_000),
             _c("c2", "Emotional Oranges - West Coast Love", "COLORS", 214, 400_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_leading_bracket_groups_do_not_hide_the_credit(bothub_client):
    """«[MR/Inst] Emotional Oranges - ...» и «[Instrumental] Emotional
    Oranges - ...» без канала: ведущие группы в скобках отбрасываются, обе
    строки называют «Emotional Oranges»."""
    probe = [_probe_row("975aULBa04g", channel=""),
             _c("k2", "[Instrumental] Emotional Oranges - West Coast Love",
                "", 215, 40_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


async def test_cover_prefix_does_not_hide_the_credit(bothub_client):
    """«Cover | Emotional Oranges - ...»: сегмент до «|» это декор."""
    probe = [_probe_row("-aJaxP7iEWU", channel=""),
             _c("c2", "Cover | Emotional Oranges - West Coast Love", "", 214, 5_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


_NOISY_CREDIT_ROWS = [_probe_row("-aJaxP7iEWU"), _probe_row("IlkG7Zo5SwA"),
                     _probe_row("FygnMAL5Wvg")]


async def test_noisy_rows_alone_elect_nobody(bothub_client):
    """Шумные строки с кредитом (кавер, лирик-видео) никого не выдвигают:
    сильного голоса нет, спасения нет."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_NOISY_CREDIT_ROWS)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


async def test_noisy_rows_add_votes_to_a_strong_artist(bothub_client):
    """Шумные строки подтверждают того, кого уже назвал сильный голос: одна
    чистая строка с кредитом и кавер с лирик-видео дают три голоса."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=_NOISY_CREDIT_ROWS + [_probe_row("PaSON7HvFao")])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_platform_channels_need_no_title_confirmation(bothub_client):
    """«... - Topic» и VEVO: авторский канал платформы, названию
    подтверждать его не нужно. Тире в заголовке нет, в показ идёт фраза
    запроса как есть."""
    probe = [_c("p1", "West Coast Love", "Emotional Oranges - Topic", 214, 300_000),
             _c("p2", "West Coast Love", "EmotionalOrangesVEVO", 214, 200_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == "Похоже, вы искали трек: Emotional Oranges - west coast love"


async def test_own_upload_without_the_artist_in_the_title_confirms_its_topic_channel(
        bothub_client):
    """(27.11, третий круг ревью) Своя загрузка, в названии которой нет имени
    исполнителя («West Coast Love (Official Video)» на канале «Emotional
    Oranges»), рядом с Topic-загрузкой той же песни: платформа даёт сильный
    голос, обычный канал его подтверждает. Форма реальная: 7 строк из 25 на
    канале исполнителя в пулах прода. До правки такая загрузка голоса не
    давала, и настоящие случаи с одной строкой кредита терялись."""
    own = _c("t1", "West Coast Love (Official Video)", "Emotional Oranges", 214, 300_000)
    topic = _c("t2", "West Coast Love", "Emotional Oranges - Topic", 214, 200_000)
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[own, topic])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER

    # без сильного голоса канал никого не выдвигает: две такие загрузки
    # сами по себе спасения не дают
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[own, dict(own, video_id="t3", views=250_000)])
    assert probed_and_kept_ordinary(h)


async def test_plain_channel_row_only_confirms_an_already_named_artist(bothub_client):
    """Строка без кредита на обычном канале: добавляет голос только тому, кого
    уже назвал сильный голос с тем же ключом. Две такие строки сами по себе
    никого не выдвигают."""
    plain = _c("p1", "Emotional Oranges West Coast Love", "Emotional Oranges",
               214, 500_000)
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[plain, dict(plain, video_id="p1b", views=400_000)])
    assert probed_and_kept_ordinary(h)
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[plain, _probe_row("PaSON7HvFao")])
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER


async def test_own_channel_named_like_the_artist_confirms(bothub_client):
    """(27.11, третий круг ревью) Обычный канал, чьё имя даёт тот же ключ, что
    сильный голос, подтверждает исполнителя, даже если в названии видео есть
    лишь часть слов его имени («Emotional West Coast Love» на канале
    «Emotional Oranges»): это своя загрузка. Канал с другим именем
    («Emotional Vibes») подтверждением не служит: одного сильного голоса до
    двух не хватает."""
    probe = [_probe_row("PaSON7HvFao"),
             _c("p1", "Emotional West Coast Love", "Emotional Oranges", 214, 500_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER

    probe = [_probe_row("PaSON7HvFao"),
             _c("p1", "Emotional West Coast Love", "Emotional Vibes", 214, 500_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


async def test_credit_and_channel_spellings_count_as_one_artist(bothub_client):
    """Кредит в названии и обычный канал с ярлыком («Official»): ключи
    совпадают, сильного голоса и подтверждения хватает. Имя для показа
    берётся из строки с кредитом в названии, а не «Emotional Oranges
    Official» из канала."""
    probe = [_c("n1", "Emotional Oranges West Coast Love",
                "Emotional Oranges Official", 214, 500_000),
             _c("n2", "Emotional Oranges - West Coast Love",
                "EmotionalOrangesVEVO", 214, 400_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_clip_and_unknown_duration_still_vote(bothub_client):
    """Длительность для голоса не важна: обрывок в 45 с и строка без
    длительности тоже называют исполнителя."""
    probe = [_c("x1", "[MR/Inst] Emotional Oranges - West Coast Love",
                "Karaoke MR", 45, 5_000_000),
             _c("x2", "Emotional Oranges - West Coast Love (Lyric Video)",
                "Lyric Station", 0, 4_000_000)]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.intro == _HEAD


async def test_differently_spelled_rows_are_one_artist(bothub_client):
    """Motörhead и Motorhead, Ty Dolla $ign и Ty Dolla Sign: по-разному
    написанные строки одной песни не делят голоса."""
    ace = {"tail": ["ace", "of", "spades"], "phrase": "ace of spades"}
    hit = _vote_artist([
        _c("d1", "Motörhead - Ace of Spades", "Motörhead", 271, 90_000_000),
        _c("d2", "Motorhead - Ace of Spades (Lyrics)", "Lyric Station", 270, 5_000_000)],
        ace)
    assert hit["artist"] == "Motörhead" and hit["video_id"] == "d1"
    or_nah = {"tail": ["or", "nah"], "phrase": "or nah"}
    hit = _vote_artist([
        _c("y1", "Ty Dolla $ign - Or Nah (ft. The Weeknd)", "Ty Dolla $ign", 251, 500_000_000),
        _c("y2", "Ty Dolla Sign - Or Nah (Lyrics)", "Lyrics", 250, 1_000_000)],
        or_nah)
    assert hit["artist"] == "Ty Dolla $ign" and hit["video_id"] == "y1"


_DANCE_ROWS = [
    _probe_row("oPRyE6bzOcI", duration=200, views=3_000_000),
    _c("MUL00000002", "WEST COAST LOVE - EMOTIANAL ORANGE / GROUP B / MUL ACADEMY",
       "MUL ACADEMY", 200, 2_000_000),
]


@pytest.mark.parametrize("credit_rows, want", [
    (["PaSON7HvFao"], "similar"),            # один сильный голос: до двух не дотягивает
    (["PaSON7HvFao", "IlkG7Zo5SwA"], "this_track"),   # побеждает кредит
], ids=["one-credit-row", "two-credit-rows"])
async def test_decor_after_the_slash_does_not_confirm_a_channel(
        bothub_client, credit_rows, want):
    """Канал «MUL ACADEMY» с двумя загрузками, где имя канала стоит в декоре
    после названия («... / MUL ACADEMY»), против одной или двух строк с
    кредитом: фан-канал не побеждает никогда."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=_DANCE_ROWS + [_probe_row(v) for v in credit_rows])
    if want == "similar":
        assert probed_and_kept_ordinary(h)
    else:
        assert h.out.intent == "this_track"
        assert h.out.signals["typo_rescue"] == _MARKER


_COVERS = [_c(f"cx{i}", "Singer X - West Coast Love (Cover)", "Singer X", 214,
              400_000 + i) for i in range(3)]


@pytest.mark.parametrize("credit_rows, want", [
    (["PaSON7HvFao"], "similar"),            # кавер-певец не побеждает
    (["PaSON7HvFao", "IlkG7Zo5SwA"], "this_track"),   # оригинал побеждает
], ids=["one-credit-row", "two-credit-rows"])
async def test_covers_do_not_elect_the_cover_singer(bothub_client, credit_rows, want):
    """Три кавера с кредитом кавер-певца против одной строки оригинала:
    кавер-певец не побеждает. Против двух строк оригинала побеждает
    оригинал."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   probe=[_probe_row(v) for v in credit_rows] + _COVERS)
    if want == "similar":
        assert probed_and_kept_ordinary(h)
        assert h.spy.rescue_span().output["match"] == ""
    else:
        assert h.out.intent == "this_track"
        assert h.out.signals["typo_rescue"] == _MARKER


async def test_rows_without_the_whole_tail_do_not_vote(bothub_client):
    """Голосуют только строки, где есть весь хвост. Две загрузки чужой песни
    одного исполнителя рядом с одной строкой найденной ничего не решают."""
    probe = [_c("o1", "Ty Dolla $ign - Or Nah (Official Video)", "Ty Dolla $ign", 251, 5_000_000),
             _c("o2", "Ty Dolla $ign - Or Nah (Lyric Video)", "Ty Dolla $ign", 250, 4_000_000),
             _probe_row("PaSON7HvFao")]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


@pytest.mark.parametrize("single", [
    _probe_row("PaSON7HvFao"),
    _probe_row("-aJaxP7iEWU"),
    _probe_row("FygnMAL5Wvg"),
])
async def test_one_row_names_nobody(bothub_client, single):
    """Одна-единственная строка с кредитом ничего не решает."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=[single])
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output == {"raw": 1, "match": ""}


_OTHER_SINGERS = [
    _c("s1", "Lana Del Rey - West Coast Love (Official Video)", "LanaDelReyVEVO",
       260, 3_000_000),
    _c("s2", "Some Singer - West Coast Love", "Some Singer - Topic", 230, 900_000),
]


@pytest.mark.parametrize("twice", [False, True])
async def test_two_artists_with_the_same_count_name_nobody(bothub_client, twice):
    """Два разных кредита при одном счёте (по строке или по две у каждого):
    исполнителя не решает никто."""
    probe = _OTHER_SINGERS + [_probe_row("PaSON7HvFao", views=40_000)]
    if twice:
        probe += [dict(_OTHER_SINGERS[0], video_id="s1b",
                       title="Lana Del Rey - West Coast Love"),
                  dict(_OTHER_SINGERS[1], video_id="s2b",
                       title="Some Singer - West Coast Love (Audio)")]
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=probe)
    assert probed_and_kept_ordinary(h)
    assert h.spy.rescue_span().output["match"] == ""


# ════ отвергнутая песня не возвращается, передача реального референса ════

def test_cut_to_record_keeps_the_record_and_drops_rejected_titles():
    """Обрезка пула: остаются загрузки найденной записи (очищенное название
    содержит весь хвост), отвергнутые по названию выбрасываются той же
    отбраковкой, что в _filter_and_enrich."""
    pool = [Candidate("a", _AUDIO_TITLE, "Emotional Oranges", 215, 1),
            Candidate("b", _SHOW_TITLE, "Emotional Oranges", 647, 1),
            Candidate("c", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 1),
            Candidate("d", "Emotional Oranges", "Release - Topic", 200, 1)]
    record, rejected = _cut_to_record(pool, _TAIL, set())
    assert [c.video_id for c in record] == ["a", "c"] and rejected == 0
    # человек отверг найденную песню по названию карточки
    record, rejected = _cut_to_record(pool, _TAIL, _banned_keys({_AUDIO_TITLE}))
    assert record == [] and rejected == 2
    # запрет по другой песне найденную запись не трогает
    record, rejected = _cut_to_record(pool, _TAIL, _banned_keys({"Emotional Oranges"}))
    assert [c.video_id for c in record] == ["a", "c"] and rejected == 0


@pytest.mark.parametrize("title, want", [
    ("Emotional Oranges - West Coast Love (Audio)", "West Coast Love"),
    ("[MR/Inst] Emotional Oranges - West Coast Love", "West Coast Love"),
    ("Emotional Oranges — West Coast Love [Official Lyric Video]", "West Coast Love"),
    ("West Coast Love - Emotional Oranges", "West Coast Love"),       # название впереди
    ("Emotional Oranges - West Coast Love | A COLORS SHOW", "West Coast Love"),   # подпись шоу отрезана
    ("West Coast Love", "west coast love"),                 # тире нет: фраза как есть
    ("Emotional Oranges - (Audio)", "west coast love"),     # после среза пусто
    ("Emotional Oranges - West Coast", "west coast love"),  # хвост не целиком ни с одной стороны
])
def test_shown_title(title, want):
    assert _shown_title(title, "west coast love", _TAIL) == want


def test_record_is_rejected_when_a_rejected_title_holds_the_whole_tail():
    """Запись отвергнута, когда весь хвост есть в одном из отвергнутых
    названий, даже у строки с названием впереди. Чужая песня не в счёт."""
    assert _record_rejected({_AUDIO_TITLE}, _TAIL)
    assert _record_rejected({"West Coast Love - Emotional Oranges"}, _TAIL)
    assert _record_rejected({"Emotional Oranges - West Coast Love (Lyrics)"}, _TAIL)
    assert not _record_rejected({"Emotional Oranges"}, _TAIL)
    assert not _record_rejected({"Emotional Oranges - West Coast Love"},
                                frozenset(["west", "coast", "love", "song"]))
    assert not _record_rejected(None, _TAIL)
    assert not _record_rejected(set(), _TAIL)


async def test_rejected_record_is_handed_over_with_the_real_reference(
        bothub_client, caplog):
    """excluded_titles держит найденную песню (сайт шлёт название карточки на
    каждый «Не то»): спасение не возвращает её. Поиск «похожего» идёт с
    настоящим референсом и без запросов LLM#1, точного поиска не нужно."""
    caplog.set_level(logging.INFO, logger="bot.llm_search")
    h = await _run(bothub_client, _DESC, _EXTRACT, resolve=_real_resolve(_REAL_RESOLVED),
                   excluded_titles={_AUDIO_TITLE})
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert "typo_rescue" not in h.out.signals
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]
    assert h.resolves == [_EXTRACT["reference"], _REAL_REFERENCE]
    assert _HANDOVER_LOG in caplog.text
    assert "typo-rescue" not in h.spy.tags


async def test_empty_pool_after_the_title_rejection_is_a_handover(bothub_client):
    """Отбраковка по названию опустошила остаток после точного поиска: не
    None, а передача. Проверка напрямую с подменённой пробой, досрочной
    проверкой отказа и точным поиском: иначе эту развилку не достать, отказ
    обычно виден раньше поиска."""
    async def fake_run(self, ctx):
        return SearchOut(intent="this_track", signals={}, queries=[], assoc=[],
                         candidates=[Candidate("a", _AUDIO_TITLE, "Emotional Oranges", 215, 1),
                                     Candidate("c", _WCL + " (Lyrics)", "Malurus Lyrics", 224, 1)],
                         best_index=0, confidence="high")

    ctx = PipelineContext(description=_DESC, extract=copy.deepcopy(_EXTRACT),
                          bothub=bothub_client, trace=_TraceSpy(_DESC),
                          excluded_titles={_AUDIO_TITLE})
    hit = {"artist": "Emotional Oranges", "track": "west coast love",
           "video_id": "x", "title": "West Coast Love - Emotional Oranges"}
    with patch("services.pipelines._typo_rescue.probe_phrase",
               AsyncMock(return_value=hit)), \
         patch("services.pipelines._typo_rescue._record_rejected", return_value=False), \
         patch.object(ThisTrackPipeline, "run", fake_run):
        out = await try_typo_rescue(ctx, _EXTRACT["reference"], dict(_RESOLVED))
    assert out == {"handover": {"artist": "Emotional Oranges", "track": "West Coast Love"}}


async def test_handover_without_neighbors_keeps_the_llm_queries(bothub_client):
    """У настоящего исполнителя соседей не нашлось: остаются запросы LLM#1,
    референс всё равно настоящий."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolve=_real_resolve(dict(_REAL_REFERENCE, source="llm", neighbors=[])),
                   excluded_titles={_AUDIO_TITLE})
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]


_SITE_MISS = dict(resolve=_real_resolve(_REAL_RESOLVED), excluded_titles={_AUDIO_TITLE})


@pytest.mark.parametrize("streak", [2, 3])
async def test_handover_starts_the_neighbor_window_from_zero(bothub_client, streak):
    """Передача при streak 2 и 3: промахи шли по несуществующему имени, для
    настоящего референса окно соседей начинается с нуля. Поиск не пустой, в
    нём соседи с нулевого окна. Раньше на третьем «Не то» окно уходило за
    список соседей и человек получал «Не смог ничего подобрать»."""
    h = await _run(bothub_client, _DESC, _EXTRACT, restart_streak=streak, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]
    assert h.out.candidates and not h.out.need_clarify


@pytest.mark.parametrize("neighbors", [[], ["Emotional Oranges"]],
                         ids=["no-neighbors", "self-only"])
async def test_handover_with_an_empty_window_keeps_the_llm_queries(bothub_client, neighbors):
    """Окно пустое (соседей нет или в списке только сам исполнитель):
    остаются запросы LLM#1, какой бы ни был streak."""
    real = dict(_REAL_REFERENCE, source="llm", neighbors=neighbors)
    h = await _run(bothub_client, _DESC, _EXTRACT, resolve=_real_resolve(real),
                   excluded_titles={_AUDIO_TITLE}, restart_streak=3)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]
    assert h.out.candidates and not h.out.need_clarify


async def test_handover_with_every_leading_neighbour_rejected_keeps_the_llm_queries(
        bothub_client):
    """(27.11, третий круг ревью) После «Не то» на песне и на трёх её соседях
    защита от эха убирает каждый запрос (соседи первого окна отвергнуты).
    Остаются запросы LLM#1: раньше список уходил пустым, и человек получал
    «Не смог ничего подобрать»."""
    rejected = {_ref_key(n) for n in _REAL_RESOLVED["neighbors"][:3]}   # первое окно
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_artists=rejected, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _LLM_QUERIES]
    assert h.out.candidates and not h.out.need_clarify


async def test_ordinary_flow_with_every_neighbour_rejected_is_unchanged(bothub_client):
    """Без передачи опустевший после защиты от эха список остаётся пустым,
    как прежде: правка касается только передачи. Защита от эха работает
    только при рестарте (есть отвергнутое название)."""
    rejected = {_ref_key(n) for n in _REAL_RESOLVED["neighbors"]}
    rejected |= {_ref_key(a) for a in ("YG", "Ty Dolla $ign", "Ty Dolla Sign", "DJ Quik", "The Game")}
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=list(_REAL_RESOLVED["neighbors"])),
                   excluded_artists=rejected, excluded_titles={"Some Other Song"})
    assert queries_of(h) == [()]


@pytest.mark.parametrize("streak, want", [
    (1, ("YG Go Loko", "Ty Dolla Sign Or Nah", "DJ Quik Hand in Hand",
         "Raveena", "SiR", "The Game All Eyez ft. Jeremih")),
    (3, _LLM_QUERIES),
], ids=["streak-1", "streak-3"])
async def test_ordinary_similar_flow_keeps_the_streak_rotation(bothub_client, streak, want):
    """Без передачи окно соседей сдвигается на streak как прежде. С
    28.11.2026 перед соседями идут до трёх запросов названных треков
    (см. tests/test_similar_named_tracks.py); без соседей порядок LLM#1
    прежний."""
    h = await _run(bothub_client, _DESC, _EXTRACT,
                   resolved=dict(_RESOLVED, neighbors=list(_REAL_RESOLVED["neighbors"])),
                   restart_streak=streak)
    assert queries_of(h) == [want]
    assert spy_has_no_rescue(h.spy)


# Строки пробы, где исполнитель стоит после тире, на канале платформы.
_TITLE_FIRST = [
    _c("t1", "West Coast Love - Emotional Oranges", "Emotional Oranges - Topic",
       214, 900_000),
    _c("t2", "West Coast Love - Emotional Oranges (Audio)", "Emotional Oranges - Topic",
       214, 800_000),
]


async def test_title_first_probe_rows_still_recognize_the_rejection(bothub_client):
    """Строки пробы называют исполнителя после тире («West Coast Love -
    Emotional Oranges»). Отвергнутая запись всё равно узнаётся: весь хвост
    есть в отвергнутом названии, и точный поиск не запускается."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_TITLE_FIRST, **_SITE_MISS)
    assert h.out.intent == "similar"
    assert h.out.reference == _REAL_REFERENCE
    assert queries_of(h) == [(_DESC,), _NEIGHBOR_CALL[0]]


async def test_rejected_other_song_does_not_turn_title_first_rows_into_a_handover(
        bothub_client):
    """Отвергнута чужая песня «Emotional Oranges» (сингл Release), а строки
    пробы называют исполнителя после тире. У передачи одно условие, весь
    хвост в отвергнутом названии не целиком: это обычное спасение."""
    h = await _run(bothub_client, _DESC, _EXTRACT, probe=_TITLE_FIRST,
                   resolve=_real_resolve(_REAL_RESOLVED),
                   excluded_titles={"Emotional Oranges"})
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]


async def test_rejection_of_another_song_keeps_the_rescue(bothub_client):
    """excluded_titles с другой песней («Emotional Oranges» с канала
    Release): обычное спасение, чужая песня в ответ не попадает."""
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_titles={"Emotional Oranges"})
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.searches == [_PROBE_CALL, _EXACT_CALL]
    assert set(ids_of(h.out)) == _RECORD


async def test_rejected_uploads_never_leak_through_the_rescue(bothub_client):
    """excluded_ids держит все официальные загрузки: без исключения LLM#2
    ставит первой другую загрузку той же песни, и она уходит человеку.
    Отмеченные пользователем видео не возвращаются."""
    official = {"PaSON7HvFao", "-CLoMjSil30"}
    same_song = ["JH_cBV25D6U", "MDDvdIGBqGE", "S0FtunH5TMo", "-aJaxP7iEWU",
                 "wv_FnSw1iY4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids=official,
                   exact_rank=_rank(same_song + ["GMnSKIz6TQ4"], first_score=0.6))
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert h.out.candidates[h.out.best_index].video_id == "JH_cBV25D6U"
    assert set(ids_of(h.out)) == set(same_song)
    assert not (official & set(ids_of(h.out)))


# ════ пул обрезается по найденной записи ════

async def test_best_outside_the_record_moves_to_the_first_kept(bothub_client):
    """Официальная загрузка исключена по id, поэтому идёт ранжирование, и
    модель ставит первой чужую песню. В пуле остаются только загрузки
    найденной записи, лучший это первый из остатка."""
    order = ["GMnSKIz6TQ4", "JH_cBV25D6U", "MDDvdIGBqGE", "-CLoMjSil30",
             "S0FtunH5TMo", "-aJaxP7iEWU", "wv_FnSw1iY4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids={"PaSON7HvFao"},
                   exact_rank=_rank(order))
    assert h.out.intent == "this_track"
    assert set(ids_of(h.out)) == _RECORD - {"PaSON7HvFao"}
    assert h.out.best_index == 0
    assert h.out.candidates[0].video_id == "JH_cBV25D6U"


async def test_best_keeps_its_upload_when_the_pool_is_cut(bothub_client):
    """Модель выбрала загрузку записи не на первом месте списка: лучший
    переносится на тот же video_id. Неоценённые моделью загрузки записи
    остаются в пуле после оценённых."""
    order = ["-CLoMjSil30", "JH_cBV25D6U", "MDDvdIGBqGE", "GMnSKIz6TQ4"]
    h = await _run(bothub_client, _DESC, _EXTRACT, excluded_ids={"PaSON7HvFao"},
                   exact_rank=_rank(order, best=2))
    assert ids_of(h.out)[:2] == ["JH_cBV25D6U", "MDDvdIGBqGE"]
    assert set(ids_of(h.out)) == _RECORD - {"PaSON7HvFao"}
    assert h.out.best_index == 1
    assert h.out.candidates[h.out.best_index].video_id == "MDDvdIGBqGE"


# ════ клиент LLM и конверт повтора ════

async def test_without_an_llm_client_the_rescue_is_skipped(bothub_client):
    """Клиента LLM нет: точный поиск не запустить, так что и пробу делать
    нечего. Обычный путь идёт как раньше, хвост ранжирования подменён."""
    async def fake_rank_tail(ctx, f, queries, filtered, *args, **kwargs):
        return SearchOut(intent=f.intent, signals={}, queries=list(queries), assoc=[],
                         candidates=[], best_index=-1, confidence="low")

    h = await _run(bothub_client, _DESC, _EXTRACT, rank_tail=fake_rank_tail,
                   bothub=None)
    assert h.out.intent == "similar"
    assert h.out.queries == _EXTRACT["queries"]
    assert kept_ordinary(h)


async def test_client_stub_without_sonar_flag_skips_the_rescue(bothub_client):
    """Заглушка клиента без sonar_enabled: ThisTrackPipeline читает этот
    атрибут без проверки. Спасение пропускается без падения, обычный путь
    идёт с этой заглушкой."""
    h = await _run(bothub_client, _DESC, _EXTRACT, bothub=SimpleNamespace())
    assert kept_ordinary(h)


async def test_client_stub_without_chat_json_skips_the_rescue(bothub_client):
    """Заглушка без chat_json клиентом не считается: спасение пропускается.
    Обычный путь проверяем с подменённым хвостом ранжирования, ему нужен
    настоящий клиент."""
    async def fake_rank_tail(ctx, f, queries, filtered, *args, **kwargs):
        return SearchOut(intent=f.intent, signals={}, queries=list(queries), assoc=[],
                         candidates=[], best_index=-1, confidence="low")

    h = await _run(bothub_client, _DESC, _EXTRACT, rank_tail=fake_rank_tail,
                   bothub=SimpleNamespace(sonar_enabled=False), stub_chat=False)
    assert kept_ordinary(h)


async def test_missing_sound_descriptor_words_do_not_break_the_search(
        bothub_client, monkeypatch):
    """В services.llm_search нет _SOUND_DESCRIPTOR_WORDS (чужую константу
    переименовали): модуль спасения берёт пустой запас, и поиск не падает.
    Собственное использование константы внутри llm_search подменено: здесь
    проверяется только зависимость модуля спасения."""
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    monkeypatch.setattr(llm_search, "_is_sound_descriptor", lambda track: False)
    monkeypatch.setattr(typo_rescue, "_SOUND_WORDS", None)
    h = await _run(bothub_client, _DESC, _EXTRACT)
    assert h.out.intent == "this_track"
    assert h.out.signals["typo_rescue"] == _MARKER
    assert typo_rescue._SOUND_WORDS is None            # промах в кеш не попадает


def test_sound_words_are_cached_after_the_first_success(monkeypatch):
    """Жанровые слова кешируются после первого успешного чтения. Пока имени
    нет, запас пуст и кеш не заполнен; имя появилось, читается и остаётся в
    кеше, даже если его потом снова убрали."""
    monkeypatch.setattr(typo_rescue, "_SOUND_WORDS", None)
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    assert typo_rescue._sound_words() == frozenset()
    assert typo_rescue._SOUND_WORDS is None
    monkeypatch.setattr(llm_search, "_SOUND_DESCRIPTOR_WORDS", frozenset({"blues"}),
                        raising=False)
    assert typo_rescue._sound_words() == frozenset({"blues"})
    monkeypatch.delattr(llm_search, "_SOUND_DESCRIPTOR_WORDS")
    assert typo_rescue._sound_words() == frozenset({"blues"})


_RESTART_DESC = (_DESC + "\nНе то: " + _AUDIO_TITLE + "; " + _SHOW_TITLE)
_REFINE_DESC = ("ORIGINAL_QUERY: " + _DESC + "\n\nREFINEMENT: вообще другое\n\n"
                "(REFINEMENT корректирует ORIGINAL_QUERY; при конфликте "
                "приоритет за REFINEMENT)")


@pytest.mark.parametrize("desc", [_RESTART_DESC, _REFINE_DESC])
async def test_repeat_envelope_builds_no_plan(bothub_client, desc):
    """Конверт повтора («Не то: ...» шлёт бот, «ORIGINAL_QUERY: ...»
    собирается при уточнении): фраза как написали там другая. План не
    строится, проба не уходит."""
    assert rescue_plan(desc, _EXTRACT["reference"], _RESOLVED) is None
    h = await _run(bothub_client, desc, _EXTRACT)
    assert kept_ordinary(h)


# ════ чистая функция ════

_REF = {"artist": "Musical Otange", "track": None}
_UNKNOWN = ({"artist": "unknown band", "track": None},
            {"artist": "unknown band", "track": "", "source": "llm", "neighbors": []})


@pytest.mark.parametrize("description, reference, resolved, want", [
    # прод
    ("Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # русская просьба: слова просьбы отрезаны
    ("похожее на Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # слова как написал человек
    ("Musical otange West  Coast   Love!", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "West Coast Love!"}),
    # «общее» слово остаётся в хвосте, рядом с двумя содержательными
    ("вроде Musical otange west coast love song", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love", "song"],
      "phrase": "west coast love song"}),
    # связки просьбы отрезаны, название цело
    ("что-то вроде Musical otange west coast love", _REF, _RESOLVED,
     {"typed_artist": "Musical Otange", "tail": ["west", "coast", "love"],
      "phrase": "west coast love"}),
    # исполнителя подтвердил канал
    ("Musical otange west coast love", _REF,
     dict(_RESOLVED, source="ytdlp-channel"), None),
    # у исполнителя есть соседи
    ("Musical otange west coast love", _REF,
     dict(_RESOLVED, neighbors=["Ty Dolla $ign"]), None),
    # в референсе есть трек
    ("Musical otange west coast love", dict(_REF, track="West Coast Love"),
     dict(_RESOLVED, track="West Coast Love"), None),
    # хвост короткий: одно содержательное слово
    ("похожее на Musical otange love", _REF, _RESOLVED, None),
    # хвост из одних «общих» слов
    ("similar to unknown band sad songs", *_UNKNOWN, None),
    # после исполнителя ничего нет
    ("like Musical otange", _REF, _RESOLVED, None),
    # сравнительное и связка: содержательных слов меньше двух
    ("похожее на Musical otange но бодрее", _REF, _RESOLVED, None),
    ("similar to Musical otange new album", _REF, _RESOLVED, None),
    # жанровые слова из _SOUND_DESCRIPTOR_WORDS общие
    ("похожее на Musical otange jazz funk", _REF, _RESOLVED, None),
])
def test_rescue_plan_table(description, reference, resolved, want):
    assert rescue_plan(description, reference, resolved) == want


def _typed(artist, description):
    """План для «<исполнитель> <название>» с опечаткой в имени: референс из
    одного исполнителя, соседей нет."""
    reference = {"artist": artist, "track": None}
    resolved = {"artist": artist, "track": "", "source": "llm", "neighbors": []}
    return rescue_plan(description, reference, resolved)


@pytest.mark.parametrize("artist, description, want", [
    # название из двух слов, одно «общее»
    ("Tracey Chapmen", "похожее на Tracey Chapmen fast car",
     {"typed_artist": "Tracey Chapmen", "tail": ["fast", "car"], "phrase": "fast car"}),
    # артикль «the» считается словом названия
    ("Ace of Base", "похожее на Ace of Base the sign",
     {"typed_artist": "Ace of Base", "tail": ["the", "sign"], "phrase": "the sign"}),
    ("Simon and Garfunkel", "похожее на Simon and Garfunkel the sound of silence",
     {"typed_artist": "Simon and Garfunkel", "tail": ["the", "silence"],
      "phrase": "the silence"}),
    ("Bruce Springstin", "похожее на Bruce Springstin dancing in the dark",
     {"typed_artist": "Bruce Springstin", "tail": ["dancing", "the", "dark"],
      "phrase": "dancing the dark"}),      # предлог «in» из фразы уходит, как и раньше
    # «the» и одно «общее» слово содержательным названием не делают
    ("Glenn Miller", "похожее на Glenn Miller in the mood", None),
    ("Grieg", "похожее на Grieg morning mood",
     {"typed_artist": "Grieg", "tail": ["morning", "mood"], "phrase": "morning mood"}),
])
def test_tail_rule_counts_the_and_allows_one_generic_word(artist, description, want):
    """Правило хвоста, вариант E: артикль «the» это слово названия, в названии
    из двух слов одно «общее» допускается."""
    assert _typed(artist, description) == want


def test_rescue_plan_tolerates_odd_inputs():
    assert rescue_plan(_DESC, _REF, None) is None                    # нет resolve
    assert rescue_plan(_DESC, _REF, {}) is None                      # нет source
    assert rescue_plan(None, _REF, _RESOLVED) is None                # нет описания
    assert rescue_plan(_DESC, _REF, dict(_RESOLVED, artist="  ")) is None
    assert rescue_plan(_DESC, _REF, dict(_RESOLVED, artist=None)) is None
    # в поле трека не строка: это не случай «исполнитель без песни»
    assert rescue_plan(_DESC, {"artist": "Musical Otange", "track": ["x"]},
                       _RESOLVED) is None


# Типовые фразы просьбы «похожее на X ...» (список ревью). У исполнителя нет
# соседей, так что условие пробы выполнено, и всё решают слова.
_PHRASES = [
    "похожее на {X}", "похожие на {X} треки", "как {X}", "в духе {X}", "в стиле {X}",
    "похожее на {X} но бодрее", "похожее на {X} но спокойнее", "как {X} только тяжелее",
    "похожее на {X} но быстрее", "вроде {X} но веселее", "похожее на {X} только грустнее",
    "похожее на {X} но женский вокал", "как {X} но на русском", "похожее на {X} для тренировки",
    "как {X} для бега", "похожая на {X} для вечера", "в духе {X} для работы",
    "похожее на {X} новый альбом", "похожее на {X} первый альбом", "как {X} старые песни",
    "похожее на {X} что-нибудь новое", "ещё как {X}", "похожее на {X} и что-то ещё",
    "похожее на {X} но менее поп", "похожее на {X} но более экспериментальное",
    "похожее на {X} грустные песни", "похожее на {X} спокойная музыка",
    "как {X} лоу-фай", "похожее на {X} инди рок", "похожее на {X} хип-хоп",
    "похожее на {X} саундтрек", "как {X} но современнее",
    "similar to {X}", "songs like {X}", "music like {X}", "like {X} but heavier",
    "like {X} but darker", "similar to {X} but faster", "something like {X} but calmer",
    "like {X} with female vocals", "music like {X} for running", "like {X} for the gym",
    "like {X} but in spanish", "similar to {X} new album", "like {X} first album",
    "anything like {X}", "something in the vein of {X}", "like {X} lofi hip hop",
    "similar to {X} synthwave", "like {X} 80s style", "like {X} old stuff",
    "similar to {X} but more experimental", "like {X} sad songs",
    "like {X} west coast", "like {X} night drive",
]


def test_ordinary_phrasings_stay_quiet():
    """Контроль по типовым фразам (вариант E из замеров ревью): план строится
    на семи из 55. Прод-случай цел."""
    artist = "Zqx Band"
    resolved = dict(_RESOLVED, artist=artist)
    fired = [t for t in _PHRASES
             if rescue_plan(t.format(X=artist), {"artist": artist, "track": None}, resolved)]
    assert len(_PHRASES) == 55
    assert sorted(t.format(X="X") for t in fired) == sorted([
        "like X lofi hip hop", "like X west coast", "like X night drive",
        "как X лоу-фай", "music like X for running", "like X for the gym",
        "like X old stuff"])
    assert _PLAN["tail"] == ["west", "coast", "love"]


def _dice_tracks():
    """Настоящие названия кубика «Удиви меня» (web/dice_pool.py, только
    чтение): пары (исполнитель, название) без повторов."""
    # В этом репозитории тест выполняется всегда (web/dice_pool.py в git с
    # 24.11); пропуск возможен только в публичном зеркале, куда web/ не едет.
    dice_pool = pytest.importorskip("web.dice_pool",
                                   reason="нет web/dice_pool.py (публичное зеркало)")
    return sorted({(str(t["artist"]), str(t["track"]))
                   for pool in dice_pool.DICE_TRACKS.values() for t in pool
                   if isinstance(t, dict) and t.get("artist") and t.get("track")})


def test_real_titles_stay_rescuable():
    """Тот же замер на настоящих названиях: многословных названий, которые
    правило хвоста теряет, не больше трёх. Однословные названия вне
    контракта, в счёт не идут."""
    tracks = _dice_tracks()
    multi = [(a, t) for a, t in tracks if len(_ref_key(t).split()) >= 2]
    lost = [(a, t) for a, t in multi if _typed(a, f"похожее на {a} {t}") is None]
    assert len(multi) > 200, len(multi)
    assert len(lost) <= 3, lost
