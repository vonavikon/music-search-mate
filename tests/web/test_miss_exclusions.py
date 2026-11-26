"""«Не то»-цепочка по артисту/названию (этап 2а плана
docs/web-pipeline-upgrade-plan.md): кнопка «Не то» шлёт в поиск не только
video_id, но и артиста/название отвергнутой карточки плюс счётчик подряд
идущих «Не то» (лестница «двойное Не то -> вопрос» у движка).

Уровни проверки:
1. юнит-парсеры web/pipeline.py: _parse_excluded (сплит по '|', пустые,
   дубли, лимиты 6 элементов / 120 символов), _parse_restart_streak
   (мусор -> 0, кламп 0..5) и ЭКВИВАЛЕНТНОСТЬ локальной копии _ref_key
   движковому оригиналу (движок сверяет артистов в этом виде,
   services/pipelines/legacy.py — сырые строки молча не сматчатся);
2. прокид в движок через оба эндпоинта: мок search_candidates фиксирует
   excluded_artists (множество _ref_key-ключей, суффикс ' - Topic' снят,
   как у бота в handler.py), excluded_titles (сырые названия, множеством),
   restart_streak;
3. лимиты на живом запросе: 7-й элемент режется, 121-й символ режется,
   streak клампится; мусорные значения НЕ дают 400 — тихо игнорируются;
   miss-параметры минуют кеш точных повторов (живой поиск, как context);
4. фронт app.js (строчные проверки, паттерн test_front_layout.py):
   miss-ветка копит артиста/название, шлёт их через '|', streak
   сбрасывается на «То» и на новом поиске;
5. фронт app.js, кнопка «Найти похожее» и палочка дока (эталон —
   «Похожее» бота, handler.py kind == "sim", формат бота «track - artist»):
   с 26.11.2026 (заявка владельца) база запроса — трек той карточки, на
   которой стоит кнопка, а не референс последней волны: после лайка
   «похожее» ищется уже по новому треку; state.lastQuery базой не бывает
   (иначе повторный клик даёт «похожее на похожее»). exclude — сам трек,
   вся накопленная miss-цепочка и показанные за сеанс треки (не больше 20);
   рядом с запросом едут sim_ref_artist/sim_ref_track.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
import web.pipeline as web_pipeline
from services.llm_search import Candidate, SearchOut, _ref_key as engine_ref_key
from services.metadata import MetadataService

VID = "aaaaaaaaaa1"  # 11 символов [A-Za-z0-9_-], как валидный exclude

_APP_JS = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"
_INDEX_HTML = Path(__file__).resolve().parents[2] / "web" / "static" / "index.html"


def _out(**kw):
    base = dict(intent="this_track", signals={}, queries=["q"], assoc=[],
                candidates=[], best_index=-1, confidence="high")
    base.update(kw)
    return SearchOut(**base)


def _ok_out():
    return _out(candidates=[Candidate(VID, "Artist - Track", "Artist - Topic",
                                      200, 1000, 0.9, source="youtube")],
                best_index=0)


@pytest.fixture
def engine(monkeypatch):
    """Подмена search_candidates с ПОЛНОЙ сигнатурой движка: фиксирует
    проброс excluded_artists/excluded_titles/restart_streak (kwargs,
    которых нет у старых моков, сюда доходят только заполненными)."""
    state = {"out": _out(), "calls": []}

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
    """Каскад карточки без сети (как test_api.py)."""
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


# ---------- 1. юнит: нормализация и парсеры ----------

_NAMES = [
    "Procol Harum", "AC/DC", "P!nk", "Simon & Garfunkel", "Кино",
    "Алёна Апина", "Йоко Оно", "Oasis - Topic", "  Мумий Тролль  ",
    "N.W.A", "Panic! At the Disco", "Béla Fleck", "twenty one pilots",
    "Die Ärzte", "Ry Cooder", "Ёлка", "", "!!!", "&",
]


def test_ref_key_copy_equals_engine():
    """Локальная копия _ref_key в web/pipeline.py даёт ровно те же ключи,
    что движковый оригинал: движок сверяет excluded_artists именно в этом
    виде, расхождение копии = молча неработающее исключение."""
    for name in _NAMES:
        assert web_pipeline._ref_key(name) == engine_ref_key(name), name


def test_ref_key_expected_forms():
    """Ожидаемые формы нормализации: пунктуация в пробел, & -> and,
    ё -> е, casefold, пробелы схлопнуты (фиксация контракта копии)."""
    assert web_pipeline._ref_key("AC/DC") == "ac dc"
    assert web_pipeline._ref_key("Simon & Garfunkel") == "simon and garfunkel"
    assert web_pipeline._ref_key("Алёна Апина") == "алена апина"
    assert web_pipeline._ref_key("  Мумий   Тролль ") == "мумий тролль"
    assert web_pipeline._ref_key("Panic! At the Disco") == "panic at the disco"


def test_parse_excluded_split_dedup_drop_empty():
    """Сплит по '|', strip, пустые выброшены, точные дубли сняты (дедуп
    по ключу делает движок: _ref_key для артистов, _title_keys для
    названий); запятые в именах — легальная часть элемента (потому и
    '|', а не ',')."""
    assert web_pipeline._parse_excluded(" Queen | Кино ||  Queen |X") == \
        ["Queen", "Кино", "X"]
    assert web_pipeline._parse_excluded("A, The|B") == ["A, The", "B"]
    assert web_pipeline._parse_excluded("") is None
    assert web_pipeline._parse_excluded("   ||||  ") is None
    assert web_pipeline._parse_excluded(None) is None


def test_parse_excluded_limits():
    """Максимум 6 элементов (хвост режем), каждый обрезан до 120
    символов: мусор режется тихо, без ошибок."""
    seven = "|".join(f"Artist{i}" for i in range(1, 8))
    assert web_pipeline._parse_excluded(seven) == \
        [f"Artist{i}" for i in range(1, 7)]
    assert web_pipeline._parse_excluded("A" * 121) == ["A" * 120]
    long_and_short = "B" * 130 + "|окей"
    assert web_pipeline._parse_excluded(long_and_short) == ["B" * 120, "окей"]


def test_parse_restart_streak():
    """streak: число 0..5, мусор и пустая строка тихо дают 0, сверху
    кламп (9 -> 5), снизу неотрицательный (-2 -> 0)."""
    p = web_pipeline._parse_restart_streak
    assert p("0") == 0 and p(0) == 0
    assert p("2") == 2 and p(2) == 2
    assert p("5") == 5
    assert p("9") == 5
    assert p("-2") == 0
    assert p("abc") == 0 and p("") == 0 and p(None) == 0 and p("2.5") == 0


# ---------- 2. прокид в движок: /api/search ----------

def test_search_passes_artists_titles_streak(client, engine, card_meta):
    """Фронт «Не то»-цепочки: артисты приходят множеством _ref_key-ключей
    (суффикс ' - Topic' снят, как у бота в handler.py), названия — сырыми
    (движок сам строит каналонезависимые _title_keys), streak доезжает
    целым. Рядом живут прежние exclude (video_id) и context."""
    engine["out"] = _out()
    r = client.get("/api/search", params={
        "q": "песня из рекламы", "context": "Procol Harum",
        "exclude": VID,
        "excluded_artist": "Procol Harum - Topic|Кино",
        "excluded_title": "A Whiter Shade of Pale (2007 Remaster)",
        "restart_streak": "2",
    })
    assert r.status_code == 200
    call = engine["calls"][0]
    assert call["excluded_artists"] == {"procol harum", "кино"}
    assert call["excluded_titles"] == {"A Whiter Shade of Pale (2007 Remaster)"}
    assert call["restart_streak"] == 2
    assert call["excluded_ids"] == {VID}


def test_search_no_exclusions_keeps_engine_defaults(client, engine, card_meta):
    """Чистый первый поиск не трогает новые поля движка: мок видит дефолты
    (None/None/0) — ровно прежнее поведение, совместимость вызова."""
    engine["out"] = _out()
    assert client.get("/api/search", params={"q": "test"}).status_code == 200
    call = engine["calls"][0]
    assert call["excluded_artists"] is None
    assert call["excluded_titles"] is None
    assert call["restart_streak"] == 0


def test_search_garbage_params_quietly_ignored(client, engine, card_meta):
    """Мусор в новых параметрах НЕ даёт 400 (в отличие от кривых video_id
    в exclude): пустые элементы выброшены, имя из чистой пунктуации после
    нормализации исчезает, кривой streak даёт 0. Поиск работает."""
    engine["out"] = _out()
    r = client.get("/api/search", params={
        "q": "test", "excluded_artist": " ||| !!! ",
        "excluded_title": "||", "restart_streak": "двойное",
    })
    assert r.status_code == 200
    call = engine["calls"][0]
    assert call["excluded_artists"] is None  # "!!!" -> пустой _ref_key
    assert call["excluded_titles"] is None
    assert call["restart_streak"] == 0


def test_search_punctuation_artist_still_normalized(client, engine, card_meta):
    """Артист с пунктуацией ('AC/DC', 'Simon & Garfunkel') доезжает ключом
    в той форме, в которой движок режет пул legacy-фильтром."""
    engine["out"] = _out()
    r = client.get("/api/search", params={
        "q": "test", "excluded_artist": "AC/DC|Simon & Garfunkel",
    })
    assert r.status_code == 200
    assert engine["calls"][0]["excluded_artists"] == {"ac dc", "simon and garfunkel"}


# ---------- 3. лимиты и кеш на живом запросе ----------

def test_search_limits_truncate(client, engine, card_meta):
    """7-й артист/название режутся (максимум 6), 121-й символ элемента
    режется (максимум 120), streak клампится к 5. Всё тихо, 200."""
    engine["out"] = _out()
    artists = "|".join([f"Artist{i}" for i in range(1, 7)] + ["Artist7"])
    titles = "|".join(["T" * 121] + [f"Title{i}" for i in range(1, 7)])
    r = client.get("/api/search", params={
        "q": "test", "excluded_artist": artists, "excluded_title": titles,
        "restart_streak": "9",
    })
    assert r.status_code == 200
    call = engine["calls"][0]
    assert call["excluded_artists"] == {f"artist{i}" for i in range(1, 7)}
    assert "artist7" not in call["excluded_artists"]
    assert call["excluded_titles"] == {"T" * 120} | {f"Title{i}" for i in range(1, 6)}
    assert all(len(t) <= 120 for t in call["excluded_titles"])
    assert call["restart_streak"] == 5


def test_search_stream_passes_miss_params(monkeypatch, engine, card_meta):
    """SSE-эндпоинт /api/search/stream прокидывает те же параметры (им
    пользуется живой фронт: EventSource); результат доезжает кадром
    result, мок движка видит ключи артистов и streak."""
    engine["out"] = _ok_out()
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("BOTHUB_API_KEY", "")
    monkeypatch.setenv("LASTFM_API_KEY", "")
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SESSION_RATE_LIMIT_PER_HOUR", "100000")
    monkeypatch.setenv("WEB_SUBNET_RATE_LIMIT_PER_HOUR", "100000")
    with TestClient(web_app.create_app()) as c:
        text = c.get("/api/search/stream", params={
            "q": "песня", "exclude": VID,
            "excluded_artist": "Procol Harum", "excluded_title": "Whiter Shade",
            "restart_streak": "3",
        }).text
    assert '"type": "result"' in text
    call = engine["calls"][0]
    assert call["excluded_artists"] == {"procol harum"}
    assert call["excluded_titles"] == {"Whiter Shade"}
    assert call["restart_streak"] == 3
    assert call["excluded_ids"] == {VID}


def test_miss_params_bypass_repeat_cache(client, engine, card_meta):
    """Кеш точных повторов кешит только чистые первые поиски: те же q с
    excluded_artist/excluded_title/restart_streak идут живым поиском
    (как context/exclude), движок зовётся каждый раз."""
    engine["out"] = _ok_out()
    assert client.get("/api/search", params={"q": "cache probe"}).status_code == 200
    assert len(engine["calls"]) == 1
    r = client.get("/api/search", params={"q": "cache probe",
                                          "excluded_artist": "Artist"})
    assert r.status_code == 200 and len(engine["calls"]) == 2
    r = client.get("/api/search", params={"q": "cache probe",
                                          "excluded_title": "Track"})
    assert r.status_code == 200 and len(engine["calls"]) == 3
    r = client.get("/api/search", params={"q": "cache probe",
                                          "restart_streak": "1"})
    assert r.status_code == 200 and len(engine["calls"]) == 4
    assert engine["calls"][1]["excluded_artists"] == {"artist"}
    assert engine["calls"][2]["excluded_titles"] == {"Track"}
    assert engine["calls"][3]["restart_streak"] == 1


# ---------- 4. фронт app.js: строчные проверки miss-цепочки ----------

def _src() -> str:
    return _APP_JS.read_text(encoding="utf-8")


def _segment(src: str, start: str, end: str) -> str:
    s = src.index(start)
    return src[s:src.index(end, s)]


def test_state_holds_miss_chain_fields():
    """state хранит накопительные списки отвергнутых артистов/названий и
    счётчик подряд идущих «Не то» (стартуют пустыми)."""
    seg = _segment(_src(), "const state = {", "let lang = detectLang()")
    assert "rejectedArtists: []," in seg
    assert "rejectedTitles: []," in seg
    assert "missStreak: 0," in seg


def test_miss_branch_accumulates_and_sends():
    """Ветка «Не то»: артист/название карточки копятся в state, streak
    растёт, новый поиск несёт excludedArtist/excludedTitle/restartStreak
    рядом с прежними context/exclude."""
    seg = _segment(_src(), "missBtn.addEventListener('click'",
                    "hitFlank = makeFlank(hitBtn")
    assert "state.rejectedArtists.includes(tr.artist)" in seg
    assert "state.rejectedArtists.push(tr.artist)" in seg
    assert "state.rejectedTitles.includes(tr.title)" in seg
    assert "state.rejectedTitles.push(tr.title)" in seg
    assert "state.missStreak += 1" in seg
    assert "excludedArtist: state.rejectedArtists.slice()" in seg
    assert "excludedTitle: state.rejectedTitles.slice()" in seg
    assert "restartStreak: state.missStreak" in seg


def test_build_api_url_pipe_delimited_params():
    """buildApiUrl: новые параметры едят массивы и клеят через '|'
    (запятые в именах не ломаются), streak — числом; только непустые."""
    seg = _segment(_src(), "const buildApiUrl", "const requestSearch")
    assert "p.set('excluded_artist', opts.excludedArtist.join('|'))" in seg
    assert "p.set('excluded_title', opts.excludedTitle.join('|'))" in seg
    assert "p.set('restart_streak', String(opts.restartStreak))" in seg
    assert "if (opts.restartStreak)" in seg


def test_hit_and_new_search_reset_miss_streak():
    """«То» сбрасывает streak (цепочка прервана); все точки нового поиска
    (idle, пик без id, deep-link, ручной ввод, история) чистят streak и
    оба накопительных списка — как state.rejected."""
    src = _src()
    hit = _segment(src, "hitBtn.addEventListener('click'",
                   "const verdictsDone")
    assert "state.missStreak = 0" in hit
    assert src.count("state.missStreak = 0;") >= 5
    assert src.count("state.rejectedArtists = [];") >= 5
    assert src.count("state.rejectedTitles = [];") >= 5
    for marker in ("const resetToIdle", "const deepLinkResolve",
                   "const resetSession"):
        seg = _segment(src, marker, "};")
        assert "state.missStreak = 0;" in seg, marker


def test_no_new_user_facing_strings():
    """Юзерских строк нет: новые идентификаторы — только технические имена
    параметров, в T-словари ничего не добавлено (тексты не менялись)."""
    src = _src()
    for key in ("excluded_artist", "excluded_title", "restart_streak",
                "excludedArtist", "excludedTitle", "restartStreak"):
        assert src.count(key) >= 1, key
    ru = _segment(src, "ru: {", "en: {")
    en = _segment(src, "en: {", "const LANG_KEY")
    for seg in (ru, en):
        assert "excluded" not in seg and "restart" not in seg


# ---------- 5. фронт app.js: кнопка «Найти похожее» ----------

def _sim_seg(src: str) -> str:
    return _segment(src, "similarTextBtn.addEventListener('click'", "const setLang")


def test_similar_state_holds_and_resets_last_ref():
    """state хранит lastRef (референс последней волны) рядом с miss-полями
    и чистит его во всех точках нового поиска — как rejected/streak."""
    src = _src()
    seg = _segment(src, "const state = {", "let lang = detectLang()")
    assert "lastRef: null," in seg
    assert src.count("state.lastRef = null;") >= 5
    for marker in ("const resetToIdle", "const deepLinkResolve",
                   "const resetSession"):
        seg = _segment(src, marker, "};")
        assert "state.lastRef = null;" in seg, marker


def test_ok_response_stores_reference():
    """ok-ветка применяет ответ как обычно и сохраняет data.reference в
    state.lastRef (обновляет или чистит: поля может не быть). Мгновенный
    ответ из пула (sim_pool: true) — тот же ok-путь, отдельных веток во
    фронте нет (sim_pool в app.js не упоминается)."""
    src = _src()
    seg = _segment(src, "const applyResponseCore = async", "const applyResponse = async")
    assert "const ref = data.reference;" in seg
    assert "state.lastRef = (ref && typeof ref === 'object') ? ref : null;" in seg
    assert "sim_pool" not in src


def test_similar_button_base_is_the_card_track_not_last_query():
    """26.11.2026, заявка владельца: после лайка «найти похожее» ищет похожее
    на ЭТУ карточку, а не снова на референс прошлой волны (раньше кнопка
    брала референс прошлого поиска, и волна ходила по кругу). База в
    формате бота «track - artist»; state.lastQuery как база не используется:
    повторный клик не даёт «похожее на похожее»."""
    src = _src()
    seg = _sim_seg(src)
    assert "state.lastQuery" not in seg
    assert "state.lastRef" not in seg
    # в тексте запроса название без повтора исполнителя, если он есть в самом названии
    assert "const base = tr.artist ? stripArtistPrefix(tr.artist, tr.title) + ' - ' + tr.artist : tr.title;" in seg
    assert "doSearch(T.similarPrefix + base, similarOptions(tr));" in seg
    bar = _segment(src, "const renderNewSearchBar", "const applyResponseCore")
    assert "state.lastQuery" not in bar


def test_similar_options_exclude_shown_tracks():
    """exclude «похожего» (кнопка и палочка): сам трек, каждый трек, показанный
    карточкой за сеанс, и вся miss-цепочка, без дубля и не больше 20 (потолок
    сервера, MAX_EXCLUDE_IDS). Порядок важен (ревью 26.11): при длинной цепочке
    «Не то» показанные не должны выпасть из первых двадцати, иначе «похожее»
    вернётся к уже показанному. Показанное копится в ok-ветке ответа и чистится
    вместе с miss-цепочкой."""
    src = _src()
    opts = _segment(src, "const similarOptions = ", "const buildApiUrl")
    assert "push(tr.videoId);" in opts
    assert opts.index("state.shown.forEach(push);") < opts.index("state.rejected.slice().reverse().forEach(push);")
    assert "exclude: exclude.slice(0, MAX_EXCLUDE)" in opts
    assert "const MAX_EXCLUDE = 20;" in _segment(src, "const SHOWN_MAX", "const similarOptions")
    assert "opts.simRefArtist = tr.artist;" in opts and "opts.simRefTrack = tr.title;" in opts
    seg = _sim_seg(src)
    assert "doSearch(T.similarPrefix + base, similarOptions(tr));" in seg
    wand = _segment(src, "if (btnSimilar) btnSimilar.addEventListener('click'", "if (dockEls.btnDl)")
    assert "doSearch(T.similarPrefix + base, similarOptions(" in wand
    core = _segment(src, "const applyResponseCore = async", "const applyResponse = async")
    assert "state.shown = [tr.videoId].concat(" in core
    for marker in ("const resetToIdle", "const resetSession"):
        assert "state.shown = [];" in _segment(src, marker, "};"), marker


def test_similar_button_sends_reference_params():
    """Вместе с запросом едут sim_ref_artist (сервер по нему находит
    мгновенный пул того же референса) и sim_ref_track (когда есть);
    buildApiUrl клеит оба в query-параметры."""
    src = _src()
    url = _segment(src, "const buildApiUrl", "const requestSearch")
    assert "if (opts.simRefArtist) p.set('sim_ref_artist', opts.simRefArtist);" in url
    assert "if (opts.simRefTrack) p.set('sim_ref_track', opts.simRefTrack);" in url


def test_index_html_bumps_app_js_version():
    """index.html подключает app.js с новой версией ?v=98: браузерный кеш
    видит правки кнопки «Найти похожее» и web-vitals (волна 65)."""
    html = _INDEX_HTML.read_text(encoding="utf-8")
    assert "app.js?v=140" in html
    assert "app.js?v=98" not in html
