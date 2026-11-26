"""Волна 42: в очереди только отмеченные «То» (заявка владельца 26.11).

«1. в список очереди попадают треки без клика по лайку». Находка поиска, которую
не отметили, играет в доке гостем: в списке очереди, в хранении и в снимке
состояния её нет. «То» переносит гостя на первое место очереди.

Функции дока вырезаются из app.js по маркерам и исполняются в node на фейковом
DOM: проверяется поведение, а не только текст. Два режима: обычный (аудио
заглушено, видно, что грузится) и аудио (настоящие dockBindAudio, dockLoad,
dockPlay на фейковом <audio>, чтобы дёргать события ended и error). Узла нет:
проверки пропускаются (как в test_pow_front). После ревью 26.11 добавлены
сценарии на каждую найденную дыру.
"""

import json
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest

_SRC = (pathlib.Path(__file__).resolve().parents[2] / "web" / "static" / "app.js").read_text(encoding="utf-8")


def _between(start: str, end: str) -> str:
    i = _SRC.index(start)
    j = _SRC.index(end, i)
    return _SRC[i:j]


def _fn(start: str) -> str:
    """Функция целиком: от строки объявления до закрытия на уровне двух пробелов."""
    i = _SRC.index(start)
    j = _SRC.index("\n  };", i)
    return _SRC[i:j + len("\n  };")]


def _line(start: str) -> str:
    i = _SRC.index(start)
    return _SRC[i:_SRC.index("\n", i)]


_REGIONS = [
    _between("  const QUEUE_KEY = 'msm_queue';", "  /* ---------- аудио: один активный элемент ---------- */"),
    _between("  const dockStep = (dir, by, navigate) => {", "  /* ---------- рендер дока ---------- */"),
    _between("  const dockMarkCurrent = () => {", "  /* ---------- драг очереди"),
    _between("  const SHOWN_MAX = 40;", "  const buildApiUrl"),
    _between("  const dockSeedItems = () => {", "  const initDock = () => {"),
    _line("  const TITLE_JOINERS = "),
    _fn("  const stripArtistPrefix = (artist, title) => {"),
    _line("  const safeUrl = "),
    _line("  const escHtml = "),
]
_AUDIO_REGION = _between("  /* ---------- аудио: один активный элемент ---------- */", "  const dockStep = (dir, by, navigate) => {")
_SHOWN_PUSH = re.search(r"state\.shown = \[tr\.videoId\]\.concat\(\n.*?;\n", _SRC).group(0)

_PRELUDE = r"""
'use strict';
const store = new Map();
globalThis.storage = {
  set: (k, v) => { store.set(k, v); },
  get: (k) => (store.has(k) ? store.get(k) : null),
};
let hist = [];
globalThis.historyLoad = () => hist;
const events = [];
globalThis.msmTrack = (name, props) => { events.push([name, props]); };
globalThis.state = { shown: [], rejected: [], rejectedArtists: [], rejectedTitles: [], missStreak: 0, context: '', lastQuery: '', accepted: '' };
globalThis.lang = 'ru';
globalThis.pickStr = (v) => (v == null ? '' : String(v));
globalThis.durToSec = (d) => Number(d) || 0;
const bodyCls = [];
const removed = [];
globalThis.els = {
  body: {
    dataset: { state: 'results' },
    classList: {
      contains: (c) => bodyCls.includes(c),
      add: (c) => { if (!bodyCls.includes(c)) bodyCls.push(c); },
      remove: (c) => { removed.push(c); bodyCls.splice(bodyCls.indexOf(c), 1); },
      toggle() {},
    },
  },
  status: { textContent: '' },
};
const timers = [];
globalThis.window = { setTimeout: (fn) => { timers.push(fn); return timers.length; }, clearTimeout() {} };
globalThis.T = { queueEmptyHint: 'HINT', queueFindNone: 'NONE', openCardAria: 'open', removeQueueRow: 'rm', queueEmptyStatus: 'empty', playerNoAudio: 'noaudio' };
globalThis.CSS = { escape: (s) => s };
globalThis.document = { activeElement: null };

class FakeEl {
  constructor(cls) {
    this.className = cls || '';
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this.handlers = {};
    this.parts = {};
    this.textContent = '';
    this.style = {};
    this.classList = {
      add: (...c) => c.forEach((x) => this.__add(x)),
      remove: (...c) => c.forEach((x) => this.__del(x)),
      contains: (x) => this.className.split(' ').includes(x),
      toggle: (x, f) => {
        const on = (f === undefined) ? !this.classList.contains(x) : !!f;
        if (on) this.__add(x); else this.__del(x);
      },
    };
  }
  __add(x) { if (!this.classList.contains(x)) this.className = (this.className + ' ' + x).trim(); }
  __del(x) { this.className = this.className.split(' ').filter((c) => c !== x).join(' '); }
  set innerHTML(v) { if (v === '') this.children = []; this._html = v; }
  get innerHTML() { return this._html || ''; }
  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
  addEventListener(t, fn) { (this.handlers[t] = this.handlers[t] || []).push(fn); }
  click(e) { (this.handlers.click || []).forEach((fn) => fn(e || { stopPropagation() {} })); }
  querySelector(sel) { return this.parts[sel] || (this.parts[sel] = new FakeEl(sel)); }
  get firstElementChild() { return this.children[0] || null; }
  get isConnected() { return true; }
  setAttribute() {}
  getAttribute() { return ''; }
  toggleAttribute() {}
}
globalThis.el = (tag, cls) => new FakeEl(cls);

const log = { load: [], find: [], open: [], play: [] };
globalThis.dockLoad = (v, auto) => { log.load.push([v, !!auto]); dock.videoId = v; };
globalThis.dockFindStart = (v) => { log.find.push(v); };
globalThis.dockRenderDock = () => {};
globalThis.dockRenderProgress = () => {};
globalThis.dockRenderPlay = () => {};
globalThis.dockPromoteFlash = () => {};
let lrcRefreshed = 0;
globalThis.dockLrcRefresh = () => { lrcRefreshed += 1; };
globalThis.dockFmt = (s) => String(s);
globalThis.dockMiniArm = () => {};
globalThis.dockTickStart = () => {};
globalThis.dockTeardownAudio = () => {};
globalThis.dockPanelClose = () => {};
globalThis.dockLyricsBoxOpen = () => {};
globalThis.setHeroState = () => {};
globalThis.clearResults = () => {};
globalThis.historyOpen = (tr, card, o) => { log.open.push([tr.v, o]); };
globalThis.historyFlyBusy = false;
globalThis.queuePlayArm = false;
globalThis.play = () => {};
globalThis.cardOpenDuringSearch = () => {};
globalThis.dockAttachRowDrag = () => {};
globalThis.prefersReducedMotion = () => false;
let dockDragState = null;
let dockSuppressClick = 0;
"""

# настоящие аудио-функции дока на фейковом <audio>
_AUDIO_PRELUDE = r"""
class FakeAudio extends FakeEl {
  constructor() {
    super('audio');
    this.dataset = {};
    this.paused = true;
    this.ended = false;
    this.currentTime = 0;
    this.duration = 210;
    this.volume = 0;
    this.readyState = 1;
    this._src = '';
  }
  set src(v) { this._src = v; log.load.push([String(v).replace('/api/stream/', ''), 'src']); }
  get src() { return this._src; }
  play() { this.paused = false; log.play.push(String(this._src).replace('/api/stream/', '')); return Promise.resolve(); }
  pause() { this.paused = true; }
  load() {}
  removeAttribute(n) { if (n === 'src') this._src = ''; }
  fire(type) { (this.handlers[type] || []).forEach((fn) => fn({})); }
}
globalThis.el = (tag, cls) => (tag === 'audio' ? new FakeAudio() : new FakeEl(cls));
globalThis.earlyFadeStop = () => {};
globalThis.earlyFadeTo = (a, v, ms, cb) => { if (cb) cb(); };
globalThis.clampVol = (v) => v;
const volume = 0.8;
const PLAYER_FADE_IN_MS = 120;
const PLAYER_FADE_OUT_MS = 160;
const easeInOutSine = (x) => x;
let msmPlayUser = false;
globalThis.preloader = { audio: null, videoId: '', warm: null };
globalThis.dockCacheHitBeacon = () => {};
globalThis.dockMediaSession = () => {};
globalThis.toast = () => {};
"""

_HELPERS = r"""
dockEls.btnPlay = new FakeEl('play');
const api = {
  log, events, store, bodyCls,
  setHist: (h) => { hist = h; },
  rows: () => dockEls.queueList.children,
  rowVideos: () => dockEls.queueList.children.filter((r) => r.classList.contains('msm-qrow')).map((r) => r.dataset.v),
  saved: () => JSON.parse(store.get('msm_queue')),
  lrcRefreshed: () => lrcRefreshed,
  /* док скрылся: реальный dockHideAll снял класс msm-hasq */
  hidden: () => removed.filter((c) => c === 'msm-hasq').length,
  /* отложенные обработчики (переход после ошибки стрима) */
  fire: () => { const t = timers.slice(); timers.length = 0; t.forEach((fn) => fn()); },
  /* как ok-ветка ответа: карточка показана */
  pushShown: (tr) => {
""" + _SHOWN_PUSH + r"""
  },
  X: { videoId: 'X', title: 'Song X', artist: 'Artist X', art: '', durationSec: 200 },
  mk: (v, t) => ({ videoId: v, title: t || ('Song ' + v), artist: 'Artist ' + v, art: '', durationSec: 200 }),
  item: (v) => ({ v, t: 'Song ' + v, a: 'Artist ' + v, art: '', d: 200 }),
};
dockEls.queueList = new FakeEl('list');
dockEls.queueSub = new FakeEl('sub');
dockEls.queueFind = new FakeEl('find');
dockReady = true;
"""


def _run(scenario: str, audio: bool = False):
    prelude = _PRELUDE
    regions = list(_REGIONS)
    if audio:
        # заглушки аудио убираются: в аудио-режиме работают настоящие функции
        for line in (
            "globalThis.dockLoad = (v, auto) => { log.load.push([v, !!auto]); dock.videoId = v; };\n",
            "globalThis.dockFindStart = (v) => { log.find.push(v); };\n",
            "globalThis.dockTeardownAudio = () => {};\n",
        ):
            assert line in prelude, line
            prelude = prelude.replace(line, "")
        prelude = prelude.replace("globalThis.el = (tag, cls) => new FakeEl(cls);\n", _AUDIO_PRELUDE)
        regions.insert(1, _AUDIO_REGION)
    script = (
        prelude + "\n" + "\n".join(regions) + "\n" + _HELPERS
        + "\n(async () => { const out = await (" + scenario + ")(api); process.stdout.write(JSON.stringify(out)); })()"
        ".catch((e) => { process.stderr.write(String(e && e.stack || e)); process.exit(3); });\n"
    )
    return json.loads(_node(script))


def _node(script: str) -> str:
    """Скрипт исполняется из временного файла: при падении node печатает строку скрипта."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "dock.js"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not in PATH")


@needs_node
def test_unliked_find_plays_as_guest_and_stays_out_of_queue():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockEnsureTrack(a.X, {});"
               " return { cur: dockTrack().v, guest: !!dock.guest, items: dock.items.map((x) => x.v),"
               "  rows: a.rowVideos(), rowCurrent: a.rows().map((r) => r.classList.contains('is-current')),"
               "  saved: a.saved(), loaded: a.log.load, find: a.log.find, shown: bodyCls.includes('msm-hasq') }; }")
    assert out["cur"] == "X"
    assert out["guest"] is True
    assert out["items"] == ["A", "B"]
    assert out["rows"] == ["A", "B"]
    assert out["rowCurrent"] == [False, False]
    assert out["saved"]["v"] == 2 and [x["v"] for x in out["saved"]["items"]] == ["A", "B"]
    assert out["loaded"] == [["X", False]]
    assert out["find"] == ["X"]
    assert out["shown"] is True


@needs_node
def test_like_moves_guest_to_first_row_and_keeps_it_current():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 1;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " dockPromoteVideo('X', a.X);"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, items: dock.items.map((x) => x.v),"
               "  rows: a.rowVideos(), rowCurrent: a.rows().map((r) => r.classList.contains('is-current')),"
               "  saved: a.saved().items.map((x) => x['v']), loaded: a.log.load, promoted: a.events.filter((e) => e[0] === 'queue_promote') }; }")
    assert out["cur"] == "X" and out["guest"] is False
    assert out["idx"] == 0 and out["items"] == ["X", "A", "B"]
    assert out["rows"] == ["X", "A", "B"] and out["rowCurrent"] == [True, False, False]
    assert out["saved"] == ["X", "A", "B"]
    assert out["loaded"] == []
    assert out["promoted"] == [["queue_promote", {"from": -1}]]


@needs_node
def test_like_of_card_track_outside_queue_adds_it_first_without_restart():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0; dock.videoId = 'A';"
               " dockPromoteVideo('X', a.X);"
               " return { cur: dockTrack().v, idx: dock.idx, items: dock.items.map((x) => x.v), loaded: a.log.load }; }")
    assert out["cur"] == "A" and out["idx"] == 1 and out["items"] == ["X", "A", "B"]
    assert out["loaded"] == []


@needs_node
def test_like_with_no_queue_makes_the_track_the_row_and_shows_dock():
    """Страница шэринга у нового посетителя: очереди нет, трек не играет гостем.
    «То» оставлял строку с idx = -1: после перезагрузки док стоял пустой (ревью 26.11)."""
    out = _run("async (a) => {"
               " dock.items = []; dock.idx = -1;"
               " dockPromoteVideo('S1111111111', a.mk('S1111111111'));"
               " return { cur: dockTrack().v, idx: dock.idx, items: dock.items.map((x) => x.v), dockShown: bodyCls.includes('msm-hasq'),"
               "  saved: a.saved(), rowCurrent: a.rows().map((r) => r.classList.contains('is-current')), loaded: a.log.load }; }")
    assert out["cur"] == "S1111111111" and out["idx"] == 0 and out["items"] == ["S1111111111"]
    assert out["dockShown"] is True and out["loaded"] == [] and out["rowCurrent"] == [True]
    assert out["saved"]["v"] == 2 and out["saved"]["idx"] == 0


@needs_node
def test_rejected_guest_makes_way_for_next_queue_row():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B', 'C'].map(a.item); dock.idx = 1; dock.playing = true;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " dockRejectVideo('X');"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, items: dock.items.map((x) => x.v),"
               "  loaded: a.log.load, hidden: a.hidden(), cls: bodyCls }; }")
    assert out["cur"] == "C" and out["guest"] is False and out["idx"] == 2
    assert out["items"] == ["A", "B", "C"] and out["loaded"] == [["C", True]]
    assert out["hidden"] == 0 and out["cls"] == ["msm-hasq"]


@needs_node
def test_rejected_guest_with_empty_queue_hides_dock():
    out = _run("async (a) => {"
               " dockEnsureTrack(a.X, {}); dockRejectVideo('X');"
               " return { hidden: a.hidden(), guest: !!dock.guest, items: dock.items.length, cls: bodyCls, video: dock.videoId }; }")
    assert out == {"hidden": 1, "guest": False, "items": 0, "cls": [], "video": ""}


@needs_node
def test_reject_of_track_absent_everywhere_changes_nothing():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0; dockRejectVideo('X');"
               " return { items: dock.items.map((x) => x.v), hidden: a.hidden(), loaded: a.log.load }; }")
    assert out == {"items": ["A", "B"], "hidden": 0, "loaded": []}


@needs_node
def test_next_and_prev_around_guest():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B', 'C'].map(a.item); dock.idx = 1;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " dockStep(1, 'tap');"
               " const afterNext = { cur: dockTrack().v, guest: !!dock.guest };"
               " dockEnsureTrack(a.mk('X2'), {}); a.log.load.length = 0;"
               " dockStep(-1, 'tap');"
               " return { afterNext, afterPrev: dockTrack().v, guest: !!dock.guest, loaded: a.log.load, ev: a.events.map((e) => e[0]) }; }")
    assert out["afterNext"] == {"cur": "C", "guest": False}
    assert out["afterPrev"] == "C" and out["guest"] is False
    assert out["loaded"] == [["C", True]]
    assert out["ev"] == ["track_next", "track_prev"]


@needs_node
def test_queue_row_under_guest_click_starts_that_row():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0; a.log.open.length = 0;"
               " a.rows()[0].click();"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, loaded: a.log.load, opened: a.log.open.map((o) => o[0]) }; }")
    assert out["cur"] == "A" and out["guest"] is False and out["idx"] == 0
    assert out["loaded"] == [["A", True]] and out["opened"] == ["A"]


@needs_node
def test_delete_row_under_guest_keeps_guest_and_moves_anchor():
    """Крестик на строке, «под» которой играет гость: гость играет дальше, ничего
    не перезагружается (был лишний dock_play), якорь переходит на следующую строку."""
    out = _run("async (a) => {"
               " dock.items = ['A', 'B', 'C'].map(a.item); dock.idx = 1;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " const i = dockDeleteVideo('B');"
               " const mid = { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, items: dock.items.map((x) => x.v), loaded: a.log.load.slice() };"
               " a.log.load.length = 0; dockStep(-1, 'tap');"
               " return { i, mid, back: dockTrack().v, backLoaded: a.log.load }; }")
    assert out["i"] == 1
    assert out["mid"] == {"cur": "X", "guest": True, "idx": 1, "items": ["A", "C"], "loaded": []}
    # «назад» от гостя возвращает на строку, «под» которой он играл: теперь это C
    assert out["back"] == "C" and out["backLoaded"] == [["C", True]]


@needs_node
def test_delete_only_row_keeps_guest_playing():
    """Удалили единственную строку, а в доке играет гость: раньше док скрывался
    и обрывал звук (ревью 26.11)."""
    out = _run("async (a) => {"
               " dock.items = ['A'].map(a.item); dock.idx = 0;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " dockDeleteVideo('A');"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, loaded: a.log.load, hidden: a.hidden(),"
               "  saved: a.saved(), rows: a.rows().map((r) => r.className + '|' + r.textContent) }; }")
    assert out["cur"] == "X" and out["guest"] is True and out["idx"] == -1
    assert out["loaded"] == [] and out["hidden"] == 0
    assert out["saved"]["v"] == 2 and out["saved"]["items"] == [] and out["saved"]["idx"] == -1
    assert out["rows"] == ["msm-queue__none|HINT"]


@needs_node
def test_liked_track_found_again_is_queue_row_not_guest():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0; a.setHist([{ v: 'A', t: 'Song A' }]);"
               " dockEnsureTrack(a.mk('A'), {});"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, items: dock.items.map((x) => x.v) }; }")
    assert out == {"cur": "A", "guest": False, "idx": 0, "items": ["A", "B"]}


@needs_node
def test_liked_track_missing_from_queue_returns_to_queue():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0; a.setHist([{ v: 'H', t: 'Song H' }]);"
               " dockEnsureTrack(a.mk('H'), {});"
               " return { cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, items: dock.items.map((x) => x.v) }; }")
    assert out == {"cur": "H", "guest": False, "idx": 1, "items": ["A", "H", "B"]}


@needs_node
def test_second_find_replaces_guest_and_first_is_not_kept():
    out = _run("async (a) => {"
               " dockEnsureTrack(a.X, {}); dockEnsureTrack(a.mk('Y'), {});"
               " return { cur: dockTrack().v, guest: dock.guest.v, items: dock.items.length, saved: a.saved().items.length }; }")
    assert out == {"cur": "Y", "guest": "Y", "items": 0, "saved": 0}


@needs_node
def test_no_row_is_current_for_guest_and_row_is_marked_after_switch():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 1;"
               " dockEnsureTrack(a.X, {}); dockRenderQueue(); dockMarkCurrent();"
               " const asGuest = a.rows().map((r) => [r.classList.contains('is-current'), r.classList.contains('is-paused')]);"
               " dockSetIndex(1, false); dockMarkCurrent();"
               " return { asGuest, after: a.rows().map((r) => [r.classList.contains('is-current'), r.classList.contains('is-paused')]) }; }")
    assert out["asGuest"] == [[False, False], [False, False]]
    assert out["after"] == [[False, False], [True, True]]


@needs_node
def test_empty_queue_with_playing_find_shows_hint():
    out = _run("async (a) => { dockEnsureTrack(a.X, {}); return {"
               " rows: a.rows().map((r) => r.className + '|' + r.textContent), sub: dockEls.queueSub.textContent }; }")
    assert out["rows"] == ["msm-queue__none|HINT"]
    assert out["sub"] == "0 треков · понравившиеся"


@needs_node
def test_queue_with_rows_has_no_hint():
    out = _run("async (a) => { dock.items = ['A'].map(a.item); dock.idx = 0; dockRenderQueue();"
               " return { rows: a.rows().map((r) => r.className.split(' ')[0]), sub: dockEls.queueSub.textContent }; }")
    assert out["rows"] == ["msm-qrow"] and out["sub"] == "1 трек · понравившиеся"


@needs_node
def test_dead_guest_video_moves_to_next_queue_row():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockEnsureTrack(a.X, {}); a.log.load.length = 0;"
               " dockEvictQueueRow('X');"
               " return { cur: dockTrack().v, guest: !!dock.guest, loaded: a.log.load }; }")
    assert out == {"cur": "B", "guest": False, "loaded": [["B", True]]}


@needs_node
def test_old_queue_storage_keeps_only_liked_and_new_one_is_untouched():
    old = _run("async (a) => {"
               " a.setHist([{ v: 'L1', t: 's' }, { v: 'L2', t: 's' }]);"
               " a.store.set('msm_queue', JSON.stringify({ v: 1, idx: 1, repeat: 2,"
               "  items: [a.item('L1'), a.item('U1'), a.item('L2'), a.item('U2')] }));"
               " dockSeedItems(); return { items: dock.items.map((x) => x.v), idx: dock.idx, repeat: dock.repeat }; }")
    assert old == {"items": ["L1", "L2"], "idx": 1, "repeat": 2}
    new = _run("async (a) => {"
               " a.store.set('msm_queue', JSON.stringify({ v: 2, idx: 0, repeat: 0,"
               "  items: [a.item('A'), a.item('B')] }));"
               " dockSeedItems(); return { items: dock.items.map((x) => x.v), idx: dock.idx, written: store.has('msm_queue') && JSON.parse(store.get('msm_queue')).v }; }")
    assert new == {"items": ["A", "B"], "idx": 0, "written": 2}


@needs_node
def test_old_queue_storage_when_current_or_everything_is_cleaned_away():
    """Текущий трек не пережил чистку: остаётся на прежнем номере. Не пережило
    ничего: очередь пуста и сразу перезаписана в v2 (не сеется из недавних заново)."""
    gone_current = _run("async (a) => {"
                        " a.setHist([{ v: 'L1', t: 's' }]);"
                        " a.store.set('msm_queue', JSON.stringify({ v: 1, idx: 0, repeat: 0,"
                        "  items: [a.item('U1'), a.item('L1'), a.item('U2')] }));"
                        " dockSeedItems(); return { items: dock.items.map((x) => x.v), idx: dock.idx, v: JSON.parse(store.get('msm_queue')).v }; }")
    assert gone_current == {"items": ["L1"], "idx": 0, "v": 2}
    gone_all = _run("async (a) => {"
                    " a.setHist([]);"
                    " a.store.set('msm_queue', JSON.stringify({ v: 1, idx: 0, repeat: 3, items: [a.item('U1'), a.item('U2')] }));"
                    " dockSeedItems(); return { items: dock.items.length, idx: dock.idx, saved: a.saved() }; }")
    assert gone_all["items"] == 0 and gone_all["idx"] == -1
    assert gone_all["saved"] == {"v": 2, "items": [], "idx": -1, "repeat": 3}


@needs_node
def test_dock_is_guest_tells_guest_from_queue_row():
    out = _run("async (a) => {"
               " dock.items = ['A'].map(a.item); dock.idx = 0; dockEnsureTrack(a.X, {});"
               " return [dockIsGuest(dock.guest), dockIsGuest(dock.items[0]), dockIsGuest(null)]; }")
    assert out == [True, False, False]


def test_dock_cover_opens_live_card_for_guest():
    """Обложка и название дока: карточка гостя открывается с кнопками «То» и «Не то»."""
    assert _SRC.count("historyOpen(tr, null, { queue: true, live: dockIsGuest(tr) });") == 3
    assert "settled: !live, entry: 'history'" in _SRC
    assert "still: true, settled: !live, warmHoldMs" in _SRC
    assert "state.settledView = !live;" in _SRC


def test_live_card_of_guest_keeps_the_miss_chain_of_its_search():
    """«Не то» на живой карточке гостя ищет тем же запросом, что привёл к гостю,
    с прежними отклонёнными. Сброс цепочки (запрос, отклонённые) делает только
    обычное открытие из дока: у гостя своего запроса нет, и без этого искалось
    бы «исполнитель название», исключая этого исполнителя (ревью 26.11)."""
    history = _between("  const historyOpen = (it, card, hOpts) => {", "  const historyDelete = (vid) => {")
    assert "const live = !!(hOpts && hOpts.live);" in history
    prep = history[history.index("const prepare = (withSkeleton) => {"):]
    prep = prep[:prep.index("if (state.ctrl)")]
    assert "if (!live) {" in prep
    assert prep.index("if (!live) {") < prep.index("state.lastQuery = it.q || '';") < prep.index("state.rejected = [];")
    assert "state.accepted = '';" in prep[prep.index("if (!live) {"):]
    assert "it.q || (live ? state.lastQuery : '')" in history


# ---------- аудио: конец трека и ошибка стрима при играющем госте ----------


@needs_node
def test_track_ended_guest_mid_queue_continues_with_next_row():
    """Гость играл после строки A, за ней есть B: по конце гостя очередь идёт дальше.
    До ревью очередь обрывалась посреди (ревью 26.11, находка 3)."""
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockSetIndex(0, false);"
               " dockEnsureTrack(a.mk('G'), {});"
               " const before = String(dock.audio._src);"
               " dock.audio.fire('ended');"
               " return { before, cur: dockTrack().v, guest: !!dock.guest, idx: dock.idx, src: String(dock.audio._src), played: a.log.play }; }", audio=True)
    assert out["before"].endswith("/G")
    assert out["cur"] == "B" and out["guest"] is False and out["idx"] == 1
    assert out["src"].endswith("/B") and out["played"][-1] == "B"


@needs_node
def test_track_ended_guest_after_last_row_or_without_queue_stays():
    last = _run("async (a) => {"
                " dock.items = ['A'].map(a.item); dock.idx = 0;"
                " dockSetIndex(0, false); dockEnsureTrack(a.mk('G'), {});"
                " dock.audio.fire('ended');"
                " return { cur: dockTrack().v, guest: !!dock.guest, src: String(dock.audio._src), played: a.log.play }; }", audio=True)
    assert last["cur"] == "G" and last["guest"] is True and last["src"].endswith("/G") and last["played"] == ["G"]
    alone = _run("async (a) => {"
                 " dockEnsureTrack(a.mk('G'), {}); dock.audio.fire('ended');"
                 " return { cur: dockTrack().v, guest: !!dock.guest, src: String(dock.audio._src), hidden: a.hidden() }; }", audio=True)
    assert alone == {"cur": "G", "guest": True, "src": "/api/stream/G", "hidden": 0}


@needs_node
def test_stream_error_on_guest_moves_to_next_row():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockSetIndex(0, false); dockEnsureTrack(a.mk('G'), {});"
               " const atOnce = dockTrack().v;"
               " dock.audio.fire('error'); a.fire();"
               " return { atOnce, cur: dockTrack().v, guest: !!dock.guest, played: a.log.play }; }", audio=True)
    assert out["atOnce"] == "G" and out["cur"] == "B" and out["guest"] is False and out["played"][-1] == "B"
    single = _run("async (a) => {"
                  " dock.items = ['A'].map(a.item); dock.idx = 0;"
                  " dockSetIndex(0, false); dockEnsureTrack(a.mk('G'), {});"
                  " dock.audio.fire('error'); a.fire();"
                  " return { cur: dockTrack().v, guest: !!dock.guest, played: a.log.play }; }", audio=True)
    assert single == {"cur": "A", "guest": False, "played": ["G", "A"]}


@needs_node
def test_delete_row_under_guest_does_not_send_a_play_event():
    out = _run("async (a) => {"
               " dock.items = ['A', 'B'].map(a.item); dock.idx = 0;"
               " dockSetIndex(0, true); dockEnsureTrack(a.mk('G'), {});"
               " const plays0 = a.events.filter((e) => e[0] === 'dock_play').length;"
               " dockDeleteVideo('A');"
               " return { plays0, plays: a.events.filter((e) => e[0] === 'dock_play').length, src: String(dock.audio._src), cur: dockTrack().v }; }", audio=True)
    assert out["plays"] == out["plays0"] and out["src"].endswith("/G") and out["cur"] == "G"


# ---------- «похожее»: порядок исключений ----------


@needs_node
def test_similar_exclude_keeps_shown_tracks_when_rejects_pile_up():
    """Сервер принимает 20 идентификаторов. Раньше отклонённые шли первыми, и
    после 19 «Не то» показанный X выпадал из исключений: «похожее» могло
    вернуться к X (ревью 26.11, находка 2)."""
    out = _run("async (a) => {"
               " state.rejected = Array.from({ length: 25 }, (_, i) => 'R' + String(i).padStart(10, '0'));"
               " a.pushShown({ videoId: 'S1111111111' }); a.pushShown({ videoId: 'S2222222222' });"
               " const o = similarOptions({ videoId: 'X1111111111', artist: 'A', title: 'T' });"
               " return { exclude: o.exclude, n: o.exclude.length, shown: state.shown.slice(0, 3) }; }")
    ex = out["exclude"]
    assert ex[0] == "X1111111111" and out["n"] == 20
    assert "S2222222222" in ex and "S1111111111" in ex
    assert ex.index("S2222222222") < ex.index("S1111111111") < ex.index("R0000000024")
    # сам трек, два показанных и семнадцать отклонённых, свежие раньше
    assert ex[3] == "R0000000024" and ex[-1] == "R0000000008"


# ---------- название и разметка строки ----------


@needs_node
def test_dock_title_follows_the_card_rule():
    """Док и очередь показывают название так же, как карточка (stripArtistPrefix):
    за именем исполнителя идёт знак или пробел. «Queen of the Night» остаётся
    целиком (служебное слово), «E» в «E-Type» не считается именем исполнителя.
    Раньше правило расходилось с карточкой (ревью 26.11)."""
    out = _run("async (a) => ['Queen - Bohemian Rhapsody', 'Queen, Bohemian Rhapsody', 'Queen · Bohemian Rhapsody',"
               " 'Queen. Bohemian Rhapsody', 'QUEEN  —  Bohemian Rhapsody', 'Queen of the Night', 'Bohemian Rhapsody', 'Queen',"
               " 'E-Type - Set the World on Fire']"
               " .map((t) => [t, dockDisplayTitle({ a: t[0] === 'E' ? 'E' : 'Queen', t }), stripArtistPrefix(t[0] === 'E' ? 'E' : 'Queen', t)])")
    for title, dock_title, card_title in out:
        assert dock_title == card_title, title
    got = {t: d for t, d, _ in out}
    assert got["Queen - Bohemian Rhapsody"] == "Bohemian Rhapsody"
    assert got["Queen, Bohemian Rhapsody"] == "Bohemian Rhapsody"
    assert got["Queen · Bohemian Rhapsody"] == "Bohemian Rhapsody"
    assert got["Queen of the Night"] == "Queen of the Night"
    assert got["Queen"] == "Queen"
    assert got["E-Type - Set the World on Fire"] == "E-Type - Set the World on Fire"
    assert got["Queen. Bohemian Rhapsody"] == "Queen. Bohemian Rhapsody"


@needs_node
def test_queue_row_text_is_escaped_in_markup():
    """Названия с площадок сервер отдаёт как есть: кавычка или уголок в названии
    ломали атрибуты строки (ревью 26.11, находка 7)."""
    out = _run("async (a) => {"
               " dock.items = [{ v: 'Q1111111111', t: 'Neon \"Harbour\" <b>&', a: 'Moon&B <i>x', art: '', d: 0 }]; dock.idx = 0;"
               " dockRenderQueue();"
               " const html = dockEls.queueList.children[0].innerHTML;"
               " return { html, rawTag: /<b>|<i>|<script/.test(html) }; }")
    assert out["rawTag"] is False
    assert '&quot;Harbour&quot;' in out["html"] and '&lt;b&gt;&amp;' in out["html"]
    assert 'Moon&amp;B &lt;i&gt;x' in out["html"]


@needs_node
def test_shared_page_track_is_a_guest_and_waits_for_play():
    """Страница шэринга («чужая» карточка): трек стоит в доке гостем, очередь
    посетителя не меняется, звук не грузится до нажатия play. До волны 42 док на
    такой странице не появлялся, и послушать трек по ссылке было нельзя."""
    out = _run("async (a) => {"
               " dock.items = ['A'].map(a.item); dock.idx = 0; dock.videoId = 'A';"
               " a.log.load.length = 0;"
               " dockEnsureTrack(a.X, { shared: true });"
               " return { cur: dockTrack().v, guest: !!dock.guest, items: dock.items.map((x) => x.v), idx: dock.idx,"
               "  loaded: a.log.load, shown: bodyCls.includes('msm-hasq'), lrc: a.lrcRefreshed() }; }")
    assert out == {"cur": "X", "guest": True, "items": ["A"], "idx": 0, "loaded": [], "shown": True, "lrc": 1}
    src = _between("  const dockEnsureTrack = (tr, opts) => {", "  const wasCurrent = dock.videoId === item.v;")
    assert "if (opts && opts.shared) {" in src and "dock.guest = item;" in src
    assert "if (opts && opts.shared) return;" not in _SRC
