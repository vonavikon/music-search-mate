"""Similar pipeline: the intent-specific tail for intent="similar"
(Stage 2a of the pipeline refactor).

Behavior-preserving move from LegacyPipeline.run: the similar-specific
orchestration — the LLM#1 reference resolve (_resolve_reference: canonical
artist via Last.fm track.search / yt-dlp channel / sonar, plus the
getSimilar neighbors) and the neighbors injection into the discovery
queries (with the ref_key self-exclusion so the reference itself never
leads discovery) — now lives here. Everything downstream is the shared
legacy stage helpers (_search_youtube, _filter_and_enrich, _rank_and_decide,
_no_results_out): the reference ban and the sonic boost stay inside
_rank_and_decide, shared with every other pipeline. The from_source
sonar-ground and the this_track query expansion remain in legacy.py.

Byte-identical flow for the similar intents (same calls in the same order,
same trace spans, same log lines, same SearchOut fields); the only change
is the LLM#2 system prompt — SYSTEM_RANK_SIMILAR instead of the former
combined SYSTEM_RANK (the Stage 2a prompt split, selected inside
_rank_and_decide via rank_prompt_for).

One later addition: the shared DETERMINISTIC diversity guard
(artist_diversity_guard, the mood pipeline's «не три трека одного
исполнителя» rule, RU for "no three tracks by one artist") runs between
the filter and the rank - 3+ of the top-6 filtered candidates from one
canonical ARTIST keep only the best 2 (acceptance rerun s3: the
«песня как Nights in White Satin» query, RU for "a song like Nights in
White Satin", returned four Jethro Tull tracks in the top-5). It reads
the filter's raw scores/views ordering exactly like mood; the
[neighbor?] signal is rank-time only and never reorders anything
before it.

Miss-streak restart hardening (live-test F2, 2026-11-05): after two «Не то»
presses (the RU "not it" miss button) on one song a restart (a) re-served
the SAME song from other channels -
fixed by the title-level rejection in _filter_and_enrich (excluded_titles
from the context), (b) re-ran the same neighbor window — fixed by rotating
the getSimilar window by ctx.restart_streak (the NEXT _NEIGHBOR_QUERIES
neighbors instead of the same first three), and (c) re-ran query echoes of
the rejected song/artist — fixed by _drop_echo_queries over the final query
list (LLM guesses and neighbors alike). restart_streak=0 and
excluded_titles=None keep today's behavior byte-identical.

Reference-resolve upgrade B1 (research card П4, 2026-11-05): inside
_resolve_reference (services/llm_search.py) the Last.fm track.search query
and the yt-dlp channel probe now run CONCURRENTLY (a Last.fm hit drops the
probe; a miss reuses the already-running probe instead of queueing behind
the Last.fm query), and before a LOW-confidence channel is kept, one sonar
question may rescue the real artist («Ry Cooder - Dior wild man», a DIOR-ad
fan upload unknown to Last.fm). Same contract here: ref_resolved carries
artist/track/source/neighbors; source may now also be "sonar" from the
rescue branch.

Stateless like every SearchPipeline: one shared instance serves concurrent
searches; per-search state travels in the PipelineContext.

Named tracks (2026-11-28, the owner's «что то в стиле ac dc но на русском»):
the tracks LLM#1 names in association_candidates lead the pool. A query
«artist + genre» becomes «artist - track» (one for one, see
with_named_tracks), up to three queries that name a track go before the
neighbors when there are any (named_first; the search window runs the first
queries for sure),
and one upload of every named track leads the top slice (lead_named_tracks),
so the ranker sees them whatever the neighbors' view counts are. Without
named tracks, after a typo-rescue handover and for a descriptor reference
the flow is unchanged.
"""
import logging
import re
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # только для аннотации возврата: на уровне модуля был бы цикл импорта
    from services.llm_search import SearchOut
    from services.pipelines.legacy import _Fields

from services.pipelines._diversity import artist_diversity_guard
from services.pipelines.base import PipelineContext, SearchPipeline
from services.pipelines.legacy import (
    _fields_from_extract,
    _filter_and_enrich,
    _no_results_out,
    _rank_and_decide,
    _search_youtube,
)

# Same logger name as the legacy pipeline: the deployed log filters and
# dashboards key on "bot.llm_search".
_log = logging.getLogger("bot.llm_search")

# Named tracks that may lead the pool: the extract names 3-5, more would
# leave the ranker no room for anything else.
_NAMED_MAX = 5
# Named-track queries that always reach YouTube: the search runs a window of
# three and stops filling the pool at 48 results, so the list's first slots
# are the only ones guaranteed to run.
_NAMED_QUERIES = 3


def _descriptor_ref_flag(reference: dict, ref_resolved: dict, queries: list) -> bool:
    """The «артист + слово-дескриптор звучания» case (RU: "artist + a
    sound-descriptor word"), e.g. «как moby blues» ("like moby blues"):
    the user described HOW the artist sounds, never named a song - the
    artist's own tracks in that sound are a legitimate answer and the hard
    artist-wide
    reference ban relaxes to the composite key (in _rank_and_decide). Real
    cue titles («Dior wild man») keep the hard ban. Two independent signals,
    either suffices:
      (1) reference.track is a bare sound word AND no empirical track of
          this artist confirmed it (resolve source != lastfm-track-search);
      (2) LLM#1 itself put the artist's tracks into queries — the extract
          prompt allows this ONLY for descriptor references (wave-3c live
          run: extract gave track=None but queries=[Moby Natural Blues...],
          and the hard ban sank exactly those candidates)."""
    from services.llm_search import _is_sound_descriptor, _ref_key
    artist = (ref_resolved.get("artist") or "").strip()
    if not _ref_key(artist):
        return False
    artist_tracks_in_queries = any(
        (q or "").strip().lower().startswith(artist.lower() + " ")
        for q in queries or [])
    return bool(
        artist_tracks_in_queries
        or (_is_sound_descriptor((reference or {}).get("track") or "")
            and ref_resolved.get("source") != "lastfm-track-search"))


def _source_tokens(source_title: str) -> frozenset:
    """The distinctive words of the reference's source (film / game / series):
    lowercase tokens of 4+ letters. Roman numerals and digits are dropped, so
    «Europa Universalis IV» and «Europa Universalis 4» are one source."""
    from services.llm_search import _ref_key
    return frozenset(t for t in _ref_key(source_title or "").split() if len(t) >= 4)


def _plain(s: str) -> str:
    """_ref_key drops «$» (Ty Dolla $ign -> «ty dolla ign»), while the model
    spells the name out in a query («Ty Dolla Sign Or Nah»). Every string
    the named-track helpers compare goes through here first, on both sides."""
    return (s or "").replace("$", "s")


def named_tracks(f: "_Fields", ref_resolved: dict) -> list[tuple[str, str]]:
    """The tracks LLM#1 NAMED as «sounds like the reference»: the
    association_candidates pairs that carry both an artist and a track, the
    reference itself removed, de-duplicated in the model's order.

    (28.11.2026, the owner's «что то в стиле ac dc но на русском») LLM#1 named
    four Russian tracks in association_candidates but sent «artist + genre»
    strings to YouTube; the getSimilar neighbors of AC/DC took three of the
    seven queries and their popular videos filled the pool. One run had the
    only Russian track in the ranker's top-10, the next answered «нет треков
    на русском». The named tracks are the model's own answer to «what sounds
    like it»: with a condition (another language, era, vocal) they are the
    candidates that satisfy it, so they must reach the ranker every time."""
    from services.llm_search import _ref_key
    reference = f.reference if isinstance(f.reference, dict) else {}
    ref_artist = _ref_key(ref_resolved.get("artist") or reference.get("artist") or "")
    named, seen = [], set()
    for cand in f.assoc or []:
        if not isinstance(cand, dict):
            continue
        artist = (cand.get("artist") or "").strip()
        track = (cand.get("track") or "").strip()
        if not artist or not track:
            continue
        a_key, t_key = _ref_key(_plain(artist)), _ref_key(_plain(track))
        if a_key == ref_artist:
            continue
        if (a_key, t_key) not in seen:
            seen.add((a_key, t_key))
            named.append((artist, track))
    return named[:_NAMED_MAX]


def with_named_tracks(queries: list, named: list) -> list:
    """A query that names one of the similar artists and then only genre
    words («Ария хард рок») becomes that artist's named track («Ария - Улица
    Роз»). One query for one: the list keeps its length and order, so no
    other query loses its slot. Queries that already name the track, a bare
    neighbor name and everything else stay as they are."""
    from services.llm_search import _ref_key
    by_artist: dict = {}
    for artist, track in named:
        by_artist.setdefault(_ref_key(_plain(artist)), []).append((artist, track))
    out, used = [], set()
    for q in queries:
        q_key = _ref_key(_plain(q))
        for a_key, pairs in by_artist.items():
            if not q_key.startswith(a_key + " ") or any(_ref_key(_plain(t)) in q_key for _, t in pairs):
                continue
            free = next((p for p in pairs if p not in used), None)
            if free is not None:
                used.add(free)
                q = f"{free[0]} - {free[1]}"
        out.append(q)
    return out


def named_first(queries: list, neighbors: list, named: list) -> list:
    """[up to _NAMED_QUERIES queries that name a named track] + the
    neighbors + the rest of the queries, each list in its own order."""
    from services.llm_search import _ref_key
    front = []
    for artist, track in named:
        a_key, t_key = _ref_key(_plain(artist)), _ref_key(_plain(track))
        hit = next((q for q in queries if q not in front
                    and _ref_key(_plain(q)).startswith(a_key + " ")
                    and t_key in _ref_key(_plain(q))), None)
        if hit is not None:
            front.append(hit)
        if len(front) >= _NAMED_QUERIES:
            break
    return front + list(neighbors) + [q for q in queries if q not in front]


def lead_named_tracks(raw: list, filtered: list, named: list) -> list:
    """ONE upload of every named track leads the top slice of the pool; the
    rest follow in filter order. The upload is the best among the matches
    of `filtered` AND the eligible matches of `raw` (a version with more
    views may sit in the top-20 while the plain upload was cut by views);
    a match lifted from `raw` is annotated with is_noise, as the filter
    annotates its survivors.

    Which video is «the named track»: the full «artist track» key in the
    title, or the bare track key together with the artist's name in the
    title or the channel. A bare title alone is not enough: «Улица роз» by
    Silantiy Barsukov has more views than Ария's own upload and led the
    pool in the first live run. One upload per track: four copies of the
    same song took the whole head in that run, and the diversity guard
    then cut them back to one and left the other named tracks without a
    slot. Best = a studio recording, then the plain upload (no «Extended
    Dance Mix», «On Vinyl Record» or other words around the title), then
    more views, then the order YouTube gave (its flat search sometimes
    returns videos without a channel or a view count). Returns `filtered`
    unchanged when no named track matches anything."""
    from services.llm_search import (
        _NON_MUSIC_TITLE_RE,
        _clean_title,
        _has_noise,
        _is_trailer_or_studio,
        _ref_key,
        _title_keys,
    )

    def _distinct(track: str) -> bool:
        part = _ref_key(_plain(track))
        return len(part.split()) >= 2 or len(part) >= 6

    def _match(c: dict, a_key: str, full: str, part: str) -> bool:
        keys = _title_keys(_plain(c.get("title") or ""))
        if full in keys:
            return True
        if part and part in keys:
            hay = _ref_key(f"{_plain(c.get('title') or '')} {_plain(c.get('channel') or '')}")
            return bool(re.search(rf"\b{re.escape(a_key)}\b", hay))
        return False

    def _extra(c: dict, words: set) -> int:
        # words of the title that are neither the artist's nor the track's;
        # a bare year in brackets is not a different recording
        clean = _clean_title(_plain(c.get("title") or ""))
        clean = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", clean)
        return len(set(_ref_key(clean).split()) - words)

    def _eligible(c: dict) -> bool:
        # the filter's own gates: a clip, a trailer or a non-music titling
        # is never lifted into the head
        if c.get("duration") and not 60 <= c["duration"] <= 900:
            return False
        if _is_trailer_or_studio(c):
            return False
        return not _NON_MUSIC_TITLE_RE.search(c.get("title") or "")

    in_ids = {c.get("video_id") for c in filtered}
    head, taken = [], set()
    for artist, track in named:
        a_key = _ref_key(_plain(artist))
        full = _ref_key(f"{_plain(artist)} {_plain(track)}")
        part = _ref_key(_plain(track)) if _distinct(track) else ""
        found = [c for c in filtered if _match(c, a_key, full, part)]
        found += [c for c in raw
                  if c.get("video_id") not in in_ids
                  and _match(c, a_key, full, part) and _eligible(c)]
        if not found:
            continue
        words = set(f"{a_key} {full}".split())
        found.sort(key=lambda c: (1 if _has_noise(c.get("title") or "") else 0,
                                  _extra(c, words),
                                  -(c.get("views") or 0)))
        best = found[0]
        if best.get("video_id") not in in_ids:
            # the rank tail's live demotion reads the flag off the Candidate
            best["is_noise"] = _has_noise(best.get("title") or "")
        head.append(best)
        taken.add(best.get("video_id"))
    if not head:
        return filtered
    return head + [c for c in filtered if c.get("video_id") not in taken]


def demote_same_source(filtered: list, enriched: list,
                      reference: dict) -> tuple[list, list]:
    """Tracks from the reference's OWN source (film / game / series) move to
    the END of both parallel lists. Returns them unchanged when nothing moves.

    (24.11.2026, the owner's «похожее» loop) «Similar» to a Europa Universalis
    soundtrack cue kept returning other cues of the same game: the source
    name went into a discovery query and the ranker rewarded "same game,
    main theme" with 1.0. The user already listens to that source — similar
    must mean similar SOUND AND STYLE from elsewhere (the source's own music
    is the from_source intent). The ranker only sees the top-10 slice, so the
    tail is out of its sight whenever enough other candidates exist; when
    nothing else was found, the same-source tracks still deliver.

    No-op without reference.source, when the "source" IS the reference
    artist (a mislabelled band name must not sink the band's own songs) and
    when EVERY candidate is from the source."""
    source_title = (reference.get("source") or "").strip() if isinstance(reference, dict) else ""
    tokens = _source_tokens(source_title)
    from services.llm_search import _ref_key
    if not tokens or not filtered:
        return filtered, enriched
    artist = (reference.get("artist") or "").strip()
    ref_artist_tokens = set(_ref_key(artist).split()) if artist else set()
    if tokens <= ref_artist_tokens:
        return filtered, enriched

    same_ids = {c["video_id"] for c in filtered
                if tokens <= set(_ref_key(c.get("title") or "").split())}
    if not same_ids or len(same_ids) == len(filtered):
        return filtered, enriched

    def _partition(seq: list) -> list:
        return ([c for c in seq if c["video_id"] not in same_ids]
                + [c for c in seq if c["video_id"] in same_ids])

    _log.info("similar: %d candidate(s) from the reference's own source %r moved to tail",
              len(same_ids), source_title)
    return _partition(filtered), _partition(enriched)


class SimilarPipeline(SearchPipeline):
    """Stage-2a pipeline for intent="similar": reference resolve + neighbor
    injection over the shared legacy stages."""

    name = "similar"

    async def run(self, ctx: PipelineContext) -> "SearchOut | None":
        """Execute the similar tail: reference resolve, getSimilar-neighbors
        query injection, YouTube search, filter/enrich, then the shared
        LLM#2 rank tail (reference ban + sonic boost included)."""
        # Lazy per-call imports: services.llm_search imports this package at
        # module level (cycle), and per-call resolution honors test
        # monkeypatching of the services.llm_search namespace.
        from services.llm_search import (
            _MAX_QUERIES,
            _NEIGHBOR_QUERIES,
            _drop_echo_queries,
            _ref_key,
            _resolve_reference,
        )

        # Local aliases keep the moved body below textually identical to the
        # original orchestrator code (plain local names, not ctx attributes).
        trace = ctx.trace
        t_start = ctx.t_start

        f = _fields_from_extract(ctx.extract)
        intent, reference = f.intent, f.reference
        queries = f.queries
        # (27.11.2026) Запросы LLM#1 в исходном виде: запас для передачи
        # спасения, если защита от эха уберёт всех соседей (см. ниже).
        hand = None
        llm_queries = list(queries)

        # --- reference resolve for similar. Before the YouTube call: getSimilar
        # neighbors enter queries (empirics instead of LLM#1 guesses) and the
        # canonical artist strengthens the ban and sonic boost. For other
        # intents it's a no-op dict. The raw extract intent is compared exactly
        # as the legacy body did — the registry already normalized the routing
        # decision, and every downstream stage (ban, boost, scoring) keys on
        # the same raw string. ---
        # (28.11.2026) streak для окна соседей: после передачи спасения окно
        # начинается с нуля, см. ниже. Без передачи это прежний restart_streak.
        streak = ctx.restart_streak or 0
        ref_resolved = {"artist": "", "track": "", "source": "llm", "neighbors": []}
        if intent == "similar" and isinstance(reference, dict) and (
                (reference.get("artist") or "").strip() or (reference.get("track") or "").strip()):
            ref_resolved = await _resolve_reference(reference, ctx.metadata_svc,
                                                    trace=trace, bothub=ctx.bothub)
            # wave-3 s2: descriptor reference (the «как moby blues» query,
            # RU for "like moby blues") - see
            # _descriptor_ref_flag below for the two-signal rationale.
            ref_resolved["descriptor_ref"] = _descriptor_ref_flag(
                reference, ref_resolved, queries)
            if ref_resolved["descriptor_ref"]:
                _log.info("similar: descriptor reference %r -> artist tracks allowed",
                          ref_resolved.get("artist"))
            # (27.11.2026, прод 25.11: «Musical otange west coast love») опечатка
            # в имени исполнителя: референс никто не подтвердил, соседей нет, а
            # после исполнителя в запросе осталось название. Один поиск по фразе
            # как написали называет настоящего исполнителя, и дальше идёт
            # точный трек вместо придуманных «похожих» (в том инциденте человек
            # получил Ty Dolla $ign «Or Nah»). Когда спасение не сработало,
            # поток ниже прежний: поиск «похожего» без изменений.
            from services.pipelines._typo_rescue import try_typo_rescue
            rescued = await try_typo_rescue(ctx, reference, ref_resolved)
            hand = rescued.get("handover") if isinstance(rescued, dict) else None
            if hand:
                # Песня нашлась, но человек её уже отверг («Не то» с запретом
                # по названию). «Похожий» поиск получает настоящий референс:
                # после «Не то» человек видит похожее на настоящую песню, а не
                # придуманный LLM#1 вест-коуст хип-хоп. Запросы LLM#1 придуманы
                # для несуществующего исполнителя: у настоящего есть соседи,
                # они и ведут поиск. Соседей нет, остаются прежние запросы.
                reference = {"artist": hand.get("artist") or "",
                             "track": hand.get("track") or "",
                             "source": None, "original": None}
                ref_resolved = await _resolve_reference(
                    reference, ctx.metadata_svc, trace=trace, bothub=ctx.bothub)
                # Промахи шли по несуществующему имени: для настоящего
                # референса счётчик с нуля, окно соседей не сдвигается. Иначе
                # на третьем «Не то» окно уходило за список соседей, поиск
                # шёл с пустым списком запросов, и человек получал «Не смог
                # ничего подобрать».
                streak = 0
                ref_k = _ref_key(ref_resolved.get("artist") or "")
                lead = (ref_resolved.get("neighbors") or [])[:_NEIGHBOR_QUERIES]
                if any(_ref_key(n) != ref_k for n in lead):
                    queries = []
                f = f._replace(reference=reference, queries=queries)
                _log.info("typo rescue: the found record is rejected, handing "
                          "over to similar with the real reference")
            elif rescued is not None:
                return rescued

        # (28.11.2026) Названные моделью треки (association_candidates с
        # артистом и названием) ведут выдачу при условии: другой язык, эпоха,
        # вокал. Соседи референса такое условие нарушают, а именно они ведут
        # поиск. Два действия ниже: запрос «артист + жанр» становится запросом
        # названного трека, а сами треки получают место в начале пула (см.
        # named_tracks). Не применяется: после передачи спасения (запросы
        # придуманы для несуществующего имени), для ссылки-дескриптора (там
        # ответ это песни самого артиста).
        named = []
        if intent == "similar" and not hand and not ref_resolved.get("descriptor_ref"):
            named = named_tracks(f, ref_resolved)

        # The reference's empirical neighbors lead discovery. An empty ref_key
        # cuts off "neighbor = the reference itself" (getSimilar never returns
        # that, but the normalization is free). LLM#1 guesses stay after the
        # neighbors; the tail is trimmed to the cap.
        # Neighbor-window rotation (live-test F2): a miss-streak restart
        # (restart_streak >= 2, the miss count wired by the handler) must not
        # re-run the same first neighbors that produced the rejected pool —
        # the window slides by the streak: [streak : streak + N], so a
        # streak-2 restart takes the NEXT three neighbors (a fresh direction).
        # streak 0 keeps today's window byte-identical; a streak past the
        # neighbor list (limit 6) empties the window and discovery gracefully
        # falls back to the (echo-guarded) LLM queries alone.
        neighbors = []
        if ref_resolved["neighbors"]:
            ref_k = _ref_key(ref_resolved["artist"])
            offset = max(0, streak)
            window = ref_resolved["neighbors"][offset:offset + _NEIGHBOR_QUERIES]
            neighbors = [n for n in window
                         if _ref_key(n) != ref_k]
        if named:
            # (28.11.2026) Запросы названных треков идут первыми. Поиск
            # держит окно в три запроса и останавливается, когда пул дошёл
            # до 48: реально выполняются первые пять запросов списка, а
            # четвёртый и пятый ещё и могут не успеть за отведённые 8 секунд.
            # Соседи впереди съедали эти места: в одном прогоне «похоже на
            # Depeche Mode» запрос Camouflage не успел, и выдачу возглавил
            # Дэйв Гахан, то есть сам референс.
            queries = with_named_tracks(list(queries), named)
            if neighbors:
                queries = named_first(queries, neighbors, named)
            queries = queries[:_MAX_QUERIES]
            _log.info("similar: %d track(s) named by the extract lead the search and the pool: %s",
                      len(named), "; ".join(f"{a} - {t}" for a, t in named))
        elif neighbors:
            queries = (neighbors + list(queries))[:_MAX_QUERIES]
            _log.info("similar discovery: neighbors %s via getSimilar('%s'), llm-queries kept %d",
                      neighbors, ref_resolved["artist"], len(queries) - len(neighbors))

        # --- echo guard (live-test F2): on a miss-streak restart LLM#1
        # regenerates genre-mate queries whatever the negatives in the
        # description say — the restart re-ran "Procol Harum A Whiter Shade
        # of Pale" verbatim. Applied to the FINAL query list (after the
        # neighbor injection): a neighbor naming a rejected artist is the
        # same echo. No-op without excluded_titles. ---
        queries = _drop_echo_queries(queries, ctx.excluded_titles, ctx.excluded_artists)
        if hand and not queries:
            # (27.11.2026, третий круг ревью) После «Не то» на песне и на
            # трёх её соседях защита от эха убирает каждый запрос, и человек
            # снова получал «Не смог ничего подобрать». Остаются запросы
            # LLM#1: они придуманы для несуществующего имени, но с настоящим
            # референсом поиск по ним хотя бы не пустой.
            queries = _drop_echo_queries(llm_queries, ctx.excluded_titles,
                                         ctx.excluded_artists)
            if queries:
                _log.info("typo rescue: every leading neighbour is rejected, "
                          "falling back to the LLM queries")

        # wave-3c s2: for a descriptor reference the artist's own tracks in
        # the queried sound ARE the answer — but the neighbor phrases sit in
        # front and eat the filter window (live run: filt=8, zero Moby
        # tracks survived while the queries named three). Front-load the
        # artist's phrases for the descriptor case only.
        if ref_resolved.get("descriptor_ref"):
            artist_pref = (ref_resolved.get("artist") or "").strip().lower() + " "
            front = [q for q in queries if q.strip().lower().startswith(artist_pref)]
            if front:
                queries = front + [q for q in queries if q not in front]
                _log.info("similar: descriptor reference -> artist phrases front-loaded (%d)",
                          len(front))

        # step 3: youtube
        raw = await _search_youtube(queries, on_progress=ctx.on_progress, trace=trace)
        t_search = time.perf_counter() - t_start
        if not raw:
            return _no_results_out(f, queries, trace)

        # steps 4-4.5: filter + enrich (excluded_titles = title-level
        # rejection of the same song from other channels/uploads, F2).
        # (28.11.2026) lead = one upload of every track the extract named:
        # they lead the top slice, so the ranker sees them whatever the
        # neighbors' view counts are.
        filtered, enriched = await _filter_and_enrich(
            raw, ctx.excluded_ids, ctx.excluded_artists,
            metadata_svc=ctx.metadata_svc, on_progress=ctx.on_progress, trace=trace,
            excluded_titles=ctx.excluded_titles,
            lead=(lambda r, f: lead_named_tracks(r, f, named)) if named else None)
        # (24.11.2026) the reference's own source goes to the tail BEFORE the
        # diversity guard and the rank: the guard reads the top-6 and the
        # ranker the top-10, both by position (see demote_same_source).
        filtered, enriched = demote_same_source(filtered, enriched, reference)
        t_filter = time.perf_counter() - t_start

        # --- deterministic diversity guard (before ranking; acceptance s3) ---
        # Same window and key as mood: 3+ of the top-6 filtered candidates
        # from one canonical artist keep only the best 2. Runs on the
        # filter's raw scores/views order — the [neighbor?] marker is a
        # rank-time signal and nothing here reorders the pool.
        filtered, enriched = artist_diversity_guard(filtered, enriched, label="similar")

        # steps 5+: LLM#2 rank (SYSTEM_RANK_SIMILAR via rank_prompt_for),
        # reference ban, sonic boost, scoring, SearchOut assembly.
        return await _rank_and_decide(ctx, f, queries, filtered, enriched, ref_resolved,
                                      len(raw), t_search, t_filter)
