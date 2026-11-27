"""Спасение поиска «похожее», когда в имени исполнителя опечатка (волна 44).

Прод 25.11: человек набрал «Musical otange west coast love» (правильно
Emotional Oranges). LLM#1 вернула intent «similar» с референсом из одного
исполнителя, а такого исполнителя нет: соседей нет, канал не найден. Поиск
пошёл по придуманным LLM песням (YG, Ty Dolla $ign), и человек получил
Ty Dolla $ign «Or Nah».

Выход (проверено на машине 27.11): поиск YouTube по фразе как написали
находит нужную песню во всех 8 верхних результатах, и имя там написано
правильно. Отсюда три ступени:
  1. rescue_plan: чистая проверка, что случай наш. Референс никто не
     подтвердил, а в запросе кроме исполнителя осталось название.
  2. probe_phrase: один поиск по фразе как написали. Исполнителя называют
     не меньше чем две строки пробы, и только он набрал столько. Голоса
     сильные и подтверждающие: сильный голос дают чистая строка с кредитом
     в названии и платформенный канал без кредита, всё остальное лишь
     подтверждает того, кого уже назвал сильный голос.
  3. try_typo_rescue: обычный поиск точного трека «исполнитель - фраза»
     через ThisTrackPipeline, в ответ уходят только загрузки этой записи.

try_typo_rescue возвращает одно из трёх:
  - SearchOut: спасение состоялось;
  - {"handover": {"artist": A, "track": T}}: песня нашлась, но человек её
    уже отверг, и поиск «похожего» получает настоящий референс;
  - None: обычный путь «похожего» как раньше.

Подсказки YouTube эту опечатку не исправляют, здесь их нет.
"""
import dataclasses
import logging
import re
import unicodedata
from typing import TYPE_CHECKING

from services import fuzzy
from services.observability import redact_for_log

if TYPE_CHECKING:
    # только для аннотации возврата: на уровне модуля был бы цикл импорта
    from services.llm_search import SearchOut

# То же имя логгера, что у остальных ступеней поиска: деплойные фильтры и
# дашборды ключуются на «bot.llm_search».
_log = logging.getLogger("bot.llm_search")

# Слова просьбы «похожее на»: в название трека не входят. «похож» это основа,
# префикс покрывает склонения (похожее, похожую, похожих). Добор связок и
# предлогов просьбы («но бодрее», «для тренировки», «but heavier») измерен
# ревью 27.11. Артикль «the» в список не входит: это слово названия («The
# Sign», «The Chase»).
_STOP_EXACT = frozenset({
    "на", "как", "вроде", "типа", "like", "similar", "to", "sounds", "sound",
    "в", "во", "но", "только", "что", "то", "нибудь", "еще", "ещё", "и", "или",
    "для", "менее", "более", "у", "с", "к", "о",
    "but", "only", "something", "anything", "with", "for", "of", "in",
    "more", "less", "yet", "style", "стиле", "духе", "стиля", "vein",
})
_STOP_PREFIXES = ("похож",)

# «Общие» слова описания: названия не называют. Артикль «the» к ним не
# относится и считается словом названия. Английские целиком, русские по
# основе (падежи): после _ref_key ё уже е. Жанровые слова-дескрипторы
# берутся из llm_search (_SOUND_DESCRIPTOR_WORDS), смотри _sound_words.
_GENERIC_EXACT = frozenset(
    "sad happy slow fast loud quiet calm chill relax relaxing energetic dark "
    "light song songs track tracks music melody beat beats vibe vibes mood "
    "album альбом сингл single ep vocal vocals вокал female male женский "
    "мужской first последний latest новый new old старый современный modern "
    "experimental экспериментальный darker heavier faster slower calmer "
    "happier sadder".split())
_GENERIC_PREFIXES = (
    "грустн", "весел", "весёл", "печаль", "медлен", "быстр", "тих", "громк",
    "спокойн", "энергич", "песн", "трек", "музык", "мелоди", "настроен",
    "бодр", "агрессивн", "тяжел", "меланхоличн", "заводн", "напорист",
    "драйвов", "современ", "нов", "стар", "перв", "последн",
    "экспериментальн", "рок", "поп", "инди", "синтвейв", "хип", "хоп", "лоу")

# «Исполнитель - Название»: то же семейство тире, что в остальных разбивках
# (_PERFORMER_SPLIT_RE в llm_search.py). Нежадный префикс = до первого тире.
_DASH_SPLIT_RE = re.compile(r"^(.+?)\s+[-–—]\s+(.+)$")
# Скобочные группы: ведущие (метка версии перед именем) и любые (мусор загрузки).
_LEADING_BRACKET_RE = re.compile(r"^\s*[\(\[\{][^\(\)\[\]\{\}]*[\)\]\}]\s*")
_BRACKET_GROUP_RE = re.compile(r"[\(\[\{][^\(\)\[\]\{\}]*[\)\]\}]")
# Где показываемое название обрезается: первая скобка или декор после «|»
# («West Coast Love (Audio)», «West Coast Love | A COLORS SHOW»).
_SHOWN_CUT_RE = re.compile(r"[\(\[]|\s\|\s")
# Где название заканчивается для сверки канала: первый «/», «|» или скобка.
_DECOR_CUT_RE = re.compile(r"[/\|\(\[\{]")
# Суффиксы авторского канала: канал YouTube Music и VEVO.
_CHANNEL_SUFFIX_RES = (re.compile(r"\s*[-–—]\s*topic\s*$", re.I),
                       re.compile(r"\s*vevo$", re.I))

# Метки конверта повтора: в описании уже не фраза человека, а его запрос с
# приставкой («Не то: ...» шлёт бот после промаха, «ORIGINAL_QUERY: ...»
# собирается при уточнении). Фраза как написали там другая.
_ENVELOPE_MARKS = ("Не то:", "ORIGINAL_QUERY:")

# Чем строка пробы назвала исполнителя, по надёжности написания имени:
# кредит в названии пишут как на обложке, канал платформы бывает слитным
# (EmotionalOrangesVEVO), обычный канал носит ярлыки («Emotional Oranges
# Official»). Имя для показа берётся из самой надёжной строки. Сила голоса
# (сильный или подтверждающий) отдельна, смотри _vote_tally.
_CREDIT, _PLATFORM_CHANNEL, _PLAIN_CHANNEL = 0, 1, 2


def _is_stop(token: str) -> bool:
    return token.startswith(_STOP_PREFIXES) or token in _STOP_EXACT


# Жанровые слова-дескрипторы из llm_search: кеш после первого успешного чтения.
_SOUND_WORDS = None


def _sound_words() -> frozenset:
    """Жанровые слова-дескрипторы (_SOUND_DESCRIPTOR_WORDS из llm_search).
    Этого имени может не быть (чужой модуль переименовал константу): тогда
    пустой запас, и поиск от него не зависит. Кешируется после первого
    успешного чтения, промах в кеш не попадает."""
    global _SOUND_WORDS
    if _SOUND_WORDS is None:
        from services import llm_search
        words = getattr(llm_search, "_SOUND_DESCRIPTOR_WORDS", None)
        if words is None:
            return frozenset()
        _SOUND_WORDS = frozenset(words)
    return _SOUND_WORDS


def _is_generic(token: str) -> bool:
    return (token in _GENERIC_EXACT or token.startswith(_GENERIC_PREFIXES)
            or token in _sound_words())


def rescue_plan(description, reference, ref_resolved) -> dict | None:
    """План спасения для этого запроса или None, когда случай не наш. Без сети.

    Все условия обязательные:
      - source «llm»: исполнителя не подтвердил ни Last.fm, ни канал;
      - соседей нет: исполнителя с таким именем не существует;
      - референс называет только исполнителя, без трека;
      - описание это фраза человека, не конверт повтора;
      - в запросе, если убрать слова исполнителя и слова просьбы, остаётся
        название: минимум два содержательных слова (артикль «the» считается
        словом названия), либо два слова, из которых одно «общее» («Fast
        Car», «Morning Mood»). Вариант E из замеров ревью 27.11: план
        строится на 7 скелетных фразах из 55, теряется 3 многословных
        названия из 282 настоящих.

    Возвращает {"typed_artist": имя как написал человек, "tail": хвост
    ключами _ref_key, "phrase": те же слова в исходном написании}."""
    from services.llm_search import _ref_key

    reference = reference if isinstance(reference, dict) else {}
    ref_resolved = ref_resolved if isinstance(ref_resolved, dict) else {}
    if ref_resolved.get("source") != "llm" or ref_resolved.get("neighbors"):
        return None
    artist = ref_resolved.get("artist")
    artist = artist.strip() if isinstance(artist, str) else ""
    track = reference.get("track")
    # Нечто не строковое в поле трека тоже считается треком: это не случай
    # «исполнитель без песни».
    if not artist or (track.strip() if isinstance(track, str) else bool(track)):
        return None
    if not isinstance(description, str) or any(m in description for m in _ENVELOPE_MARKS):
        return None
    artist_tokens = set(_ref_key(artist).split())
    tail = [t for t in _ref_key(description).split()
            if t not in artist_tokens and not _is_stop(t)]
    solid = sum(1 for t in tail if not _is_generic(t))
    named = sum(1 for t in tail if t != "the" and not _is_generic(t))
    # Два содержательных слова («the» в счёте), либо два слова, из которых
    # ровно одно содержательное, и это не «the».
    if solid < 2 and not (len(tail) == 2 and named == 1):
        return None
    # Слова как написал человек, ими и ищем. Берём слово, чей ключ целиком
    # состоит из слов хвоста: так входит и слитное «coast-love», а тире и
    # прочая пунктуация (пустой ключ) не входит.
    tail_set = set(tail)
    phrase = " ".join(
        w for w in description.split()
        if _ref_key(w) and all(t in tail_set for t in _ref_key(w).split()))
    return {"typed_artist": artist, "tail": tail, "phrase": phrase}


def _channel_name(channel: str) -> str:
    """Имя канала без « - Topic» и VEVO, в исходном написании. Вызывать только
    когда _channel_performer(channel) не пуст: тогда имя называет исполнителя.
    Сам _channel_performer возвращает свёрнутый ключ («emotionaloranges»),
    показывать человеку нечего."""
    name = channel
    for rx in _CHANNEL_SUFFIX_RES:
        name = rx.sub("", name)
    return name.strip()


def _platform_channel(channel: str) -> bool:
    """Канал платформы: авторский канал YouTube Music («... - Topic») или
    VEVO. Такой канал принадлежит исполнителю или его лейблу, фан заливки
    выходят на обычных каналах, и названию подтверждать его не нужно."""
    return any(rx.search(channel) for rx in _CHANNEL_SUFFIX_RES)


def _title_credit(title: str, tail: frozenset) -> str:
    """Кредит исполнителя в названии: часть до первого тире, в исходном
    написании. Сначала у этой части отбрасывается декор: сегмент до «|»
    («Cover | Emotional Oranges - ...») и ведущие группы в скобках
    («[MR/Inst] Emotional Oranges - ...»). После первой оставшейся скобки
    кредит обрезается («Emotional Oranges (Official) - ...»).

    Пусто, когда тире нет, кредит состоит из одних слов хвоста («West coast
    love - Emotional orange»: название стоит первым) или не называет
    исполнителя («Live - ...», «01 - Kashmir»)."""
    from services.llm_search import _names_performer, _ref_key

    m = _DASH_SPLIT_RE.match(title or "")
    if not m:
        return ""
    left = m.group(1)
    if "|" in left:
        left = left.rsplit("|", 1)[1]
    while True:                      # ведущих групп может быть несколько
        stripped = _LEADING_BRACKET_RE.sub(" ", left, count=1)
        if stripped == left:
            break
        left = stripped
    left = _BRACKET_GROUP_RE.split(left, maxsplit=1)[0].strip()
    if not left or set(_ref_key(left).split()) <= tail:
        return ""
    return left if _names_performer(_ref_key(left)) else ""


def _title_head_tokens(title: str) -> list:
    """Слова названия до первого «/», «|» или скобки: только здесь обычный
    канал подтверждается своими словами. После названия у каналов идёт
    декор («WEST COAST LOVE - EMOTIANAL ORANGE / JINHEE CHOREOGRAPHY / MUL
    ACADEMY»), и он канал не подтверждает."""
    head = _DECOR_CUT_RE.split(title or "", maxsplit=1)[0]
    return fuzzy.clean_title(head).split()


def _channel_words(name: str) -> list:
    """Значимые слова имени канала: длиной от 3, без общих слов и без
    ярлыков загрузки и канала (official, video, channel, records). Обычный
    канал подтверждён названием, когда ВСЕ они стоят в названии до первого
    «/», «|» или скобки, вне хвоста."""
    from services.llm_search import (
        _AGGREGATOR_CHANNEL_MARKERS,
        _ARTIST_TOKEN_STOP,
        _GENERIC_PERFORMER_TOKENS,
        _ref_key,
    )

    labels = set(_GENERIC_PERFORMER_TOKENS) | set(_ARTIST_TOKEN_STOP)
    for marker in _AGGREGATOR_CHANNEL_MARKERS:      # канал-полка: «... Channel», «... Records»
        labels.update(marker.split())
    return [t for t in _ref_key(name).split()
            if len(t) >= 3 and not _is_generic(t) and t not in labels]


def _named_artist(cand: dict, tail: frozenset) -> tuple[str, int]:
    """Какого исполнителя называет строка пробы и чем она его назвала, либо
    пусто, когда никого.

    Сначала кредит в названии. Затем канал: платформенный (« - Topic», VEVO)
    берётся как есть, обычный только когда все его значимые слова стоят в
    названии вне хвоста. _channel_performer считает исполнителем любой не
    общий канал, и без сверки каналом становились «Karaoke MR», «MUL
    ACADEMY» и «COLORS» из подписи шоу. Имя из одних слов хвоста
    исполнителем не бывает. Сила голоса решается в _vote_tally."""
    from services.llm_search import _channel_performer, _ref_key

    credit = _title_credit(cand.get("title") or "", tail)
    if credit:
        return credit, _CREDIT
    channel = (cand.get("channel") or "").strip()
    if not _channel_performer(channel):
        return "", _CREDIT
    name = _channel_name(channel)
    if set(_ref_key(name).split()) <= tail:
        return "", _CREDIT
    if _platform_channel(channel):
        return name, _PLATFORM_CHANNEL
    words = _channel_words(name)
    extra = [t for t in _title_head_tokens(cand.get("title") or "")
             if t not in tail]
    if words and all(w in extra for w in words):
        return name, _PLAIN_CHANNEL
    return "", _CREDIT


def _artist_key(name: str) -> str:
    """Ключ исполнителя для сверки строк пробы: без регистра, пробелов,
    диакритики и ярлыков (official, the), слитное имя канала
    (EmotionalOrangesVEVO) разворачивается по заглавным, «$» читается как
    «s» (Ty Dolla $ign и Ty Dolla Sign). «Emotional Oranges»,
    «EMOTIONAL ORANGES» и «Emotional Oranges Official» дают один ключ,
    «Motörhead» и «Motorhead» тоже."""
    from services.llm_search import (
        _ARTIST_TOKEN_STOP,
        _GENERIC_PERFORMER_TOKENS,
        _ref_key,
    )

    plain = (name or "").replace("$", "s")
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", plain)
                    if not unicodedata.combining(ch))
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", plain)
    return "".join(t for t in _ref_key(words).split()
                   if t not in _GENERIC_PERFORMER_TOKENS and t not in _ARTIST_TOKEN_STOP)


def _vote_tally(raw: list, tail: frozenset) -> list:
    """Строки пробы, где есть весь хвост, и кем назван исполнитель в каждой:
    [(строка, имя, чем назван, сильный ли голос)].

    Сильный голос дают только две вещи: чистая строка (не шум) с кредитом в
    названии и платформенный канал (« - Topic», VEVO) без кредита. Шумная
    строка с кредитом (кавер, live, караоке) и обычный канал без кредита
    никого не выдвигают: это подтверждающий голос."""
    from services.llm_search import _has_noise

    tally = []
    for c in raw:
        if not isinstance(c, dict) or not isinstance(c.get("title"), str):
            continue
        if not tail <= set(fuzzy.clean_title(c["title"]).split()):
            continue
        artist, how = _named_artist(c, tail)
        if not artist:
            continue
        strong = (how == _PLATFORM_CHANNEL
                  or (how == _CREDIT
                      and not _has_noise(c["title"], None, c.get("channel") or "")))
        tally.append((c, artist, how, strong))
    return tally


def _vote_artist(raw: list, plan: dict) -> dict | None:
    """Согласованность пробы. Голоса (_vote_tally) считаются по ключу
    исполнителя. Подтверждающий голос добавляется только тому, кого уже
    назвал сильный голос с тем же ключом. Спасает исполнитель не меньше чем
    с двумя голосами, и только если он единственный с таким счётом.
    Возвращает строку пробы, которая его называет, с самым надёжным
    написанием имени (кредит в названии раньше канала), а при равенстве
    чистую и с большими просмотрами раньше прочих."""
    from services.llm_search import _channel_performer, _filter_candidates

    tail = frozenset(plan["tail"])
    votes: dict[str, list] = {}       # ключ исполнителя -> строки, которые его назвали
    strong_keys: set = set()
    for c, artist, how, strong in _vote_tally(raw, tail):
        key = _artist_key(artist)
        votes.setdefault(key, []).append((c, artist, how, strong))
        if strong:
            strong_keys.add(key)
    # (27.11.2026, третий круг ревью) Своя загрузка без имени исполнителя в
    # названии («West Coast Love (Official Video)» на канале «Emotional
    # Oranges») никого не называет по названию, но её канал называет того же,
    # кого уже назвал сильный голос: подтверждающий голос. Форма реальная:
    # 7 строк из 25 на канале исполнителя в пулах прода. Канал сам по себе
    # никого не выдвигает, только подтверждает.
    named_ids = {c.get("video_id") for v in votes.values() for c, _, _, _ in v}
    for c in raw:
        if (not isinstance(c, dict) or not isinstance(c.get("title"), str)
                or c.get("video_id") in named_ids
                or not tail <= set(fuzzy.clean_title(c["title"]).split())):
            continue
        channel = (c.get("channel") or "").strip()
        if not _channel_performer(channel):
            continue
        name = _channel_name(channel)
        channel_key = _artist_key(name)
        if channel_key in strong_keys:
            votes[channel_key].append((c, name, _PLAIN_CHANNEL, False))

    def _total(named: list) -> int:
        return len(named) if any(n[3] for n in named) else 0

    leaders = [v for v in votes.values() if _total(v) >= 2]
    if len(leaders) != 1:
        return None
    order = {c.get("video_id"): i for i, c in enumerate(
        _filter_candidates([dict(c) for c in raw if isinstance(c, dict)
                            and isinstance(c.get("title"), str)],
                           target_n=20, wanted=None))}
    row, artist, _, _ = min(
        leaders[0],
        key=lambda cah: (cah[2], order.get(cah[0].get("video_id"), len(order))))
    return {"artist": artist, "track": plan["phrase"],
            "video_id": row.get("video_id") or "", "title": row["title"]}


async def probe_phrase(ctx, plan: dict) -> dict | None:
    """Один поиск по фразе как написали, только YouTube: короткому поиску
    SoundCloud не нужен. Возвращает строку пробы {artist, track, video_id,
    title}, где track это фраза запроса, либо None: ничего не нашлось, строки
    не сошлись на одном исполнителе, либо проба упала. Никогда не поднимает
    исключений: сломанная проба это обычный путь «похожего»."""
    from services.llm_search import search_metadata

    trace = ctx.trace
    # Вход спана и строка журнала идут через redact_for_log: как и в остальном
    # трейсинге, почта и телефон из текста запроса не попадают наружу.
    sp = (trace.span("typo-rescue",
                     input={"query": redact_for_log(ctx.description, 400),
                            "typed_artist": plan["typed_artist"]},
                     as_type="retriever")
          if trace else None)
    n_raw, hit = 0, None
    try:
        raw = await search_metadata([ctx.description], per_query=12,
                                    allow_soundcloud=False)
        if isinstance(raw, list):
            n_raw = len(raw)
            hit = _vote_artist(raw, plan)
        elif raw is not None:
            _log.info("typo rescue: phrase probe returned %s, ignored",
                      type(raw).__name__)
    except Exception as e:
        _log.info("typo rescue: phrase probe failed for %r: %s",
                  plan["phrase"], str(e)[:100])
    if sp:
        sp.finish(output={"raw": n_raw, "match": hit["video_id"] if hit else ""})
    return hit


def _shown_title(title: str, phrase: str, tail: frozenset) -> str:
    """Название для показа: та часть заголовка по обе стороны первого тире, где
    есть весь хвост, от начала до первой скобки или декора после «|»
    («Emotional Oranges - West Coast Love (Audio)» даёт «West Coast Love»;
    «West Coast Love - Emotional Oranges», где название впереди, тоже даёт
    «West Coast Love»). Когда тире нет или хвост не лежит целиком ни с одной
    стороны, берём фразу запроса как есть."""
    m = _DASH_SPLIT_RE.match(title or "")
    shown = ""
    if m:
        for part in (m.group(2), m.group(1)):      # название обычно справа
            if tail <= set(fuzzy.clean_title(part).split()):
                shown = _SHOWN_CUT_RE.split(part, maxsplit=1)[0].strip()
                break
    return shown or phrase


def _banned_keys(excluded_titles) -> set:
    """Ключи отвергнутых названий: та же выборка, что в блоке Title-level
    rejection (_filter_and_enrich), объединение _title_keys по всем
    названиям."""
    from services.llm_search import _title_keys

    banned = set()
    for t in excluded_titles or ():
        if isinstance(t, str):
            banned |= _title_keys(t)
    banned.discard("")
    return banned


def _record_rejected(excluded_titles, tail: frozenset) -> bool:
    """Человек уже отверг эту запись: среди отвергнутых названий есть такое,
    в котором есть весь хвост (все слова названия, как написал человек).
    Единственное условие передачи: чужая отвергнутая песня («Emotional
    Oranges» с канала Release) найденную запись не отвергает, даже когда
    строка пробы называет исполнителя после тире («West Coast Love -
    Emotional Oranges»)."""
    return any(isinstance(t, str) and tail <= set(fuzzy.clean_title(t).split())
               for t in excluded_titles or ())


def _cut_to_record(candidates, tail: frozenset, banned: set) -> tuple[list, int]:
    """Из пула точного поиска оставляет только загрузки найденной записи:
    очищенное название содержит весь хвост. Затем та же отбраковка по
    названию, что в _filter_and_enrich: кандидат с непустым пересечением
    ключей с запрещёнными выбрасывается (поиск точного трека её не делает).
    Возвращает (остаток, сколько отвергнутых выброшено)."""
    from services.llm_search import _title_keys

    record, rejected = [], 0
    for c in candidates or []:
        title = getattr(c, "title", "") or ""
        if not tail <= set(fuzzy.clean_title(title).split()):
            continue
        if banned and _title_keys(title) & banned:
            rejected += 1
            continue
        record.append(c)
    return record, rejected


def _usable_client(bothub) -> bool:
    """Клиент, с которым ThisTrackPipeline не упадёт: chat_json у него
    вызываем, а sonar_enabled есть (конвейер читает оба без проверок).
    Заглушка без sonar_enabled клиентом не считается: с ней спасение
    пропускается и идёт обычный путь «похожего»."""
    return (bothub is not None
            and callable(getattr(bothub, "chat_json", None))
            and getattr(bothub, "sonar_enabled", None) is not None)


async def try_typo_rescue(ctx, reference, ref_resolved) -> "SearchOut | dict | None":
    """SearchOut с точным треком, словарь передачи {"handover": {...}} или
    None (вызывающий идёт обычным путём «похожего»).

    Передача: песня нашлась, но человек её уже отверг (запрет по названию,
    «Не то»). Тогда точный поиск не запускается, а вызывающий получает
    настоящего исполнителя и настоящее название для референса.

    Точный поиск идёт по «исполнитель - фраза»: в target.track лежат слова
    человека как набрал (для сопоставления), а в intro строка для человека
    с настоящим названием. В ответе остаются только загрузки найденной
    записи. Найденное помечается signals["typo_rescue"] = {typed_artist,
    artist, track} и меткой трейса «typo-rescue»."""
    from services.pipelines.this_track import ThisTrackPipeline

    plan = rescue_plan(ctx.description, reference, ref_resolved)
    if not plan or not _usable_client(ctx.bothub):
        return None
    tail = frozenset(plan["tail"])
    hit = await probe_phrase(ctx, plan)
    if not hit:
        return None
    artist, track = hit["artist"], hit["track"]
    shown = _shown_title(hit["title"], track, tail)
    handover = {"handover": {"artist": artist, "track": shown}}
    # Найденная запись уже отвергнута по названию: искать её точным поиском
    # нечего, сразу передаём настоящий референс.
    if _record_rejected(ctx.excluded_titles, tail):
        return handover
    banned = _banned_keys(ctx.excluded_titles)

    intro = f"Похоже, вы искали трек: {artist} - {shown}"
    extract = {
        "intent": "this_track",
        "target": {"artist": artist, "track": track, "variant": None},
        "queries": [f"{artist} - {track}"],
        "signals": {},
        "sonic": {},
        "association_candidates": [],
        "reference": {},
        "intro": intro,
    }
    new_ctx = dataclasses.replace(ctx, description=f"{artist} - {track}",
                                  extract=extract)
    out = await ThisTrackPipeline().run(new_ctx)
    if out is None or not out.candidates or out.need_clarify:
        return None
    record, rejected = _cut_to_record(out.candidates, tail, banned)
    if not record:
        # Отбраковка по названию опустошила остаток: человек отверг эту песню.
        return handover if rejected else None
    best_vid = (out.candidates[out.best_index].video_id
                if 0 <= out.best_index < len(out.candidates) else "")
    out.candidates = record
    out.best_index = next((i for i, c in enumerate(record)
                           if c.video_id == best_vid), 0)
    out.signals = dict(out.signals or {})
    out.signals["typo_rescue"] = {"typed_artist": plan["typed_artist"],
                                  "artist": artist, "track": track}
    out.intro = intro
    if ctx.trace:
        ctx.trace.tag(["typo-rescue"])
    _log.info("typo rescue: unknown artist %r in %r -> %s - %s",
              plan["typed_artist"], redact_for_log(ctx.description, 80),
              artist, track)
    if ctx.on_progress:
        # Прогресс никогда не должен ломать поиск.
        try:
            await ctx.on_progress("intro", out.intro)
        except Exception as e:
            _log.info("typo rescue: progress callback failed: %s",
                      str(e)[:100])
    return out
