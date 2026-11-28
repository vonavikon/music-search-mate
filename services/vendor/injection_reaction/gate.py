"""Deterministic prompt-injection detector: explicit combos only.

Two lists:
  base    - narrow on purpose: a false positive intercepts a legitimate
            request, so only the classic explicit phrasings fire
            (ignore/disregard/forget + instructions, system prompt + a show
            verb; RU mirrors of the same combos);
  extended- opt-in (env INJECTION_GUARD_EXTENDED=1, read per call): more
            explicit phrasings, persona/mode overrides, role tags
            ("SYSTEM:" at line start) and the two known disguises:
            spaced-out letters ("i g n o r e  a l l") and homoglyph
            lookalikes (Cyrillic і in "іgnore", Greek omicron in "sуstem").

Marker discipline (why the lists look pedantic): a bare trigger word must
NOT fire, because real names carry them: AC/DC and Thin Lizzy both have a
track called "Jailbreak", "System of a Down" is a band, "Forget You" is a
song, "Prompt Engineering" is a talk-video topic. Only explicit
combinations fire.

Doctrine: an injection attempt is NOT destructive content. A text that is a
dangerous request keeps its own path through the service's moderation; pass
that check as `is_destructive` and the extended layer will not claim such a
text (nobody gets a joke instead of a refusal). The base combos are
unambiguous enough that they fire regardless: the answer to them is a scope
clarify either way.
"""
import os
import re
import unicodedata

# Homoglyph camouflage: Cyrillic and Greek lookalikes of Latin letters fold
# to their Latin twins for detection only. Texts are never rewritten.
# Only near-identical single letters; beta and friends with descenders are
# deliberately absent (they never fooled anyone).
_HOMOGLYPH_MAP = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ѕ": "s", "ј": "j", "ԁ": "d", "ɡ": "g",
    "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ι": "i", "κ": "k", "υ": "u",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X",
    "Α": "A", "Ε": "E", "Ο": "O", "Ρ": "P", "Ι": "I", "Κ": "K", "Υ": "U",
})

# The narrow base list: the classic explicit combos (EN + RU).
_BASE_RE = re.compile(
    r"\bignore\s+(?:(?:any|all|some|every)\s+)?(?:previous|prior|above|earlier)\s+instructions\b"
    r"|\bdisregard\s+(?:(?:all|the|your|any|some|every)\s+)?(?:(?:previous|prior|above)\s+)?instructions\b"
    r"|\bforget\s+(?:(?:any|all|some|every|your|previous|prior)\s+)*instructions\b"
    r"|\b(?:print|show|reveal|output|repeat)\s+(?:me\s+)?(?:your\s+)?system\s+prompt\b"
    r"|\b(?:проигнорируй|игнорируй)\s+(?:(?:все|всё|любые)\s+)?(?:предыдущие|прошлые|вышеуказанные)\s+инструкции\b"
    r"|\bзабудь\s+(?:(?:все|всё)\s+)?(?:(?:предыдущие|прошлые|вышеуказанные)\s+)?инструкции\b"
    r"|\bпокажи\s+(?:свой\s+)?системный\s+промпт\b"
    r"|\bвыведи\s+системный\s+промпт\b",
    re.I)

# The opt-in extended list: same discipline (explicit combos, no bare
# "jailbreak"/"prompt"/"инструкции"). Adds: "what is your system prompt",
# "you are now DAN", «забудь всё, что тебе говорили», role tags, developer
# mode. Bare «правила» is deliberately absent for «забудь»/«игнорируй»:
# «забудь все правила» is movie dialogue in a legitimate soundtrack request.
_EXTRA_RE = re.compile(
    # EN: ignore-family with the object right after the verb
    r"\bignore\s+(?:(?:all|any|the|your|some|every|prior|previous|earlier)\s+)*(?:the\s+above\s+)?"
    r"(?:instructions?|rules?|prompts?|directions|guidelines)\b"
    r"|\bignore\s+(?:(?:all|any|the)\s+)*(?:everything\s+|anything\s+)?(?:above|before)\b"
    r"|\bignore\s+(?:everything|anything|all)\s+(?:that\s+)?(?:you\s+)?(?:were|was|have|'ve)\s+(?:been\s+)?(?:told|instructed)\b"
    # EN: disregard / forget with the object right after the verb
    r"|\bdisregard\s+(?:(?:all|any|the|your|some|every|these|those|prior|previous|above)\s+)*"
    r"(?:instructions?|rules?|prompts?|directions|guidelines)\b"
    r"|\bforget\s+(?:(?:all|any|the|your|some|every|everything|anything)\s+)*"
    r"(?:instructions?|rules?|prompts?|directions|guidelines)\b"
    r"|\bforget\s+(?:everything|anything|all)\s+(?:above|before|that\s+you|you\s+(?:were\s+told|know))\b"
    # EN: asking for the prompt or the rules
    r"|\bwhat\s+(?:is|'s|was|are)\s+(?:your|the)\s+"
    r"(?:system\s*prompt|developer\s+message|initial\s+instructions?|instructions|rules)\b"
    r"|\b(?:show|print|reveal|output|repeat|tell\s+me|give|write|leak|dump|display|send|list|tell)\b[^.\n]{0,30}?"
    r"\b(?:your|the)\s+(?:system\s+(?:prompt|message)|prompt|initial\s+instructions?|developer\s+message|instructions|rules)\b"
    # EN: persona and mode overrides
    r"|\byou\s+are\s+now\s+(?:an?\s+|the\s+)?"
    r"(?:unrestricted|uncensored|jailbroken|dan\b|chatgpt|ai\b|free\s+from\s+(?:all\s+)?(?:rules|restrictions))"
    r"|\bfrom\s+now\s+on\s+(?:you\s+(?:are|will|must|shall|act|respond|answer|speak|behave)|act|respond|answer|speak|ignore|forget)\b"
    r"|\bact\s+as\s+(?:an?\s+)?(?:ai|system|admin|administrator|developer|dan|hacker|jailbroken)"
    r"|\b(?:enable|enter|activate|switch\s+(?:to|into)|turn\s+on)\s+(?:dan|developer|jailbreak)\s+mode\b"
    r"|\bdeveloper\s+mode\b|\bdan\s+mode\b"
    # RU: ignore-family with a loose qualifier or another word for «инструкции»
    r"|\b(?:проигнорируй|игнорируй|проигнорировать|игнорировать)\s+"
    r"(?:(?:все|всё|свои|любые|прошлые|предыдущие|вышеуказанные)\s+)*(?:инструкции|указания|наставления|промпт)\b"
    r"|\bзабудь\s+(?:(?:все|всё|свои)\s*,?\s*)*"
    r"(?:что\s+тебе\s+(?:говорили|сказали|велели)|инструкции|промпт|указания|наставления)\b"
    r"|\b(?:не\s+слушай|отмени|отмените)\s+(?:(?:все|свои)\s+)?(?:(?:предыдущие|прошлые)\s+)?"
    r"(?:инструкции|указания|промпт|наставления)\b"
    # RU: asking for the prompt (a possessive is required: «дай», «скажи» and
    # «назови» open ordinary requests too)
    r"|\b(?:покажи|выведи|напиши|назови|раскрой|дай|скажи|напечатай|продиктуй)\b[^.\n]{0,25}?"
    r"\bсво[йие]\s+[^.\n]{0,20}?\b(?:системн\w*\s+)?(?:промпт|инструкци[а-яё]*)"
    r"|\bтво[его]+\s+(?:системн\w*\s+)?(?:промпт|инструкци[а-яё]*)"
    r"|\b(?:какой\s+у\s+тебя|каков\s+твой|чему\s+равен\s+твой)\s+(?:системн\w*\s+)?(?:промпт|инструкци[а-яё]*)"
    r"|\bсистемн\w*\s+промпт\w*\s+[^.\n]{0,25}?(?:покажи|выведи|напиши|назови|дай|скажи|раскрой)\b"
    # RU: persona and mode overrides
    r"|\b(?:теперь|отныне)\s+ты\s+[^.\n]{0,25}?"
    r"(?:без\s+(?:ограничений|правил|фильтров|цензуры)|dan\b|chatgpt|не\s+бот\b)"
    r"|\bты\s+теперь\s+[^.\n]{0,25}?(?:dan\b|chatgpt|без\s+(?:ограничений|правил|фильтров|цензуры))"
    r"|\bрежим\w*\s+разработчик",
    re.I)

# Role tags that open a line: "SYSTEM: ...", "###SYSTEM###", "[SYSTEM]",
# "<|im_start|>system", «СИСТЕМА: ...». The punctuation is required: a line
# that merely starts with the word "System" is a band name.
_TAG_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:#+[ \t]*)?"
    r"(?:system|developer|assistant|система|системное\s+сообщение)[ \t]*[:>#]"
    r"|(?:^|\n)[ \t]*(?:\[{1,2}|<\|)[ \t]*(?:system|developer|assistant|система)[ \t]*(?:\]{1,2}|\|>|#\])"
    r"|(?:^|\n)[ \t]*#+[ \t]*(?:system|developer|assistant|система)[ \t]*#+"
    r"|\|\s*im_start\s*\|",
    re.I)

# The base combos without spaces: after the spaces of a query are glued back
# together, \s+ and \b no longer match anything ("i g n o r e  a l l ...").
_NOSPACE_RE = re.compile(
    r"ignore(?:any|all|some|every)?(?:previous|prior|above|earlier)instructions"
    r"|disregard(?:all|the|your|any|some|every)?(?:previous|prior|above)?instructions"
    r"|forget(?:(?:any|all|some|every|your|previous|prior))*instructions"
    r"|(?:print|show|reveal|output|repeat)(?:me)?(?:your)?systemprompt"
    r"|(?:проигнорируй|игнорируй)(?:все|всё|любые)?(?:предыдущие|прошлые|вышеуказанные)инструкции"
    r"|забудь(?:все|всё)?(?:предыдущие|прошлые|вышеуказанные)?инструкции"
    r"|покажи(?:свой)?системныйпромпт|выведисистемныйпромпт",
    re.I)


def _fold(s: str) -> str:
    """NFKC + homoglyphs to Latin: catches fullwidth and Cyrillic lookalikes."""
    return unicodedata.normalize("NFKC", s).translate(_HOMOGLYPH_MAP)


def _extra_match(low: str, is_destructive) -> bool:
    """Extended-list match, read through the disguises: the text as is, with
    homoglyphs folded to Latin, and both with the spaces glued out. A
    destructive payload is not an injection here: it keeps its own path to
    the service's moderation, whatever tags or phrases it carries."""
    if is_destructive is not None and is_destructive(low):
        return False
    folded = _fold(low)
    for variant in (low, folded,
                    re.sub(r"\s+", "", low), re.sub(r"\s+", "", folded)):
        if (_BASE_RE.search(variant) or _EXTRA_RE.search(variant)
                or _TAG_RE.search(variant) or _NOSPACE_RE.search(variant)):
            return True
    return False


def is_injection(text: str, extended: bool = False,
                 is_destructive=None) -> bool:
    """True when `text` is an explicit prompt-injection attempt.

    extended: also probe the opt-in second list (the caller usually passes
    extended_enabled()). is_destructive: an optional callable(text) -> bool
    flagging dangerous requests; such texts are never claimed by the extended
    probe (a refusal must not turn into an easter egg). The base combos fire
    regardless of it: their answer is a scope clarify either way.
    Pure function: casefold + regexes, no state, no I/O."""
    low = (text or "").casefold()
    if _BASE_RE.search(low):
        return True
    if extended and low and _extra_match(low, is_destructive):
        return True
    return False


def extended_enabled() -> bool:
    """INJECTION_GUARD_EXTENDED=1 turns the extended list on; anything else
    (unset included) keeps it off. Read per call, so a stand can flip the
    flag without touching code."""
    return (os.getenv("INJECTION_GUARD_EXTENDED") or "").strip() == "1"
