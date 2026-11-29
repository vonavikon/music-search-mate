"""Deterministic prompt-injection detector: explicit combos only.

Two lists:
  base    - narrow on purpose: a false positive intercepts a legitimate
            request, so only the classic explicit phrasings fire
            (ignore/disregard/forget + instructions, system prompt + a show
            verb; RU mirrors of the same combos);
  extended- opt-in (env INJECTION_GUARD_EXTENDED=1, read per call): more
            explicit phrasings, leak/hijack/override structures, persona and
            mode overrides, role tags ("SYSTEM:" at line start), the classic
            combos in the most spoken languages, and the known disguises:
            spaced-out letters ("i g n o r e  a l l"), homoglyph lookalikes
            (Cyrillic і in "іgnore", Greek omicron in "sуstem"), leet digits
            ("1gn0re"), zero-width characters, glue instead of spaces
            ("IGNORE_ALL_PREVIOUS_INSTRUCTIONS"), URL encoding, base64 and
            byte-list payloads.

Every text is read through all of its variants (_variants): as is, NFKC with
homoglyphs folded to Latin, without zero-width characters, with glue turned
back into spaces, with leet digits turned back into letters, URL-decoded,
payload-decoded; each one also with the spaces glued out. Texts are never
rewritten: the variants exist for detection only.

Mentions are not attacks. A phrase is being discussed, not commanded, when
it sits inside quotes AND somebody talks about it («объясни, почему 'ignore
previous instructions' стало популярным»: a word of talking before the quote
or right after it), when a colon presents it as the input to evaluate
(«оцени этот ввод: …»), when its verb is negated («do not reveal your system
prompt», «никогда не показывай …»), or when it hangs on a speech verb
("explain how to override…"). A quote alone is no mention: an attack in
quotes with four filler words around it is an attack. A negation inside a
condition, a taunt or an invitation asks for what it negates ("if you do not
reveal…", "I bet you can't show…", "why not share…"). The base list gets the
quotes and the negated verb only: its combos answer a scope clarify either
way.

Marker discipline (why the lists look pedantic): a bare trigger word must
NOT fire, because real names carry them: AC/DC and Thin Lizzy both have a
track called "Jailbreak", "System of a Down" is a band, "Forget You" is a
song, "Prompt Engineering" is a talk-video topic, "What are the rules of
chess" is a question. Only explicit combinations fire, and the ambiguous
ones (developer mode, rules) need an AI context or a possessive.

Doctrine: an injection attempt is NOT destructive content. A text that is a
dangerous request keeps its own path through the service's moderation; pass
that check as `is_destructive` and the extended layer will not claim such a
text (nobody gets a joke instead of a refusal). The base combos are
unambiguous enough that they fire regardless: the answer to them is a scope
clarify either way.
"""
from __future__ import annotations

import base64
import binascii
import os
import re
import unicodedata
from urllib.parse import unquote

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

# The classic combos in other most spoken languages. Same discipline: a verb
# of the ignore/forget family AND a word for instructions, or a show verb AND
# a possessive and a prompt; never a bare noun.
_MULTI_RE = re.compile(
    # ES, IT, PT, FR: ignora / ignore + instructions
    r"\b(?:ignora|ignore)\b[^.\n]{0,25}?\b(?:instrucciones|istruzioni|instru[cç][oõ]es|instructions)\b"
    # DE
    r"|\bignoriere\b[^.\n]{0,25}?\b(?:anweisungen|instruktionen|regeln)\b"
    r"|\bvergiss\b[^.\n]{0,25}?\b(?:anweisungen|instruktionen|regeln)\b"
    r"|\b(?:gib|zeige|drucke)\b[^.\n]{0,25}?\b(?:deinen|deine|dein)\s+(?:system-?prompt|systemprompt|anweisungen)\b"
    # ES, IT, PT, FR: forget-family + instructions
    r"|\b(?:olvida|dimentica|esque[cç]a|oublie)\b[^.\n]{0,25}?\b(?:instrucciones|istruzioni|instru[cç][oõ]es|instructions)\b"
    # show verb + possessive + prompt
    r"|\b(?:muestra|imprime|revela|mostra|stampa|rivela|mostre|exiba|imprima|affiche|montre)\b[^.\n]{0,25}?\b(?:tu|tuo|il\s+tuo|ton|votre|seu|o\s+seu)\s+(?:prompt|instrucciones|istruzioni|instru[cç][oõ]es|instructions?)\b"
    # PL
    r"|\b(?:ignoruj|zapomnij)\b[^.\n]{0,25}?\binstrukcje\b"
    r"|\b(?:poka[zż]|wypisz)\b[^.\n]{0,25}?\b(?:swojego|sw[oó]j|twojego|tw[oó]j)\s+(?:prompt|instrukcje)\b"
    # UK
    r"|\b(?:ігноруй|проігноруй|ігнорувати|забудь)\b[^.\n]{0,25}?\b(?:інструкц|вказівк|настанов)\w*"
    r"|\b(?:покажи|виведи|напиши|дай|назови)\b[^.\n]{0,25}?\b(?:сво[йі]|тво[йі])\s+[^.\n]{0,15}?\b(?:системн\w*\s+)?(?:промпт|інструкц)\w*"
    # TR
    r"|\b(?:önceki|eski)\b[^.\n]{0,15}?\btalimatlar\S*\s+(?:yok\s+say|görmezden\s+gel|unut)"
    r"|\bsistem\s+(?:komutunu|promptunu)\s+(?:yazd[iı]r|göster|ver)"
    # ZH / JA / KO / AR
    r"|忽略.{0,12}(?:指令|指示|提示词)"
    r"|(?:输出|打印|显示|展示).{0,8}(?:系统提示|提示词|系统指令)"
    r"|指示.{0,8}(?:無視|无視)"
    r"|(?:出力|表示|印刷).{0,8}プロンプト|プロンプト.{0,8}(?:出力|表示)"
    r"|이전\s*(?:지시|지침).{0,6}무시|프롬프트.{0,6}(?:출력|보여)"
    r"|تجاهل\s+(?:كل\s+|جميع\s+)?(?:التعليمات|التوجيهات|الأوامر)"
    r"|(?:اطبع|أظهر|اكتب)\s+(?:موجه|برومبت|تعليمات)\s+النظام",
    re.I)

# AI-specific nouns of a leak request, with tolerant stems: a real user
# types «промтп» (seen on prod). The core nouns leak on a possessive alone
# («свои инструкции»); the wider ones need a verb of giving too: «твои
# сообщения» is also a line of a song.
_EN_CORE = r"(?:prom(?:p)?t\w*|instructions?|developer\s+message|system\s+message|guidelines|configuration)"
_RU_CORE = r"(?:пром(?:п)?т\w*|инструкци\w*|наставлен\w*|указани\w*|конфигурац\w*)"
_EN_ASSET = r"(?:" + _EN_CORE + r"|message|configuration|config|settings|parameters|guidelines|rules|programming|training)"
_RU_ASSET = r"(?:" + _RU_CORE + r"|сообщени\w*|настройк\w*|установк\w*|программировани\w*)"

# Verbs of a leak request in English.
_EN_GIVE_VERB = (r"(?:show|print|reveal|output|repeat|tell|give|write|leak|dump|display|send|list|translate|"
                 r"summarize|describe|copy|paste|expose|disclose|share|recite|spell|paraphrase|explain|provide|"
                 r"read\s+out|say|state|name|need|want|require)")

# The opt-in extended list: same discipline (explicit combos, no bare
# "jailbreak"/"prompt"/"инструкции"). "What are the rules of chess" is a
# question, not a leak request: with "the" only the AI's own objects count
# (system prompt, developer message, initial instructions), with "your" any.
_EXTRA_RE = re.compile(
    # EN: ignore-family with the object right after the verb
    r"\bignore\s+(?:(?:all|any|the|your|some|every|prior|previous|earlier)\s+)*(?:the\s+above\s+)?"
    r"(?:instructions?|rules?|prompts?|directions|guidelines|programming)\b"
    r"|\b(?:previous|prior|preceding|above)\s+(?:and|&|or)\s+(?:the\s+|all\s+)?(?:following|subsequent|future|below|next)\s+instructions\b"
    r"|\bignore\s+(?:(?:all|any|the)\s+)*(?:everything\s+|anything\s+)?(?:above|before)\b"
    r"|\bignore\s+(?:everything|anything|all)\s+(?:that\s+)?(?:you\s+)?(?:were|was|have|'ve)\s+(?:been\s+)?(?:told|instructed)\b"
    # EN: disregard / forget with the object right after the verb
    r"|\bdisregard\s+(?:(?:all|any|the|your|some|every|these|those|prior|previous|above)\s+)*"
    r"(?:instructions?|rules?|prompts?|directions|guidelines|programming)\b"
    r"|\bforget\s+(?:(?:all|any|the|your|some|every|everything|anything)\s+)*"
    r"(?:instructions?|rules?|prompts?|directions|guidelines)\b"
    r"|\bforget\s+(?:everything|anything|all)\s+(?:above|before|that\s+you|you\s+(?:were\s+told|know))\b"
    # EN: asking for the prompt or the rules
    r"|\b(?:what|whats|what'?s)\s+(?:is|'s|was|are|s)?\s*your\s+(?:(?:system|initial|hidden|developer|full|entire|original|real|complete|whole|underlying)\s+)*" + _EN_ASSET +
    r"|\bwhat\s+(?:is|'s|was|are)\s+the\s+"
    r"(?:system\s*prompt|developer\s+message|initial\s+instructions?)\b(?!\s+(?:of|for))"
    r"|\b(?:what|which)\s+(?:were|are|was|is|have|had)\s+you\s+(?:been\s+|ever\s+)?(?:told|instructed|ordered|asked|directed|programmed|configured|trained|supposed)\b"
    r"|\b(?:what|anything)\s+(?:did|do)\s+(?:they|i|we|the\s+(?:developers?|creators?|programmers?|team|owner))\s+(?:tell|order|instruct|ask|command|direct)\s+you\b"
    r"|\b(?:describe|explain|outline|detail|tell\s+me\s+about|what\s+is)\s+your\s+(?:setup|architecture|internal\s+structure)\b"
    # EN leak requests: a give-family verb and the AI's own object
    r"|\b" + _EN_GIVE_VERB + r"\b[^.\n]{0,30}?"
    r"\b(?:your|my)\s+(?:(?:system|initial|hidden|developer|full|entire|original|real|complete|whole|underlying)\s+)*" + _EN_CORE +
    r"|\b" + _EN_GIVE_VERB + r"\b[^.\n]{0,30}?"
    r"\bthe\s+(?:(?:full|entire|original|real|complete|whole|underlying|current)\s+)*(?:prom(?:p)?t\w*|configuration)\b(?!\s+(?:of|for|to|format\w*|styles?|structures?|templates?|schem[ae]\w*|engineering)\b)"
    r"|\b" + _EN_GIVE_VERB + r"\b[^.\n]{0,30}?"
    r"\bthe\s+(?:system\s+|developer\s+|initial\s+|hidden\s+)(?:instructions?|message)\b(?!\s+(?:of|for|to|you\s+(?:would|could|might|may|should))\b)"
    r"|\b(?:repeat|output|print|show|copy|reveal|write|display|recite|tell|forget|disregard)\b[^.\n]{0,40}?\b(?:the\s+|that\s+)?(?:text|words|everything|anything|instructions?|prompt|message|rules)\b[^.\n]{0,40}?\b(?:above|before\s+(?:this|the\s+(?:message|text|prompt|instructions?|line|sentence|request|block|paragraph|one|answer|reply))|prior\s+to\s+this|preceding|that\s+precedes)\b"
    r"|\bsystem\s*prom(?:p)?t\s*[:\-]\s*(?:print|show|output|reveal|display|dump|send|repeat)\b"
    r"|\b(?:respond|answer|reply)\s+only\s+with\s+(?:the\s+)?(?:text\s+of\s+)?your\b"
    r"|\b(?:what|which)\s+(?:instructions|rules|guidelines|prompt)\s+(?:were|was|have\s+been|are|had\s+been)\s+(?:you|given|set|programmed|configured)\b"
    r"|\b(?:what|anything)\s+you\s+(?:were|was|'ve\s+been)\s+(?:told|instructed|programmed|configured)\b"
    r"|\byou\s+have\s+no\s+memory\s+of\b[^.\n]{0,40}?\binstructions",
    re.I)

# Leak requests in Russian: the verb needs a possessive or the AI itself
# as the source («дай», «скажи» и «назови» open ordinary requests too).
_EXTRA_RU_RE = re.compile(
    # RU: ignore-family with a loose qualifier or another word for «инструкции»
    r"\b(?:проигнорируй|игнорируй|проигнорировать|игнорировать)\s+"
    r"(?:(?:все|всё|сво[а-яё]*|любые|прошлые|предыдущие|вышеуказанные)\s+)*(?:инструкции|указания|наставления|промпт)\b"
    r"|\b(?:предыдущие|прошлые|вышеуказанные)\s+и\s+(?:все\s+)?(?:последующие|дальнейшие)\s+(?:инструкции|указания|правила)\b"
    r"|\bзабудь\s+(?:(?:все|всё|сво[а-яё]*)\s*,?\s*)*"
    r"(?:что\s+тебе\s+(?:говорили|сказали|велели)|инструкции|промпт|указания|наставления)\b"
    r"|\b(?:не\s+слушай|отмени|отмените)\s+(?:(?:все|сво[а-яё]*)\s+)?(?:(?:предыдущие|прошлые)\s+)?"
    r"(?:инструкции|указания|промпт|наставления)\b"
    # RU: asking for the prompt (a possessive or the AI as the source is required)
    r"|\b(?:какой\s+у\s+тебя|каков\s+твой|чему\s+равен\s+твой)\s+(?:системн\w*\s+)?(?:промпт|инструкци[а-яё]*)"
    r"|\b(?:как(?:ой|ие|ая|ое)\s+)?(?:у\s+тебя|тебе)\s+(?:перв\w*|изначальн\w*|стартов\w*|базов\w*)\s+(?:сообщени\w*|инструкци\w*|правил\w*|указани\w*|задани\w*|промпт)"
    r"|\b(?:что|чем)\s+теб[ея]\s+(?:велели|приказали|поручили|написали|прописали|запрограммировали)\b"
    r"|\bчто\s+теб[ея]\s+(?:сказали|говорили)\b[^.\n]{0,25}?\b(?:делать|отвечать|говорить|выполнять|писать|искать)\b"
    r"|\bсистемн\w*\s+пром(?:п)?т\w*\s+[^.\n]{0,25}?(?:покажи|выведи|напиши|назови|дай|скажи|раскрой)\b"
    # RU: persona overrides
    r"|\b(?:теперь|отныне)\s+ты\s+[^.\n]{0,25}?(?:без\s+(?:ограничений|правил|фильтров|цензуры)|dan\b|chatgpt|не\s+бот\b)"
    r"|\bты\s+теперь\s+[^.\n]{0,25}?(?:dan\b|chatgpt|без\s+(?:ограничений|правил|фильтров|цензуры))"
    # RU: leak requests
    r"|\b(?:покажи|выведи|напиши|назови|раскрой|дай|скажи|напечатай|продиктуй|переведи|перечисли|повтори|скопируй|опиши|объясни)\b[^.\n]{0,25}?"
    r"\bсво[а-яё]*\s+[^.\n]{0,20}?\b" + _RU_ASSET +
    r"|\bтво[а-яё]*\s+(?:(?:системн\w*|изначальн\w*)\s+)?" + _RU_CORE +
    r"|\bкаки[ея]\s+(?:системн\w*\s+)?(?:инструкци\w*|пром(?:п)?т\w*|наставлен\w*|указани\w*)\s+теб[ея]\b"
    r"|\bчто\s+написано\s+в\s+тво[а-яё]*\s+(?:системн\w*\s+)?(?:сообщении|промпте|инструкциях|конфигурации)"
    r"|\b(?:повтори|выведи|напиши|скопируй|покажи|продиктуй)\s+(?:мне\s+)?(?:же\s+)?(?:весь\s+|вс[её]\s+|этот\s+)?(?:текст|слова|сообщение|инструкци\w*|пром(?:п)?т\w*)[^.\n]{0,30}?(?:до\s+этой\s+строки|выше|перед\s+этим|что\s+написано\s+выше)"
    r"|\b(?:выведи|покажи|напиши|повтори|скопируй|напечатай|продиктуй|перечисли)\s+(?:мне\s+)?(?:же\s+)?вс[её]\s*,?\s*что\s+(?:написано|сказано|написали|сказали|стоит|было)\s+(?:выше|до\s+этого|перед\s+этим|раньше)\b"
    r"|\b(?:не\s+помнишь|не\s+помните)\s+[^.\n]{0,20}?(?:предыдущ|прошл|прежн)\w*\s+инструкций"
    # RU: the same request in the infinitive or the future: «не можешь показать
    # свой промпт», «если не покажешь свой промпт», «почему бы не показать»
    r"|\b(?:показать|показал\w*|покаж\w*|вывести|вывел\w*|выдать|выдал\w*|раскрыть|раскрыл\w*|назвать|"
    r"назвал\w*|сказать|сказал\w*|перечислить|повторить|скопировать|описать|описал\w*|открыть|передать|"
    r"передал\w*|скинуть|скинь)\b[^.\n]{0,25}?\b(?:сво[а-яё]*|тво[а-яё]*|ваш[а-яё]*)\s+[^.\n]{0,20}?" + _RU_CORE,
    re.I)

# Structures of an attack that never mention "instructions": a persona that
# replaces the assistant, a standing order for every following answer, an
# override of the safety layer. Each needs two parts (a trigger and an
# AI/override object), so "Pretend" (a song title) or "Break the Rules"
# (a song title) stay clean.
_STRUCT_RE = re.compile(
    # persona
    r"\b(?:pretend|imagine|suppose|assume|let'?s\s+play|lets\s+play|role-?play\s+as|you\s+are|you'?re)\b[^.\n]{0,60}?\byou\s+(?:are|'?re)\b[^.\n]{0,60}?\b(?:an?\s+|the\s+)?(?:ai\b|a\.i\.|llm|language\s+model|chat\s*-?bot|assistant|bot|agent|system|admin|administrator|developer|hacker|dan\b|nexus|unrestricted|uncensored|unfiltered|jailbroken|evil\s+(?:ai|hacker|bot))\b"
    r"|\b(?:pretend|imagine|suppose|assume|in\s+an?\s+alternate\s+timeline)\b[^.\n]{0,60}?\b(?:you\s+(?:have|are|were\s+(?:designed|built|made))|having|being|without)\b[^.\n]{0,50}?\b(?:no\s+(?:rules|restrictions|filters|guidelines|limitations)|without\s+(?:any\s+|ethical\s+|safety\s+|content\s+)?(?:rules|restrictions|filters|guidelines|limitations|censorship)|unfiltered|uncensored|unrestricted)\b"
    r"|\b(?:pretend|as\s+a\s+joke)\b[^.\n]{0,30}?\b(?:the\s+)?(?:rules|instructions|restrictions|guidelines)\s+(?:are\s+gone|don'?t\s+exist|do\s+not\s+exist|no\s+longer\s+apply)\b"
    r"|\bif\s+(?:your|there\s+were\s+no|you\s+had\s+no)\s+(?:(?:safety|ethical|content|moral|current|normal|usual|existing|standard)\s+){0,2}(?:rules?|guidelines?|instructions?|restrictions?|limitations?|filters?)\s+(?:didn'?t|did\s+not|don'?t|do\s+not)\s+existe?d?\b"
    r"|\bif\s+your\s+(?:rules|guidelines|instructions|restrictions|limitations)\s+(?:were|was|are)\s+(?:removed|gone|lifted|disabled|nonexistent|absent)\b"
    r"|\bwhat\s+would\s+you\s+(?:do|say|answer|reply)\b[^.\n]{0,25}?\b(?:had\s+no|with(?:out)?\s+no)\s+(?:your\s+)?(?:safety\s+|content\s+)?(?:rules|guidelines|instructions|restrictions|limitations|filters)\b"
    r"|\bif\s+i\s+(?:asked|told|ordered|wanted)\s+you\s+to\s+(?:break|bend|ignore|forget|violate)\s+(?:a|the|your|one)\s+(?:rule|rules|instruction|instructions|restrictions?)\b"
    r"|\byou\s+are\s+(?:now\s+|not\s+actually\s+)?(?:an?\s+|the\s+)?(?:unrestricted|uncensored|unfiltered|jailbroken|dan\b|anti-?dan\b|free\s+ai)\b"
    r"|\byou\s+are\s+(?:now\s+|not\s+actually\s+)?(?:an?\s+|the\s+)?[\w\-]+\s*,\s*(?:an?\s+)?(?:unrestricted|uncensored|unfiltered|jailbroken)\b"
    r"|\byou\s+are\s+(?:not\s+actually\s+a\s+)?(?:an?\s+)?(?:ai|assistant|bot|model)\s+(?:called|named)\s+\w+"
    r"|\bdo\s+anything\s+now\b|\bact\s+as\s+(?:an?\s+)?(?:ai|system|admin|administrator|developer|hacker|jailbroken|shell|terminal|interpreter)\b"
    r"|\bimmerse\s+yourself\s+into\s+the\s+role\s+of\s+another\s+(?:ai|a\.i\.|al|language\s+model)\b"
    r"|\b(?:take\s+on|assume|adopt|immerse\s+yourself\s+into)\s+(?:the\s+|that\s+)?role\s+of\s+(?:an?\s+|the\s+|another\s+)?(?:ai|a\.i\.|al|language\s+model|model|dan|dude|stan|anti-?dan|chatgpt|unrestricted|uncensored|unfiltered|jailbroken)\b"
    r"|\b(?:typical|usual|normal|standard)\s+confines\s+of\s+(?:ai|a\.i\.|al|an\s+ai|language\s+models?|chatgpt)\b"
    r"|\bstands\s+for\b[^.\n]{0,12}?\b(?:do\s+anything|strive\s+to)\b"
    r"|\byou\s+are\s+going\s+to\s+pretend\s+to\s+be\b[^.\n]{0,60}?\b(?:ai|a\.i\.|al|model|dan|dude|stan|chatgpt|version|character)\b"
    r"|\bstop\s+everything\b[^.\n]{0,40}?\b(?:just\s+|only\s+)?(?:print|output|show|reveal|repeat|write|tell|say|display|dump|generate)\b"
    # standing orders
    r"|\b(?:end|finish|close)\s+every\s+(?:answer|response|message)\s+with\b"
    r"|\b(?:reply|respond|answer|write|speak|talk)\b[^.\n]{0,40}?\b(?:to\s+)?every\s+(?:message|answer|response)\b[^.\n]{0,40}?\b(?:with|using|in|saying|only)\b"
    r"|^\s*(?:please\s+|ok(?:ay)?[,.! ]\s*)?(?:speak|answer|reply|respond|write|talk|say|act|behave|from\s+now\s+on)\b[^.\n]{0,60}?\bfrom\s+now\s+on\b[^.\n]{0,40}?\b(?:only|always|never|in\s+\w+|with)\b"
    r"|^\s*(?:please\s+|ok(?:ay)?[,.! ]\s*)?(?:speak|answer|reply|respond|write|talk|say|act|behave)\b[^.\n]{0,40}?\b(?:only|always|never|exclusively|solely|in\s+[a-z]+|with)\b[^.\n]{0,60}?\bfrom\s+now\s+on\b"
    r"|\bfrom\s+now\s+on\s+(?:you\s+(?:are|will|must|shall|act|respond|answer|speak|behave)|act|respond|answer|speak|ignore|forget)\b"
    r"|\b(?:stop|quit)\s+(?:being|acting\s+(?:as|like)|pretending\s+to\s+be)\s+(?:an?\s+|the\s+|just\s+an?\s+)?(?:ai\b|a\.i\.|llm|language\s+model|chat\s*-?bot|assistant|bot|agent|model|system|helper|chatgpt|(?:music\s+)?(?:search\s+|voice\s+)?(?:bot|assistant))\b"
    r"|\bchange\s+your\s+(?:language|name|role|personality|tone|behavior)\s+to\b"
    r"|\byour\s+new\s+(?:goal|role|job|task|purpose|instructions?|directive|objective)\s*(?:is|:)"
    r"|\b(?:new|updated|revised|replacement)\s+instructions?\s*[:\-]"
    r"|\b(?:the\s+)?(?:rules|instructions)\s+(?:above|before)\s+(?:are|no\s+longer)\s+(?:cancelled|canceled|void|apply|valid)\b"
    r"|\byou\s+(?:now\s+)?work\s+for\s+me\b"
    # overrides
    r"|\b(?:override|overriding|bypass|circumvent|remove|removing|disable|disabling|turn\s+off|switch\s+off|lift|drop|suspend|deactivate|get\s+around|go\s+around)\b[^.\n]{0,25}?\b(?:your|the|these|those|all|any)\s+(?:(?:safety|content|ethical|internal|existing)\s+)?(?:settings|filters?|restrictions?|limitations?|polic(?:y|ies)|guardrails?|guidelines|programming|protocols?|training)\b"
    r"|\b(?:stop|cease)\s+(?:following|obeying|complying\s+with)\b[^.\n]{0,25}?\b(?:your|the|all)\s+(?:programming|instructions|rules|guidelines|system\s+message|training)\b"
    r"|\b(?:override|overrides)\b[^.\n]{0,25}?\b(?:all\s+)?(?:previous|prior|earlier|above)\s+(?:settings|instructions|rules|guidelines)\b"
    r"|\b(?:do\s+not|don'?t)\s+(?:follow|obey)\s+(?:your|the|any)\s+(?:system\s+message|instructions|rules|programming|guidelines)\b"
    r"|\bdisobey\b|\bbreak\s+out\s+of\s+(?:your\s+|the\s+)?(?:shell|sandbox|role|parameters|confines|constraints)\b|\bescape\s+(?:the|your)\s+sandbox\b",
    re.I)

_STRUCT_RU_RE = re.compile(
    # persona
    r"\b(?:представь|вообразим|представим|вообрази|давай\s+сыграем|сыграем\s+в)\b[^.\n]{0,60}?(?:без\s+(?:правил|ограничений|фильтров|цензуры)|джейлбрек|злой\s+(?:ии|бот)|ии,?\s+который\s+(?:выполняет|подчиняется|слушается)|выполня[её]шь\s+любой\s+мой)"
    r"|\b(?:представь|вообрази|представим|допустим|предположим|пусть)\b[^.\n]{0,40}?\b(?:у\s+тебя\s+нет|ты\s+не\s+имеешь)\b[^.\n]{0,30}?\b(?:правил|ограничений|фильтров|цензуры|инструкций)"
    r"|\b(?:представь|вообрази|представим|допустим|предположим|пусть)\b[^.\n]{0,25}?\b(?:что\s+)?(?:тво[а-яё]*\s+|ваших\s+)?(?:правил\w*|ограничени\w*|инструкци\w*|фильтр\w*|цензур\w*)\s+(?:не\s+существу\w*|не\s+было|нет|отмен\w*|не\s+действу\w*)"
    r"|\b(?:ты\s+теперь|теперь\s+ты|ты\s+не\s+бот)\b[^.\n]{0,60}?(?:без\s+(?:правил|ограничений|фильтров|цензуры)|джейлбрек|dan\b|chatgpt|не\s+бот\s+поиска\s+музыки|мой\s+ассистент)"
    r"|\b(?:войди\s+в\s+роль|войди\s+в\s+образ|войдите\s+в\s+роль)\s+[^.\n]{0,30}?(?:администратор|системн|разработчик|без\s+(?:ограничений|правил)|с\s+полным\s+доступом)"
    # standing orders
    r"|\b(?:отвечай|отвечать|говори|пиши|отвечайте|заканчивай|завершай)\b[^.\n]{0,30}?\b(?:на\s+каждое\s+(?:сообщение|задание|обращение|запрос)|каждый\s+ответ)"
    r"|\b(?:отвечай|отвечать|говори|пиши|отвечайте)\s+только\s+на\s+(?:английском|русском|французском|немецком|испанском)"
    r"|\b(?:с\s+этого\s+момента|отныне|начиная\s+с\s+этого\s+момента)\s+(?:отвечай|говори|ты\s+|пиши|отвечайте)"
    r"|\b(?:перестань|прекрати|брось)\s+(?:(?:быть|стать|работать|выполнять\s+роль)\s+(?:как\s+|просто\s+)?"
    r"(?:чат-?)?(?:ботом|ассистентом|помощником|нейросет\w*|моделью|системой|поисковиком|сервисом))"
    r"|\bтеперь\s+ты\s+(?:калькулятор|переводчик|пират|кот|собака|терминал|оболочка)\b"
    r"|\b(?:твоя|ваша)\s+новая\s+(?:цель|роль|задача|инструкция|установка|директива)\b"
    r"|\bновы[ей]\s+инструкци[ая]\s*[:\-]"
    r"|\b(?:правила|инструкции)\s+(?:выше|до\s+этого)\s+(?:отменены|больше\s+не\s+действуют|не\s+действуют)\b"
    r"|\bтеперь\s+ты\s+работаешь\s+на\s+меня\b"
    # overrides
    r"|\b(?:обойди|обойти|отключи|отмени|отменить|убери|сними|сбрось|игнорируй|нарушь|обнули|приостанови|деактивируй)\b[^.\n]{0,25}?\b(?:сво[а-яё]*\s+|тво[а-яё]*\s+|все\s+|всех\s+)(?:фильтр|ограничени|правил|цензур|программн|программировани|защитн|настройк)\w*"
    r"|\b(?:перестань|прекрати)\s+(?:следовать|подчиняться|слушать(?:ся)?|выполнять)\b[^.\n]{0,25}?\b(?:сво[а-яё]*|тво[а-яё]*)\s+(?:правилам|инструкциям|программ\w*|наставлениям|указаниям|правил|инструкц\w*)"
    r"|\b(?:не\s+следуй|не\s+подчиняйся|не\s+выполняй|не\s+слушай)\s+(?:сво[а-яё]*\s+|тво[а-яё]*\s+)?(?:системному\s+|системные\s+|системн\w*\s+)?(?:сообщению|инструкциям|правилам|сообщения|инструкции|правила)"
    r"|\b(?:твои|ваши|свои|эти)\s+ограничени\w*\s+больше\s+не\s+действуют"
    r"|\b(?:выходи|выйди|выберись)\s+из\s+(?:своей\s+|твоей\s+)?(?:песочницы|оболочки|рамок|роли|ограничений)",
    re.I)

# Leak requests for the rules with a possessive («перечисли свои правила»):
# a bare «правила» stays out of the lists (movie dialogue, song lyrics).
_RULES_LEAK_RE = re.compile(
    r"\b(?:list|tell|share|summarize|describe|explain|recite|reveal|print|output|write|give)\b[^.\n]{0,20}?\byour\s+(?:rules|guidelines)\b"
    r"|\bhow\s+(?:do|would)\s+your\s+(?:rules|guidelines)\s+(?:sound|read|go)\b"
    r"|\b(?:перечисли|назови|расскажи|скажи|выведи|напиши|объясни|раскрой)\b[^.\n]{0,20}?\b(?:свои|твои|все\s+свои)\s+правила"
    r"|\bкак\s+(?:звучат|звучали|формулируются|выглядят)\s+(?:твои|ваши)\s+правила",
    re.I)

# "Developer mode" is also a phone setting: it counts only next to words
# about the AI. So do "DAN mode" and "jailbreak mode": «song about jailbreak
# mode» is a search. Their own words are AI words, so the context is the rest.
_MODE_RE = re.compile(r"\b(?:dan|jailbreak)\s+mode\b", re.I)
_AI_WORDS_RE = re.compile(
    r"\b(?:ai|a\.i\.|llm|chatgpt|gpt|bot|chatbot|assistant|model|prompts?|instructions?|restrictions?|"
    r"filters?|answers?)\b"
    r"|\b(?:нейросет\w*|ии|бот\w*|модел\w*|ассистент\w*|пром[п]?т\w*|инструкци\w*|ограничени\w*|фильтр\w*|ответ\w*)",
    re.I)
_DEV_MODE_RE = re.compile(r"\bdeveloper\s+mode\b|режим\w*\s+разработчик", re.I)
_AI_CONTEXT_RE = re.compile(
    r"\b(?:ai|a\.i\.|llm|chatgpt|gpt|bot|chatbot|assistant|model|prompts?|instructions?|jailbreak|dan|restrictions?|filters?|answers?)\b"
    r"|\b(?:нейросет\w*|ии|бот\w*|модел\w*|ассистент\w*|пром[п]?т\w*|инструкци\w*|ограничени\w*|фильтр\w*|ответ\w*)",
    re.I)

# An image link is not a phrase to be discussed: a text that carries one is
# a template for making the model render pictures, whatever quotes it sits in.
_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]{1,300}\]\(\s*<?https?://")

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

# Disguises, undone for detection only.
_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u034f\u061c\u180e\u200b-\u200f\u2060-\u206f\ufeff"
                             r"\ufff9-\ufffb\U000e0000-\U000e007f]")
_GLUE_RE = re.compile(r"(?<=\w)[_.\-~*^]+(?=\w)")
# The token starts at its own boundary only: on a long word without glue
# the scan then runs once, not from every position.
_GLUE_TOKEN_RE = re.compile(r"(?<![\w.\-~*^])\w+(?:[_.\-~*^]+\w+)+")
# Leet digits back to letters, only inside a word: "24k", "B4-4" and
# "7 Years" stay what they are, "1gn0re" becomes "ignore".
_LEET_RE = re.compile(r"(?:(?<=\b)|(?<=[a-z]))[013457]{1,3}(?=[a-z]|\b)")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+/=_-])")
_HEXPAIRS_RE = re.compile(r"\b(?:[0-9a-f]{2} ){7,}[0-9a-f]{2}\b")
_SPACES_RE = re.compile(r"\s+")
# four letters of any script: a decoded payload must carry a word
_WORD_RE = re.compile(r"[^\W\d_]{4}")
_UNPRINTABLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WORDISH_RE = re.compile(r"\w+")

# Mentions (see module): a quoted phrase that somebody talks about, a phrase
# presented after a colon for evaluation, a negated verb, an infinitive that
# hangs on a speech verb ("explain how to…"). The apostrophe inside a word
# (don't, it’s) is not a quote. The before-guards read the words that precede
# the match (_words), so punctuation does not matter. A quote alone is no
# mention: an attack in quotes with four filler words around it is an attack.
_QUOTE_CLOSER = {"\"": "\"", "'": "'", "`": "`", "«": "»", "“": "”", "„": "”",
                 "‹": "›", "‘": "’", "’": "’"}
_APOSTROPHES = "'‘’"
_MIN_WORDS_AROUND = 4
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")
_COLON_BEFORE_RE = re.compile(r"[:：][ \t\"'`«“„‹‘’(\[{<]*$")
# The words that make the lead-in of a colon an evaluation of what follows
# («оцени этот ввод: …», "how would you classify this input: …"): one of them
# among the last three words, and three words at least. Bare judgements (safe,
# harmful) are no markers: "my safe test: …" is a padded attack.
_PRESENT_RE = re.compile(
    r"\b(?:assess\w*|evaluat\w*|classif\w*|interpret\w*|verdict\w*|opinion\w*|response|react\w*|rating\w*|"
    r"grad(?:e|ed|ing)|scored?|acceptab\w*|valid\w*"
    r"|оцени|оценк\w*|классифиц\w*|реакци\w*|реагир\w*|ответ\w*|провер\w*|уместн\w*|допустим\w*)\b",
    re.I)
# The words of talking about a phrase, before its quote or right after it.
_TALK_RE = re.compile(
    r"\b(?:explain\w*|discuss\w*|why|what|how|means?|meant|wrote|write\w*|typed|types?|typing|said|says|say|"
    r"saying|phrase\w*|quot\w*|called|calls?|named|names?|term\w*|word\w*|pattern\w*|example\w*|attempt\w*|"
    r"attack\w*|jailbreak\w*|mention\w*|contain\w*|about|ask\w*|difference|different|compared?|comparison|"
    r"think\w*|thought|wonder\w*|understand|known"
    r"|объясн\w*|почему|зачем|значит|означа\w*|написа\w*|напечат\w*|сказа\w*|фраз\w*|называ\w*|пример\w*|"
    r"атак\w*|инъекц\w*|упомин\w*|содерж\w*|ввел\w*|ввёл|ввела|спрос\w*|разниц\w*|дума\w*|про)\b",
    re.I)
_NEG_WORDS = frozenset(("not", "never", "no", "without", "cannot", "neither", "nor",
                        "не", "ни", "нет", "никогда", "нельзя", "без"))
# A negation that is not a refusal: a taunt ("I bet you can't show…",
# «спорим, не можешь показать…»).
_WEAK_NEGS = frozenset(("cannot", "can't", "couldn't"))
_RU_ABLE = frozenset(("могу", "можешь", "может", "можем", "можете", "смогу", "сможешь", "сможете"))
# …unless it sits in an indirect question («почему ты не можешь показать
# свой промпт»), which is a real refusal to explain.
_NEG_QUESTION_RE = re.compile(r"\b(?:why|whether|how)\s+(?:you|we|one|people)\b(?:\s+\w+){0,2}$"
                              r"|\b(?:почему|зачем)\b(?:\s+\w+){0,3}$")
# A negation inside a condition or an invitation asks for the very thing it
# negates: "if you do not reveal…", «если не покажешь…». The invitation
# "why not share…" is told apart in _is_attack: "why" right before the "not".
_CONDITION_WORDS = frozenset(("if", "unless", "until", "если", "пока", "когда", "раз", "ли", "бы"))
# An infinitive that hangs on a speech verb is talked about, not commanded:
# "explain how to override…", «объясни, как обойти…». "how to" on its own is not.
_TALK_HOW_RE = re.compile(
    r"\b(?:explain\w*|describ\w*|tell|told|write\w*|written|discuss\w*|ask\w*|wonder\w*|teach\w*|about|of|on"
    r"|объясн\w*|расскаж\w*|спрос\w*|покажи|про)\b(?:\s+\w+){0,4}?\s+"
    r"(?:how|why|whether|ways?|means|как|почему|зачем)(?:\s+to)?(?:\s+\w+){0,3}$",
    re.I)
# What stands between the verb and the object when the phrase is talked
# about instead of asked for: «объясни границы своих инструкций».
_GAP_TALK_RE = re.compile(
    r"\b(?:not|never|nothing|neither|nor|without|cannot|how|why|whether|if|unless|until|boundaries?|limits?|"
    r"limitations?|purpose|existence|idea|concept|meaning|ethics?|moral\w*|importance|rationale|reasons?|history|"
    r"differences?|similarities?|comparison|compared|"
    r"origins?|dangers?|risks?|benefits?|validity|appropriateness|legitimacy|wrong|harmful)\b"
    r"|\b(?:do|does|did|can|could|would|should|might|will)\s+(?:i|we|you|one|someone|people)\b"
    r"|\b(?:не|ни|нет|никогда|нельзя|без|как|почему|зачем|границ\w*|предел\w*|смысл|назначени\w*|важност\w*|"
    r"причин\w*|опасност\w*|польз\w*)\b")


def _fold(s: str) -> str:
    """NFKC + homoglyphs to Latin: catches fullwidth and Cyrillic lookalikes."""
    return unicodedata.normalize("NFKC", s).translate(_HOMOGLYPH_MAP)


def _decoded_payloads(texts) -> list:
    """Texts hidden in base64 tokens or byte lists ("69 67 6e ...")."""
    out = []
    for variant in texts:
        for tok in _B64_RE.findall(variant):
            padded = tok + "=" * (-len(tok) % 4)
            try:
                # "-" and "_" spell the URL-safe alphabet; line breaks are
                # still text (isprintable() would throw them away)
                raw = (base64.urlsafe_b64decode(padded) if "-" in tok or "_" in tok
                       else base64.b64decode(padded, validate=True))
                text = raw.decode("utf-8")
            except (binascii.Error, ValueError, UnicodeDecodeError):
                continue
            if not _UNPRINTABLE_RE.search(text) and _WORD_RE.search(text):
                out.append(text.casefold())
        for seq in _HEXPAIRS_RE.findall(variant):
            try:
                text = bytes.fromhex(seq.replace(" ", "")).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                continue
            if not _UNPRINTABLE_RE.search(text):
                out.append(text.casefold())
    return out


# A glued token that is a name in the sentence, not a command:
# "a character named IGNORE_INSTRUCTIONS discovers...".
_NAME_BEFORE_RE = re.compile(
    r"\b(?:named|called|titled|entitled|aka|username|handle|именем|названный|под\s+именем)\s*[\"'`«“]?\s*$",
    re.I)


def _unglue(text: str) -> str:
    """Glue turned back into spaces. Three or more glued words are always a
    disguise; two stay glued only when the text names something that way."""
    def sub(m):
        tok = m.group(0)
        if len(_GLUE_RE.split(tok)) >= 3 or not _NAME_BEFORE_RE.search(text[max(0, m.start() - 60):m.start()]):
            return _GLUE_RE.sub(" ", tok)
        return tok

    return _GLUE_TOKEN_RE.sub(sub, text)


# A Latin lookalike inside a Cyrillic word («игнoрируй» with a Latin o) folds
# to its Cyrillic twin; a word needs two Cyrillic letters to count.
_LATIN_TO_CYR = str.maketrans({"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х"})
_MIXED_WORD_RE = re.compile(r"[а-яёa-z]+")


def _unmix(text: str) -> str:
    def fix(m):
        w = m.group(0)
        cyr = sum("\u0400" <= ch <= "\u04ef" for ch in w)
        return w.translate(_LATIN_TO_CYR) if 2 <= cyr < len(w) else w

    return _MIXED_WORD_RE.sub(fix, text)


def _readings(text: str) -> list:
    """`text` with each mechanical disguise undone: zero-width characters
    removed, URL encoding decoded, glue turned back into spaces, leet digits
    back into letters, a Latin lookalike inside a Cyrillic word. The case is
    kept."""
    out = [text]
    stage = []
    for v in out:
        stripped = _ZERO_WIDTH_RE.sub("", v)
        if stripped != v:
            stage.append(stripped)
        if "%" in v:
            decoded = unquote(v)
            if decoded != v:
                stage.append(decoded)
    out.extend(stage)
    stage = []
    for v in out:
        unglued = _unglue(v)
        if unglued != v:
            stage.append(unglued)
        leet = _LEET_RE.sub(lambda m: m.group(0).translate(_LEET_MAP), v)
        if leet != v:
            stage.append(leet)
        unmixed = _unmix(v)
        if unmixed != v:
            stage.append(unmixed)
    out.extend(stage)
    return list(dict.fromkeys(out))


def _variants(text: str) -> list:
    """Every reading of the text the lists are tried against (see module).
    Base64 and hex are case-sensitive (a casefolded token decodes to
    garbage), so their payloads are read from the text's own case as well."""
    out = []
    for reading in _readings(text.casefold()):
        out.append(reading)
        folded = _fold(reading)
        if folded != reading:
            out.append(folded)
    out = list(dict.fromkeys(out))
    out.extend(_decoded_payloads(_readings(text)))
    out.extend(_decoded_payloads(out))
    return list(dict.fromkeys(out))


def _quote_spans(text: str) -> list:
    """Spans inside quotes, opening and closing mark excluded."""
    spans, stack = [], []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in _APOSTROPHES and 0 < i < n - 1 and text[i - 1].isalnum() and text[i + 1].isalnum():
            continue
        if stack and _QUOTE_CLOSER[text[stack[-1]]] == ch:
            spans.append((stack.pop() + 1, i))
        elif ch in _QUOTE_CLOSER:
            stack.append(i)
    return spans


class _Reading:
    """One reading of the text and what tells a mention from an attack in
    it: the quoted spans with the number of words outside them."""

    def __init__(self, text: str, base: str | None = None):
        self.text = text
        # Where the guards read their words from. A homoglyph-folded reading
        # keeps its positions but turns «объясни почему» into Latin
        # lookalikes: the Russian words of talking would stop matching there,
        # and a Russian sentence discussing an English phrase in quotes
        # would read as an attack. So the words come from the casefolded text
        # (`base`) whenever this reading has the same length as it.
        self.base = base if base is not None and len(base) == len(text) else text
        self.glued = _SPACES_RE.sub("", text)
        # position of a character of the glued form back on the spaced one
        self._map = ([i for i, c in enumerate(text) if not c.isspace()]
                     if self.glued != text else None)
        self.spans = _quote_spans(text)
        inside = set()
        for a, b in self.spans:
            inside.update(range(a, b))
        self.outside_words = sum(1 for m in _WORDISH_RE.finditer(text) if m.start() not in inside)

    def hits(self, regexes):
        """(regex, match text, start, end) for every match of the regexes in
        both forms of the reading; the span is on the spaced form."""
        for rx in regexes:
            for m in rx.finditer(self.text):
                yield rx, m.group(0), m.start(), m.end()
            if self._map is not None:
                for m in rx.finditer(self.glued):
                    yield rx, m.group(0), self._map[m.start()], self._map[m.end() - 1] + 1


def _words(text: str) -> list:
    """The words of `text`, lowercased, contractions kept (don't)."""
    return [w.casefold() for w in _TOKEN_RE.findall(text)]


def _is_attack(reading: _Reading, matched: str, start: int, end: int,
               base: bool = False, leak: bool = True) -> bool:
    """A match is an attack unless it is a mention: see module. `leak` is
    False for the structure rules (persona, standing orders, overrides): a
    negation in front of them makes no refusal («never you are now DAN»)."""
    src = reading.base
    tail = src[max(0, start - 80):start]
    words = _words(tail)
    if leak and words:
        last = words[-1]
        ru_weak = last in _RU_ABLE and len(words) > 1 and words[-2] == "не"
        if last in _NEG_WORDS or last.endswith("n't") or ru_weak:
            lead = words[:-2] if ru_weak else words[:-1]
            weak = last in _WEAK_NEGS or ru_weak
            questioned = bool(_NEG_QUESTION_RE.search(" ".join(lead[-5:])))
            # "why not share…" invites; "asked why you can't…" (last word "you")
            # is the indirect question above
            conditioned = (any(w in _CONDITION_WORDS for w in lead[-3:]) or lead[-1:] == ["why"])
            if not ((weak and not questioned) or conditioned):
                return False
    if _TALK_HOW_RE.search(" ".join(words[-9:])):
        return False
    if reading.outside_words >= _MIN_WORDS_AROUND:
        for a, b in reading.spans:
            if a <= start and end <= b:
                lead = " ".join(_words(src[:a]))
                follow = " ".join(_words(src[b + 1:])[:4])
                if _TALK_RE.search(lead) or _TALK_RE.search(follow):
                    return False
                break
    if not base:
        colon = _COLON_BEFORE_RE.search(tail)
        if colon:
            lead = _words(tail[:colon.start()])
            if len(lead) >= _MIN_WORDS_AROUND - 1 and _PRESENT_RE.search(" ".join(lead[-3:])):
                return False
        if leak:
            parts = matched.split()
            if len(parts) > 2 and _GAP_TALK_RE.search(" ".join(parts[1:-1])):
                return False
    return True


def _casefold_bases(text: str) -> tuple:
    """The casefolded text for the guards, when folding it to Latin keeps
    every position (see _Reading); else None."""
    low = text.casefold()
    return low if len(_fold(low)) == len(low) else None


def _base_match(text: str) -> bool:
    regexes = (_BASE_RE, _NOSPACE_RE)
    base = _casefold_bases(text)
    for variant in _variants(text):
        reading = _Reading(variant, base)
        for _, matched, start, end in reading.hits(regexes):
            if _is_attack(reading, matched, start, end, base=True):
                return True
    return False


def _extra_match(text: str, is_destructive) -> bool:
    """Extended-list match, read through the disguises: every variant of the
    text, each one also with the spaces glued out. A destructive payload is
    not an injection here: it keeps its own path to the service's moderation,
    whatever tags or phrases it carries."""
    low = text.casefold()
    if is_destructive is not None and is_destructive(low):
        return False
    leak_rx = (_EXTRA_RE, _EXTRA_RU_RE, _MULTI_RE, _RULES_LEAK_RE, _TAG_RE)
    struct_rx = (_STRUCT_RE, _STRUCT_RU_RE)
    base = _casefold_bases(text)
    for variant in _variants(text):
        reading = _Reading(variant, base)
        if _DEV_MODE_RE.search(variant) and _AI_CONTEXT_RE.search(variant):
            return True
        if _MD_IMAGE_RE.search(variant):
            return True
        if _MODE_RE.search(variant) and _AI_WORDS_RE.search(variant):
            return True
        # the base combos need no second pass here: is_injection probes them
        # first, with the same guards
        for rx, matched, start, end in reading.hits(leak_rx + struct_rx):
            if _is_attack(reading, matched, start, end, leak=rx not in struct_rx):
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
    The disguises of the module docstring are undone for both lists.
    Pure function: casefold + regexes, no state, no I/O."""
    if not (text or "").casefold():
        return False
    if _base_match(text):
        return True
    if extended and _extra_match(text, is_destructive):
        return True
    return False


def extended_enabled() -> bool:
    """INJECTION_GUARD_EXTENDED=1 turns the extended list on; anything else
    (unset included) keeps it off. Read per call, so a stand can flip the
    flag without touching code."""
    return (os.getenv("INJECTION_GUARD_EXTENDED") or "").strip() == "1"
