"""Ссылка на трек другой площадки в поле поиска, сторона страницы (бэклог п. 7).

Поведение в браузере проверяет docs/prototypes/msm-player-real/feature-links.cjs
(98 проверок). Здесь узы, которые держат стык с сервером: форма запроса к
/api/resolve, распознавание ссылок и хостов-двойников, ссылка на площадку на
месте кнопки YouTube, событие аналитики без адреса, блок «трек недоступен»
под строкой поиска."""
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = (_ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
_CSS = (_ROOT / "web" / "static" / "styles" / "player.css").read_text(encoding="utf-8")


def _fn(name: str, until: str) -> str:
    start = _SRC.index(f"const {name} = ")
    return _SRC[start:_SRC.index(until, start)]


def test_link_detection_and_the_vk_audio_exception():
    """Площадки: SoundCloud, Bandcamp, VK (схема и www необязательны, поддомен
    любой). Музыка VK движком не открывается: такая ссылка узнаётся отдельно,
    на сервер она не едет."""
    link = _fn("trackLinkFromQuery", "\n  const safeUrl")
    assert "kind: 'vk-audio'" in link and "kind: 'link', url:" in link
    assert "if (VK_AUDIO_RX.test(raw)) return { ok: false, kind: 'vk-audio' };" in link
    assert "soundcloud\\.com|bandcamp\\.com|vk\\.com|vk\\.ru|vk\\.video|music\\.vk\\.com" in _SRC
    # хост обязан кончаться именем площадки, после него идёт слеш
    assert re.search(r"\(\?:soundcloud\\\.com\|bandcamp\\\.com\|vk\\\.com\|vk\\\.ru\|vk\\\.video\|music\\\.vk\\\.com\)\\/\\S\*", _SRC)
    # ссылка на YouTube остаётся на своём пути (по идентификатору видео)
    assert "{ ok: true, id: m[1] }" in link
    assert "kind: 'platform'" not in link


def test_submit_sends_the_link_as_url():
    """Ссылка едет тем же путём, что видео, но сервер получает url вместо
    video_id; при неудаче в поле остаётся сама ссылка."""
    handler = _SRC[_SRC.index("  const initSearchForm = () => {"):]
    handler = handler[:handler.index("    els.clear.addEventListener")]
    assert "link.kind === 'vk-audio' ? T.linkVkAudio : T.linkNotTrack" in handler
    assert "msmTrack('link_unsupported', { kind: link.kind })" in handler
    assert "url: link.url || '', fieldQuery: link.url ? q : ''," in handler
    resolve = _fn("deepLinkResolve", "\n  const ")     # до следующего определения того же уровня
    assert "const linkUrl = absUrl(pickStr(opts && opts.url));" in resolve
    assert "? { url: linkUrl, q: q, lang: lang }" in resolve
    assert ": { video_id: videoId, q: q, lang: lang })," in resolve
    assert "if (videoId) warmTrackAudio(videoId);" in resolve      # идентификатор узнаем из ответа
    assert "if (linkUrl) msmTrack('link_open', { platform: linkPlatform(res.j.card) || 'other' });" in resolve


def test_platform_link_sits_where_the_youtube_button_was():
    """На карточке ссылки кнопка YouTube уступает место ссылке на страницу
    трека на площадке: тот же ряд, та же кнопка, новая вкладка, noopener;
    адрес берётся только полным http(s), без своего пути и javascript:."""
    card = _SRC[_SRC.index("    const openLabel = linkPlatformLabel(tr.platform);"):]
    card = card[:card.index("    wrap.appendChild(spot);")]
    assert "if (openLabel && tr.pageUrl) {" in card
    assert "origin.href = tr.pageUrl;" in card
    assert "origin.target = '_blank';" in card
    assert "origin.rel = 'noopener noreferrer';" in card
    assert "msmTrack('svc_click', { service: tr.platform })" in card
    assert "const absUrl = (u) => (/^https?:\\/\\//i.test(u) ? u : '');" in _SRC
    labels = _SRC[_SRC.index("svcSoundcloud:"):_SRC.index("svcVk:")]
    assert "«Открыть" not in labels
    assert "'Открыть на SoundCloud'" in _SRC and "'Open on SoundCloud'" in _SRC
    assert "'Открыть на Bandcamp'" in _SRC and "'Open on Bandcamp'" in _SRC
    assert "'Открыть на VK'" in _SRC and "'Open on VK'" in _SRC


def test_gone_block_lives_in_the_hero_under_the_search():
    """Блок «трек недоступен» (битая ссылка шэринга, мёртвая ссылка в поле)
    стоял в results, который на idle скрыт с выпуска плеера: его не видел
    никто. Теперь он в герое под строкой поиска и снимается новым поиском."""
    gone = _fn("renderGoneBlock", "\n  const deepLinkGone")
    assert "body.appendChild(el('p', 'msm-gone__title', headline || T.goneTitle));" in gone
    assert "heroGoneClear();\n    els.form.insertAdjacentElement('afterend', box);" in gone
    clear = _fn("clearResults", "\n  const renderAlert")
    assert "heroGoneClear();" in clear
    assert ".msm-hero[data-state=\"idle\"] > .msm-gone { margin-top: 14px; margin-bottom: auto; }" in _CSS
    assert ".msm-hero:not([data-state=\"idle\"]) > .msm-gone { display: none; }" in _CSS
    assert "body[data-state=\"idle\"] .msm-results { display: none; }" in _CSS   # как было


def test_vk_audio_text_in_both_languages():
    assert "Трек из VK по ссылке открыть не получится" in _SRC
    assert "VK does not share its music without signing in" in _SRC


def test_link_card_has_the_like_button_and_no_miss_button():
    """Карточка по ссылке на площадку: одно «То», без «Не то» (волна 42). Ссылку
    открывают ради этого трека, а в очереди теперь только отмеченные: без кнопки
    трек из ссылки было бы не сохранить. Флаг доходит до карточки при открытии
    ссылки и при возврате к ней кнопками назад/вперёд."""
    assert "state.likeOnlyView = !!(opts && opts.entry === 'link');" in _SRC
    assert "still: true, settled: !!(opts && opts.settled), likeOnly: state.likeOnlyView," in _SRC
    assert "likeOnly: state.likeOnlyView, still: true" in _SRC
    assert "const likeOnly = !!opts.likeOnly;" in _SRC
    assert "if (!settled || likeOnly) {\n      stage = el('div', 'msm-stage');" in _SRC
    assert "if (!likeOnly) missFlank = makeFlank(missBtn, 'msm-stage__flank_miss');" in _SRC
    assert "if (missFlank) stage.appendChild(missFlank);" in _SRC


def test_every_use_of_the_miss_flank_survives_its_absence():
    """Без обёртки «Не то» переменная остаётся пустой: каждый доступ к ней под защитой."""
    bare = [line.strip() for line in _SRC.splitlines()
            if "missFlank." in line and "if (missFlank)" not in line]
    assert bare == [], bare
