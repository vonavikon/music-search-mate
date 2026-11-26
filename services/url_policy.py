"""Единая политика внешних ссылок: кому сайт и бот доверяют ходить по ссылке.

Одна функция проверки хоста (allowed_link_host) для обоих продуктов: бот
фильтрует ссылки из сообщений через неё (bot/handler.py::_url_host_allowed),
сайт принимает по ней ссылки на трек в поле поиска (бэклог п. 7). Раньше
список был только у бота, и сайт ссылку отклонял вовсе.

Правило: схема http или https, в адресе нет имени пользователя (лайковые
данные после @, как в https://soundcloud.com@evil.example), порт не указан
или 443, хост совпадает с разрешённым или является его поддоменом. Хост
сравнивается целиком: soundcloud.com.evil.example и evilsoundcloud.com не
проходят.

Здесь же каноническая форма ссылки и идентификатор ссылки сайта: 11 знаков
[A-Za-z0-9_-], детерминированный из площадки и канонического адреса, чтобы
одна и та же ссылка давала один идентификатор (очередь, ссылка шэринга и
«Не то» работают с ним как с идентификатором видео).
"""
from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterable
from urllib.parse import unquote, urlsplit, urlunsplit

import config

LINK_PLATFORMS = ("soundcloud", "bandcamp", "vk")

# какой хост какая площадка; порядок важен: music.vk.com раньше vk.com,
# потому что проверка идёт по суффиксу
_PLATFORM_HOSTS = (
    ("soundcloud", ("soundcloud.com",)),
    ("bandcamp", ("bandcamp.com",)),
    ("vk", ("vk.com", "vk.ru", "vk.video", "music.vk.com")),
)

_LINK_ID_LEN = 11


def _parts(url: str):
    """(host, остальное urlsplit) для структурно верной http(s)-ссылки без
    данных пользователя и с портом 443 или без порта; иначе None. Хост списка
    здесь не проверяется: это делает allowed_link_host."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https"):
        return None
    netloc = parts.netloc
    if not netloc or "@" in netloc or "\\" in netloc:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    if port not in (None, 443):
        return None
    try:
        host = parts.hostname
    except ValueError:
        return None
    if not host:
        return None
    return host.lower(), parts


def allowed_link_host(url: str, hosts: Iterable[str]) -> bool:
    """True, когда ссылка структурно верна и её хост равен разрешённому или
    кончается на «.разрешённый». Список нормализуется так же, как хост
    (регистр и края). Неверный порт, чужая схема, данные пользователя и
    всё, что не похоже на ссылку, дают False; исключений не бросает."""
    parsed = _parts(url)
    if parsed is None:
        return False
    host, _ = parsed
    for allowed in hosts or ():
        if not isinstance(allowed, str):
            continue
        allowed = allowed.strip().lower().rstrip(".")
        if allowed and (host == allowed or host.endswith("." + allowed)):
            return True
    return False


def link_platform(url: str) -> str | None:
    """Площадка ссылки по её хосту: "soundcloud", "bandcamp" или "vk";
    None для остальных сайтов."""
    parsed = _parts(url)
    if parsed is None:
        return None
    host, _ = parsed
    for platform, names in _PLATFORM_HOSTS:
        for name in names:
            if host == name or host.endswith("." + name):
                return platform
    return None


def canonical_link_url(url: str) -> str | None:
    """Канонический адрес, под которым ссылка хранится и идёт в движок:
    https, хост в нижнем регистре, без порта 443, без решётки, без косой
    черты в конце пути; у SoundCloud параметр ?in= (плейлист, из которого
    пришли) отбрасывается, остальные параметры остаются как написаны.
    None для того, что политика отклоняет структурно."""
    parsed = _parts(url)
    if parsed is None:
        return None
    host, parts = parsed
    path = parts.path.rstrip("/") if parts.path.strip("/") else ""
    query = parts.query
    if query:
        kept = []
        for pair in query.split("&"):
            key = unquote(pair.split("=", 1)[0]).strip().lower()
            if key == "in" and (host == "soundcloud.com"
                                or host.endswith(".soundcloud.com")):
                continue
            kept.append(pair)
        query = "&".join(kept)
    return urlunsplit(("https", host, path, query, ""))


def link_id_for(platform: str, url: str, attempt: int = 0) -> str:
    """Идентификатор ссылки: окно в 11 знаков из base64url(sha256(площадка +
    перевод строки + адрес)) без дополнения. Первое окно (attempt 0)
    обычное; при совпадении с уже занятым идентификатором хранилище берёт
    следующее (attempt 1, 2). В дайджесте 43 знака, поэтому четвёртое окно
    (attempt 3) выходит короче и идентификатором не считается."""
    digest = base64.urlsafe_b64encode(
        hashlib.sha256(f"{platform}\n{url}".encode("utf-8")).digest()
    ).decode("ascii").rstrip("=")
    return digest[attempt * _LINK_ID_LEN:(attempt + 1) * _LINK_ID_LEN]


def valid_link_id(link_id) -> bool:
    """Ровно 11 знаков [A-Za-z0-9_-]: то, с чем хранилище и маршруты готовы
    работать; остальное до базы не доходит."""
    return (isinstance(link_id, str) and len(link_id) == _LINK_ID_LEN
            and all(c.isalnum() and c.isascii() or c in "_-" for c in link_id))


def parse_link(url: str, hosts: Iterable[str] | None = None) -> tuple[str, str] | None:
    """(площадка, канонический адрес) для ссылки на разрешённый хост или
    None: чужой сайт, неверная структура, YouTube (он ходит своим путём по
    идентификатору видео). Список хостов по умолчанию — сайтовый
    config.LINK_HOSTS."""
    if not allowed_link_host(url, config.LINK_HOSTS if hosts is None else hosts):
        return None
    platform = link_platform(url)
    canonical = canonical_link_url(url)
    if platform is None or canonical is None:
        return None
    return platform, canonical
