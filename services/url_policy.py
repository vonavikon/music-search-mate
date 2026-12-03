"""One policy for external links: whom the site and the bot trust to follow a link.

One host check function (allowed_link_host) for both products: the bot
filters links from messages through it (bot/handler.py::_url_host_allowed),
the site accepts links to a track in the search field by it.

The rule: the scheme is http or https, the address has no user name (login
like data after @, as in https://soundcloud.com@evil.example), the port is
not given or is 443, the host equals an allowed one or is its subdomain.
The host is compared as a whole: soundcloud.com.evil.example and
evilsoundcloud.com do not pass.

The canonical form of a link and the link identifier of the site live here
too: 11 characters [A-Za-z0-9_-], deterministic from the platform and the
canonical address, so that the same link gives one identifier (the queue,
the sharing link and the miss button, «Не то», work with it as with a
video identifier).
"""
from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterable
from urllib.parse import unquote, urlsplit, urlunsplit

import config

LINK_PLATFORMS = ("soundcloud", "bandcamp", "vk")

# which host is which platform; order matters: music.vk.com before vk.com,
# because the check goes by suffix
_PLATFORM_HOSTS = (
    ("soundcloud", ("soundcloud.com",)),
    ("bandcamp", ("bandcamp.com",)),
    ("vk", ("vk.com", "vk.ru", "vk.video", "music.vk.com")),
)

_LINK_ID_LEN = 11


def _parts(url: str):
    """(host, the rest of urlsplit) for a structurally valid http(s) link
    without user data and with port 443 or without a port; else None. The
    host of the list is not checked here: allowed_link_host does it."""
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
    """True when the link is structurally valid and its host equals an allowed
    one or ends with ".allowed". The list is normalized like the host (case
    and edges). A wrong port, a foreign scheme, user data and everything
    that does not look like a link give False; it raises nothing."""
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
    """The platform of the link by its host: "soundcloud", "bandcamp" or "vk";
    None for other sites."""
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
    """The canonical address under which the link is stored and goes to the
    engine: https, the host in lower case, without port 443, without the
    hash, without a slash at the end of the path; for SoundCloud the ?in=
    parameter (the playlist the visitor came from) is dropped, the other
    parameters stay as written. None for what the policy refuses structurally."""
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
    """The link identifier: an 11 character window of base64url(sha256(platform +
    newline + address)) without padding. The first window (attempt 0) is the
    ordinary one; on a clash with an identifier already taken the store takes
    the next one (attempt 1, 2). The digest has 43 characters, so the fourth
    window (attempt 3) comes out shorter and does not count as an identifier."""
    digest = base64.urlsafe_b64encode(
        hashlib.sha256(f"{platform}\n{url}".encode("utf-8")).digest()
    ).decode("ascii").rstrip("=")
    return digest[attempt * _LINK_ID_LEN:(attempt + 1) * _LINK_ID_LEN]


def valid_link_id(link_id) -> bool:
    """Exactly 11 characters [A-Za-z0-9_-]: what the store and the routes are
    ready to work with; the rest does not reach the database."""
    return (isinstance(link_id, str) and len(link_id) == _LINK_ID_LEN
            and all(c.isalnum() and c.isascii() or c in "_-" for c in link_id))


def parse_link(url: str, hosts: Iterable[str] | None = None) -> tuple[str, str] | None:
    """(platform, canonical address) for a link to an allowed host, or None:
    a foreign site, a wrong structure, YouTube (it goes its own way by the
    video identifier). The default host list is config.LINK_HOSTS."""
    if not allowed_link_host(url, config.LINK_HOSTS if hosts is None else hosts):
        return None
    platform = link_platform(url)
    canonical = canonical_link_url(url)
    if platform is None or canonical is None:
        return None
    return platform, canonical
