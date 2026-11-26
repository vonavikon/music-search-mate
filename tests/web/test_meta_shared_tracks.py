"""Мета трека для шареной ссылки читает общий кеш сайт+бот (26.11.2026).

Зонд на проде: трек, разобранный ботом, сайт не находил через /api/meta
(404 за 3 мс), сервис общего кеша обращения не видел. /api/meta, титул
/t/<id> и карточка /og/<id>.jpg читали только локальную копию. Теперь все
три берут общий слой, когда он включён (как факты и лирика с 24.11)."""
import pytest
from fastapi.testclient import TestClient

import web.app as web_app

_VID = "ZTSgt4bt6Fg"


class _Shared:
    """Общий слой: помнит только трек, который разобрал бот."""

    def __init__(self):
        self.calls = []

    async def get_track(self, vid):
        self.calls.append(vid)
        if vid == _VID:
            return {"base": {"artist": "cysteke", "title": "House of Cards",
                             "artwork_url": "https://example.invalid/art.jpg"}}
        return None


@pytest.fixture
def shared():
    app = web_app.create_app()
    with TestClient(app) as c:
        layer = _Shared()
        app.state.pipeline._shared = layer   # shared_meta читается только через свойство
        yield c, layer


def test_api_meta_reads_the_shared_layer(shared):
    c, layer = shared
    r = c.get(f"/api/meta/{_VID}")
    assert r.status_code == 200
    body = r.json()
    assert body["artist"] == "cysteke" and body["title"] == "House of Cards"
    assert body["artwork_url"].endswith("/art.jpg")
    assert layer.calls == [_VID]


def test_share_page_title_comes_from_the_shared_layer(shared):
    c, layer = shared
    r = c.get(f"/t/{_VID}")
    assert r.status_code == 200
    assert "cysteke - House of Cards" in r.text
    assert _VID in layer.calls


def test_og_card_uses_the_shared_artwork(shared):
    c, layer = shared
    r = c.get(f"/og/{_VID}.jpg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")
    assert _VID in layer.calls


def test_all_three_sites_use_the_shared_helper():
    src = web_app.__file__
    text = open(src, encoding="utf-8").read()
    assert text.count("app.state.meta, app.state.resolve_cache") == 0
    assert text.count("_meta_shared(), app.state.resolve_cache") == 3
