"""The scope-artist evidence of a title credit names WHOLE performers.

Failure shape with a one-word query that is both an artist and a song
(«valentino»): the same-named song is not in the pool and the visitor gets
«Valentino Khan - Deep Down Low» or «Emanero, Valentino Merlo, Big One - Si
Un Día Estás Sola» instead. Token inclusion is not enough for _scope_match:
comparing the scope tokens with the credit tokens by inclusion counts
«Valentino Khan» (a different artist whose name merely contains the word)
as a song of the scope artist «Valentino».

A credit matches the scope when the whole credit equals it, or when one
performer of a collaboration list equals it (lists are split on commas and
the separators x, vs, feat, ft, featuring, +, and). «Valentino Khan» names
nobody called just «Valentino» and is somebody else's song: it gets the
"[чужой?]" flag (RU: "somebody else's?") and the artist-scope guard sinks it.

"""
import pytest

from services import llm_search as engine

VALENTINO = [
    # title, channel, is it a song of the scope artist «Valentino»
    ("Valentino Khan - Deep Down Low (Official Music Video)", "OWSLA and Valentino Khan", False),
    ("Valentino Khan - Pump (Official Audio)", "Mad Decent and Valentino", False),
    ("Emanero, Valentino Merlo, Big One - Si Un Día Estás Sola", "Big One", False),
    ("Valentino - Savršena", "Valentino", True),
    ("Valentino X Nicky Jam X Justin Quiles - Tu Y Yo", "Valentino Pr", True),
    ("Valentino feat. Gliga - Ferrari", "Valentino", True),
    ("Valentino - Ferrari feat. Gliga", "Valentino", True),
    ("Nicky Jam, Valentino - Una Lady Como Tú", "NickyJamTV", True),
    ("Valentino Khan", "OWSLA and Valentino Khan - Topic", False),
]

OTHERS = [
    ("Ayra Starr - Rush (Official Music Video)", "Ayra Starr", "Rush", False),
    ("Rush - Tom Sawyer", "Fan Upload", "Rush", True),
    ("Simon & Garfunkel - The Boxer", "Fan Upload", "Simon & Garfunkel", True),
    ("Earth, Wind & Fire - September", "Fan Upload", "Earth, Wind & Fire", True),
    ("AC/DC - Back in Black", "Fan Upload", "AC/DC", True),
    ("Tony Bennett and Lady Gaga - Anything Goes", "Fan Upload", "Tony Bennett", True),
    ("Queen + Adam Lambert - Somebody to Love", "Fan Upload", "Queen", True),
    ("Kiss Me, Kate - Too Darn Hot (From \"Kiss Me, Kate\")", "Cast Album", "Kiss", False),
    ("Depeche Mode - Enjoy the Silence", "Fan Upload", "Depeche Mode", True),
]


def _cand(title, channel):
    return {"video_id": "x" * 11, "title": title, "channel": channel, "duration": 200,
            "views": 1000, "is_noise": False}


@pytest.mark.parametrize("title,channel,expected", VALENTINO,
                         ids=[t[:34] for t, _, _ in VALENTINO])
def test_valentino_scope_judges_whole_performers(title, channel, expected):
    assert engine._scope_match(_cand(title, channel), "Valentino") is expected


@pytest.mark.parametrize("title,channel,scope,expected", OTHERS,
                         ids=[t[:34] for t, _, _, _ in OTHERS])
def test_other_scopes(title, channel, scope, expected):
    assert engine._scope_match(_cand(title, channel), scope) is expected


def test_khan_uploads_get_the_alien_marker_in_the_rank_input():
    """The ranker sees the partial-name namesake uploads as "[чужой?]" (RU: "somebody else's?")."""
    cands = [_cand(t, ch) for t, ch, _ in VALENTINO[:4]]
    text = engine._format_for_rank("valentino", {"scope_artist": "Valentino"}, cands)
    lines = [ln for ln in text.split("\n") if ln[:1].isdigit()]
    assert "[чужой?]" in lines[0] and "[чужой?]" in lines[1]
    assert "[чужой?]" in lines[2]
    assert "[чужой?]" not in lines[3]


def test_credit_performer_keys():
    keys = engine._credit_performer_keys("Valentino X Nicky Jam X Justin Quiles - Tu Y Yo")
    assert keys == {"valentino", "nicky jam", "justin quiles"}
    assert engine._credit_performer_keys("Valentino Khan - Deep Down Low") == {"valentino khan"}
    assert engine._credit_performer_keys("No Dash Here") == set()
