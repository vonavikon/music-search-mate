"""Tests for the per-pipeline model setting (LLM_MODEL_PIPELINES, bake-off
2026-11-04: model swaps must be config-only).

The setting lives in the env and is read AT CALL TIME by the pipeline_model
helper (services.llm_search; the parser is config.parse_pipeline_models).
Config carries no per-pipeline mapping: load_config freezes only the global
LLM_MODEL - the client's own model, i.e. what every pipeline runs on while
LLM_MODEL_PIPELINES is unset.

Contract under test:
  - the setting through pipeline_model: a full mapping carries every intent;
    a PARTIAL mapping fills the missing intents with the global LLM_MODEL.
    Normalization matches routing ("Similar Tracks" -> the similar key); a
    configured-but-unlisted intent returns the global default; unknown
    intents and None return None (the client's own model); an absent env
    returns None everywhere. Garbage entries are skipped.
  - chat_json model override called-through: the request body carries the
    override for that single call, the client's own model otherwise.
  - e2e wiring: with LLM_MODEL=model-global, LLM_MODEL_PIPELINES=similar=
    model-sim and a client built on model-global (as load_config does), the
    llm-extract call runs on model-global (the intent does not exist before
    LLM#1 answers) and the llm-rank call inside the shared _rank_and_decide
    runs on model-sim — two spied calls, two distinct configured models.
    With LLM_MODEL_PIPELINES absent or empty both calls run on the client's
    own model: the swap changes nothing until the env is set.

Mocking follows tests/test_llm_search.py: chat_json patched on the
bothub_client fixture (already-parsed dicts, dispatched by gen_name),
search_metadata patched in services.llm_search, no network.
"""
import json
from unittest.mock import AsyncMock, patch

import pytest

from config import load_config, parse_pipeline_models
from services.llm_search import pipeline_model, search_candidates


_INTENTS = ("this_track", "similar", "mood", "from_source", "surprise")
_ALL_GLOBAL = {intent: "global-m" for intent in _INTENTS}


def _env_only(monkeypatch, llm_model=None, pipelines=None):
    """Deterministic env for load_config: .env loading disabled, the two vars
    under test pinned (a developer's shell or repo .env must not leak in),
    the two required keys present."""
    monkeypatch.setattr("config.load_dotenv", lambda: None)
    monkeypatch.setenv("BOT_TOKEN", "t")
    monkeypatch.setenv("BOTHUB_API_KEY", "k")
    _pin_env(monkeypatch, llm_model, pipelines)


def _pin_env(monkeypatch, llm_model, pipelines):
    """LLM_MODEL and LLM_MODEL_PIPELINES as the tests need them (a developer's
    shell or repo .env must not leak in); pipelines=None -> the var is absent."""
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL_PIPELINES", raising=False)
    if llm_model is not None:
        monkeypatch.setenv("LLM_MODEL", llm_model)
    if pipelines is not None:
        monkeypatch.setenv("LLM_MODEL_PIPELINES", pipelines)


def _all_intents() -> dict:
    return {intent: pipeline_model(intent) for intent in _INTENTS}


# ════ 1. the setting through pipeline_model ════

def test_live_full_mapping(monkeypatch):
    """All five intents configured: each lookup returns its model verbatim."""
    _pin_env(monkeypatch, "global-m",
             "this_track=m1,similar=m2,mood=m3,from_source=m4,surprise=m5")
    assert _all_intents() == {
        "this_track": "m1", "similar": "m2", "mood": "m3",
        "from_source": "m4", "surprise": "m5",
    }


def test_live_partial_mapping_defaults_to_global(monkeypatch):
    """A partial mapping: only similar is swapped, every other intent keeps
    the global model."""
    _pin_env(monkeypatch, "global-m", "similar=m2")
    assert _all_intents() == {**_ALL_GLOBAL, "similar": "m2"}


def test_live_garbage_entries_skipped(monkeypatch):
    """Garbage entries (no '=', empty side, an intent that is not a pipeline)
    are skipped silently, the same tolerance as _parse_ids; keys are
    lowercased to the pipeline names."""
    _pin_env(monkeypatch, "global-m",
             "SIMILAR=m2, mood = m3 ,bogus,,=x,noequals")
    assert _all_intents() == {**_ALL_GLOBAL, "similar": "m2", "mood": "m3"}
    assert pipeline_model("bogus") is None  # configured, but not a pipeline


def test_parse_pipeline_models_skips_garbage():
    """The parser itself: the mapping always carries the five intents with
    the garbage skipped (the contract pipeline_model builds on)."""
    assert parse_pipeline_models(
        "SIMILAR=m2, mood = m3 ,bogus,,=x,noequals", "global-m") == {
        **_ALL_GLOBAL, "similar": "m2", "mood": "m3",
    }


def test_load_config_freezes_the_global_model_only(monkeypatch):
    """load_config carries the global LLM_MODEL - the client's own model,
    what every pipeline runs on while LLM_MODEL_PIPELINES is unset."""
    _env_only(monkeypatch, llm_model="global-m", pipelines="similar=m2")
    assert load_config().llm_model == "global-m"


# ════ 2. the pipeline_model helper ════

def test_pipeline_model_normalized_intent(monkeypatch):
    """The lookup key is the NORMALIZED intent (the same key route() and
    rank_prompt_for use): a variant spelling hits the configured model."""
    monkeypatch.setenv("LLM_MODEL", "global-m")
    monkeypatch.setenv("LLM_MODEL_PIPELINES", "similar=m2")
    assert pipeline_model("similar") == "m2"
    assert pipeline_model("Similar Tracks") == "m2"
    assert pipeline_model(" SIMILAR_MUSIC ") == "m2"


def test_pipeline_model_unlisted_intent_gets_global(monkeypatch):
    """A configured-but-unlisted intent falls back to the global model (the
    parser fills it); unknown intents and None map to None = the client's
    own model, no override."""
    monkeypatch.setenv("LLM_MODEL", "global-m")
    monkeypatch.setenv("LLM_MODEL_PIPELINES", "similar=m2")
    assert pipeline_model("mood") == "global-m"
    assert pipeline_model("unknown_intent") is None
    assert pipeline_model(None) is None


def test_pipeline_model_absent_env_is_none(monkeypatch):
    """No LLM_MODEL_PIPELINES: None for every intent — the client's own model
    everywhere (zero behavior change)."""
    monkeypatch.delenv("LLM_MODEL_PIPELINES", raising=False)
    assert pipeline_model("similar") is None
    assert pipeline_model("this_track") is None


def test_pipeline_model_empty_env_is_none(monkeypatch):
    """LLM_MODEL_PIPELINES= (empty or whitespace): same as absent."""
    for raw in ("", "   "):
        monkeypatch.setenv("LLM_MODEL_PIPELINES", raw)
        assert _all_intents() == {intent: None for intent in _INTENTS}


# ════ 3. chat_json model override called-through (request body) ════

@pytest.mark.asyncio
async def test_chat_json_model_override_in_request_body(bothub_client):
    """The real chat_json against a mocked HTTP layer: the request body's
    "model" field carries the override for THAT call only — the calls before
    and after keep the client's own model."""
    assert bothub_client._model == "fake-model"
    content = json.dumps({"ok": True})

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    with patch.object(bothub_client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = _FakeResp()

        await bothub_client.chat_json("s", "u")                          # client default
        await bothub_client.chat_json("s", "u", model="override-m")     # single override
        await bothub_client.chat_json("s", "u")                          # default again

    bodies = [call.kwargs["json"] for call in mock_post.await_args_list]
    assert [b["model"] for b in bodies] == ["fake-model", "override-m", "fake-model"]


# ════ 4. e2e: extract keeps the client's model, rank takes the pipeline's ════

async def _spied_similar_search(bothub_client, monkeypatch,
                                pipelines) -> list[tuple[str, str]]:
    """A similar search with LLM_MODEL=model-global, LLM_MODEL_PIPELINES=
    `pipelines` (None = absent) and the client built on model-global
    (exactly what load_config + main.py do). Returns (gen_name, EFFECTIVE
    model) of every chat_json call: the override or the client's own model."""
    _pin_env(monkeypatch, "model-global", pipelines)
    bothub_client._model = "model-global"  # emulate load_config wiring

    extract = {
        "intro": "Ищем в этом вайбе...",
        "intent": "similar",
        "signals": {"language": "ru", "genre": "rock"},
        "target": {"artist": None, "track": None},
        "reference": {"artist": None, "track": None},
        "association_candidates": [],
        "queries": ["test query 1", "test query 2"],
    }
    rank = {
        "ranked": [
            {"video_id": "v1", "score": 0.95, "rationale": "Отличный грув."},
            {"video_id": "v2", "score": 0.80, "rationale": "Близко по жанру."},
        ],
        "best_index": 0,
        "confidence": "high",
        "verdict": "Этот трек — то что надо.",
        "need_clarify": False,
        "clarify_question": "",
    }
    entries = [
        {"video_id": "v1", "title": "Cool Rock Song", "channel": "Rock Band",
         "duration": 240, "views": 500000},
        {"video_id": "v2", "title": "Another Rock Track", "channel": "Other Band",
         "duration": 300, "views": 100000},
    ]
    captured: list[tuple[str, str]] = []

    async def spy_chat(system, user, max_tokens=None, trace=None,
                       gen_name="llm", model=None):
        captured.append((gen_name, model or bothub_client._model))
        return extract if gen_name == "llm-extract" else rank

    with patch("services.search._extract_info_no_dl", return_value=None):
        with patch.object(bothub_client, "chat_json", side_effect=spy_chat):
            with patch("services.llm_search.search_metadata", return_value=entries):
                out = await search_candidates("песня как Nights in White Satin",
                                               bothub_client)

    assert out.intent == "similar"
    assert out.candidates[out.best_index].video_id == "v1"
    return captured


@pytest.mark.asyncio
async def test_e2e_similar_extract_global_rank_per_pipeline(bothub_client, monkeypatch):
    """End-to-end similar search with LLM_MODEL=model-global and
    LLM_MODEL_PIPELINES=similar=model-sim: the extract call runs on
    model-global — the intent does not exist before LLM#1 answers — and the
    rank call inside the shared _rank_and_decide runs on model-sim."""
    captured = await _spied_similar_search(bothub_client, monkeypatch,
                                           "similar=model-sim")
    # two spied calls, two distinct configured models
    assert captured == [("llm-extract", "model-global"), ("llm-rank", "model-sim")]


@pytest.mark.asyncio
@pytest.mark.parametrize("pipelines", [None, ""], ids=["absent", "empty"])
async def test_e2e_pipelines_unset_every_call_on_the_client_model(
        bothub_client, monkeypatch, pipelines):
    """LLM_MODEL_PIPELINES absent or empty: pipeline_model gives no override
    for any intent, so both calls run on the client's own model = the global
    one — the config-only swap changes nothing until the env is set."""
    _pin_env(monkeypatch, "model-global", pipelines)
    assert _all_intents() == {intent: None for intent in _INTENTS}
    captured = await _spied_similar_search(bothub_client, monkeypatch, pipelines)
    assert captured == [("llm-extract", "model-global"), ("llm-rank", "model-global")]
