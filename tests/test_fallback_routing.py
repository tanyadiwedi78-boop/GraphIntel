"""Fallback routing: one provider's failure never ends a run another provider can finish."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.failures import classify_failure
from app.extraction.pipeline import common_schema
from app.extraction.providers import JSONProvider
from tests.test_backend_config import VALID, write
from tests.test_backend_runner import ONTOLOGY, good_result, make_chunk, start_two
from tests.test_extraction_client import RecordingOpener, gemini_envelope
from app.extraction.providers import CallFailure

GEMINI_MODEL = "gemini-4-hydrogen"
SCHEMA = common_schema(ONTOLOGY)


def gemini_call(monkeypatch, envelope):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = JSONProvider("gemini", GEMINI_MODEL, 4096,
                            opener=RecordingOpener(envelope))
    return provider.call("prompt", SCHEMA)


def test_gemini_output_limit_is_a_truncation_not_an_empty_answer(monkeypatch):
    result = gemini_call(monkeypatch, gemini_envelope(finish="MAX_TOKENS"))
    failure = classify_failure(result, {"accepted": False})
    assert failure.category == "truncated_output"


def test_gemini_safety_stop_is_a_safety_block(monkeypatch):
    result = gemini_call(monkeypatch, gemini_envelope(finish="SAFETY"))
    failure = classify_failure(result, {"accepted": False})
    assert failure.category == "safety_block"


def test_gemini_normal_stop_still_returns_the_text(monkeypatch):
    result = gemini_call(monkeypatch, gemini_envelope(text='{"entities": [], "relationships": []}'))
    assert result["outcome"] == "returned"
    assert json.loads(result["raw_text"]) == {"entities": [], "relationships": []}


def test_rejected_request_on_one_provider_does_not_end_the_run(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 400)] * 5, [], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        # A plain 400 from OpenRouter is not a reason to abandon chunks Groq can take.
        assert first.calls == 3
        assert second.calls == 3
        assert summary["outcomes"]["accepted"] == 3
        assert summary["stopped_early"] is None
        await store.aclose()

    asyncio.run(scenario())


def test_every_provider_rejecting_the_request_stops_the_run(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 400)],
            [CallFailure("http_failure", 400)], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        # Both providers rejected the same request: the request itself is wrong.
        assert summary["stopped_early"]["category"] == "request_error"
        # The chunk that hit the stop stays for the next launch too.
        assert summary["outcomes"]["remaining"] == 3
        assert summary["outcomes"]["dead_lettered"] == 0
        await store.aclose()

    asyncio.run(scenario())


def test_every_provider_rejecting_its_key_stops_the_run(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 401)],
            [CallFailure("http_failure", 401)], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        assert summary["stopped_early"]["category"] == "authentication_error"
        assert summary["outcomes"]["remaining"] == 3
        assert summary["outcomes"]["dead_lettered"] == 0
        assert all(item["disabled"] is not None for item in summary["providers"])
        await store.aclose()

    asyncio.run(scenario())


def test_a_bad_generation_on_one_provider_moves_the_chunk_on(tmp_path):
    async def scenario():
        broken = good_result('{"entities": "not a list of entities"}')
        store, first, second, runner = start_two(
            tmp_path, [broken, broken], [], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 3)]
        summary = await runner.run(chunks)
        # Chunk-level schema failures never stop a run that still has a provider:
        # chunk 1 retries twice on OpenRouter, then Groq answers it.
        assert first.calls == 3
        assert second.calls == 1
        assert summary["outcomes"]["accepted"] == 2
        assert summary["stopped_early"] is None
        await store.aclose()

    asyncio.run(scenario())


def test_gemini_paid_model_is_refused_without_allow_paid(tmp_path):
    text = VALID.replace("provider: openrouter", "provider: gemini")
    text = text.replace("model: vendor/name:free", "model: gemini-4-neon")
    with pytest.raises(BackendConfigError, match="free-only"):
        load_backend_config(write(tmp_path, text))


def test_gemini_free_model_loads(tmp_path):
    text = VALID.replace("provider: openrouter", "provider: gemini")
    text = text.replace("model: vendor/name:free", "model: gemini-4-hydrogen")
    plan = load_backend_config(write(tmp_path, text))
    assert plan.providers[0].model == "gemini-4-hydrogen"
