"""Groq error codes: one bad generation must never stop the whole run.

Groq answers 400 with code json_validate_failed when its own strict-schema
generation fails, and 413 when one request is above the per-minute token
ceiling. Both describe one chunk, not a broken request, so both are chunk
problems. A plain 400, a 404 or a 422 still means our request is wrong and
still stops the run on the first call.
"""
from __future__ import annotations

import asyncio
import io
import json
from urllib.error import HTTPError

import fakeredis.aioredis
import pytest

from app.extraction.backend_config import ProviderPlan
from app.extraction.backend_runner import STOP_NOW, BackendRunner, dlq_key
from app.extraction.failures import transport_failure
from app.extraction.providers import CallFailure, JSONProvider, provider_error_codes
from tests.test_backend_runner import (
    FakeProvider, ONTOLOGY, TEXT, good_result, make_chunk, make_plan,
)
from tests.test_extraction_client import RecordingOpener

GROQ_MODEL = "qwen/qwen3.8-27b"
BAD_JSON_TEXT = '{"entities": "this is not a list of entities"}'


def error_body(code=None, type_name=None):
    """A provider error body in the OpenAI-compatible shape Groq uses."""
    detail = {"message": "provider prose that must never be kept"}
    if code is not None:
        detail["code"] = code
    if type_name is not None:
        detail["type"] = type_name
    return json.dumps({"error": detail}).encode()


def http_error(status, body):
    return HTTPError("https://example.invalid", status, "error", {}, io.BytesIO(body))


def groq_client(monkeypatch, status, body):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return JSONProvider("groq", GROQ_MODEL, 4096,
                        opener=RecordingOpener(http_error(status, body)))


def bad_json_result():
    return {"raw_envelope": "{}", "raw_text": BAD_JSON_TEXT, "http_status": 200,
            "outcome": "returned", "request_seconds": 0.01, "usage": None,
            "cost_usd": None}


class BadJSONProvider(FakeProvider):
    """Answers every call with text that fails the extraction schema."""

    def call(self, prompt, schema):
        self.calls += 1
        return bad_json_result()


def two_provider_plan():
    return make_plan(concurrency=1, providers=[
        ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None),
        ProviderPlan("groq", GROQ_MODEL, 4096, 100000.0, None),
    ])


def test_groq_error_code_is_kept_and_the_prose_is_not(monkeypatch):
    client = groq_client(monkeypatch, 400,
                         error_body("json_validate_failed", "invalid_request_error"))
    with pytest.raises(CallFailure) as caught:
        client.call("prompt", {"type": "object"})
    codes = caught.value.provider_codes
    assert codes == {"code": "json_validate_failed", "type": "invalid_request_error"}
    assert "provider prose" not in json.dumps(codes)


def test_google_style_codes_are_still_read(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    body = json.dumps({"error": {"status": "INVALID_ARGUMENT",
                                 "details": [{"reason": "API_KEY_INVALID"}]}}).encode()
    client = JSONProvider("gemini", "gemini-3.5-flash-lite", 4096,
                          opener=RecordingOpener(http_error(400, body)))
    with pytest.raises(CallFailure) as caught:
        client.call("prompt", {"type": "object"})
    assert caught.value.provider_codes == {"status": "INVALID_ARGUMENT",
                                           "reasons": ["API_KEY_INVALID"]}


def test_a_body_without_codes_gives_no_codes():
    error = http_error(400, b"not json at all")
    assert provider_error_codes(error.read().decode("utf-8")) is None


def test_a_failed_generation_is_a_chunk_problem():
    result = {"http_status": 400, "outcome": "http_failure",
              "provider_codes": {"code": "json_validate_failed"}}
    failure = transport_failure(result)
    assert failure.category == "schema_error"
    assert failure.retryable is True
    assert failure.category not in STOP_NOW


def test_a_request_above_the_token_ceiling_is_a_chunk_problem():
    result = {"http_status": 413, "outcome": "http_failure", "provider_codes": None}
    failure = transport_failure(result)
    assert failure.category == "request_too_large"
    assert failure.retryable is False
    assert failure.category not in STOP_NOW


def test_an_over_long_chunk_is_a_chunk_problem():
    result = {"http_status": 400, "outcome": "http_failure",
              "provider_codes": {"code": "context_length_exceeded"}}
    failure = transport_failure(result)
    assert failure.category == "request_too_large"
    assert failure.category not in STOP_NOW


def test_a_plain_bad_request_still_stops_the_run():
    result = {"http_status": 400, "outcome": "http_failure",
              "provider_codes": {"type": "invalid_request_error"}}
    failure = transport_failure(result)
    assert failure.category == "request_error"
    assert failure.category in STOP_NOW


@pytest.mark.parametrize("status", [404, 405, 409, 422])
def test_other_client_errors_still_stop_the_run(status):
    result = {"http_status": status, "outcome": "http_failure", "provider_codes": None}
    failure = transport_failure(result)
    assert failure.category == "request_error"
    assert failure.category in STOP_NOW


def test_a_groq_400_no_longer_stops_the_run(tmp_path):
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        primary = BadJSONProvider("openrouter", "fake:free", [])
        fallback = FakeProvider("groq", GROQ_MODEL, [
            CallFailure("http_failure", 400,
                        provider_codes={"code": "json_validate_failed"}),
        ], dynamic_id=True)
        runner = BackendRunner(two_provider_plan(), ONTOLOGY, store, tmp_path,
                               providers=[primary, fallback])
        chunks = [make_chunk(1), make_chunk(2)]
        summary = await runner.run(chunks)
        # The 400 retried once and then answered, so both chunks were saved and
        # nothing was parked: the run never stopped.
        assert summary["stopped_early"] is None
        assert summary["outcomes"]["accepted"] == 2
        assert summary["outcomes"]["dead_lettered"] == 0
        assert summary["outcomes"]["remaining"] == 0
        assert fallback.calls == 3
        events = (runner.folder / "events.jsonl").read_text(encoding="utf-8")
        logged = [json.loads(line) for line in events.strip().splitlines()]
        groq_400 = [entry for entry in logged
                    if entry["event"] == "attempt_failed"
                    and entry.get("http_status") == 400]
        assert groq_400[0]["provider_codes"] == {"code": "json_validate_failed"}
        await store.aclose()

    asyncio.run(scenario())


def test_a_413_parks_the_chunk_and_the_run_continues(tmp_path):
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        provider = FakeProvider("groq", GROQ_MODEL, [
            CallFailure("http_failure", 413),
            CallFailure("http_failure", 413),
        ])
        plan = make_plan(concurrency=1, providers=[
            ProviderPlan("groq", GROQ_MODEL, 4096, 100000.0, None),
        ])
        runner = BackendRunner(plan, ONTOLOGY, store, tmp_path, providers=[provider])
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        # No retry, no run stop: each chunk is parked for review instead.
        assert summary["stopped_early"] is None
        assert summary["outcomes"]["dead_lettered"] == 2
        assert summary["outcomes"]["remaining"] == 0
        assert provider.calls == 2
        assert await store.llen(dlq_key()) == 2
        await store.aclose()

    asyncio.run(scenario())


def test_a_404_still_stops_the_run_on_the_first_call(tmp_path):
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        provider = FakeProvider("groq", GROQ_MODEL, [CallFailure("http_failure", 404)])
        plan = make_plan(concurrency=1, providers=[
            ProviderPlan("groq", GROQ_MODEL, 4096, 100000.0, None),
        ])
        runner = BackendRunner(plan, ONTOLOGY, store, tmp_path, providers=[provider])
        summary = await runner.run([make_chunk(1), make_chunk(2), make_chunk(3)])
        assert provider.calls == 1
        assert summary["stopped_early"]["category"] == "request_error"
        assert summary["outcomes"]["remaining"] == 3
        assert summary["outcomes"]["dead_lettered"] == 0
        await store.aclose()

    asyncio.run(scenario())
