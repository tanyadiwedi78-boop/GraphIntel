"""Every failed attempt keeps the provider's own body in the run folder."""
from __future__ import annotations

import asyncio
import json

from app.extraction.providers import CallFailure
from tests.test_backend_runner import make_chunk, start


def read_lines(folder, name):
    files = list(folder.glob("*/" + name))
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def test_a_rejected_request_keeps_the_provider_error_body(tmp_path):
    async def scenario():
        failure = CallFailure("http_failure", 400,
                              provider_codes={"code": "json_validate_failed"},
                              body='{"error": {"code": "json_validate_failed", "message": "bad json"}}')
        store, provider, runner = start(tmp_path, [failure, failure])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["dead_lettered"] == 1
        lines = read_lines(tmp_path, "raw-failures.jsonl")
        assert len(lines) == 2
        first = lines[0]
        assert first["chunk_id"] == "chunk-1"
        assert first["provider"] == "openrouter"
        assert first["attempt"] == 1
        assert first["http_status"] == 400
        assert first["category"] == "schema_error"
        assert first["provider_codes"] == {"code": "json_validate_failed"}
        assert "bad json" in first["error_body"]
        await store.aclose()

    asyncio.run(scenario())


def test_a_truncated_answer_keeps_the_body_and_the_finish_reason(tmp_path):
    async def scenario():
        envelope = {"candidates": [{"finishReason": "MAX_TOKENS",
                                    "content": {"parts": [{"text": '{"entities": ['}]}}]}
        result = {"raw_envelope": json.dumps(envelope), "raw_text": None, "http_status": 200,
                  "outcome": "unusable_response", "usage": None, "request_seconds": 0.1}
        store, provider, runner = start(tmp_path, [result])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["dead_lettered"] == 1
        line = read_lines(tmp_path, "raw-failures.jsonl")[0]
        assert line["finish_reason"] == "MAX_TOKENS"
        assert line["category"] == "truncated_output"
        assert "MAX_TOKENS" in line["raw_envelope"]
        await store.aclose()

    asyncio.run(scenario())
