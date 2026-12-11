"""Batching is off unless asked for, and it can only save calls, never lose a chunk."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import fakeredis.aioredis
import pytest

from app.extraction import idempotency
from app.extraction.backend_config import BackendConfigError
from app.extraction.backend_runner import BackendRunner
from app.extraction.pipeline import build_batch_prompt
from tests.test_backend_runner import (
    ONTOLOGY, TEXT, VALID_PAYLOAD, FakeProvider, good_result, make_chunk, make_plan,
)

SPEC = importlib.util.spec_from_file_location(
    "run_backend_extraction",
    Path(__file__).resolve().parent.parent / "scripts" / "run_backend_extraction.py")
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def payload_for(chunk_id, entities=None):
    body = json.loads(VALID_PAYLOAD.replace("chunk-1", chunk_id))
    if entities is not None:
        body["entities"] = entities
        body["relationships"] = []
    return body


def batch_envelope(chunk_ids):
    results = []
    for chunk_id in chunk_ids:
        body = payload_for(chunk_id)
        results.append({"source_chunk_id": chunk_id,
                        "entities": body["entities"],
                        "relationships": body["relationships"]})
    return json.dumps({"results": results})


def start_batched(tmp_path, steps, batch_size, dynamic_id=False):
    store = fakeredis.aioredis.FakeRedis(decode_responses=True)
    provider = FakeProvider("openrouter", "fake:free", steps, dynamic_id)
    runner = BackendRunner(make_plan(), ONTOLOGY, store, tmp_path,
                           providers=[provider], batch_size=batch_size)
    return store, provider, runner


def test_the_batched_prompt_names_every_chunk_and_asks_for_one_result_each():
    chunks = [make_chunk(1), make_chunk(2)]
    prompt = build_batch_prompt(chunks, ONTOLOGY, section_aware=False)
    assert prompt.count("SOURCE chunk-") == 2
    assert "SOURCE chunk-1" in prompt and "SOURCE chunk-2" in prompt
    assert "one result object per source chunk" in prompt
    assert TEXT in prompt
    assert "Section:" not in prompt


def test_the_default_run_never_builds_a_batched_prompt(tmp_path, monkeypatch):
    def refuse(chunks, ontology, section_aware=True):
        raise AssertionError("batching must not run when batch_size is 1")

    monkeypatch.setattr("app.extraction.backend_runner.build_batch_prompt", refuse)

    async def scenario():
        store, provider, runner = start_batched(tmp_path, [], 1, dynamic_id=True)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert summary["outcomes"]["accepted"] == 2
        assert summary["outcomes"]["batched"] == 0
        assert provider.calls == 2
        assert summary["batching"]["batch_size"] == 1
        await store.aclose()

    asyncio.run(scenario())


def test_one_batch_answer_fills_two_chunks_in_one_call(tmp_path):
    async def scenario():
        envelope = batch_envelope(["chunk-1", "chunk-2"])
        store, provider, runner = start_batched(tmp_path, [good_result(envelope)], 2, dynamic_id=True)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert provider.calls == 1
        assert summary["outcomes"]["batched"] == 2
        assert summary["outcomes"]["accepted"] == 0
        assert summary["batching"]["chunks_filled_by_batch"] == 2
        assert summary["batching"]["requests_used"] == 1
        key = idempotency.result_key(ONTOLOGY.fingerprint(), make_chunk(2),
                                     runner.plan.key_prefix)
        assert await store.exists(key)
        await store.aclose()

    asyncio.run(scenario())


def test_a_chunk_missing_from_the_batch_falls_back_to_its_own_request(tmp_path):
    async def scenario():
        envelope = batch_envelope(["chunk-1"])
        store, provider, runner = start_batched(tmp_path, [good_result(envelope)], 2, dynamic_id=True)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert provider.calls == 2
        assert summary["outcomes"]["batched"] == 1
        assert summary["outcomes"]["accepted"] == 1
        await store.aclose()

    asyncio.run(scenario())


def test_a_result_that_fails_validation_in_a_batch_is_retried_on_its_own(tmp_path):
    async def scenario():
        bad = [{"canonical_name": "Acme Corp", "entity_type": "Company", "aliases": [],
                "description": "d", "source_chunk_id": "chunk-2", "confidence": 0.9,
                "evidence": "words that are not in the source at all"}]
        envelope = json.dumps({"results": [
            {"source_chunk_id": "chunk-1",
             "entities": payload_for("chunk-1")["entities"],
             "relationships": payload_for("chunk-1")["relationships"]},
            {"source_chunk_id": "chunk-2", "entities": bad, "relationships": []}]})
        store, provider, runner = start_batched(tmp_path, [good_result(envelope)], 2, dynamic_id=True)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert provider.calls == 2
        assert summary["outcomes"]["batched"] == 1
        assert summary["outcomes"]["accepted"] == 1
        await store.aclose()

    asyncio.run(scenario())


def test_the_flags_are_validated_and_recorded():
    plan, recorded = SCRIPT.apply_overrides(
        make_plan(), SCRIPT.parse_args(["--batch-size", "2", "--max-output-tokens", "8192"]))
    assert recorded == {"batch_size": 2, "max_output_tokens": 8192}
    assert [item.max_output_tokens for item in plan.providers] == [8192]
    with pytest.raises(BackendConfigError):
        SCRIPT.apply_overrides(make_plan(), SCRIPT.parse_args(["--batch-size", "99"]))
    with pytest.raises(BackendConfigError):
        SCRIPT.apply_overrides(make_plan(), SCRIPT.parse_args(["--max-output-tokens", "0"]))
