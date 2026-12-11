"""The summary says which served model answered, not just which provider."""
from __future__ import annotations

import asyncio
import json

import fakeredis.aioredis

from app.extraction.backend_runner import BackendRunner
from tests.test_backend_runner import (
    ONTOLOGY, VALID_PAYLOAD, good_result, make_chunk, make_plan,
)
from tests.test_repair_prompt import RecordingProvider


def served(model, payload=VALID_PAYLOAD):
    result = good_result(payload)
    result["raw_envelope"] = json.dumps(
        {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": payload}}]})
    return result


def payload_for(number):
    return VALID_PAYLOAD.replace("chunk-1", "chunk-" + str(number))


def run_with(tmp_path, steps):
    store = fakeredis.aioredis.FakeRedis(decode_responses=True)
    provider = RecordingProvider("openrouter", "vendor/first:free", steps)
    runner = BackendRunner(make_plan(), ONTOLOGY, store, tmp_path, providers=[provider])
    return store, provider, runner


def test_each_served_model_gets_its_own_count(tmp_path):
    async def scenario():
        store, provider, runner = run_with(
            tmp_path, [served("vendor/first:free", payload_for(1)),
                       served("vendor/second:free", payload_for(2))])
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert summary["outcomes"]["accepted"] == 2
        models = summary["providers"][0]["models"]
        assert models["vendor/first:free"] == {"calls": 1, "accepted": 1, "failures": {}}
        assert models["vendor/second:free"] == {"calls": 1, "accepted": 1, "failures": {}}
        assert summary["providers"][0]["accepted"] == 2
        await store.aclose()

    asyncio.run(scenario())


def test_an_envelope_without_a_model_name_counts_only_for_the_provider(tmp_path):
    async def scenario():
        store, provider, runner = run_with(tmp_path, [])
        summary = await runner.run([make_chunk(1)])
        assert summary["providers"][0]["accepted"] == 1
        assert summary["providers"][0]["models"] == {}
        await store.aclose()

    asyncio.run(scenario())
