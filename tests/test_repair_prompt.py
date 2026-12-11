"""A rejected answer is repaired once with the reason; other failures just retry."""
from __future__ import annotations

import asyncio

import fakeredis.aioredis

from app.extraction.backend_runner import BackendRunner
from app.extraction.providers import CallFailure
from tests.test_backend_runner import (
    FakeProvider, ONTOLOGY, TEXT, good_result, make_chunk, make_plan,
)

BAD_SHAPE = '{"entities": "this is not a list of entities", "relationships": []}'


class RecordingProvider(FakeProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []

    def call(self, prompt, schema):
        self.prompts.append(prompt)
        return super().call(prompt, schema)


def run_with(tmp_path, steps):
    store = fakeredis.aioredis.FakeRedis(decode_responses=True)
    provider = RecordingProvider("openrouter", "fake:free", steps)
    runner = BackendRunner(make_plan(), ONTOLOGY, store, tmp_path, providers=[provider])
    return store, provider, runner


def test_a_rejected_answer_is_repaired_with_the_reason_and_the_same_source(tmp_path):
    async def scenario():
        store, provider, runner = run_with(tmp_path, [good_result(BAD_SHAPE), good_result()])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["accepted"] == 1
        assert provider.calls == 2
        first, second = provider.prompts
        assert second.startswith(first)
        assert "REPAIR NEEDED" in second
        assert "entities" in second
        assert "entities: Input should be a valid array" in second
        assert "Your previous answer began: " in second
        assert TEXT in second
        await store.aclose()

    asyncio.run(scenario())


def test_a_server_error_retries_the_identical_prompt(tmp_path):
    async def scenario():
        store, provider, runner = run_with(
            tmp_path, [CallFailure("http_failure", 500), good_result()])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["accepted"] == 1
        assert provider.calls == 2
        assert provider.prompts[0] == provider.prompts[1]
        assert "REPAIR NEEDED" not in provider.prompts[1]
        await store.aclose()

    asyncio.run(scenario())


def test_a_second_rejection_does_not_repair_twice(tmp_path):
    async def scenario():
        store, provider, runner = run_with(
            tmp_path, [good_result(BAD_SHAPE), good_result(BAD_SHAPE)])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["dead_lettered"] == 1
        assert provider.calls == 2
        assert "REPAIR NEEDED" in provider.prompts[1]
        await store.aclose()

    asyncio.run(scenario())
