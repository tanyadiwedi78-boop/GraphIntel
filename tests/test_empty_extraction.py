"""A valid answer with no entities is not an extraction."""
from __future__ import annotations

import asyncio
import json

from tests.test_backend_runner import good_result, make_chunk, start_two

EMPTY = '{"entities": [], "relationships": []}'


def read_lines(folder, name):
    files = list(folder.glob("*/" + name))
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def test_empty_answer_moves_to_the_next_provider(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [good_result(EMPTY)], [], concurrency=1)
        summary = await runner.run([make_chunk(1)])
        assert first.calls == 1
        assert second.calls == 1
        assert summary["outcomes"]["accepted"] == 1
        assert summary["outcomes"]["empty"] == 0
        stats = await store.hgetall("graphintel:stats:openrouter")
        assert stats["failures_empty_extraction"] == "1"
        assert summary["providers"][0]["failures"]["empty_extraction"] == 1
        events = read_lines(tmp_path, "events.jsonl")
        assert any(e.get("category") == "empty_extraction" for e in events)
        await store.aclose()

    asyncio.run(scenario())


def test_empty_from_every_provider_is_stored_as_empty_not_dead_lettered(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [good_result(EMPTY)], [good_result(EMPTY)], concurrency=1)
        summary = await runner.run([make_chunk(1)])
        assert first.calls == 1
        assert second.calls == 1
        assert summary["outcomes"]["empty"] == 1
        assert summary["outcomes"]["accepted"] == 0
        assert summary["outcomes"]["dead_lettered"] == 0
        assert summary["dead_lettered_waiting_review"] == 0
        line = read_lines(tmp_path, "results.jsonl")[0]
        assert line["empty"] is True
        assert line["accepted"] is False
        assert line["entities"] == 0
        events = read_lines(tmp_path, "events.jsonl")
        assert any(e["event"] == "stored_empty" for e in events)
        await store.aclose()

    asyncio.run(scenario())


def test_stored_empty_is_reused_and_counted_empty_on_the_next_run(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [good_result(EMPTY)], [good_result(EMPTY)], concurrency=1)
        await runner.run([make_chunk(1)])
        again = type(runner)(runner.plan, runner.ontology, store, tmp_path,
                             providers=[first, second])
        summary = await again.run([make_chunk(1)])
        assert summary["outcomes"]["empty"] == 1
        assert first.calls == 1
        assert second.calls == 1
        await store.aclose()

    asyncio.run(scenario())
