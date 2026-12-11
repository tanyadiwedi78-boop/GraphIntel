"""A cached record is reused only when it holds entities or is a verified empty."""
from __future__ import annotations

import asyncio
import json

from app.extraction import idempotency
from app.extraction.backend_runner import POLICY_VERSION
from tests.test_backend_runner import ONTOLOGY, VALID_PAYLOAD, good_result, make_chunk, start

EMPTY = '{"entities": [], "relationships": []}'


def old_empty():
    return {"chunk_id": "chunk-1", "accepted": True, "entities": [], "relationships": [],
            "provider": "groq", "served_model": "old-model", "run_id": "oldrun",
            "schema_pass": True, "problems": [], "raw_text": EMPTY}


async def seed(store, record):
    key = idempotency.result_key(ONTOLOGY.fingerprint(), make_chunk(1))
    await idempotency.store_result(store, key, record, 3600)
    return key


def test_empty_cached_record_is_re_extracted_and_set_aside(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        key = await seed(store, old_empty())
        summary = await runner.run([make_chunk(1)])
        assert provider.calls == 1
        assert summary["outcomes"]["accepted"] == 1
        assert summary["outcomes"]["cached"] == 0
        assert summary["cache_rejected_empty"] == 1
        stored = json.loads(await store.get(key))
        assert stored["entities"]
        assert stored["run_id"] == runner.run_id
        kept = (runner.folder / "superseded_cache.jsonl").read_text().splitlines()
        assert len(kept) == 1
        line = json.loads(kept[0])
        assert line["chunk_id"] == "chunk-1"
        assert line["provider"] == "groq"
        assert line["served_model"] == "old-model"
        assert line["run_id"] == "oldrun"
        assert line["raw_text"] == EMPTY
        assert "reason" in line
        events = (runner.folder / "events.jsonl").read_text()
        assert "cache_rejected_empty" in events
        await store.aclose()

    asyncio.run(scenario())


def test_cached_record_with_entities_is_still_reused(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        await runner.run([make_chunk(1)])
        again = type(runner)(runner.plan, ONTOLOGY, store, tmp_path, providers=[provider])
        summary = await again.run([make_chunk(1)])
        assert provider.calls == 1
        assert summary["outcomes"]["cached"] == 1
        assert summary["cache_rejected_empty"] == 0
        assert not (again.folder / "superseded_cache.jsonl").exists()
        await store.aclose()

    asyncio.run(scenario())


def test_verified_empty_from_this_version_is_reused(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [good_result(EMPTY)])
        await runner.run([make_chunk(1)])
        assert provider.calls == 1
        again = type(runner)(runner.plan, ONTOLOGY, store, tmp_path, providers=[provider])
        summary = await again.run([make_chunk(1)])
        assert provider.calls == 1
        assert summary["outcomes"]["empty"] == 1
        assert summary["cache_rejected_empty"] == 0
        await store.aclose()

    asyncio.run(scenario())


def test_verified_empty_from_an_older_version_is_re_extracted(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        record = old_empty()
        record.update(empty=True, policy="backend-multi-provider-v0")
        await seed(store, record)
        summary = await runner.run([make_chunk(1)])
        assert provider.calls == 1
        assert summary["cache_rejected_empty"] == 1
        assert POLICY_VERSION != "backend-multi-provider-v0"
        await store.aclose()

    asyncio.run(scenario())
