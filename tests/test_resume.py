"""The full-corpus loop: it continues, and it stops when a person is needed."""
from __future__ import annotations

import asyncio
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import fakeredis.aioredis

from app.extraction import idempotency
from tests.test_backend_runner import ONTOLOGY, make_chunk, make_plan

SPEC = importlib.util.spec_from_file_location(
    "run_backend_extraction",
    Path(__file__).resolve().parent.parent / "scripts" / "run_backend_extraction.py")
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def summary(accepted=0, empty=0, stopped=None, selected=1):
    outcomes = {"accepted": accepted, "cached": 0, "empty": empty, "locked": 0,
                "dead_lettered": 0, "remaining": 0}
    return {"run_id": "r", "chunks_selected": selected, "outcomes": outcomes,
            "stopped_early": stopped, "chunks_per_request": 1, "wall_seconds": 1.0,
            "chunks_per_minute": 1.0, "providers": [],
            "dead_lettered_waiting_review": 0, "dead_letter_queue": "graphintel:dlq",
            "reports_folder": "reports/x", "events_file": "reports/x/events.jsonl",
            "graph_nodes": {"entity_mentions": 0, "unique_nodes": 0,
                            "duplicates_merged": 0, "rule": "r"},
            "quality": {"status": "no labels", "reason": "none"},
            "measured": "measured", "not_measured": "not measured",
            "overrides": {}, "key_prefix": "graphintel", "section_aware": True}


def fake_runner(behaviour):
    class Runner:
        def __init__(self, plan, ontology, store, root, overrides=None, batch_size=1):
            self.plan = plan
            self.ontology = ontology
            self.store = store

        async def run(self, batch):
            return await behaviour(self.store, self.ontology, self.plan, batch)

    return Runner


def test_unfinished_chunks_skips_what_already_has_a_result():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        chunks = [make_chunk(1), make_chunk(2)]
        key = idempotency.result_key(ONTOLOGY.fingerprint(), chunks[0], "graphintel")
        await idempotency.store_result(store, key, {"accepted": True}, 600)
        pending = await SCRIPT.unfinished_chunks(store, chunks, ONTOLOGY, "graphintel")
        assert [chunk["chunk_id"] for chunk in pending] == ["chunk-2"]
        await store.aclose()

    asyncio.run(scenario())


def test_the_wait_for_a_daily_cap_is_until_utc_midnight():
    moment = datetime(2026, 12, 11, 23, 0, tzinfo=timezone.utc)
    assert SCRIPT.seconds_until_utc_midnight(moment) == 3600


def test_the_loop_stops_when_every_chunk_has_a_result():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        plan = make_plan()
        chunk = make_chunk(1)
        key = idempotency.result_key(ONTOLOGY.fingerprint(), chunk, plan.key_prefix)
        await idempotency.store_result(store, key, {"accepted": True}, 600)
        assert await SCRIPT.run_until_done(store, ONTOLOGY, plan, [chunk], {}, 1.0) == 0
        await store.aclose()

    asyncio.run(scenario())


def test_the_loop_keeps_going_until_the_file_is_done():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        plan = make_plan(chunk_count=1)
        chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]

        async def accepts(the_store, ontology, the_plan, batch):
            for chunk in batch:
                key = idempotency.result_key(ontology.fingerprint(), chunk,
                                             the_plan.key_prefix)
                await idempotency.store_result(the_store, key, {"accepted": True}, 600)
            return summary(accepted=len(batch), selected=len(batch))

        SCRIPT.BackendRunner = fake_runner(accepts)
        try:
            assert await SCRIPT.run_until_done(store, ONTOLOGY, plan, chunks, {}, 1.0) == 0
        finally:
            SCRIPT.BackendRunner = BackendRunnerReal
        assert await store.exists(idempotency.result_key(
            ONTOLOGY.fingerprint(), make_chunk(3), plan.key_prefix))
        await store.aclose()

    asyncio.run(scenario())


def test_the_loop_hands_back_when_a_person_is_needed():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        plan = make_plan()
        chunks = [make_chunk(1)]

        async def rejects(the_store, ontology, the_plan, batch):
            return summary(stopped={"category": "model_unavailable",
                                    "reason": "Every provider was disabled: model id",
                                    "what_happened": "the provider rejected the model id"})

        SCRIPT.BackendRunner = fake_runner(rejects)
        try:
            assert await SCRIPT.run_until_done(store, ONTOLOGY, plan, chunks, {}, 1.0) == 1
        finally:
            SCRIPT.BackendRunner = BackendRunnerReal
        await store.aclose()

    asyncio.run(scenario())


def test_the_loop_stops_when_a_pass_stores_nothing():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        plan = make_plan()
        chunks = [make_chunk(1)]

        async def dead_letters(the_store, ontology, the_plan, batch):
            return summary()

        SCRIPT.BackendRunner = fake_runner(dead_letters)
        try:
            assert await SCRIPT.run_until_done(store, ONTOLOGY, plan, chunks, {}, 1.0) == 1
        finally:
            SCRIPT.BackendRunner = BackendRunnerReal
        await store.aclose()

    asyncio.run(scenario())


def test_a_daily_cap_beyond_the_wait_limit_hands_back_instead_of_sleeping():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        plan = make_plan()
        chunks = [make_chunk(1)]

        async def capped(the_store, ontology, the_plan, batch):
            return summary(stopped={"category": "daily_cap",
                                    "reason": "Daily request cap reached.",
                                    "what_happened": "the daily request cap was reached"})

        SCRIPT.BackendRunner = fake_runner(capped)
        try:
            assert await SCRIPT.run_until_done(store, ONTOLOGY, plan, chunks, {}, 0.0) == 1
        finally:
            SCRIPT.BackendRunner = BackendRunnerReal
        await store.aclose()

    asyncio.run(scenario())


BackendRunnerReal = SCRIPT.BackendRunner
