"""Offline tests for chunk idempotency keys, claims and cached results."""
from __future__ import annotations

import asyncio

import fakeredis.aioredis

from app.extraction import idempotency

CHUNK = {"chunk_id": "chunk-1", "text": "Acme Corp develops the Widget Engine."}
VERSION = "abc123ontology"


def test_key_binds_chunk_ontology_and_text():
    key = idempotency.result_key(VERSION, CHUNK)
    assert "chunk-1" in key and VERSION in key
    changed = {"chunk_id": "chunk-1", "text": "Acme Corp develops something else."}
    assert idempotency.result_key(VERSION, changed) != key
    other = {"chunk_id": "chunk-2", "text": CHUNK["text"]}
    assert idempotency.result_key(VERSION, other) != key


def test_claim_release_cycle():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        lock = idempotency.lock_key(VERSION, CHUNK)
        token = await idempotency.claim(store, lock, 60)
        assert token
        assert await idempotency.claim(store, lock, 60) == ""
        await idempotency.release(store, lock, "not-our-token")
        assert await idempotency.claim(store, lock, 60) == ""
        await idempotency.release(store, lock, token)
        assert await idempotency.claim(store, lock, 60) != ""
        await store.aclose()

    asyncio.run(scenario())


def test_result_roundtrip():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        key = idempotency.result_key(VERSION, CHUNK)
        assert await idempotency.read_result(store, key) is None
        record = {"chunk_id": "chunk-1", "accepted": True, "entities": [1, 2]}
        await idempotency.store_result(store, key, record, 60)
        assert await idempotency.read_result(store, key) == record
        await store.aclose()

    asyncio.run(scenario())
