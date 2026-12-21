"""Offline tests for the cache key and the local store used when Redis is absent."""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import cache


def test_the_key_changes_with_the_text_the_prompt_and_the_models():
    base = cache.cache_key("chunk text", "expanded-source-v3", ["gemini/a"])
    assert base == cache.cache_key("chunk text", "expanded-source-v3", ["gemini/a"])
    assert base != cache.cache_key("other text", "expanded-source-v3", ["gemini/a"])
    assert base != cache.cache_key("chunk text", "expanded-source-v4", ["gemini/a"])
    assert base != cache.cache_key("chunk text", "expanded-source-v3", ["gemini/b"])


def test_the_prefix_names_the_prompt_and_the_model_chain():
    prefix = cache.cache_prefix("cleanpipe", "expanded-source-v3", ["gemini/a", "groq/b"])
    assert prefix.startswith("cleanpipe:expanded-source-v3:")
    assert cache.cache_prefix("cleanpipe", "expanded-source-v3", ["gemini/a", "groq/b"]) == prefix
    assert cache.cache_prefix("cleanpipe", "expanded-source-v3", ["gemini/a"]) != prefix


def test_the_local_store_reads_and_writes_a_result(tmp_path):
    path = tmp_path / "local-cache.jsonl"

    async def scenario():
        store = cache.FileStore(path)
        assert await store.ping() is True
        await store.set("cleanpipe:result:x", "{}", ex=60)
        assert await store.get("cleanpipe:result:x") == "{}"
        await store.aclose()
        reopened = cache.FileStore(path)
        assert await reopened.get("cleanpipe:result:x") == "{}"
        await reopened.aclose()

    asyncio.run(scenario())


def test_the_local_store_expires_a_key(tmp_path):
    async def scenario():
        store = cache.FileStore(tmp_path / "cache.jsonl")
        await store.set("lock", "token", nx=True, ex=0)
        await asyncio.sleep(0.01)
        assert await store.get("lock") is None
        await store.aclose()

    asyncio.run(scenario())


def test_the_local_store_takes_a_lock_only_once(tmp_path):
    async def scenario():
        store = cache.FileStore(tmp_path / "cache.jsonl")
        first = await store.set("lock", "one", nx=True, ex=60)
        second = await store.set("lock", "two", nx=True, ex=60)
        assert first is True
        assert second is False
        assert await store.get("lock") == "one"
        await store.aclose()

    asyncio.run(scenario())


def test_the_local_store_keeps_counters_and_hashes(tmp_path):
    async def scenario():
        store = cache.FileStore(tmp_path / "cache.jsonl")
        assert await store.incr("daily") == 1
        assert await store.incrby("daily", 4) == 5
        assert await store.decrby("daily", 2) == 3
        await store.hincrby("stats", "calls", 1)
        await store.hset("breaker", mapping={"state": "closed"})
        assert await store.hgetall("stats") == {"calls": "1"}
        assert await store.hgetall("breaker") == {"state": "closed"}
        await store.rpush("dlq", "one")
        assert await store.llen("dlq") == 1
        await store.aclose()

    asyncio.run(scenario())


def test_the_local_pipeline_releases_only_its_own_lock(tmp_path):
    async def scenario():
        store = cache.FileStore(tmp_path / "cache.jsonl")
        await store.set("lock", "ours", ex=60)
        async with store.pipeline(transaction=True) as pipe:
            await pipe.watch("lock")
            pipe.multi()
            pipe.delete("lock")
            await pipe.execute()
        assert await store.get("lock") is None

        await store.set("lock", "theirs", ex=60)
        async with store.pipeline(transaction=True) as pipe:
            await pipe.watch("lock")
            await store.set("lock", "taken over", ex=60)
            pipe.multi()
            pipe.delete("lock")
            try:
                await pipe.execute()
                changed = False
            except Exception:
                changed = True
        assert changed is True
        assert await store.get("lock") == "taken over"
        await store.aclose()

    asyncio.run(scenario())
