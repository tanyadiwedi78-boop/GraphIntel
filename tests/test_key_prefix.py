"""One configurable prefix decides where the cache and the stats live."""
from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest

from app.extraction import idempotency
from app.extraction.backend_config import (
    DEFAULT_KEY_PREFIX, BackendConfigError, load_backend_config,
)
from app.extraction.backend_runner import BackendRunner
from tests.test_backend_config import VALID, write
from tests.test_backend_runner import FakeProvider, ONTOLOGY, make_chunk, make_plan, start


def result_key(prefix, number=1):
    return idempotency.result_key(ONTOLOGY.fingerprint(), make_chunk(number), prefix)


def test_the_default_prefix_keeps_todays_keys(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["accepted"] == 1
        assert summary["key_prefix"] == "graphintel"
        assert summary["dead_letter_queue"] == "graphintel:dlq"
        assert await store.exists(result_key("graphintel"))
        assert await store.exists("graphintel:stats:openrouter")
        assert not await store.exists(result_key("abtest"))
        await store.aclose()

    asyncio.run(scenario())


def test_an_overridden_prefix_reads_and_writes_only_under_itself(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [], key_prefix="abtest")
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["accepted"] == 1
        assert summary["key_prefix"] == "abtest"
        assert summary["dead_letter_queue"] == "abtest:dlq"
        assert await store.exists(result_key("abtest"))
        assert await store.exists("abtest:stats:openrouter")
        assert not await store.exists(result_key("graphintel"))
        assert not await store.exists("graphintel:stats:openrouter")
        await store.aclose()

    asyncio.run(scenario())


def test_two_prefixes_do_not_see_each_others_records(tmp_path):
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        provider = FakeProvider("openrouter", "fake:free", [])
        first = BackendRunner(make_plan(key_prefix="one"), ONTOLOGY, store, tmp_path,
                              providers=[provider])
        await first.run([make_chunk(1)])
        assert provider.calls == 1
        second = BackendRunner(make_plan(key_prefix="two"), ONTOLOGY, store, tmp_path,
                               providers=[provider])
        summary = await second.run([make_chunk(1)])
        assert summary["outcomes"]["accepted"] == 1
        assert provider.calls == 2
        again = BackendRunner(make_plan(key_prefix="one"), ONTOLOGY, store, tmp_path,
                              providers=[provider])
        summary = await again.run([make_chunk(1)])
        assert summary["outcomes"]["cached"] == 1
        assert provider.calls == 2
        assert await store.exists(result_key("one"))
        assert await store.exists(result_key("two"))
        await store.aclose()

    asyncio.run(scenario())


def test_the_prefix_comes_from_config_and_is_validated(tmp_path):
    assert load_backend_config(write(tmp_path, VALID)).key_prefix == DEFAULT_KEY_PREFIX
    chosen = VALID.replace("  redis_url: redis://localhost:6379/0",
                           "  redis_url: redis://localhost:6379/0\n  key_prefix: abtest")
    assert load_backend_config(write(tmp_path, chosen)).key_prefix == "abtest"
    bad = VALID.replace("  redis_url: redis://localhost:6379/0",
                        "  redis_url: redis://localhost:6379/0\n  key_prefix: Bad Prefix")
    with pytest.raises(BackendConfigError):
        load_backend_config(write(tmp_path, bad))
