"""Offline tests for the circuit breaker: pure transitions and Redis state."""
from __future__ import annotations

import asyncio

import fakeredis.aioredis

from app.extraction import circuit_breaker as cb
from app.extraction.backend_config import BreakerPlan

POLICY = BreakerPlan(failure_streak_to_open=3, cooldown_seconds=60.0)


def test_decide_states():
    closed = cb.BreakerState(cb.CLOSED, 0, 0.0)
    assert cb.decide(closed, 60.0, now=100.0) == "allow"
    open_fresh = cb.BreakerState(cb.OPEN, 3, 90.0)
    assert cb.decide(open_fresh, 60.0, now=100.0) == "deny"
    open_cooled = cb.BreakerState(cb.OPEN, 3, 10.0)
    assert cb.decide(open_cooled, 60.0, now=100.0) == "probe"
    half_open = cb.BreakerState(cb.HALF_OPEN, 3, 10.0)
    assert cb.decide(half_open, 60.0, now=100.0) == "probe"


def test_streak_trips_at_threshold():
    state = cb.initial_state()
    state = cb.next_after_failure(state, 3, True, now=1.0)
    assert state.state == cb.CLOSED and state.streak == 1
    state = cb.next_after_failure(state, 3, True, now=2.0)
    state = cb.next_after_failure(state, 3, True, now=3.0)
    assert state.state == cb.OPEN and state.opened_at == 3.0


def test_uncounted_failure_changes_nothing():
    state = cb.BreakerState(cb.CLOSED, 2, 0.0)
    assert cb.next_after_failure(state, 3, False, now=5.0) == state


def test_failed_probe_reopens_at_once():
    half_open = cb.BreakerState(cb.HALF_OPEN, 3, 10.0)
    state = cb.next_after_failure(half_open, 3, True, now=99.0)
    assert state.state == cb.OPEN and state.opened_at == 99.0


def test_success_closes():
    assert cb.next_after_success() == cb.initial_state()


def test_redis_roundtrip_and_cooldown():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        for _ in range(3):
            state = await cb.record_failure(store, "gemini", POLICY, True, now=10.0)
        assert state.state == cb.OPEN
        assert await cb.allows(store, "gemini", POLICY, now=20.0) == "deny"
        assert await cb.allows(store, "gemini", POLICY, now=80.0) == "probe"
        loaded = await cb.load_state(store, "gemini")
        assert loaded.state == cb.HALF_OPEN
        await cb.record_success(store, "gemini")
        assert (await cb.load_state(store, "gemini")).state == cb.CLOSED
        await store.aclose()

    asyncio.run(scenario())


def test_circuit_breaker_class_shape():
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        breaker = cb.CircuitBreaker(store, "gemini", POLICY)
        assert await breaker.allow_request() == "allow"
        for _ in range(3):
            state = await breaker.record_failure(True)
        assert state.state == cb.OPEN
        assert await breaker.allow_request() == "deny"
        await breaker.record_success()
        assert (await breaker.state()).state == cb.CLOSED
        await store.aclose()

    asyncio.run(scenario())
