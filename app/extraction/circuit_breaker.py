"""Per-provider circuit breaker, persisted in Redis so restarts keep it.

429s, 5xx and transport failures count as provider health. Schema and
validation problems belong to one chunk and go to the dead-letter queue;
they never trip the breaker. States: closed (calls flow), open (calls
skipped until the cooldown passes), half-open (one probe call decides).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from app.extraction.backend_config import DEFAULT_KEY_PREFIX

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"
BREAKER_CATEGORIES = frozenset({"rate_limit", "server_error", "timeout", "unknown_error"})


@dataclass(frozen=True)
class BreakerState:
    state: str
    streak: int
    opened_at: float


def initial_state() -> BreakerState:
    return BreakerState(CLOSED, 0, 0.0)


def decide(breaker: BreakerState, cooldown_seconds: float, now: float) -> str:
    """'allow', 'probe' or 'deny' for the next call attempt."""
    if breaker.state == CLOSED:
        return "allow"
    if breaker.state == OPEN:
        if now - breaker.opened_at >= cooldown_seconds:
            return "probe"
        return "deny"
    return "probe"


def next_after_success() -> BreakerState:
    return BreakerState(CLOSED, 0, 0.0)


def next_after_failure(breaker: BreakerState, streak_to_open: int, counted: bool,
                       now: float) -> BreakerState:
    """One failed probe reopens at once; otherwise the streak decides."""
    if not counted:
        return breaker
    if breaker.state == HALF_OPEN:
        return BreakerState(OPEN, breaker.streak + 1, now)
    streak = breaker.streak + 1
    if streak >= streak_to_open:
        return BreakerState(OPEN, streak, now)
    return BreakerState(CLOSED, streak, 0.0)


async def load_state(store, provider: str,
                     prefix: str = DEFAULT_KEY_PREFIX) -> BreakerState:
    raw = await store.hgetall(prefix + ":breaker:" + provider)
    if not raw:
        return initial_state()
    try:
        return BreakerState(str(raw.get("state", CLOSED)),
                            int(raw.get("streak", 0)),
                            float(raw.get("opened_at", 0.0)))
    except (TypeError, ValueError):
        return initial_state()


async def _save_state(store, provider: str, breaker: BreakerState,
                      prefix: str = DEFAULT_KEY_PREFIX) -> None:
    await store.hset(prefix + ":breaker:" + provider, mapping={
        "state": breaker.state,
        "streak": str(breaker.streak),
        "opened_at": str(breaker.opened_at),
    })


async def allows(store, provider: str, policy, now: float = None,
                 prefix: str = DEFAULT_KEY_PREFIX) -> str:
    """'allow', 'probe' or 'deny'; an expired cooldown becomes one probe."""
    if now is None:
        now = time.monotonic()
    breaker = await load_state(store, provider, prefix)
    decision = decide(breaker, policy.cooldown_seconds, now)
    if decision == "probe" and breaker.state == OPEN:
        await _save_state(store, provider, BreakerState(HALF_OPEN, breaker.streak,
                                                        breaker.opened_at), prefix)
    return decision


async def record_success(store, provider: str,
                         prefix: str = DEFAULT_KEY_PREFIX) -> None:
    await _save_state(store, provider, next_after_success(), prefix)


async def record_failure(store, provider: str, policy, counted: bool,
                         now: float = None,
                         prefix: str = DEFAULT_KEY_PREFIX) -> BreakerState:
    if now is None:
        now = time.monotonic()
    breaker = await load_state(store, provider, prefix)
    breaker = next_after_failure(breaker, policy.failure_streak_to_open, counted, now)
    await _save_state(store, provider, breaker, prefix)
    return breaker


class CircuitBreaker:
    """One provider's breaker: allow_request, record_success, record_failure."""

    def __init__(self, store, provider: str, policy,
                 prefix: str = DEFAULT_KEY_PREFIX) -> None:
        self.store = store
        self.provider = provider
        self.policy = policy
        self.prefix = prefix

    async def allow_request(self) -> str:
        return await allows(self.store, self.provider, self.policy, prefix=self.prefix)

    async def record_success(self) -> None:
        await record_success(self.store, self.provider, self.prefix)

    async def record_failure(self, counted: bool) -> BreakerState:
        return await record_failure(self.store, self.provider, self.policy, counted,
                                    prefix=self.prefix)

    async def state(self) -> BreakerState:
        return await load_state(self.store, self.provider, self.prefix)
