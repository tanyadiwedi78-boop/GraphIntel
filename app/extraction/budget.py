"""Atomic per-provider token budget guard in Redis.

The reservation is one INCRBY command, so two workers can never both pass
the budget check at the same time. The reserved amount is the conservative
per-request estimate; the actual usage settles after the call, so a stopped
run never leaves a phantom reservation behind.
"""
from __future__ import annotations

from typing import Optional

from app.extraction.backend_config import DEFAULT_KEY_PREFIX


async def reserve(store, provider: str, amount: int, budget: Optional[int],
                  prefix: str = DEFAULT_KEY_PREFIX) -> bool:
    """Atomically take `amount` from the provider budget; False when it overflows."""
    if budget is None:
        return True
    key = prefix + ":budget:" + provider
    total = await store.incrby(key, amount)
    if total > budget:
        await store.decrby(key, amount)
        return False
    return True


async def settle(store, provider: str, reserved: int, actual: Optional[int],
                 budget: Optional[int], prefix: str = DEFAULT_KEY_PREFIX) -> None:
    """Give back the unused part of a reservation once usage is known."""
    if budget is None:
        return
    returned = reserved if actual is None else max(0, reserved - actual)
    if returned:
        await store.decrby(prefix + ":budget:" + provider, returned)


async def used(store, provider: str, prefix: str = DEFAULT_KEY_PREFIX) -> int:
    raw = await store.get(prefix + ":budget:" + provider)
    if raw is None:
        return 0
    return int(raw)
