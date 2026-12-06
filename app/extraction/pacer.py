"""Async sliding-window pacing per provider: RPM spacing plus a TPM window."""
from __future__ import annotations

import asyncio
import time
from typing import List, Optional, Tuple


class Pacer:
    """One Pacer per provider; workers share it through the guard lock."""

    def __init__(self, rpm: float, tpm: Optional[int]) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.last_start = 0.0
        self.token_events: List[Tuple[float, int]] = []
        self.guard = asyncio.Lock()

    def _prune(self, now: float) -> None:
        self.token_events = [(started, amount) for started, amount in self.token_events
                             if now - started < 60]

    def _reserved_window(self, now: float) -> int:
        self._prune(now)
        return sum(amount for _, amount in self.token_events)

    def _wait_seconds(self, reserved: int, now: float) -> float:
        wait = max(0.0, self.last_start + 60.0 / self.rpm - now)
        if self.tpm is None:
            return wait
        if self.token_events and self._reserved_window(now) + reserved > self.tpm:
            wait = max(wait, 60.0 - (now - self.token_events[0][0]))
        return wait

    async def acquire(self, reserved_tokens: int) -> None:
        """Wait until one more request fits the provider's RPM and TPM windows."""
        if self.tpm is not None and reserved_tokens > self.tpm:
            raise ValueError("one request exceeds the provider token window")
        async with self.guard:
            now = time.monotonic()
            wait = self._wait_seconds(reserved_tokens, now)
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            if self.tpm is not None and self._reserved_window(now) + reserved_tokens > self.tpm:
                raise ValueError("token window did not clear")
            self.last_start = now
            self.token_events.append((now, reserved_tokens))
