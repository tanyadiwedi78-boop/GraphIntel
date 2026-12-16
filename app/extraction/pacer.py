"""Async sliding-window pacing per provider: RPM spacing plus a TPM window.

The token window is the provider's published limit less a safety margin, because the
estimate is characters over four and a provider counts real tokens. A request larger
than the whole window cannot be paced into it, so it says so instead of waiting for a
window that will never be big enough.
"""
from __future__ import annotations

import asyncio
import time
from typing import List, Optional, Tuple


# Published limits are not the working limit: keep a margin for the difference between
# an estimated token and a real one, and for the answer being longer than expected.
TPM_HEADROOM = 0.85


def working_window(tpm: Optional[int]) -> Optional[int]:
    """The token window to actually pace against, or None when the provider has no limit."""
    if tpm is None:
        return None
    return max(1, int(tpm * TPM_HEADROOM))


class Pacer:
    """One Pacer per provider; workers share it through the guard lock."""

    def __init__(self, rpm: float, tpm: Optional[int]) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.window = working_window(tpm)
        self.last_start = 0.0
        self.token_events: List[Tuple[float, int]] = []
        self.guard = asyncio.Lock()

    def _prune(self, now: float) -> None:
        self.token_events = [(started, amount) for started, amount in self.token_events
                             if now - started < 60]

    def _reserved_window(self, now: float) -> int:
        self._prune(now)
        return sum(amount for _, amount in self.token_events)

    def _wait_seconds(self, reserved: int, now: float) -> Tuple[float, str]:
        """How long to wait, and which limit asked for it.

        The two waits are not additive: a request waits for the larger of them, so the
        answer names the one that bound rather than reporting both as if they added up.
        """
        requests_wait = max(0.0, self.last_start + 60.0 / self.rpm - now)
        if self.window is None:
            return requests_wait, "requests"
        tokens_wait = 0.0
        if self.token_events and self._reserved_window(now) + reserved > self.window:
            tokens_wait = 60.0 - (now - self.token_events[0][0])
        if tokens_wait > requests_wait:
            return tokens_wait, "tokens"
        return requests_wait, "requests"

    async def acquire(self, reserved_tokens: int) -> Tuple[float, str]:
        """Wait until one more request fits the provider's RPM and TPM windows.

        Returns how long it waited and which limit asked for it, so a run can say whether
        the requests-a-minute budget or the tokens-a-minute budget was what held it back.
        """
        if self.window is not None and reserved_tokens > self.window:
            raise ValueError("one request needs " + str(reserved_tokens)
                             + " tokens and this provider's window is " + str(self.window)
                             + " (85% of " + str(self.tpm) + " tokens per minute): raise tpm "
                             "in configs/backend.yaml or lower the output cap")
        async with self.guard:
            now = time.monotonic()
            wait, cause = self._wait_seconds(reserved_tokens, now)
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            if (self.window is not None
                    and self._reserved_window(now) + reserved_tokens > self.window):
                raise ValueError("the provider token window did not clear after waiting "
                                 + str(self.window) + " tokens a minute")
            self.last_start = now
            self.token_events.append((now, reserved_tokens))
            if wait <= 0:
                return 0.0, ""
            return wait, cause
