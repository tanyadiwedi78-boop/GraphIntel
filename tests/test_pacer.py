"""The token window: wait, do not send, and say so when a request cannot fit.

A fake clock stands in for the wall clock, so a minute of waiting is instant here.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import pacer as pacer_step
from app.extraction.extract_answers import reserved_tokens


def fake_clock(monkeypatch, start: float = 1000.0):
    """A clock that only moves when something sleeps, and a record of every sleep."""
    state = {"now": start}
    sleeps = []

    def monotonic():
        return state["now"]

    async def sleep(seconds):
        sleeps.append(seconds)
        state["now"] = state["now"] + seconds

    monkeypatch.setattr(pacer_step.time, "monotonic", monotonic)
    monkeypatch.setattr(pacer_step.asyncio, "sleep", sleep)
    return state, sleeps


def test_the_window_keeps_fifteen_percent_in_hand():
    assert pacer_step.working_window(250000) == 212500
    assert pacer_step.working_window(8000) == 6800
    assert pacer_step.working_window(None) is None


def test_the_reservation_counts_the_prompt_and_the_output_cap():
    text = "x" * 4000
    assert reserved_tokens(text) == 1001
    assert reserved_tokens(text, "y" * 2800, 2000) == 1001 + 701 + 2000
    assert reserved_tokens(text, "", 0) == reserved_tokens(text)


def test_a_request_that_would_exceed_the_window_waits_instead_of_sending(monkeypatch):
    state, sleeps = fake_clock(monkeypatch)
    pacer = pacer_step.Pacer(rpm=6000.0, tpm=100)
    asyncio.run(pacer.acquire(60))
    assert sleeps == []
    asyncio.run(pacer.acquire(60))
    assert sleeps == [60.0]
    assert pacer._reserved_window(state["now"]) == 60


def test_a_run_under_the_window_is_not_delayed(monkeypatch):
    state, sleeps = fake_clock(monkeypatch)
    pacer = pacer_step.Pacer(rpm=6000.0, tpm=10000)
    asyncio.run(pacer.acquire(60))
    asyncio.run(pacer.acquire(60))
    assert all(seconds < 1.0 for seconds in sleeps)


def test_a_request_larger_than_the_window_says_so_instead_of_waiting(monkeypatch):
    state, sleeps = fake_clock(monkeypatch)
    pacer = pacer_step.Pacer(rpm=6000.0, tpm=100)
    with pytest.raises(ValueError) as raised:
        asyncio.run(pacer.acquire(200))
    assert "85% of 100" in str(raised.value)
    assert "configs/backend.yaml" in str(raised.value)
    assert sleeps == []


def test_a_provider_without_a_token_limit_is_paced_on_requests_only(monkeypatch):
    state, sleeps = fake_clock(monkeypatch)
    pacer = pacer_step.Pacer(rpm=60.0, tpm=None)
    asyncio.run(pacer.acquire(10))
    assert sleeps == []
    asyncio.run(pacer.acquire(10))
    assert sum(sleeps) == pytest.approx(1.0)
    assert pacer.window is None


def test_the_pacer_says_which_limit_asked_for_the_wait(monkeypatch):
    state, sleeps = fake_clock(monkeypatch)
    token_paced = pacer_step.Pacer(rpm=6000.0, tpm=100)
    assert asyncio.run(token_paced.acquire(60)) == (0.0, "")
    assert asyncio.run(token_paced.acquire(60)) == (60.0, "tokens")
    request_paced = pacer_step.Pacer(rpm=60.0, tpm=None)
    assert asyncio.run(request_paced.acquire(10)) == (0.0, "")
    assert asyncio.run(request_paced.acquire(10)) == (1.0, "requests")
