"""Offline tests for the model call retry in step 06: limits are waited out, keys are not."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "retry_step_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


agent = load_step("06_agent.py")
from app.extraction.providers import CallFailure


class FakeClient:
    """A client that fails the given number of times, then answers."""

    def __init__(self, failures: list) -> None:
        self.failures = list(failures)
        self.calls = 0

    def call(self, system: str, user: str, schema: dict) -> dict:
        """Raise the next failure, or answer once they are spent."""
        self.calls = self.calls + 1
        if self.failures:
            raise self.failures.pop(0)
        return {"raw_text": "answered"}


def sleeper():
    """A sleep stand-in that records the waits instead of sleeping."""
    waits = []

    def pause(seconds: float) -> None:
        waits.append(seconds)

    return waits, pause


def test_a_rate_limit_is_waited_out_and_the_call_is_made_again():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 429, retry_after=7)])
    assert agent.call_with_retry(client, "s", "u", sleep=pause) == "answered"
    assert client.calls == 2
    assert waits == [7.0]


def test_a_retry_after_is_capped():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 429, retry_after=600)])
    agent.call_with_retry(client, "s", "u", sleep=pause)
    assert waits == [agent.MAX_RETRY_WAIT]


def test_a_limit_without_a_retry_after_uses_backoff():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 429)])
    agent.call_with_retry(client, "s", "u", sleep=pause)
    assert 2.0 <= waits[0] <= 3.0


def test_a_server_error_is_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 503)])
    assert agent.call_with_retry(client, "s", "u", sleep=pause) == "answered"
    assert client.calls == 2


def test_a_transport_failure_is_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("transport_error")])
    assert agent.call_with_retry(client, "s", "u", sleep=pause) == "answered"
    assert client.calls == 2


def test_an_auth_failure_is_not_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 401)])
    with pytest.raises(SystemExit) as raised:
        agent.call_with_retry(client, "s", "u", sleep=pause)
    assert client.calls == 1
    assert waits == []
    assert "auth" in str(raised.value)


def test_a_payment_failure_is_not_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 402)])
    with pytest.raises(SystemExit) as raised:
        agent.call_with_retry(client, "s", "u", sleep=pause)
    assert client.calls == 1
    assert "payment" in str(raised.value)


def test_a_quota_wall_is_not_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 429, message="You exceeded your current quota")])
    with pytest.raises(SystemExit):
        agent.call_with_retry(client, "s", "u", sleep=pause)
    assert client.calls == 1


def test_a_bad_request_is_not_retried():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 400)])
    with pytest.raises(SystemExit):
        agent.call_with_retry(client, "s", "u", sleep=pause)
    assert client.calls == 1


def test_it_gives_up_after_the_bounded_number_of_attempts():
    waits, pause = sleeper()
    client = FakeClient([CallFailure("http_failure", 500) for _ in range(5)])
    with pytest.raises(SystemExit) as raised:
        agent.call_with_retry(client, "s", "u", sleep=pause)
    assert client.calls == agent.RETRY_ATTEMPTS
    assert "after 3 attempts" in str(raised.value)


def test_the_failure_text_carries_the_status_and_the_class():
    text = agent.failure_text(CallFailure("http_failure", 429, message="slow down"))
    assert "429" in text
    assert "rate_limit" in text
    assert "slow down" in text
