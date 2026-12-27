"""Offline tests for the backpressure numbers and the server-failure breaker.

What a provider costs when it pushes back: the counters per outcome, the growing wait
between server retries, the streak that stops a provider refusing every call, and the
report that prints all of it even when no record was written.
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import extract_answers as answers
from app.extraction import extract_prompts as prompts
from app.extraction.providers import CallFailure


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path."""
    module_name = "backpressure_" + Path(file_name).stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, EXTRACTION_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


run_step = load_step("02_extract.py")
report_step = load_step("03_report.py")
run_module = sys.modules["app.extraction.extract_run"]

SPEC = {"provider": "gemini", "model": "gemini-3.1-flash-lite", "concurrency": 4,
        "rpm": 5, "tpm": 250000, "daily_request_cap": 500, "output_cap": 4000,
        "provider_ceiling": 8192}
CHUNK = {"chunk_id": "000095017025087926-6cf8ebe88a367eb2-8ce7da8f-1a-000",
         "ticker": "ORCL", "period": "2025-05-31", "item_id": "1A",
         "form": "10-K", "text": "A chunk of text for the test."}
PREPARED = {"chunk": CHUNK, "chunk_id": CHUNK["chunk_id"], "text": CHUNK["text"],
            "metadata": {}, "empty": False}


def test_a_503_counts_as_a_503_and_breaks_the_streak_only_when_answered():
    run = answers.new_run(SPEC)
    run_module.count_call_failure(run, CallFailure("http_failure", 503))
    run_module.count_call_failure(run, CallFailure("http_failure", 503))
    assert run["counters"]["calls_503"] == 2
    assert run["counters"]["server_streak"] == 2
    run_module.count_call_accepted(run)
    assert run["counters"]["calls_accepted"] == 1
    assert run["counters"]["server_streak"] == 0


def test_a_429_and_another_error_are_counted_apart_and_do_not_feed_the_streak():
    run = answers.new_run(SPEC)
    run_module.count_call_failure(run, CallFailure("http_failure", 429))
    run_module.count_call_failure(run, CallFailure("http_failure", 400))
    assert run["counters"]["calls_429"] == 1
    assert run["counters"]["calls_other_error"] == 1
    assert run["counters"]["server_streak"] == 0


def test_the_breaker_needs_nine_server_errors_in_a_row_and_says_why():
    run = answers.new_run(SPEC)
    for _ in range(answers.MAX_SERVER_STREAK - 1):
        run_module.count_call_failure(run, CallFailure("http_failure", 503))
    assert run_module.trip_server_breaker(run, PREPARED) is False
    assert run["breaker"] == ""
    run_module.count_call_failure(run, CallFailure("http_failure", 503))
    assert run_module.trip_server_breaker(run, PREPARED) is True
    assert run["breaker"] == "the provider refused every call: 9 server errors in a row"
    assert run["status"].startswith("stopped:")
    assert run["breaker_chunk"] == CHUNK["chunk_id"]
    assert run["counters"]["breaker_opens"] == 1


def test_server_retries_wait_one_two_and_four_seconds(monkeypatch):
    run = answers.new_run(SPEC)
    waits = []

    async def fake_sleep(seconds):
        waits.append(float(seconds))

    async def always_503(run_arg, client, prepared, settings):
        run_module.count_call_failure(run_arg, CallFailure("http_failure", 503))
        return {"result": None, "error": CallFailure("http_failure", 503)}

    monkeypatch.setattr(run_module.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(run_module, "call_once", always_503)
    outcome = asyncio.run(run_module.call_with_retries(run, None, PREPARED, {"attempts": 1}))
    assert outcome["kind"] == "server"
    # backoff_seconds adds a fraction below one second, so each wait sits just above 1, 2, 4.
    assert len(waits) == 3
    assert 1.0 <= waits[0] < 2.0
    assert 2.0 <= waits[1] < 3.0
    assert 4.0 <= waits[2] < 5.0


def test_a_provider_refusing_every_call_stops_the_run_at_nine(monkeypatch):
    run = answers.new_run(SPEC)
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    async def always_503(run_arg, client, prepared, settings):
        run_module.count_call_failure(run_arg, CallFailure("http_failure", 503))
        return {"result": None, "error": CallFailure("http_failure", 503)}

    monkeypatch.setattr(run_module.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(run_module, "call_once", always_503)
    for _ in range(3):
        outcome = asyncio.run(run_module.call_with_retries(run, None, PREPARED,
                                                           {"attempts": 1}))
        if outcome["kind"] == "breaker":
            break
    assert outcome["kind"] == "breaker"
    assert run["counters"]["calls_503"] == answers.MAX_SERVER_STREAK
    assert run["counters"]["breaker_opens"] == 1


def test_the_backpressure_block_reports_no_ratio_when_no_record_was_written():
    run = answers.new_run(SPEC)
    run["requests"] = 24
    run["counters"]["calls_503"] = 24
    run["counters"]["calls_without_record"] = 24
    run["counters"]["retried"] = 18
    run["counters"]["waited_seconds"] = 42.5
    run["breaker"] = "the provider refused every call: 9 server errors in a row"
    row = run_module.provider_row(run)
    block = run_module.backpressure_block([row])
    assert block["requests"] == 24
    assert block["http_503"] == 24
    assert block["records_written"] == 0
    assert block["calls_per_accepted_record"] is None
    assert block["retry_wait_seconds"] == 42.5
    lines = run_module.backpressure_lines(block)
    assert any("no records written" in line for line in lines)
    assert any("24" in line for line in lines)


def test_the_backpressure_block_divides_calls_by_accepted_records():
    run = answers.new_run(SPEC)
    run["requests"] = 60
    run["counters"]["calls_accepted"] = 58
    run["counters"]["valid"] = 50
    row = run_module.provider_row(run)
    block = run_module.backpressure_block([row])
    assert block["records_written"] == 50
    assert block["calls_per_accepted_record"] == 1.2


def test_the_report_prints_backpressure_for_a_run_with_no_records(tmp_path):
    run = answers.new_run(SPEC)
    run["requests"] = 24
    run["counters"]["calls_503"] = 24
    run["counters"]["calls_without_record"] = 24
    run["breaker"] = "the provider refused every call: 9 server errors in a row"
    run["status"] = "stopped: " + run["breaker"]
    state = {"run_id": "test", "mode": "chain", "providers": [run_module.provider_row(run)],
             "chunks": {"selected": 1887, "prepared": 1893, "for_this_run": 1893,
                        "records_written": 0, "never_extracted": 1893},
             "edge_cases": {}, "preflight": {}, "settings": {}, "allow_paid": False}
    report = report_step.build_report(state)
    markdown = report_step.markdown_report(report)
    assert "## Backpressure" in markdown
    assert "no records written" in markdown
    assert report["backpressure"]["http_503"] == 24
