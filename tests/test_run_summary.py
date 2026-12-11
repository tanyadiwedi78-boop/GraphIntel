"""The printed summary tells the truth about the cross-run dead-letter queue."""
from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "run_backend_extraction",
    Path(__file__).resolve().parent.parent / "scripts" / "run_backend_extraction.py")
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def summary(dead_lettered=0, waiting=0, empty=0, cached=0):
    return {
        "run_id": "abc123",
        "chunks_selected": 50,
        "outcomes": {"accepted": 0, "cached": cached, "empty": empty, "locked": 0,
                     "dead_lettered": dead_lettered, "remaining": 0},
        "stopped_early": None,
        "chunks_per_request": 1,
        "wall_seconds": 2.0,
        "chunks_per_minute": 1.0,
        "providers": [],
        "dead_lettered_waiting_review": waiting,
        "dead_letter_queue": "graphintel:dlq",
        "reports_folder": "reports/backend-abc123",
        "events_file": "reports/backend-abc123/events.jsonl",
        "graph_nodes": {"entity_mentions": 0, "unique_nodes": 0, "duplicates_merged": 0,
                        "rule": "same name and type is one node"},
        "quality": {"status": "no labels", "reason": "none"},
        "measured": "calls, tokens and wall time are measured from this run",
        "not_measured": "spend is not measured; accuracy is not measured here",
    }


def test_a_cross_run_queue_never_points_at_a_file_this_run_did_not_write(capsys):
    SCRIPT.print_summary(summary(dead_lettered=0, waiting=10))
    out = capsys.readouterr().out
    assert "graphintel:dlq" in out
    assert "cross-run" in out
    assert "dead-letter.jsonl" not in out


def test_the_file_is_named_only_when_this_run_wrote_one(capsys):
    SCRIPT.print_summary(summary(dead_lettered=2, waiting=10))
    out = capsys.readouterr().out
    assert "This run added 2" in out
    assert "reports/backend-abc123/dead-letter.jsonl" in out


def test_every_outcome_category_and_the_total_are_printed(capsys):
    SCRIPT.print_summary(summary(empty=3, cached=40))
    out = capsys.readouterr().out
    assert "valid but empty:      3" in out
    assert "locked by another:    0" in out
    assert "total accounted:      43 of 50" in out
