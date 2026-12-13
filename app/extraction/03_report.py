"""Step 03 of the extraction phase: one report for the run step 02 recorded.

It reads data/extraction_phase/run_state.json and writes reports/extraction_phase/
report.md and report.json. It leads with the numbers the run is read for: chunks
selected, prepared and recorded, chunks never extracted, the schema error rate,
rate-limit failures, retries, breaker trips and tokens, then one row per provider
with latency.

Every edge case step 02 can count is listed with the outcome it has, including the
ones that did not happen, so a reader can tell "zero" from "not measured".

Run:  python app/extraction/03_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
TRACE_PATH = DATA_DIR / "trace.jsonl"
REPORTS_DIR = REPO_ROOT / "reports" / "extraction_phase"
REPORT_JSON = REPORTS_DIR / "report.json"
REPORT_MARKDOWN = REPORTS_DIR / "report.md"

PROVIDER_COLUMNS = ("provider", "model", "status", "concurrency", "attempted", "valid",
                    "schema_errors", "empty", "failed", "refusals", "retries",
                    "waited_seconds", "breaker_trips", "json_object_switches",
                    "input_tokens", "output_tokens", "latency_p50", "latency_p95",
                    "latency_mean", "wall_seconds", "success_rate", "schema_error_rate")

EDGE_OUTCOMES = {
    "preflight_short": "dropped before any call: under 35 words",
    "preflight_low_alpha": "dropped before any call: under 55% letters",
    "boilerplate_empty": "answered with an empty record and no call",
    "checkpoint_skipped": "already recorded by an earlier run, so no task was spawned",
    "cache_hit": "the stored answer was reused and the chunk was not sent again",
    "sliced_text": "cut to 3,500 characters before the call",
    "sanitised_text": "unreadable bytes and null bytes removed before the call",
    "schema_failure": "counted as a schema error with its reason; no record written",
    "malformed_json": "the answer was not JSON even after fence stripping; counted",
    "empty_but_valid": "a valid answer with no entity and no relationship; recorded as empty",
    "evidence_not_verbatim": "a relationship quote was not in the chunk, so the answer failed",
    "chunk_id_fixed": "the answer named another chunk id, replaced with the true one",
    "fiscal_year_fixed": "the answer gave another fiscal year, replaced with the chunk's",
    "extra_field_stripped": "a field outside her structure was removed before writing",
    "json_object_switch": "the provider refused the strict schema, so json_object was used",
    "rate_limit_failed": "refused on every attempt; the chunk was not extracted here",
    "model_rejected": "the provider refused the request outright and was stopped",
    "breaker_trip": "a chunk was skipped because the provider's breaker had tripped",
    "daily_cap": "the provider's configured daily request cap was spent",
    "provider_down": "the provider never started, so its pass recorded nothing",
    "resumed_run": "a run state already existed, so this run continued rather than started over",
}


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Only a switch for how much to print; the paths are fixed by the phase."""
    parser = argparse.ArgumentParser(description="Report the extraction run.")
    parser.add_argument("--show", type=int, default=12,
                        help="how many schema reasons to print per provider (default: 12)")
    return parser.parse_args(argv)


def load_json(path: Path) -> Dict[str, Any]:
    """One JSON document, or an empty mapping when the file is not there."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(path: Path) -> int:
    """How many lines a file holds, without reading it into memory."""
    if not path.exists():
        return 0
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                total = total + 1
    return total


def ratio(numerator: int, denominator: int) -> Optional[float]:
    """A share, or None when the denominator is zero, never a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def lead_numbers(state: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers the report leads with, summed over every provider."""
    providers = state.get("providers") or []
    attempted = 0
    schema_errors = 0
    refusals = 0
    retries = 0
    breaker_trips = 0
    tokens_in = 0
    tokens_out = 0
    for row in providers:
        attempted = attempted + row["attempted"]
        schema_errors = schema_errors + row["schema_errors"]
        refusals = refusals + row["refusals"]
        retries = retries + row["retries"]
        breaker_trips = breaker_trips + row["breaker_trips"]
        tokens_in = tokens_in + (row["input_tokens"] or 0)
        tokens_out = tokens_out + (row["output_tokens"] or 0)
    edge = state.get("edge_cases") or {}
    chunks = state.get("chunks") or {}
    return {"chunks_selected": chunks.get("selected", 0),
            "chunks_prepared": chunks.get("prepared", 0),
            "chunks_recorded": chunks.get("records_written", 0),
            "chunks_never_extracted": chunks.get("never_extracted", 0),
            "attempted": attempted, "schema_error_rate": ratio(schema_errors, attempted),
            "rate_limit_failures": refusals,
            "chunks_lost_to_rate_limits": edge.get("rate_limit_failed", 0),
            "retries": retries, "breaker_trips": breaker_trips,
            "input_tokens": tokens_in, "output_tokens": tokens_out}


def build_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """The lead numbers, the provider table, the pre-flight table and every edge case."""
    providers = state.get("providers") or []
    edge = state.get("edge_cases") or {}
    preflight = state.get("preflight") or {}
    return {"step": "03_report", "built_at": datetime.now(timezone.utc).isoformat(),
            "run_id": state.get("run_id"), "mode": state.get("mode"),
            "lead": lead_numbers(state), "providers": providers,
            "settings": state.get("settings") or {},
            "preflight": [{"rule": name, "count": preflight.get(name, 0),
                           "outcome": EDGE_OUTCOMES.get(name, "")}
                          for name in ("preflight_short", "preflight_low_alpha",
                                       "boilerplate_empty", "sliced_text", "sanitised_text",
                                       "checkpoint_skipped")],
            "selection": state.get("selection") or {},
            "edge_cases": [{"case": name, "count": edge.get(name, 0),
                            "outcome": EDGE_OUTCOMES.get(name, "counted, no defined outcome")}
                           for name in EDGE_OUTCOMES],
            "not_measured": [
                "no live provider call was made when this phase was built; the numbers only "
                "exist after a real run",
                "cost in money is not measured: every configured model is free tier",
                "accuracy is not measured here: a valid record is a schema pass, not a correct "
                "extraction",
                "a provider's latency covers the requests it answered, so a provider that "
                "tripped its breaker early has a latency over fewer chunks",
            ]}


def cell(value: Any) -> str:
    """A table cell, with None written as a dash rather than a meaningless zero."""
    if value is None:
        return "-"
    return str(value)


def markdown_report(report: Dict[str, Any]) -> str:
    """One page: the lead numbers, the provider table, the pre-flight table, the edge cases."""
    lead = report["lead"]
    lines = ["# Extraction phase: one corpus, mode " + str(report["mode"]), ""]
    lines.append("Run " + str(report["run_id"]) + ", built " + report["built_at"] + ".")
    lines.append("")
    lines.append("| number | value |")
    lines.append("| --- | --- |")
    lines.append("| chunks selected | " + str(lead["chunks_selected"]) + " |")
    lines.append("| chunks prepared | " + str(lead["chunks_prepared"]) + " |")
    lines.append("| records written | " + str(lead["chunks_recorded"]) + " |")
    lines.append("| chunks never extracted | " + str(lead["chunks_never_extracted"]) + " |")
    lines.append("| schema error rate | " + cell(lead["schema_error_rate"]) + " |")
    lines.append("| rate-limit failures | " + str(lead["rate_limit_failures"]) + " |")
    lines.append("| chunks lost to rate limits | " + str(lead["chunks_lost_to_rate_limits"]) + " |")
    lines.append("| retries | " + str(lead["retries"]) + " |")
    lines.append("| breaker trips | " + str(lead["breaker_trips"]) + " |")
    lines.append("| input tokens | " + str(lead["input_tokens"]) + " |")
    lines.append("| output tokens | " + str(lead["output_tokens"]) + " |")
    lines.append("")
    lines.append("| " + " | ".join(PROVIDER_COLUMNS) + " |")
    lines.append("| " + " | ".join(["---"] * len(PROVIDER_COLUMNS)) + " |")
    for row in report["providers"]:
        lines.append("| " + " | ".join(cell(row.get(name)) for name in PROVIDER_COLUMNS) + " |")
    lines.append("")
    lines.append("| pre-flight rule | chunks | outcome |")
    lines.append("| --- | --- | --- |")
    for row in report["preflight"]:
        lines.append("| " + row["rule"] + " | " + str(row["count"]) + " | " + row["outcome"] + " |")
    lines.append("")
    lines.append("| provider | schema errors by reason |")
    lines.append("| --- | --- |")
    for row in report["providers"]:
        reasons = ", ".join(name + " x" + str(count)
                            for name, count in sorted((row.get("schema_errors_by_reason") or {}).items()))
        lines.append("| " + row["provider"] + " | " + (reasons or "none") + " |")
    lines.append("")
    lines.append("| edge case | count | outcome |")
    lines.append("| --- | --- | --- |")
    for row in report["edge_cases"]:
        lines.append("| " + row["case"] + " | " + str(row["count"]) + " | " + row["outcome"] + " |")
    lines.append("")
    lines.append("Not measured:")
    for note in report["not_measured"]:
        lines.append("- " + note)
    return "\n".join(lines) + "\n"


def print_report(report: Dict[str, Any], show: int) -> None:
    """The lead numbers, then the provider table, then the reasons and the edge cases."""
    lead = report["lead"]
    print("")
    print("Step 03: extraction report, run " + str(report["run_id"])
          + ", mode " + str(report["mode"]))
    print("  " + "chunks selected".ljust(30) + str(lead["chunks_selected"]))
    print("  " + "chunks prepared".ljust(30) + str(lead["chunks_prepared"]))
    print("  " + "records written".ljust(30) + str(lead["chunks_recorded"]))
    print("  " + "chunks never extracted".ljust(30) + str(lead["chunks_never_extracted"]))
    print("  " + "schema error rate".ljust(30) + str(lead["schema_error_rate"]))
    print("  " + "rate-limit failures".ljust(30) + str(lead["rate_limit_failures"]))
    print("  " + "chunks lost to rate limits".ljust(30) + str(lead["chunks_lost_to_rate_limits"]))
    print("  " + "retries".ljust(30) + str(lead["retries"]))
    print("  " + "breaker trips".ljust(30) + str(lead["breaker_trips"]))
    print("  " + "tokens in / out".ljust(30) + str(lead["input_tokens"]) + " / "
          + str(lead["output_tokens"]))
    print("")
    print("  " + "provider".ljust(12) + "attempted".rjust(10) + "valid".rjust(7)
          + "schema".rjust(8) + "empty".rjust(7) + "failed".rjust(8) + "retries".rjust(9)
          + "breaker".rjust(9) + "p50s".rjust(8) + "p95s".rjust(8)
          + "tokens in/out".rjust(16))
    for row in report["providers"]:
        print("  " + str(row["provider"]).ljust(12) + str(row["attempted"]).rjust(10)
              + str(row["valid"]).rjust(7) + str(row["schema_errors"]).rjust(8)
              + str(row["empty"]).rjust(7) + str(row["failed"]).rjust(8)
              + str(row["retries"]).rjust(9) + str(row["breaker_trips"]).rjust(9)
              + cell(row["latency_p50"]).rjust(8) + cell(row["latency_p95"]).rjust(8)
              + (str(row["input_tokens"]) + "/" + str(row["output_tokens"])).rjust(16))
        if row["status"] != "ran":
            print("    " + row["status"])
    print("")
    print("  pre-flight:")
    for row in report["preflight"]:
        print("    " + str(row["count"]).rjust(6) + "  " + row["rule"])
    print("  schema errors by reason:")
    for row in report["providers"]:
        for name, count in sorted((row.get("schema_errors_by_reason") or {}).items())[:show]:
            print("    " + row["provider"].ljust(12) + str(count).rjust(5) + " x " + name)
    print("  edge cases:")
    for row in report["edge_cases"]:
        print("    " + str(row["count"]).rjust(6) + "  " + row["case"])
    print("  report -> " + shown(REPORT_MARKDOWN))
    print("  numbers -> " + shown(REPORT_JSON))


def shown(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    state = load_json(RUN_STATE_PATH)
    if not state:
        print("No run state at " + str(RUN_STATE_PATH) + ".")
        print("Run python app/extraction/02_extract.py first.")
        return 1
    report = build_report(state)
    report["files"] = {"records": shown(RECORDS_PATH),
                       "records_by_provider": shown(RECORDS_DIR),
                       "trace_lines": count_lines(TRACE_PATH),
                       "record_lines": count_lines(RECORDS_PATH)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    REPORT_MARKDOWN.write_text(markdown_report(report), encoding="utf-8")
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
