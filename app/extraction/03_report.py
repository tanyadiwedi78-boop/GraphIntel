"""Step 03 of the extraction phase: one report for every provider that was run.

It reads what step 02 wrote and writes two files: reports/extraction_phase/report.json
for the numbers and report.md for a table that can go into a README. It leads with
the six numbers the comparison is read for: chunks selected, chunks extracted,
chunks reused, the schema error rate, rate-limit failures, and tokens in and out,
per provider.

When batching was on, the batched and single-chunk numbers are reported side by
side, so the saving and the cost of batching are both visible. Every edge case
step 02 counts is reported with the outcome it has.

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
REPORTS_DIR = REPO_ROOT / "reports" / "extraction_phase"
REPORT_JSON = REPORTS_DIR / "report.json"
REPORT_MARKDOWN = REPORTS_DIR / "report.md"

PROVIDER_COLUMNS = ("provider", "model", "status", "chunks", "attempted", "reused", "valid",
                    "schema_errors", "mention_errors", "empty", "failed", "refusals",
                    "waited_seconds", "input_tokens", "output_tokens", "wall_seconds",
                    "success_rate", "schema_error_rate")

EDGE_OUTCOMES = {
    "schema_failure": "counted as a schema error with its reason; the chunk keeps no result",
    "malformed_json": "counted as a schema error and as unreadable; never raised",
    "empty_but_valid": "stored as a valid empty answer and counted apart",
    "model_rejected": "that provider is dropped for the rest of the run; the reason is reported",
    "daily_cap": "the provider stops with a reason; finished chunks stay saved",
    "partial_batch": "the chunks that came back are kept and the rest go through the single path",
    "duplicate_result": "the first answer for a chunk id is kept and the second is counted",
    "unknown_chunk_id": "a result for a chunk that was not sent is refused and counted",
    "provider_down": "every attempt failed; the row says so and the other providers still run",
    "cache_hit": "the stored answer is reused and the chunk is not sent again",
    "resumed_run": "a run state already existed, so this run continues rather than starts over",
    "rate_limit_failed": "the chunk was refused on every attempt and counts as a rate-limit cost",
}


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Only a switch for how much to print; the paths are fixed by the phase."""
    parser = argparse.ArgumentParser(description="Report the extraction comparison.")
    parser.add_argument("--show", type=int, default=12,
                        help="how many schema reasons to print per provider (default: 12)")
    return parser.parse_args(argv)


def load_json(path: Path) -> Dict[str, Any]:
    """One JSON document, or an empty mapping when the file is not there."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_records(path: Path) -> int:
    """How many records step 02 wrote, without holding them all in memory."""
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


def lead_numbers(providers: List[Dict[str, Any]], selected: int, extracted: int,
                 reused: int) -> Dict[str, Any]:
    """The six numbers the report leads with, for all providers together."""
    attempted = 0
    schema_errors = 0
    refusals = 0
    rate_limit_failed = 0
    tokens_in = 0
    tokens_out = 0
    for row in providers:
        attempted = attempted + row["attempted"]
        schema_errors = schema_errors + row["schema_errors"]
        refusals = refusals + row["refusals"]
        tokens_in = tokens_in + (row["input_tokens"] or 0)
        tokens_out = tokens_out + (row["output_tokens"] or 0)
    return {"chunks_selected": selected, "chunks_extracted": extracted,
            "chunks_reused": reused, "attempted": attempted,
            "schema_error_rate": ratio(schema_errors, attempted),
            "rate_limit_failures": refusals, "rate_limit_failed_chunks": rate_limit_failed,
            "input_tokens": tokens_in, "output_tokens": tokens_out}


def build_report(state: Dict[str, Any], record_count: int) -> Dict[str, Any]:
    """The lead numbers, the provider table, the batching split and every edge case."""
    providers = state.get("providers") or []
    selection = state.get("selection") or {}
    settings = state.get("settings") or {}
    selected = selection.get("chunks") or state.get("chunks") or 0
    extracted = 0
    reused = 0
    for row in providers:
        extracted = extracted + row["attempted"]
        reused = reused + row["reused"]
    lead = lead_numbers(providers, selected, extracted, reused)
    lead["rate_limit_failed_chunks"] = (state.get("edge_cases") or {}).get(
        "rate_limit_failed", 0)
    batched = settings.get("batch_size", 1) > 1
    return {"step": "03_report", "built_at": datetime.now(timezone.utc).isoformat(),
            "run_id": state.get("run_id"), "lead": lead, "providers": providers,
            "records_written": record_count, "settings": settings,
            "selection": {"source": selection.get("source"), "filters": selection.get("filters"),
                          "counts": selection.get("counts"),
                          "by_ticker": selection.get("by_ticker")},
            "batching": {"enabled": batched, "batch_size": settings.get("batch_size", 1),
                         "by_provider": [{"provider": row["provider"],
                                          "single": row["by_mode"]["single"],
                                          "batch": row["by_mode"]["batch"]}
                                         for row in providers]},
            "edge_cases": [{"case": name, "count": (state.get("edge_cases") or {}).get(name, 0),
                            "outcome": EDGE_OUTCOMES[name]} for name in EDGE_OUTCOMES],
            "not_measured": [
                "no live provider call was made when this phase was built; the numbers only "
                "exist after a real run",
                "cost in money is not measured: every configured model is free tier",
                "whether a provider honours mention_text is measured, not assumed: a missing or "
                "non-verbatim mention counts as a schema error",
                "a batched request reports one token count for the whole batch, so per-chunk "
                "tokens in batch mode are the batch total, not one chunk's cost"]}


def cell(value: Any) -> str:
    """A table cell, with None written as a dash rather than a meaningless zero."""
    if value is None:
        return "-"
    return str(value)


def markdown_report(report: Dict[str, Any], show: int) -> str:
    """One page: the lead numbers, the provider table, the batching split, the edge cases."""
    lead = report["lead"]
    lines = ["# Extraction phase: three providers, one extraction", ""]
    lines.append("Run " + str(report["run_id"]) + ", built " + report["built_at"] + ".")
    lines.append("")
    lines.append("| number | value |")
    lines.append("| --- | --- |")
    lines.append("| chunks selected | " + str(lead["chunks_selected"]) + " |")
    lines.append("| chunks extracted | " + str(lead["chunks_extracted"]) + " |")
    lines.append("| chunks reused from cache | " + str(lead["chunks_reused"]) + " |")
    lines.append("| schema error rate | " + cell(lead["schema_error_rate"]) + " |")
    lines.append("| rate-limit failures | " + str(lead["rate_limit_failures"]) + " |")
    lines.append("| chunks lost to rate limits | " + str(lead["rate_limit_failed_chunks"]) + " |")
    lines.append("| input tokens | " + str(lead["input_tokens"]) + " |")
    lines.append("| output tokens | " + str(lead["output_tokens"]) + " |")
    lines.append("")
    lines.append("| " + " | ".join(PROVIDER_COLUMNS) + " |")
    lines.append("| " + " | ".join(["---"] * len(PROVIDER_COLUMNS)) + " |")
    for row in report["providers"]:
        lines.append("| " + " | ".join(cell(row[name]) for name in PROVIDER_COLUMNS) + " |")
    if report["batching"]["enabled"]:
        lines.append("")
        lines.append("Batching was on with batch size " + str(report["batching"]["batch_size"])
                     + ". Batched and single-chunk numbers side by side:")
        lines.append("")
        lines.append("| provider | mode | attempted | valid | schema errors | schema error rate "
                     "| input tokens | output tokens |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in report["batching"]["by_provider"]:
            for mode in ("single", "batch"):
                numbers = row[mode]
                lines.append("| " + row["provider"] + " | " + mode + " | "
                             + str(numbers["attempted"]) + " | " + str(numbers["valid"]) + " | "
                             + str(numbers["schema_errors"]) + " | "
                             + cell(ratio(numbers["schema_errors"], numbers["attempted"])) + " | "
                             + str(numbers["input_tokens"]) + " | "
                             + str(numbers["output_tokens"]) + " |")
    lines.append("")
    lines.append("| provider | schema errors by reason |")
    lines.append("| --- | --- |")
    for row in report["providers"]:
        reasons = ", ".join(name + " x" + str(count)
                            for name, count in sorted(row["schema_errors_by_reason"].items()))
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
    print("Step 03: extraction report, run " + str(report["run_id"]))
    print("  " + "chunks selected".ljust(30) + str(lead["chunks_selected"]))
    print("  " + "chunks extracted".ljust(30) + str(lead["chunks_extracted"]))
    print("  " + "chunks reused from cache".ljust(30) + str(lead["chunks_reused"]))
    print("  " + "schema error rate".ljust(30) + str(lead["schema_error_rate"]))
    print("  " + "rate-limit failures".ljust(30) + str(lead["rate_limit_failures"]))
    print("  " + "chunks lost to rate limits".ljust(30) + str(lead["rate_limit_failed_chunks"]))
    print("  " + "tokens in / out".ljust(30) + str(lead["input_tokens"]) + " / "
          + str(lead["output_tokens"]))
    print("")
    print("  " + "provider".ljust(12) + "attempted".rjust(10) + "reused".rjust(8)
          + "valid".rjust(7) + "schema".rjust(8) + "empty".rjust(7) + "failed".rjust(8)
          + "refusals".rjust(10) + "tokens in".rjust(11) + "tokens out".rjust(12)
          + "seconds".rjust(9))
    for row in report["providers"]:
        print("  " + str(row["provider"]).ljust(12) + str(row["attempted"]).rjust(10)
              + str(row["reused"]).rjust(8) + str(row["valid"]).rjust(7)
              + str(row["schema_errors"]).rjust(8) + str(row["empty"]).rjust(7)
              + str(row["failed"]).rjust(8) + str(row["refusals"]).rjust(10)
              + str(row["input_tokens"]).rjust(11) + str(row["output_tokens"]).rjust(12)
              + str(row["wall_seconds"]).rjust(9))
        if row["status"] != "ran":
            print("    " + row["status"])
    if report["batching"]["enabled"]:
        print("")
        print("  batched and single, side by side:")
        for row in report["batching"]["by_provider"]:
            for mode in ("single", "batch"):
                numbers = row[mode]
                print("    " + row["provider"].ljust(12) + mode.ljust(8)
                      + str(numbers["attempted"]).rjust(6) + " attempted, "
                      + str(numbers["valid"]).rjust(6) + " valid, rate "
                      + str(ratio(numbers["schema_errors"], numbers["attempted"]))
                      + ", tokens " + str(numbers["input_tokens"]) + "/"
                      + str(numbers["output_tokens"]))
    print("")
    print("  schema errors by reason:")
    for row in report["providers"]:
        for name, count in sorted(row["schema_errors_by_reason"].items())[:show]:
            print("    " + row["provider"].ljust(12) + str(count).rjust(5) + " x " + name)
    print("  edge cases:")
    for row in report["edge_cases"]:
        print("    " + str(row["count"]).rjust(6) + "  " + row["case"])
    print("  report -> " + shown_path(REPORT_MARKDOWN))
    print("  numbers -> " + shown_path(REPORT_JSON))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    state = load_json(RUN_STATE_PATH)
    if not state:
        print("No run state at " + str(RUN_STATE_PATH) + ".")
        print("Run python app/extraction/02_extract.py first.")
        return 1
    report = build_report(state, count_records(RECORDS_PATH))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    REPORT_MARKDOWN.write_text(markdown_report(report, args.show), encoding="utf-8")
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
