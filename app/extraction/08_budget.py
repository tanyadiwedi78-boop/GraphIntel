"""Step 08 of the extraction phase: what a run costs, before the corpus run.

architecture.md asks for the extraction cost per document to be budgeted before the full
corpus runs, and for results to be cached by document hash so a re-run is not paid twice.
This step answers the first half from what the pipeline already wrote: run_state.json for
the run's totals and trace.jsonl for one row per request, so tokens per chunk, requests
per chunk and seconds per chunk are measured rather than assumed.

Every price carries the page it came from and the day it was read. The dollar figure is
labelled the paid equivalent, because this project runs on the free tier, where input and
output are both free of charge; the paid number is there to show what the same work would
cost, not what it costs her.

Run:  python app/extraction/08_budget.py
      python app/extraction/08_budget.py --chunks 300 --chunks 1887
      python app/extraction/08_budget.py --trace data/extraction_phase/trace.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
TRACE_PATH = DATA_DIR / "trace.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
STATE_PATH = DATA_DIR / "run_state.json"


def use_run_dir(out_dir: str) -> Path:
    """Measure one run's own folder, so a budget is never taken over an older trace."""
    global DATA_DIR, TRACE_PATH, CHUNKS_PATH, STATE_PATH
    base = Path(out_dir).expanduser()
    if not base.is_absolute():
        base = REPO_ROOT / base
    DATA_DIR = base
    TRACE_PATH = base / "trace.jsonl"
    CHUNKS_PATH = base / "chunks.jsonl"
    STATE_PATH = base / "run_state.json"
    return base


# Read from ai.google.dev/gemini-api/docs/pricing on the day below. Per 1M tokens, USD.
PRICES = {
    "gemini-4-hydrogen": {"input_per_million": 1.50, "output_per_million": 7.50,
                          "free_tier": "input and output are Free of charge"},
}
PRICE_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"
PRICE_CHECKED = "2026-12-17"
LIMITS_SOURCE = "https://ai.google.dev/gemini-api/docs/rate-limits"
LIMITS_LINES = [
    "what that page says: limits are per project, across requests per minute, tokens",
    "per minute and requests per day, and the numbers for a given model are shown in",
    "the AI Studio rate-limits dashboard rather than published in a table for it. The",
    "run above is therefore the only throughput this step can stand behind.",
]


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Where the run's files are, and which corpus sizes to project to."""
    parser = argparse.ArgumentParser(description="Cost per chunk, per document and at scale.")
    parser.add_argument("--trace", default="", help="the trace file")
    parser.add_argument("--chunks-file", default="",
                        help="the selected chunks, for grouping by document")
    parser.add_argument("--state", default="", help="the run state file")
    parser.add_argument("--chunks", type=int, action="append", default=None,
                        help="a corpus size to project to; repeat for several")
    parser.add_argument("--out-dir", default="",
                        help="the folder one run owns, as given to step 02")
    return parser.parse_args(argv)


def load_json(path: Path) -> Dict[str, Any]:
    """One JSON object, or nothing when the file is absent or unreadable."""
    if not Path(path).exists():
        return {}
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def read_json_lines(path: Path) -> List[Dict[str, Any]]:
    """Every JSON line of a file, and nothing when the file is absent."""
    rows: List[Dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def newest_run(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows of the most recent run, so a file with three generations measures one.

    The trace is append only, so her v6, v7 and v8 answers sit in the same file. A budget
    taken over all of them would describe no run that ever happened.
    """
    stamped = [row for row in rows if str(row.get("extracted_at") or "")]
    if not stamped:
        return []
    newest_run_id = ""
    newest_stamp = ""
    for row in stamped:
        stamp = str(row.get("extracted_at") or "")
        if stamp >= newest_stamp:
            newest_stamp = stamp
            newest_run_id = str(row.get("run_id") or "")
    if not newest_run_id:
        return stamped
    return [row for row in stamped if str(row.get("run_id") or "") == newest_run_id]


def seconds_between(first: str, last: str) -> Optional[float]:
    """The wall clock between two timestamps, or None when either will not parse."""
    try:
        start = datetime.fromisoformat(first)
        end = datetime.fromisoformat(last)
    except ValueError:
        return None
    return max(0.0, (end - start).total_seconds())


def measure(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tokens, requests and elapsed time for one run, from its own trace rows."""
    if not rows:
        return {}
    chunks: Dict[str, Dict[str, int]] = {}
    tokens_in = 0
    tokens_out = 0
    stamps: List[str] = []
    for row in rows:
        chunk_id = str(row.get("chunk_id") or "")
        if chunk_id:
            entry = chunks.setdefault(chunk_id, {"requests": 0})
            entry["requests"] = entry["requests"] + 1
        tokens_in = tokens_in + int(row.get("input_tokens") or 0)
        tokens_out = tokens_out + int(row.get("output_tokens") or 0)
        stamp = str(row.get("extracted_at") or "")
        if stamp:
            stamps.append(stamp)
    stamped = sorted(stamps)
    elapsed = seconds_between(stamped[0], stamped[-1]) if len(stamped) > 1 else None
    chunk_count = len(chunks) or 1
    models: Dict[str, int] = {}
    for row in rows:
        model = str(row.get("served_model") or row.get("requested_model") or "")
        if model:
            models[model] = models.get(model, 0) + 1
    model = ""
    if models:
        model = sorted(models.items(), key=most_first)[0][0]
    return {"run_id": str(rows[0].get("run_id") or ""), "model": model,
            "requests": len(rows), "chunks": len(chunks),
            "chunks_with_retry": len([c for c in chunks.values() if c["requests"] > 1]),
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "requests_per_chunk": ratio(len(rows), chunk_count),
            "tokens_in_per_chunk": ratio(tokens_in, chunk_count),
            "tokens_out_per_chunk": ratio(tokens_out, chunk_count),
            "seconds": elapsed,
            "seconds_per_chunk": ratio(elapsed, chunk_count) if elapsed else None,
            "first_request": stamped[0] if stamped else "",
            "last_answer": stamped[-1] if stamped else ""}


def most_first(item: Tuple[str, int]) -> Tuple[int, str]:
    """Biggest count first, then the name, so the order never depends on dict order."""
    return (-item[1], item[0])


def ratio(numerator: Any, denominator: Any) -> Optional[float]:
    """A ratio, or None when it cannot be computed, so a report never shows a fake zero."""
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def shown(value: Optional[float], places: int = 2) -> str:
    """A number for the console, or a word when there is no number."""
    if value is None:
        return "not measured"
    if places == 0:
        return str(int(round(value)))
    return str(round(value, places))


def documents(chunks: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many chunks each document has, keyed by its accession or its filing identity."""
    counts: Dict[str, int] = {}
    for chunk in chunks:
        name = str(chunk.get("accession") or "")
        if not name:
            name = " ".join([str(chunk.get("ticker") or "?"), str(chunk.get("form") or "?"),
                             str(chunk.get("period") or "?")])
        counts[name] = counts.get(name, 0) + 1
    return counts


def document_cost(chunk_count: int, measured: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """What one document of this many chunks costs at the measured rate."""
    return {"chunks": chunk_count,
            "requests": multiply(measured.get("requests_per_chunk"), chunk_count),
            "tokens_in": multiply(measured.get("tokens_in_per_chunk"), chunk_count),
            "tokens_out": multiply(measured.get("tokens_out_per_chunk"), chunk_count),
            "seconds": multiply(measured.get("seconds_per_chunk"), chunk_count)}


def multiply(per_chunk: Optional[float], count: int) -> Optional[float]:
    """A per-chunk figure scaled to a whole document, or None when it was never measured."""
    if per_chunk is None:
        return None
    return per_chunk * count


def paid_cost(model: str, tokens_in: Optional[float],
              tokens_out: Optional[float]) -> Optional[float]:
    """The paid-tier price for those tokens, or None when the model has no price on file."""
    price = PRICES.get(model)
    if price is None or tokens_in is None or tokens_out is None:
        return None
    return (tokens_in / 1000000.0) * price["input_per_million"] + \
        (tokens_out / 1000000.0) * price["output_per_million"]


def usd(value: Optional[float]) -> str:
    """A dollar figure for the console, or a word when there is no price to apply."""
    if value is None:
        return "no published price on file"
    return "$" + format(value, ".4f")


def duration(seconds: Optional[float]) -> str:
    """Seconds as hours and minutes when they are long enough to read that way."""
    if seconds is None:
        return "not measured"
    if seconds < 3600:
        return str(round(seconds / 60.0, 1)) + " min"
    return str(round(seconds / 3600.0, 2)) + " h"


def print_measured(measured: Dict[str, Any], trace: Path) -> None:
    """What the run itself did, so every projection below rests on a stated number."""
    if not measured:
        print("  No trace rows at " + shown_path(trace) + ", so nothing can be measured.")
        print("  Run python app/extraction/02_extract.py first.")
        return
    print("  " + "run measured".ljust(34) + str(measured["run_id"] or "unknown")
          + " (" + str(measured["requests"]) + " requests, "
          + str(measured["chunks"]) + " chunks)")
    print("  " + "model".ljust(34) + str(measured["model"] or "unknown"))
    print("  " + "tokens in / out per chunk".ljust(34)
          + shown(measured["tokens_in_per_chunk"], 0) + " / "
          + shown(measured["tokens_out_per_chunk"], 0))
    print("  " + "requests per chunk".ljust(34) + shown(measured["requests_per_chunk"], 3)
          + " (" + str(measured["chunks_with_retry"]) + " chunk(s) needed more than one)")
    print("  " + "wall clock, first to last".ljust(34)
          + duration(measured["seconds"]) + ", " + shown(measured["seconds_per_chunk"], 1)
          + " s per chunk")
    print("  " + "window".ljust(34) + str(measured["first_request"])[:19] + " to "
          + str(measured["last_answer"])[:19])


def print_documents(chunk_counts: Dict[str, int], measured: Dict[str, Any]) -> None:
    """What the documents already in the corpus would cost at this rate."""
    if not chunk_counts or not measured:
        return
    ordered = sorted(chunk_counts.items(), key=most_first)
    print("")
    print("  what a document of this size costs at that rate:")
    print("    " + "document".ljust(34) + "chunks".rjust(7) + "requests".rjust(10)
          + "tokens in".rjust(12) + "tokens out".rjust(12) + "wall clock".rjust(12))
    for name, count in ordered[:8]:
        cost = document_cost(count, measured)
        print("    " + str(name)[:33].ljust(34) + str(count).rjust(7)
              + shown(cost["requests"], 1).rjust(10)
              + shown(cost["tokens_in"], 0).rjust(12)
              + shown(cost["tokens_out"], 0).rjust(12)
              + duration(cost["seconds"]).rjust(12))
    if len(ordered) > 8:
        print("    " + ("and " + str(len(ordered) - 8) + " more document(s)").ljust(34))


def print_projection(sizes: List[int], measured: Dict[str, Any]) -> None:
    """The same three numbers for a whole corpus, which is what a budget is for."""
    if not measured:
        return
    print("")
    print("  projection at the measured rate:")
    print("    " + "corpus".ljust(12) + "requests".rjust(10) + "tokens in".rjust(14)
          + "tokens out".rjust(12) + "wall clock".rjust(14) + "paid equivalent".rjust(17))
    for size in sizes:
        cost = document_cost(size, measured)
        print("    " + (str(size) + " chunks").ljust(12)
              + shown(cost["requests"], 0).rjust(10)
              + shown(cost["tokens_in"], 0).rjust(14)
              + shown(cost["tokens_out"], 0).rjust(12)
              + duration(cost["seconds"]).rjust(14)
              + usd(paid_cost(measured["model"], cost["tokens_in"],
                              cost["tokens_out"])).rjust(17))


def print_prices(measured: Dict[str, Any]) -> None:
    """Where the money numbers came from, and what the free tier says."""
    model = str(measured.get("model") or "")
    price = PRICES.get(model)
    print("")
    print("  " + "price source".ljust(34) + PRICE_SOURCE + " (read " + PRICE_CHECKED + ")")
    if price is None:
        print("  " + "paid price".ljust(34) + "no published price on file for " + model)
    else:
        print("  " + "paid equivalent, per 1M tokens".ljust(34)
              + "$" + format(price["input_per_million"], ".2f") + " in / $"
              + format(price["output_per_million"], ".2f") + " out")
        print("  " + "free tier".ljust(34) + price["free_tier"])
    print("  " + "rate-limit source".ljust(34) + LIMITS_SOURCE + " (read " + PRICE_CHECKED
          + ")")
    for line in LIMITS_LINES:
        print("  " + line)


def print_cache(measured: Dict[str, Any]) -> None:
    """The caching rule that already exists, and what it saves on a second run."""
    print("")
    print("  caching, which is already in place:")
    print("    the answer cache key is a SHA-256 over the chunk text, the prompt version,")
    print("    the model ids and the schema version, so an answer is reused only for the")
    print("    same text under the same prompt and the same model. A re-run of the same")
    print("    corpus makes no requests at all and costs nothing; only chunks whose text")
    print("    or prompt or model changed are called again.")
    if measured:
        print("    on her last run that is " + str(measured["requests"]) + " requests saved "
              "on a repeat,")
        print("    and " + duration(measured["seconds"]) + " of wall clock with them.")


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    if args.out_dir:
        use_run_dir(args.out_dir)
    trace = Path(args.trace) if args.trace else TRACE_PATH
    chunks_file = Path(args.chunks_file) if args.chunks_file else CHUNKS_PATH
    state_path = Path(args.state) if args.state else STATE_PATH
    rows = newest_run(read_json_lines(trace))
    measured = measure(rows)
    print("")
    print("Step 08: what a run costs, and what the corpus would cost")
    print("")
    print("  " + "trace".ljust(34) + shown_path(trace))
    print_measured(measured, trace)
    if not measured:
        return 1
    chunk_counts = documents(read_json_lines(chunks_file))
    print_documents(chunk_counts, measured)
    sizes = args.chunks or [300, 1887]
    print_projection(sizes, measured)
    print_prices(measured)
    print_cache(measured)
    state = load_json(state_path)
    chunks_state = state.get("chunks") or {}
    if chunks_state:
        print("")
        print("  " + "run state says".ljust(34)
              + str(chunks_state.get("for_this_run", chunks_state.get("prepared", 0)))
              + " chunk(s) in that run, "
              + str(chunks_state.get("records_written", 0)) + " record(s) written")
    print("")
    print("  Nothing was called and nothing was written; this step only reads.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
