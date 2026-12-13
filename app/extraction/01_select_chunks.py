"""Step 01 of the extraction phase: select the chunks every provider will be given.

The selection rules are not written again here. They live in
pipeline/01b_select_existing.py, which is imported by path and called, so the
form filter, the ticker filter, the year filter and the cap are one
implementation rather than two that drift apart. That file is read, never
modified.

The source file is opened for reading only. What this step writes is its own
corpus and its own manifest, under data/extraction_phase/.

Run:  python app/extraction/01_select_chunks.py
      python app/extraction/01_select_chunks.py --tickers MSFT,NVDA --years 2026
      python app/extraction/01_select_chunks.py --chunks "data/chunks/chunks.jsonl"
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.graph.ontology import OntologyError, load_ontology

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
ONTOLOGY_PATH = REPO_ROOT / "configs" / "ontology.json"
SELECTION_STAGE_PATH = REPO_ROOT / "pipeline" / "01b_select_existing.py"

TARGET_MIN_CHUNKS = 1000
TARGET_MAX_CHUNKS = 2000


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The source file, the three filters, the cap and how much to print."""
    parser = argparse.ArgumentParser(description="Select the chunks for the extraction phase.")
    parser.add_argument("--chunks", default=str(REPO_ROOT / "data" / "chunks" / "chunks.jsonl"),
                        help="the existing chunks file to select from")
    parser.add_argument("--tickers", default="", help="comma-separated tickers to keep")
    parser.add_argument("--years", default="", help="comma-separated filing years to keep")
    parser.add_argument("--max-chunks", type=int, default=TARGET_MAX_CHUNKS,
                        help="keep at most this many chunks (default: " + str(TARGET_MAX_CHUNKS) + ")")
    parser.add_argument("--show", type=int, default=10, help="how many kept filings to print")
    return parser.parse_args(argv)


def load_selection_stage(path: Path = None) -> ModuleType:
    """Import pipeline/01b_select_existing.py by path, so its rules are reused, not copied."""
    source = Path(path or SELECTION_STAGE_PATH)
    module_name = "extraction_phase_selection"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise SystemExit("Cannot load the selection rules from " + str(source))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def select(selection: ModuleType, args: argparse.Namespace) -> Dict[str, Any]:
    """The kept chunks and the count after every filter, in the order the filters run."""
    rows = selection.load_rows(Path(args.chunks))
    forms = selection.keep_forms(rows)
    tickers = selection.ticker_list(args.tickers)
    years = selection.year_list(args.years)
    by_ticker, dropped_ticker = selection.keep_tickers(forms["kept"], tickers)
    by_year, dropped_year = selection.keep_years(by_ticker, years)
    kept, dropped_cap = selection.apply_cap(by_year, args.max_chunks)
    counts = {"rows_read": len(rows), "kept_by_form": len(forms["kept"]),
              "dropped_other_form": len(forms["other"]),
              "dropped_missing_form": len(forms["missing"]),
              "kept_by_ticker": len(by_ticker), "dropped_by_ticker": len(dropped_ticker),
              "kept_by_year": len(by_year), "dropped_by_year": len(dropped_year),
              "dropped_by_cap": len(dropped_cap), "chunks_selected": len(kept)}
    tokens = 0
    for row in kept:
        value = row.get("est_tokens")
        if isinstance(value, int):
            tokens = tokens + value
    return {"chunks": kept, "counts": counts, "estimated_tokens": tokens,
            "source": selection.file_facts(Path(args.chunks)),
            "filters": {"tickers": tickers, "years": years, "max_chunks": args.max_chunks},
            "by_form": forms["by_form"], "by_ticker": selection.ticker_counts(kept),
            "filings": selection.filing_rows(kept)}


def build_manifest(selected: Dict[str, Any], ontology_version: str) -> Dict[str, Any]:
    """What was read, what each filter removed, and which filings survived."""
    return {"step": "01_select_chunks", "built_at": datetime.now(timezone.utc).isoformat(),
            "source": selected["source"], "filters": selected["filters"],
            "counts": selected["counts"], "by_form": selected["by_form"],
            "by_ticker": selected["by_ticker"], "filings": selected["filings"],
            "chunks": selected["counts"]["chunks_selected"],
            "estimated_tokens": selected["estimated_tokens"],
            "ontology_version": ontology_version,
            "output": shown_path(CHUNKS_PATH),
            "note": ("this step cannot say why a filing is in the corpus: the source file was "
                     "built by a different download run, so the counts here are the provenance it "
                     "can give")}


def print_selection(selected: Dict[str, Any], manifest: Dict[str, Any], show: int) -> None:
    """Every count, then the kept filings, so the corpus is visible before any call is made."""
    counts = selected["counts"]
    print("")
    print("Step 01: select chunks")
    print("  " + "source".ljust(34) + str(selected["source"]["path"]))
    print("  " + "rows read".ljust(34) + str(counts["rows_read"]))
    print("  " + "kept by form (10-K, 8-K)".ljust(34) + str(counts["kept_by_form"]))
    print("  " + "dropped, other form".ljust(34) + str(counts["dropped_other_form"]))
    print("  " + "dropped, no form field".ljust(34) + str(counts["dropped_missing_form"]))
    print("  " + "kept after ticker filter".ljust(34) + str(counts["kept_by_ticker"]))
    print("  " + "kept after year filter".ljust(34) + str(counts["kept_by_year"]))
    print("  " + "dropped by the cap".ljust(34) + str(counts["dropped_by_cap"]))
    print("  " + "chunks selected".ljust(34) + str(counts["chunks_selected"]))
    print("  " + "estimated tokens".ljust(34) + str(selected["estimated_tokens"]))
    print("  " + "by ticker".ljust(34) + str(selected["by_ticker"]))
    if counts["chunks_selected"] < TARGET_MIN_CHUNKS:
        print("    below the " + str(TARGET_MIN_CHUNKS) + "-" + str(TARGET_MAX_CHUNKS)
              + " band: only " + str(counts["chunks_selected"]) + " chunks matched the filters")
    print("  kept filings:")
    for row in manifest["filings"][:show]:
        print("  " + row["ticker"].ljust(6) + row["form"].ljust(5) + str(row["filed"]).ljust(12)
              + str(row["chunks"]).rjust(5) + " chunks")
    print("  " + "chunks file".ljust(34) + shown_path(CHUNKS_PATH))
    print("  " + "selection manifest".ljust(34) + shown_path(MANIFEST_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    selection = load_selection_stage()
    selected = select(selection, args)
    if not selected["chunks"]:
        print("Nothing matched the filters, so nothing was written.")
        return 1
    repeated = selection.duplicate_ids(selected["chunks"])
    if repeated:
        print("Duplicate chunk ids in the selection: " + ", ".join(repeated[:5]))
        print("Two citations with one id would be ambiguous. Nothing was written.")
        return 1
    try:
        ontology = load_ontology(ONTOLOGY_PATH)
    except OntologyError as error:
        print("Ontology problem: " + str(error))
        return 1
    manifest = build_manifest(selected, ontology.fingerprint())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as handle:
        for chunk in selected["chunks"]:
            handle.write(json.dumps(chunk, ensure_ascii=False, sort_keys=True) + "\n")
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print_selection(selected, manifest, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
