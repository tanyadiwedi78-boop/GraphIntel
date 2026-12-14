"""Step 01 of the extraction phase: select the chunks every provider will be given.

This step is self-contained on purpose. It imports nothing from the pipeline
package, so it still runs when the `pipeline` directory is not on the checkout at
all: the form filter, the ticker filter, the year filter and the cap are written
here, in the same order and with the same rules stage 01b uses. Stage 01b keeps
its own copy for the ten-stage pipeline, which still needs it, and
tests/test_extraction_phase.py checks that the two copies select the same chunks
from the same file, so they cannot drift apart without a test failing.

Do not reconnect the two later: an import from pipeline/ would make this phase
depend on a directory the extraction path is supposed to run without.

The source file is opened for reading only. What this step writes is its own
corpus and its own manifest, under data/extraction_phase/.

Run:  python app/extraction/01_select_chunks.py
      python app/extraction/01_select_chunks.py --tickers MSFT,NVDA --years 2026
      python app/extraction/01_select_chunks.py --chunks "data/chunks/chunks.jsonl"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.graph.ontology import OntologyError, load_ontology

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
ONTOLOGY_PATH = REPO_ROOT / "configs" / "ontology.json"
SOURCE_PATH = REPO_ROOT / "data" / "chunks" / "chunks.jsonl"

KEPT_FORMS = ("10-K", "8-K")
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
    parser.add_argument("--chunks", default=str(SOURCE_PATH),
                        help="the existing chunks file to select from")
    parser.add_argument("--tickers", default="", help="comma-separated tickers to keep")
    parser.add_argument("--years", default="", help="comma-separated filing years to keep")
    parser.add_argument("--max-chunks", type=int, default=TARGET_MAX_CHUNKS,
                        help="keep at most this many chunks (default: "
                             + str(TARGET_MAX_CHUNKS) + ")")
    parser.add_argument("--show", type=int, default=10, help="how many kept filings to print")
    return parser.parse_args(argv)


def split_list(value: str) -> List[str]:
    """A comma-separated flag as a list of trimmed, non-empty values."""
    parts = []
    for part in str(value or "").split(","):
        cleaned = part.strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def ticker_list(value: str) -> List[str]:
    """Tickers as uppercase strings, so --tickers msft matches a chunk filed as MSFT."""
    tickers = []
    for ticker in split_list(value):
        tickers.append(ticker.upper())
    return tickers


def year_list(value: str) -> List[int]:
    """Years as integers, and a clear stop rather than a silent ignore when one is not a year."""
    years = []
    for part in split_list(value):
        if not part.isdigit():
            raise SystemExit("--years wants filing years such as 2025,2026; got '" + part + "'")
        years.append(int(part))
    return years


def load_rows(path: Path) -> List[dict]:
    """Every row of the source file, or a clear stop when it is missing or unreadable."""
    if not Path(path).exists():
        raise SystemExit("The chunks file to select from does not exist: " + str(path)
                         + "\nPass --chunks with the path to your existing chunks.jsonl.")
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit("Line " + str(number) + " of " + str(path)
                                 + " is not valid JSON: " + str(error)) from None
    return rows


def form_of(chunk: Dict[str, Any]) -> str:
    """The chunk's form, trimmed and uppercased, or an empty string when it carries none."""
    return str(chunk.get("form") or "").strip().upper()


def filing_year(chunk: Dict[str, Any]) -> Optional[int]:
    """The year the filing date falls in, or None when the chunk carries no usable date."""
    filed = str(chunk.get("filed") or "").strip()
    if len(filed) >= 4 and filed[:4].isdigit():
        return int(filed[:4])
    return None


def keep_forms(rows: List[dict]) -> Dict[str, Any]:
    """Split the rows into the kept forms, the other forms and the rows with no form at all."""
    kept: List[dict] = []
    other: List[dict] = []
    missing: List[dict] = []
    by_form: Dict[str, int] = {}
    for row in rows:
        form = form_of(row)
        if not form:
            missing.append(row)
            continue
        if form in KEPT_FORMS:
            kept.append(row)
            by_form[form] = by_form.get(form, 0) + 1
            continue
        other.append(row)
        by_form[form] = by_form.get(form, 0) + 1
    return {"kept": kept, "other": other, "missing": missing, "by_form": by_form}


def keep_tickers(rows: List[dict], tickers: List[str]) -> Tuple[List[dict], List[dict]]:
    """Rows whose ticker is in the list, and the rest; no list means every ticker is kept."""
    if not tickers:
        return list(rows), []
    kept: List[dict] = []
    dropped: List[dict] = []
    for row in rows:
        ticker = str(row.get("ticker") or "").strip().upper()
        if ticker in tickers:
            kept.append(row)
        else:
            dropped.append(row)
    return kept, dropped


def keep_years(rows: List[dict], years: List[int]) -> Tuple[List[dict], List[dict]]:
    """Rows filed in one of these years, and the rest; no list means every year is kept."""
    if not years:
        return list(rows), []
    kept: List[dict] = []
    dropped: List[dict] = []
    for row in rows:
        if filing_year(row) in years:
            kept.append(row)
        else:
            dropped.append(row)
    return kept, dropped


def apply_cap(rows: List[dict], cap: int) -> Tuple[List[dict], List[dict]]:
    """The first cap rows in file order, and the rest; a cap of 0 keeps everything."""
    if cap <= 0:
        return list(rows), []
    return rows[:cap], rows[cap:]


def filing_key(row: Dict[str, Any]) -> Tuple[str, str, str]:
    """The three fields that say which filing a chunk belongs to."""
    return (str(row.get("ticker") or ""), form_of(row), str(row.get("accession") or ""))


def cap_truncation(kept: List[dict], dropped: List[dict]) -> Dict[str, Any]:
    """The filing the cap cut in half, or an empty dict when it landed on a boundary.

    Chunks of one filing sit together in the source file, so a cap in the middle of a
    filing shows up as the first dropped row continuing the last kept row's filing.
    That filing is then incomplete, which is not fatal but must never be silent.
    """
    if not kept or not dropped:
        return {}
    cut = filing_key(kept[-1])
    if filing_key(dropped[0]) != cut:
        return {}
    kept_here = 0
    for row in kept:
        if filing_key(row) == cut:
            kept_here = kept_here + 1
    dropped_here = 0
    for row in dropped:
        if filing_key(row) == cut:
            dropped_here = dropped_here + 1
    return {"ticker": cut[0], "form": cut[1], "accession": cut[2],
            "chunks_kept": kept_here, "chunks_dropped": dropped_here,
            "chunks_in_filing": kept_here + dropped_here,
            "last_kept_chunk": str(kept[-1].get("chunk_id") or "")}


def duplicate_ids(rows: List[dict]) -> List[str]:
    """Chunk ids that appear more than once, because a duplicate id breaks a citation later."""
    seen = set()
    repeated = []
    for row in rows:
        chunk_id = str(row.get("chunk_id") or "")
        if chunk_id in seen and chunk_id not in repeated:
            repeated.append(chunk_id)
        seen.add(chunk_id)
    return repeated


def filing_order(row: Dict[str, Any]) -> Tuple[int, str, str]:
    """10-Ks first, then by ticker and newest filing first."""
    form_rank = 0
    if row["form"] != "10-K":
        form_rank = 1
    return (form_rank, row["ticker"], str(row["filed"] or ""))


def filing_rows(rows: List[dict]) -> List[Dict[str, Any]]:
    """One row per kept filing, so the manifest can be read like the corpus."""
    filings: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("ticker") or ""), form_of(row), str(row.get("accession") or ""))
        entry = filings.setdefault(key, {"ticker": key[0], "form": key[1], "accession": key[2],
                                         "filed": row.get("filed"), "period": row.get("period"),
                                         "fiscal_year": filing_year(row), "chunks": 0,
                                         "est_tokens": 0})
        entry["chunks"] = entry["chunks"] + 1
        tokens = row.get("est_tokens")
        if isinstance(tokens, int):
            entry["est_tokens"] = entry["est_tokens"] + tokens
    return sorted(filings.values(), key=filing_order)


def ticker_counts(rows: List[dict]) -> Dict[str, int]:
    """How many chunks each ticker holds."""
    counts: Dict[str, int] = {}
    for row in rows:
        ticker = str(row.get("ticker") or "")
        counts[ticker] = counts.get(ticker, 0) + 1
    return counts


def file_facts(path: Path) -> Dict[str, Any]:
    """Size and hash of the source file, so a later run can prove what it read."""
    data = Path(path).read_bytes()
    return {"path": shown_path(Path(path)), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def select(args: argparse.Namespace) -> Dict[str, Any]:
    """The kept chunks and the count after every filter, in the order the filters run."""
    source = Path(args.chunks)
    rows = load_rows(source)
    forms = keep_forms(rows)
    tickers = ticker_list(args.tickers)
    years = year_list(args.years)
    by_ticker, dropped_ticker = keep_tickers(forms["kept"], tickers)
    by_year, dropped_year = keep_years(by_ticker, years)
    kept, dropped_cap = apply_cap(by_year, args.max_chunks)
    truncated = cap_truncation(kept, dropped_cap)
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
            "source": file_facts(source),
            "filters": {"tickers": tickers, "years": years, "max_chunks": args.max_chunks},
            "by_form": forms["by_form"], "by_ticker": ticker_counts(kept),
            "filings": filing_rows(kept), "truncated_filing": truncated}


def build_manifest(selected: Dict[str, Any], ontology_version: str) -> Dict[str, Any]:
    """What was read, what each filter removed, and which filings survived."""
    return {"step": "01_select_chunks", "built_at": datetime.now(timezone.utc).isoformat(),
            "source": selected["source"], "filters": selected["filters"],
            "counts": selected["counts"], "by_form": selected["by_form"],
            "by_ticker": selected["by_ticker"], "filings": selected["filings"],
            "chunks": selected["counts"]["chunks_selected"],
            "estimated_tokens": selected["estimated_tokens"],
            "truncated_filing": selected["truncated_filing"],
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
    truncated = selected["truncated_filing"]
    if truncated:
        print("  the cap cut a filing in half:")
        print("    " + truncated["ticker"] + " " + truncated["form"] + " "
              + truncated["accession"] + ": kept " + str(truncated["chunks_kept"])
              + " of " + str(truncated["chunks_in_filing"]) + " chunks, last kept chunk "
              + truncated["last_kept_chunk"])
        print("    the rest of that filing is not in the selection; raise --max-chunks to "
              "keep it whole")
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
    selected = select(args)
    if not selected["chunks"]:
        print("Nothing matched the filters, so nothing was written.")
        return 1
    repeated = duplicate_ids(selected["chunks"])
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
