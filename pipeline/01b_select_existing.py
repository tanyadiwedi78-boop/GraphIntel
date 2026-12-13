"""Stage 01b: select the corpus from an existing chunks file instead of fetching and chunking.

Her older corpus was already downloaded, parsed and chunked by scripts/build_chunks.py
into data/chunks/chunks.jsonl. This stage reads that file, keeps the 10-K and 8-K
chunks, applies the ticker, year and cap filters she asks for, and writes the
pipeline's own chunks file in exactly the shape stages 03 to 10 already read.

The source file is opened for reading only and never written to. Every filter is
counted, and a chunk whose form field is missing is counted and listed rather
than dropped in silence.

This path cannot say why a filing is in the corpus: her old corpus was chosen by
a different download run. The selection manifest records what was read, what was
kept and what each filter removed, which is the provenance this path can give.

Run:  python pipeline/01b_select_existing.py
      python pipeline/01b_select_existing.py --tickers MSFT,NVDA --years 2025,2026
      python pipeline/01b_select_existing.py --max-chunks 800
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import support

SOURCE_PATH = support.REPO_ROOT / "data" / "chunks" / "chunks.jsonl"
CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks.jsonl"
MANIFEST_PATH = support.DATA_DIR / "selection_manifest.json"

KEPT_FORMS = ("10-K", "8-K")
MAX_LISTED = 50


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The source file, the three filters and how much to print."""
    parser = argparse.ArgumentParser(
        description="Select 10-K and 8-K chunks from an existing chunks file.")
    parser.add_argument("--chunks", default=str(SOURCE_PATH),
                        help="the existing chunks file to read (default: data/chunks/chunks.jsonl)")
    parser.add_argument("--tickers", default="",
                        help="comma-separated tickers to keep, such as MSFT,NVDA")
    parser.add_argument("--years", default="",
                        help="comma-separated filing years to keep, such as 2025,2026")
    parser.add_argument("--max-chunks", type=int, default=0,
                        help="keep at most this many chunks after filtering (0 means no cap)")
    parser.add_argument("--show", type=int, default=10,
                        help="how many kept filings to print (default: 10)")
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
    ordered = sorted(filings.values(), key=filing_order)
    return ordered


def filing_order(row: Dict[str, Any]) -> Tuple[int, str, str]:
    """10-Ks first, then by ticker and newest filing first."""
    form_rank = 0
    if row["form"] != "10-K":
        form_rank = 1
    return (form_rank, row["ticker"], str(row["filed"] or ""))


def ticker_counts(rows: List[dict]) -> Dict[str, int]:
    """How many chunks each ticker holds."""
    counts: Dict[str, int] = {}
    for row in rows:
        ticker = str(row.get("ticker") or "")
        counts[ticker] = counts.get(ticker, 0) + 1
    return counts


def listed(rows: List[dict]) -> List[Dict[str, Any]]:
    """A short, readable list of the rows a filter removed, capped so a manifest stays readable."""
    out = []
    for row in rows[:MAX_LISTED]:
        out.append({"chunk_id": row.get("chunk_id"), "ticker": row.get("ticker"),
                    "form": form_of(row), "filed": row.get("filed")})
    return out


def file_facts(path: Path) -> Dict[str, Any]:
    """Size and hash of the source file, so a later run can prove what it read."""
    data = Path(path).read_bytes()
    return {"path": support.repo_path(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def build_manifest(source: Path, rows: List[dict], steps: Dict[str, Any],
                   kept: List[dict], filters: Dict[str, Any]) -> Dict[str, Any]:
    """What was read, what each filter did, and what was kept, in one document."""
    tokens = 0
    for row in kept:
        value = row.get("est_tokens")
        if isinstance(value, int):
            tokens = tokens + value
    counts = {"rows_read": len(rows),
              "kept_by_form": len(steps["by_form_kept"]),
              "dropped_other_form": len(steps["other"]),
              "dropped_missing_form": len(steps["missing"]),
              "kept_by_ticker": len(steps["by_ticker_kept"]),
              "dropped_by_ticker": len(steps["by_ticker_dropped"]),
              "kept_by_year": len(steps["by_year_kept"]),
              "dropped_by_year": len(steps["by_year_dropped"]),
              "kept_after_cap": len(kept),
              "dropped_by_cap": len(steps["by_cap_dropped"])}
    return {"stage": "01b_select_existing",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "source": file_facts(source),
            "kept_forms": list(KEPT_FORMS),
            "filters": filters,
            "counts": counts,
            "by_form": steps["by_form_all"],
            "by_ticker": ticker_counts(kept),
            "chunks": len(kept), "estimated_tokens": tokens,
            "filings": filing_rows(kept),
            "dropped": {"other_form": listed(steps["other"]),
                        "missing_form": listed(steps["missing"]),
                        "by_ticker": listed(steps["by_ticker_dropped"]),
                        "by_year": listed(steps["by_year_dropped"]),
                        "by_cap": listed(steps["by_cap_dropped"]),
                        "listed_limit": MAX_LISTED},
            "note": ("this path cannot say why a filing is in the corpus: the source file was "
                     "built by a different download run. The counts above are the provenance it "
                     "can give. Stage 01's manifest is that record for the fetched path."),
            "output": support.repo_path(CHUNKS_PATH)}


def print_report(manifest: Dict[str, Any], show: int) -> None:
    """The counts in the order the filters ran, then the kept filings."""
    counts = manifest["counts"]
    support.show_step("01b", "select from an existing chunks file")
    support.show_row("source", manifest["source"]["path"])
    support.show_row("rows read", counts["rows_read"])
    support.show_row("kept by form", str(counts["kept_by_form"]) + " " + str(manifest["kept_forms"]))
    support.show_row("dropped, other form", counts["dropped_other_form"])
    support.show_row("dropped, no form field", counts["dropped_missing_form"])
    support.show_row("kept after ticker filter", counts["kept_by_ticker"])
    support.show_row("dropped by ticker filter", counts["dropped_by_ticker"])
    support.show_row("kept after year filter", counts["kept_by_year"])
    support.show_row("dropped by year filter", counts["dropped_by_year"])
    support.show_row("dropped by the cap", counts["dropped_by_cap"])
    support.show_row("chunks kept", counts["kept_after_cap"])
    support.show_row("estimated tokens kept", manifest["estimated_tokens"])
    support.show_row("by ticker", manifest["by_ticker"])
    print("  kept filings:")
    for row in manifest["filings"][:show]:
        year = "FY-"
        if row["fiscal_year"] is not None:
            year = "FY" + str(row["fiscal_year"])
        print("  " + row["ticker"].ljust(6) + row["form"].ljust(5) + str(row["filed"]).ljust(12)
              + year.ljust(7) + str(row["chunks"]).rjust(5) + " chunks  "
              + str(row["est_tokens"]).rjust(7) + " tokens")
    support.show_row("chunks file", support.repo_path(CHUNKS_PATH))
    support.show_row("selection manifest", support.repo_path(MANIFEST_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    source = Path(args.chunks)
    rows = load_rows(source)
    if not rows:
        print("The source file holds no row: " + str(source))
        return 1
    forms = keep_forms(rows)
    tickers = ticker_list(args.tickers)
    years = year_list(args.years)
    by_ticker_kept, by_ticker_dropped = keep_tickers(forms["kept"], tickers)
    by_year_kept, by_year_dropped = keep_years(by_ticker_kept, years)
    kept, by_cap_dropped = apply_cap(by_year_kept, args.max_chunks)
    if not kept:
        print("Nothing matched: " + str(len(rows)) + " rows read, " + str(len(forms["kept"]))
              + " of a kept form, " + str(len(by_ticker_kept)) + " after the ticker filter, "
              + str(len(by_year_kept)) + " after the year filter.")
        print("Nothing was written. Widen --tickers, --years or --max-chunks.")
        return 1
    repeated = duplicate_ids(kept)
    if repeated:
        print("Duplicate chunk ids in the selection: " + ", ".join(repeated[:5]))
        print("A duplicate id would give two citations the same name. Nothing was written.")
        return 1
    steps = {"by_form_kept": forms["kept"], "other": forms["other"], "missing": forms["missing"],
             "by_form_all": forms["by_form"], "by_ticker_kept": by_ticker_kept,
             "by_ticker_dropped": by_ticker_dropped, "by_year_kept": by_year_kept,
             "by_year_dropped": by_year_dropped, "by_cap_dropped": by_cap_dropped}
    filters = {"tickers": tickers, "years": years, "max_chunks": args.max_chunks}
    manifest = build_manifest(source, rows, steps, kept, filters)
    support.write_jsonl(CHUNKS_PATH, kept)
    support.write_json(MANIFEST_PATH, manifest)
    print_report(manifest, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
