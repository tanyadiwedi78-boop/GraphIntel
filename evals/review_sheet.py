"""Write the review sheet: one line per decision, for a person to judge.

The pipeline can say how much it produced. Only a person can say whether it was right, so
this turns one extraction run into a sheet of verdicts: every entity and every
relationship it found, one row each, with a blank column to mark correct or wrong, and
two blank rows per chunk for anything it missed.

Fifteen chunks are picked from the ones that have a record, spread over every filing type
and section the run covers, and the pick is deterministic: the same records always give
the same sheet, so a score taken today is comparable with one taken next month.

The sheet is CSV so it opens in Excel and still reads in Notepad. The first lines start
with # and are the instructions; the scorer skips them. The chunk text for every case is
written to a companion .txt in the same order, because a 4,000 character cell is unreadable
in a spreadsheet.

Run:  python evals/review_sheet.py
      python evals/review_sheet.py --count 15 --out evals/review-items.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import newest_record_per_chunk
from evals.make_labels import buckets, load_chunks, pick

DEFAULT_CHUNKS = REPO_ROOT / "data" / "extraction_phase" / "chunks.jsonl"
DEFAULT_RECORDS = REPO_ROOT / "data" / "extraction_phase" / "records.jsonl"
DEFAULT_OUT = REPO_ROOT / "evals" / "review-items.csv"
DEFAULT_TEXT_OUT = REPO_ROOT / "evals" / "review-chunks.txt"

COLUMNS = ["case", "chunk_id", "section", "kind", "item", "detail", "verdict",
           "evidence", "evidence_verdict", "correction", "note"]

INSTRUCTIONS = [
    "# GraphIntel review sheet. One row is one decision.",
    "#",
    "# Fill in the verdict column and nothing else, unless you are correcting a row:",
    "#   correct  the extractor got this item right",
    "#   wrong    the extractor produced this item and it is not true in the chunk",
    "# Leave the verdict blank when you are unsure. A blank row is not scored and never",
    "# counts as wrong; it is counted as not reviewed.",
    "#",
    "# kind add-entity and add-relationship are the rows for what the extractor MISSED.",
    "# Fill in the item you expected to see (the entity name, or source -> target) and",
    "# leave the verdict as missing. Leave them empty when nothing was missed.",
    "#",
    "# The chunk text for every case is in the companion file, in the same order.",
    "# Do not edit case, chunk_id, section, kind, item or detail: the scorer reads them.",
    "#",
    "# When the verdicts are done, run:  python evals/score_review.py",
    "#",
    "# The evidence column holds the quote the extractor gave for a relationship. Put yes",
    "# in evidence_verdict when that quote supports the relationship, no when it does not,",
    "# and leave it blank when you are unsure; blank is never counted either way. A quote",
    "# that is word for word in the chunk can still fail to support the claim, and only a",
    "# person reading it can say so. That column is how evidence accuracy is measured.",
]


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which files to read, where the sheet goes, and how many chunks to cover."""
    parser = argparse.ArgumentParser(description="Write the review sheet from one run.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="the selected chunks")
    parser.add_argument("--records", default=str(DEFAULT_RECORDS), help="the records file")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the sheet to write")
    parser.add_argument("--text-out", default=str(DEFAULT_TEXT_OUT), dest="text_out",
                        help="the companion file holding each chunk's text")
    parser.add_argument("--count", type=int, default=15, help="how many chunks (default: 15)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite a sheet that already exists, losing any verdicts in it")
    return parser.parse_args(argv)


def read_records(path: Path) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """The newest record for each chunk id, and how many older ones were skipped."""
    if not Path(path).exists():
        raise SystemExit("No records at " + str(path) + ".\n"
                         "Run python app/extraction/02_extract.py first.")
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise SystemExit("Line " + str(number) + " of " + str(path)
                                 + " is not valid JSON: " + str(error)) from None
            if isinstance(row, dict):
                rows.append(row)
    kept, skipped = newest_record_per_chunk(rows)
    by_chunk: Dict[str, Dict[str, Any]] = {}
    for row in kept:
        chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
        if chunk_id:
            by_chunk[chunk_id] = row
    return by_chunk, skipped


def case_label(chunk: Dict[str, Any]) -> str:
    """The filing a chunk belongs to, short enough to read in a spreadsheet column."""
    ticker = str(chunk.get("ticker") or "")
    form = str(chunk.get("form") or "")
    period = str(chunk.get("period") or "")
    accession = str(chunk.get("accession") or "")
    parts = [part for part in (ticker, form, period) if part]
    if parts:
        return " ".join(parts)
    return accession or "unknown filing"


def section_of(chunk: Dict[str, Any]) -> str:
    """The item the chunk came from, which is how the sample is spread."""
    return str(chunk.get("item_id") or "unknown")


def entity_rows(chunk: Dict[str, Any], record: Dict[str, Any]) -> List[Dict[str, str]]:
    """One row per entity the extractor found, plus the row for a missed entity."""
    rows: List[Dict[str, str]] = []
    for entity in record.get("entities") or []:
        aliases = [str(alias) for alias in entity.get("aliases") or []]
        detail = ("type " + str(entity.get("type") or "")
                  + "; id " + str(entity.get("canonical_id") or "")
                  + "; aliases " + (", ".join(aliases) if aliases else "none")
                  + "; description " + str(entity.get("description") or "")[:160])
        rows.append(row_of(chunk, "entity", str(entity.get("canonical_name") or ""), detail,
                           ""))
    rows.append(row_of(chunk, "add-entity", "", "an entity the extractor did not produce",
                       "missing"))
    return rows


def names_by_id(record: Dict[str, Any]) -> Dict[str, str]:
    """The names the record gave its own entities, so a relationship reads in words."""
    names: Dict[str, str] = {}
    for entity in record.get("entities") or []:
        canonical_id = str(entity.get("canonical_id") or "")
        if canonical_id:
            names[canonical_id] = str(entity.get("canonical_name") or canonical_id)
    return names


def relationship_rows(chunk: Dict[str, Any], record: Dict[str, Any]) -> List[Dict[str, str]]:
    """One row per relationship the extractor found, plus the row for a missed one."""
    rows: List[Dict[str, str]] = []
    names = names_by_id(record)
    for relationship in record.get("relationships") or []:
        source = str(relationship.get("source") or "")
        target = str(relationship.get("target") or "")
        item = names.get(source, source) + " -> " + names.get(target, target)
        detail = ("type " + str(relationship.get("type") or "")
                  + "; ids " + source + " -> " + target
                  + "; fiscal year " + str(relationship.get("fiscal_year"))
                  + "; evidence " + str(relationship.get("evidence") or "")[:240])
        rows.append(row_of(chunk, "relationship", item, detail, "",
                           str(relationship.get("evidence") or "")))
    rows.append(row_of(chunk, "add-relationship", "",
                       "a relationship the extractor did not produce", "missing"))
    return rows


def row_of(chunk: Dict[str, Any], kind: str, item: str, detail: str,
           verdict: str, evidence: str = "") -> Dict[str, str]:
    """One sheet row, with the case and chunk id on it so the scorer can join."""
    return {"case": case_label(chunk), "chunk_id": str(chunk.get("chunk_id") or ""),
            "section": section_of(chunk), "kind": kind, "item": item, "detail": detail,
            "verdict": verdict, "evidence": evidence, "evidence_verdict": "",
            "correction": "", "note": ""}


def write_sheet(path: Path, rows: List[Dict[str, str]]) -> None:
    """The instructions, the header and the rows, all in one CSV a person can edit."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        for line in INSTRUCTIONS:
            handle.write(line + "\n")
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_chunk_text(path: Path, chunks: List[Dict[str, Any]],
                     records: Dict[str, Dict[str, Any]]) -> None:
    """Every chunk in full, in sheet order, so the text is readable beside the verdicts."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for position, chunk in enumerate(chunks, start=1):
        chunk_id = str(chunk.get("chunk_id") or "")
        record = records.get(chunk_id, {})
        lines.append("=" * 78)
        lines.append("case " + str(position) + " of " + str(len(chunks)) + ": "
                     + case_label(chunk) + ", section " + section_of(chunk))
        lines.append("chunk_id: " + chunk_id)
        lines.append("entities found: " + str(len(record.get("entities") or []))
                     + ", relationships found: "
                     + str(len(record.get("relationships") or [])))
        lines.append("=" * 78)
        lines.append("")
        lines.append(str(chunk.get("text") or ""))
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def summarise(path: Path, text_path: Path, chunks: List[Dict[str, Any]],
              rows: List[Dict[str, str]], skipped: int) -> None:
    """What was written and what she has to do with it."""
    entities = len([row for row in rows if row["kind"] == "entity"])
    relationships = len([row for row in rows if row["kind"] == "relationship"])
    print("")
    print("Step: review sheet")
    print("")
    print("  " + "chunks in the sheet".ljust(34) + str(len(chunks)))
    print("  " + "entity rows to judge".ljust(34) + str(entities))
    print("  " + "relationship rows to judge".ljust(34) + str(relationships))
    print("  " + "rows for anything missed".ljust(34) + str(len(chunks) * 2))
    quoted = len([row for row in rows if row["kind"] == "relationship" and row["evidence"]])
    print("  " + "relationship quotes to judge".ljust(34) + str(quoted))
    if skipped:
        print("  " + "older records skipped".ljust(34) + str(skipped))
    print("  " + "sheet".ljust(34) + str(path))
    print("  " + "chunk text".ljust(34) + str(text_path))
    print("")
    print("  Open the sheet in Excel or Notepad, put correct or wrong in the verdict")
    print("  column, yes or no in evidence_verdict where a quote is shown, add anything")
    print("  missed on the add- rows, then run:")
    print("    python evals/score_review.py --sheet " + str(path))
    print("")


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    text_out = Path(args.text_out)
    if out.exists() and not args.force:
        print("A sheet already exists at " + str(out) + ".")
        print("It may hold your verdicts, so nothing was overwritten.")
        print("Add --force to start over, which loses them.")
        return 1
    records, skipped = read_records(Path(args.records))
    chunks = load_chunks(Path(args.chunks))
    extracted = [chunk for chunk in chunks if str(chunk.get("chunk_id") or "") in records]
    if not extracted:
        print("None of the chunks in " + str(args.chunks) + " has a record in "
              + str(args.records) + ".")
        print("Run python app/extraction/02_extract.py first.")
        return 1
    picked = pick(buckets(extracted), args.count)
    rows: List[Dict[str, str]] = []
    for chunk in picked:
        record = records[str(chunk.get("chunk_id") or "")]
        rows.extend(entity_rows(chunk, record))
        rows.extend(relationship_rows(chunk, record))
    write_sheet(out, rows)
    write_chunk_text(text_out, picked, records)
    summarise(out, text_out, picked, rows, skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
