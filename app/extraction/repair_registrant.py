"""Repair the registrant id in an existing records file, with no model call.

Run:  python app/extraction/repair_registrant.py --records data/extraction_phase/records.jsonl
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import company_names
from app.extraction.extract_answers import is_the_registrant, slugify
from app.extraction.extract_prompts import PROMPT_VERSION

REPAIRED_VERSION = PROMPT_VERSION + "-repaired"
DEFAULT_SUFFIX = "_repaired"


def record_chunk_id(record: Dict[str, Any]) -> str:
    """The chunk this record came from."""
    return str((record.get("metadata") or {}).get("chunk_id") or "")


def record_ticker(record: Dict[str, Any]) -> str:
    """The ticker this record was extracted for."""
    return str((record.get("metadata") or {}).get("company_ticker") or "").strip()


def registrant_ids(entities: List[Dict[str, Any]], ticker: str, ticker_id: str) -> List[str]:
    """The ids of every entity in this record that is the filing's own company."""
    company = company_names.name_for({"ticker": ticker})
    ids: List[str] = []
    for entity in entities:
        if not is_the_registrant(entity, ticker, ticker_id, company):
            continue
        old_id = str(entity.get("canonical_id") or "")
        if old_id and old_id not in ids:
            ids.append(old_id)
    return ids


def renamed(entities: List[Dict[str, Any]], old_id: str, ticker_id: str) -> List[Dict[str, Any]]:
    """Every entity as it was, except the one that changes id."""
    rows: List[Dict[str, Any]] = []
    for entity in entities:
        if str(entity.get("canonical_id") or "") != old_id:
            rows.append(entity)
            continue
        copy = dict(entity)
        copy["canonical_id"] = ticker_id
        rows.append(copy)
    return rows


def moved(relationships: List[Dict[str, Any]], old_id: str,
          ticker_id: str) -> Tuple[List[Dict[str, Any]], int]:
    """Every relationship as it was, with the edges on the old id pointed at the new one."""
    rows: List[Dict[str, Any]] = []
    count = 0
    for row in relationships:
        copy = dict(row)
        touched = False
        for side in ("source", "target"):
            if str(copy.get(side) or "") == old_id:
                copy[side] = ticker_id
                touched = True
        if touched:
            count = count + 1
        rows.append(copy)
    return rows, count


def repair_record(record: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One record with the registrant on the ticker's id, and one report row."""
    ticker = record_ticker(record)
    ticker_id = slugify(ticker)
    entities = list(record.get("entities") or [])
    relationships = list(record.get("relationships") or [])
    row = {"chunk_id": record_chunk_id(record), "before": "", "after": "", "edges": 0,
           "version": "-", "state": "untouched", "note": ""}
    if not ticker_id:
        row["note"] = "no ticker"
        return record, row
    ids = registrant_ids(entities, ticker, ticker_id)
    row["before"] = ", ".join(ids)
    if not ids:
        row["note"] = "no registrant entity"
        return record, row
    if len(ids) > 1:
        row["note"] = "two registrant entities, left for a person"
        return record, row
    old_id = ids[0]
    if old_id == ticker_id:
        row["after"] = ticker_id
        row["note"] = "already the ticker id"
        return record, row
    repaired = dict(record)
    repaired["entities"] = renamed(entities, old_id, ticker_id)
    repaired["relationships"], row["edges"] = moved(relationships, old_id, ticker_id)
    metadata = dict(record.get("metadata") or {})
    metadata["prompt_version"] = REPAIRED_VERSION
    repaired["metadata"] = metadata
    row["after"] = ticker_id
    row["version"] = REPAIRED_VERSION
    row["state"] = "repaired"
    return repaired, row


def read_records(path: Path) -> List[Dict[str, Any]]:
    """Every record in a records file."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def repair_file(records_path: Path, out_path: Path, write: bool = True) -> Dict[str, Any]:
    """Repair every record, write the new file, and return the rows and the counts."""
    records = read_records(records_path)
    rows: List[Dict[str, Any]] = []
    lines: List[str] = []
    for record in records:
        repaired, row = repair_record(record)
        rows.append(row)
        lines.append(json.dumps(repaired, ensure_ascii=False))
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {"records": len(records), "repaired": 0, "untouched": 0, "edges": 0}
    for row in rows:
        counts["edges"] = counts["edges"] + int(row["edges"])
        if row["state"] == "repaired":
            counts["repaired"] = counts["repaired"] + 1
        else:
            counts["untouched"] = counts["untouched"] + 1
    return {"counts": counts, "rows": rows}


def print_report(rows: List[Dict[str, Any]], counts: Dict[str, int],
                 out_path: Optional[Path]) -> None:
    """The per-record table and the totals."""
    print("chunk_id".ljust(56) + "id before".ljust(22) + "id after".ljust(10)
          + "edges".ljust(7) + "version".ljust(28) + "state")
    for row in rows:
        line = str(row["chunk_id"]).ljust(56) + str(row["before"] or "-").ljust(22)
        line += str(row["after"] or "-").ljust(10) + str(row["edges"]).ljust(7)
        line += str(row["version"]).ljust(28) + str(row["state"])
        if row["note"]:
            line += " (" + row["note"] + ")"
        print(line)
    print("")
    print("records: " + str(counts["records"]) + ", repaired: " + str(counts["repaired"])
          + ", untouched: " + str(counts["untouched"]) + ", edges moved: " + str(counts["edges"]))
    print("repaired records carry prompt_version " + REPAIRED_VERSION
          + "; untouched records keep the version they had")
    if out_path is None:
        print("dry run: nothing written")
    else:
        print("written: " + str(out_path))


def main(argv: Optional[List[str]] = None) -> int:
    """Repair a records file from the command line."""
    parser = argparse.ArgumentParser(
        description="Set the registrant's id in an existing records file, with no model call.")
    parser.add_argument("--records", required=True, help="records file to read, never written to")
    parser.add_argument("--out", help="new file to write, by default next to the input")
    parser.add_argument("--dry-run", action="store_true", help="print the table and write nothing")
    args = parser.parse_args(argv)
    records_path = Path(args.records)
    if not records_path.is_file():
        print("no records file at " + str(records_path))
        return 2
    out_path = Path(args.out) if args.out else records_path.with_name(
        records_path.stem + DEFAULT_SUFFIX + records_path.suffix)
    if out_path.resolve() == records_path.resolve():
        print("refusing to write over the records file; give --out another path")
        return 2
    result = repair_file(records_path, out_path, write=not args.dry_run)
    print_report(result["rows"], result["counts"], None if args.dry_run else out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
