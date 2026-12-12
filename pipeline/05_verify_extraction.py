"""Stage 05: check every extraction against its own source, beyond the shape check.

A Pydantic shape check proves the answer has the right fields, not that it is
grounded. These six checks are the ones a shape check misses, and each failure
is counted by reason:

1. the evidence quote appears verbatim in the chunk text
2. every entity name appears in its own evidence
3. every relationship endpoint exists in that chunk's entity list
4. no required string is empty
5. confidence is a number between 0 and 1
6. the source chunk id matches the chunk that was sent

A record that fails any check is kept in the file with its problems listed and
is not passed on to the graph stages. Nothing is deleted and no request is sent.

Run:  python pipeline/05_verify_extraction.py
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.contracts import squash_spaces
from app.graph.ontology import OntologyError, load_ontology
from pipeline import support, types_closed

ONTOLOGY_PATH = support.REPO_ROOT / "configs" / "ontology.json"
CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks_kept.jsonl"
RECORDS_PATH = support.DATA_DIR / "extraction" / "records.jsonl"
VERIFIED_PATH = support.DATA_DIR / "extraction" / "verified.jsonl"
REPORT_PATH = support.DATA_DIR / "extraction" / "verification_report.json"

ENTITY_STRINGS = ("canonical_name", "entity_type", "description", "evidence", "source_chunk_id")
EDGE_STRINGS = ("source_entity", "target_entity", "relationship_type", "evidence",
                "source_chunk_id")

REASON_QUOTE = "evidence is not a verbatim quote from the chunk"
REASON_NAME = "entity name is absent from its own evidence"
REASON_ENDPOINT = "relationship endpoint is not in this chunk's entity list"
REASON_EMPTY = "a required string is empty"
REASON_CONFIDENCE = "confidence is outside 0 to 1"
REASON_CHUNK_ID = "source chunk id does not match the chunk"
REASON_TYPE = "a type has no canonical match in the closed set"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One flag: how many failing records the terminal lists."""
    parser = argparse.ArgumentParser(description="Verify each extraction against its source chunk.")
    parser.add_argument("--show", type=int, default=10,
                        help="how many failing records to print (default: 10)")
    return parser.parse_args(argv)


def is_number(value: Any) -> bool:
    """True for a real number, never for a bool, which Python counts as an int."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float))


def empty_strings(item: Dict[str, Any], fields: Tuple[str, ...]) -> bool:
    """True when any required string is missing or blank."""
    for field in fields:
        value = item.get(field)
        if not isinstance(value, str) or not value.strip():
            return True
    return False


def confidence_out_of_range(item: Dict[str, Any]) -> bool:
    """True when confidence is not a number between 0 and 1."""
    value = item.get("confidence")
    if not is_number(value):
        return True
    return value < 0 or value > 1


def name_in_evidence(name: str, aliases: List[str], evidence: str) -> bool:
    """True when the entity's own name, or one of its aliases, appears in its evidence quote."""
    lowered = squash_spaces(evidence).casefold()
    candidates = [name] + list(aliases or [])
    for candidate in candidates:
        if squash_spaces(str(candidate)).casefold() in lowered:
            return True
    return False


def check_entities(record: Dict[str, Any], source: str) -> List[str]:
    """Every entity problem in one record, as reason strings."""
    problems: List[str] = []
    for entity in record.get("entities") or []:
        if empty_strings(entity, ENTITY_STRINGS):
            problems.append(REASON_EMPTY)
        if confidence_out_of_range(entity):
            problems.append(REASON_CONFIDENCE)
        if str(entity.get("source_chunk_id")) != record["chunk_id"]:
            problems.append(REASON_CHUNK_ID)
        evidence = str(entity.get("evidence") or "")
        if squash_spaces(evidence) not in source:
            problems.append(REASON_QUOTE)
        if not name_in_evidence(str(entity.get("canonical_name") or ""),
                                entity.get("aliases") or [], evidence):
            problems.append(REASON_NAME)
    return problems


def check_relationships(record: Dict[str, Any], source: str) -> List[str]:
    """Every relationship problem in one record, as reason strings."""
    names = set()
    for entity in record.get("entities") or []:
        names.add(str(entity.get("canonical_name")))
    problems: List[str] = []
    for edge in record.get("relationships") or []:
        if empty_strings(edge, EDGE_STRINGS):
            problems.append(REASON_EMPTY)
        if confidence_out_of_range(edge):
            problems.append(REASON_CONFIDENCE)
        if str(edge.get("source_chunk_id")) != record["chunk_id"]:
            problems.append(REASON_CHUNK_ID)
        evidence = str(edge.get("evidence") or "")
        if squash_spaces(evidence) not in source:
            problems.append(REASON_QUOTE)
        if str(edge.get("source_entity")) not in names:
            problems.append(REASON_ENDPOINT)
        if str(edge.get("target_entity")) not in names:
            problems.append(REASON_ENDPOINT)
    return problems


def verify_record(record: Dict[str, Any], chunk_text: str, ontology: Any) -> Dict[str, Any]:
    """The verification block for one record: whether it passed, and every reason it did not."""
    source = squash_spaces(chunk_text)
    problems = check_entities(record, source) + check_relationships(record, source)
    types = types_closed.normalize_record_types(record, ontology)
    if not types["passed"]:
        problems.append(REASON_TYPE)
    return {"passed": not problems, "problems": problems,
            "type_mappings": types["mappings"],
            "checks": ["verbatim quote", "name in evidence", "endpoint in entity list",
                       "no empty required string", "confidence in range", "chunk id matches",
                       "type is in the closed set"]}


def verify_all(records: List[dict], chunks_by_id: Dict[str, dict], ontology: Any) -> List[dict]:
    """Every record with its verification block; a record whose chunk is missing cannot pass."""
    verified: List[dict] = []
    for record in records:
        chunk = chunks_by_id.get(record["chunk_id"])
        if chunk is None:
            block = {"passed": False, "type_mappings": [],
                     "problems": ["the chunk this record came from is not in the corpus"],
                     "checks": []}
        else:
            block = verify_record(record, chunk["text"], ontology)
        row = dict(record)
        row["verification"] = block
        verified.append(row)
    return verified


def build_report(verified: List[dict], chunks: List[dict]) -> Dict[str, Any]:
    """How many records passed, how many failed, and the count per reason."""
    counts: Dict[str, int] = {}
    failed_chunks: List[str] = []
    mappings: Dict[str, int] = {}
    mapping_rows: List[Dict[str, Any]] = []
    passed = 0
    for row in verified:
        for mapping in row["verification"].get("type_mappings") or []:
            key = str(mapping["from"]) + " -> " + str(mapping["to"])
            mappings[key] = mappings.get(key, 0) + 1
            mapping_rows.append(dict(mapping, chunk_id=row["chunk_id"]))
        if row["verification"]["passed"]:
            passed = passed + 1
            continue
        failed_chunks.append(row["chunk_id"])
        for problem in row["verification"]["problems"]:
            counts[problem] = counts.get(problem, 0) + 1
    rows = []
    for reason in counts:
        rows.append({"reason": reason, "count": counts[reason]})
    rows.sort(key=reason_order)
    return {"stage": "05_verify_extraction",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "chunks_in_corpus": len(chunks), "records_checked": len(verified),
            "records_passed": passed, "records_failed": len(verified) - passed,
            "chunks_without_a_record": len(chunks) - len(verified),
            "failed_chunk_ids": failed_chunks,
            "by_reason": rows,
            "type_mappings": {"count": len(mapping_rows),
                              "by_mapping": [{"mapping": key, "count": mappings[key]}
                                             for key in sorted(mappings)],
                              "detail": mapping_rows},
            "policy": "a failing record stays in the file with its reasons and is not passed to "
                      "the graph stages; nothing is deleted and no request is sent",
            "note": "four of the six checks are also enforced by the tested contract during "
                    "extraction, so they can trigger the one repair attempt; the name-in-evidence "
                    "check runs here, after the fact, because wiring it into the runner would mean "
                    "editing that tested file"}


def reason_order(row: Dict[str, Any]) -> Tuple[int, str]:
    """Most frequent first, then alphabetical."""
    return (-row["count"], row["reason"])


def print_report(report: Dict[str, Any], show: int) -> None:
    """The pass count, the reasons, then a few failing records to look at."""
    support.show_step("05", "extraction verification")
    support.show_row("records checked", report["records_checked"])
    support.show_row("records passed", report["records_passed"])
    support.show_row("records failed", report["records_failed"])
    support.show_row("chunks with no record at all", report["chunks_without_a_record"])
    for row in report["by_reason"]:
        print("    " + str(row["count"]).rjust(4) + "  " + row["reason"])
    support.show_row("type mappings applied", report["type_mappings"]["count"])
    for row in report["type_mappings"]["by_mapping"]:
        print("    " + str(row["count"]).rjust(4) + "  " + row["mapping"])
    if report["failed_chunk_ids"]:
        print("  failing chunks, first " + str(show) + ":")
        for chunk_id in report["failed_chunk_ids"][:show]:
            print("    " + chunk_id)
    support.show_row("verified records", support.repo_path(VERIFIED_PATH))
    support.show_row("report", support.repo_path(REPORT_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(RECORDS_PATH, "python pipeline/04_extract.py")
    support.require_file(CHUNKS_PATH, "python pipeline/03_filter_boilerplate.py")
    records = support.read_jsonl(RECORDS_PATH)
    chunks = support.read_jsonl(CHUNKS_PATH)
    try:
        ontology = load_ontology(ONTOLOGY_PATH)
    except OntologyError as error:
        print("Ontology problem: " + str(error))
        return 1
    chunks_by_id: Dict[str, dict] = {}
    for chunk in chunks:
        chunks_by_id[chunk["chunk_id"]] = chunk
    verified = verify_all(records, chunks_by_id, ontology)
    report = build_report(verified, chunks)
    support.write_jsonl(VERIFIED_PATH, verified)
    support.write_json(REPORT_PATH, report)
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
