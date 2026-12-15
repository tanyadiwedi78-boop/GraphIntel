"""Score one extraction run against hand-labelled chunks.

The labels are the only place a person states what is true in a chunk. Without them the
pipeline can say how much it produced and never whether it was right, so this reads two
files and prints the numbers that turn yield into accuracy.

It matches on the canonical_id the pipeline itself enforces (a slug of the canonical
name), so an exact id is the only thing that counts: no substring, no fuzzy, no partial
name. A tail record carries its own chunk id, so it is not scored against the head.

Run:  python evals/score.py
      python evals/score.py --labels evals/labels-15.jsonl --show 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import slugify

DEFAULT_LABELS = REPO_ROOT / "evals" / "labels-15.jsonl"
DEFAULT_RECORDS = REPO_ROOT / "data" / "extraction_phase" / "records.jsonl"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Where the labels are, where the records are, and how many misses to print."""
    parser = argparse.ArgumentParser(description="Score extraction against hand labels.")
    parser.add_argument("--labels", default=str(DEFAULT_LABELS), help="the labels file")
    parser.add_argument("--records", default=str(DEFAULT_RECORDS), help="the records file")
    parser.add_argument("--show", type=int, default=10,
                        help="how many missing or extra ids to list (default: 10)")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    return parser.parse_args(argv)


def read_jsonl(path: Path, what: str) -> List[Dict[str, Any]]:
    """Every object in a JSON Lines file, with the line number when one will not parse."""
    if not path.exists():
        raise SystemExit("No " + what + " at " + str(path) + ".")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit("Line " + str(number) + " of " + str(path)
                                 + " is not valid JSON: " + str(error)) from None
            if not isinstance(row, dict):
                raise SystemExit("Line " + str(number) + " of " + str(path)
                                 + " is not a JSON object.")
            rows.append(row)
    return rows


def chunk_id_of(row: Dict[str, Any]) -> str:
    """The chunk id a label line or a record carries."""
    return str((row.get("metadata") or {}).get("chunk_id") or "").strip()


def entity_key(entity: Dict[str, Any]) -> str:
    """The id a labelled or extracted entity is matched on, normalised the pipeline's way.

    The pipeline refuses a record whose canonical_id is not the slug of its name, so
    slugifying both sides is the same normalisation, and nothing weaker: two different
    names never collapse into one id unless the pipeline itself would collapse them.
    """
    canonical_id = str(entity.get("canonical_id") or "").strip()
    if canonical_id:
        return slugify(canonical_id)
    return slugify(entity.get("canonical_name"))


def entity_type_of(entity: Dict[str, Any]) -> str:
    """The type as written, or a marker when the label left it blank."""
    kind = str(entity.get("type") or "").strip()
    if kind:
        return kind
    return "unlabelled_type"


def relationship_key(relationship: Dict[str, Any]) -> Tuple[str, str, str]:
    """A relationship is the same relationship when the pair and the type all match."""
    source = slugify(relationship.get("source"))
    target = slugify(relationship.get("target"))
    kind = str(relationship.get("type") or "").strip()
    return source, target, kind


def relationship_label(key: Tuple[str, str, str]) -> str:
    """A relationship as one readable line."""
    return key[0] + " -[" + key[2] + "]-> " + key[1]


def labelled_entities(label: Dict[str, Any]) -> Dict[str, str]:
    """Id to type for every entity the label states, skipping blank template rows."""
    stated: Dict[str, str] = {}
    for entity in label.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        key = entity_key(entity)
        if not key:
            continue
        stated[key] = entity_type_of(entity)
    return stated


def labelled_relationships(label: Dict[str, Any]) -> Dict[Tuple[str, str, str], bool]:
    """Every relationship the label states, skipping rows with a blank end or type."""
    stated: Dict[Tuple[str, str, str], bool] = {}
    for relationship in label.get("relationships") or []:
        if not isinstance(relationship, dict):
            continue
        key = relationship_key(relationship)
        if not key[0] or not key[1] or not key[2]:
            continue
        stated[key] = True
    return stated


def extracted_entities(record: Dict[str, Any]) -> Dict[str, str]:
    """Id to type for every entity the model returned for one chunk."""
    found: Dict[str, str] = {}
    for entity in record.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        key = entity_key(entity)
        if not key:
            continue
        found[key] = entity_type_of(entity)
    return found


def extracted_relationships(record: Dict[str, Any]) -> Dict[Tuple[str, str, str], bool]:
    """Every relationship the model returned for one chunk."""
    found: Dict[Tuple[str, str, str], bool] = {}
    for relationship in record.get("relationships") or []:
        if not isinstance(relationship, dict):
            continue
        key = relationship_key(relationship)
        if not key[0] or not key[1] or not key[2]:
            continue
        found[key] = True
    return found


def share(numerator: int, denominator: int) -> Optional[float]:
    """A fraction, or None when there is nothing to divide by rather than a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def records_by_chunk(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The newest record per chunk id, because a resumed run can leave more than one."""
    newest: Dict[str, Dict[str, Any]] = {}
    for record in records:
        chunk_id = chunk_id_of(record)
        if not chunk_id:
            continue
        newest[chunk_id] = record
    return newest


def score_entities(labels: List[Dict[str, Any]],
                   records: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Entity precision and recall over the labelled chunks, with a per-type split."""
    stated = 0
    found = 0
    matched = 0
    type_differs = 0
    missing: List[str] = []
    extra: List[str] = []
    by_type: Dict[str, Dict[str, int]] = {}
    for label in labels:
        chunk_id = chunk_id_of(label)
        truth = labelled_entities(label)
        record = records.get(chunk_id)
        seen: Dict[str, str] = {}
        if record is not None:
            seen = extracted_entities(record)
        stated = stated + len(truth)
        found = found + len(seen)
        for key in truth:
            bucket = by_type.setdefault(truth[key], {"labelled": 0, "extracted": 0, "matched": 0})
            bucket["labelled"] = bucket["labelled"] + 1
            if key in seen:
                matched = matched + 1
                bucket["matched"] = bucket["matched"] + 1
                if seen[key] != truth[key]:
                    type_differs = type_differs + 1
            else:
                missing.append(chunk_id + " " + key)
        for key in seen:
            # Every extracted entity counts towards its type's precision, matched or not.
            bucket = by_type.setdefault(seen[key], {"labelled": 0, "extracted": 0, "matched": 0})
            bucket["extracted"] = bucket["extracted"] + 1
            if key in truth:
                continue
            extra.append(chunk_id + " " + key)
    return {"labelled": stated, "extracted": found, "matched": matched,
            "missing": len(missing), "extra": len(extra),
            "precision": share(matched, found), "recall": share(matched, stated),
            "type_differs": type_differs, "missing_examples": missing,
            "extra_examples": extra, "by_type": by_type}


def score_relationships(labels: List[Dict[str, Any]],
                        records: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Relationship precision and recall over the labelled chunks, with a per-type split."""
    stated = 0
    found = 0
    matched = 0
    pair_only = 0
    missing: List[str] = []
    extra: List[str] = []
    by_type: Dict[str, Dict[str, int]] = {}
    for label in labels:
        chunk_id = chunk_id_of(label)
        truth = labelled_relationships(label)
        record = records.get(chunk_id)
        seen: Dict[Tuple[str, str, str], bool] = {}
        if record is not None:
            seen = extracted_relationships(record)
        stated = stated + len(truth)
        found = found + len(seen)
        seen_pairs: Dict[Tuple[str, str], bool] = {}
        for key in seen:
            seen_pairs[(key[0], key[1])] = True
        for key in truth:
            bucket = by_type.setdefault(key[2], {"labelled": 0, "extracted": 0, "matched": 0})
            bucket["labelled"] = bucket["labelled"] + 1
            if key in seen:
                matched = matched + 1
                bucket["matched"] = bucket["matched"] + 1
                continue
            missing.append(chunk_id + " " + relationship_label(key))
            if (key[0], key[1]) in seen_pairs:
                pair_only = pair_only + 1
        for key in seen:
            # Every extracted relationship counts towards its type's precision.
            bucket = by_type.setdefault(key[2], {"labelled": 0, "extracted": 0, "matched": 0})
            bucket["extracted"] = bucket["extracted"] + 1
            if key in truth:
                continue
            extra.append(chunk_id + " " + relationship_label(key))
    return {"labelled": stated, "extracted": found, "matched": matched,
            "missing": len(missing), "extra": len(extra),
            "precision": share(matched, found), "recall": share(matched, stated),
            "pair_right_type_wrong": pair_only, "missing_examples": missing,
            "extra_examples": extra, "by_type": by_type}


def score(labels: List[Dict[str, Any]],
          records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything the report needs: the two scores, the counts and the coverage."""
    scored: List[Dict[str, Any]] = []
    unscored: List[str] = []
    for label in labels:
        chunk_id = chunk_id_of(label)
        if not chunk_id:
            continue
        if not labelled_entities(label) and not labelled_relationships(label):
            unscored.append(chunk_id)
            continue
        scored.append(label)
    by_chunk = records_by_chunk(records)
    with_record = 0
    no_record: List[str] = []
    for label in scored:
        chunk_id = chunk_id_of(label)
        if chunk_id in by_chunk:
            with_record = with_record + 1
        else:
            no_record.append(chunk_id)
    return {"labelled_chunks": len(labels), "scored_chunks": len(scored),
            "empty_labels": len(unscored), "chunks_with_a_record": with_record,
            "chunks_with_no_record": len(no_record),
            "no_record_examples": no_record,
            "records_read": len(records), "records_usable": len(by_chunk),
            "entities": score_entities(scored, by_chunk),
            "relationships": score_relationships(scored, by_chunk)}


def shown(value: Optional[float]) -> str:
    """A score, or "n/a" when there was nothing to divide by."""
    if value is None:
        return "n/a"
    return str(value)


def print_report(result: Dict[str, Any], show: int) -> None:
    """The numbers a person reads to decide whether the extraction is any good."""
    print("")
    print("Eval: " + str(result["labelled_chunks"]) + " labelled chunks, "
          + str(result["scored_chunks"]) + " with something to score, "
          + str(result["chunks_with_a_record"]) + " with a record")
    if result["empty_labels"]:
        print("  still empty, so not scored: " + str(result["empty_labels"]))
    if result["chunks_with_no_record"]:
        print("  no record yet, so everything in them counts as missed: "
              + str(result["chunks_with_no_record"]))
    for name in ("entities", "relationships"):
        block = result[name]
        print("")
        print("  " + name.ljust(14) + "precision " + shown(block["precision"]).ljust(7)
              + "recall " + shown(block["recall"]).ljust(7)
              + " (labelled " + str(block["labelled"]) + ", extracted "
              + str(block["extracted"]) + ", matched " + str(block["matched"])
              + ", missing " + str(block["missing"]) + ", extra " + str(block["extra"]) + ")")
        for kind in sorted(block["by_type"]):
            bucket = block["by_type"][kind]
            print("    " + str(kind).ljust(24)
                  + "labelled " + str(bucket["labelled"]).rjust(3)
                  + "  extracted " + str(bucket["extracted"]).rjust(3)
                  + "  matched " + str(bucket["matched"]).rjust(3)
                  + "  recall " + shown(share(bucket["matched"], bucket["labelled"])).ljust(7)
                  + "  precision " + shown(share(bucket["matched"], bucket["extracted"])))
    if result["entities"]["type_differs"]:
        print("")
        print("  " + str(result["entities"]["type_differs"])
              + " entities matched on id but not on type")
    if result["relationships"]["pair_right_type_wrong"]:
        print("  " + str(result["relationships"]["pair_right_type_wrong"])
              + " relationships had the right pair and the wrong type")
    for key in ("missing_examples", "extra_examples"):
        lines = result["entities"][key][:show]
        if lines:
            print("")
            print("  entities " + key.replace("_examples", "").replace("_", " ") + ":")
            for line in lines:
                print("    " + line)
        lines = result["relationships"][key][:show]
        if lines:
            print("")
            print("  relationships " + key.replace("_examples", "").replace("_", " ") + ":")
            for line in lines:
                print("    " + line)
    print("")


def main(argv: List[str] = None) -> int:
    """Read the labels and the records, then print the score."""
    args = parse_args(argv)
    labels = read_jsonl(Path(args.labels), "labels file")
    if not labels:
        print("Nothing to score yet: " + str(args.labels) + " holds no chunks.")
        print("Run python evals/make_labels.py, then fill in the entities and relationships.")
        return 0
    records_path = Path(args.records)
    records: List[Dict[str, Any]] = []
    if records_path.exists():
        records = read_jsonl(records_path, "records file")
    else:
        # No run yet is not an error: the labels are the work, and the score is zero until
        # there is something to compare them with.
        print("No records at " + str(records_path) + " yet, so every labelled fact counts "
              "as missed.")
    result = score(labels, records)
    if result["scored_chunks"] == 0:
        print("Nothing to score yet: the " + str(result["labelled_chunks"])
              + " chunks in " + str(args.labels) + " have no entities or relationships filled in.")
        print("Open the file and type the facts for each chunk, then run this again.")
        return 0
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print_report(result, args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
