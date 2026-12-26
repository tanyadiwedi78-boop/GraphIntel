"""Score the review sheet: entity and relationship precision, recall and F1.

The sheet holds one decision per row, written by hand. This reads it and prints the
arithmetic, not only the answer, so the numbers can be checked: precision is the correct
items over everything the extractor produced, recall is the correct items over everything
that was true in the chunk, and both are stated with the counts that made them.

A row left blank is not scored and is never counted as wrong; it is reported as not
reviewed, and the coverage line says how much of the sheet the numbers rest on.

Run:  python evals/score_review.py
      python evals/score_review.py --sheet evals/review-items.csv --show 12
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SHEET = REPO_ROOT / "evals" / "review-items.csv"
VERDICTS = ("", "correct", "wrong", "missing")
EVIDENCE_VERDICTS = ("", "yes", "no")
EXTRACTED_KINDS = ("entity", "relationship")
ADD_KINDS = ("add-entity", "add-relationship")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which sheet to read, and how many problem rows to print."""
    parser = argparse.ArgumentParser(description="Score the review sheet.")
    parser.add_argument("--sheet", default=str(DEFAULT_SHEET), help="the sheet to score")
    parser.add_argument("--show", type=int, default=8,
                        help="how many wrong or missing items to print (default: 8)")
    return parser.parse_args(argv)


def read_sheet(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    """Every data row of the sheet, and the problems found while reading it."""
    if not Path(path).exists():
        raise SystemExit("No sheet at " + str(path) + ".\n"
                         "Run python evals/review_sheet.py first.")
    lines = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            lines.append(line)
    if not lines:
        raise SystemExit("The sheet at " + str(path) + " has no rows.")
    rows: List[Dict[str, str]] = []
    problems: List[str] = []
    reader = csv.DictReader(lines)
    for number, row in enumerate(reader, start=2):
        cleaned = {str(key or "").strip(): str(value or "").strip()
                   for key, value in row.items()}
        kind = cleaned.get("kind", "")
        verdict = cleaned.get("verdict", "").lower()
        if kind not in EXTRACTED_KINDS + ADD_KINDS:
            problems.append("row " + str(number) + ": unknown kind " + repr(kind))
            continue
        if verdict not in VERDICTS:
            problems.append("row " + str(number) + ": verdict " + repr(verdict)
                            + " is not correct, wrong, missing or blank")
            continue
        evidence_verdict = cleaned.get("evidence_verdict", "").lower()
        if evidence_verdict not in EVIDENCE_VERDICTS:
            problems.append("row " + str(number) + ": evidence_verdict "
                            + repr(evidence_verdict) + " is not yes, no or blank")
            continue
        cleaned["evidence_verdict"] = evidence_verdict
        if kind in EXTRACTED_KINDS and verdict == "missing":
            problems.append("row " + str(number) + ": an item the extractor produced cannot "
                            "be missing; use correct, wrong, or leave it blank")
            continue
        cleaned["verdict"] = verdict
        rows.append(cleaned)
    return rows, problems


def kind_of_add(kind: str) -> str:
    """The kind an add- row stands for, so a miss is counted beside what was found."""
    if kind == "add-entity":
        return "entity"
    return "relationship"


def tally(rows: List[Dict[str, str]], kind: str) -> Dict[str, int]:
    """Correct, wrong, missing and unreviewed counts for one kind of item."""
    counts = {"correct": 0, "wrong": 0, "missing": 0, "unreviewed": 0}
    for row in rows:
        if row["kind"] in EXTRACTED_KINDS and row["kind"] == kind:
            if row["verdict"] == "correct":
                counts["correct"] = counts["correct"] + 1
            elif row["verdict"] == "wrong":
                counts["wrong"] = counts["wrong"] + 1
            else:
                counts["unreviewed"] = counts["unreviewed"] + 1
            continue
        if row["kind"] in ADD_KINDS and kind_of_add(row["kind"]) == kind:
            if row["item"]:
                counts["missing"] = counts["missing"] + 1
    return counts


def share(numerator: int, denominator: int) -> Optional[float]:
    """A ratio, or None when the denominator is zero, so nothing is reported as 0/0."""
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def f1_of(precision: Optional[float], recall: Optional[float]) -> Optional[float]:
    """The harmonic mean, or None when either side is missing."""
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def shown(value: Optional[float]) -> str:
    """A ratio for the console, or a word when there is nothing to compute."""
    if value is None:
        return "not measured"
    return format(value, ".3f")


def print_kind(label: str, counts: Dict[str, int]) -> Dict[str, Optional[float]]:
    """One kind of item, with the arithmetic that produced each number."""
    produced = counts["correct"] + counts["wrong"]
    stated = counts["correct"] + counts["missing"]
    precision = share(counts["correct"], produced)
    recall = share(counts["correct"], stated)
    print("  " + label.ljust(34) + "correct " + str(counts["correct"])
          + ", wrong " + str(counts["wrong"]) + ", missing " + str(counts["missing"])
          + ", unreviewed " + str(counts["unreviewed"]))
    print("    " + "precision".ljust(32) + str(counts["correct"]) + "/" + str(produced)
          + " = " + shown(precision))
    print("    " + "recall".ljust(32) + str(counts["correct"]) + "/" + str(stated)
          + " = " + shown(recall))
    print("    " + "f1".ljust(32) + shown(f1_of(precision, recall)))
    return {"precision": precision, "recall": recall, "f1": f1_of(precision, recall)}


def reviewed_chunks(rows: List[Dict[str, str]]) -> Dict[str, bool]:
    """Which chunk ids have at least one decision on them, a quote verdict included."""
    seen: Dict[str, bool] = {}
    for row in rows:
        key = row.get("case", "") + "|" + row.get("chunk_id", "")
        decided = (bool(row["verdict"]) or bool(row.get("evidence_verdict"))
                   or bool(row["item"] and row["kind"] in ADD_KINDS))
        seen[key] = seen.get(key, False) or decided
    return seen


def chunk_table(rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Per chunk, how many items were right, wrong and missed, worst first."""
    order: List[str] = []
    per_chunk: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("case", "") + "|" + row.get("chunk_id", "")
        if key not in per_chunk:
            per_chunk[key] = {"case": row.get("case", ""), "chunk_id": row.get("chunk_id", ""),
                              "correct": 0, "wrong": 0, "missing": 0, "blank": 0}
            order.append(key)
        entry = per_chunk[key]
        if row["kind"] in EXTRACTED_KINDS:
            if row["verdict"] == "correct":
                entry["correct"] = entry["correct"] + 1
            elif row["verdict"] == "wrong":
                entry["wrong"] = entry["wrong"] + 1
            else:
                entry["blank"] = entry["blank"] + 1
        elif row["item"]:
            entry["missing"] = entry["missing"] + 1
    table = [per_chunk[key] for key in order]
    table.sort(key=problems_first)
    return table


def problems_first(entry: Dict[str, Any]) -> Tuple[int, str]:
    """The chunks with the most wrong and missing items first, then by chunk id."""
    return (-(entry["wrong"] + entry["missing"]), str(entry["chunk_id"]))


def evidence_tally(rows: List[Dict[str, str]]) -> Dict[str, int]:
    """Whether the quote the extractor gave supports the relationship it was given for.

    This is a separate question from whether the relationship is true, and it is the one
    a substring check cannot answer: a real quote can be attached to the wrong edge. A
    blank cell is unreviewed and is never counted as either answer.
    """
    counts = {"supported": 0, "unsupported": 0, "unreviewed": 0, "no_quote": 0,
              "correct_but_unsupported": 0, "wrong_but_supported": 0}
    for row in rows:
        if row["kind"] != "relationship":
            continue
        if not str(row.get("evidence") or "").strip():
            counts["no_quote"] = counts["no_quote"] + 1
            continue
        answer = str(row.get("evidence_verdict") or "")
        if answer == "yes":
            counts["supported"] = counts["supported"] + 1
            if row["verdict"] == "wrong":
                counts["wrong_but_supported"] = counts["wrong_but_supported"] + 1
        elif answer == "no":
            counts["unsupported"] = counts["unsupported"] + 1
            if row["verdict"] == "correct":
                counts["correct_but_unsupported"] = counts["correct_but_unsupported"] + 1
        else:
            counts["unreviewed"] = counts["unreviewed"] + 1
    return counts


def print_evidence(counts: Dict[str, int]) -> Optional[float]:
    """The evidence-quote accuracy, with the counts that produced it."""
    judged = counts["supported"] + counts["unsupported"]
    accuracy = share(counts["supported"], judged)
    print("  " + "evidence quotes".ljust(34) + "supported " + str(counts["supported"])
          + ", not supported " + str(counts["unsupported"])
          + ", unreviewed " + str(counts["unreviewed"]))
    print("    " + "evidence-quote accuracy".ljust(32) + str(counts["supported"]) + "/"
          + str(judged) + " = " + shown(accuracy))
    if counts["no_quote"]:
        print("    " + "relationships with no quote".ljust(32) + str(counts["no_quote"]))
    if counts["correct_but_unsupported"]:
        print("    " + "true, but the quote does not support it".ljust(32)
              + str(counts["correct_but_unsupported"]))
    if counts["wrong_but_supported"]:
        print("    " + "wrong, but the quote does support it".ljust(32)
              + str(counts["wrong_but_supported"]))
    return accuracy


def print_problems(rows: List[Dict[str, str]], show: int) -> None:
    """The rows worth looking at again: what was wrong, and what was missed."""
    wrong = [row for row in rows if row["verdict"] == "wrong"]
    missing = [row for row in rows if row["kind"] in ADD_KINDS and row["item"]]
    if not wrong and not missing:
        return
    print("")
    print("  what to look at first:")
    for row in wrong[:show]:
        print("    wrong    " + row["chunk_id"] + "  " + row["kind"].ljust(12)
              + str(row["item"])[:70])
    for row in missing[:show]:
        print("    missing  " + row["chunk_id"] + "  " + kind_of_add(row["kind"]).ljust(12)
              + "  " + str(row["item"])[:70])


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    rows, problems = read_sheet(Path(args.sheet))
    print("")
    print("Step: score the review sheet")
    print("")
    print("  " + "sheet".ljust(34) + str(args.sheet))
    reviewed = reviewed_chunks(rows)
    decided = len([key for key in reviewed if reviewed[key]])
    print("  " + "chunks in the sheet".ljust(34) + str(len(reviewed)))
    print("  " + "chunks with at least one verdict".ljust(34) + str(decided))
    if problems:
        print("")
        print("  the sheet has " + str(len(problems)) + " row(s) that cannot be scored:")
        for problem in problems[:10]:
            print("    " + problem)
    if decided == 0:
        print("")
        print("  Nothing has a verdict yet, so there is nothing to score.")
        return 1
    print("")
    entity = print_kind("entities", tally(rows, "entity"))
    print("")
    relationship = print_kind("relationships", tally(rows, "relationship"))
    print("")
    evidence = print_evidence(evidence_tally(rows))
    print_problems(rows, args.show)
    print("")
    print("  per chunk, worst first:")
    for entry in chunk_table(rows)[:15]:
        print("    " + str(entry["chunk_id"])[:38].ljust(40)
              + "correct " + str(entry["correct"]).rjust(3)
              + "  wrong " + str(entry["wrong"]).rjust(3)
              + "  missing " + str(entry["missing"]).rjust(3)
              + "  blank " + str(entry["blank"]).rjust(3))
    print("")
    print("  Entity precision " + shown(entity["precision"]) + ", recall "
          + shown(entity["recall"]) + ". Relationship precision "
          + shown(relationship["precision"]) + ", recall " + shown(relationship["recall"])
          + ". Evidence-quote accuracy " + shown(evidence) + ".")
    print("  These rest on " + str(decided) + " chunk(s); a bigger sheet moves them more.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
