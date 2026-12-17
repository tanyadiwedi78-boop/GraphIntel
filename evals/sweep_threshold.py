"""Sweep the merge threshold over the reviewed pairs and say where precision holds.

Step 04 merges two mentions when their names are similar enough, and the cut is 0.85.
This reads the verdicts from the merge review sheet, re-decides every reviewed pair at
each threshold, and reports precision and recall at each one, so the cut can be chosen on
evidence.

Only the pairs the vector decides move with the threshold. The name, type and ticker rules
merge whatever the cut is, exactly as they do in step 04, so the sweep cannot pretend a
pair the rules settle is a threshold decision.

Thirty pairs is a small sample: this tells you the direction and the safe side of the cut,
not a constant to hard-code. app/graph/resolution.py calibrate() is the full method on a
larger reviewed set.

Run:  python evals/sweep_threshold.py
      python evals/sweep_threshold.py --start 0.60 --stop 0.98 --step 0.02
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHEET = REPO_ROOT / "evals" / "merge-pairs.csv"
CURRENT_THRESHOLD = 0.85
VERDICTS = ("", "same", "different")
FIXED_MERGES = ("identity", "name variant")


def build_parser() -> argparse.ArgumentParser:
    """The command line: which sheet, and the range of cuts to try."""
    parser = argparse.ArgumentParser(description="Sweep the merge threshold.")
    parser.add_argument("--sheet", default=str(DEFAULT_SHEET), help="the review sheet")
    parser.add_argument("--start", type=float, default=0.60, help="first cut (default: 0.60)")
    parser.add_argument("--stop", type=float, default=0.98, help="last cut (default: 0.98)")
    parser.add_argument("--step", type=float, default=0.02, help="step (default: 0.02)")
    return parser


def read_sheet(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The reviewed pairs, and the rows that cannot be scored."""
    if not Path(path).exists():
        raise SystemExit("No sheet at " + str(path) + ".\n"
                         "Run python evals/make_merge_pairs.py first.")
    lines: List[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            lines.append(line)
    rows: List[Dict[str, Any]] = []
    problems: List[str] = []
    for number, row in enumerate(csv.DictReader(lines), start=2):
        cleaned = {str(key or "").strip(): str(value or "").strip()
                   for key, value in row.items()}
        verdict = cleaned.get("verdict", "").lower()
        if verdict not in VERDICTS:
            problems.append("row " + str(number) + ": verdict " + repr(verdict)
                            + " is not same, different or blank")
            continue
        try:
            similarity = float(cleaned.get("similarity") or "")
        except ValueError:
            problems.append("row " + str(number) + ": similarity is not a number")
            continue
        rows.append({"pair_id": cleaned.get("pair_id", ""),
                     "left": cleaned.get("left_name", ""),
                     "right": cleaned.get("right_name", ""),
                     "left_type": cleaned.get("left_type", ""),
                     "right_type": cleaned.get("right_type", ""),
                     "similarity": similarity,
                     "settled_by": cleaned.get("settled_by", ""),
                     "verdict": verdict})
    return rows, problems


def merges_at(row: Dict[str, Any], threshold: float) -> bool:
    """Whether step 04 would merge this pair at this cut, following its own rule order."""
    settled = str(row.get("settled_by") or "")
    if settled == "different type":
        return False
    if str(row.get("left_type")) != str(row.get("right_type")):
        return False
    if settled in FIXED_MERGES:
        return True
    return float(row.get("similarity") or 0.0) >= threshold


def score_at(rows: List[Dict[str, Any]], threshold: float) -> Dict[str, int]:
    """Right and wrong merges at one cut, against the verdicts."""
    counts = {"merged": 0, "right": 0, "wrong": 0, "missed": 0}
    for row in rows:
        if not row["verdict"]:
            continue
        merged = merges_at(row, threshold)
        if merged:
            counts["merged"] = counts["merged"] + 1
        if merged and row["verdict"] == "same":
            counts["right"] = counts["right"] + 1
        if merged and row["verdict"] == "different":
            counts["wrong"] = counts["wrong"] + 1
        if not merged and row["verdict"] == "same":
            counts["missed"] = counts["missed"] + 1
    return counts


def share(numerator: int, denominator: int) -> Optional[float]:
    """A ratio, or None when the denominator is zero."""
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def shown(value: Optional[float]) -> str:
    """A ratio for the console, or a dash when there is nothing to compute."""
    if value is None:
        return "-"
    return format(value, ".3f")


def thresholds(start: float, stop: float, step: float) -> List[float]:
    """Every cut to try, from the start to the stop inclusive."""
    cuts: List[float] = []
    value = start
    while value <= stop + 1e-9:
        cuts.append(round(value, 4))
        value = value + step
    return cuts


def sweep(rows: List[Dict[str, Any]], cuts: List[float]) -> List[Dict[str, Any]]:
    """One row per cut, with precision, recall and f1 already worked out."""
    table: List[Dict[str, Any]] = []
    for cut in cuts:
        counts = score_at(rows, cut)
        precision = share(counts["right"], counts["right"] + counts["wrong"])
        recall = share(counts["right"], counts["right"] + counts["missed"])
        f1 = None
        if precision is not None and recall is not None:
            f1 = 0.0 if precision + recall == 0 else \
                2 * precision * recall / (precision + recall)
        table.append({"cut": cut, "counts": counts, "precision": precision,
                      "recall": recall, "f1": f1})
    return table


def print_table(table: List[Dict[str, Any]]) -> None:
    """The sweep, one line per cut, with the current cut marked."""
    print("    " + "cut".ljust(8) + "merged".rjust(8) + "right".rjust(7) + "wrong".rjust(7)
          + "missed".rjust(8) + "precision".rjust(11) + "recall".rjust(9) + "f1".rjust(8))
    for row in table:
        mark = "  <- current" if abs(row["cut"] - CURRENT_THRESHOLD) < 1e-9 else ""
        print("    " + format(row["cut"], ".2f").ljust(8)
              + str(row["counts"]["merged"]).rjust(8)
              + str(row["counts"]["right"]).rjust(7)
              + str(row["counts"]["wrong"]).rjust(7)
              + str(row["counts"]["missed"]).rjust(8)
              + shown(row["precision"]).rjust(11)
              + shown(row["recall"]).rjust(9)
              + shown(row["f1"]).rjust(8) + mark)


def safest_cut(table: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The lowest cut that makes no wrong merge, which is the one worth using.

    A wrong merge puts two companies in one node and quietly corrupts every edge that
    touches it; a missed merge leaves two nodes for one company, which is visible and
    fixable. So the cut to pick is the lowest one that still makes no wrong merge: every
    cut above it is clean too, but each one drops a pair that should have merged.
    """
    clean = [row for row in table if row["counts"]["wrong"] == 0 and row["counts"]["right"]]
    if not clean:
        return None
    return sorted(clean, key=lambda row: (-(row["recall"] or 0.0), row["cut"]))[0]


def best_f1(table: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The cut with the best f1, which balances a missed merge against a wrong one."""
    scored = [row for row in table if row["f1"] is not None and row["counts"]["right"]]
    if not scored:
        return None
    return sorted(scored, key=lambda row: (-(row["f1"] or 0.0), -row["cut"]))[0]


def print_reading(table: List[Dict[str, Any]], reviewed: int) -> None:
    """The one line a person actually needs: which cut to use, and why."""
    safe = safest_cut(table)
    best = best_f1(table)
    print("")
    if safe is None:
        print("  No cut in this range avoids a wrong merge on these verdicts. Read the")
        print("  pairs again: either the sheet or the current rules are off.")
    else:
        print("  Every cut from " + format(safe["cut"], ".2f") + " up makes no wrong merge.")
        print("  The one to use is " + format(safe["cut"], ".2f") + ": recall "
              + shown(safe["recall"]) + ", keeping " + str(safe["counts"]["right"]) + " of "
              + str(safe["counts"]["right"] + safe["counts"]["missed"])
              + " pairs that are the same.")
    if best is not None:
        print("  Best f1: " + format(best["cut"], ".2f") + " (precision "
              + shown(best["precision"]) + ", recall " + shown(best["recall"]) + ").")
    current = [row for row in table if abs(row["cut"] - CURRENT_THRESHOLD) < 1e-9]
    if current:
        row = current[0]
        print("  At the current " + format(CURRENT_THRESHOLD, ".2f") + ": precision "
              + shown(row["precision"]) + ", recall " + shown(row["recall"]) + ", "
              + str(row["counts"]["wrong"]) + " wrong merge(s).")
    print("")
    print("  These rest on " + str(reviewed) + " reviewed pair(s). That is enough to see")
    print("  the direction and the safe side of the cut, not to hard-code a constant:")
    print("  app/graph/resolution.py calibrate() is the same idea on a larger reviewed set.")


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    rows, problems = read_sheet(Path(args.sheet))
    print("")
    print("Step: sweep the merge threshold")
    print("")
    print("  " + "sheet".ljust(30) + str(args.sheet))
    reviewed = [row for row in rows if row["verdict"]]
    same = len([row for row in reviewed if row["verdict"] == "same"])
    print("  " + "pairs in the sheet".ljust(30) + str(len(rows)))
    print("  " + "pairs with a verdict".ljust(30) + str(len(reviewed)))
    print("  " + "same / different".ljust(30) + str(same) + " / " + str(len(reviewed) - same))
    if problems:
        print("")
        print("  the sheet has " + str(len(problems)) + " row(s) that cannot be scored:")
        for problem in problems[:10]:
            print("    " + problem)
    if not reviewed:
        print("")
        print("  Nothing has a verdict yet, so there is no sweep to run.")
        return 1
    table = sweep(reviewed, thresholds(args.start, args.stop, args.step))
    print("")
    print_table(table)
    print_reading(table, len(reviewed))
    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
