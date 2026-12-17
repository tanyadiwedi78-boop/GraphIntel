"""Write the merge review sheet: thirty pairs, each one decision.

Step 04 compares every pair of mentions a blocking key puts together and merges the ones
above a similarity threshold, which is 0.85. That number was picked, not calibrated. This
turns thirty of those comparisons into a sheet a person can judge, so the threshold can be
moved on evidence instead of instinct.

The thirty are drawn in two halves on purpose: fifteen sit near the current cut, where the
answer actually moves the threshold, and fifteen are obvious, where a wrong verdict means
the sheet itself needs a second look before anything is concluded from it.

The pick is deterministic: the same pairs file always gives the same sheet, so a sweep
today is comparable with one run after the next resolve.

Run:  python evals/make_merge_pairs.py
      python evals/make_merge_pairs.py --count 30 --near 15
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

DEFAULT_PAIRS = REPO_ROOT / "reports" / "extraction_phase" / "resolution-pairs.jsonl"
DEFAULT_OUT = REPO_ROOT / "evals" / "merge-pairs.csv"
THRESHOLD = 0.85
NEAR_WINDOW = 0.10

COLUMNS = ["pair_id", "left_name", "right_name", "left_type", "right_type", "left_chunk",
           "right_chunk", "similarity", "settled_by", "verdict", "note"]

INSTRUCTIONS = [
    "# GraphIntel merge review. One row is one decision:",
    "# are these two names the same entity?",
    "#",
    "# Put same or different in the verdict column. Nothing else needs filling in.",
    "# Leave a row blank if you are unsure. A blank row is not scored.",
    "#",
    "# similarity is the cosine similarity of the two names' embeddings, which is the",
    "# number the 0.85 threshold cuts on. settled_by says which rule decided the pair:",
    "#   identity        same normalised name, type and ticker: merged at any threshold",
    "#   name variant    one name is the other with words added: merged at any threshold",
    "#   similarity      merged only because the score reached the threshold",
    "#   different type  two entity types, never merged",
    "#   (blank)         compared and left apart because the score was below the threshold",
    "#",
    "# Do not edit any column except verdict and note.",
    "# When the verdicts are done, run:  python evals/sweep_threshold.py",
]


def build_parser() -> argparse.ArgumentParser:
    """The command line, kept in its own function so the file reads top down."""
    parser = argparse.ArgumentParser(description="Write the merge review sheet.")
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS),
                        help="the pairs file step 04 wrote")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the sheet to write")
    parser.add_argument("--count", type=int, default=30, help="how many pairs (default: 30)")
    parser.add_argument("--near", type=int, default=15,
                        help="how many of them sit near the threshold (default: 15)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="the threshold the pipeline uses (default: 0.85)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite a sheet that already exists, losing any verdicts in it")
    return parser


def load_pairs(path: Path) -> List[Dict[str, Any]]:
    """Every compared pair, with duplicate comparisons of the same two mentions dropped."""
    if not Path(path).exists():
        raise SystemExit("No pairs file at " + str(path) + ".\n"
                         "Run python app/extraction/04_resolve.py first; it writes one.")
    rows: List[Dict[str, Any]] = []
    seen: List[str] = []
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
            key = "|".join([str(row.get("left")), str(row.get("right")),
                            str(row.get("left_chunk")), str(row.get("right_chunk"))])
            if key in seen:
                continue
            seen.append(key)
            rows.append(row)
    return rows


def near_the_cut(rows: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    """Pairs the threshold decides, nearest the cut first.

    A pair the name, type or ticker rules settle merges whatever the threshold is, so
    asking about it would not move anything; those are left for the obvious half.
    """
    sensitive = [row for row in rows
                 if str(row.get("settled_by") or "") in ("", "similarity")]
    return sorted(sensitive, key=distance_to(threshold))


def distance_to(threshold: float):
    """A sort key: the distance of a pair's similarity from the cut, then its names."""

    def key(row: Dict[str, Any]) -> Tuple[float, str, str]:
        return (abs(float(row.get("similarity") or 0.0) - threshold),
                str(row.get("left")), str(row.get("right")))
    return key


def obvious(rows: List[Dict[str, Any]], count: int,
            threshold: float) -> List[Dict[str, Any]]:
    """Pairs that are clearly the same and clearly not, as the sheet's sanity check."""
    same = [row for row in rows
            if str(row.get("settled_by") or "") in ("identity", "name variant")]
    same.sort(key=highest_first)
    different = [row for row in rows
                 if str(row.get("settled_by") or "") in ("", "different type")
                 and float(row.get("similarity") or 0.0) < threshold]
    different.sort(key=highest_first)
    different.reverse()
    half = count // 2
    picked = same[:half] + different[:count - half]
    return picked[:count]


def highest_first(row: Dict[str, Any]) -> Tuple[float, str, str]:
    """A sort key: highest similarity first, then the names, so the order is stable."""
    return (-float(row.get("similarity") or 0.0), str(row.get("left")), str(row.get("right")))


def unique(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows without repeating a pair already in the list."""
    kept: List[Dict[str, Any]] = []
    seen: List[str] = []
    for row in rows:
        key = "|".join([str(row.get("left")), str(row.get("right")),
                        str(row.get("left_chunk")), str(row.get("right_chunk"))])
        if key in seen:
            continue
        seen.append(key)
        kept.append(row)
    return kept


def choose(rows: List[Dict[str, Any]], count: int, near: int,
           threshold: float) -> Tuple[List[Dict[str, Any]], int]:
    """The near-cut half first, then the obvious half, then anything left to fill up."""
    close = near_the_cut(rows, threshold)
    picked = close[:near]
    picked = unique(picked + obvious(rows, count - len(picked), threshold))
    if len(picked) < count:
        picked = unique(picked + close[near:])
    near_count = len([row for row in picked
                      if abs(float(row.get("similarity") or 0.0) - threshold)
                      <= NEAR_WINDOW])
    return picked[:count], near_count


def write_sheet(path: Path, rows: List[Dict[str, Any]]) -> None:
    """The instructions, the header and the rows, in one CSV a person can edit."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        for line in INSTRUCTIONS:
            handle.write(line + "\n")
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for position, row in enumerate(rows, start=1):
            writer.writerow({"pair_id": "p" + str(position).zfill(2),
                             "left_name": str(row.get("left") or ""),
                             "right_name": str(row.get("right") or ""),
                             "left_type": str(row.get("left_type") or ""),
                             "right_type": str(row.get("right_type") or ""),
                             "left_chunk": str(row.get("left_chunk") or ""),
                             "right_chunk": str(row.get("right_chunk") or ""),
                             "similarity": str(row.get("similarity")),
                             "settled_by": str(row.get("settled_by") or "below threshold"),
                             "verdict": "", "note": ""})


def summarise(path: Path, rows: List[Dict[str, Any]], near_count: int,
              total: int, threshold: float) -> None:
    """What was written, and what to do with it."""
    print("")
    print("Step: merge review sheet")
    print("")
    print("  " + "pairs compared in the run".ljust(34) + str(total))
    print("  " + "pairs in the sheet".ljust(34) + str(len(rows)))
    near_label = "of those near the " + str(threshold) + " cut"
    print("  " + near_label.ljust(34) + str(near_count))
    print("  " + "sheet".ljust(34) + str(path))
    print("")
    print("  Open it, put same or different in the verdict column, then run:")
    print("    python evals/sweep_threshold.py")
    print("")


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    if out.exists() and not args.force:
        print("A sheet already exists at " + str(out) + ".")
        print("It may hold your verdicts, so nothing was overwritten.")
        print("Add --force to start over, which loses them.")
        return 1
    rows = load_pairs(Path(args.pairs))
    if not rows:
        print("The pairs file at " + str(args.pairs) + " has no rows.")
        return 1
    picked, near_count = choose(rows, args.count, args.near, args.threshold)
    write_sheet(out, picked)
    summarise(out, picked, near_count, len(rows), args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
