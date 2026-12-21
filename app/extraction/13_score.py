"""Stage 13: score the answers from stage 12 against the expected answers.

The rules are in score_support.py: how much of the expected answer an answer carries, the
figures it must contain, and whether a cited chunk holds the expected evidence. No model is
called, so the number only moves when the system does.

Run:  python app/extraction/13_score.py
      python app/extraction/13_score.py --show
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import qa_support as qa
from app.extraction.score_support import score_row

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
ANSWERS_PATH = DATA_DIR / "answers.jsonl"
SCORES_PATH = DATA_DIR / "scores.json"
PATHS = ("graph", "vector")
SCORED_OUTCOMES = ("correct", "partly", "wrong")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The files to read, where the score goes, and how much to print."""
    parser = argparse.ArgumentParser(description="Score the answers against the expected answers.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--answers", default=str(ANSWERS_PATH), help="the answers file")
    parser.add_argument("--out", default=str(SCORES_PATH), help="the scores file to write")
    parser.add_argument("--show", action="store_true", help="print one line per answer")
    return parser.parse_args(argv)


def read_rows(path: Path) -> List[Dict[str, Any]]:
    """One JSON object per line, or a plain stop when the file is missing."""
    if not path.is_file():
        raise SystemExit("No file at " + str(path) + ". Run the stage before this one first.")
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def count(rows: List[Dict[str, Any]], key: str, value: str) -> int:
    """How many rows carry this value for one key."""
    total = 0
    for row in rows:
        if row.get(key) == value:
            total += 1
    return total


def summarise(scored: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per path, plus the paired count where both paths answered."""
    answered: Dict[str, set] = {}
    for row in scored:
        if row.get("answered"):
            answered.setdefault(row["question_id"], set()).add(row["path"])
    paired = 0
    for paths in answered.values():
        if len(paths) == len(PATHS):
            paired += 1
    summary: List[Dict[str, Any]] = []
    for name in PATHS:
        rows = [row for row in scored if row["path"] == name]
        summary.append({"path": name,
                        "answered": len([row for row in rows if row.get("answered")]),
                        "correct": count(rows, "outcome", "correct"),
                        "partly": count(rows, "outcome", "partly"),
                        "wrong": count(rows, "outcome", "wrong"),
                        "citation_right": count(rows, "citation", "right"),
                        "citation_wrong": count(rows, "citation", "wrong"),
                        "paired": paired})
    return summary


def print_table(summary: List[Dict[str, Any]]) -> None:
    """The table the number is read from."""
    print("  " + "path".ljust(10) + "answered".rjust(9) + "correct".rjust(9) + "partly".rjust(9)
          + "wrong".rjust(9) + "cite ok".rjust(9) + "cite bad".rjust(9) + "paired".rjust(9))
    for row in summary:
        print("  " + str(row["path"]).ljust(10) + str(row["answered"]).rjust(9)
              + str(row["correct"]).rjust(9) + str(row["partly"]).rjust(9)
              + str(row["wrong"]).rjust(9) + str(row["citation_right"]).rjust(9)
              + str(row["citation_wrong"]).rjust(9) + str(row["paired"]).rjust(9))


def main(argv: List[str] = None) -> int:
    """Load the answers and the questions, score them, write the file, print the table."""
    args = parse_args(argv)
    document = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = {str(row.get("id") or ""): row for row in document.get("questions") or []}
    answers = read_rows(Path(args.answers))
    if not answers:
        print("No answers in " + str(Path(args.answers)) + ". Run stage 12 first.")
        return 1
    texts = qa.chunk_texts()
    scored: List[Dict[str, Any]] = []
    for row in answers:
        question = questions.get(str(row.get("question_id") or ""))
        if question is None:
            continue
        scored.append(score_row(row, question, texts))
    summary = summarise(scored)
    document_out = {"scored_at": datetime.now(timezone.utc).isoformat(),
                    "answers_file": str(Path(args.answers)), "paths": summary, "rows": scored}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(document_out, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print("")
    print("Stage 13: score the answers")
    print_table(summary)
    print("")
    print("  scores written to " + str(Path(args.out)))
    if args.show:
        for row in scored:
            print("  " + row["question_id"].ljust(6) + row["path"].ljust(8)
                  + row["outcome"].ljust(9) + "citation " + row["citation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
