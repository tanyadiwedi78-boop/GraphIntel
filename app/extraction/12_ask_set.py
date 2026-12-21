"""Stage 12: ask every ready question through both answer paths and save every answer.

The question set is app/extraction/questions.json. Rows marked example, and rows whose
question still holds a REPLACE placeholder, are skipped, so a run never spends a model
call on a placeholder. One row is written per question per path, with the answer, the
chunk ids it cited and the opening of each cited chunk.

Run:  python app/extraction/12_ask_set.py
      python app/extraction/12_ask_set.py --limit 5 --only vector --show
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.ask_paths import graph_answerer, vector_answerer

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
ANSWERS_PATH = DATA_DIR / "answers.jsonl"
PATHS = ("graph", "vector")
PLACEHOLDER = "REPLACE"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question file, where the answers go, and how much to ask."""
    parser = argparse.ArgumentParser(description="Ask the question set through both paths.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--out", default=str(ANSWERS_PATH), help="the answers file to write")
    parser.add_argument("--limit", type=int, default=0, help="ask only the first N questions")
    parser.add_argument("--only", default="", choices=["", "graph", "vector"],
                        help="ask one path only (default: both)")
    parser.add_argument("--show", action="store_true", help="print every answer as it is asked")
    return parser.parse_args(argv)


def read_questions(path: Path) -> Dict[str, Any]:
    """The question document, or a plain stop when it cannot be read."""
    if not path.is_file():
        raise SystemExit("No question file at " + str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit("The question file is not valid JSON: " + str(error)) from None


def ready_questions(document: Dict[str, Any]) -> tuple:
    """The rows that are ready to ask, and how many were skipped."""
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for row in document.get("questions") or []:
        question = str(row.get("question") or "").strip()
        if row.get("example") or not question or question.upper().startswith(PLACEHOLDER):
            skipped += 1
            continue
        rows.append(row)
    return rows, skipped


def answer_row(question_row: Dict[str, Any], path_name: str, answerers: Dict[str, Any]) -> Dict[str, Any]:
    """One question through one path, as one row for the answers file."""
    question = str(question_row.get("question") or "").strip()
    row = {"question_id": str(question_row.get("id") or ""), "path": path_name,
           "question": question, "answer": "", "cited_chunk_ids": [], "evidence": [],
           "status": "", "model": "", "asked_at": datetime.now(timezone.utc).isoformat()}
    answerer = answerers.get(path_name)
    if answerer is None:
        row["status"] = "path_unavailable"
        return row
    try:
        result = answerer(question)
    except SystemExit as error:
        row["status"] = "path_unavailable"
        row["answer"] = str(error)
        return row
    row["answer"] = str(result.get("answer") or "")
    row["cited_chunk_ids"] = list(result.get("cited") or [])
    row["evidence"] = list(result.get("evidence") or [])
    row["status"] = str(result.get("status") or "")
    row["model"] = str(result.get("model") or "")
    return row


def run_set(rows: List[Dict[str, Any]], answerers: Dict[str, Any],
            limit: int = 0, only: str = "") -> List[Dict[str, Any]]:
    """Ask every ready question, path by path, in file order."""
    chosen = [name for name in PATHS if not only or name == only]
    written: List[Dict[str, Any]] = []
    for question_row in rows[:limit] if limit > 0 else rows:
        for path_name in chosen:
            written.append(answer_row(question_row, path_name, answerers))
    return written


def write_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write one JSON object per line, replacing the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_rows(rows: List[Dict[str, Any]], show: bool) -> None:
    """One line per answer, and the whole answer when asked for."""
    for row in rows:
        print("  " + str(row["question_id"]).ljust(6) + str(row["path"]).ljust(8)
              + str(row["status"]).ljust(18) + str(len(row["cited_chunk_ids"])) + " cited")
        if not show:
            continue
        text = " ".join(str(row["answer"]).split())
        print("      " + (text[:300] if text else "(no answer)"))


def main(argv: List[str] = None) -> int:
    """Load the set, ask it, write the answers, and print what happened."""
    args = parse_args(argv)
    document = read_questions(Path(args.questions))
    rows, skipped = ready_questions(document)
    if not rows:
        print("No ready questions in " + str(Path(args.questions)) + ": " + str(skipped)
              + " rows are examples or still hold a REPLACE placeholder.")
        print("Write the questions first, then run this again.")
        return 1
    answerers: Dict[str, Any] = {}
    for name in PATHS:
        if args.only and name != args.only:
            continue
        answerers[name] = graph_answerer() if name == "graph" else vector_answerer()
    written = run_set(rows, answerers, args.limit, args.only)
    write_rows(Path(args.out), written)
    print("")
    print("Stage 12: ask the question set")
    print("  questions asked".ljust(24) + str(len(rows[:args.limit] if args.limit > 0 else rows)))
    print("  rows skipped".ljust(24) + str(skipped))
    print("  answers written".ljust(24) + str(len(written)) + " to " + str(Path(args.out)))
    print("")
    print_rows(written, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
