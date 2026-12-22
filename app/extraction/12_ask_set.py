"""Stage 12: ask every ready question through both answer paths and save every answer.

The question set is app/extraction/questions.json. Rows marked example, and rows whose
question still holds a REPLACE placeholder, are skipped, so a run never spends a model
call on a placeholder. One row is written per question per path, with the answer, the
chunk ids it cited and the opening of each cited chunk.

A small tier cannot ask twenty questions in one pass. --batch 5 asks five questions and
keeps the answers already in the file, so the next pass carries on where this one stopped.
--resume asks everything still missing. A path that never built is path_unavailable; a
call that failed is path_error, with its reason in the error field.

Run:  python app/extraction/12_ask_set.py
      python app/extraction/12_ask_set.py --batch 5
      python app/extraction/12_ask_set.py --resume --only vector --show
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.ask_paths import graph_answerer, vector_answerer

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
ANSWERS_PATH = DATA_DIR / "answers.jsonl"
PATHS = ("graph", "vector")
PLACEHOLDER = "REPLACE"
ERROR_STATUSES = ("path_error", "path_unavailable")
ERROR_CHARS = 200


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question file, where the answers go, and how much to ask this pass."""
    parser = argparse.ArgumentParser(description="Ask the question set through both paths.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--out", default=str(ANSWERS_PATH), help="the answers file to write")
    parser.add_argument("--limit", type=int, default=0, help="ask only the first N questions")
    parser.add_argument("--batch", type=int, default=0,
                        help="ask at most N questions this pass, keeping the answers already saved")
    parser.add_argument("--resume", action="store_true",
                        help="keep the answers already saved and ask only what is missing")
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


def load_rows(path: Path) -> List[Dict[str, Any]]:
    """The answers already saved, so a resumed pass keeps them."""
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def answered_pairs(rows: List[Dict[str, Any]], chosen: List[str]) -> Set[tuple]:
    """The question and path pairs that hold a real answer, so they are not asked again."""
    pairs: Set[tuple] = set()
    for row in rows:
        if str(row.get("path") or "") not in chosen:
            continue
        if str(row.get("status") or "") in ERROR_STATUSES:
            continue
        pairs.add((str(row.get("question_id") or ""), str(row.get("path") or "")))
    return pairs


def pending_work(rows: List[Dict[str, Any]], answered: Set[tuple],
                 chosen: List[str]) -> List[tuple]:
    """The question and path pairs still to ask, in file order."""
    work: List[tuple] = []
    for row in rows:
        question_id = str(row.get("id") or "")
        for name in chosen:
            if (question_id, name) not in answered:
                work.append((row, name))
    return work


def take_batch(work: List[tuple], batch: int) -> List[tuple]:
    """The first N questions' worth of work, so a question is never split across two passes."""
    if batch <= 0:
        return work
    chosen: List[str] = []
    for row, _ in work:
        question_id = str(row.get("id") or "")
        if question_id not in chosen and len(chosen) < batch:
            chosen.append(question_id)
    return [(row, name) for row, name in work if str(row.get("id") or "") in chosen]


def ask_work(work: List[tuple], answerers: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per pair that still needs asking."""
    return [answer_row(row, name, answerers) for row, name in work]


def order_rows(rows: List[Dict[str, Any]], question_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The answers in question order, then path order, so the file reads like the set."""
    position = {str(row.get("id") or ""): index for index, row in enumerate(question_rows)}
    path_order = {name: index for index, name in enumerate(PATHS)}
    return sorted(rows, key=lambda row: (position.get(str(row.get("question_id") or ""), 9999),
                                         path_order.get(str(row.get("path") or ""), 99)))


def answer_row(question_row: Dict[str, Any], path_name: str,
               answerers: Dict[str, Any]) -> Dict[str, Any]:
    """One question through one path, as one row for the answers file."""
    question = str(question_row.get("question") or "").strip()
    row = {"question_id": str(question_row.get("id") or ""), "path": path_name,
           "question": question, "answer": "", "cited_chunk_ids": [], "evidence": [],
           "status": "", "error": "", "model": "",
           "asked_at": datetime.now(timezone.utc).isoformat()}
    answerer = answerers.get(path_name)
    if not callable(answerer):
        row["status"] = "path_unavailable"
        row["error"] = str(answerer or "this path was not built for this run")
        return row
    try:
        result = answerer(question)
    except SystemExit as error:
        row["status"] = "path_error"
        row["error"] = " ".join(str(error).split())[:ERROR_CHARS]
        return row
    row["answer"] = str(result.get("answer") or "")
    row["cited_chunk_ids"] = list(result.get("cited") or [])
    row["evidence"] = list(result.get("evidence") or [])
    row["status"] = str(result.get("status") or "")
    row["model"] = str(result.get("model") or "")
    return row


def run_set(rows: List[Dict[str, Any]], answerers: Dict[str, Any],
            limit: int = 0, only: str = "") -> List[Dict[str, Any]]:
    """Ask every question it is given, path by path, in file order."""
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
    """One line per answer, the reason on a failed call, and the whole answer when asked for."""
    for row in rows:
        print("  " + str(row["question_id"]).ljust(6) + str(row["path"]).ljust(8)
              + str(row["status"]).ljust(18) + str(len(row["cited_chunk_ids"])) + " cited")
        if row["status"] in ERROR_STATUSES and row.get("error"):
            print("      " + str(row["error"]))
        if not show:
            continue
        text = " ".join(str(row["answer"]).split())
        print("      " + (text[:300] if text else "(no answer)"))


def main(argv: List[str] = None) -> int:
    """Load the set, ask what is still missing, write the answers, and print what happened."""
    args = parse_args(argv)
    document = read_questions(Path(args.questions))
    rows, skipped = ready_questions(document)
    if not rows:
        print("No ready questions in " + str(Path(args.questions)) + ": " + str(skipped)
              + " rows are examples or still hold a REPLACE placeholder.")
        print("Write the questions first, then run this again.")
        return 1
    chosen = [name for name in PATHS if not args.only or name == args.only]
    out_path = Path(args.out)
    saved = load_rows(out_path) if (args.resume or args.batch > 0) else []
    # A failed row on a path this pass asks is dropped, so the new attempt replaces it.
    kept = [row for row in saved
            if str(row.get("path") or "") not in chosen
            or str(row.get("status") or "") not in ERROR_STATUSES]
    answered = answered_pairs(kept, chosen)
    in_scope = rows[:args.limit] if args.limit > 0 else rows
    work = take_batch(pending_work(in_scope, answered, chosen), args.batch)
    asked = []
    for row, _ in work:
        if str(row.get("id") or "") not in asked:
            asked.append(str(row.get("id") or ""))
    print("")
    print("Stage 12: ask the question set")
    print("  questions in the set".ljust(26) + str(len(rows)))
    print("  rows skipped".ljust(26) + str(skipped))
    if kept:
        print("  answers already saved".ljust(26) + str(len(kept)) + " rows in " + str(out_path))
    if not work:
        print("  nothing left to ask: every question has an answer on every chosen path.")
        print("  Delete the answers file to ask everything again.")
        return 0
    answerers: Dict[str, Any] = {}
    for name in chosen:
        try:
            answerers[name] = graph_answerer() if name == "graph" else vector_answerer()
        except SystemExit as error:
            answerers[name] = " ".join(str(error).split())[:ERROR_CHARS]
            print("  " + name + " path unavailable: " + answerers[name])
    written = ask_work(work, answerers)
    write_rows(out_path, order_rows(kept + written, rows))
    still = pending_work(rows, answered_pairs(kept + written, chosen), chosen)
    print("  questions asked this pass".ljust(26) + str(len(asked)))
    print("  answers written".ljust(26) + str(len(written)) + " to " + str(out_path))
    print("  failed calls".ljust(26) + str(len([row for row in written
                                               if row["status"] in ERROR_STATUSES])))
    print("  still to ask".ljust(26) + str(len(still)))
    print("")
    print_rows(written, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
