"""Check the question set against the chunks before stage 12 spends a model call on it.

Read-only. No model, no writes. A row whose expected_evidence phrase is in no chunk is
flagged, because the scorer would count its citation as wrong and the row would score
zero for a reason that has nothing to do with the system.

Run:  python app/extraction/check_questions.py
      python app/extraction/check_questions.py --questions app/extraction/questions.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
CHUNKS_PATH = REPO_ROOT / "data" / "extraction_phase" / "chunks.jsonl"
PLACEHOLDER = "REPLACE"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question file and the chunks file, both read only."""
    parser = argparse.ArgumentParser(description="Check the question set against the chunks.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--chunks", default=str(CHUNKS_PATH), help="the chunks file")
    return parser.parse_args(argv)


def read_questions(path: Path) -> Dict[str, Any]:
    """The question document, or a plain stop when it cannot be read."""
    if not path.is_file():
        raise SystemExit("No question file at " + str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit("The question file is not valid JSON: " + str(error)) from None


def read_chunks(path: Path) -> List[Dict[str, str]]:
    """Every chunk as an id and its text in one compared form."""
    if not path.is_file():
        raise SystemExit("No chunks file at " + str(path)
                         + ". Run step 01 first, on the corpus the questions are about.")
    chunks: List[Dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        chunks.append({"chunk_id": str(row.get("chunk_id") or ""),
                       "text": " ".join(str(row.get("text") or "").split()).casefold()})
    return chunks


def find_phrase(phrase: str, chunks: List[Dict[str, str]]) -> str:
    """The first chunk id that holds the phrase, or nothing."""
    wanted = " ".join(str(phrase or "").split()).casefold()
    if not wanted:
        return ""
    for chunk in chunks:
        if wanted in " ".join(str(chunk["text"]).split()).casefold():
            return chunk["chunk_id"]
    return ""


def check_row(row: Dict[str, Any], chunks: List[Dict[str, str]]) -> Dict[str, str]:
    """One question row, as the check sees it."""
    question = str(row.get("question") or "").strip()
    expected = str(row.get("expected_answer") or "").strip()
    evidence = str(row.get("expected_evidence") or "").strip()
    result = {"id": str(row.get("id") or ""), "hops": str(row.get("hops") or ""),
              "evidence": evidence, "chunk_id": "", "state": "ok"}
    if not question or question.upper().startswith(PLACEHOLDER):
        result["state"] = "unfilled question"
        return result
    if not expected or expected.upper().startswith(PLACEHOLDER):
        result["state"] = "unfilled answer"
        return result
    if not evidence:
        result["state"] = "no evidence phrase"
        return result
    found = find_phrase(evidence, chunks)
    if found:
        result["chunk_id"] = found
        return result
    result["state"] = "NOT FOUND"
    return result


def check_rows(document: Dict[str, Any], chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Every real row checked, examples left out."""
    rows: List[Dict[str, str]] = []
    for row in document.get("questions") or []:
        if row.get("example"):
            continue
        rows.append(check_row(row, chunks))
    return rows


def print_report(rows: List[Dict[str, str]]) -> None:
    """One line per row, then the counts."""
    print("  " + "id".ljust(6) + "hops".ljust(6) + "state".ljust(18) + "evidence")
    for row in rows:
        line = "  " + row["id"].ljust(6) + row["hops"].ljust(6) + row["state"].ljust(18)
        line += (row["evidence"][:60] if row["evidence"] else "-")
        if row["chunk_id"]:
            line += "  [" + row["chunk_id"] + "]"
        print(line)
    flagged = [row for row in rows if row["state"] in ("NOT FOUND", "unfilled question",
                                                       "unfilled answer")]
    print("")
    print("  rows checked".ljust(24) + str(len(rows)))
    print("  evidence found".ljust(24) + str(len([row for row in rows if row["chunk_id"]])))
    print("  no evidence phrase".ljust(24) + str(len([row for row in rows
                                                     if row["state"] == "no evidence phrase"])))
    print("  to replace".ljust(24) + str(len(flagged)))


def main(argv: List[str] = None) -> int:
    """Check the set and say whether it is ready for stage 12."""
    args = parse_args(argv)
    document = read_questions(Path(args.questions))
    chunks = read_chunks(Path(args.chunks))
    rows = check_rows(document, chunks)
    print("")
    print("Check the question set against " + str(Path(args.chunks)))
    print_report(rows)
    flagged = [row for row in rows if row["state"] in ("NOT FOUND", "unfilled question",
                                                       "unfilled answer")]
    if flagged:
        print("")
        print("Replace these rows before the question run: "
              + ", ".join(row["id"] for row in flagged))
        return 1
    print("")
    print("Every row is ready. Run stage 12.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
