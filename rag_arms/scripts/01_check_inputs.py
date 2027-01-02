"""Phase 1 step 1: check both read-only inputs and print their numbers.

Run from the repository root:
    python rag_arms/scripts/01_check_inputs.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_arms.config import Settings, load_config
from rag_arms.corpus.index import Chunk, file_fingerprint, read_chunks, split_into_windows
from rag_arms.evaluation.run import read_questions


def print_chunk_stats(chunks: List[Chunk], settings: Settings) -> int:
    """How many chunks, how many windows they become, and how big the biggest chunk is."""
    windows = 0
    longest = 0
    for chunk in chunks:
        pieces = split_into_windows(chunk, settings.window_tokens, settings.overlap_tokens)
        windows += len(pieces)
        words = len(chunk.text.split())
        if words > longest:
            longest = words
    print(f"  chunks                {len(chunks)}")
    print(f"  windows               {windows}")
    print(f"  window size           {settings.window_tokens} words, overlap {settings.overlap_tokens}")
    print(f"  longest chunk         {longest} words")
    return windows


def print_question_stats(questions: List[Dict[str, Any]]) -> int:
    """How many questions, how many out of scope, and the stratum counts."""
    out_of_scope = 0
    counts: Dict[str, int] = {}
    for question in questions:
        stratum = str(question.get("stratum") or "")
        counts[stratum] = counts.get(stratum, 0) + 1
        if not question.get("in_scope"):
            out_of_scope += 1
    print(f"  questions             {len(questions)}")
    print(f"  out of scope          {out_of_scope}")
    for stratum in sorted(counts):
        print(f"    {stratum:<18} {counts[stratum]}")
    return out_of_scope


def print_fingerprint(path: Path, label: str) -> None:
    """The sha256, bytes and rows of one input, so a run can be compared with another."""
    fingerprint = file_fingerprint(path)
    print(f"  {label:<20} {fingerprint['rows']} rows, {fingerprint['bytes']} bytes, sha256 {fingerprint['sha256'][:16]}")


def main() -> int:
    """Check both inputs and print the numbers. Writes nothing."""
    settings = load_config()
    print("rag_arms inputs")
    print(f"  config                {settings.config_path}")
    print(f"  corpus                {settings.corpus_path}")
    print(f"  questions             {settings.questions_path}")

    chunks = read_chunks(settings.corpus_path)
    print("")
    print("corpus")
    print_chunk_stats(chunks, settings)

    questions = read_questions(settings.questions_path)
    print("")
    print("questions")
    print_question_stats(questions)

    print("")
    print("fingerprints")
    print_fingerprint(settings.corpus_path, "corpus")
    print_fingerprint(settings.questions_path, "questions")

    print("")
    print(f"inputs ok: {len(chunks)} chunks, {len(questions)} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
