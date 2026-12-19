"""Step 10: find the chunks nearest a question, by plain cosine similarity.

The question is embedded with the same model that embedded the chunks, and the vectors
already on disk are compared with it one by one. No database and no search library: the
whole index is one file and the arithmetic is a dot product, which for a few dozen chunks
is faster than starting anything bigger.

It prints the top chunks with their scores and writes nothing.

Run:  python app/extraction/10_retrieve_chunks.py --question "Which companies does Microsoft name as customers?"
      python app/extraction/10_retrieve_chunks.py --question "..." --top 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import qa_support as qa


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question, where the vectors are, and how many chunks to return."""
    parser = argparse.ArgumentParser(description="Retrieve the nearest chunks to a question.")
    parser.add_argument("--question", required=True, help="the question to retrieve for")
    parser.add_argument("--vectors", default=str(qa.VECTORS_PATH), help="the vectors file")
    parser.add_argument("--settings", default=str(qa.QA_CONFIG_PATH),
                        help="the settings file")
    parser.add_argument("--top", type=int, default=0,
                        help="how many chunks to return (0 means the settings file's top_k)")
    return parser.parse_args(argv)


def hits(question: str, store: Dict[str, Any], settings: Dict[str, Any],
         key: str) -> List[Tuple[float, str]]:
    """The nearest chunks for the question, best first."""
    return qa.retrieve(question, store, settings, key)


def print_hits(question: str, found: List[Tuple[float, str]], compared: int,
               settings: Dict[str, Any]) -> None:
    """The question, how much was searched, and the hits with their scores."""
    print("")
    print("Step 10: retrieve the nearest chunks")
    print("  " + "question".ljust(20) + question)
    print("  " + "model".ljust(20) + str(settings["embedding_model"]))
    print("  " + "vectors compared".ljust(20) + str(compared))
    print("")
    if not found:
        print("  No vector was compared, so there is nothing to answer from.")
        print("  Run python app/extraction/09_embed_chunks.py first.")
        return
    print("  " + "rank".ljust(6) + "score".rjust(9) + "  chunk id")
    for position, (score, key) in enumerate(found, start=1):
        print("  " + str(position).ljust(6) + format(score, ".4f").rjust(9) + "  " + key)
    print("")
    print("  Scores are cosine similarity: 1.0 means the same direction, 0.0 unrelated.")
    print("  Nothing was written; step 11 takes these chunks and answers the question.")


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    qa.load_env_file()
    settings = qa.load_settings(Path(args.settings))
    if args.top > 0:
        settings["top_k"] = args.top
    question = " ".join(str(args.question or "").split())
    if not question:
        print("Pass --question with the question to retrieve for.")
        return 1
    store = qa.load_vectors(Path(args.vectors))
    if not store["vectors"]:
        print("No vectors at " + qa.shown_path(Path(args.vectors)) + ".")
        print("Run python app/extraction/09_embed_chunks.py first.")
        return 1
    if store["model"] and store["model"] != str(settings["embedding_model"]):
        print("The vectors were made with " + store["model"] + " but the settings name "
              + str(settings["embedding_model"]) + ".")
        print("Two models cannot be compared, so this stops here. Run step 09 again.")
        return 1
    key = qa.gemini_key()
    if not key:
        print("GEMINI_API_KEY is not set in the environment or in .env, so the question")
        print("cannot be embedded. Nothing was searched.")
        return 1
    found = hits(question, store, settings, key)
    print_hits(question, found, len(store["vectors"]), settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
