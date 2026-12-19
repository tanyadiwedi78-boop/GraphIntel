"""Step 11: answer one question from the five nearest chunks, or refuse.

The question is retrieved exactly as step 10 retrieves it, the five chunks go to the model
at temperature zero, and the model has to name the chunk ids it used. Those ids are then
checked against the five that were actually retrieved: if even one cited id is not among
them, the answer is refused and the refusal is printed as the result. An answer that names
no chunk at all is not accepted either, because nothing traces it to the passages.

Nothing is written. The refusal is a visible result with its own exit code, not a silent
fallback.

Run:  python app/extraction/11_answer_question.py --question "Which companies does Microsoft name as customers?"
      python app/extraction/11_answer_question.py --question "..." --show-chunks
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import qa_support as qa
from app.extraction.extract_answers import parse_payload

SYSTEM = (
    "You answer one question using only the passages given to you.\n"
    "Use no outside knowledge and do not guess.\n"
    "Reply with one JSON object and nothing else, in this shape:\n"
    '{"answer": "one or two plain sentences", "chunk_ids": ["the id of every passage you used"]}\n'
    "Copy each chunk id exactly as it appears in square brackets before the passage.\n"
    "Every id you name must be one of the passages given to you.\n"
    "If the passages do not answer the question, say so in answer and give an empty "
    "chunk_ids list."
)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question, where the vectors and the text are, and what to print."""
    parser = argparse.ArgumentParser(
        description="Answer one question from the five nearest chunks, or refuse.")
    parser.add_argument("--question", required=True, help="the question to answer")
    parser.add_argument("--vectors", default=str(qa.VECTORS_PATH), help="the vectors file")
    parser.add_argument("--chunks", default=str(qa.CHUNKS_PATH),
                        help="the chunks file, which holds the text")
    parser.add_argument("--settings", default=str(qa.QA_CONFIG_PATH),
                        help="the settings file")
    parser.add_argument("--top", type=int, default=0,
                        help="how many chunks to retrieve (0 means the settings file's top_k)")
    parser.add_argument("--show-chunks", action="store_true",
                        help="print the start of each retrieved chunk")
    return parser.parse_args(argv)


def passages(found: List[Tuple[float, str]], texts: Dict[str, str]) -> str:
    """The five chunks as the model sees them: the id in brackets, then the text."""
    parts: List[str] = []
    for score, chunk_id in found:
        parts.append("[" + chunk_id + "]\n" + texts[chunk_id].strip())
    return "\n\n".join(parts)


def user_message(question: str, found: List[Tuple[float, str]],
                 texts: Dict[str, str]) -> str:
    """The question and the passages, in one message."""
    return ("Question: " + question + "\n\nPassages:\n\n"
            + passages(found, texts) + "\n\nReply with the JSON object only.")


def judge(raw_text: str, found: List[Tuple[float, str]]) -> Dict[str, Any]:
    """Check the model's reply against the five chunks that were retrieved.

    Returns a verdict of "accepted", "nothing_found" or "refused", the answer text, the
    ids it cited, and one plain sentence saying why it ended that way.
    """
    retrieved = [chunk_id for score, chunk_id in found]
    payload = parse_payload(raw_text)
    if payload is None:
        return {"verdict": "refused", "answer": "", "cited": [],
                "reason": "the reply was not a JSON object, so it could not be checked "
                          "against the retrieved chunks"}
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return {"verdict": "refused", "answer": "", "cited": [],
                "reason": "the reply had no answer text, so it could not be checked "
                          "against the retrieved chunks"}
    cited = payload.get("chunk_ids")
    if not isinstance(cited, list) or not all(isinstance(item, str) for item in cited):
        return {"verdict": "refused", "answer": answer.strip(), "cited": [],
                "reason": "the reply did not name the chunk ids it used, so the answer "
                          "cannot be traced to the retrieved chunks"}
    cited_ids = [str(item).strip() for item in cited if str(item).strip()]
    if not cited_ids:
        return {"verdict": "nothing_found", "answer": answer.strip(), "cited": [],
                "reason": "the reply cited no chunk, so it is not accepted as an answer "
                          "from the retrieved chunks"}
    unknown = [chunk_id for chunk_id in cited_ids if chunk_id not in retrieved]
    if unknown:
        return {"verdict": "refused", "answer": answer.strip(), "cited": cited_ids,
                "reason": "the reply cited " + ", ".join(unknown)
                          + ", which is not one of the " + str(len(retrieved))
                          + " retrieved chunks"}
    return {"verdict": "accepted", "answer": answer.strip(), "cited": cited_ids,
            "reason": "every cited chunk id is one of the " + str(len(retrieved))
                      + " retrieved chunks"}


def print_retrieved(found: List[Tuple[float, str]], texts: Dict[str, str],
                    show_chunks: bool) -> None:
    """The five chunks, with scores, and their opening text when asked for."""
    print("  " + "retrieved".ljust(12) + "score".rjust(9) + "  chunk id")
    for position, (score, chunk_id) in enumerate(found, start=1):
        print("  " + str(position).ljust(12) + format(score, ".4f").rjust(9) + "  " + chunk_id)
    if not show_chunks:
        return
    print("")
    for score, chunk_id in found:
        opening = " ".join(texts[chunk_id].split())[:160]
        print("  [" + chunk_id + "] " + opening)
    print("")


def print_result(verdict: Dict[str, Any], model_name: str, settings: Dict[str, Any]) -> None:
    """The answer, the ids it used, and the refusal when there is one."""
    print("")
    print("  " + "model".ljust(20) + model_name)
    print("  " + "temperature".ljust(20) + str(settings["temperature"]))
    print("  " + "cited chunk ids".ljust(20)
          + (", ".join(verdict["cited"]) if verdict["cited"] else "none"))
    print("")
    if verdict["verdict"] == "accepted":
        print("ANSWER")
        print("  " + verdict["answer"])
        print("")
        print("  Checked: " + verdict["reason"] + ".")
        return
    if verdict["verdict"] == "nothing_found":
        print("NO ANSWER FROM THESE CHUNKS")
        print("  " + verdict["reason"] + ".")
        if verdict["answer"]:
            print("  What the model said, not accepted as an answer:")
            print("  " + verdict["answer"])
        print("")
        print("  The passages may not cover the question. Try a different wording, or")
        print("  embed the chunks the question needs.")
        return
    print("REFUSED")
    print("  " + verdict["reason"] + ".")
    if verdict["answer"]:
        print("  What the model said, not accepted as an answer:")
        print("  " + verdict["answer"])
    print("")
    print("  The refusal is the result. Run step 10 with the same question to see what")
    print("  was actually retrieved.")


def main(argv: List[str] = None) -> int:
    """Retrieve, ask, check the citations, and print the result or the refusal."""
    args = parse_args(argv)
    qa.load_env_file()
    settings = qa.load_settings(Path(args.settings))
    if args.top > 0:
        settings["top_k"] = args.top
    question = " ".join(str(args.question or "").split())
    if not question:
        print("Pass --question with the question to answer.")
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
    texts = qa.chunk_texts(Path(args.chunks))
    key = qa.gemini_key()
    if not key:
        print("GEMINI_API_KEY is not set in the environment or in .env, so the question")
        print("cannot be embedded. Nothing was asked.")
        return 1
    found = qa.retrieve(question, store, settings, key)
    for score, chunk_id in found:
        if not texts.get(chunk_id, "").strip():
            print("The vectors hold " + chunk_id + " but the chunks file has no text for it.")
            print("Run step 09 again against the chunks file step 01 wrote.")
            return 1
    client, model_name = qa.answer_model(settings)
    raw_text = qa.ask(client, SYSTEM, user_message(question, found, texts))
    verdict = judge(raw_text, found)
    print("")
    print("Step 11: answer the question")
    print("  " + "question".ljust(12) + question)
    print("")
    print_retrieved(found, texts, args.show_chunks)
    print_result(verdict, model_name, settings)
    if verdict["verdict"] == "accepted":
        return 0
    if verdict["verdict"] == "nothing_found":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
