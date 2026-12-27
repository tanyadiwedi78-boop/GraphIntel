"""Measure the public demo and write the numbers the README quotes.

Two sets are measured against the committed corpus:

- the twenty-question set in app/extraction/questions.json, where each row carries an
  expected evidence phrase that a correct citation must contain;
- a small off-topic set that the app is expected to refuse.

Nothing here calls a model API. The numbers are retrieval and quoting numbers, which is
what the demo does. Answer accuracy is not measured, because no model writes the answer.

Run:  python scripts/measure_public_demo.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app_public"))

import numpy as np

import config
from corpus import store
from retrieval import answer, search

QUESTIONS_PATH = REPO_ROOT / "app" / "extraction" / "questions.json"

OFF_TOPIC_QUESTIONS = (
    "What is the capital of France?",
    "Who won the football world cup in 2022?",
    "What is the best phone to buy this year?",
    "How do I bake sourdough bread at home?",
    "Which actor played the lead in that film?",
    "What is the weather in Lucknow tomorrow?",
    "How many kilometres are there in a mile?",
    "What time does the supermarket close?",
)


def normalise(text: str) -> str:
    """Lowercase and collapse whitespace, so a phrase matches across formatting."""
    return " ".join(text.lower().split())


def read_questions() -> List[Dict[str, Any]]:
    """The twenty real questions, without the two worked examples."""
    payload = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    rows = []
    for row in payload["questions"]:
        if row.get("example"):
            continue
        rows.append(row)
    return rows


def evidence_in_corpus(phrase: str) -> bool:
    """Is the expected evidence phrase anywhere in the committed chunks?"""
    wanted = normalise(phrase)
    if not wanted:
        return False
    for chunk in store.load_chunks():
        if wanted in normalise(chunk["text"]):
            return True
    return False


def phrase_in_matches(phrase: str, matches: List[Dict[str, Any]]) -> bool:
    """Does any retrieved chunk contain the expected evidence phrase?"""
    wanted = normalise(phrase)
    if not wanted:
        return False
    for match in matches:
        if wanted in normalise(match["chunk"]["text"]):
            return True
    return False


def phrase_in_quotes(phrase: str, answer: Dict[str, Any]) -> bool:
    """Does the quoted answer itself contain the expected evidence phrase?"""
    wanted = normalise(phrase)
    if not wanted:
        return False
    for quote in answer["quotes"]:
        if wanted in normalise(quote["text"]):
            return True
    return False


def percentile(values: List[float], share: float) -> float:
    """One percentile of a list, in milliseconds."""
    if not values:
        return 0.0
    return float(np.percentile(np.array(values), share))


def measure_questions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run the twenty questions through the demo and count what happened."""
    details = []
    latencies = []
    hit_top5 = 0
    hit_top1 = 0
    quoted = 0
    refused = 0
    with_evidence = 0
    present = 0
    for row in rows:
        phrase = row.get("expected_evidence", "")
        if phrase:
            with_evidence = with_evidence + 1
            if evidence_in_corpus(phrase):
                present = present + 1
        started = time.perf_counter()
        matches = search.search(row["question"])
        answer_result = answer.build_answer(row["question"], matches)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(elapsed_ms)
        top5 = phrase_in_matches(phrase, matches)
        top1 = phrase_in_matches(phrase, matches[:1])
        in_quotes = phrase_in_quotes(phrase, answer_result)
        if top5:
            hit_top5 = hit_top5 + 1
        if top1:
            hit_top1 = hit_top1 + 1
        if in_quotes:
            quoted = quoted + 1
        if answer_result["refused"]:
            refused = refused + 1
        details.append({
            "id": row["id"],
            "question": row["question"],
            "hops": row.get("hops"),
            "evidence_in_top5": top5,
            "evidence_in_top1": top1,
            "evidence_in_answer": in_quotes,
            "refused": answer_result["refused"],
            "best_score": round(matches[0]["score"], 3) if matches else 0.0,
            "top_label": matches[0]["label"] if matches else "",
            "ms": round(elapsed_ms, 1),
        })
    return {
        "questions": len(rows),
        "with_evidence_phrase": with_evidence,
        "evidence_phrase_present_in_corpus": present,
        "evidence_in_top5": hit_top5,
        "evidence_in_top1": hit_top1,
        "evidence_in_answer": quoted,
        "refused": refused,
        "latency_ms_p50": round(percentile(latencies, 50), 1),
        "latency_ms_p95": round(percentile(latencies, 95), 1),
        "details": details,
    }


def measure_off_topic(rows: List[str]) -> Dict[str, Any]:
    """Ask questions the corpus cannot answer, and count the refusals."""
    details = []
    refusals = 0
    latencies = []
    for question in rows:
        started = time.perf_counter()
        matches = search.search(question)
        answer_result = answer.build_answer(question, matches)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(elapsed_ms)
        if answer_result["refused"]:
            refusals = refusals + 1
        details.append({
            "question": question,
            "refused": answer_result["refused"],
            "best_score": round(matches[0]["score"], 3) if matches else 0.0,
            "top_label": matches[0]["label"] if matches else "",
        })
    return {
        "questions": len(rows),
        "refused": refusals,
        "latency_ms_p50": round(percentile(latencies, 50), 1),
        "latency_ms_p95": round(percentile(latencies, 95), 1),
        "details": details,
    }


def main() -> int:
    print("loading the corpus")
    summary = store.corpus_summary()
    print("  " + str(summary["filings"]) + " filings, " + str(summary["chunks"]) + " chunks")

    print("warming the model")
    search.search("What does the company report?")

    print("measuring the twenty questions")
    question_rows = measure_questions(read_questions())
    print("  evidence in top-5: " + str(question_rows["evidence_in_top5"]) + " of "
          + str(question_rows["questions"]))
    print("  evidence in the quoted answer: " + str(question_rows["evidence_in_answer"])
          + " of " + str(question_rows["questions"]))
    print("  refused: " + str(question_rows["refused"]))
    print("  latency p50 " + str(question_rows["latency_ms_p50"]) + " ms, p95 "
          + str(question_rows["latency_ms_p95"]) + " ms")

    print("measuring the off-topic set")
    off_topic_rows = measure_off_topic(OFF_TOPIC_QUESTIONS)
    print("  refused: " + str(off_topic_rows["refused"]) + " of "
          + str(off_topic_rows["questions"]))

    report = {
        "corpus": summary,
        "threshold_min_score": config.MIN_SCORE,
        "top_k": config.TOP_K,
        "questions": question_rows,
        "off_topic": off_topic_rows,
        "note": ("Retrieval and quoting numbers only. No model writes the answer, so "
                 "answer accuracy is not measured here."),
    }
    config.MEASUREMENTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("written to " + str(config.MEASUREMENTS_PATH))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
