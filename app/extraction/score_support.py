"""The scoring rules stage 13 uses: how much of an expected answer an answer carries.

Deterministic and offline. No model is called, so the same answers always score the same
way, which is the point: a number that moves has to be caused by the system, not by a
judge model's mood.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

CORRECT_COVERAGE = 0.8
PARTLY_COVERAGE = 0.4
EVIDENCE_COVERAGE = 0.8
WORD_PATTERN = re.compile(r"[a-z0-9]+")
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
STOPWORDS = {"the", "and", "for", "with", "that", "this", "are", "was", "were", "its",
             "from", "has", "have", "had", "not", "but", "all", "any", "can", "per",
             "into", "than", "then", "they", "their", "which", "what", "does", "did",
             "one", "two", "each", "also", "more", "most", "about", "says", "said"}


def words(text: str) -> List[str]:
    """The significant words of a text, lowercased, without stopwords."""
    found: List[str] = []
    for token in WORD_PATTERN.findall(str(text or "").casefold()):
        if len(token) < 3 or token in STOPWORDS:
            continue
        found.append(token)
    return found


def numbers(text: str) -> List[str]:
    """Every figure in a text, commas removed so 1,234 and 1234 compare equal."""
    found: List[str] = []
    for token in NUMBER_PATTERN.findall(str(text or "")):
        found.append(token.replace(",", ""))
    return found


def coverage(expected: List[str], answer: List[str]) -> float:
    """How much of the expected list appears in the answer, from 0 to 1."""
    if not expected:
        return 0.0
    seen = set(answer)
    matched = 0
    for word in expected:
        if word in seen:
            matched += 1
    return matched / len(expected)


def outcome(expected_answer: str, answer: str) -> str:
    """Correct, partly, wrong, or unfilled when the expected answer is still a placeholder."""
    expected_text = str(expected_answer or "").strip()
    if not expected_text or expected_text.upper().startswith("REPLACE"):
        return "unfilled"
    answer_text = str(answer or "").strip()
    if not answer_text:
        return "wrong"
    answer_numbers = numbers(answer_text)
    for figure in numbers(expected_text):
        if figure not in answer_numbers:
            return "wrong"
    share = coverage(words(expected_text), words(answer_text))
    if share >= CORRECT_COVERAGE:
        return "correct"
    if share >= PARTLY_COVERAGE:
        return "partly"
    return "wrong"


def citation_state(cited_ids: List[str], texts: Dict[str, str],
                   expected_answer: str, evidence_phrase: str) -> str:
    """Right when a cited chunk holds the expected evidence, none when nothing was cited."""
    if not cited_ids:
        return "none"
    phrase = " ".join(str(evidence_phrase or "").split()).casefold()
    expected_words = words(expected_answer)
    for chunk_id in cited_ids:
        chunk_text = str(texts.get(chunk_id, ""))
        if phrase and phrase in " ".join(chunk_text.split()).casefold():
            return "right"
        if not phrase and coverage(expected_words, words(chunk_text)) >= EVIDENCE_COVERAGE:
            return "right"
    return "wrong"


def score_row(row: Dict[str, Any], question: Dict[str, Any], texts: Dict[str, str]) -> Dict[str, Any]:
    """One answer scored against its expected answer."""
    expected = str(question.get("expected_answer") or "")
    cited = list(row.get("cited_chunk_ids") or [])
    answer_text = str(row.get("answer") or "")
    return {"question_id": str(row.get("question_id") or ""),
            "path": str(row.get("path") or ""),
            "status": str(row.get("status") or ""),
            "answered": bool(answer_text.strip()),
            "outcome": outcome(expected, answer_text),
            "citation": citation_state(cited, texts, expected, str(question.get("expected_evidence") or "")),
            "cited": cited}
