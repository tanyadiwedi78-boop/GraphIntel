"""Build an answer by quoting the filing text that best matches the question.

No model writes the answer. Every passage below is copied from a filing, and each one
carries the citation number of the chunk it came from. That is the honest limit of a
demo that runs free with no API key: it shows retrieval and citation, not generation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import config

STOPWORDS = frozenset((
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "by", "did", "do",
    "does", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of",
    "on", "or", "say", "says", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "was", "were", "what", "when", "which", "who", "why",
    "with", "would",
))

# A passage needs this share of the question's words to be quoted on its own merit.
MIN_COVERAGE = 0.34

# A chunk far below the best one is another company's filing; it is not quoted.
MIN_RELATIVE_SCORE = 0.85


def content_words(question: str) -> List[str]:
    """The question's words, lowercased, without the ones that carry no topic."""
    found = re.findall(r"[a-z0-9]+", question.lower())
    words = []
    for word in found:
        if word in STOPWORDS:
            continue
        if len(word) < 2:
            continue
        words.append(word)
    return words


def clean_row(line: str) -> str:
    """A table row without its empty cells, so a quote stays readable."""
    cells = line.split("|")
    kept = []
    for cell in cells:
        trimmed = " ".join(cell.split())
        if trimmed:
            kept.append(trimmed)
    return " | ".join(kept)


def split_passages(text: str, is_table: bool) -> List[str]:
    """Cut one chunk into quotable pieces: table rows, or sentences."""
    pieces = []
    if is_table:
        for line in text.split("\n"):
            cleaned = clean_row(line)
            if len(cleaned) < 12:
                continue
            pieces.append(cleaned)
        return pieces
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        cleaned = " ".join(sentence.split())
        if len(cleaned) < 40:
            continue
        pieces.append(cleaned)
    return pieces


def coverage(passage: str, words: List[str]) -> float:
    """The share of the question's words that appear in this passage."""
    if not words:
        return 0.0
    lowered = passage.lower()
    found = 0
    for word in words:
        if word in lowered:
            found = found + 1
    return found / len(words)


def score_passages(matches: List[Dict[str, Any]], words: List[str]) -> List[Dict[str, Any]]:
    """Every passage from the top chunks with its coverage, best first, repeats dropped."""
    candidates = []
    seen = set()
    for match in matches[:config.ANSWER_CHUNKS]:
        chunk = match["chunk"]
        passages = split_passages(chunk["text"], bool(chunk.get("is_table")))
        for position in range(len(passages)):
            passage = passages[position]
            if passage in seen:
                continue
            seen.add(passage)
            candidates.append({
                "text": passage,
                "coverage": coverage(passage, words),
                "chunk_rank": match["rank"],
                "chunk_score": match["score"],
                "position": position,
                "label": match["label"],
            })
    candidates.sort(key=rank_key, reverse=True)
    return candidates


def rank_key(candidate: Dict[str, Any]) -> float:
    """Coverage first, then the chunk's own cosine score."""
    return candidate["coverage"] * 1000.0 + candidate["chunk_score"]


def order_key(candidate: Dict[str, Any]) -> float:
    """Keep the chosen passages in the order the filing states them."""
    return candidate["chunk_rank"] * 1000.0 + candidate["position"]


def build_answer(question: str, matches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The quoted answer with citations, or a refusal when nothing is close enough."""
    if not matches:
        return refuse("nothing was retrieved for this question")
    if matches[0]["score"] < config.MIN_SCORE:
        return refuse("the nearest passage scores below the refusal threshold")

    words = content_words(question)
    close_matches = []
    for match in matches:
        if match["score"] >= matches[0]["score"] * MIN_RELATIVE_SCORE:
            close_matches.append(match)
    candidates = score_passages(close_matches, words)
    if not candidates:
        return refuse("the nearest chunks hold no quotable passage")

    chosen = []
    used_ranks = set()
    for candidate in candidates:
        if candidate["coverage"] < MIN_COVERAGE:
            continue
        if candidate["chunk_rank"] in used_ranks:
            continue
        used_ranks.add(candidate["chunk_rank"])
        chosen.append(candidate)
        if len(chosen) >= config.MAX_ANSWER_PASSAGES:
            break

    # Nothing covers enough of the question: quote the top chunk's own opening instead.
    if not chosen:
        chosen = candidates[:config.MAX_ANSWER_PASSAGES]

    ordered = sorted(chosen, key=order_key)
    quotes = []
    for candidate in ordered:
        quotes.append({
            "text": candidate["text"],
            "citation": candidate["chunk_rank"],
            "label": candidate["label"],
            "coverage": round(candidate["coverage"], 2),
        })

    parts = []
    for quote in quotes:
        parts.append(quote["text"] + " [" + str(quote["citation"]) + "]")

    return {
        "refused": False,
        "answer": " ".join(parts),
        "quotes": quotes,
        "best_score": matches[0]["score"],
    }


def refuse(reason: str) -> Dict[str, Any]:
    """The refusal shape, with the reason kept so the page can show it."""
    return {
        "refused": True,
        "answer": "No passage in this corpus answers that question. The app refuses rather than guess.",
        "quotes": [],
        "reason": reason,
        "best_score": 0.0,
    }
