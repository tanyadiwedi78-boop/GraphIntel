"""The words a question is really about, once the filler is dropped."""

from __future__ import annotations

import re
from typing import List

STOPWORDS = frozenset((
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "by", "did", "do",
    "does", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of",
    "on", "or", "say", "says", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "was", "were", "what", "when", "which", "who", "why",
    "with", "would",
))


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
