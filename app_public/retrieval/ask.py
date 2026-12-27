"""Answer one question end to end: search, quote, and time both parts."""

from __future__ import annotations

import time
from typing import Any, Dict

from retrieval import answer, search


def answer_question(question: str) -> Dict[str, Any]:
    """The matches, the quoted answer, and how long each part took."""
    started = time.perf_counter()
    matches = search.search(question)
    search_ms = (time.perf_counter() - started) * 1000.0
    quoted = answer.build_answer(question, matches)
    total_ms = (time.perf_counter() - started) * 1000.0
    return {"matches": matches, "answer": quoted, "search_ms": search_ms,
            "total_ms": total_ms}
