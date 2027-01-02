"""The four metrics, one row per question, and the percentiles.

One row is one question in one arm. Nothing here calls a model, reads a file or prints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from rag_arms.answering.answer import Answer, normalise
from rag_arms.corpus.index import RetrievedChunk


@dataclass
class ScoreRow:
    """One question answered by one arm."""

    question_id: str
    arm: str
    stratum: str
    retrieved_gold: bool
    grounded: bool
    accepted: bool
    refused: bool
    refusal_expected: bool
    refusal_correct: bool
    retrieval_ms: float
    answer_ms: float
    tokens_in: int
    tokens_out: int
    rewrite_tokens: int
    cost_usd: Optional[float]
    error: str


@dataclass
class ArmSummary:
    """One row of the table."""

    arm: str
    questions: int
    retrieved: int
    grounded: int
    accepted: int
    refusal_correct: int
    refusal_total: int
    refused_in_scope: int
    retrieval_p50: float
    retrieval_p95: float
    answer_p50: float
    answer_p95: float
    tokens_in: int
    tokens_out: int
    rewrite_tokens: int
    cost_usd: Optional[float]
    errors: int


def gold_ids(question: Dict[str, Any]) -> List[str]:
    """The gold chunk ids of a question; an out-of-scope row has none and says so."""
    value = question.get("gold_chunk_ids")
    if value is None:
        return []
    ids: List[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            ids.append(text)
    return ids


def retrieved_gold(question: Dict[str, Any], chunks: Sequence[RetrievedChunk]) -> bool:
    """At least one gold chunk is in the retrieved list. Measures search, not answering."""
    wanted = gold_ids(question)
    if not wanted:
        return False
    retrieved: Dict[str, bool] = {}
    for chunk in chunks:
        retrieved[chunk.chunk_id] = True
    for chunk_id in wanted:
        if chunk_id in retrieved:
            return True
    return False


def is_grounded(answer: Answer) -> bool:
    """The gate passed: every quote is verbatim in a chunk that was actually retrieved."""
    return bool(answer.grounded)


def is_correct(question: Dict[str, Any], answer: Answer) -> bool:
    """Accepted: grounded, not a refusal, and the expected answer appears in the answer or its quotes."""
    if answer.refused:
        return False
    if not answer.grounded:
        return False
    expected = normalise(str(question.get("expected_answer") or ""))
    if not expected:
        # No answer string to check, so a grounded answer is the most this row can claim.
        return True
    if expected in normalise(answer.text):
        return True
    for citation in answer.citations:
        if expected in normalise(citation.quote):
            return True
    return False


def refusal_expected(question: Dict[str, Any]) -> bool:
    """The ten out-of-scope questions are the ones a correct system refuses."""
    return not bool(question.get("in_scope"))


def refusal_correct(row: ScoreRow) -> bool:
    """Refused when it should, or answered when it should."""
    return row.refused == row.refusal_expected


def score_row(
    question: Dict[str, Any],
    chunks: Sequence[RetrievedChunk],
    answer: Answer,
    retrieval_ms: float,
    arm: str = "",
    rewrite_tokens: int = 0,
) -> ScoreRow:
    """Turn one finished question into one row."""
    row = ScoreRow(
        question_id=str(question.get("id") or ""),
        arm=arm,
        stratum=str(question.get("stratum") or ""),
        retrieved_gold=retrieved_gold(question, chunks),
        grounded=is_grounded(answer),
        accepted=is_correct(question, answer),
        refused=bool(answer.refused),
        refusal_expected=refusal_expected(question),
        refusal_correct=False,
        retrieval_ms=float(retrieval_ms),
        answer_ms=float(answer.latency_ms),
        tokens_in=int(answer.tokens_in),
        tokens_out=int(answer.tokens_out),
        rewrite_tokens=int(rewrite_tokens),
        cost_usd=None,
        error=str(answer.reason if answer.refused and not answer.grounded and answer.gate_reasons else ""),
    )
    row.refusal_correct = refusal_correct(row)
    return row


def percentile(values: Sequence[float], p: float) -> float:
    """The p-th percentile of a list, linearly interpolated. Empty list gives 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * (p / 100.0)
    lower = int(position)
    upper = lower + 1
    if upper >= len(ordered):
        return float(ordered[-1])
    fraction = position - lower
    return float(ordered[lower]) + (float(ordered[upper]) - float(ordered[lower])) * fraction


def summarise(values: Sequence[float]) -> Dict[str, float]:
    """p50, p95, mean and count for one list of numbers."""
    if not values:
        return {"count": 0.0, "p50": 0.0, "p95": 0.0, "mean": 0.0}
    total = 0.0
    for value in values:
        total += float(value)
    return {
        "count": float(len(values)),
        "p50": percentile(values, 50.0),
        "p95": percentile(values, 95.0),
        "mean": total / len(values),
    }
