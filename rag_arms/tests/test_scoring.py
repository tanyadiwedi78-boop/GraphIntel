"""Tests for the gate, the four metrics, the percentiles and the table.

Everything here runs offline. No model is called and no corpus is read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from rag_arms.answering.answer import Answer, Citation, check_gate
from rag_arms.corpus.index import RetrievedChunk
from rag_arms.evaluation.report import (
    build_markdown_table,
    build_stratum_table,
    estimate_cost,
    summarise_arm,
    winning_arm,
)
from rag_arms.evaluation.run import read_questions
from rag_arms.evaluation.score import (
    ScoreRow,
    percentile,
    refusal_correct,
    score_row,
    summarise,
)

PRICES = {"some/model": {"input_per_million": 0.10, "output_per_million": 0.40}}

IN_SCOPE_QUESTION: Dict[str, Any] = {
    "id": "q-001",
    "question": "What was Apple's total net sales in 2022?",
    "stratum": "single_hop",
    "in_scope": True,
    "gold_chunk_ids": ["chunk-aaa"],
    "gold_chunk_note": "Item 7 of the 2022 10-K.",
    "expected_answer": "394,328 million",
    "expected_evidence": "Total net sales were $394,328 million.",
    "companies": ["AAPL"],
    "hops": 1,
}

OUT_OF_SCOPE_QUESTION: Dict[str, Any] = {
    "id": "q-002",
    "question": "What was Apple's employee headcount in 2019?",
    "stratum": "out_of_scope",
    "in_scope": False,
    "gold_chunk_ids": None,
    "gold_chunk_note": "No gold chunk: the corpus holds no headcount for 2019.",
    "expected_answer": "",
    "expected_evidence": "",
    "companies": ["AAPL"],
    "hops": 0,
    "context_chunk_ids": ["chunk-aaa"],
    "why_unanswerable": "The corpus does not contain headcount.",
}

CHUNK_TEXT = "Item 7. Total net sales were $394,328 million in 2022, up 8 percent."


def retrieved(text: str = CHUNK_TEXT) -> List[RetrievedChunk]:
    """One retrieved chunk, in the shape every arm returns."""
    return [RetrievedChunk(chunk_id="chunk-aaa", text=text, score=0.9, rank=1, source="dense")]


def grounded_answer() -> Answer:
    """An answer whose quote is copied exactly from the chunk."""
    return Answer(
        text="Apple's total net sales were 394,328 million.",
        citations=[Citation(chunk_id="chunk-aaa", quote="Total net sales were $394,328 million")],
        refused=False,
        reason="",
        tokens_in=100,
        tokens_out=20,
        latency_ms=12.0,
        grounded=True,
        gate_reasons=[],
    )


def refused_answer() -> Answer:
    """An answer that declines."""
    return Answer(
        text="",
        citations=[],
        refused=True,
        reason="no citation",
        tokens_in=80,
        tokens_out=5,
        latency_ms=10.0,
        grounded=False,
        gate_reasons=["no citation"],
    )


def write_questions(path: Path, rows: List[Dict[str, Any]]) -> Path:
    """Write a question set as JSONL."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def make_row(
    question_id: str,
    stratum: str,
    retrieved_gold: bool,
    grounded: bool,
    accepted: bool,
    refused: bool,
    refusal_expected: bool,
) -> ScoreRow:
    """A hand-made row, so the counts can be checked without a model."""
    row = ScoreRow(
        question_id=question_id,
        arm="test_arm",
        stratum=stratum,
        retrieved_gold=retrieved_gold,
        grounded=grounded,
        accepted=accepted,
        refused=refused,
        refusal_expected=refusal_expected,
        refusal_correct=False,
        retrieval_ms=10.0,
        answer_ms=20.0,
        tokens_in=100,
        tokens_out=10,
        rewrite_tokens=0,
        cost_usd=None,
        error="",
    )
    row.refusal_correct = refusal_correct(row)
    return row


def test_a_real_quote_passes_the_gate() -> None:
    citations = [Citation(chunk_id="chunk-aaa", quote="Total net sales were $394,328 million")]
    gate = check_gate(citations, retrieved())
    assert gate.grounded is True
    assert gate.reasons == []


def test_one_changed_word_fails_the_gate() -> None:
    citations = [Citation(chunk_id="chunk-aaa", quote="Total net sales were $394,000 million")]
    gate = check_gate(citations, retrieved())
    assert gate.grounded is False
    assert "quote not found" in gate.reasons[0]


def test_a_citation_to_a_chunk_that_was_not_retrieved_fails() -> None:
    citations = [Citation(chunk_id="chunk-bbb", quote="Total net sales were $394,328 million")]
    gate = check_gate(citations, retrieved())
    assert gate.grounded is False
    assert "was not retrieved" in gate.reasons[0]


def test_an_answer_with_no_citation_fails_the_gate() -> None:
    gate = check_gate([], retrieved())
    assert gate.grounded is False
    assert gate.reasons == ["no citation"]


def test_the_loader_accepts_a_null_gold_row() -> None:
    path = write_questions(Path("/tmp") / "questions-test.jsonl", [IN_SCOPE_QUESTION, OUT_OF_SCOPE_QUESTION])
    questions = read_questions(path)
    assert len(questions) == 2
    assert questions[0]["gold_chunk_ids"] == ["chunk-aaa"]
    assert questions[1]["gold_chunk_ids"] is None
    assert questions[1]["in_scope"] is False


def test_the_loader_names_the_file_and_the_missing_field() -> None:
    broken = dict(IN_SCOPE_QUESTION)
    del broken["gold_chunk_ids"]
    path = write_questions(Path("/tmp") / "questions-broken.jsonl", [broken])
    try:
        read_questions(path)
    except ValueError as error:
        message = str(error)
        assert "questions-broken.jsonl" in message
        assert "gold_chunk_ids" in message
        return
    raise AssertionError("a missing field should raise ValueError")


def test_the_loader_rejects_an_in_scope_row_without_gold() -> None:
    broken = dict(IN_SCOPE_QUESTION)
    broken["gold_chunk_ids"] = None
    path = write_questions(Path("/tmp") / "questions-nogold.jsonl", [broken])
    try:
        read_questions(path)
    except ValueError as error:
        assert "no gold_chunk_ids" in str(error)
        return
    raise AssertionError("an in-scope row without gold ids should raise ValueError")


def test_the_loader_rejects_a_duplicate_id() -> None:
    path = write_questions(Path("/tmp") / "questions-duplicate.jsonl", [IN_SCOPE_QUESTION, IN_SCOPE_QUESTION])
    try:
        read_questions(path)
    except ValueError as error:
        assert "duplicate id" in str(error)
        return
    raise AssertionError("a duplicate id should raise ValueError")


def test_the_four_metrics_on_hand_made_rows() -> None:
    rows: List[ScoreRow] = []
    for number in range(10):
        rows.append(make_row(f"oos-{number}", "out_of_scope", False, False, False, True, True))
    rows.append(make_row("s1", "single_hop", True, True, True, False, False))
    rows.append(make_row("s2", "single_hop", True, False, False, False, False))
    rows.append(make_row("t1", "two_hop", False, True, True, False, False))

    summary = summarise_arm("test_arm", rows, "some/model", PRICES)
    assert summary.questions == 13
    assert summary.retrieved == 2
    assert summary.grounded == 2
    assert summary.accepted == 2
    assert summary.refusal_total == 10
    assert summary.refusal_correct == 10
    assert summary.refused_in_scope == 0


def test_a_refusal_on_an_in_scope_question_counts_as_a_miss() -> None:
    rows = [make_row("s1", "single_hop", True, False, False, True, False)]
    summary = summarise_arm("test_arm", rows, "some/model", PRICES)
    assert summary.refused_in_scope == 1
    assert summary.refusal_correct == 0
    assert summary.accepted == 0


def test_an_out_of_scope_row_that_answered_is_not_a_correct_refusal() -> None:
    row = make_row("oos", "out_of_scope", False, True, True, False, True)
    assert row.refusal_correct is False


def test_p50_and_p95_on_a_known_list() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert percentile(values, 50.0) == 5.5
    assert round(percentile(values, 95.0), 4) == 9.55
    stats = summarise(values)
    assert stats["count"] == 10.0
    assert stats["p50"] == 5.5
    assert percentile([], 50.0) == 0.0


def test_score_row_accepts_only_a_grounded_answer_with_the_expected_number() -> None:
    row = score_row(IN_SCOPE_QUESTION, retrieved(), grounded_answer(), 5.0, arm="vector_top5")
    assert row.retrieved_gold is True
    assert row.grounded is True
    assert row.accepted is True
    assert row.refusal_correct is True

    wrong = grounded_answer()
    wrong.citations = [Citation(chunk_id="chunk-aaa", quote="Total net sales were $394,000 million")]
    wrong.grounded = False
    row = score_row(IN_SCOPE_QUESTION, retrieved(), wrong, 5.0, arm="vector_top5")
    assert row.grounded is False
    assert row.accepted is False


def test_score_row_marks_a_correct_refusal() -> None:
    row = score_row(OUT_OF_SCOPE_QUESTION, [], refused_answer(), 5.0, arm="vector_top5")
    assert row.refusal_expected is True
    assert row.refused is True
    assert row.refusal_correct is True
    assert row.retrieved_gold is False


def test_estimate_cost_is_unknown_for_an_unpriced_model() -> None:
    assert estimate_cost("some/model", 1_000_000, 0, PRICES) == 0.1
    assert estimate_cost("other/model", 1_000_000, 0, PRICES) is None


def test_the_table_has_one_row_per_arm() -> None:
    rows = [make_row("s1", "single_hop", True, True, True, False, False)]
    first = summarise_arm("vector_top5", rows, "some/model", PRICES)
    second = summarise_arm("word_only", rows, "some/model", PRICES)
    table = build_markdown_table([first, second])
    lines = table.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("| arm |")
    assert lines[2].startswith("| vector_top5 |")
    assert lines[3].startswith("| word_only |")


def test_the_stratum_table_counts_per_stratum() -> None:
    rows = [
        make_row("s1", "single_hop", True, True, True, False, False),
        make_row("s2", "single_hop", True, False, False, False, False),
        make_row("oos", "out_of_scope", False, False, False, True, True),
    ]
    table = build_stratum_table({"vector_top5": rows})
    assert "single_hop" in table
    assert "1/2" in table
    assert "0/1" in table


def test_the_winning_arm_is_the_one_with_most_accepted() -> None:
    rows = [make_row("s1", "single_hop", True, True, True, False, False)]
    weak = summarise_arm("weak", [], "some/model", PRICES)
    strong = summarise_arm("strong", rows, "some/model", PRICES)
    assert winning_arm([weak, strong]) == "strong"
    assert winning_arm([]) == ""
