"""Offline tests for stage 13: the scoring rules, the per-path table, and the written file."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.extraction import score_support
from app.extraction.step_files import load_step

score = load_step("13_score.py")

TEXTS = {"c1": "Microsoft names Amazon and Google as its main competitors in Item 1.",
         "c2": "The company sells cloud services."}


def question(question_id="q01", expected="Amazon and Google", evidence="", example=False):
    """One question row in the shape the file uses."""
    return {"id": question_id, "example": example, "question": "Which competitors?",
            "expected_answer": expected, "expected_evidence": evidence,
            "entities": ["Microsoft"], "hops": 1, "note": ""}


def answer_row(question_id="q01", path="graph", answer="Amazon and Google", cited=None):
    """One answer row in the shape stage 12 writes."""
    return {"question_id": question_id, "path": path, "question": "Which competitors?",
            "answer": answer, "cited_chunk_ids": cited if cited is not None else ["c1"],
            "evidence": [], "status": "accepted", "model": "fake", "asked_at": ""}


def test_words_drops_short_words_and_stopwords():
    assert score_support.words("The company names Amazon and Google") == ["company", "names", "amazon", "google"]


def test_numbers_ignore_commas():
    assert score_support.numbers("revenue of 1,234.5 million") == ["1234.5"]


def test_coverage_counts_what_is_present():
    assert score_support.coverage(["amazon", "google"], ["google", "amazon", "apple"]) == 1.0


def test_coverage_of_nothing_is_zero():
    assert score_support.coverage([], ["amazon"]) == 0.0


def test_a_full_answer_is_correct():
    assert score_support.outcome("Amazon and Google", "Amazon and Google both") == "correct"


def test_a_partial_answer_is_partly():
    assert score_support.outcome("Amazon Google Apple Meta", "Amazon Google") == "partly"


def test_an_unrelated_answer_is_wrong():
    assert score_support.outcome("Amazon and Google", "The company sells cloud services") == "wrong"


def test_a_missing_figure_makes_it_wrong():
    assert score_support.outcome("Revenue was 245,122 million", "Revenue was 245,000 million") == "wrong"


def test_a_placeholder_expected_answer_is_unfilled():
    assert score_support.outcome("REPLACE: write the answer", "anything") == "unfilled"


def test_an_empty_answer_is_wrong():
    assert score_support.outcome("Amazon and Google", "") == "wrong"


def test_a_cited_chunk_with_the_phrase_is_right():
    assert score_support.citation_state(["c1"], TEXTS, "Amazon and Google", "Amazon and Google") == "right"


def test_a_cited_chunk_without_the_phrase_is_wrong():
    assert score_support.citation_state(["c2"], TEXTS, "Amazon and Google", "Amazon and Google") == "wrong"


def test_no_citation_is_none():
    assert score_support.citation_state([], TEXTS, "Amazon and Google", "") == "none"


def test_without_a_phrase_the_chunk_text_is_checked():
    assert score_support.citation_state(["c1"], TEXTS, "Amazon and Google", "") == "right"


def test_score_row_carries_the_outcome_and_the_citation():
    row = score_support.score_row(answer_row(), question(), TEXTS)
    assert row["outcome"] == "correct"
    assert row["citation"] == "right"
    assert row["cited"] == ["c1"]


def test_summarise_counts_each_path():
    scored = [score_support.score_row(answer_row(path="graph"), question(), TEXTS),
              score_support.score_row(answer_row(path="vector", answer=""), question(), TEXTS)]
    summary = score.summarise(scored)
    assert summary[0]["path"] == "graph"
    assert summary[0]["correct"] == 1
    assert summary[0]["answered"] == 1
    assert summary[1]["wrong"] == 1
    assert summary[1]["answered"] == 0
    assert summary[0]["paired"] == 0


def test_paired_counts_only_questions_both_paths_answered():
    scored = [score_support.score_row(answer_row(path="graph"), question(), TEXTS),
              score_support.score_row(answer_row(path="vector", answer=""), question(), TEXTS),
              score_support.score_row(answer_row(question_id="q02", path="graph"), question("q02"), TEXTS)]
    summary = score.summarise(scored)
    assert summary[0]["paired"] == 0


def test_print_table_prints_a_row_per_path(capsys):
    scored = [score_support.score_row(answer_row(path="graph"), question(), TEXTS)]
    score.print_table(score.summarise(scored))
    out = capsys.readouterr().out
    assert "graph" in out
    assert "cite ok" in out


def test_main_writes_the_scores_file(tmp_path, monkeypatch, capsys):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps({"questions": [question()]}), encoding="utf-8")
    answers_path = tmp_path / "answers.jsonl"
    answers_path.write_text(json.dumps(answer_row()) + "\n", encoding="utf-8")
    out_path = tmp_path / "scores.json"
    monkeypatch.setattr(score.qa, "chunk_texts", lambda path=None: TEXTS)
    code = score.main(["--questions", str(questions_path), "--answers", str(answers_path),
                       "--out", str(out_path)])
    assert code == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["paths"][0]["correct"] == 1
    assert "Stage 13" in capsys.readouterr().out


def test_main_stops_when_there_are_no_answers(tmp_path):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps({"questions": [question()]}), encoding="utf-8")
    answers_path = tmp_path / "answers.jsonl"
    answers_path.write_text("", encoding="utf-8")
    assert score.main(["--questions", str(questions_path), "--answers", str(answers_path),
                       "--out", str(tmp_path / "scores.json")]) == 1
