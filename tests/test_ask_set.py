"""Offline tests for stage 12: the set is filtered, both paths are asked, one row per answer."""
from __future__ import annotations

import json
from pathlib import Path

from app.extraction.step_files import load_step

ask_set = load_step("12_ask_set.py")


def document(rows):
    """A question document with the rows a test needs."""
    return {"purpose": "test", "fields": {}, "questions": rows}


def slot(question_id, question, example=False):
    """One question row in the shape the file uses."""
    return {"id": question_id, "example": example, "question": question,
            "expected_answer": "REPLACE", "expected_evidence": "", "entities": [], "hops": 0, "note": ""}


def fake_answerer(text):
    """An answerer that answers with a fixed text and one citation."""

    def answer(question):
        return {"answer": text + " for " + question, "cited": ["c1"],
                "status": "accepted", "model": "fake", "evidence": [{"chunk_id": "c1", "opening": "..."}]}

    return answer


def test_ready_questions_skips_examples_and_placeholders():
    rows, skipped = ask_set.ready_questions(document([
        slot("example-1", "Which competitors?", example=True),
        slot("q01", "REPLACE: write question 1 here."),
        slot("q02", "Which companies does Microsoft name as customers?"),
    ]))
    assert [row["id"] for row in rows] == ["q02"]
    assert skipped == 2


def test_ready_questions_skips_an_empty_question():
    rows, skipped = ask_set.ready_questions(document([slot("q01", "   ")]))
    assert rows == []
    assert skipped == 1


def test_run_set_asks_both_paths_for_every_question():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?"), slot("q02", "Two?")]))
    written = ask_set.run_set(rows, {"graph": fake_answerer("graph"), "vector": fake_answerer("vector")})
    assert len(written) == 4
    assert [row["path"] for row in written] == ["graph", "vector", "graph", "vector"]


def test_run_set_records_the_answer_and_the_citations():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": fake_answerer("graph"), "vector": fake_answerer("vector")})
    assert written[0]["answer"].startswith("graph for")
    assert written[0]["cited_chunk_ids"] == ["c1"]
    assert written[0]["status"] == "accepted"


def test_only_one_path_when_asked():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"vector": fake_answerer("vector")}, only="vector")
    assert len(written) == 1
    assert written[0]["path"] == "vector"


def test_limit_caps_the_questions():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?"), slot("q02", "Two?")]))
    written = ask_set.run_set(rows, {"graph": fake_answerer("graph"), "vector": fake_answerer("vector")}, limit=1)
    assert len(written) == 2


def test_a_missing_path_is_recorded_rather_than_raised():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"vector": fake_answerer("vector")})
    assert written[0]["status"] == "path_unavailable"


def test_a_path_that_stops_is_recorded():
    def stopping(question):
        raise SystemExit("the graph is missing")

    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": stopping})
    assert written[0]["status"] == "path_unavailable"
    assert "graph is missing" in written[0]["answer"]


def test_write_rows_writes_one_json_object_per_line(tmp_path):
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": fake_answerer("graph"), "vector": fake_answerer("vector")})
    path = tmp_path / "answers.jsonl"
    ask_set.write_rows(path, written)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["path"] == "graph"


def test_main_refuses_a_set_with_no_ready_questions(tmp_path, capsys):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(document([slot("q01", "REPLACE: write question 1 here.")])), encoding="utf-8")
    code = ask_set.main(["--questions", str(path), "--out", str(tmp_path / "answers.jsonl")])
    assert code == 1
    assert "No ready questions" in capsys.readouterr().out
