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


def test_a_call_that_fails_is_path_error_not_unavailable():
    # Changed 22 Dec: a failed call used to be recorded as path_unavailable, which reads as
    # the graph having nothing to say. A path that never built is unavailable; a call that
    # broke is an error, and its reason goes in its own field.
    def stopping(question):
        raise SystemExit("the graph is missing")

    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": stopping})
    assert written[0]["status"] == "path_error"
    assert "graph is missing" in written[0]["error"]
    assert written[0]["answer"] == ""


def test_a_path_that_never_built_is_path_unavailable_with_its_reason():
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": "No vectors: run step 09 first."})
    assert written[0]["status"] == "path_unavailable"
    assert "run step 09" in written[0]["error"]


def test_an_error_row_prints_its_reason(capsys):
    rows, _ = ask_set.ready_questions(document([slot("q01", "One?")]))
    written = ask_set.run_set(rows, {"graph": "No vectors: run step 09 first."})
    ask_set.print_rows(written, show=False)
    printed = capsys.readouterr().out
    assert "path_unavailable" in printed
    assert "run step 09" in printed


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


def test_a_resumed_pass_keeps_answers_and_asks_only_what_is_missing(tmp_path, monkeypatch):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(document([slot("q01", "One?"), slot("q02", "Two?")])),
                         encoding="utf-8")
    out = tmp_path / "answers.jsonl"
    asked = []

    def graph(question):
        asked.append(question)
        return {"answer": "g", "cited": ["c1"], "status": "accepted", "model": "fake",
                "evidence": []}

    def vector(question):
        return {"answer": "v", "cited": ["c1"], "status": "accepted", "model": "fake",
                "evidence": []}

    monkeypatch.setattr(ask_set, "graph_answerer", lambda: graph)
    monkeypatch.setattr(ask_set, "vector_answerer", lambda: vector)
    args = ["--questions", str(questions), "--out", str(out), "--batch", "1"]
    assert ask_set.main(args) == 0
    assert asked == ["One?"]
    assert len(ask_set.load_rows(out)) == 2

    assert ask_set.main(args) == 0
    assert asked == ["One?", "Two?"]
    rows = ask_set.load_rows(out)
    assert len(rows) == 4
    assert [row["question_id"] for row in rows] == ["q01", "q01", "q02", "q02"]


def test_a_failed_row_is_asked_again_on_the_next_pass(tmp_path, monkeypatch):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(document([slot("q01", "One?")])), encoding="utf-8")
    out = tmp_path / "answers.jsonl"
    calls = []

    def graph(question):
        calls.append(question)
        if len(calls) == 1:
            raise SystemExit("the model call failed after 3 attempts: http_failure 429")
        return {"answer": "g", "cited": [], "status": "accepted", "model": "fake", "evidence": []}

    monkeypatch.setattr(ask_set, "graph_answerer", lambda: graph)
    monkeypatch.setattr(ask_set, "vector_answerer",
                        lambda: (lambda question: {"answer": "v", "cited": [], "status": "accepted",
                                                   "model": "fake", "evidence": []}))
    args = ["--questions", str(questions), "--out", str(out), "--resume"]
    ask_set.main(args)
    first = ask_set.load_rows(out)
    assert [row["status"] for row in first if row["path"] == "graph"] == ["path_error"]
    ask_set.main(args)
    second = ask_set.load_rows(out)
    graph_rows = [row for row in second if row["path"] == "graph"]
    assert [row["status"] for row in graph_rows] == ["accepted"]
    assert len(second) == 2


def test_without_resume_the_file_is_written_fresh(tmp_path, monkeypatch):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(document([slot("q01", "One?")])), encoding="utf-8")
    out = tmp_path / "answers.jsonl"
    out.write_text(json.dumps({"question_id": "q09", "path": "graph", "status": "accepted",
                               "answer": "old", "cited_chunk_ids": [], "error": ""}) + "\n",
                   encoding="utf-8")
    monkeypatch.setattr(ask_set, "graph_answerer",
                        lambda: (lambda question: {"answer": "g", "cited": [], "status": "accepted",
                                                   "model": "fake", "evidence": []}))
    monkeypatch.setattr(ask_set, "vector_answerer",
                        lambda: (lambda question: {"answer": "v", "cited": [], "status": "accepted",
                                                   "model": "fake", "evidence": []}))
    ask_set.main(["--questions", str(questions), "--out", str(out)])
    assert [row["question_id"] for row in ask_set.load_rows(out)] == ["q01", "q01"]


def test_nothing_left_to_ask_keeps_the_file_and_says_so(tmp_path, monkeypatch, capsys):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(document([slot("q01", "One?")])), encoding="utf-8")
    out = tmp_path / "answers.jsonl"
    monkeypatch.setattr(ask_set, "graph_answerer",
                        lambda: (lambda question: {"answer": "g", "cited": [], "status": "accepted",
                                                   "model": "fake", "evidence": []}))
    monkeypatch.setattr(ask_set, "vector_answerer",
                        lambda: (lambda question: {"answer": "v", "cited": [], "status": "accepted",
                                                   "model": "fake", "evidence": []}))
    ask_set.main(["--questions", str(questions), "--out", str(out)])
    before = out.read_bytes()
    assert ask_set.main(["--questions", str(questions), "--out", str(out), "--resume"]) == 0
    assert out.read_bytes() == before
    assert "nothing left to ask" in capsys.readouterr().out
