"""Offline tests for the question-set check: no model, no writes."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "check_step_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


check = load_step("check_questions.py")


def question_row(row_id: str = "q01", evidence: str = "the Company's reportable segments",
                 expected: str = "Americas, Europe", example: bool = False) -> dict:
    """One row in the shape stage 12 reads."""
    return {"id": row_id, "example": example, "question": "Which segments does the Company report?",
            "expected_answer": expected, "expected_evidence": evidence,
            "entities": ["Apple"], "hops": 1, "note": ""}


def write_files(tmp_path: Path, rows: list, chunk_texts: list) -> tuple:
    """A questions file and a chunks file, written to disk."""
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"purpose": "test", "questions": rows}), encoding="utf-8")
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("\n".join(json.dumps({"chunk_id": chunk_id, "text": text})
                                for chunk_id, text in chunk_texts) + "\n", encoding="utf-8")
    return questions, chunks


def test_an_evidence_phrase_in_a_chunk_is_found_with_its_chunk_id():
    chunks = [{"chunk_id": "c1", "text": "the company's reportable segments consist of ..."}]
    result = check.check_row(question_row(), chunks)
    assert result["state"] == "ok"
    assert result["chunk_id"] == "c1"


def test_an_evidence_phrase_in_no_chunk_is_flagged():
    chunks = [{"chunk_id": "c1", "text": "something else entirely"}]
    result = check.check_row(question_row(), chunks)
    assert result["state"] == "NOT FOUND"
    assert result["chunk_id"] == ""


def test_the_phrase_is_compared_with_whitespace_and_case_folded():
    chunks = [{"chunk_id": "c1", "text": "the company's   REPORTABLE segments"}]
    assert check.find_phrase("The Company's reportable segments", chunks) == "c1"


def test_example_rows_are_not_checked():
    rows = check.check_rows({"questions": [question_row(example=True)]}, [])
    assert rows == []


def test_a_row_still_holding_a_placeholder_question_is_flagged():
    row = question_row()
    row["question"] = "REPLACE: write question 1 here."
    result = check.check_row(row, [{"chunk_id": "c1", "text": "the company's reportable segments"}])
    assert result["state"] == "unfilled question"


def test_a_row_with_an_unfilled_answer_is_flagged():
    result = check.check_row(question_row(expected="REPLACE: the answer"),
                             [{"chunk_id": "c1", "text": "the company's reportable segments"}])
    assert result["state"] == "unfilled answer"


def test_a_row_with_no_evidence_phrase_is_not_flagged():
    result = check.check_row(question_row(evidence=""),
                             [{"chunk_id": "c1", "text": "the company's reportable segments"}])
    assert result["state"] == "no evidence phrase"


def test_main_returns_zero_when_every_row_is_ready(tmp_path, capsys):
    questions, chunks = write_files(tmp_path, [question_row()],
                                    [("c1", "the company's reportable segments consist of ...")])
    assert check.main(["--questions", str(questions), "--chunks", str(chunks)]) == 0
    assert "Every row is ready" in capsys.readouterr().out


def test_main_returns_one_and_names_the_rows_to_replace(tmp_path, capsys):
    questions, chunks = write_files(tmp_path, [question_row(), question_row("q02", "a phrase that is not there")],
                                    [("c1", "the company's reportable segments consist of ...")])
    assert check.main(["--questions", str(questions), "--chunks", str(chunks)]) == 1
    printed = capsys.readouterr().out
    assert "Replace these rows before the question run: q02" in printed


def test_it_writes_nothing(tmp_path):
    questions, chunks = write_files(tmp_path, [question_row()],
                                    [("c1", "the company's reportable segments consist of ...")])
    before = (questions.read_bytes(), chunks.read_bytes())
    check.main(["--questions", str(questions), "--chunks", str(chunks)])
    assert (questions.read_bytes(), chunks.read_bytes()) == before


def test_the_real_question_set_is_twenty_ready_rows():
    document = json.loads((EXTRACTION_DIR / "questions.json").read_text(encoding="utf-8"))
    real = [row for row in document["questions"] if not row.get("example")]
    assert len(real) == 20
    assert [row["id"] for row in real] == ["q%02d" % number for number in range(1, 21)]
    for row in real:
        assert not str(row["question"]).upper().startswith("REPLACE")
        assert not str(row["expected_answer"]).upper().startswith("REPLACE")
        assert row["hops"] in (1, 2)
    assert len([row for row in real if row["hops"] == 2]) >= 4
    assert len([row for row in real if not row["expected_evidence"]]) == 2
