"""Offline tests for stage 10: the citation rule, the totals and the report."""
from __future__ import annotations

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import embed, support
from tests import clean_pipeline_ask_fixture as fixture
from tests.clean_pipeline_ask_fixture import ACQUIRED, COMPETES
from tests.pipeline_stage_loader import load_stage
from tests.test_clean_pipeline_09_ask import (answerer_citing_first_line, context_for,
                                              point_at_fixture)

stage = load_stage("10_compare.py")
ask = load_stage("09_ask.py")

QUESTION = "Which company does Microsoft compete with?"


def path_result(answer, cited_ids, lines) -> dict:
    """One path's result in the shape stage 09 returns."""
    return {"path": "graph", "status": "answered", "reason": "", "answer": answer,
            "cited_ids": cited_ids, "evidence": lines, "hops_used": 1, "seeds": ["Microsoft"],
            "usage": {"input": 100, "output": 10}, "seconds": 0.5, "error": None}


def lines() -> list:
    """Two evidence lines, one that holds the answer and one that does not."""
    return [{"id": "chunk-1#E0", "text": COMPETES, "chunk_id": "chunk-1", "hop": 1,
             "kind": "entity"},
            {"id": "chunk-2#E1", "text": ACQUIRED, "chunk_id": "chunk-2", "hop": 1,
             "kind": "entity"}]


def test_a_right_answer_with_the_right_citation_is_correct():
    score = stage.score_path(path_result("NVIDIA", ["chunk-1#E0"], lines()), "NVIDIA")
    assert score["answer_match"] is True
    assert score["citation_ok"] is True
    assert score["correct"] is True


def test_a_right_answer_with_a_wrong_citation_scores_zero():
    score = stage.score_path(path_result("NVIDIA", ["chunk-2#E1"], lines()), "NVIDIA")
    assert score["answer_match"] is True
    assert score["citation_ok"] is False
    assert score["correct"] is False


def test_no_citation_at_all_scores_zero():
    score = stage.score_path(path_result("NVIDIA", [], lines()), "NVIDIA")
    assert score["correct"] is False
    assert score["citation_ok"] is False


def test_a_wrong_answer_with_the_right_citation_scores_zero():
    score = stage.score_path(path_result("Activision Blizzard", ["chunk-1#E0"], lines()), "NVIDIA")
    assert score["answer_match"] is False
    assert score["citation_ok"] is True
    assert score["correct"] is False


def test_a_citation_id_never_offered_is_reported():
    score = stage.score_path(path_result("NVIDIA", ["chunk-9#E7"], lines()), "NVIDIA")
    assert score["unknown_citations"] == ["chunk-9#E7"]
    assert score["correct"] is False


def test_the_citation_check_ignores_case_and_spacing():
    score = stage.score_path(path_result("nvidia", ["chunk-1#E0"], lines()), "  NVIDIA ")
    assert score["correct"] is True


def test_placeholder_expected_answers_are_not_scored():
    assert stage.is_placeholder("REPLACE: list the competitors.") is True
    assert stage.is_placeholder("NVIDIA") is False


def test_compare_one_scores_both_paths(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    row = {"id": "q01", "question": QUESTION, "expected_answer": "NVIDIA",
           "entities": ["Microsoft"], "hops": 1}
    result = stage.compare_one(row, context, 5, answerer_citing_first_line("NVIDIA"), ask)
    assert result["graph"]["correct"] is True
    assert result["vector"]["correct"] is True
    assert result["winner"] == "both"
    assert result["scored"] is True


def test_a_placeholder_question_is_reported_as_unscored(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    row = {"id": "q02", "question": QUESTION, "expected_answer": "REPLACE: name the company.",
           "entities": ["Microsoft"], "hops": 1}
    result = stage.compare_one(row, context, 5, answerer_citing_first_line("NVIDIA"), ask)
    assert result["scored"] is False
    assert result["winner"] == "unscored"
    assert result["graph"]["correct"] is False


def test_no_graph_file_is_reported_per_question(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    context["has_graph"] = False
    row = {"id": "q03", "question": QUESTION, "expected_answer": "NVIDIA",
           "entities": ["Microsoft"], "hops": 1}
    result = stage.compare_one(row, context, 5, answerer_citing_first_line("NVIDIA"), ask)
    assert result["graph"]["status"] == "no graph"
    assert result["graph"]["correct"] is False
    report = stage.build_report([result], {"model": "fake", "model_label": "fake", "k": 5, "embedder": "test:fake",
                                          "vectors": 3, "chunks": 3, "nodes": 4, "edges": 2,
                                          "graph": "no graph file", "temperature": 0.0})
    assert report["totals"]["graph_unavailable"] == 1
    assert report["totals"]["vector_correct"] == 1
    assert any("no graph" in note for note in report["not_proven"])


def test_totals_count_each_winner():
    rows = [{"id": "a", "scored": True, "winner": "graph", "graph": path_result("x", [], []),
             "vector": path_result("x", [], [])},
            {"id": "b", "scored": True, "winner": "vector", "graph": path_result("x", [], []),
             "vector": path_result("x", [], [])},
            {"id": "c", "scored": True, "winner": "both", "graph": path_result("x", [], []),
             "vector": path_result("x", [], [])},
            {"id": "d", "scored": True, "winner": "neither", "graph": path_result("x", [], []),
             "vector": path_result("x", [], [])},
            {"id": "e", "scored": False, "winner": "unscored", "graph": path_result("x", [], []),
             "vector": path_result("x", [], [])}]
    report = stage.build_report(rows, {"model": "fake", "model_label": "fake", "k": 5, "embedder": "test:fake",
                                       "vectors": 3, "chunks": 3, "nodes": 4, "edges": 2,
                                       "graph": "built", "temperature": 0.0})
    totals = report["totals"]
    assert totals["scored"] == 4
    assert totals["placeholders"] == 1
    assert totals["graph_correct"] == 2
    assert totals["vector_correct"] == 2
    assert totals["graph_only"] == 1
    assert totals["vector_only"] == 1
    assert totals["both_correct"] == 1
    assert totals["neither"] == 1


def test_tokens_are_summed_and_missing_usage_stays_a_dash():
    rows = [{"graph": path_result("x", [], []), "vector": path_result("x", [], [])}]
    assert stage.sum_tokens(rows, "graph") == 110
    quiet = {"path": "graph", "status": "answered", "reason": "", "answer": "x", "cited_ids": [],
             "evidence": [], "hops_used": 1, "seeds": [], "usage": {"input": None, "output": None},
             "seconds": 0.1, "error": None}
    assert stage.token_total(quiet) is None
    assert stage.number_cell(None) == "-"


def test_markdown_report_states_the_rule_and_the_caveats():
    rows = [{"id": "q01", "question": QUESTION, "expected_answer": "NVIDIA", "declared_hops": 1,
             "scored": True, "graph": dict(path_result("NVIDIA", ["chunk-1#E0"], lines()),
                                           **stage.score_path(path_result("NVIDIA", ["chunk-1#E0"], lines()), "NVIDIA")),
             "vector": dict(path_result("NVIDIA", ["chunk-2#E1"], lines()),
                            **stage.score_path(path_result("NVIDIA", ["chunk-2#E1"], lines()), "NVIDIA")),
             "winner": "graph"}]
    report = stage.build_report(rows, {"model": "gemini-x", "model_label": "fake gemini-x", "k": 5, "embedder": "test:fake",
                                       "vectors": 3, "chunks": 3, "nodes": 4, "edges": 2,
                                       "graph": "built", "temperature": 0.0})
    markdown = stage.markdown_report(report, 10)
    assert "an answer is correct only when the expected answer appears" in markdown
    assert "| q01 | correct | wrong citation | graph |" in markdown
    assert "test:fake" in markdown
    assert "Not proven by this table:" in markdown


def ask_config(path=None) -> dict:
    """Stage settings with no model and no key, for the end-to-end run."""
    return {"k": 5, "max_output_tokens": 100, "temperature": 0.0, "local_model": "",
            "local_dimensions": 0, "gemini_fallback_model": "", "batch_size": 20}


def fake_model(path=None) -> dict:
    """The configured model, faked so no request leaves the test."""
    return {"provider": "gemini", "model": "fake-model", "max_output_tokens": 100}


def fake_answerer(provider: str, model: str, limit: int, temperature: float):
    """An answerer that cites the first evidence line it was shown."""
    return answerer_citing_first_line("NVIDIA")


def fake_resolve_embedder(choice: str, config: dict):
    """An embedder that needs no model download."""
    return fixture.fake_embedder, "test:fake"


def test_temperature_is_recorded_in_both_reports(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    question_file = tmp_path / "questions.json"
    support.write_json(question_file, {"questions": [
        {"id": "q01", "question": QUESTION, "expected_answer": "NVIDIA",
         "entities": ["Microsoft"], "hops": 1}]})
    monkeypatch.setattr(ask, "ASK_REPORT_PATH", tmp_path / "ask_report.json")
    monkeypatch.setattr(stage, "REPORT_JSON", tmp_path / "compare_report.json")
    monkeypatch.setattr(stage, "REPORT_MARKDOWN", tmp_path / "compare_report.md")
    monkeypatch.setattr(ask, "load_ask_config", ask_config)
    monkeypatch.setattr(ask, "answer_model", fake_model)
    monkeypatch.setattr(ask, "provider_answerer", fake_answerer)
    monkeypatch.setattr(embed, "resolve_embedder", fake_resolve_embedder)
    assert ask.main(["--questions", str(question_file)]) == 0
    assert stage.main(["--questions", str(question_file)]) == 0
    run_report = support.read_json(tmp_path / "ask_report.json")
    compare_report = support.read_json(tmp_path / "compare_report.json")
    assert run_report["settings"]["temperature"] == 0.0
    assert compare_report["settings"]["temperature"] == 0.0
    for path in ("graph", "vector"):
        assert run_report["answers"][0][path]["temperature"] == 0.0
    assert compare_report["temperature"]["sent"] == 0.0
    assert "accepted it on 2 call(s)" in compare_report["temperature"]["honoured"]
    markdown = (tmp_path / "compare_report.md").read_text()
    assert "Temperature: 0.0 on both paths" in markdown
    assert "no provider here reports the temperature it actually applied" in markdown


def test_a_rejected_temperature_is_named_in_the_report():
    result = path_result("NVIDIA", ["chunk-1#E0"], lines())
    scored = dict(result, **stage.score_path(result, "NVIDIA"),
                  temperature_status="rejected: temperature is not supported")
    rows = [{"id": "q01", "question": QUESTION, "expected_answer": "NVIDIA", "declared_hops": 1,
             "scored": True, "graph": scored, "vector": scored, "winner": "both"}]
    report = stage.build_report(rows, {"model": "gemini-x", "model_label": "fake gemini-x", "k": 5, "embedder": "test:fake",
                                       "vectors": 3, "chunks": 3, "nodes": 4, "edges": 2,
                                       "graph": "built", "temperature": 0.0})
    assert report["temperature"]["by_model"][0]["rejected"] == 2
    assert "rejected it on 2 call(s)" in report["temperature"]["honoured"]
    markdown = stage.markdown_report(report, 10)
    assert "rejected it on 2 call(s)" in markdown


def test_no_answer_call_claims_nothing_about_temperature():
    report = stage.build_report([], {"model": "fake", "model_label": "fake", "k": 5, "embedder": "test:fake",
                                     "vectors": 0, "chunks": 0, "nodes": 0, "edges": 0,
                                     "graph": "no graph file", "temperature": 0.0})
    assert report["temperature"]["by_model"] == []
    assert "nothing is claimed" in report["temperature"]["honoured"]


def test_the_question_file_shape_is_enforced(tmp_path):
    bad = tmp_path / "questions.json"
    bad.write_text('{"questions": [{"id": "q1", "question": "Where?"}]}', encoding="utf-8")
    try:
        ask.questions_from_file(bad)
    except SystemExit as stopped:
        assert "expected_answer" in str(stopped)
    else:
        raise AssertionError("a question without an expected answer must be refused")


def test_compare_reads_the_fixture_end_to_end(monkeypatch, tmp_path):
    point_at_fixture(monkeypatch, tmp_path)
    question_file = tmp_path / "questions.json"
    support.write_json(question_file, {"questions": [
        {"id": "q01", "question": QUESTION, "expected_answer": "NVIDIA",
         "entities": ["Microsoft"], "hops": 1}]})
    monkeypatch.setattr(stage, "REPORT_JSON", tmp_path / "compare_report.json")
    monkeypatch.setattr(stage, "REPORT_MARKDOWN", tmp_path / "compare_report.md")
    monkeypatch.setattr(ask, "load_ask_config", ask_config)
    monkeypatch.setattr(ask, "answer_model", fake_model)
    monkeypatch.setattr(ask, "provider_answerer", fake_answerer)
    monkeypatch.setattr(embed, "resolve_embedder", fake_resolve_embedder)
    code = stage.main(["--questions", str(question_file)])
    assert code == 0
    report = support.read_json(tmp_path / "compare_report.json")
    assert report["totals"]["scored"] == 1
    assert report["settings"]["embedder"] == "test:fake"
    assert (tmp_path / "compare_report.md").exists()
