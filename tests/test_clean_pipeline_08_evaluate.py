"""Offline tests for stage 08: the evaluation report with and without labels."""
from __future__ import annotations

import json

from app.evaluation.extraction_benchmark import identity
from app.graph.ontology import load_ontology
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import REPO_ROOT, load_stage

stage = load_stage("08_evaluate.py")

ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")
TEXT = "Acme Corp develops the Widget Engine."
QUOTE = "Acme Corp develops the Widget Engine."


def entity(name: str, entity_type: str = "Company") -> dict:
    return {"canonical_name": name, "entity_type": entity_type, "aliases": [],
            "description": name + " is described here.", "source_chunk_id": "chunk-1",
            "confidence": 0.9, "evidence": QUOTE}


def record(entities: list, relationships: list = None) -> dict:
    raw = json.dumps({"entities": entities, "relationships": relationships or []})
    return {"chunk_id": "chunk-1", "source_hash": identity(TEXT), "accepted": True,
            "empty": False, "entities": entities, "relationships": relationships or [],
            "raw_text": raw, "latency_seconds": 1.5, "provider": "fake",
            "model": "fake:free", "verification": {"passed": True, "problems": []}}


def chunks() -> list:
    return [{"chunk_id": "chunk-1", "text": TEXT}]


def without_graph(monkeypatch, tmp_path) -> None:
    """Point every file this stage reads beside the run at a folder with nothing in it."""
    monkeypatch.setattr(stage, "NODES_PATH", tmp_path / "nodes.json")
    monkeypatch.setattr(stage, "EDGES_PATH", tmp_path / "edges.json")
    monkeypatch.setattr(stage, "RUN_REPORT_PATH", tmp_path / "run_report.json")
    monkeypatch.setattr(stage, "VERIFICATION_PATH", tmp_path / "verification_report.json")
    monkeypatch.setattr(stage, "FILTER_REPORT_PATH", tmp_path / "filter_report.json")


def test_without_labels_precision_and_recall_stay_not_measured(monkeypatch, tmp_path):
    without_graph(monkeypatch, tmp_path)
    report = stage.build_report(chunks(), [record([entity("Acme Corp")])], {}, "none", ONTOLOGY)
    assert report["metrics"]["entity_precision"]["value"] is None
    assert report["metrics"]["entity_recall"]["value"] is None
    assert report["empty"]["empty_entity_rate"] == 0.0
    assert report["graph"]["status"].startswith("not built")
    markdown = stage.markdown_report(report)
    assert "| entity_precision | Not measured |" in markdown
    assert "Not measured:" in markdown


def test_with_reviewed_labels_precision_and_recall_are_scored(monkeypatch, tmp_path):
    without_graph(monkeypatch, tmp_path)
    labels = {"chunk-1": {"reviewed": True, "source_hash": identity(TEXT),
                          "entities": [{"canonical_name": "Acme Corp",
                                        "entity_type": "Company"}],
                          "relationships": []}}
    report = stage.build_report(chunks(), [record([entity("Acme Corp")])], labels,
                                "labels.json", ONTOLOGY)
    assert report["metrics"]["entity_precision"]["value"] == 1.0
    assert report["metrics"]["entity_recall"]["value"] == 1.0
    assert report["coverage"]["reviewed_labels"] == 1


def test_an_empty_answer_shows_up_in_the_empty_rate(monkeypatch, tmp_path):
    without_graph(monkeypatch, tmp_path)
    empty = record([])
    report = stage.build_report(chunks(), [empty], {}, "none", ONTOLOGY)
    assert report["empty"]["accepted_chunks"] == 1
    assert report["empty"]["empty_entity_rate"] == 1.0
    assert report["empty"]["empty_relationship_rate"] == 1.0


def test_a_chunk_with_no_result_is_reported_as_missing(monkeypatch, tmp_path):
    without_graph(monkeypatch, tmp_path)
    two_chunks = chunks() + [{"chunk_id": "chunk-2", "text": "Other text."}]
    report = stage.build_report(two_chunks, [record([entity("Acme Corp")])], {}, "none", ONTOLOGY)
    assert report["chunks_planned"] == 2
    assert report["chunks_without_a_result"] == 1


def test_quote_containment_is_measured_without_labels(monkeypatch, tmp_path):
    without_graph(monkeypatch, tmp_path)
    edge = {"source_entity": "Acme Corp", "target_entity": "Widget Engine",
            "relationship_type": "DEVELOPS", "source_chunk_id": "chunk-1",
            "confidence": 0.9, "evidence": QUOTE}
    report = stage.build_report(chunks(),
                                [record([entity("Acme Corp"), entity("Widget Engine", "Technology")],
                                        [edge])], {}, "none", ONTOLOGY)
    assert report["metrics"]["quote_containment_rate"]["value"] == 1.0


def test_main_writes_both_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(stage, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(stage, "REPORT_JSON", tmp_path / "eval_report.json")
    monkeypatch.setattr(stage, "REPORT_MARKDOWN", tmp_path / "eval_report.md")
    monkeypatch.setattr(stage, "NODES_PATH", tmp_path / "nodes.json")
    monkeypatch.setattr(stage, "EDGES_PATH", tmp_path / "edges.json")
    monkeypatch.setattr(stage, "RUN_REPORT_PATH", tmp_path / "run_report.json")
    monkeypatch.setattr(stage, "VERIFICATION_PATH", tmp_path / "verification_report.json")
    monkeypatch.setattr(stage, "FILTER_REPORT_PATH", tmp_path / "filter_report.json")
    support.write_jsonl(tmp_path / "chunks.jsonl", chunks())
    support.write_jsonl(tmp_path / "records.jsonl", [record([entity("Acme Corp")])])
    assert stage.main([]) == 0
    written = support.read_json(tmp_path / "eval_report.json")
    assert written["stage"] == "08_evaluate"
    assert "| metric | value |" in (tmp_path / "eval_report.md").read_text(encoding="utf-8")
