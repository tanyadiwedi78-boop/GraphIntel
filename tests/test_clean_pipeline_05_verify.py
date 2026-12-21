"""Offline tests for stage 05: the six checks a shape check misses."""
from __future__ import annotations

import json

from app.graph.ontology import load_ontology
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support, types_closed
from tests.pipeline_stage_loader import REPO_ROOT, load_stage

stage = load_stage("05_verify_extraction.py")
ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")

TEXT = "Acme Corp develops the Widget Engine. Acme Corp is based in Paris."
QUOTE = "Acme Corp develops the Widget Engine."


def entity(**overrides) -> dict:
    item = {"canonical_name": "Acme Corp", "entity_type": "Company", "aliases": [],
            "description": "A company that develops the Widget Engine.",
            "source_chunk_id": "chunk-1", "confidence": 0.9, "evidence": QUOTE}
    item.update(overrides)
    return item


def edge(**overrides) -> dict:
    item = {"source_entity": "Acme Corp", "target_entity": "Widget Engine",
            "relationship_type": "DEVELOPS", "source_chunk_id": "chunk-1",
            "confidence": 0.9, "evidence": QUOTE}
    item.update(overrides)
    return item


def record(entities: list = None, relationships: list = None) -> dict:
    return {"chunk_id": "chunk-1", "accepted": True, "empty": False,
            "entities": entities if entities is not None else [entity()],
            "relationships": relationships or []}


def test_a_grounded_record_passes():
    result = stage.verify_record(record([entity()]), TEXT, ONTOLOGY)
    assert result["passed"] is True
    assert result["problems"] == []


def test_a_quote_that_is_not_in_the_chunk_fails():
    result = stage.verify_record(record([entity(evidence="A sentence nobody wrote.")]), TEXT, ONTOLOGY)
    assert result["passed"] is False
    assert stage.REASON_QUOTE in result["problems"]


def test_a_name_missing_from_its_own_evidence_fails():
    item = entity(canonical_name="Acme Holdings", evidence="Acme Corp develops the Widget Engine.")
    result = stage.verify_record(record([item]), TEXT, ONTOLOGY)
    assert stage.REASON_NAME in result["problems"]


def test_an_alias_in_the_evidence_is_enough():
    item = entity(canonical_name="Acme Holdings", aliases=["Acme Corp"])
    result = stage.verify_record(record([item]), TEXT, ONTOLOGY)
    assert result["passed"] is True


def test_a_relationship_endpoint_outside_the_entity_list_fails():
    result = stage.verify_record(record([entity()], [edge(target_entity="Widget Engine")]), TEXT, ONTOLOGY)
    assert stage.REASON_ENDPOINT in result["problems"]


def test_an_empty_required_string_fails():
    result = stage.verify_record(record([entity(description="   ")]), TEXT, ONTOLOGY)
    assert stage.REASON_EMPTY in result["problems"]


def test_confidence_outside_the_range_fails():
    high = stage.verify_record(record([entity(confidence=1.5)]), TEXT, ONTOLOGY)
    assert stage.REASON_CONFIDENCE in high["problems"]
    boolean = stage.verify_record(record([entity(confidence=True)]), TEXT, ONTOLOGY)
    assert stage.REASON_CONFIDENCE in boolean["problems"]


def test_a_wrong_source_chunk_id_fails():
    result = stage.verify_record(record([entity(source_chunk_id="chunk-9")]), TEXT, ONTOLOGY)
    assert stage.REASON_CHUNK_ID in result["problems"]


def test_a_record_whose_chunk_is_missing_cannot_pass():
    verified = stage.verify_all([record()], {}, ONTOLOGY)
    assert verified[0]["verification"]["passed"] is False


def test_a_near_miss_type_is_mapped_and_recorded():
    result = stage.verify_record(record([entity(entity_type="Firm")]), TEXT, ONTOLOGY)
    assert result["passed"] is True
    assert result["type_mappings"] == [{"kind": "entity", "from": "Firm", "to": "Company",
                                        "name": "Acme Corp"}]


def test_a_type_with_no_canonical_match_is_refused():
    result = stage.verify_record(record([entity(entity_type="Person")]), TEXT, ONTOLOGY)
    assert result["passed"] is False
    assert stage.REASON_TYPE in result["problems"]


def test_the_closed_sets_are_the_ontology_itself():
    assert types_closed.canonical_entity_types(ONTOLOGY) == list(ONTOLOGY.entity_types)
    assert types_closed.normalize_entity_type("COMPANY", ONTOLOGY) == ("Company", "canonical")
    assert types_closed.normalize_relationship_type("competes with", ONTOLOGY) == \
        ("COMPETES_WITH", "mapped")
    assert types_closed.normalize_relationship_type("SUPPLIES", ONTOLOGY) == (None, "refused")


def test_the_report_counts_every_reason(tmp_path, monkeypatch):
    records = [record([entity()]),
               record([entity(evidence="not in the source")]),
               record([entity(description="")])]
    chunks = [{"chunk_id": "chunk-1", "text": TEXT}]
    verified = stage.verify_all(records, {"chunk-1": chunks[0]}, ONTOLOGY)
    report = stage.build_report(verified, chunks)
    assert report["records_checked"] == 3
    assert report["records_passed"] == 1
    assert report["records_failed"] == 2
    assert report["type_mappings"]["count"] == 0
    reasons = {row["reason"] for row in report["by_reason"]}
    assert stage.REASON_QUOTE in reasons
    assert stage.REASON_EMPTY in reasons


def test_main_writes_the_verified_records(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks_kept.jsonl")
    monkeypatch.setattr(stage, "VERIFIED_PATH", tmp_path / "verified.jsonl")
    monkeypatch.setattr(stage, "REPORT_PATH", tmp_path / "verification_report.json")
    support.write_jsonl(tmp_path / "records.jsonl", [record()])
    support.write_jsonl(tmp_path / "chunks_kept.jsonl",
                        [{"chunk_id": "chunk-1", "text": TEXT}])
    assert stage.main([]) == 0
    verified = support.read_jsonl(tmp_path / "verified.jsonl")
    assert verified[0]["verification"]["passed"] is True
    written = support.read_json(tmp_path / "verification_report.json")
    assert written["records_passed"] == 1
    assert json.loads(json.dumps(written["by_reason"])) == []
