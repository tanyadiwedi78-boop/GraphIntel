"""Offline tests for stage 06: grouping mentions into proposed entities."""
from __future__ import annotations

from app.evaluation.extraction_benchmark import identity
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import load_stage

stage = load_stage("06_resolve_entities.py")


def entity(name: str, entity_type: str = "Company", aliases: list = None) -> dict:
    return {"canonical_name": name, "entity_type": entity_type, "aliases": aliases or [],
            "description": name + " is described here.", "source_chunk_id": "unused",
            "confidence": 0.9, "evidence": "quoted text"}


def record(chunk_id: str, entities: list, relationships: list = None) -> dict:
    return {"chunk_id": chunk_id, "source_hash": identity("text of " + chunk_id),
            "accepted": True, "empty": False, "entities": entities,
            "relationships": relationships or [],
            "verification": {"passed": True, "problems": []}}


def test_one_node_for_the_same_name_and_type_in_two_chunks():
    records = [record("chunk-1", [entity("Acme Corp")]),
               record("chunk-2", [entity("Acme Corp")])]
    output = stage.build_output(records)
    assert output["counts"]["mentions"] == 2
    assert output["counts"]["proposed_nodes"] == 1
    assert output["counts"]["mentions_grouped_into_a_node"] == 1
    node = output["nodes"][0]
    assert node["chunk_ids"] == ["chunk-1", "chunk-2"]
    assert node["mentions"] == 2


def test_the_same_name_with_two_types_stays_two_nodes():
    records = [record("chunk-1", [entity("Acme Corp", "Company")]),
               record("chunk-2", [entity("Acme Corp", "Subsidiary")])]
    output = stage.build_output(records)
    assert output["counts"]["proposed_nodes"] == 2
    assert output["counts"]["nodes_by_type"] == {"Company": 1, "Subsidiary": 1}


def test_a_rejected_record_contributes_no_mention():
    rejected = record("chunk-1", [entity("Acme Corp")])
    rejected["accepted"] = False
    output = stage.build_output([rejected])
    assert output["counts"]["mentions"] == 0
    assert output["counts"]["records_usable"] == 0


def test_aliases_and_descriptions_are_kept_on_the_node():
    records = [record("chunk-1", [entity("Acme Corp", aliases=["Acme"])]),
               record("chunk-2", [entity("Acme Corp", aliases=["ACME Corporation"])])]
    output = stage.build_output(records)
    node = output["nodes"][0]
    assert node["aliases"] == ["Acme", "ACME Corporation"]
    assert len(node["descriptions"]) == 2


def test_same_name_mentions_are_listed_as_review_candidates():
    records = [record("chunk-1", [entity("Acme Corp")]),
               record("chunk-2", [entity("Acme Corp")])]
    output = stage.build_output(records)
    assert len(output["resolution_candidates"]) == 1
    assert output["resolution_candidates"][0]["auto_merge"] is False


def test_top_nodes_lists_the_most_mentioned_first():
    records = [record("chunk-1", [entity("Acme Corp")]),
               record("chunk-2", [entity("Acme Corp"), entity("Widget Engine", "Technology")])]
    output = stage.build_output(records)
    top = stage.top_nodes(output["nodes"], 2)
    assert top[0]["name"] == "Acme Corp"


def test_a_record_that_failed_verification_contributes_no_mention():
    failed = record("chunk-1", [entity("Acme Corp")])
    failed["verification"] = {"passed": False, "problems": ["evidence is not a verbatim quote"]}
    output = stage.build_output([failed])
    assert output["counts"]["mentions"] == 0
    assert output["counts"]["records_excluded_by_verification"] == 1


def test_main_writes_the_entities_file(tmp_path, monkeypatch):
    records_path = tmp_path / "records.jsonl"
    support.write_jsonl(records_path, [record("chunk-1", [entity("Acme Corp")])])
    monkeypatch.setattr(stage, "RECORDS_PATH", records_path)
    monkeypatch.setattr(stage, "ENTITIES_PATH", tmp_path / "entities.json")
    assert stage.main([]) == 0
    written = support.read_json(tmp_path / "entities.json")
    assert written["counts"]["proposed_nodes"] == 1
    assert written["policy"].startswith("mentions are grouped")
