"""Offline tests for stage 07: the graph document and the reviewed Neo4j plan."""
from __future__ import annotations

import json

from app.evaluation.extraction_benchmark import identity
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import load_stage

stage = load_stage("07_build_graph.py")
resolve_stage = load_stage("06_resolve_entities.py")

COMPANIES = [{"name": "Microsoft", "ticker": "MSFT", "aliases": ["Microsoft Corporation"]},
             {"name": "NVIDIA", "ticker": "NVDA", "aliases": []},
             {"name": "Advanced Micro Devices", "ticker": "AMD", "aliases": ["AMD"]}]


def entity(name: str, chunk_id: str, entity_type: str = "Company") -> dict:
    return {"canonical_name": name, "entity_type": entity_type, "aliases": [],
            "description": name + " is described here.", "source_chunk_id": chunk_id,
            "confidence": 0.9, "evidence": "quoted text"}


def edge(source: str, target: str, chunk_id: str, relation: str = "COMPETES_WITH") -> dict:
    return {"source_entity": source, "target_entity": target, "relationship_type": relation,
            "source_chunk_id": chunk_id, "confidence": 0.8, "evidence": "quoted text"}


def record(chunk_id: str, entities: list, relationships: list) -> dict:
    return {"chunk_id": chunk_id, "source_hash": identity("text of " + chunk_id),
            "accepted": True, "empty": False, "entities": entities,
            "relationships": relationships, "company": "MSFT", "form": "10-K",
            "accession": "0000000001-26-000001", "filed": "2026-01-02",
            "verification": {"passed": True, "problems": []}}


def two_chunk_records() -> list:
    return [record("chunk-1", [entity("Microsoft", "chunk-1"), entity("NVIDIA", "chunk-1")],
                   [edge("Microsoft", "NVIDIA", "chunk-1")]),
            record("chunk-2", [entity("Microsoft", "chunk-2"), entity("Sony Group", "chunk-2")],
                   [edge("Microsoft", "Sony Group", "chunk-2")])]


def graph_parts(records: list):
    """The nodes and edges stage 04 and stage 05 produce for these records."""
    entities = resolve_stage.build_output(records)
    endpoints = stage.node_of_name(entities["mentions"],
                                   stage.node_by_mention(entities["nodes"]))
    edges = stage.build_edges(records, endpoints)
    return entities["nodes"], edges


def test_edges_keep_their_citation_and_filing():
    nodes, edges = graph_parts(two_chunk_records())
    assert len(edges) == 2
    first = edges[0]
    assert first["source_chunk_id"] == "chunk-1"
    assert first["evidence"] == "quoted text"
    assert first["company"] == "MSFT"
    assert first["relationship_type"] == "COMPETES_WITH"
    assert first["source_id"] != first["target_id"]


def test_cross_company_edges_are_counted_by_pair():
    nodes, edges = graph_parts(two_chunk_records())
    counts = stage.graph_counts(nodes, edges, COMPANIES)
    assert counts["nodes"] == 3
    assert counts["edges"] == 2
    assert counts["cross_company_edges"] == 1
    assert counts["cross_company_by_pair"] == {"Microsoft -> NVIDIA": 1}
    assert counts["edges_with_one_corpus_company"] == 1


def test_no_plan_is_written_without_reviews(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "PLAN_PATH", tmp_path / "neo4j_plan.json")
    plan = stage.write_plan(two_chunk_records(), "")
    assert plan["status"] == "not written"
    assert "review" in plan["reason"]
    assert not (tmp_path / "neo4j_plan.json").exists()


def test_a_reviewed_chunk_produces_plan_statements_and_no_write(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "PLAN_PATH", tmp_path / "neo4j_plan.json")
    records = two_chunk_records()
    reviews = {"merges": [], "reviews": {}}
    for record in records:
        decisions = {"entities": {}, "relationships": {}}
        for entity_item in record["entities"]:
            decisions["entities"][identity(entity_item)] = True
        for edge_item in record["relationships"]:
            decisions["relationships"][identity(edge_item)] = True
        reviews["reviews"][record["chunk_id"]] = decisions
    review_path = tmp_path / "reviews.json"
    review_path.write_text(json.dumps(reviews), encoding="utf-8")
    plan = stage.write_plan(records, str(review_path))
    assert plan["status"] == "written"
    assert plan["writes_performed"] is False
    assert plan["statements"] > 3
    written = support.read_json(tmp_path / "neo4j_plan.json")
    assert written["writes_performed"] is False


def test_a_partial_review_leaves_the_plan_unwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "PLAN_PATH", tmp_path / "neo4j_plan.json")
    records = two_chunk_records()
    reviews = {"merges": [], "reviews": {"chunk-1": {"entities": {}, "relationships": {}}}}
    review_path = tmp_path / "reviews.json"
    review_path.write_text(json.dumps(reviews), encoding="utf-8")
    plan = stage.write_plan(records, str(review_path))
    assert plan["status"] == "not written"
    assert "review" in plan["reason"]


def test_main_writes_nodes_and_edges(tmp_path, monkeypatch):
    records = two_chunk_records()
    entities = resolve_stage.build_output(records)
    monkeypatch.setattr(stage, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(stage, "ENTITIES_PATH", tmp_path / "entities.json")
    monkeypatch.setattr(stage, "NODES_PATH", tmp_path / "nodes.json")
    monkeypatch.setattr(stage, "EDGES_PATH", tmp_path / "edges.json")
    monkeypatch.setattr(stage, "PLAN_PATH", tmp_path / "neo4j_plan.json")
    monkeypatch.setattr(stage.support, "CORPUS_CONFIG", tmp_path / "corpus.json")
    support.write_jsonl(tmp_path / "records.jsonl", records)
    support.write_json(tmp_path / "entities.json", entities)
    support.write_json(tmp_path / "corpus.json", {"companies": COMPANIES})
    assert stage.main([]) == 0
    assert len(support.read_json(tmp_path / "nodes.json")) == 3
    assert len(support.read_json(tmp_path / "edges.json")) == 2
