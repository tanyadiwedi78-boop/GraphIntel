"""A tiny corpus and graph for the stage 09 and stage 10 tests.

Three chunks, four entities and two relationships, so both paths can be proven
without her real graph: one edge crosses Microsoft and NVIDIA, one names a third
company, and one chunk holds no relationship at all.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.evaluation.extraction_benchmark import identity
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import load_stage

resolve_stage = load_stage("06_resolve_entities.py")
graph_stage = load_stage("07_build_graph.py")

COMPETES = "Microsoft Corporation competes with NVIDIA Corporation in the cloud market."
ACQUIRED = "Microsoft Corporation acquired Activision Blizzard in 2023."
CHIPS = "Advanced Micro Devices develops graphics processors."

VOCABULARY = ["microsoft", "nvidia", "activision", "graphics", "compete", "acquire"]


def entity(name: str, chunk_id: str, evidence: str, aliases: List[str] = None) -> Dict[str, Any]:
    """One extracted entity, with the sentence it was taken from."""
    return {"canonical_name": name, "entity_type": "Company", "aliases": list(aliases or []),
            "description": name + " is named in this sentence.", "source_chunk_id": chunk_id,
            "confidence": 0.9, "evidence": evidence}


def relationship(source: str, target: str, chunk_id: str, relation: str,
                 evidence: str) -> Dict[str, Any]:
    """One extracted relationship with its cited sentence."""
    return {"source_entity": source, "target_entity": target, "relationship_type": relation,
            "source_chunk_id": chunk_id, "confidence": 0.8, "evidence": evidence}


def record(chunk_id: str, text: str, entities: List[dict],
           relationships: List[dict]) -> Dict[str, Any]:
    """A verified extraction record in the shape stage 05 writes."""
    return {"chunk_id": chunk_id, "source_hash": identity(text), "accepted": True,
            "empty": False, "entities": entities, "relationships": relationships,
            "company": "MSFT", "form": "10-K", "period": "2026-06-30", "section": "Item 1",
            "accession": "0000000001-26-000001", "filed": "2026-07-29",
            "verification": {"passed": True, "problems": []}}


def records() -> List[dict]:
    """The three records the fixture graph is built from."""
    return [
        record("chunk-1", COMPETES,
               [entity("Microsoft Corporation", "chunk-1", COMPETES, ["Microsoft"]),
                entity("NVIDIA Corporation", "chunk-1", COMPETES, ["NVIDIA"])],
               [relationship("Microsoft Corporation", "NVIDIA Corporation", "chunk-1",
                             "COMPETES_WITH", COMPETES)]),
        record("chunk-2", ACQUIRED,
               [entity("Microsoft Corporation", "chunk-2", ACQUIRED, ["Microsoft"]),
                entity("Activision Blizzard", "chunk-2", ACQUIRED)],
               [relationship("Microsoft Corporation", "Activision Blizzard", "chunk-2",
                             "ACQUIRED", ACQUIRED)]),
        record("chunk-3", CHIPS,
               [entity("Advanced Micro Devices", "chunk-3", CHIPS, ["AMD"])], []),
    ]


def chunks() -> List[dict]:
    """The kept chunks the vector path embeds."""
    return [{"chunk_id": "chunk-1", "text": COMPETES, "ticker": "MSFT"},
            {"chunk_id": "chunk-2", "text": ACQUIRED, "ticker": "MSFT"},
            {"chunk_id": "chunk-3", "text": CHIPS, "ticker": "AMD"}]


def graph_parts(rows: List[dict]) -> Dict[str, List[dict]]:
    """The nodes and edges stages 06 and 07 produce for these records."""
    entities = resolve_stage.build_output(rows)
    endpoints = graph_stage.node_of_name(entities["mentions"],
                                         graph_stage.node_by_mention(entities["nodes"]))
    edges = graph_stage.build_edges(rows, endpoints)
    return {"nodes": entities["nodes"], "edges": edges, "mentions": entities["mentions"]}


def write_fixture(folder: Path) -> Dict[str, Path]:
    """Write the corpus, the records and the graph into a folder, and return the paths."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = records()
    parts = graph_parts(rows)
    paths = {"chunks": folder / "chunks_kept.jsonl", "records": folder / "verified.jsonl",
             "nodes": folder / "nodes.json", "edges": folder / "edges.json",
             "vectors": folder / "vectors.jsonl", "vectors_meta": folder / "vectors_meta.json"}
    support.write_jsonl(paths["chunks"], chunks())
    support.write_jsonl(paths["records"], rows)
    support.write_json(paths["nodes"], parts["nodes"])
    support.write_json(paths["edges"], parts["edges"])
    return paths


def fake_embedder(texts: List[str]) -> List[List[float]]:
    """A deterministic embedder over six words, so no model is downloaded in a test."""
    vectors = []
    for text in texts:
        lowered = text.casefold()
        counts = []
        for word in VOCABULARY:
            counts.append(float(lowered.count(word)))
        if not any(counts):
            counts[0] = 0.001
        vectors.append(counts)
    return vectors


def node_id(parts: Dict[str, List[dict]], name: str) -> str:
    """The node id of one fixture entity, by its name."""
    for node in parts["nodes"]:
        if node["name"] == name:
            return node["id"]
    raise KeyError(name)
