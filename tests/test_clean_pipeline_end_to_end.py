"""One end-to-end run of the numbered stages on fake providers and in-memory cache.

This proves the sequence composes: stage 03 filters, stage 04 writes records,
stage 05 verifies them, stage 06 groups mentions, stage 07 builds the graph and
stage 08 scores it. No real provider, Redis server or network is used, so it
proves the wiring, not a model's quality.
"""
from __future__ import annotations

import asyncio
import json

import fakeredis.aioredis

from app.evaluation.extraction_benchmark import identity
from app.extraction.backend_config import BackendPlan, BreakerPlan, ProviderPlan, RetryPlan
from app.graph.ontology import load_ontology
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import REPO_ROOT, load_stage

filter_stage = load_stage("03_filter_boilerplate.py")
extract = load_stage("04_extract.py")
verify_stage = load_stage("05_verify_extraction.py")
resolve_stage = load_stage("06_resolve_entities.py")
graph_stage = load_stage("07_build_graph.py")
evaluate_stage = load_stage("08_evaluate.py")

ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")
COMPANIES = [{"name": "Microsoft", "ticker": "MSFT", "aliases": ["Microsoft Corporation"]},
             {"name": "NVIDIA", "ticker": "NVDA", "aliases": []},
             {"name": "Advanced Micro Devices", "ticker": "AMD", "aliases": ["AMD"]}]


def make_chunks() -> list:
    """Three chunks, each naming Microsoft and NVIDIA, so one edge crosses the corpus."""
    chunks = []
    for number in range(1, 4):
        text = ("Microsoft Corporation competes with NVIDIA Corporation in chunk "
                + str(number) + ".")
        chunks.append({"chunk_id": "chunk-" + str(number), "text": text, "ticker": "MSFT",
                       "form": "10-K", "accession": "0000000001-26-000001", "item_id": "1",
                       "period": "2026-06-30", "est_tokens": 20})
    return chunks


def payload_for(text: str, chunk_id: str) -> str:
    return json.dumps({
        "entities": [
            {"canonical_name": "Microsoft Corporation", "entity_type": "Company", "aliases": [],
             "description": "A company named in the filing.", "source_chunk_id": chunk_id,
             "confidence": 0.9, "evidence": text},
            {"canonical_name": "NVIDIA Corporation", "entity_type": "Company", "aliases": [],
             "description": "A company named in the filing.", "source_chunk_id": chunk_id,
             "confidence": 0.9, "evidence": text}],
        "relationships": [
            {"source_entity": "Microsoft Corporation", "target_entity": "NVIDIA Corporation",
             "relationship_type": "COMPETES_WITH", "source_chunk_id": chunk_id,
             "confidence": 0.8, "evidence": text}]})


class FakeProvider:
    """Answers every chunk with a valid payload built from that chunk's own text."""

    def __init__(self) -> None:
        self.provider = "openrouter"
        self.model = "fake:free"
        self.max_output_tokens = 4096
        self.fallback_models = []
        self.calls = 0

    def ready(self) -> None:
        return None

    def check_dns(self, resolver=None):
        return None

    def call(self, prompt: str, schema: dict) -> dict:
        self.calls = self.calls + 1
        marker = "this source_chunk_id: "
        chunk_id = prompt.split(marker, 1)[1].split("\n", 1)[0].strip()
        source = prompt.rsplit("\n", 1)[-1]
        return {"raw_envelope": "{}", "raw_text": payload_for(source, chunk_id),
                "http_status": 200, "outcome": "returned", "request_seconds": 0.01,
                "usage": {"prompt_tokens": 120, "completion_tokens": 60}}


def make_plan() -> BackendPlan:
    return BackendPlan(redis_url="redis://localhost:6379/0", concurrency=2,
                       result_ttl_seconds=600, lock_ttl_seconds=60, chunk_count=10,
                       live_authorized=True, key_prefix="cleanpipe:expanded-source-v3:test0001",
                       providers=[ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None)],
                       breaker=BreakerPlan(3, 60.0), retry=RetryPlan(2, 0.01, 0.02))


def test_the_numbered_stages_compose(tmp_path, monkeypatch):
    chunks = make_chunks()
    kept_path = tmp_path / "chunks_kept.jsonl"
    records_path = tmp_path / "records.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    entities_path = tmp_path / "entities.json"
    nodes_path = tmp_path / "nodes.json"
    edges_path = tmp_path / "edges.json"
    corpus_path = tmp_path / "corpus.json"
    support.write_json(corpus_path, {"companies": COMPANIES})

    monkeypatch.setattr(filter_stage, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(filter_stage, "KEPT_PATH", kept_path)
    monkeypatch.setattr(filter_stage, "DROPPED_PATH", tmp_path / "chunks_dropped.jsonl")
    monkeypatch.setattr(filter_stage, "REPORT_PATH", tmp_path / "filter_report.json")
    support.write_jsonl(tmp_path / "chunks.jsonl", chunks)
    assert filter_stage.main([]) == 0
    kept = support.read_jsonl(kept_path)
    assert len(kept) == 3

    store = fakeredis.aioredis.FakeRedis(decode_responses=True)

    async def run_extraction():
        return await extract.run_stage(make_plan(), ONTOLOGY, kept, store,
                                       providers=[FakeProvider()],
                                       reports_root=tmp_path / "extraction",
                                       companies=COMPANIES, backend="redis")

    report, records = asyncio.run(run_extraction())
    support.write_jsonl(records_path, records)
    assert report["outcomes"]["accepted"] == 3
    assert len(records) == 3
    assert records[0]["company_name"] == "Microsoft"
    assert records[0]["period"] == "2026-06-30"

    monkeypatch.setattr(verify_stage, "RECORDS_PATH", records_path)
    monkeypatch.setattr(verify_stage, "CHUNKS_PATH", kept_path)
    monkeypatch.setattr(verify_stage, "VERIFIED_PATH", verified_path)
    monkeypatch.setattr(verify_stage, "REPORT_PATH", tmp_path / "verification_report.json")
    assert verify_stage.main([]) == 0
    verified = support.read_jsonl(verified_path)
    assert len(verified) == 3
    assert all(row["verification"]["passed"] for row in verified)

    monkeypatch.setattr(resolve_stage, "RECORDS_PATH", verified_path)
    monkeypatch.setattr(resolve_stage, "ENTITIES_PATH", entities_path)
    assert resolve_stage.main([]) == 0
    entities = support.read_json(entities_path)
    assert entities["counts"]["proposed_nodes"] == 2
    assert entities["counts"]["mentions"] == 6

    monkeypatch.setattr(graph_stage, "RECORDS_PATH", verified_path)
    monkeypatch.setattr(graph_stage, "ENTITIES_PATH", entities_path)
    monkeypatch.setattr(graph_stage, "NODES_PATH", nodes_path)
    monkeypatch.setattr(graph_stage, "EDGES_PATH", edges_path)
    monkeypatch.setattr(graph_stage, "PLAN_PATH", tmp_path / "neo4j_plan.json")
    monkeypatch.setattr(graph_stage.support, "CORPUS_CONFIG", corpus_path)
    assert graph_stage.main([]) == 0
    assert len(support.read_json(nodes_path)) == 2
    edges = support.read_json(edges_path)
    assert len(edges) == 3
    assert edges[0]["company"] == "MSFT"
    assert edges[0]["run_id"]

    monkeypatch.setattr(evaluate_stage, "CHUNKS_PATH", kept_path)
    monkeypatch.setattr(evaluate_stage, "RECORDS_PATH", verified_path)
    monkeypatch.setattr(evaluate_stage, "NODES_PATH", nodes_path)
    monkeypatch.setattr(evaluate_stage, "EDGES_PATH", edges_path)
    monkeypatch.setattr(evaluate_stage, "RUN_REPORT_PATH", tmp_path / "run_report.json")
    monkeypatch.setattr(evaluate_stage, "VERIFICATION_PATH", tmp_path / "verification_report.json")
    monkeypatch.setattr(evaluate_stage, "FILTER_REPORT_PATH", tmp_path / "filter_report.json")
    monkeypatch.setattr(evaluate_stage, "REPORT_JSON", tmp_path / "eval_report.json")
    monkeypatch.setattr(evaluate_stage, "REPORT_MARKDOWN", tmp_path / "eval_report.md")
    support.write_json(tmp_path / "run_report.json", {"schema_errors": {
        "schema_error_rate": 0.0, "schema_error_attempts": 0, "attempts": 3,
        "repair_rate": None, "by_problem": []}})
    assert evaluate_stage.main([]) == 0
    evaluation = support.read_json(tmp_path / "eval_report.json")
    assert evaluation["chunks_planned"] == 3
    assert evaluation["graph"]["status"] == "built"
    assert evaluation["graph"]["nodes"] == 2
    assert evaluation["metrics"]["quote_containment_rate"]["value"] == 1.0
    assert evaluation["metrics"]["entity_precision"]["value"] is None
    assert evaluation["verification"]["records_failed"] == 0
    assert evaluation["schema"]["schema_error_rate"] == 0.0
    assert evaluation["filter"]["chunks_dropped"] == 0
    asyncio.run(store.aclose())


def test_labels_make_the_same_run_scorable(tmp_path, monkeypatch):
    """A reviewed label file turns the same predictions into precision and recall."""
    chunks = make_chunks()
    labels = {}
    for chunk in chunks:
        labels[chunk["chunk_id"]] = {
            "reviewed": True, "source_hash": identity(chunk["text"]),
            "entities": [{"canonical_name": "Microsoft Corporation", "entity_type": "Company"},
                         {"canonical_name": "NVIDIA Corporation", "entity_type": "Company"}],
            "relationships": [{"source_entity": "Microsoft Corporation",
                               "target_entity": "NVIDIA Corporation",
                               "relationship_type": "COMPETES_WITH"}]}
    labels_path = tmp_path / "labels.json"
    support.write_json(labels_path, labels)
    records = []
    for chunk in chunks:
        raw = payload_for(chunk["text"], chunk["chunk_id"])
        payload = json.loads(raw)
        records.append({"chunk_id": chunk["chunk_id"], "source_hash": identity(chunk["text"]),
                        "accepted": True, "empty": False, "entities": payload["entities"],
                        "relationships": payload["relationships"], "raw_text": raw,
                        "latency_seconds": 0.5,
                        "verification": {"passed": True, "problems": []}})
    monkeypatch.setattr(evaluate_stage, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(evaluate_stage, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(evaluate_stage, "NODES_PATH", tmp_path / "nodes.json")
    monkeypatch.setattr(evaluate_stage, "EDGES_PATH", tmp_path / "edges.json")
    monkeypatch.setattr(evaluate_stage, "RUN_REPORT_PATH", tmp_path / "run_report.json")
    monkeypatch.setattr(evaluate_stage, "VERIFICATION_PATH", tmp_path / "verification.json")
    monkeypatch.setattr(evaluate_stage, "FILTER_REPORT_PATH", tmp_path / "filter.json")
    monkeypatch.setattr(evaluate_stage, "REPORT_JSON", tmp_path / "eval_report.json")
    monkeypatch.setattr(evaluate_stage, "REPORT_MARKDOWN", tmp_path / "eval_report.md")
    support.write_jsonl(tmp_path / "chunks.jsonl", chunks)
    support.write_jsonl(tmp_path / "records.jsonl", records)
    assert evaluate_stage.main(["--labels", str(labels_path)]) == 0
    evaluation = support.read_json(tmp_path / "eval_report.json")
    assert evaluation["metrics"]["entity_precision"]["value"] == 1.0
    assert evaluation["metrics"]["relationship_recall"]["value"] == 1.0
    assert evaluation["coverage"]["reviewed_labels"] == 3
