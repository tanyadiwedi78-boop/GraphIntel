"""Tests for the live link: the bundle, the router, the retrieval, and the citation check.

Everything runs offline. The provider call is a fake that returns text, so the two
things that matter are tested without a key: that a cited chunk id must be in the
evidence, and that with no model the page quotes a sentence instead of inventing one.
"""
import gzip
import json
from pathlib import Path

import pytest

from serve import answer, bundle as bundle_module, engine, router

CHUNKS = [
    {"chunk_id": "c1", "cik": "0000320193", "form": "10-K", "period": "2022-09-24",
     "filed": "2022-10-28", "item_id": "1A", "accession": "acc-1",
     "text": "Apple depends on a small number of suppliers. The Company faces supply "
             "chain risk from component shortages."},
    {"chunk_id": "c2", "cik": "0000789019", "form": "10-K", "period": "2022-06-30",
     "filed": "2022-07-28", "item_id": "1", "accession": "acc-2",
     "text": "Microsoft names Accenture and AT&T among its customers. Microsoft competes "
             "with Amazon in cloud services."},
    {"chunk_id": "c3", "cik": "0001045810", "form": "10-K", "period": "2022-01-30",
     "filed": "2022-02-25", "item_id": "1", "accession": "acc-3",
     "text": "NVIDIA competes with Advanced Micro Devices and Intel in graphics "
             "processors. Revenue for fiscal 2022 was 26,914 million."},
]

ENTITIES = [
    {"canonical_id": "apple", "canonical_name": "Apple", "entity_type": "Company",
     "aliases": ["Apple Inc."]},
    {"canonical_id": "microsoft", "canonical_name": "Microsoft", "entity_type": "Company",
     "aliases": ["Microsoft Corporation"]},
    {"canonical_id": "nvidia", "canonical_name": "NVIDIA", "entity_type": "Company",
     "aliases": []},
    {"canonical_id": "amd", "canonical_name": "Advanced Micro Devices",
     "entity_type": "Company", "aliases": ["AMD"]},
]

EDGES = [
    {"source_id": "nvidia", "target_id": "amd", "relationship_type": "COMPETES_WITH",
     "source_chunk_id": "c3", "evidence": "NVIDIA competes with Advanced Micro Devices "
     "and Intel in graphics processors.", "confidence": 0.9},
    {"source_id": "apple", "target_id": "supplier", "relationship_type": "DEPENDS_ON",
     "source_chunk_id": "c9", "evidence": "a citation the bundle cannot show",
     "confidence": 0.8},
]

NODES = bundle_module.normalise_nodes(ENTITIES)

VECTORS = {
    "model": "gemini-embedding-001",
    "vectors": {
        "c1": {"key": "k1", "values": [1.0, 0.0, 0.0, 0.0]},
        "c2": {"key": "k2", "values": [0.0, 1.0, 0.0, 0.0]},
        "c3": {"key": "k3", "values": [0.0, 0.0, 1.0, 0.0]},
    },
}

COMPANIES = {"companies": [{"name": "Apple", "ticker": "AAPL", "cik": "0000320193"},
                           {"name": "Microsoft", "ticker": "MSFT", "cik": "0000789019"},
                           {"name": "NVIDIA", "ticker": "NVDA", "cik": "0001045810"}]}


def write_fixture(tmp_path: Path, vectors: bool = True) -> dict:
    """A tiny corpus on disk: chunks, vectors, entities, edges and the company list."""
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(json.dumps(row) for row in CHUNKS) + "\n",
                           encoding="utf-8")
    vectors_path = tmp_path / "vectors.json"
    if vectors:
        vectors_path.write_text(json.dumps(VECTORS), encoding="utf-8")
    entities_path = tmp_path / "entities.json"
    entities_path.write_text(json.dumps(ENTITIES), encoding="utf-8")
    edges_path = tmp_path / "edges.json"
    edges_path.write_text(json.dumps(EDGES), encoding="utf-8")
    companies_path = tmp_path / "companies.json"
    companies_path.write_text(json.dumps(COMPANIES), encoding="utf-8")
    return {"chunks": chunks_path, "vectors": vectors_path, "entities": entities_path,
            "edges": edges_path, "companies": companies_path}


def build_bundle(tmp_path: Path, monkeypatch, vectors: bool = True) -> engine.Bundle:
    """Build the fixture bundle and load it the way the app loads a real one."""
    paths = write_fixture(tmp_path, vectors=vectors)
    monkeypatch.setattr(bundle_module, "COMPANIES_PATH", paths["companies"])
    monkeypatch.setattr(bundle_module, "GRAPH_SOURCES",
                        (("test", paths["entities"], paths["edges"]),))
    document = bundle_module.build(paths["chunks"], paths["vectors"], 2000)
    out = tmp_path / "bundle.json.gz"
    bundle_module.write_bundle(document, out)
    return engine.load(out)


def test_bundle_carries_text_vectors_and_only_citable_edges(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    summary = loaded.summary()
    assert summary["chunks"] == 3
    assert summary["chunks_with_vector"] == 3
    assert summary["nodes"] == 4
    # The edge whose chunk is not in the bundle cannot be cited, so it is dropped.
    assert summary["edges"] == 1
    assert loaded.by_id["c1"]["company"] == "Apple"
    assert loaded.citation("c3", "graph")["form"] == "10-K"


def test_bundle_without_vectors_still_loads(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch, vectors=False)
    assert loaded.summary()["chunks_with_vector"] == 0
    assert loaded.lexical_search("supply chain risk")[0][1] == "c1"


def test_route_takes_the_graph_for_two_named_companies():
    decision = router.route("Which companies do Apple and Microsoft both name as customers?",
                            NODES)
    assert decision["path"] == router.GRAPH
    assert {entity["name"] for entity in decision["entities"]} == {"Apple", "Microsoft"}
    assert "two entities" in decision["reason"]


def test_route_takes_the_passages_for_a_single_entity_lookup():
    decision = router.route("What does Apple say about supply chain risk?", NODES)
    assert decision["path"] == router.VECTOR
    assert "passage carries the words" in decision["reason"]


def test_route_takes_the_graph_for_a_relationship_question():
    decision = router.route("Who does NVIDIA compete with?", NODES)
    assert decision["path"] == router.GRAPH
    assert "compete" in decision["reason"]


def test_route_takes_both_when_one_entity_is_named_and_nothing_else_is_clear():
    decision = router.route("Tell me about Apple", NODES)
    assert decision["path"] == router.BOTH


def test_route_stays_on_the_passages_when_the_bundle_has_no_graph():
    decision = router.route("Who does NVIDIA compete with?", [])
    assert decision["path"] == router.VECTOR
    assert "no graph" in decision["reason"]


def test_route_does_not_match_a_name_inside_a_word():
    decision = router.route("What is the intelligence budget?", NODES)
    assert decision["entities"] == []


def test_vector_search_ranks_the_chunk_the_question_vector_points_at(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    found = loaded.vector_search([0.0, 0.0, 1.0, 0.0], top_k=3)
    assert found[0][1] == "c3"
    assert found[0][0] == pytest.approx(1.0)


def test_walk_follows_the_edge_from_a_named_node(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    walked = loaded.walk(["nvidia"])
    assert len(walked) == 1
    assert walked[0]["type"] == "COMPETES_WITH"
    assert "Advanced Micro Devices" in loaded.edge_line(walked[0])


def test_judge_accepts_an_id_that_was_in_the_evidence():
    verdict = answer.judge('{"answer": "NVIDIA names AMD.", "chunk_ids": ["c3"]}', ["c3"])
    assert verdict["status"] == "accepted"
    assert verdict["cited"] == ["c3"]


def test_judge_refuses_an_id_that_was_not_in_the_evidence():
    verdict = answer.judge('{"answer": "NVIDIA names AMD.", "chunk_ids": ["c9"]}', ["c3"])
    assert verdict["status"] == "refused"
    assert "c9" in verdict["reason"]


def test_judge_refuses_a_reply_that_is_not_json():
    verdict = answer.judge("NVIDIA names AMD.", ["c3"])
    assert verdict["status"] == "refused"


def test_judge_reports_nothing_found_when_no_chunk_is_cited():
    verdict = answer.judge('{"answer": "The filings do not say.", "chunk_ids": []}', ["c3"])
    assert verdict["status"] == "nothing_found"


def test_extractive_answer_quotes_the_nearest_passage_and_cites_it(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    collected = engine.collect(loaded, router.route("supply chain risk", loaded.nodes),
                               "supply chain risk", embed=None)
    quoted = answer.extractive(loaded, collected, "supply chain risk")
    assert quoted["status"] == "quoted"
    assert quoted["cited"] == ["c1"]
    assert "supply" in quoted["answer"].casefold()


def test_ask_quotes_instead_of_inventing_when_no_provider_has_a_key(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    collected = engine.collect(loaded, router.route("Who does NVIDIA compete with?",
                                                    loaded.nodes),
                               "Who does NVIDIA compete with?", embed=None)
    result = answer.ask("Who does NVIDIA compete with?", loaded, collected,
                        chain=[{"provider": "gemini", "model": "test-model"}], keys={})
    assert result["status"] == "quoted"
    assert result["cited"] == ["c3"]
    assert "no key" in result["reason"]


def test_ask_returns_the_model_answer_when_every_cited_id_is_in_the_evidence(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    collected = engine.collect(loaded, router.route("Who does NVIDIA compete with?",
                                                    loaded.nodes),
                               "Who does NVIDIA compete with?", embed=None)
    calls = []

    def fake_post(url, headers, body, timeout=90.0):
        calls.append(url)
        return {"candidates": [{"content": {"parts": [
            {"text": '{"answer": "NVIDIA names AMD.", "chunk_ids": ["c3"]}'}]}}]}

    result = answer.ask("Who does NVIDIA compete with?", loaded, collected,
                        chain=[{"provider": "gemini", "model": "test-model"}],
                        post=fake_post, keys={"gemini": "test-key"})
    assert result["status"] == "accepted"
    assert result["model"] == "gemini/test-model"
    assert result["cited"] == ["c3"]
    assert calls and "test-model" in calls[0]


def test_ask_moves_to_the_next_provider_when_the_first_one_fails(tmp_path, monkeypatch):
    loaded = build_bundle(tmp_path, monkeypatch)
    collected = engine.collect(loaded, router.route("Who does NVIDIA compete with?",
                                                    loaded.nodes),
                               "Who does NVIDIA compete with?", embed=None)
    seen = []

    def fake_post(url, headers, body, timeout=90.0):
        seen.append(url)
        if len(seen) == 1:
            raise ValueError("http 503: the model is busy")
        return {"choices": [{"message": {"content":
                '{"answer": "NVIDIA names AMD.", "chunk_ids": ["c3"]}'}}]}

    chain = [{"provider": "gemini", "model": "first"},
             {"provider": "openrouter", "model": "second"}]
    result = answer.ask("Who does NVIDIA compete with?", loaded, collected, chain=chain,
                        post=fake_post, keys={"gemini": "k1", "openrouter": "k2"})
    assert result["status"] == "accepted"
    assert result["model"] == "openrouter/second"


def test_page_and_ask_route_work_with_no_key(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from serve import app as serve_app

    loaded = build_bundle(tmp_path, monkeypatch)
    monkeypatch.setenv("BUNDLE_PATH", loaded.path)
    monkeypatch.setattr(serve_app, "STATE",
                        {"bundle": loaded, "problem": "", "chain": [], "asked": 0})
    client = TestClient(serve_app.app)

    page = client.get("/")
    assert page.status_code == 200
    assert "GraphIntel" in page.text

    health = client.get("/healthz").json()
    assert health["ok"] is True
    assert health["bundle"]["chunks"] == 3

    asked = client.post("/ask", json={"question": "Who does NVIDIA compete with?"})
    assert asked.status_code == 200
    body = asked.json()
    assert body["path"] == router.GRAPH
    assert body["status"] == "quoted"
    assert body["citations"][0]["chunk_id"] == "c3"
    assert body["latency_ms"] >= 0


def test_ask_route_refuses_a_question_that_is_too_short(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from serve import app as serve_app

    loaded = build_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(serve_app, "STATE",
                        {"bundle": loaded, "problem": "", "chain": [], "asked": 0})
    client = TestClient(serve_app.app)
    assert client.post("/ask", json={"question": "a"}).status_code == 400


def test_space_folder_holds_the_app_the_bundle_and_a_chain(tmp_path, monkeypatch):
    from serve import build_space

    loaded = build_bundle(tmp_path, monkeypatch)
    built = build_space.build_folder(Path(loaded.path), tmp_path / "space")
    folder = Path(built["folder"])
    assert (folder / "Dockerfile").exists()
    assert (folder / "serve" / "app.py").exists()
    assert (folder / "serve" / "page" / "index.html").exists()
    assert (folder / "serve" / "artifacts" / "bundle.json.gz").exists()
    assert (folder / "README.md").read_text(encoding="utf-8").startswith("---")
    document = json.loads(gzip.decompress(
        (folder / "serve" / "artifacts" / "bundle.json.gz").read_bytes()).decode("utf-8"))
    assert document["counts"]["chunks"] == 3
