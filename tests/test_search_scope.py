"""Offline tests for the one corpus both answer paths search."""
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
    module_name = "scope_step_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


agent = load_step("06_agent.py")


def chunks_fixture() -> dict:
    """Three chunks, as stage 01 would write them."""
    return {"c1": {"chunk_id": "c1", "text": "the first chunk", "doc_id": "d1", "chunk_index": 0},
            "c2": {"chunk_id": "c2", "text": "the second chunk", "doc_id": "d1", "chunk_index": 1},
            "c3": {"chunk_id": "c3", "text": "another company entirely", "doc_id": "d2",
                   "chunk_index": 0}}


def write_embeddings(tmp_path: Path, chunk_ids: list) -> Path:
    """An embeddings file in the shape stage 09 writes."""
    path = tmp_path / "chunk_embeddings.json"
    path.write_text(json.dumps({"model": "gemini-embedding-001",
                                "vectors": {chunk_id: {"key": "k-" + chunk_id,
                                                       "values": [1.0, 0.0]}
                                            for chunk_id in chunk_ids}}),
                    encoding="utf-8")
    return path


def fake_encoder(texts):
    """A stand-in for the local model: one vector per text."""
    return [[1.0, 0.0] for _ in texts]


def test_the_search_corpus_is_only_the_chunks_with_an_embedding(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    embeddings = write_embeddings(tmp_path, ["c1"])
    searcher = agent.build_searcher(chunks_fixture(), embeddings)
    assert sorted(searcher["chunks"]) == ["c1"]
    assert searcher["embedded"] == 1
    assert searcher["total"] == 3


def test_the_scope_line_names_the_counts_and_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    embeddings = write_embeddings(tmp_path, ["c1", "c2"])
    line = agent.scope_line(agent.build_searcher(chunks_fixture(), embeddings))
    assert "2 of 3 chunks" in line
    assert str(embeddings) in line


def test_no_embeddings_means_no_search_and_no_fallback_to_the_full_file(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    embeddings = write_embeddings(tmp_path, [])
    searcher = agent.build_searcher(chunks_fixture(), embeddings)
    assert searcher["chunks"] == {}
    result = agent.tool_vector_search({"query": "anything"}, searcher)
    assert result["chunk_ids"] == []
    assert "step 09" in result["note"]


def test_a_missing_embeddings_file_is_not_a_fallback_to_every_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    searcher = agent.build_searcher(chunks_fixture(), tmp_path / "absent.json")
    assert searcher["chunks"] == {}
    assert "step 09" in str(searcher["reason"])


def test_a_chunk_without_an_embedding_is_reported_as_outside_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    embeddings = write_embeddings(tmp_path, ["c1"])
    chunks = chunks_fixture()
    searcher = agent.build_searcher(chunks, embeddings)
    tools = agent.build_tools(chunks, agent.graph_index([], []), searcher)
    result = tools["fetch_chunk"]({"chunk_id": "c3"})
    assert result["text"] == ""
    assert "has no embedding" in result["note"]


def test_a_chunk_inside_the_run_is_read_normally(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    chunks = chunks_fixture()
    searcher = agent.build_searcher(chunks, write_embeddings(tmp_path, ["c1"]))
    tools = agent.build_tools(chunks, agent.graph_index([], []), searcher)
    result = tools["fetch_chunk"]({"chunk_id": "c1"})
    assert "the first chunk" in result["text"]


def test_vector_search_searches_only_the_embedded_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    chunks = chunks_fixture()
    searcher = agent.build_searcher(chunks, write_embeddings(tmp_path, ["c1"]))
    result = agent.tool_vector_search({"query": "anything", "top": 3}, searcher)
    assert result["chunk_ids"] == ["c1"]
    assert "searched 1 chunk" in result["note"]


def test_a_problem_is_reported_when_no_chunk_has_an_embedding(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "load_encoder", lambda: (fake_encoder, ""))
    searcher = agent.build_searcher(chunks_fixture(), write_embeddings(tmp_path, []))
    problems = agent.index_problems(chunks_fixture(), [], searcher)
    assert any("step 09" in problem for problem in problems)
