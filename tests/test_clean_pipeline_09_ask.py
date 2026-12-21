"""Offline tests for stage 09: both paths answer, cite their evidence, and fail loudly."""
from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import embed, support
from tests import clean_pipeline_ask_fixture as fixture
from tests.pipeline_stage_loader import load_stage

stage = load_stage("09_ask.py")

QUESTION = "Which company does Microsoft compete with?"


def point_at_fixture(monkeypatch, tmp_path) -> dict:
    """Send every file this stage reads at the fixture corpus, not at her data folder."""
    paths = fixture.write_fixture(tmp_path)
    monkeypatch.setattr(stage, "CHUNKS_PATH", paths["chunks"])
    monkeypatch.setattr(stage, "RECORDS_PATH", paths["records"])
    monkeypatch.setattr(stage, "NODES_PATH", paths["nodes"])
    monkeypatch.setattr(stage, "EDGES_PATH", paths["edges"])
    monkeypatch.setattr(stage, "VECTORS_PATH", paths["vectors"])
    monkeypatch.setattr(stage, "VECTORS_META_PATH", paths["vectors_meta"])
    return paths


def settings_for(temperature: float = 0.0) -> dict:
    """The answer settings both paths report, so a result carries the model and temperature."""
    return {"provider": "gemini", "model": "fake-model", "temperature": temperature,
            "k": 5, "embedder": "test:fake", "vectors": 3, "chunks": 3, "nodes": 4,
            "edges": 2, "graph": "built"}


def context_for(stage_paths: dict, k: int = 5, temperature: float = 0.0) -> dict:
    """The per-run context both paths read, built from the fixture files."""
    chunks = support.read_jsonl(stage_paths["chunks"])
    records = support.read_jsonl(stage_paths["records"])
    vector_store = embed.chunk_vectors(chunks, fixture.fake_embedder, "test:fake",
                                      stage_paths["vectors"], stage_paths["vectors_meta"])
    return {"nodes": support.read_json(stage_paths["nodes"]),
            "edges": support.read_json(stage_paths["edges"]),
            "records": stage.records_by_chunk(records), "has_graph": True,
            "chunks": chunks, "vectors": vector_store["vectors"],
            "embedder": fixture.fake_embedder, "embedder_name": "test:fake",
            "settings": settings_for(temperature)}


def answerer_citing(answer: str, evidence_id: str):
    """A fake model that answers and cites one id it was given."""
    def reply(prompt: str) -> dict:
        return {"raw_text": json.dumps({"answer": answer, "evidence_ids": [evidence_id],
                                        "insufficient_evidence": False}),
                "usage": {"promptTokenCount": 120, "candidatesTokenCount": 8}}
    return reply


def answerer_citing_first_line(answer: str):
    """A fake model that cites whatever evidence line it was shown first."""
    def reply(prompt: str) -> dict:
        ids = re.findall(r"^\[([^\]]+)\] ", prompt, re.MULTILINE)
        cited = [ids[0]] if ids else []
        return {"raw_text": json.dumps({"answer": answer, "evidence_ids": cited,
                                        "insufficient_evidence": False}),
                "usage": {"promptTokenCount": 120, "candidatesTokenCount": 8}}
    return reply


def test_matched_nodes_finds_a_name_and_an_alias(monkeypatch, tmp_path):
    point_at_fixture(monkeypatch, tmp_path)
    nodes = support.read_json(tmp_path / "nodes.json")
    matched = stage.matched_nodes("What does Advanced Micro Devices say?", nodes)
    assert [node["name"] for node in matched] == ["Advanced Micro Devices"]


def test_a_name_inside_another_word_is_not_a_match(monkeypatch, tmp_path):
    point_at_fixture(monkeypatch, tmp_path)
    nodes = support.read_json(tmp_path / "nodes.json")
    assert stage.matched_nodes("Is Microsoftware a company?", nodes) == []


def test_walk_reaches_two_hops_and_no_further():
    edges = [{"id": "e1", "source_id": "a", "target_id": "b"},
             {"id": "e2", "source_id": "b", "target_id": "c"},
             {"id": "e3", "source_id": "c", "target_id": "d"}]
    walked = stage.walk(edges, ["a"], 2)
    assert [item["edge"]["id"] for item in walked["edges"]] == ["e1", "e2"]
    assert walked["hops_used"] == 2
    assert "d" not in walked["node_ids"]


def test_graph_evidence_is_only_cited_sentences(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    found = stage.graph_evidence(QUESTION, context["nodes"], context["edges"],
                                 context["records"], 5)
    cited = set()
    for record in context["records"].values():
        for entity in record["entities"]:
            cited.add(entity["evidence"])
        for edge in record["relationships"]:
            cited.add(edge["evidence"])
    assert found["status"] == "ok"
    assert found["lines"]
    for line in found["lines"]:
        assert line["text"] in cited
    assert found["hops_used"] == 1


def test_graph_evidence_is_capped_at_k(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    found = stage.graph_evidence(QUESTION, context["nodes"], context["edges"],
                                 context["records"], 1)
    assert len(found["lines"]) == 1


def test_evidence_ids_are_unique_across_two_seed_nodes(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    found = stage.graph_evidence("Microsoft and NVIDIA in the same market", context["nodes"],
                                 context["edges"], context["records"], 6)
    ids = [line["id"] for line in found["lines"]]
    assert len(ids) == len(set(ids))


def test_graph_path_says_it_has_no_graph(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(stage, "NODES_PATH", tmp_path / "missing_nodes.json")
    monkeypatch.setattr(stage, "EDGES_PATH", tmp_path / "missing_edges.json")
    context = context_for(paths)
    context["has_graph"] = False
    result = stage.graph_path(QUESTION, context, 5, answerer_citing("NVIDIA", "chunk-1#E0"))
    assert result["status"] == "no graph"
    assert "07_build_graph.py" in result["reason"]
    assert result["answer"] is None
    assert result["evidence"] == []


def test_graph_path_answers_with_the_ids_it_used(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    found = stage.graph_evidence(QUESTION, context["nodes"], context["edges"],
                                 context["records"], 5)
    first_id = found["lines"][0]["id"]
    result = stage.graph_path(QUESTION, context, 5, answerer_citing("NVIDIA", first_id))
    assert result["status"] == "answered"
    assert result["answer"] == "NVIDIA"
    assert result["cited_ids"] == [first_id]
    assert result["usage"] == {"input": 120, "output": 8}


def test_a_provider_error_is_kept_not_raised(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)

    def broken(prompt: str) -> dict:
        raise ValueError("provider key missing; no request sent")

    result = stage.graph_path(QUESTION, context, 5, broken)
    assert result["status"] == "error"
    assert "key missing" in result["error"]


def test_a_question_naming_no_node_reports_no_entity(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    result = stage.graph_path("Who makes the fastest train?", context, 5,
                              answerer_citing("no idea", "chunk-1#E0"))
    assert result["status"] == "no evidence"
    assert "no node name" in result["reason"]


def test_parse_answer_rejects_text_without_json():
    with pytest.raises(ValueError):
        stage.parse_answer("NVIDIA is the answer.")


def test_parse_answer_requires_evidence_ids():
    with pytest.raises(ValueError):
        stage.parse_answer(json.dumps({"answer": "NVIDIA"}))


def test_token_counts_reads_both_provider_shapes():
    gemini = stage.token_counts({"promptTokenCount": 30, "candidatesTokenCount": 4})
    openai = stage.token_counts({"prompt_tokens": 30, "completion_tokens": 4})
    assert gemini == {"input": 30, "output": 4}
    assert openai == {"input": 30, "output": 4}
    assert stage.token_counts(None) == {"input": None, "output": None}


def test_vector_cache_is_reused_on_the_second_run(tmp_path):
    calls = []

    def counting_embedder(texts):
        calls.append(len(texts))
        return fixture.fake_embedder(texts)

    chunks = fixture.chunks()
    first = embed.chunk_vectors(chunks, counting_embedder, "test:fake",
                                tmp_path / "vectors.jsonl", tmp_path / "meta.json")
    second = embed.chunk_vectors(chunks, counting_embedder, "test:fake",
                                 tmp_path / "vectors.jsonl", tmp_path / "meta.json")
    assert first["reused"] is False
    assert second["reused"] is True
    assert calls == [3]
    assert second["meta"]["embedder"] == "test:fake"
    assert second["meta"]["count"] == 3


def test_a_changed_chunk_text_is_embedded_again(tmp_path):
    calls = []

    def counting_embedder(texts):
        calls.append(len(texts))
        return fixture.fake_embedder(texts)

    chunks = fixture.chunks()
    embed.chunk_vectors(chunks, counting_embedder, "test:fake",
                        tmp_path / "vectors.jsonl", tmp_path / "meta.json")
    edited = fixture.chunks()
    edited[0]["text"] = edited[0]["text"] + " Edited."
    embed.chunk_vectors(edited, counting_embedder, "test:fake",
                        tmp_path / "vectors.jsonl", tmp_path / "meta.json")
    assert calls == [3, 3]


def test_top_chunks_puts_the_closest_chunk_first():
    chunks = fixture.chunks()
    vectors = []
    for chunk, vector in zip(chunks, fixture.fake_embedder([row["text"] for row in chunks])):
        vectors.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "vector": vector})
    question = fixture.fake_embedder([QUESTION])[0]
    ranked = embed.top_chunks(question, vectors, 2)
    assert len(ranked) == 2
    assert ranked[0]["chunk_id"] == "chunk-1"


def test_vector_path_answers_from_the_closest_chunk(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)
    result = stage.vector_path(QUESTION, context, 1, answerer_citing_first_line("NVIDIA"))
    assert result["status"] == "answered"
    assert result["evidence"][0]["chunk_id"] == "chunk-1"
    assert result["cited_ids"] == ["chunk-1#chunk"]


def test_the_client_puts_the_temperature_in_the_request():
    from app.extraction.providers import JSONProvider
    gemini = JSONProvider("gemini", "fake-model", 100, temperature=0)
    groq = JSONProvider("groq", "vendor/model:free", 100, temperature=0)
    assert gemini.body("prompt", {})["generationConfig"]["temperature"] == 0
    assert groq.body("prompt", {})["temperature"] == 0
    assert "temperature" not in JSONProvider("gemini", "fake-model", 100).body("prompt", {})[
        "generationConfig"]


def test_both_paths_carry_the_same_temperature(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths, temperature=0.0)
    graph = stage.graph_path(QUESTION, context, 5, answerer_citing("NVIDIA", "chunk-1#E0"))
    vector = stage.vector_path(QUESTION, context, 5, answerer_citing("NVIDIA", "chunk-1#chunk"))
    assert graph["temperature"] == vector["temperature"] == 0.0
    assert graph["model"] == vector["model"] == "fake-model"
    assert graph["temperature_status"] == vector["temperature_status"] == "accepted without error"


def test_a_provider_that_rejects_the_temperature_is_recorded(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)

    def refusing(prompt: str) -> dict:
        raise stage.CallFailure("http_failure", 400, message="temperature is not supported")

    result = stage.graph_path(QUESTION, context, 5, refusing)
    assert result["status"] == "error"
    assert result["temperature_status"].startswith("rejected")
    assert "temperature is not supported" in result["temperature_status"]


def test_a_failed_call_does_not_claim_the_temperature_was_honoured(monkeypatch, tmp_path):
    paths = point_at_fixture(monkeypatch, tmp_path)
    context = context_for(paths)

    def broken(prompt: str) -> dict:
        raise ValueError("provider key missing; no request sent")

    result = stage.graph_path(QUESTION, context, 5, broken)
    assert result["temperature_status"].startswith("not confirmed")


def test_the_fallback_embedder_needs_a_model_id_from_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config = {"local_model": "", "gemini_fallback_model": "", "batch_size": 20}
    with pytest.raises(SystemExit) as stopped:
        embed.resolve_embedder("auto", config)
    assert "pipeline/ask.json" in str(stopped.value)
