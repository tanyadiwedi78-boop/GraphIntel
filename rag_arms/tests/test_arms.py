"""Tests for the arms: every arm builds, the contract holds, and two arms never call a model.

Everything here runs offline. The embedder, the model client and the reranker are fakes.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

from rag_arms.answering.answer import Answer, ModelReply, answer_from_table_rows, check_gate
from rag_arms.config import Settings, load_config
from rag_arms.corpus.index import Chunk, ChunkIndex, RetrievedChunk, tokenise
from rag_arms.retrieval.arms import (
    ARM_NAMES,
    ClosedBookArm,
    Resources,
    build_arm,
    list_arms,
    read_graph_edges,
    read_table_rows,
)

VOCABULARY = ["revenue", "apple", "risk", "china", "supply", "million", "2022"]

QUESTION = "What was Apple revenue in 2022?"


class FixedEmbedder:
    """A stand-in for the embedding model: counts of a fixed vocabulary, normalised."""

    def __init__(self, vocabulary: Sequence[str]) -> None:
        self.vocabulary = list(vocabulary)

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            vectors.append(self.embed_one(text))
        return vectors

    def embed_one(self, text: str) -> List[float]:
        tokens = tokenise(text)
        vector: List[float] = []
        for term in self.vocabulary:
            count = 0
            for token in tokens:
                if token == term:
                    count += 1
            vector.append(float(count))
        total = 0.0
        for value in vector:
            total += value * value
        norm = math.sqrt(total)
        if norm == 0.0:
            return vector
        normalised: List[float] = []
        for value in vector:
            normalised.append(value / norm)
        return normalised

    def dimension(self) -> int:
        return len(self.vocabulary)


class ExplodingEmbedder(FixedEmbedder):
    """An embedder that fails the test if anything asks it to embed."""

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        raise AssertionError("this arm must not embed anything")

    def embed_one(self, text: str) -> List[float]:
        raise AssertionError("this arm must not embed anything")


class FakeClient:
    """A model client that answers from a canned reply and records every prompt."""

    def __init__(self) -> None:
        self.prompts: List[str] = []

    def ask(self, prompt: str) -> ModelReply:
        self.prompts.append(prompt)
        if "Rewrite the question" in prompt:
            return ModelReply(text='{"question": "apple revenue 2022"}', tokens_in=5, tokens_out=3, latency_ms=1.0, error="")
        reply = (
            '{"answer": "Apple revenue was 394328 million dollars.", '
            '"citations": [{"chunk_id": "c1", "quote": "Apple revenue was 394328 million dollars."}], '
            '"refused": false, "reason": ""}'
        )
        return ModelReply(text=reply, tokens_in=20, tokens_out=10, latency_ms=2.0, error="")


class FakeReranker:
    """A stand-in for the cross-encoder: more shared words means a higher score."""

    def score(self, question_text: str, texts: Sequence[str]) -> List[float]:
        query = tokenise(question_text)
        scores: List[float] = []
        for text in texts:
            tokens = tokenise(text)
            shared = 0
            for token in query:
                if token in tokens:
                    shared += 1
            scores.append(float(shared))
        return scores


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Path:
    """Write rows as JSONL."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def small_index(tmp_path: Path) -> ChunkIndex:
    """Four chunks, enough for dense, word, table and graph to disagree a little."""
    settings = load_config()
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [
            {"chunk_id": "c1", "ticker": "AAPL", "text": "Apple revenue was 394328 million dollars in 2022."},
            {"chunk_id": "c2", "ticker": "AAPL", "text": "Apple faces risk in china supply chains."},
            {"chunk_id": "c3", "ticker": "MSFT", "text": "Microsoft revenue came from cloud services."},
            {"chunk_id": "c4", "ticker": "NVDA", "text": "Nvidia supply was limited by one supplier."},
        ],
    )
    settings = replace(settings, corpus_path=corpus_path)
    chunks: List[Chunk] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            chunks.append(Chunk(chunk_id=row["chunk_id"], text=row["text"], company=row["ticker"]))

    index = ChunkIndex()
    index.build(chunks, settings, FixedEmbedder(VOCABULARY))
    return index


def small_resources(tmp_path: Path, client: Any = None, embedder: Any = None, edges: Any = None) -> Resources:
    """Resources over the four test chunks, with a table row and one edge."""
    settings = load_config()
    settings = replace(settings, corpus_path=tmp_path / "chunks.jsonl")
    table_rows = [
        {"company": "AAPL", "company_name": "Apple", "metric": "revenue", "value": "394328", "chunk_id": "c1"},
        {"company": "MSFT", "company_name": "Microsoft", "metric": "revenue", "value": "198270", "chunk_id": "c3"},
    ]
    graph_edges: Dict[str, List[str]] = {"c1": ["c2"]} if edges is None else edges
    return Resources(
        settings=settings,
        index=small_index(tmp_path),
        embedder=embedder if embedder is not None else FixedEmbedder(VOCABULARY),
        client=client if client is not None else FakeClient(),
        answer_prompt=settings.answer_prompt,
        rewrite_prompt=settings.rewrite_prompt,
        table_rows=table_rows,
        edges=graph_edges,
        reranker=FakeReranker(),
    )


def test_the_config_lists_the_nine_arms() -> None:
    settings = load_config()
    assert list_arms(settings) == ARM_NAMES
    assert len(ARM_NAMES) == 9


def test_the_answer_model_is_gemini_direct() -> None:
    """One client, pointed at Gemini's OpenAI-compatible endpoint, with a price on file."""
    settings = load_config()
    assert settings.answer_model == "gemini-3.1-flash-lite"
    assert settings.api_key_env == "GEMINI_API_KEY"
    assert settings.answer_endpoint == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert settings.answer_model in settings.prices
    price = settings.prices[settings.answer_model]
    assert price["input_per_million"] > 0.0
    assert price["output_per_million"] > 0.0


def test_every_arm_builds_and_holds_the_contract(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    for name in ARM_NAMES:
        retriever = build_arm(name, settings, resources)
        results = retriever.retrieve(QUESTION)
        assert len(results) <= settings.top_k, name
        chunk_ids: List[str] = []
        for position, result in enumerate(results, start=1):
            chunk_ids.append(result.chunk_id)
            assert result.rank == position
        assert len(set(chunk_ids)) == len(chunk_ids), name
        for position in range(1, len(results)):
            assert results[position - 1].score >= results[position].score, name
        assert retriever.describe().startswith(name)


def test_an_unknown_arm_name_fails_clearly(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    try:
        build_arm("no_such_arm", settings, resources)
    except ValueError as error:
        assert "no_such_arm" in str(error)
        return
    raise AssertionError("an unknown arm should raise ValueError")


def test_closed_book_returns_nothing(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    arm = build_arm("closed_book", settings, resources)
    assert isinstance(arm, ClosedBookArm)
    assert arm.retrieve(QUESTION) == []


def test_hybrid_holds_both_parents_results(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    hybrid = build_arm("hybrid", settings, resources)
    dense = build_arm("vector_top5", settings, resources)
    sparse = build_arm("word_only", settings, resources)

    fused = hybrid.retrieve(QUESTION)
    fused_ids: List[str] = []
    for chunk in fused:
        fused_ids.append(chunk.chunk_id)

    for parent in (dense, sparse):
        for chunk in parent.retrieve(QUESTION):
            assert chunk.chunk_id in fused_ids


def test_word_arm_never_embeds(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path, embedder=ExplodingEmbedder(VOCABULARY))
    arm = build_arm("word_only", settings, resources)
    results = arm.retrieve("china supply")
    assert len(results) >= 1
    assert results[0].chunk_id == "c2"


def test_table_arm_answers_a_numeric_question_with_no_model_call(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path, client=None)
    arm = build_arm("table_lookup", settings, resources)
    assert arm.uses_model is False

    results = arm.retrieve(QUESTION)
    assert len(results) == 1
    assert results[0].chunk_id == "c1"

    answer: Answer = answer_from_table_rows(QUESTION, results)
    assert answer.refused is False
    assert answer.tokens_in == 0
    assert answer.tokens_out == 0
    assert answer.grounded is True
    gate = check_gate(answer.citations, results)
    assert gate.grounded is True


def test_table_arm_detects_company_and_metric(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    arm = build_arm("table_lookup", settings, resources)
    assert arm.detect_company("How did MSFT revenue move?") == "MSFT"
    assert arm.detect_metric("How did MSFT revenue move?") == "revenue"
    assert arm.match_rows("How did MSFT revenue move?")[0]["chunk_id"] == "c3"


def test_table_arm_falls_back_to_search_when_no_row_matches(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    arm = build_arm("table_lookup", settings, resources)
    results = arm.retrieve("What did the filing say about risk in china?")
    assert len(results) >= 1
    assert results[0].chunk_id == "c2"


def test_graph_arm_adds_a_neighbour(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path, edges={"c1": ["c2"]})
    arm = build_arm("graph", settings, resources)
    results = arm.retrieve(QUESTION)
    chunk_ids: List[str] = []
    for chunk in results:
        chunk_ids.append(chunk.chunk_id)
    assert "c1" in chunk_ids
    assert "c2" in chunk_ids


def test_graph_arm_without_an_edge_file_degrades_to_search(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path, edges={})
    arm = build_arm("graph", settings, resources)
    vector = build_arm("vector_top5", settings, resources)
    graph_ids: List[str] = []
    for chunk in arm.retrieve(QUESTION):
        graph_ids.append(chunk.chunk_id)
    vector_ids: List[str] = []
    for chunk in vector.retrieve(QUESTION):
        vector_ids.append(chunk.chunk_id)
    assert graph_ids == vector_ids


def test_rewritten_arm_calls_the_model_once_and_searches_the_rewrite(tmp_path: Path) -> None:
    settings = load_config()
    client = FakeClient()
    resources = small_resources(tmp_path, client=client)
    arm = build_arm("rewritten", settings, resources)
    results = arm.retrieve(QUESTION)
    assert len(client.prompts) == 1
    assert "Rewrite the question" in client.prompts[0]
    assert len(results) >= 1
    assert arm.last_rewrite_tokens == 8


def test_reranked_arm_keeps_the_configured_number(tmp_path: Path) -> None:
    settings = load_config()
    resources = small_resources(tmp_path)
    arm = build_arm("reranked", settings, resources)
    results = arm.retrieve(QUESTION)
    assert len(results) <= settings.rerank_keep
    assert results[0].chunk_id == "c1"


def test_read_table_rows_and_edges_tolerate_missing_files(tmp_path: Path) -> None:
    assert read_table_rows(tmp_path / "no-rows.jsonl") == []
    assert read_graph_edges(tmp_path / "no-edges.jsonl") == {}


def test_read_graph_edges_makes_every_edge_two_way(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "edges.jsonl", [{"source_chunk_id": "c1", "target_chunk_id": "c2"}])
    edges = read_graph_edges(path)
    assert edges["c1"] == ["c2"]
    assert edges["c2"] == ["c1"]
