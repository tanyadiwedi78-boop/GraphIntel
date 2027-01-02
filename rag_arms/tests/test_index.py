"""Tests for the index: windows, dense search, word search, the fingerprint.

Everything here runs offline. The embedding model is replaced by FixedEmbedder,
so no download and no network is needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

from rag_arms.config import Settings, load_config
from rag_arms.corpus.index import Chunk, ChunkIndex, file_fingerprint, split_into_windows, tokenise

VOCABULARY = ["revenue", "apple", "risk", "china", "supply", "million"]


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


def write_corpus(path: Path, rows: List[Dict[str, Any]]) -> Path:
    """A small chunks.jsonl in the shape the real corpus uses."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def small_settings(tmp_path: Path) -> Settings:
    """The real config, with the corpus pointed at a temporary file."""
    settings = load_config()
    corpus_path = write_corpus(
        tmp_path / "chunks.jsonl",
        [
            {"chunk_id": "c1", "ticker": "AAPL", "form": "10-K", "item_id": "7",
             "text": "Apple revenue was 394328 million dollars."},
            {"chunk_id": "c2", "ticker": "AAPL", "form": "10-K", "item_id": "1A",
             "text": "Apple faces risk in china supply."},
            {"chunk_id": "c3", "ticker": "MSFT", "form": "10-K", "item_id": "7",
             "text": "Microsoft revenue came from cloud."},
        ],
    )
    return replace(settings, corpus_path=corpus_path)


def build_index(tmp_path: Path) -> ChunkIndex:
    """An index over the three test chunks."""
    settings = small_settings(tmp_path)
    chunks = [
        Chunk(chunk_id="c1", text="Apple revenue was 394328 million dollars.", company="AAPL", form="10-K", section="7"),
        Chunk(chunk_id="c2", text="Apple faces risk in china supply.", company="AAPL", form="10-K", section="1A"),
        Chunk(chunk_id="c3", text="Microsoft revenue came from cloud.", company="MSFT", form="10-K", section="7"),
    ]
    index = ChunkIndex()
    index.build(chunks, settings, FixedEmbedder(VOCABULARY))
    return index


def test_a_window_never_exceeds_the_budget(tmp_path: Path) -> None:
    settings = small_settings(tmp_path)
    long_text = " ".join(["word"] * 600)
    chunk = Chunk(chunk_id="long", text=long_text)
    windows = split_into_windows(chunk, settings.window_tokens, settings.overlap_tokens)
    assert len(windows) > 1
    for window in windows:
        assert len(window.text.split()) <= settings.window_tokens


def test_every_word_lands_in_some_window(tmp_path: Path) -> None:
    settings = small_settings(tmp_path)
    words: List[str] = []
    for number in range(520):
        words.append(f"w{number}")
    chunk = Chunk(chunk_id="long", text=" ".join(words))
    windows = split_into_windows(chunk, settings.window_tokens, settings.overlap_tokens)

    covered: Dict[str, bool] = {}
    for window in windows:
        for word in window.text.split():
            covered[word] = True
    for word in words:
        assert word in covered


def test_windows_overlap(tmp_path: Path) -> None:
    settings = small_settings(tmp_path)
    chunk = Chunk(chunk_id="long", text=" ".join(["word"] * 400))
    windows = split_into_windows(chunk, settings.window_tokens, settings.overlap_tokens)
    first = windows[0].text.split()
    second = windows[1].text.split()
    tail = first[-settings.overlap_tokens :]
    assert second[: settings.overlap_tokens] == tail


def test_dense_search_returns_best_first_one_result_per_chunk(tmp_path: Path) -> None:
    index = build_index(tmp_path)
    embedder = FixedEmbedder(VOCABULARY)
    query = embedder.embed_one("apple revenue million")
    results = index.search_dense(query, 5)

    assert len(results) == 3
    chunk_ids = [result.chunk_id for result in results]
    assert len(set(chunk_ids)) == len(chunk_ids)
    assert results[0].chunk_id == "c1"
    for position in range(1, len(results)):
        assert results[position - 1].score >= results[position].score
    for position, result in enumerate(results, start=1):
        assert result.rank == position


def test_dense_search_respects_top_k(tmp_path: Path) -> None:
    index = build_index(tmp_path)
    embedder = FixedEmbedder(VOCABULARY)
    query = embedder.embed_one("revenue")
    results = index.search_dense(query, 1)
    assert len(results) == 1


def test_word_search_finds_an_exact_token(tmp_path: Path) -> None:
    index = build_index(tmp_path)
    results = index.search_words("china", 5)
    assert len(results) >= 1
    assert results[0].chunk_id == "c2"


def test_word_search_ignores_a_word_that_is_not_there(tmp_path: Path) -> None:
    index = build_index(tmp_path)
    results = index.search_words("banana", 5)
    assert results == []


def test_fingerprint_changes_when_the_file_changes(tmp_path: Path) -> None:
    path = write_corpus(tmp_path / "fingerprint.jsonl", [{"chunk_id": "a", "text": "one"}])
    first = file_fingerprint(path)
    write_corpus(path, [{"chunk_id": "a", "text": "one"}, {"chunk_id": "b", "text": "two"}])
    second = file_fingerprint(path)
    assert first["sha256"] != second["sha256"]
    assert first["rows"] == 1
    assert second["rows"] == 2


def test_index_fingerprint_is_the_corpus_it_was_built_from(tmp_path: Path) -> None:
    settings = small_settings(tmp_path)
    index = build_index(tmp_path)
    assert index.fingerprint()["sha256"] == file_fingerprint(settings.corpus_path)["sha256"]
