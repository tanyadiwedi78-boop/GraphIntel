"""The corpus, searchable: chunks in, windows, vectors, word index.

One job: take the existing chunks and answer a search. Dense and word search sit next
to each other because they share the same windows and the same chunk map.

Nothing here builds chunks. The 12,276 chunks in data/chunks/chunks.jsonl are read
read-only. The only text shaping is split_into_windows, and it exists because the
embedding model reads about 256 tokens while a chunk can run to 800.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
BM25_K1 = 1.5
BM25_B = 0.75
INDEX_CHUNKS_FILE = "chunks.jsonl"
INDEX_WINDOWS_FILE = "windows.jsonl"
INDEX_VECTORS_FILE = "vectors.npy"
INDEX_META_FILE = "meta.json"


@dataclass
class Chunk:
    """One chunk from the corpus, as this project needs it."""

    chunk_id: str
    text: str
    company: str = ""
    form: str = ""
    section: str = ""


@dataclass
class Window:
    """One embeddable piece of a chunk."""

    window_id: str
    chunk_id: str
    text: str
    position: int


@dataclass
class RetrievedChunk:
    """One search result: a whole chunk, scored by its best window."""

    chunk_id: str
    text: str
    score: float
    rank: int
    source: str


@dataclass
class WordStats:
    """The term counts of one window."""

    frequencies: Dict[str, int]
    length: int


@dataclass
class CorpusStats:
    """What the word search needs across every window."""

    document_frequency: Dict[str, int]
    total_documents: int
    average_length: float


def file_fingerprint(path: Path) -> Dict[str, Any]:
    """sha256, bytes and rows of a read-only input, so two runs can be compared."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    digest = hashlib.sha256()
    size = 0
    rows = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": size, "rows": rows}


def read_chunks(path: Path) -> List[Chunk]:
    """Read the corpus read-only and check every row before anything is built from it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    chunks: List[Chunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number}: not valid JSON ({error})") from error
            chunk_id = str(row.get("chunk_id") or "").strip()
            if not chunk_id:
                raise ValueError(f"{path} line {number}: missing chunk_id")
            text = str(row.get("text") or "").strip()
            if not text:
                raise ValueError(f"{path} line {number}: chunk {chunk_id} has no text")
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    company=str(row.get("ticker") or ""),
                    form=str(row.get("form") or ""),
                    section=str(row.get("item_id") or ""),
                )
            )

    if not chunks:
        raise ValueError(f"{path}: no chunks found")
    return chunks


def split_into_windows(chunk: Chunk, window_tokens: int, overlap_tokens: int) -> List[Window]:
    """Cut one chunk into overlapping windows that fit the embedding model."""
    if window_tokens <= 0:
        raise ValueError(f"window_tokens must be positive, got {window_tokens}")
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must not be negative, got {overlap_tokens}")
    if overlap_tokens >= window_tokens:
        raise ValueError(f"overlap_tokens ({overlap_tokens}) must be smaller than window_tokens ({window_tokens})")

    words = chunk.text.split()
    if not words:
        return []

    step = window_tokens - overlap_tokens
    windows: List[Window] = []
    start = 0
    position = 0
    while start < len(words):
        end = min(start + window_tokens, len(words))
        windows.append(
            Window(
                window_id=f"{chunk.chunk_id}#w{position}",
                chunk_id=chunk.chunk_id,
                text=" ".join(words[start:end]),
                position=position,
            )
        )
        position += 1
        if end == len(words):
            break
        start += step
    return windows


def tokenise(text: str) -> List[str]:
    """Lowercase words and numbers, nothing else."""
    return TOKEN_PATTERN.findall(text.lower())


def term_frequencies(tokens: Sequence[str]) -> Dict[str, int]:
    """How often each term appears."""
    counts: Dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def inverse_document_frequency(document_frequency: int, total_documents: int) -> float:
    """The BM25 idf: a term in every window counts for almost nothing."""
    return math.log(1.0 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5))


def score_bm25(query_terms: Sequence[str], document: WordStats, stats: CorpusStats) -> float:
    """One window's BM25 score for one query."""
    if not query_terms or document.length == 0 or stats.total_documents == 0:
        return 0.0
    score = 0.0
    for term in query_terms:
        frequency = document.frequencies.get(term, 0)
        if frequency == 0:
            continue
        document_frequency = stats.document_frequency.get(term, 0)
        idf = inverse_document_frequency(document_frequency, stats.total_documents)
        length_ratio = document.length / stats.average_length if stats.average_length else 0.0
        numerator = frequency * (BM25_K1 + 1.0)
        denominator = frequency + BM25_K1 * (1.0 - BM25_B + BM25_B * length_ratio)
        score += idf * (numerator / denominator)
    return score


def best_window_per_chunk(
    scores: Sequence[Tuple[int, float]],
    windows: Sequence[Window],
    source: str,
) -> List[RetrievedChunk]:
    """Keep the best window of each chunk, so five results are five chunks."""
    best: Dict[str, Tuple[float, Window]] = {}
    for position, score in scores:
        window = windows[position]
        current = best.get(window.chunk_id)
        if current is None or score > current[0]:
            best[window.chunk_id] = (score, window)

    ordered = sorted(best.values(), key=itemgetter(0), reverse=True)
    results: List[RetrievedChunk] = []
    for rank, pair in enumerate(ordered, start=1):
        score, window = pair
        results.append(
            RetrievedChunk(
                chunk_id=window.chunk_id,
                text=window.text,
                score=float(score),
                rank=rank,
                source=source,
            )
        )
    return results


class Embedder:
    """The embedding model, loaded once and reused. It is the only heavy object here."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    def load(self) -> Any:
        """Load the model on first use, so importing this file stays cheap."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install -r rag_arms/requirements.txt"
                ) from error
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """One vector per text, already normalised, so a dot product is the cosine."""
        if not texts:
            return []
        model = self.load()
        matrix = model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return matrix.astype(np.float32).tolist()

    def embed_one(self, text: str) -> List[float]:
        """One vector for one query."""
        vectors = self.embed_texts([text])
        if not vectors:
            return []
        return vectors[0]

    def dimension(self) -> int:
        """The vector width of this model."""
        model = self.load()
        return int(model.get_sentence_embedding_dimension())


class ChunkIndex:
    """The built index: windows, their vectors, and the word counts beside them."""

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.windows: List[Window] = []
        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.window_stats: List[WordStats] = []
        self.stats: CorpusStats = CorpusStats(document_frequency={}, total_documents=0, average_length=0.0)
        self.chunk_by_id: Dict[str, Chunk] = {}
        self.fingerprint_value: Dict[str, Any] = {}

    def build(self, chunks: Sequence[Chunk], settings: Any, embedder: Embedder) -> None:
        """Chunks in, windows and vectors out."""
        self.chunks = list(chunks)
        self.chunk_by_id = {}
        for chunk in self.chunks:
            self.chunk_by_id[chunk.chunk_id] = chunk

        self.windows = []
        for chunk in self.chunks:
            windows = split_into_windows(chunk, settings.window_tokens, settings.overlap_tokens)
            self.windows.extend(windows)
        if not self.windows:
            raise ValueError("No windows were built: every chunk was empty")

        texts: List[str] = []
        for window in self.windows:
            texts.append(window.text)
        vectors = embedder.embed_texts(texts)
        self.vectors = np.array(vectors, dtype=np.float32)

        self.window_stats = []
        for window in self.windows:
            tokens = tokenise(window.text)
            self.window_stats.append(WordStats(frequencies=term_frequencies(tokens), length=len(tokens)))

        document_frequency: Dict[str, int] = {}
        total_length = 0
        for stats in self.window_stats:
            total_length += stats.length
            for term in stats.frequencies:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        self.stats = CorpusStats(
            document_frequency=document_frequency,
            total_documents=len(self.window_stats),
            average_length=total_length / len(self.window_stats),
        )
        self.fingerprint_value = file_fingerprint(Path(settings.corpus_path))

    def search_dense(self, query_vector: Sequence[float], top_k: int) -> List[RetrievedChunk]:
        """The chunks whose best window is closest to the query vector."""
        if self.vectors.size == 0 or not query_vector:
            return []
        query = np.array(query_vector, dtype=np.float32)
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"Query vector has {query.shape[0]} numbers but the index holds {self.vectors.shape[1]}"
            )
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            return []
        query = query / norm
        scores = self.vectors @ query
        scored: List[Tuple[int, float]] = []
        for position in range(len(self.windows)):
            scored.append((position, float(scores[position])))
        ranked = best_window_per_chunk(scored, self.windows, "dense")
        return ranked[:top_k]

    def search_words(self, query_text: str, top_k: int) -> List[RetrievedChunk]:
        """The chunks whose best window matches the query words, BM25 order."""
        query_terms = tokenise(query_text)
        if not query_terms:
            return []
        scored: List[Tuple[int, float]] = []
        for position in range(len(self.windows)):
            score = score_bm25(query_terms, self.window_stats[position], self.stats)
            if score > 0.0:
                scored.append((position, score))
        if not scored:
            return []
        ranked = best_window_per_chunk(scored, self.windows, "words")
        return ranked[:top_k]

    def chunk_text(self, chunk_id: str) -> str:
        """The full text of one chunk, for the arms that add neighbours."""
        chunk = self.chunk_by_id.get(chunk_id)
        if chunk is None:
            return ""
        return chunk.text

    def save(self, directory: Path) -> None:
        """Write the index so a later run does not embed the corpus again."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        with (directory / INDEX_CHUNKS_FILE).open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                row = {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "company": chunk.company,
                    "form": chunk.form,
                    "section": chunk.section,
                }
                handle.write(json.dumps(row) + "\n")

        with (directory / INDEX_WINDOWS_FILE).open("w", encoding="utf-8") as handle:
            for window in self.windows:
                row = {
                    "window_id": window.window_id,
                    "chunk_id": window.chunk_id,
                    "text": window.text,
                    "position": window.position,
                }
                handle.write(json.dumps(row) + "\n")

        np.save(directory / INDEX_VECTORS_FILE, self.vectors)

        meta = {
            "fingerprint": self.fingerprint_value,
            "stats": {
                "document_frequency": self.stats.document_frequency,
                "total_documents": self.stats.total_documents,
                "average_length": self.stats.average_length,
            },
        }
        with (directory / INDEX_META_FILE).open("w", encoding="utf-8") as handle:
            json.dump(meta, handle)

    def load(self, directory: Path) -> None:
        """Read a saved index back."""
        directory = Path(directory)
        chunks_path = directory / INDEX_CHUNKS_FILE
        windows_path = directory / INDEX_WINDOWS_FILE
        vectors_path = directory / INDEX_VECTORS_FILE
        meta_path = directory / INDEX_META_FILE
        for path in (chunks_path, windows_path, vectors_path, meta_path):
            if not path.exists():
                raise FileNotFoundError(f"Index file not found: {path}. Run scripts/02_build_index.py first.")

        self.chunks = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.chunks.append(
                    Chunk(
                        chunk_id=row["chunk_id"],
                        text=row["text"],
                        company=row.get("company", ""),
                        form=row.get("form", ""),
                        section=row.get("section", ""),
                    )
                )
        self.chunk_by_id = {}
        for chunk in self.chunks:
            self.chunk_by_id[chunk.chunk_id] = chunk

        self.windows = []
        with windows_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.windows.append(
                    Window(
                        window_id=row["window_id"],
                        chunk_id=row["chunk_id"],
                        text=row["text"],
                        position=int(row["position"]),
                    )
                )

        self.vectors = np.load(vectors_path)

        self.window_stats = []
        for window in self.windows:
            tokens = tokenise(window.text)
            self.window_stats.append(WordStats(frequencies=term_frequencies(tokens), length=len(tokens)))

        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        stored = meta.get("stats", {})
        self.stats = CorpusStats(
            document_frequency={key: int(value) for key, value in stored.get("document_frequency", {}).items()},
            total_documents=int(stored.get("total_documents", 0)),
            average_length=float(stored.get("average_length", 0.0)),
        )
        self.fingerprint_value = meta.get("fingerprint", {})

    def fingerprint(self) -> Dict[str, Any]:
        """The corpus this index was built from."""
        return dict(self.fingerprint_value)
