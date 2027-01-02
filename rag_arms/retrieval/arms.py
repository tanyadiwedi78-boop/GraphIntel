"""One small class per arm, plus what an arm needs to exist.

The contract is one method: retrieve(question_text) -> list[RetrievedChunk], best first,
at most top_k. Nothing in this file answers a question, scores anything or writes a file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rag_arms.answering.answer import LLMClient, parse_json_block, render_rewrite_prompt
from rag_arms.config import Settings
from rag_arms.corpus.index import ChunkIndex, Embedder, RetrievedChunk

ARM_NAMES = [
    "closed_book",
    "vector_top5",
    "vector_top10",
    "word_only",
    "hybrid",
    "reranked",
    "rewritten",
    "table_lookup",
    "graph",
]


class Retriever:
    """What every arm is: a name and one search method."""

    name = "retriever"
    uses_model = True

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        """Return at most top_k chunks, best first."""
        raise NotImplementedError("an arm must implement retrieve")

    def describe(self) -> str:
        """One line for the terminal."""
        return f"{self.name}: {self.__class__.__name__}"


class ClosedBookArm(Retriever):
    """Phase 2 control: answers from the model's memory, retrieves nothing."""

    name = "closed_book"

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        return []


class VectorArm(Retriever):
    """Phase 1: dense search at top_k."""

    def __init__(self, name: str, index: ChunkIndex, embedder: Embedder, top_k: int) -> None:
        self.name = name
        self.index = index
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        vector = self.embedder.embed_one(question_text)
        if not vector:
            return []
        return self.index.search_dense(vector, self.top_k)


class WordArm(Retriever):
    """Phase 3: BM25 only, no embedding call at all."""

    def __init__(self, name: str, index: ChunkIndex, top_k: int) -> None:
        self.name = name
        self.index = index
        self.top_k = top_k

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        return self.index.search_words(question_text, self.top_k)


class HybridArm(Retriever):
    """Phase 3: dense and word results fused by reciprocal rank."""

    def __init__(
        self,
        name: str,
        dense: Retriever,
        sparse: Retriever,
        weight: float,
        rank_constant: int,
        top_k: int,
    ) -> None:
        self.name = name
        self.dense = dense
        self.sparse = sparse
        self.weight = weight
        self.rank_constant = rank_constant
        self.top_k = top_k

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        dense_results = self.dense.retrieve(question_text)
        sparse_results = self.sparse.retrieve(question_text)
        return self.fuse(dense_results, sparse_results)

    def fuse(self, dense: Sequence[RetrievedChunk], sparse: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
        """Reciprocal rank fusion: a chunk high in either list rises, a chunk in both rises most."""
        scores: Dict[str, float] = {}
        texts: Dict[str, str] = {}

        for position, chunk in enumerate(dense, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + self.weight / (self.rank_constant + position)
            texts[chunk.chunk_id] = chunk.text

        for position, chunk in enumerate(sparse, start=1):
            weight = 1.0 - self.weight
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + weight / (self.rank_constant + position)
            texts[chunk.chunk_id] = chunk.text

        ordered = sorted(scores.items(), key=rank_of, reverse=True)
        results: List[RetrievedChunk] = []
        for position, pair in enumerate(ordered, start=1):
            chunk_id, score = pair
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=texts[chunk_id],
                    score=float(score),
                    rank=position,
                    source="hybrid",
                )
            )
        return results[: self.top_k]


def rank_of(pair: Any) -> float:
    """Sort helper: the fused score of a (chunk_id, score) pair."""
    return float(pair[1])


class CrossEncoderReranker:
    """The reranking model, loaded once and reused."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def load(self) -> Any:
        """Load the cross-encoder on first use."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install -r rag_arms/requirements.txt"
                ) from error
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, question_text: str, texts: Sequence[str]) -> List[float]:
        """One relevance score per passage."""
        if not texts:
            return []
        model = self.load()
        pairs = []
        for text in texts:
            pairs.append([question_text, text])
        scores = model.predict(pairs)
        values: List[float] = []
        for score in scores:
            values.append(float(score))
        return values


class RerankedArm(Retriever):
    """Phase 4: search deep, then let a cross-encoder keep the best few."""

    def __init__(self, name: str, inner: Retriever, reranker: CrossEncoderReranker, keep: int) -> None:
        self.name = name
        self.inner = inner
        self.reranker = reranker
        self.keep = keep

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        candidates = self.inner.retrieve(question_text)
        if not candidates:
            return []

        texts: List[str] = []
        for candidate in candidates:
            texts.append(candidate.text)
        scores = self.reranker.score(question_text, texts)

        rescored: List[RetrievedChunk] = []
        for position, candidate in enumerate(candidates):
            score = scores[position] if position < len(scores) else 0.0
            rescored.append(
                RetrievedChunk(
                    chunk_id=candidate.chunk_id,
                    text=candidate.text,
                    score=float(score),
                    rank=0,
                    source="reranked",
                )
            )

        ordered = sorted(rescored, key=score_of, reverse=True)
        results: List[RetrievedChunk] = []
        for position, chunk in enumerate(ordered[: self.keep], start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=chunk.score,
                    rank=position,
                    source="reranked",
                )
            )
        return results


def score_of(chunk: RetrievedChunk) -> float:
    """Sort helper: one chunk's score."""
    return chunk.score


class RewrittenArm(Retriever):
    """Phase 5: rewrite the question, then search with the rewrite."""

    def __init__(self, name: str, inner: Retriever, client: LLMClient, template: str) -> None:
        self.name = name
        self.inner = inner
        self.client = client
        self.template = template
        self.last_rewrite_tokens = 0

    def rewrite_question(self, question_text: str) -> str:
        """One model call; on any failure the original question is used unchanged."""
        prompt = render_rewrite_prompt(self.template, question_text)
        reply = self.client.ask(prompt)
        self.last_rewrite_tokens = reply.tokens_in + reply.tokens_out
        if reply.error:
            return question_text
        parsed = parse_json_block(reply.text)
        rewritten = str(parsed.get("question") or "").strip()
        if not rewritten:
            return question_text
        return rewritten

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        self.last_rewrite_tokens = 0
        rewritten = self.rewrite_question(question_text)
        return self.inner.retrieve(rewritten)


class TableArm(Retriever):
    """Phase 6: a parsed table row answers, so this arm never calls a model."""

    name = "table_lookup"
    uses_model = False

    def __init__(
        self,
        name: str,
        index: ChunkIndex,
        embedder: Embedder,
        rows: Sequence[Dict[str, Any]],
        top_k: int,
    ) -> None:
        self.name = name
        self.index = index
        self.embedder = embedder
        self.rows = list(rows)
        self.top_k = top_k

    def detect_company(self, text: str) -> str:
        """The company this question names, by its ticker or by its name."""
        lowered = text.lower()
        seen: Dict[str, bool] = {}
        for row in self.rows:
            company = str(row.get("company") or "").strip()
            if not company or company in seen:
                continue
            seen[company] = True
            names = [company, str(row.get("company_name") or "").strip()]
            for name in names:
                if name and name.lower() in lowered:
                    return company
        return ""

    def detect_metric(self, text: str) -> str:
        """The metric this question names, from the metrics the table holds."""
        lowered = text.lower()
        seen: Dict[str, bool] = {}
        for row in self.rows:
            metric = str(row.get("metric") or "").strip()
            if not metric or metric in seen:
                continue
            seen[metric] = True
            if metric.lower() in lowered:
                return metric
        return ""

    def match_rows(self, text: str) -> List[Dict[str, Any]]:
        """Rows whose company and metric both appear in the question."""
        company = self.detect_company(text)
        metric = self.detect_metric(text)
        if not company or not metric:
            return []
        matches: List[Dict[str, Any]] = []
        for row in self.rows:
            row_company = str(row.get("company") or "").strip()
            row_metric = str(row.get("metric") or "").strip()
            if row_company == company and row_metric == metric:
                matches.append(row)
        return matches

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        matches = self.match_rows(question_text)
        results: List[RetrievedChunk] = []
        for position, row in enumerate(matches[: self.top_k], start=1):
            chunk_id = str(row.get("chunk_id") or "").strip()
            if not chunk_id:
                continue
            text = self.index.chunk_text(chunk_id)
            if not text:
                text = str(row.get("text") or "").strip()
            if not text:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    score=1.0,
                    rank=position,
                    source="table",
                )
            )
        if results:
            return results

        # No row matched, so this arm searches like the vector arm rather than returning nothing.
        vector = self.embedder.embed_one(question_text)
        if not vector:
            return []
        return self.index.search_dense(vector, self.top_k)


class GraphArm(Retriever):
    """Phase 7: vector search, then the graph adds the chunks joined to those results."""

    def __init__(
        self,
        name: str,
        inner: Retriever,
        index: ChunkIndex,
        edges: Dict[str, List[str]],
        top_k: int,
        neighbour_keep: int,
    ) -> None:
        self.name = name
        self.inner = inner
        self.index = index
        self.edges = edges
        self.top_k = top_k
        self.neighbour_keep = neighbour_keep

    def expand(self, chunks: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
        """Add neighbour chunks after the chunks they were joined to."""
        results: List[RetrievedChunk] = []
        seen: Dict[str, bool] = {}
        for chunk in chunks:
            results.append(chunk)
            seen[chunk.chunk_id] = True

        for chunk in chunks:
            neighbours = self.edges.get(chunk.chunk_id, [])
            added = 0
            for neighbour_id in neighbours:
                if added >= self.neighbour_keep:
                    break
                if neighbour_id in seen:
                    continue
                text = self.index.chunk_text(neighbour_id)
                if not text:
                    continue
                results.append(
                    RetrievedChunk(
                        chunk_id=neighbour_id,
                        text=text,
                        score=chunk.score * 0.5,
                        rank=0,
                        source="graph",
                    )
                )
                seen[neighbour_id] = True
                added += 1

        ordered = sorted(results, key=score_of, reverse=True)
        ranked: List[RetrievedChunk] = []
        for position, chunk in enumerate(ordered[: self.top_k], start=1):
            ranked.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=chunk.score,
                    rank=position,
                    source=chunk.source,
                )
            )
        return ranked

    def retrieve(self, question_text: str) -> List[RetrievedChunk]:
        base = self.inner.retrieve(question_text)
        if not base:
            return []
        return self.expand(base)


@dataclass
class Resources:
    """Everything an arm may need, loaded once for the whole run."""

    settings: Settings
    index: ChunkIndex
    embedder: Embedder
    client: Optional[LLMClient]
    answer_prompt: str
    rewrite_prompt: str
    table_rows: List[Dict[str, Any]] = field(default_factory=list)
    edges: Dict[str, List[str]] = field(default_factory=dict)
    reranker: Optional[CrossEncoderReranker] = None


def read_table_rows(path: Path) -> List[Dict[str, Any]]:
    """Parsed table rows, or none when the file has not been exported yet."""
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number}: not valid JSON ({error})") from error
            rows.append(row)
    return rows


def read_graph_edges(path: Path) -> Dict[str, List[str]]:
    """A frozen edge export, or no neighbours when the file has not been exported yet."""
    path = Path(path)
    if not path.exists():
        return {}
    edges: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number}: not valid JSON ({error})") from error
            source = str(row.get("source_chunk_id") or "").strip()
            target = str(row.get("target_chunk_id") or "").strip()
            if not source or not target:
                continue
            edges.setdefault(source, []).append(target)
            edges.setdefault(target, []).append(source)
    return edges


def build_client(settings: Settings) -> Optional[LLMClient]:
    """The model client, or None when the key is not in the environment."""
    key = os.environ.get(settings.api_key_env, "").strip()
    if not key:
        return None
    return LLMClient(
        model=settings.answer_model,
        endpoint=settings.answer_endpoint,
        api_key=key,
        timeout_seconds=settings.timeout_seconds,
        retries=settings.retries,
        retry_wait_seconds=settings.retry_wait_seconds,
        max_output_tokens=settings.max_output_tokens,
    )


def load_resources(
    settings: Settings,
    index: Optional[ChunkIndex] = None,
    embedder: Optional[Embedder] = None,
    client: Optional[LLMClient] = None,
    reranker: Optional[CrossEncoderReranker] = None,
) -> Resources:
    """Load each shared object once. The optional arguments let tests inject fakes."""
    loaded_index = index
    if loaded_index is None:
        loaded_index = ChunkIndex()
        loaded_index.load(settings.index_dir)

    loaded_embedder = embedder
    if loaded_embedder is None:
        loaded_embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)

    loaded_client = client
    if loaded_client is None:
        loaded_client = build_client(settings)

    loaded_reranker = reranker
    if loaded_reranker is None:
        loaded_reranker = CrossEncoderReranker(settings.rerank_model)

    return Resources(
        settings=settings,
        index=loaded_index,
        embedder=loaded_embedder,
        client=loaded_client,
        answer_prompt=settings.answer_prompt,
        rewrite_prompt=settings.rewrite_prompt,
        table_rows=read_table_rows(settings.table_rows_path),
        edges=read_graph_edges(settings.graph_edges_path),
        reranker=loaded_reranker,
    )


def build_arm(name: str, settings: Settings, resources: Resources) -> Retriever:
    """The only place that knows arm names."""
    if name == "closed_book":
        return ClosedBookArm()

    if name == "vector_top5":
        return VectorArm(name, resources.index, resources.embedder, settings.top_k)

    if name == "vector_top10":
        return VectorArm(name, resources.index, resources.embedder, settings.vector_wide_top_k)

    if name == "word_only":
        return WordArm(name, resources.index, settings.top_k)

    if name == "hybrid":
        dense = VectorArm(name, resources.index, resources.embedder, settings.top_k)
        sparse = WordArm(name, resources.index, settings.top_k)
        return HybridArm(name, dense, sparse, settings.hybrid_weight, settings.rrf_rank_constant, settings.top_k)

    if name == "reranked":
        inner = VectorArm(name, resources.index, resources.embedder, settings.rerank_depth)
        if resources.reranker is None:
            raise ValueError("The reranked arm needs a reranker and resources hold none")
        return RerankedArm(name, inner, resources.reranker, settings.rerank_keep)

    if name == "rewritten":
        inner = VectorArm(name, resources.index, resources.embedder, settings.top_k)
        if resources.client is None:
            raise ValueError(f"The rewritten arm needs a model client and {settings.api_key_env} is not set")
        return RewrittenArm(name, inner, resources.client, resources.rewrite_prompt)

    if name == "table_lookup":
        return TableArm(name, resources.index, resources.embedder, resources.table_rows, settings.top_k)

    if name == "graph":
        inner = VectorArm(name, resources.index, resources.embedder, settings.top_k)
        return GraphArm(
            name,
            inner,
            resources.index,
            resources.edges,
            settings.top_k,
            settings.graph_neighbour_keep,
        )

    raise ValueError(f"Unknown arm '{name}'. Known arms: {', '.join(ARM_NAMES)}")


def list_arms(settings: Settings) -> List[str]:
    """The arm list from config.yaml."""
    return list(settings.arms)
