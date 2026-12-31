"""Everything the page needs from the data: load the bundle, find passages, walk the graph.

No database and no local model. The vectors were computed once at build time and are
shipped inside the bundle; a question is embedded with the same model the chunks were
embedded with, through one HTTP call. When there is no key or no vector for a chunk,
word matching answers instead, and the page says which of the two ran.

The graph walk is the same rule step 06 uses: start at the entities the question names,
follow every edge out of them for up to two hops, and keep each edge with the chunk it
was extracted from, so a hop can be checked against the sentence that justified it.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import urllib.error
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from serve import router

GRAPH_HOPS = 2
TOP_CHUNKS = 5
MAX_EDGES = 12
PASSAGE_CHARS = 2000
EVIDENCE_CHARS = 320
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

WORD_PATTERN = re.compile(r"[^a-z0-9]+")

STOPWORDS = frozenset((
    "the", "and", "for", "are", "was", "were", "does", "did", "with", "from", "that",
    "this", "its", "their", "his", "her", "has", "have", "had", "not", "but", "you",
    "our", "any", "all", "can", "how", "what", "when", "which", "who", "why", "who",
    "name", "names", "named", "company", "companies", "filing", "filings", "report",
    "according", "say", "says", "said", "into", "than", "then", "them", "they", "there",
))


def post_json(url: str, headers: Dict[str, str], body: Dict[str, Any],
              timeout: float = 90.0) -> Dict[str, Any]:
    """One POST that returns parsed JSON, or raises ValueError with what the API said.

    Plain urllib on purpose: the Space installs nothing but the web framework, so a
    provider call cannot depend on a client library being present.
    """
    from urllib.request import Request, urlopen

    payload = json.dumps(body).encode("utf-8")
    request = Request(url, data=payload, method="POST",
                      headers={"Content-Type": "application/json", **headers})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise ValueError("http " + str(error.code) + ": " + detail) from None
    except urllib.error.URLError as error:
        raise ValueError("could not reach the API: " + str(error.reason)) from None
    except ValueError as error:
        raise ValueError("the reply was not JSON: " + str(error)) from None


def words(text: str) -> List[str]:
    """Lower case words with the stopwords dropped, which is what word matching compares."""
    return [word for word in WORD_PATTERN.sub(" ", str(text or "").casefold()).split()
            if word and word not in STOPWORDS and len(word) > 1]


class Bundle:
    """The shipped data, in memory: chunks, vectors, nodes and edges."""

    def __init__(self, document: Dict[str, Any], path: str = "") -> None:
        self.path = path
        self.document = document
        self.chunks: List[Dict[str, Any]] = list(document.get("chunks") or [])
        self.by_id: Dict[str, Dict[str, Any]] = {str(chunk["id"]): chunk for chunk in self.chunks}
        self.embedding_model = str(document.get("embedding_model") or "")
        self.vectors: Dict[str, List[float]] = {}
        for chunk_id, encoded in (document.get("vectors") or {}).items():
            if str(chunk_id) in self.by_id:
                self.vectors[str(chunk_id)] = decode_vector(encoded)
        self.norms: Dict[str, float] = {
            chunk_id: math.sqrt(sum(value * value for value in vector))
            for chunk_id, vector in self.vectors.items()}
        self.nodes: List[Dict[str, Any]] = list(document.get("nodes") or [])
        self.node_by_id: Dict[str, Dict[str, Any]] = {
            str(node["id"]): node for node in self.nodes}
        self.edges: List[Dict[str, Any]] = list(document.get("edges") or [])
        self.adjacency: Dict[str, List[Dict[str, Any]]] = {}
        for edge in self.edges:
            self.adjacency.setdefault(str(edge["source"]), []).append(edge)
            self.adjacency.setdefault(str(edge["target"]), []).append(edge)
        self.chunk_words: Dict[str, set] = {}
        self.companies: List[str] = list(document.get("companies") or [])
        self.built_at = str(document.get("built_at") or "")

    def summary(self) -> Dict[str, Any]:
        """What the page's footer and /healthz report, without any question."""
        return {"built_at": self.built_at, "chunks": len(self.chunks),
                "chunks_with_vector": len(self.vectors),
                "embedding_model": self.embedding_model,
                "nodes": len(self.nodes), "edges": len(self.edges),
                "companies": list(self.document.get("companies") or []),
                "periods": list(self.document.get("periods") or []),
                "forms": list(self.document.get("forms") or [])}

    def chunks_of(self, company: str) -> set:
        """The chunk ids that came from one company's filings."""
        wanted = str(company or "").casefold()
        return {str(chunk["id"]) for chunk in self.chunks
                if str(chunk.get("company") or "").casefold() == wanted}

    def text_of(self, chunk_id: str) -> str:
        """One chunk's text, or an empty string when the bundle does not hold it."""
        return str((self.by_id.get(str(chunk_id)) or {}).get("text") or "")

    def citation(self, chunk_id: str, source: str, detail: str = "") -> Dict[str, Any]:
        """One citation a reader can check: which filing, which chunk, and its opening."""
        chunk = self.by_id.get(str(chunk_id)) or {}
        return {"chunk_id": str(chunk_id), "source": source,
                "company": str(chunk.get("company") or ""),
                "form": str(chunk.get("form") or ""),
                "period": str(chunk.get("period") or ""),
                "section": str(chunk.get("section") or ""),
                "opening": " ".join(self.text_of(chunk_id).split())[:EVIDENCE_CHARS],
                "detail": detail}

    def vector_search(self, question_vector: List[float], top_k: int = TOP_CHUNKS,
                      only: Optional[set] = None) -> List[Tuple[float, str]]:
        """The nearest chunks by cosine similarity, best first.

        `only` limits the candidates to these chunk ids, which is how a question that
        names one company stays inside that company's filings.
        """
        scored: List[Tuple[float, str]] = []
        length = math.sqrt(sum(value * value for value in question_vector))
        if length <= 0:
            return []
        for chunk_id, vector in self.vectors.items():
            if only is not None and chunk_id not in only:
                continue
            if len(vector) != len(question_vector):
                continue
            dot = sum(left * right for left, right in zip(question_vector, vector))
            denominator = length * self.norms.get(chunk_id, 0.0)
            if denominator <= 0:
                continue
            scored.append((dot / denominator, chunk_id))
        scored.sort()
        scored.reverse()
        return scored[:max(1, top_k)]

    def lexical_search(self, question: str, top_k: int = TOP_CHUNKS,
                       only: Optional[set] = None,
                       skip: Optional[set] = None) -> List[Tuple[float, str]]:
        """The chunks that share the most distinctive words with the question.

        BM25 over the chunk text: a word that appears in most chunks counts for little, a
        chunk is not rewarded for being long, and the length of an average chunk is the
        scale. This runs only when the question cannot be embedded (no key, or a bundle
        with no vectors). It is not a substitute for the vectors, and the page says so,
        but it keeps the link answering instead of showing an error page.

        `skip` drops words from the question, which is how the company a question is
        already scoped to stops counting twice: every chunk in scope contains it.
        """
        asked = [term for term in words(question) if term not in (skip or set())]
        if not asked:
            return []
        for chunk in self.chunks:
            chunk_id = str(chunk["id"])
            if chunk_id not in self.chunk_words:
                self.chunk_words[chunk_id] = set(words(chunk.get("text") or ""))
        total = max(1, len(self.chunk_words))
        average = sum(len(found) for found in self.chunk_words.values()) / total
        average = average if average > 0 else 1.0
        weights: Dict[str, float] = {}
        for term in asked:
            seen = sum(1 for found in self.chunk_words.values() if term in found)
            weights[term] = math.log(1.0 + (total - seen + 0.5) / (seen + 0.5))
        scored: List[Tuple[float, str]] = []
        for chunk_id, found in self.chunk_words.items():
            if only is not None and chunk_id not in only:
                continue
            hits = [term for term in asked if term in found]
            if not hits:
                continue
            length = len(found) or 1
            norm = 1.2 * (0.25 + 0.75 * length / average)
            score = sum(weights[term] * 2.2 / (1.0 + norm) for term in hits)
            scored.append((score, chunk_id))
        scored.sort()
        scored.reverse()
        return scored[:max(1, top_k)]

    def walk(self, start_ids: List[str], hops: int = GRAPH_HOPS) -> List[Dict[str, Any]]:
        """Every edge within this many hops of the start nodes, each edge counted once."""
        reached = set()
        frontier: List[str] = []
        for node_id in start_ids:
            if node_id in self.node_by_id:
                reached.add(node_id)
                frontier.append(node_id)
        walked: List[Dict[str, Any]] = []
        seen = set()
        for _ in range(max(1, hops)):
            following: List[str] = []
            for node_id in frontier:
                for edge in self.adjacency.get(node_id, []):
                    key = (edge["source"], edge["type"], edge["target"], edge["chunk_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    walked.append(edge)
                    for end in (str(edge["source"]), str(edge["target"])):
                        if end and end not in reached:
                            reached.add(end)
                            following.append(end)
            frontier = following
        return walked

    def name_of(self, node_id: str) -> str:
        """A node's name, or its id when the bundle holds no name for it."""
        node = self.node_by_id.get(str(node_id)) or {}
        return str(node.get("name") or node_id)

    def edge_line(self, edge: Dict[str, Any]) -> str:
        """One edge as a sentence, with the chunk and the quote behind it."""
        return (self.name_of(edge["source"]) + " -[" + str(edge["type"]) + "]-> "
                + self.name_of(edge["target"]) + " (chunk " + str(edge["chunk_id"]) + "): "
                + str(edge.get("evidence") or ""))


def decode_vector(text: str) -> List[float]:
    """The numbers back out of a stored vector, which is base64 of 4-byte floats."""
    import array
    import base64

    packed = array.array("f")
    packed.frombytes(base64.b64decode(text))
    return list(packed)


def load(path: Path) -> Bundle:
    """Read the bundle, gzipped or plain, and fail with the command that builds it."""
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise SystemExit("No bundle at " + str(bundle_path) + ".\n"
                         "Run python serve/bundle.py first: it reads the chunks, the "
                         "vectors and the graph and writes the one file the page serves.")
    raw = bundle_path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    document = json.loads(raw.decode("utf-8"))
    if not isinstance(document, dict) or not document.get("chunks"):
        raise SystemExit(str(bundle_path) + " holds no chunks. Build it again with "
                         "python serve/bundle.py.")
    return Bundle(document, str(bundle_path))


def embed_question(question: str, model: str, key: str,
                   timeout: float = 30.0) -> List[float]:
    """One embedding for the question, with the task type the chunk vectors were made for.

    The model id comes from the bundle, never from here: two embedding models produce
    vectors that cannot be compared, so the id that made the chunks is the id that
    embeds the question.
    """
    url = EMBED_URL + model + ":embedContent"
    body = {"model": "models/" + model,
            "content": {"parts": [{"text": question}]},
            "taskType": "RETRIEVAL_QUERY"}
    answer = post_json(url, {"x-goog-api-key": key}, body, timeout)
    values = ((answer.get("embedding") or {}).get("values")) or []
    if not values:
        raise ValueError("the embedding call returned no numbers")
    return [float(value) for value in values]


def collect(bundle: Bundle, decision: Dict[str, Any], question: str,
            embed: Optional[Callable[[str], List[float]]] = None,
            top_k: int = TOP_CHUNKS) -> Dict[str, Any]:
    """The passages and the graph edges this question is answered from.

    `embed` is the question embedding, or None when it cannot be made; the fallback to
    word matching is reported in `search` rather than hidden.
    """
    path = decision["path"]
    # A question that names one corpus company is answered from that company's filings:
    # its own chunks are where its sentences are, and a word match on the name would
    # otherwise favour a short passage that happens to contain it once.
    scoped = str(decision.get("scope") or "")
    only = bundle.chunks_of(scoped) if scoped else None
    passages: List[Tuple[float, str]] = []
    search = "none"
    if path in (router.VECTOR, router.BOTH):
        if embed is not None and bundle.vectors:
            # `embed` is the question's vector as app.py passes it; a callable is still
            # accepted so a caller can hand over the embedding function itself.
            question_vector = embed(question) if callable(embed) else embed
            passages = bundle.vector_search(question_vector, top_k, only=only)
            search = "embeddings"
        else:
            passages = bundle.lexical_search(question, top_k, only=only,
                                             skip=set(words(scoped)))
            search = "words"
    edges: List[Dict[str, Any]] = []
    walked = 0
    if path in (router.GRAPH, router.BOTH):
        start_ids = [entity["id"] for entity in decision["entities"]]
        edges = bundle.walk(start_ids)
        # A walk can reach the whole graph when a hub is named, which would flood the
        # answer. The edges that carry the named entities themselves come first.
        named = set(start_ids)
        edges.sort(key=lambda edge: (edge["source"] not in named and edge["target"] not in named,
                                     str(edge["type"])))
        # A hub can reach most of a small graph. The edges that touch the named entity come
        # first and the list is capped, so one question cannot flood the answer model.
        walked = len(edges)
        edges = edges[:MAX_EDGES]
    searched = 0
    if search == "embeddings":
        searched = len(only) if only is not None else len(bundle.vectors)
    elif search == "words":
        searched = len(only) if only is not None else len(bundle.chunks)
    return {"passages": passages, "edges": edges, "search": search, "scoped_to": scoped,
            "counts": {"chunks_searched": searched,
                       "scoped_to": scoped,
                       "passages": len(passages), "edges": len(edges), "edges_walked": walked,
                       "entities": len(decision["entities"])}}


def citations(bundle: Bundle, collected: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The citations behind one answer, passages first, then the edges it used."""
    rows: List[Dict[str, Any]] = []
    seen = set()
    for score, chunk_id in collected["passages"]:
        rows.append(bundle.citation(chunk_id, "passage",
                                    "cosine " + format(score, ".3f")
                                    if collected["search"] == "embeddings"
                                    else "word match " + format(score, ".3f")))
        seen.add(chunk_id)
    for edge in collected["edges"]:
        chunk_id = str(edge["chunk_id"])
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        rows.append(bundle.citation(chunk_id, "graph", bundle.edge_line(edge)))
    return rows


def prompt_text(bundle: Bundle, collected: Dict[str, Any]) -> Tuple[str, List[str]]:
    """The evidence as the answer model reads it, and every chunk id it may cite.

    The two kinds are labelled and kept apart, which is what architecture.md asks for:
    the model is told which facts came from the graph and which came from a passage,
    and it may cite a chunk id only from this list.
    """
    allowed: List[str] = [str(chunk_id) for score, chunk_id in collected["passages"]]
    parts: List[str] = []
    if collected["edges"]:
        lines = []
        for edge in collected["edges"]:
            lines.append("- " + bundle.edge_line(edge))
        parts.append("Graph facts (each one extracted from the chunk named in brackets):\n"
                     + "\n".join(lines))
    if collected["passages"]:
        blocks = []
        for score, chunk_id in collected["passages"]:
            text = bundle.text_of(chunk_id).strip()
            if len(text) > PASSAGE_CHARS:
                text = text[:PASSAGE_CHARS] + " [...]"
            blocks.append("[" + chunk_id + "]\n" + text)
        parts.append("Passages:\n\n" + "\n\n".join(blocks))
    for edge in collected["edges"]:
        if str(edge["chunk_id"]) not in allowed:
            allowed.append(str(edge["chunk_id"]))
    return "\n\n".join(parts), allowed


def api_key(provider: str) -> str:
    """The key for one provider from the environment, or an empty string."""
    names = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
             "groq": "GROQ_API_KEY"}
    return os.environ.get(names.get(provider, ""), "").strip()
