"""Embeddings for the vector path: one embedder, its name, and the cached vectors.

The vector path in stage 09 has to compare like with like, so the model that made
the vectors is recorded beside them and printed in every report. The local
sentence-transformers model is the first choice because it needs no key, no quota
and no network. When it is not available the Gemini free embedding endpoint is the
fallback, and its model id is read from pipeline/ask.json: this module never
invents a model id.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pipeline import support

GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/"


def text_hash(text: str) -> str:
    """The hash the vector cache checks, so an edited chunk is embedded again."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine(left: List[float], right: List[float]) -> float:
    """Cosine similarity, zero when either vector has no length."""
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def local_embedder(model_name: str) -> Tuple[Optional[Callable], str]:
    """The local sentence-transformers embedder, or the reason it is not available."""
    if not model_name:
        return None, "pipeline/ask.json names no local model"
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None, "sentence-transformers is not installed in this environment"
    try:
        model = SentenceTransformer(model_name)
    except Exception as error:  # a first use may need a model download, which can fail offline
        return None, "the local model could not load (" + type(error).__name__ + ")"

    def embed(texts: List[str]) -> List[List[float]]:
        rows = model.encode(texts, batch_size=32, show_progress_bar=False)
        return [[float(value) for value in row] for row in rows]

    return embed, "sentence-transformers:" + model_name


def post_json(url: str, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
    """One POST with a plain error message, so a bad model id is not a stack trace."""
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise SystemExit("The Gemini embedding endpoint refused the request with HTTP "
                         + str(error.code) + ". Check the model id in pipeline/ask.json.") from None
    except urllib.error.URLError as error:
        raise SystemExit("The Gemini embedding endpoint could not be reached: "
                         + str(error.reason)) from None


def gemini_embed(texts: List[str], model_id: str, key: str, batch_size: int) -> List[List[float]]:
    """Vectors from Gemini's free embedding endpoint, one batch at a time."""
    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        requests = []
        for text in batch:
            requests.append({"model": "models/" + model_id,
                             "content": {"parts": [{"text": text}]}})
        headers = {"x-goog-api-key": key, "Content-Type": "application/json",
                   "User-Agent": "Mozilla/5.0"}
        document = post_json(GEMINI_EMBED_URL + model_id + ":batchEmbedContents", headers,
                             {"requests": requests})
        embeddings = document.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise SystemExit("The Gemini embedding endpoint returned "
                             + str(len(embeddings or [])) + " vectors for "
                             + str(len(batch)) + " texts, so the vectors cannot be paired.")
        for item in embeddings:
            vectors.append([float(value) for value in item["values"]])
    return vectors


def gemini_embedder(model_id: str, batch_size: int) -> Tuple[Callable, str]:
    """The fallback embedder, built only from a model id the configuration holds."""
    if not model_id:
        raise SystemExit(
            "The local embedding model is unavailable and no fallback model id is set.\n"
            "Open pipeline/ask.json and fill embedding.gemini_fallback_model with the embedding\n"
            "model id from your AI Studio models page. This stage reads that id and never guesses it.")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY is missing from .env, so the fallback embedder cannot run.")

    def embed(texts: List[str]) -> List[List[float]]:
        return gemini_embed(texts, model_id, key, batch_size)

    return embed, "gemini:" + model_id


def resolve_embedder(choice: str, config: Dict[str, Any]) -> Tuple[Callable, str]:
    """The embedder to use, with its name, which every report has to carry."""
    local_reason = ""
    if choice in ("auto", "local"):
        embed, label = local_embedder(config["local_model"])
        if embed is not None:
            return embed, label
        if choice == "local":
            raise SystemExit("The local embedder is not usable: " + label)
        local_reason = label
    embed, label = gemini_embedder(config["gemini_fallback_model"], config["batch_size"])
    if local_reason:
        print("Local embedder unavailable (" + local_reason + "), using " + label + ".")
    return embed, label


def load_vectors(chunks: List[dict], embedder_name: str, vectors_path: Path,
                 meta_path: Path) -> Optional[Dict[str, Any]]:
    """The cached vectors, only when the embedder and every chunk text still match."""
    if not vectors_path.exists() or not meta_path.exists():
        return None
    meta = support.read_json(meta_path)
    if meta.get("embedder") != embedder_name:
        return None
    rows = support.read_jsonl(vectors_path)
    if len(rows) != len(chunks):
        return None
    by_chunk: Dict[str, dict] = {}
    for row in rows:
        by_chunk[row["chunk_id"]] = row
    vectors = []
    for chunk in chunks:
        row = by_chunk.get(chunk["chunk_id"])
        if row is None or row.get("text_sha256") != text_hash(chunk["text"]):
            return None
        vectors.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"],
                        "vector": row["vector"]})
    return {"vectors": vectors, "meta": meta, "reused": True}


def write_vectors(chunks: List[dict], embedded: List[List[float]], embedder_name: str,
                  vectors_path: Path, meta_path: Path) -> Dict[str, Any]:
    """Save the vectors beside the chunks, with the name that produced them."""
    dimensions = set()
    for vector in embedded:
        dimensions.add(len(vector))
    if len(dimensions) != 1:
        raise SystemExit("The embedder returned vectors of different lengths, "
                         "so they cannot be compared.")
    rows = []
    vectors = []
    for chunk, vector in zip(chunks, embedded):
        rows.append({"chunk_id": chunk["chunk_id"], "text_sha256": text_hash(chunk["text"]),
                     "vector": vector})
        vectors.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "vector": vector})
    meta = {"embedder": embedder_name, "dimensions": dimensions.pop(), "count": len(rows),
            "built_at": datetime.now(timezone.utc).isoformat()}
    support.write_jsonl(vectors_path, rows)
    support.write_json(meta_path, meta)
    return {"vectors": vectors, "meta": meta, "reused": False}


def chunk_vectors(chunks: List[dict], embedder: Callable, embedder_name: str,
                  vectors_path: Path, meta_path: Path) -> Dict[str, Any]:
    """The vectors for this corpus, from the cache when it still matches."""
    cached = load_vectors(chunks, embedder_name, vectors_path, meta_path)
    if cached is not None:
        return cached
    embedded = embedder([chunk["text"] for chunk in chunks])
    if len(embedded) != len(chunks):
        raise SystemExit("The embedder returned " + str(len(embedded)) + " vectors for "
                         + str(len(chunks)) + " chunks.")
    return write_vectors(chunks, embedded, embedder_name, vectors_path, meta_path)


def top_chunks(question_vector: List[float], vectors: List[dict], k: int) -> List[Dict[str, Any]]:
    """The k chunks closest to the question, by cosine similarity."""
    scored = []
    for item in vectors:
        scored.append({"chunk_id": item["chunk_id"], "text": item["text"],
                       "score": round(cosine(question_vector, item["vector"]), 6)})
    scored.sort(key=score_order)
    return scored[:k]


def score_order(item: Dict[str, Any]) -> Tuple[float, str]:
    """Highest score first, then chunk id, so a tie is still a stable order."""
    return (-item["score"], item["chunk_id"])
