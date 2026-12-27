"""Find the chunks nearest a question: a cosine search, then a word-overlap rerank.

The vector search is coarse. One chunk is about eight hundred tokens and the sentence
model reads about two hundred and fifty, so a chunk's vector describes its opening more
than its middle. The rerank fixes that: the fifty nearest chunks are scored again on how
much of the question's own vocabulary they contain, weighted so a rare word counts more
than a common one, and the best five are returned.
"""

from __future__ import annotations

import math
import re
from operator import itemgetter
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np

import config
import corpus_store

# How many chunks the vector search hands to the rerank, and how the two scores combine.
POOL_SIZE = 50
VECTOR_WEIGHT = 0.6
WORD_WEIGHT = 0.4


@lru_cache(maxsize=1)
def chunk_words() -> Tuple[frozenset, ...]:
    """The distinct words of every chunk, in corpus order."""
    found = []
    for chunk in corpus_store.load_chunks():
        found.append(frozenset(re.findall(r"[a-z0-9]+", chunk["text"].lower())))
    return tuple(found)


@lru_cache(maxsize=1)
def word_weights() -> Dict[str, float]:
    """How much a word is worth: a word in every chunk says little, a rare one says a lot."""
    counts = {}
    for words in chunk_words():
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    total = len(chunk_words())
    weights = {}
    for word, count in counts.items():
        weights[word] = math.log((total + 1) / (count + 1)) + 1.0
    return weights


def cosine_scores(question_vector: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine score of the question against every chunk vector."""
    return vectors @ question_vector


def overlap_score(index: int, words: List[str]) -> float:
    """The share of the question's word weight that this chunk contains."""
    if not words:
        return 0.0
    weights = word_weights()
    present = chunk_words()[index]
    total = 0.0
    found = 0.0
    for word in words:
        weight = weights.get(word, 1.0)
        total = total + weight
        if word in present:
            found = found + weight
    if total == 0.0:
        return 0.0
    return found / total


def nearest(scores_row: np.ndarray, size: int) -> List[int]:
    """The positions of the highest vector scores, best first."""
    if size > len(scores_row):
        size = len(scores_row)
    order = np.argsort(-scores_row)
    picked = []
    for position in order[:size]:
        picked.append(int(position))
    return picked


def combined_scores(question: str, question_vector: np.ndarray,
                    vectors: np.ndarray) -> List[Tuple[int, float]]:
    """Every chunk in the pool, scored on the vector and on the question's words."""
    import answerer

    words = answerer.content_words(question)
    scores_row = cosine_scores(question_vector, vectors)
    scored = []
    for index in nearest(scores_row, POOL_SIZE):
        vector_score = float(scores_row[index])
        word_score = overlap_score(index, words)
        scored.append((index, VECTOR_WEIGHT * vector_score + WORD_WEIGHT * word_score))
    scored.sort(key=itemgetter(1), reverse=True)
    return scored


def search(question: str, top_k: int = config.TOP_K) -> List[Dict[str, Any]]:
    """The nearest chunks for one question, each with its score and its citation number."""
    import embedder

    question_vector = embedder.embed_question(question)
    vectors = corpus_store.load_vectors()
    chunks = corpus_store.load_chunks()
    scored = combined_scores(question, question_vector, vectors)
    matches = []
    rank = 0
    for index, score in scored[:top_k]:
        rank = rank + 1
        chunk = chunks[index]
        matches.append({
            "rank": rank,
            "score": score,
            "chunk": chunk,
            "label": corpus_store.filing_label(chunk),
        })
    return matches
