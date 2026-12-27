"""Turn a question into the same kind of vector the corpus carries."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

import config


@lru_cache(maxsize=1)
def load_model():
    """Load the small sentence model once, on the CPU, and keep it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_question(question: str) -> np.ndarray:
    """One normalised vector for the question, matching the corpus vectors."""
    model = load_model()
    vector = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    return vector[0].astype(np.float32)
