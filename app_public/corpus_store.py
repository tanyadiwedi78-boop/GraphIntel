"""Read the committed corpus: the chunks, their vectors, and the manifest that describes them."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np

import config


@lru_cache(maxsize=1)
def load_manifest() -> Dict[str, Any]:
    """The build record: which filings went in, and with what settings."""
    return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_chunks() -> Tuple[Dict[str, Any], ...]:
    """Every chunk, in the order the vectors were written."""
    rows = []
    with config.CHUNKS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return tuple(rows)


@lru_cache(maxsize=1)
def load_vectors() -> np.ndarray:
    """One row per chunk, already normalised, so a dot product is the cosine."""
    vectors = np.load(config.VECTORS_PATH)
    return vectors.astype(np.float32)


def company_by_ticker() -> Dict[str, str]:
    """Ticker to company name, from the manifest."""
    names = {}
    for filing in load_manifest().get("filings", []):
        names[filing["ticker"]] = filing["company"]
    return names


def company_name(ticker: str) -> str:
    """The company name for one ticker, or the ticker itself when it is unknown."""
    return company_by_ticker().get(ticker, ticker)


def filing_label(chunk: Dict[str, Any]) -> str:
    """A short line saying where a chunk came from."""
    label = company_name(chunk["ticker"]) + " " + chunk["form"]
    label = label + " filed " + chunk["filed"]
    if chunk.get("item_id"):
        label = label + ", Item " + str(chunk["item_id"])
    return label


def corpus_summary() -> Dict[str, Any]:
    """The counts the page shows at the top."""
    manifest = load_manifest()
    totals = manifest.get("totals", {})
    return {
        "filings": totals.get("filings", 0),
        "chunks": totals.get("chunks", 0),
        "est_tokens": totals.get("est_tokens", 0),
        "companies": len(company_by_ticker()),
        "embedding_model": manifest.get("embedding_model", ""),
        "built_at": manifest.get("built_at", ""),
    }


def filings() -> List[Dict[str, Any]]:
    """Every filing the corpus was built from."""
    return load_manifest().get("filings", [])
