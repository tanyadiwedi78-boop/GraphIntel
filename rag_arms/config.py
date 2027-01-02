"""Read config.yaml once and hand back typed settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

# The config file sits beside this module; the paths inside it are relative to the repo root.
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    """The typed view of config.yaml. One field per value the code reads."""

    config_path: Path
    corpus_path: Path
    questions_path: Path
    graph_edges_path: Path
    table_rows_path: Path
    index_dir: Path
    run_dir: Path
    embedding_model: str
    window_tokens: int
    overlap_tokens: int
    embedding_batch_size: int
    answer_model: str
    answer_endpoint: str
    api_key_env: str
    timeout_seconds: int
    retries: int
    retry_wait_seconds: float
    max_output_tokens: int
    top_k: int
    vector_wide_top_k: int
    rerank_depth: int
    rerank_keep: int
    rerank_model: str
    hybrid_weight: float
    rrf_rank_constant: int
    graph_neighbour_keep: int
    prices: Dict[str, Dict[str, float]]
    arms: List[str]
    answer_prompt: str
    rewrite_prompt: str


def require(config: Dict[str, Any], key: str, kind: type, source: Path) -> Any:
    """One guard for every field: a dotted key must exist and hold the right type."""
    value: Any = config
    for part in key.split("."):
        if not isinstance(value, dict):
            raise ValueError(f"{source}: '{key}' is not a section")
        if part not in value:
            raise ValueError(f"{source}: missing key '{key}'")
        value = value[part]
    if not isinstance(value, kind):
        raise ValueError(f"{source}: key '{key}' should be {kind.__name__}, got {type(value).__name__}")
    return value


def resolve_path(value: str) -> Path:
    """A path from config.yaml, resolved against the repository root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def load_config(path: Path = CONFIG_PATH) -> Settings:
    """Read the YAML file, check every key the code uses, and return Settings."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the file should hold a mapping at the top level")

    prices = require(raw, "prices", dict, path)
    arms = require(raw, "arms", list, path)
    if not arms:
        raise ValueError(f"{path}: 'arms' is empty, so there is nothing to run")

    settings = Settings(
        config_path=path,
        corpus_path=resolve_path(require(raw, "paths.corpus", str, path)),
        questions_path=resolve_path(require(raw, "paths.questions", str, path)),
        graph_edges_path=resolve_path(require(raw, "paths.graph_edges", str, path)),
        table_rows_path=resolve_path(require(raw, "paths.table_rows", str, path)),
        index_dir=resolve_path(require(raw, "paths.index_dir", str, path)),
        run_dir=resolve_path(require(raw, "paths.run_dir", str, path)),
        embedding_model=require(raw, "embedding.model", str, path),
        window_tokens=require(raw, "embedding.window_tokens", int, path),
        overlap_tokens=require(raw, "embedding.overlap_tokens", int, path),
        embedding_batch_size=require(raw, "embedding.batch_size", int, path),
        answer_model=require(raw, "answering.model", str, path),
        answer_endpoint=require(raw, "answering.endpoint", str, path),
        api_key_env=require(raw, "answering.api_key_env", str, path),
        timeout_seconds=require(raw, "answering.timeout_seconds", int, path),
        retries=require(raw, "answering.retries", int, path),
        retry_wait_seconds=require(raw, "answering.retry_wait_seconds", float, path),
        max_output_tokens=require(raw, "answering.max_output_tokens", int, path),
        top_k=require(raw, "retrieval.top_k", int, path),
        vector_wide_top_k=require(raw, "retrieval.vector_wide_top_k", int, path),
        rerank_depth=require(raw, "retrieval.rerank_depth", int, path),
        rerank_keep=require(raw, "retrieval.rerank_keep", int, path),
        rerank_model=require(raw, "retrieval.rerank_model", str, path),
        hybrid_weight=require(raw, "retrieval.hybrid_weight", float, path),
        rrf_rank_constant=require(raw, "retrieval.rrf_rank_constant", int, path),
        graph_neighbour_keep=require(raw, "retrieval.graph_neighbour_keep", int, path),
        prices=prices,
        arms=[str(name) for name in arms],
        answer_prompt=require(raw, "prompts.answer", str, path),
        rewrite_prompt=require(raw, "prompts.rewrite", str, path),
    )
    if settings.overlap_tokens >= settings.window_tokens:
        raise ValueError(f"{path}: 'embedding.overlap_tokens' must be smaller than 'embedding.window_tokens'")
    return settings
