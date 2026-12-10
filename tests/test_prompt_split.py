"""Per-chunk token accounting: fixed prompt overhead against the chunk text."""
from __future__ import annotations

import asyncio
import json

from app.corpus.chunking import estimate_tokens
from app.extraction.backend_runner import (
    TOKEN_SPLIT_BASIS, prompt_token_split,
)
from app.extraction.pipeline import build_prompt, common_schema
from tests.test_backend_runner import ONTOLOGY, TEXT, make_chunk, start

SCHEMA = common_schema(ONTOLOGY)


def test_chunk_text_is_counted_on_its_own():
    prompt = build_prompt(make_chunk(), ONTOLOGY)
    split = prompt_token_split(prompt, TEXT, SCHEMA)
    assert split["chunk_text_tokens"] == estimate_tokens(TEXT)
    assert split["prompt_fixed_tokens"] > split["chunk_text_tokens"]


def test_fixed_part_holds_rules_ontology_and_schema_only():
    prompt = build_prompt(make_chunk(), ONTOLOGY)
    split = prompt_token_split(prompt, TEXT, SCHEMA)
    fixed_chars = len(prompt) - len(TEXT) + len(json.dumps(SCHEMA, sort_keys=True))
    assert split["prompt_fixed_tokens"] == estimate_tokens("x" * fixed_chars)


def test_prompt_that_does_not_carry_the_text_is_not_split():
    split = prompt_token_split("a prompt without the chunk text", TEXT, SCHEMA)
    assert split == {"prompt_fixed_tokens": None, "chunk_text_tokens": None}


def test_results_line_carries_the_split(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        await runner.run([make_chunk()])
        path = runner.folder / "results.jsonl"
        line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert line["chunk_text_tokens"] == estimate_tokens(TEXT)
        assert line["prompt_fixed_tokens"] > 0
        assert line["token_estimate_basis"] == TOKEN_SPLIT_BASIS
        assert line["output_tokens"] == 50
        await store.aclose()

    asyncio.run(scenario())


def test_cached_line_marks_the_split_not_applicable(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        await runner.run([make_chunk()])
        second = type(runner)(runner.plan, ONTOLOGY, store, tmp_path,
                              providers=[provider])
        await second.run([make_chunk()])
        path = second.folder / "results.jsonl"
        line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert line["cache_hit"] is True
        assert line["prompt_fixed_tokens"] == "not applicable (reused from cache)"
        assert line["chunk_text_tokens"] == "not applicable (reused from cache)"
        await store.aclose()

    asyncio.run(scenario())


def test_summary_totals_the_split(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        summary = await runner.run([make_chunk()])
        totals = summary["token_accounting"]
        assert totals["chunks"] == 1
        assert totals["chunk_text_tokens"] == estimate_tokens(TEXT)
        assert totals["input_tokens"] == 100
        assert totals["output_tokens"] == 50
        assert totals["per_chunk"]["output_tokens"] == 50
        assert totals["estimate_basis"] == TOKEN_SPLIT_BASIS
        await store.aclose()

    asyncio.run(scenario())


def test_429_rate_is_measured_from_attempts(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        summary = await runner.run([make_chunk()])
        metric = summary["quality"]["rate_limit_failure_rate"]
        assert metric["status"] == "Measured"
        assert metric["value"] == 0.0
        assert metric["denominator"] == 1
        await store.aclose()

    asyncio.run(scenario())
