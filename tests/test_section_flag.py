"""The section line is one config flag away, and off means the old prompt exactly."""
from __future__ import annotations

import asyncio

import pytest

from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.pipeline import build_prompt
from tests.test_backend_config import VALID, write
from tests.test_backend_runner import ONTOLOGY, TEXT, make_chunk, start

SECTION = "Section: Item 1A of this 10-K. It usually describes the risks the company faces."


def ten_k_chunk():
    return {"chunk_id": "chunk-7", "text": TEXT, "item_id": "1A", "form": "10-K"}


def test_off_gives_the_prompt_that_existed_before_the_section_line():
    off = build_prompt(ten_k_chunk(), ONTOLOGY, section_aware=False)
    never_named = build_prompt(make_chunk(1), ONTOLOGY)
    assert off == never_named.replace("chunk-1", "chunk-7")
    assert "Section:" not in off


def test_on_adds_exactly_one_line():
    on = build_prompt(ten_k_chunk(), ONTOLOGY, section_aware=True).splitlines()
    off = build_prompt(ten_k_chunk(), ONTOLOGY, section_aware=False).splitlines()
    assert len(on) == len(off) + 1
    assert on[0] == off[0]
    assert on[1] == SECTION
    assert on[2:] == off[1:]


def test_the_default_is_on():
    assert build_prompt(ten_k_chunk(), ONTOLOGY) == build_prompt(
        ten_k_chunk(), ONTOLOGY, section_aware=True)


def test_the_flag_comes_from_config_and_is_validated(tmp_path):
    assert load_backend_config(write(tmp_path, VALID)).section_aware is True
    off = VALID.replace("  redis_url: redis://localhost:6379/0",
                        "  redis_url: redis://localhost:6379/0\n  section_aware: false")
    assert load_backend_config(write(tmp_path, off)).section_aware is False
    bad = VALID.replace("  redis_url: redis://localhost:6379/0",
                        "  redis_url: redis://localhost:6379/0\n  section_aware: maybe")
    with pytest.raises(BackendConfigError):
        load_backend_config(write(tmp_path, bad))


def test_the_summary_says_which_arm_ran(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [], section_aware=False)
        summary = await runner.run([make_chunk(1)])
        assert summary["section_aware"] is False
        await store.aclose()

    asyncio.run(scenario())
