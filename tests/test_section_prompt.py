"""The prompt says which Item the chunk came from, and stays the same without one."""
from __future__ import annotations

import json

from app.extraction.pipeline import PROMPT_RULES_V3, build_prompt
from tests.test_backend_runner import ONTOLOGY, TEXT, make_chunk


def risk_chunk():
    return {"chunk_id": "chunk-7", "text": TEXT, "item_id": "1A", "form": "10-K"}


def test_a_ten_k_item_is_named_with_what_it_usually_holds():
    prompt = build_prompt(risk_chunk(), ONTOLOGY)
    assert "Section: Item 1A of this 10-K. It usually describes the risks the company faces." in prompt
    assert prompt.index("Section: Item 1A") < prompt.index("RULES:")
    assert prompt.index("RULES:") < prompt.index("SOURCE TEXT:")


def test_an_unknown_item_is_still_named():
    chunk = dict(risk_chunk(), item_id="99")
    prompt = build_prompt(chunk, ONTOLOGY)
    assert "Section: Item 99 of this 10-K." in prompt
    assert "It usually" not in prompt


def test_a_whole_document_chunk_says_so():
    chunk = {"chunk_id": "chunk-8", "text": TEXT, "item_id": "DOCUMENT", "form": "10-Q"}
    prompt = build_prompt(chunk, ONTOLOGY)
    assert "Section: this 10-Q has no Item sections" in prompt


def test_a_chunk_without_section_metadata_gets_the_old_prompt():
    prompt = build_prompt(make_chunk(1), ONTOLOGY)
    assert "Section:" not in prompt
    assert prompt.startswith("Extract from this SEC source.")
    assert PROMPT_RULES_V3.replace("evidence_quote", "evidence") in prompt
    assert prompt.endswith("SOURCE TEXT:\n" + TEXT)
    assert json.dumps({"x": 1}) not in prompt
