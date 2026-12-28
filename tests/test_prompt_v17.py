"""Offline tests for prompt v17 and the resolver's first-person guard.

The three fixes that change behaviour: the relationship rules, the risk rule with its
section line, and the resolver refusing to match on a phrase that means "this filing's
issuer". No network and no model.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import extract_answers as answers
from app.extraction import extract_prompts as prompts

VOCABULARY = prompts.load_vocabulary()


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "prompt_v17_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


resolve_step = load_step("04_resolve.py")
report_step = load_step("03_report.py")

QUOTE = "Acme Corp depends on Widget Labs for supply."


# ---------------------------------------------------------------- the vocabulary

def test_mentions_and_reports_are_in_the_vocabulary_and_types_are_enforced():
    types = VOCABULARY["relationship_types"]
    assert "MENTIONS" in types
    assert "REPORTS" in types
    # The validator does check the type, so this is not a free-text field.
    allowed = prompts.relationship_types(VOCABULARY)
    assert "MENTIONS" in allowed and "REPORTS" in allowed


def test_an_unknown_relationship_type_is_rejected_and_a_mentions_edge_is_dropped():
    chunk = {"chunk_id": "c1", "ticker": "MSFT", "form": "10-K", "item_id": "1",
             "text": QUOTE + " " + ("The company reports segment revenue each year. " * 4)}
    entities = [
        {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
         "type": "ORGANIZATION", "description": "d"},
        {"canonical_id": "widget_labs", "canonical_name": "Widget Labs", "aliases": [],
         "type": "ORGANIZATION", "description": "d"}]

    def payload(kind):
        return json.dumps({"entities": entities,
                           "relationships": [{"source": "acme_corp", "target": "widget_labs",
                                              "type": kind, "evidence": QUOTE,
                                              "fiscal_year": 2026, "source_chunk_id": "c1"}]})

    refused = answers.judge_answer(payload("PARTNERS_WITH"), chunk, VOCABULARY)
    # v19: an edge with a type outside the vocabulary is dropped and counted, not fatal.
    assert refused["accepted"] is True
    assert refused["relationships"] == []
    assert refused["dropped_by_reason"]["type is not in the vocabulary"] == 1
    # v17: a MENTIONS edge is dropped and counted, and the record keeps its entities and its
    # real edges. It is not rejected, because that would throw away the whole record.
    dropped = answers.judge_answer(payload("MENTIONS"), chunk, VOCABULARY)
    assert dropped["accepted"] is True
    assert dropped["relationships"] == []
    assert dropped["catch_all_dropped"] == 1
    # Two entities from the answer plus the registrant, which every record carries.
    assert len(dropped["entities"]) == 3


def test_a_catch_all_edge_is_dropped_while_the_real_edges_beside_it_stay():
    chunk = {"chunk_id": "c1", "ticker": "MSFT", "form": "10-K", "item_id": "1",
             "text": QUOTE + " The company reports segment revenue each year."}
    entities = [
        {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
         "type": "ORGANIZATION", "description": "d"},
        {"canonical_id": "widget_labs", "canonical_name": "Widget Labs", "aliases": [],
         "type": "ORGANIZATION", "description": "d"}]
    relationships = [
        {"source": "acme_corp", "target": "widget_labs", "type": "MENTIONS",
         "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "c1"},
        {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
         "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "c1"}]
    judged = answers.judge_answer(json.dumps({"entities": entities,
                                              "relationships": relationships}),
                                  chunk, VOCABULARY)
    assert judged["accepted"] is True
    assert [row["type"] for row in judged["relationships"]] == ["DEPENDS_ON"]
    assert judged["catch_all_dropped"] == 1


# ---------------------------------------------------------------- the prompt

def test_the_prompt_asks_for_a_specific_type_or_no_edge():
    system = prompts.system_prompt(VOCABULARY)
    assert prompts.PROMPT_VERSION == "canonical-id-v19"
    assert "Every relationship must use a specific type from the list above" in system
    assert "emit no relationship for that sentence" in system
    assert ("A relationship is only emitted when its evidence sentence names both endpoints "
            "and states what one does to the other") in system
    assert "A sentence that merely mentions two entities together" in system
    # The v16 fallback is gone, and so is the list entry that invited it.
    assert "the answer is MENTIONS" not in system
    assert "- MENTIONS:" not in system
    # Every other specific type is still offered.
    for kind in ("OWNS", "OPERATES_IN", "COMPETES_WITH", "DEPENDS_ON", "DEVELOPS", "FACES",
                 "REPORTS", "ACQUIRED"):
        assert "- " + kind + ":" in system


def test_the_prompt_asks_a_risk_chunk_for_its_named_risks_without_forcing_one():
    system = prompts.system_prompt(VOCABULARY)
    assert "When the user message names Item 1A" in system
    assert "one RISK entity per risk" in system
    assert "Do not invent a risk the text does not state" in system
    assert "no RISK entity" in system


def test_the_user_message_carries_the_section():
    message = prompts.user_message({"chunk_id": "c1", "ticker": "GOOGL", "item_id": "1A"},
                                   "The chunk text.")
    assert "section: Item 1A" in message
    assert message.startswith("chunk_id: c1")
    assert "registrant_ticker: GOOGL" in message
    unlabelled = prompts.user_message({"chunk_id": "c2", "ticker": "AMZN", "item_id": ""}, "t")
    assert "section: not labelled" in unlabelled


# ---------------------------------------------------------------- the report column

def test_records_with_no_risk_entity_are_counted():
    records = [
        {"metadata": {"chunk_id": "a", "section": "1A"},
         "entities": [{"type": "ORGANIZATION"}, {"type": "RISK"}], "relationships": []},
        {"metadata": {"chunk_id": "b", "section": "1A"},
         "entities": [{"type": "ORGANIZATION"}], "relationships": []},
        {"metadata": {"chunk_id": "c", "section": "7"}, "entities": [], "relationships": []},
    ]
    block = report_step.risk_block(records)
    assert block["records"] == 3
    assert block["records_with_risk"] == 1
    assert block["records_without_risk"] == 2
    assert block["risk_entities"] == 1
    assert block["item_1a_records"] == 2
    assert block["item_1a_without_risk"] == 1


# ---------------------------------------------------------------- the resolver guard

def entity(name: str, aliases: list, kind: str = "ORGANIZATION") -> dict:
    return {"canonical_id": name.casefold().replace(" ", "_"), "canonical_name": name,
            "aliases": aliases, "type": kind, "description": "The registrant of this filing."}


def record(ticker: str, entities: list) -> dict:
    return {"metadata": {"chunk_id": ticker + "-c1", "company_ticker": ticker},
            "entities": entities, "relationships": []}


def test_a_first_person_alias_is_dropped_before_it_reaches_a_match_or_a_node():
    mentions = resolve_step.mentions_of([
        record("GOOGL", [entity("Alphabet Inc.", ["Google", "we", "our", "the company"])])])
    assert len(mentions) == 1
    assert mentions[0]["aliases"] == ["Google"]
    assert mentions[0]["self_reference_aliases_dropped"] == 3


def test_a_self_reference_name_blocks_on_nothing_but_its_own_ticker():
    mentions = resolve_step.mentions_of([
        record("GOOGL", [entity("The Company", ["we"])]),
        record("AMZN", [entity("The Company", ["we"])]),
        record("GOOGL", [entity("Alphabet Inc.", [])]),
    ])
    assert [m["self_reference"] for m in mentions] == [True, True, False]
    keys = resolve_step.blocking_keys(mentions[0])
    assert keys == ["ticker:GOOGL|ORGANIZATION"]
    assert not [key for key in keys if key.startswith("name:") or key.startswith("token:")]


def test_two_companies_the_company_mentions_are_never_compared():
    mentions = resolve_step.mentions_of([
        record("GOOGL", [entity("The Company", ["we"])]),
        record("AMZN", [entity("The Company", ["we"])]),
    ])
    pairs = resolve_step.candidate_pairs(mentions)
    assert pairs["pairs"] == {}
    assert pairs["pairs_compared"] == 0


def test_a_self_reference_can_still_meet_its_own_company():
    mentions = resolve_step.mentions_of([
        record("GOOGL", [entity("The Company", ["we"])]),
        record("GOOGL", [entity("Alphabet Inc.", [])]),
    ])
    pairs = resolve_step.candidate_pairs(mentions)
    assert len(pairs["pairs"]) == 1


def test_an_identical_vector_does_not_merge_two_companies_first_person_mentions():
    mentions = resolve_step.mentions_of([
        record("GOOGL", [entity("The Company", ["we"])]),
        record("AMZN", [entity("The Company", ["we"])]),
    ])
    vectors = [[1.0, 0.0], [1.0, 0.0]]
    resolution = resolve_step.resolve_mentions(mentions, vectors, 0.85)
    assert resolution["merges"] == []
    clusters = resolve_step.build_clusters(mentions, resolution["parents"])
    assert len(clusters) == 2
    for cluster in clusters:
        for alias in cluster["aliases"]:
            assert not resolve_step.is_self_reference(alias)


def test_a_self_reference_is_recognised_in_its_usual_spellings():
    for phrase in ("we", "our", "us", "The Company", "the company", "The Registrant",
                   "the registrant", "the issuer", "The Issuer's"):
        assert resolve_step.is_self_reference(phrase) is True, phrase
    for phrase in ("US Foods", "Company X", "Alphabet Inc.", "Issuer Direct"):
        assert resolve_step.is_self_reference(phrase) is False, phrase
