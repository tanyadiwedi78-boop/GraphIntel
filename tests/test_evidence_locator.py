"""The evidence locator: the model names a sentence, the code copies it out of the chunk.

The rule these tests protect is the one that kept failing on real runs: a stored quote
must be a slice of the chunk, so no amount of tidying by the model can make a correct
answer fail, and a locator that matches nothing costs one edge rather than a chunk.
"""
from __future__ import annotations

import json

from app.extraction import extract_answers as answers
from app.extraction import extract_prompts as prompts

VOCABULARY = prompts.load_vocabulary()
QUOTE = "Acme Corp depends on Widget Labs for supply."


def chunk(text: str, chunk_id: str = "c1", ticker: str = "MSFT") -> dict:
    return {"chunk_id": chunk_id, "text": text, "ticker": ticker, "form": "10-K",
            "period": "2026-06-30", "item_id": "1", "filed": "2026-07-29",
            "accession": "0000000001-26-000001"}


def entities() -> list:
    return [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
             "type": "ORGANIZATION", "description": "A company in the chunk."},
            {"canonical_id": "widget_labs", "canonical_name": "Widget Labs", "aliases": [],
             "type": "ORGANIZATION", "description": "A supplier."},
            {"canonical_id": "msft", "canonical_name": "MSFT", "aliases": [],
             "type": "ORGANIZATION", "description": "The registrant."}]


def edge(locator: str, source: str = "acme_corp", target: str = "widget_labs",
         kind: str = "DEPENDS_ON") -> dict:
    return {"source": source, "target": target, "type": kind, "evidence_start": locator,
            "fiscal_year": 2026, "source_chunk_id": "c1"}


def judge(text: str, rows: list, chunk_id: str = "c1") -> dict:
    payload = json.dumps({"entities": entities(), "relationships": rows})
    return answers.judge_answer(payload, chunk(text, chunk_id), VOCABULARY)


# ---------------------------------------------------------------- the copy

def test_a_short_locator_copies_the_whole_sentence_out_of_the_chunk():
    text = QUOTE + " The company operates fabrication plants and reports revenue each year."
    judged = judge(text, [edge("Acme Corp depends on Widget Labs")])
    assert judged["accepted"] is True
    assert len(judged["relationships"]) == 1
    # The whole sentence, not the locator, and exactly as the chunk writes it.
    assert judged["relationships"][0]["evidence"] == QUOTE
    assert judged["relationships_dropped"] == 0


def test_the_stored_quote_keeps_the_chunks_own_typography():
    # The chunk carries the registered sign, a curly apostrophe and a non-breaking space;
    # the locator is typed plainly. The stored quote is the chunk's text, character for
    # character, so nothing the model did can leak into it.
    chunk_sentence = ("Acme Corp\u00ae depends on Widget\u2019s supply\u00a0chain for the "
                      "Widget Engine.")
    text = chunk_sentence + " The company reports revenue each year."
    judged = judge(text, [edge("Acme Corp depends on Widget's supply chain")])
    assert judged["accepted"] is True
    assert judged["relationships"][0]["evidence"] == chunk_sentence


def test_hyphen_and_space_variants_do_not_stop_the_sentence_being_found():
    text = ("Acme Corp sells the Widget\u2013Engine in Europe\u2014and depends on Widget Labs "
            "for supply. The company reports revenue each year.")
    judged = judge(text, [edge("Acme Corp sells the Widget-Engine in Europe-and depends")])
    assert judged["accepted"] is True
    assert judged["relationships"][0]["evidence"].startswith("Acme Corp sells the Widget\u2013Engine")


def test_a_locator_with_a_word_added_at_the_end_still_finds_its_sentence():
    text = QUOTE + " The company operates fabrication plants and reports revenue each year."
    judged = judge(text, [edge("Acme Corp depends on Widget Labs for supply and delivery")])
    assert judged["accepted"] is True
    assert judged["relationships"][0]["evidence"] == QUOTE


def test_a_sentence_that_is_one_table_line_is_copied_without_the_next_line():
    text = ("Product revenue 2025 2024\niPhone 205,489 200,583\nThe company reports segment "
            "revenue each year in its annual filing.")
    judged = judge(text, [edge("iPhone 205,489 200,583")])
    assert judged["accepted"] is True
    assert judged["relationships"][0]["evidence"] == "iPhone 205,489 200,583"


def test_a_very_long_sentence_is_cut_to_a_slice_of_the_chunk_and_stays_verbatim():
    run_on = "Acme Corp depends on Widget Labs " + ("for supply and delivery " * 60) + "."
    text = run_on + " The company reports revenue each year."
    judged = judge(text, [edge("Acme Corp depends on Widget Labs for supply")])
    quote = judged["relationships"][0]["evidence"]
    assert judged["accepted"] is True
    assert len(quote) <= answers.MAX_QUOTE_CHARS + 1
    assert quote in text


# ---------------------------------------------------------------- one edge, not the record

def test_one_bad_edge_costs_one_edge_and_the_other_edges_stay():
    text = (QUOTE + " Acme Corp owns the Widget Engine brand. "
            "The company reports revenue each year.")
    rows = [edge("Acme Corp depends on Widget Labs"),
            edge("Nothing anywhere says this sentence", source="acme_corp",
                 target="widget_labs", kind="OWNS")]
    judged = judge(text, rows)
    assert judged["accepted"] is True
    assert len(judged["relationships"]) == 1
    assert judged["relationships"][0]["evidence"] == QUOTE
    assert judged["relationships_dropped"] == 1
    assert judged["evidence_rejected"] == 1
    assert judged["all_edges_dropped"] is False


def test_a_record_that_loses_every_edge_is_still_written_and_counted():
    text = QUOTE + " The company reports revenue each year."
    judged = judge(text, [edge("A sentence that is not in this chunk at all")])
    assert judged["accepted"] is True
    assert judged["relationships"] == []
    assert judged["all_edges_dropped"] is True
    assert len(judged["entities"]) == 3
    assert judged["evidence_rejected"] == 1


def test_an_edge_with_no_locator_at_all_is_dropped_and_named():
    text = QUOTE + " The company reports revenue each year."
    judged = judge(text, [{"source": "acme_corp", "target": "widget_labs", "type": "OWNS",
                           "fiscal_year": 2026, "source_chunk_id": "c1"}])
    assert judged["accepted"] is True
    assert judged["relationships"] == []
    assert judged["dropped_by_reason"]["no evidence locator was given"] == 1


def test_edges_over_the_cap_are_dropped_one_by_one_and_the_rest_are_kept():
    text = QUOTE + " The company reports revenue each year."
    rows = [edge("Acme Corp depends on Widget Labs") for _ in range(prompts.MAX_RELATIONSHIPS + 2)]
    judged = judge(text, rows)
    assert judged["accepted"] is True
    assert len(judged["relationships"]) == prompts.MAX_RELATIONSHIPS
    assert judged["dropped_by_reason"]["over the relationship cap"] == 2


def test_an_old_answer_that_still_carries_the_quote_is_read_as_the_locator():
    # A stored answer from v18 carries "evidence". It is read as a locator, so the record
    # still lands on the chunk's own sentence rather than being thrown away.
    text = QUOTE + " The company reports revenue each year."
    row = {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
           "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "c1"}
    judged = judge(text, [row])
    assert judged["accepted"] is True
    assert judged["relationships"][0]["evidence"] == QUOTE


# ---------------------------------------------------------------- the request

def test_the_schema_asks_for_the_locator_and_not_the_quote():
    schema = prompts.strict_schema(VOCABULARY)
    properties = schema["properties"]["relationships"]["items"]["properties"]
    assert "evidence_start" in properties
    assert "evidence" not in properties
    assert "evidence_start" in schema["properties"]["relationships"]["items"]["required"]
    assert "evidence" not in prompts.RELATIONSHIP_FIELDS
