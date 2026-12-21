"""Offline tests for stage 03: the boilerplate filter, including its near misses."""
from __future__ import annotations

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import load_stage

stage = load_stage("03_filter_boilerplate.py")

PARAGRAPH = ("We cannot guarantee that these manufacturers or our other third-party "
             "manufacturing suppliers will be able to meet our requirements for volume, "
             "quality and timeliness of delivery.")


def chunk(text: str, item_id: str = "1", form: str = "10-K", is_table: bool = False) -> dict:
    return {"chunk_id": "chunk-" + str(abs(hash(text)) % 100000), "text": text,
            "ticker": "AMD", "form": form, "item_id": item_id,
            "est_tokens": len(text.split()), "is_table": is_table}


def test_a_real_paragraph_with_a_page_number_beside_it_is_kept():
    text = PARAGRAPH + "\n21\nTable of Conten t s\nWe do not have long-term contracts."
    assert stage.drop_reason(chunk(text)) == ""


def test_a_table_of_contents_is_dropped():
    text = "\n".join(["Item 1. Business ........ 5", "Item 1A. Risk Factors ........ 12",
                      "Item 2. Properties ........ 30", "Item 3. Legal Proceedings ........ 31",
                      "Item 4. Mine Safety ........ 32"])
    assert stage.drop_reason(chunk(text)) == "table of contents"


def test_the_exhibits_section_is_dropped():
    assert stage.drop_reason(chunk("Anything at all.", item_id="15")) == "exhibit index section"


def test_an_exhibit_table_outside_the_exhibits_section_is_dropped():
    text = "\n".join(["Exhibit Number | Description", "1.1 | Underwriting Agreement",
                      "4.1 | Indenture", "5.1 | Opinion of counsel", "10.1 | Credit Agreement",
                      "10.2 | Guarantee", "23.1 | Consent of auditor"])
    assert stage.drop_reason(chunk(text, item_id="DOCUMENT", form="8-K")) == "exhibit index table"


def test_a_signature_page_is_dropped():
    text = ("SIGNATURES\nPursuant to the requirements of the Securities Exchange Act of 1934, "
            "the registrant has duly caused this report to be signed on its behalf.")
    assert stage.drop_reason(chunk(text, form="8-K")) == "signature page"


def test_the_forward_looking_paragraph_is_dropped_but_one_with_figures_is_kept():
    plain = ("The statements in this report include forward-looking statements within the meaning "
             "of the Private Securities Litigation Reform Act of 1995. These statements involve "
             "risks and uncertainties that could cause results to differ.")
    assert stage.drop_reason(chunk(plain)) == "forward-looking statements paragraph"
    with_figures = plain + " Revenue was $1.2 billion, up 18%, margin was 44%, and EPS was $3.10."
    assert stage.drop_reason(chunk(with_figures)) == ""


def test_a_cover_page_is_dropped():
    text = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 "
            "FORM 10-K Commission File Number 000-00000")
    assert stage.drop_reason(chunk(text)) == "cover page"


def test_a_heading_with_nothing_under_it_is_dropped_and_a_short_real_sentence_is_kept():
    assert stage.drop_reason(chunk("ITEM 4. MINE SAFETY DISCLOSURES\nNot Applicable.")) == \
        "page furniture or heading only"
    legal = ("ITEM 3. LEGAL PROCEEDINGS For a discussion of our legal proceedings, refer to Note "
             "12 of the Notes to Consolidated Financial Statements in Part II, Item 8 of this form.")
    assert stage.drop_reason(chunk(legal)) == ""


def test_the_report_counts_the_token_saving(tmp_path, monkeypatch):
    kept, dropped = stage.split_chunks([chunk(PARAGRAPH), chunk("ITEM 6. [RESERVED]")])
    report = stage.build_report([chunk(PARAGRAPH), chunk("ITEM 6. [RESERVED]")], kept, dropped)
    assert report["chunks_in"] == 2
    assert report["chunks_kept"] == 1
    assert report["chunks_dropped"] == 1
    assert report["tokens_dropped"] > 0
    assert report["by_reason"][0]["reason"] == "page furniture or heading only"


def test_main_writes_the_kept_and_dropped_files(tmp_path, monkeypatch):
    chunks = [chunk(PARAGRAPH), chunk("ITEM 6. [RESERVED]")]
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(stage, "KEPT_PATH", tmp_path / "chunks_kept.jsonl")
    monkeypatch.setattr(stage, "DROPPED_PATH", tmp_path / "chunks_dropped.jsonl")
    monkeypatch.setattr(stage, "REPORT_PATH", tmp_path / "filter_report.json")
    support.write_jsonl(tmp_path / "chunks.jsonl", chunks)
    assert stage.main([]) == 0
    assert len(support.read_jsonl(tmp_path / "chunks_kept.jsonl")) == 1
    assert len(support.read_jsonl(tmp_path / "chunks_dropped.jsonl")) == 1
    assert support.read_json(tmp_path / "filter_report.json")["chunks_dropped"] == 1


def test_a_corpus_where_everything_is_dropped_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(stage, "KEPT_PATH", tmp_path / "chunks_kept.jsonl")
    monkeypatch.setattr(stage, "DROPPED_PATH", tmp_path / "chunks_dropped.jsonl")
    monkeypatch.setattr(stage, "REPORT_PATH", tmp_path / "filter_report.json")
    support.write_jsonl(tmp_path / "chunks.jsonl", [chunk("ITEM 6. [RESERVED]")])
    assert stage.main([]) == 1
    assert not (tmp_path / "chunks_kept.jsonl").exists()
