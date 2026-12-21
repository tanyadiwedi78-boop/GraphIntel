"""Offline tests for stage 02: parsing and chunking, on a small synthetic filing."""
from __future__ import annotations

from pathlib import Path

from app.corpus.chunking import chunking_fingerprint
from app.corpus.edgar import FilingMeta, save_filing
from app.corpus.filling_parser import PARSER_VERSION, load_chunking_version, load_section_rules
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import REPO_ROOT, load_stage

stage = load_stage("02_chunk_filings.py")

RULES_PATH = REPO_ROOT / "configs" / "filling_sections.yaml"

FILING_HTML = """<html><body>
<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p>
<p>Item 1. Business</p>
<p>Acme Corp designs widget engines for data centers. Its customers include Microsoft Corporation.</p>
<p>Item 1A. Risk Factors</p>
<p>Acme Corp faces competition from Advanced Micro Devices, Inc.</p>
<p>Item 2. Properties</p>
<p>Acme Corp owns one facility in Austin, Texas.</p>
</body></html>"""


def meta_for(form: str = "10-K", accession: str = "0000000001-26-000001") -> FilingMeta:
    return FilingMeta(cik="0000000001", ticker="ACME", form=form, accession=accession,
                      filed="2026-01-02", period="2025-12-31", primary_document="acme.htm")


def chunk_config(token_limit: int) -> str:
    rules = load_section_rules(RULES_PATH)
    version = load_chunking_version(RULES_PATH)
    return chunking_fingerprint(chunk_version=version, parser_version=PARSER_VERSION,
                                token_limit=token_limit, section_rules=rules)


def write_filing(folder: Path, form: str = "10-K") -> FilingMeta:
    meta = meta_for(form)
    save_filing(folder / "filings", meta, FILING_HTML)
    manifest = {"filings": [{"accession": meta.accession, "ticker": meta.ticker,
                             "form": meta.form, "filed": meta.filed}]}
    support.write_json(folder / "corpus_manifest.json", manifest)
    return meta


def test_a_10k_is_split_by_item_and_keeps_its_offsets(tmp_path):
    path = save_filing(tmp_path / "filings", meta_for(), FILING_HTML)
    rules = load_section_rules(RULES_PATH)
    chunks, row = stage.chunk_one_filing(path, meta_for(), rules, "v1",
                                         chunk_config(200), 200)
    assert row["sectioned"] is True
    assert row["sections"] == 3
    assert len(chunks) == 3
    assert sorted(chunk["item_id"] for chunk in chunks) == ["1", "1A", "2"]
    for chunk in chunks:
        assert chunk["ticker"] == "ACME"
        assert chunk["form"] == "10-K"
        assert chunk["text"].strip()
        assert chunk["offset_basis"] == "normalized_text"
    ids = [chunk["chunk_id"] for chunk in chunks]
    assert len(set(ids)) == len(ids)


def test_an_8k_stays_one_whole_document_section(tmp_path):
    meta = meta_for(form="8-K")
    path = save_filing(tmp_path / "filings", meta, FILING_HTML)
    rules = load_section_rules(RULES_PATH)
    chunks, row = stage.chunk_one_filing(path, meta, rules, "v1", chunk_config(200), 200)
    assert row["sectioned"] is False
    assert len(chunks) >= 1
    assert {chunk["item_id"] for chunk in chunks} == {"DOCUMENT"}


def test_main_writes_chunks_and_the_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "corpus_manifest.json")
    monkeypatch.setattr(stage, "FILINGS_DIR", tmp_path / "filings")
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks" / "chunks.jsonl")
    monkeypatch.setattr(stage, "SUMMARY_PATH", tmp_path / "chunks" / "chunk_summary.json")
    write_filing(tmp_path)
    assert stage.main(["--token-limit", "200"]) == 0
    chunks = support.read_jsonl(tmp_path / "chunks" / "chunks.jsonl")
    assert len(chunks) == 3
    summary = support.read_json(tmp_path / "chunks" / "chunk_summary.json")
    assert summary["totals"]["chunks"] == 3
    assert summary["totals"]["filings"] == 1
    assert summary["totals"]["estimated_tokens"] > 0


def test_main_skips_a_saved_filing_the_manifest_does_not_name(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "corpus_manifest.json")
    monkeypatch.setattr(stage, "FILINGS_DIR", tmp_path / "filings")
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks" / "chunks.jsonl")
    monkeypatch.setattr(stage, "SUMMARY_PATH", tmp_path / "chunks" / "chunk_summary.json")
    save_filing(tmp_path / "filings", meta_for(accession="0000000009-26-000009"), FILING_HTML)
    support.write_json(tmp_path / "corpus_manifest.json",
                       {"filings": [{"accession": "0000000001-26-000001"}]})
    assert stage.main([]) == 0
    assert support.read_jsonl(tmp_path / "chunks" / "chunks.jsonl") == []


def test_main_stops_when_no_filing_was_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "corpus_manifest.json")
    monkeypatch.setattr(stage, "FILINGS_DIR", tmp_path / "filings")
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "chunks" / "chunks.jsonl")
    monkeypatch.setattr(stage, "SUMMARY_PATH", tmp_path / "chunks" / "chunk_summary.json")
    support.write_json(tmp_path / "corpus_manifest.json", {"filings": []})
    assert stage.main([]) == 1
