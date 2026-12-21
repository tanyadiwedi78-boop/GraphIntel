"""Offline tests for stage 01b: selecting the corpus from an existing chunks file."""
from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import load_stage

stage = load_stage("01b_select_existing.py")


def chunk(chunk_id: str, ticker: str, form: str, filed: str, tokens: int = 100) -> dict:
    """One chunk row in the shape scripts/build_chunks.py writes."""
    return {"chunk_id": chunk_id, "cik": "0000000001", "ticker": ticker, "form": form,
            "accession": "0000000001-26-000001", "filed": filed, "period": filed,
            "item_id": "1", "sectioned": True, "chunk_index": 0, "start": 0, "end": 10,
            "offset_basis": "normalized_text", "source_sha256": "abc",
            "chunk_version": "v1", "chunk_config": "deadbeef", "est_tokens": tokens,
            "is_table": False, "oversized": False, "header_repeated": False,
            "part_index": 0, "part_count": 1, "text": "text of " + chunk_id}


def source_rows() -> list:
    return [chunk("c1", "MSFT", "10-K", "2026-07-29"),
            chunk("c2", "MSFT", "8-K", "2026-11-05"),
            chunk("c3", "NVDA", "10-K", "2026-02-25"),
            chunk("c4", "MSFT", "10-Q", "2026-04-30"),
            chunk("c5", "AMD", "S-1", "2026-03-01")]


def write_source(folder, rows) -> object:
    path = folder / "source_chunks.jsonl"
    support.write_jsonl(path, rows)
    return path


def test_keeps_only_10k_and_8k_and_counts_the_rest():
    split = stage.keep_forms(source_rows())
    assert [row["chunk_id"] for row in split["kept"]] == ["c1", "c2", "c3"]
    assert [row["chunk_id"] for row in split["other"]] == ["c4", "c5"]
    assert split["by_form"]["10-K"] == 2
    assert split["by_form"]["10-Q"] == 1


def test_a_chunk_without_a_form_field_is_counted_not_dropped_silently():
    rows = source_rows()
    rows[0] = dict(rows[0])
    del rows[0]["form"]
    split = stage.keep_forms(rows)
    assert len(split["missing"]) == 1
    assert split["missing"][0]["chunk_id"] == "c1"
    assert "c1" not in [row["chunk_id"] for row in split["kept"]]
    assert stage.listed(split["missing"])[0]["form"] == ""


def test_ticker_and_year_filters_compose():
    split = stage.keep_forms(source_rows())
    by_ticker, dropped_ticker = stage.keep_tickers(split["kept"], ["MSFT"])
    assert [row["chunk_id"] for row in by_ticker] == ["c1", "c2"]
    assert [row["chunk_id"] for row in dropped_ticker] == ["c3"]
    by_year, dropped_year = stage.keep_years(by_ticker, [2026])
    assert len(by_year) == 2
    assert dropped_year == []
    older = [chunk("c9", "MSFT", "10-K", "2024-07-30")]
    kept, dropped = stage.keep_years(older + by_year, [2026])
    assert [row["chunk_id"] for row in dropped] == ["c9"]
    assert len(kept) == 2


def test_an_empty_ticker_or_year_list_keeps_everything():
    split = stage.keep_forms(source_rows())
    assert stage.keep_tickers(split["kept"], [])[0] == split["kept"]
    assert stage.keep_years(split["kept"], [])[0] == split["kept"]


def test_the_cap_is_applied_after_the_filters():
    split = stage.keep_forms(source_rows())
    by_ticker, _ = stage.keep_tickers(split["kept"], ["MSFT"])
    kept, dropped = stage.apply_cap(by_ticker, 1)
    assert [row["chunk_id"] for row in kept] == ["c1"]
    assert [row["chunk_id"] for row in dropped] == ["c2"]
    assert stage.apply_cap(by_ticker, 0)[0] == by_ticker


def test_a_year_comes_from_the_filed_date():
    assert stage.filing_year({"filed": "2026-07-29"}) == 2026
    assert stage.filing_year({"filed": ""}) is None
    assert stage.filing_year({}) is None


def test_a_bad_year_flag_stops_with_a_clear_message():
    with pytest.raises(SystemExit) as stopped:
        stage.year_list("2025,last-year")
    assert "2025,2026" in str(stopped.value)


def test_a_missing_source_file_names_the_flag(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        stage.load_rows(tmp_path / "absent.jsonl")
    assert "--chunks" in str(stopped.value)


def test_duplicate_chunk_ids_are_found():
    rows = source_rows()
    rows.append(dict(rows[0]))
    assert stage.duplicate_ids(rows) == ["c1"]


def test_main_writes_the_pipeline_chunks_file_and_leaves_the_source_alone(monkeypatch, tmp_path):
    source = write_source(tmp_path, source_rows())
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "out" / "selection_manifest.json")
    code = stage.main(["--chunks", str(source), "--tickers", "MSFT,NVDA", "--years", "2026",
                       "--max-chunks", "2"])
    assert code == 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    written = support.read_jsonl(tmp_path / "out" / "chunks.jsonl")
    assert [row["chunk_id"] for row in written] == ["c1", "c2"]
    manifest = support.read_json(tmp_path / "out" / "selection_manifest.json")
    assert manifest["counts"]["rows_read"] == 5
    assert manifest["counts"]["kept_by_form"] == 3
    assert manifest["counts"]["kept_after_cap"] == 2
    assert manifest["counts"]["dropped_by_cap"] == 1
    assert manifest["filters"] == {"tickers": ["MSFT", "NVDA"], "years": [2026], "max_chunks": 2}
    assert manifest["source"]["sha256"] == before
    assert manifest["by_ticker"] == {"MSFT": 2}


def test_the_written_rows_keep_every_field_stage_03_reads(monkeypatch, tmp_path):
    source = write_source(tmp_path, source_rows())
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "out" / "selection_manifest.json")
    assert stage.main(["--chunks", str(source)]) == 0
    written = support.read_jsonl(tmp_path / "out" / "chunks.jsonl")
    for row in written:
        for field in ("chunk_id", "text", "ticker", "form", "item_id", "est_tokens",
                      "accession", "filed", "period"):
            assert field in row
    assert len(written) == 3


def test_the_manifest_records_the_filings_it_kept(monkeypatch, tmp_path):
    source = write_source(tmp_path, source_rows())
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "out" / "selection_manifest.json")
    assert stage.main(["--chunks", str(source)]) == 0
    manifest = support.read_json(tmp_path / "out" / "selection_manifest.json")
    assert [(row["ticker"], row["form"]) for row in manifest["filings"]] == [
        ("MSFT", "10-K"), ("NVDA", "10-K"), ("MSFT", "8-K")]
    assert manifest["filings"][0]["chunks"] == 1
    assert manifest["filings"][0]["fiscal_year"] == 2026
    assert "cannot say why a filing is in the corpus" in manifest["note"]
    assert manifest["dropped"]["other_form"][0]["form"] == "10-Q"


def test_nothing_matching_writes_nothing(monkeypatch, tmp_path):
    source = write_source(tmp_path, source_rows())
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "out" / "selection_manifest.json")
    code = stage.main(["--chunks", str(source), "--tickers", "ZZZZ"])
    assert code == 1
    assert not (tmp_path / "out" / "chunks.jsonl").exists()


def test_a_duplicate_id_in_the_selection_writes_nothing(monkeypatch, tmp_path):
    rows = source_rows()
    rows.append(dict(rows[0]))
    source = write_source(tmp_path, rows)
    monkeypatch.setattr(stage, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(stage, "MANIFEST_PATH", tmp_path / "out" / "selection_manifest.json")
    assert stage.main(["--chunks", str(source)]) == 1
    assert not (tmp_path / "out" / "chunks.jsonl").exists()


def test_the_default_source_is_her_existing_chunks_file():
    assert str(stage.SOURCE_PATH).endswith("data/chunks/chunks.jsonl")
    assert str(stage.CHUNKS_PATH).endswith("data/clean_pipeline/chunks/chunks.jsonl")
