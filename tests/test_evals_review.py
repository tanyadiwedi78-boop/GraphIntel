"""Offline tests for the review sheets, the threshold sweep and the budget step.

No network and no model: every file is built by the test, and every number is checked
against the counts that produced it.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evals import make_merge_pairs, review_sheet, score_review, sweep_threshold
from app.extraction import __name__ as extraction_package  # noqa: F401  (import check)


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = REPO_ROOT / "app" / "extraction" / file_name
    module_name = "review_step_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


budget_step = load_step("08_budget.py")
resolve_step = load_step("04_resolve.py")

CHUNK_TEXT = ("Apple Inc. designs iPhone and depends on TSMC for supply. The company reports "
              "segment revenue each year. ") * 3


def chunk(chunk_id: str, item_id: str, form: str = "10-K") -> dict:
    """One selected chunk in the pipeline's own shape."""
    return {"chunk_id": chunk_id, "text": CHUNK_TEXT, "ticker": "AAPL", "form": form,
            "accession": "A1", "period": "2025-12-31", "item_id": item_id, "est_tokens": 40}


def record(chunk_id: str, entities: int, relationships: int, description: str = "x") -> dict:
    """One extraction record with a chosen number of entities and relationships."""
    entity_rows = []
    relationship_rows = []
    for number in range(entities):
        entity_rows.append({"canonical_id": "apple_inc" if number == 0 else "tsmc_" + str(number),
                            "canonical_name": "Apple Inc." if number == 0 else "TSMC",
                            "aliases": ["AAPL"] if number == 0 else [], "type": "ORGANIZATION",
                            "description": description})
    if relationships:
        # Every relationship endpoint is an entity of its own record, as the validator requires.
        entity_rows.append({"canonical_id": "tsmc", "canonical_name": "TSMC", "aliases": [],
                            "type": "ORGANIZATION", "description": "the foundry"})
    for number in range(relationships):
        relationship_rows.append({"source": "apple_inc", "target": "tsmc",
                                  "type": "DEPENDS_ON", "evidence": CHUNK_TEXT[:40],
                                  "fiscal_year": 2026, "source_chunk_id": chunk_id})
    return {"metadata": {"chunk_id": chunk_id, "company_ticker": "AAPL",
                         "filing_type": "10-K", "fiscal_year": 2026, "section": "1"},
            "entities": entity_rows, "relationships": relationship_rows}


def write_corpus(work: Path) -> tuple:
    """Four chunks over three sections, and a records file with one older generation."""
    chunks = [chunk("aapl-1-000", "1"), chunk("aapl-1A-001", "1A"), chunk("aapl-7-002", "7"),
              chunk("aapl-7-003", "7")]
    (work / "chunks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in chunks),
                                       encoding="utf-8")
    rows = [record("aapl-1-000", 1, 1, description="an older generation")]
    for row in chunks:
        rows.append(record(row["chunk_id"], 1, 1))
    (work / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows),
                                        encoding="utf-8")
    return work / "chunks.jsonl", work / "records.jsonl"


# ------------------------------------------------ the review sheet

def test_the_sheet_has_one_row_per_item_and_instructions_at_the_top(tmp_path, capsys):
    chunks_path, records_path = write_corpus(tmp_path)
    sheet = tmp_path / "review-items.csv"
    text_out = tmp_path / "review-chunks.txt"
    code = review_sheet.main(["--chunks", str(chunks_path), "--records", str(records_path),
                              "--out", str(sheet), "--text-out", str(text_out), "--count", "4"])
    assert code == 0
    lines = sheet.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("#")
    assert "score_review.py" in "\n".join(lines[:20])
    data_lines = [line for line in lines if not line.startswith("#")]
    rows = [row for row in csv.DictReader(data_lines) if row["kind"]]
    assert len(rows) == 4 * 5
    assert [row["kind"] for row in rows[:5]] == ["entity", "entity", "add-entity",
                                                 "relationship", "add-relationship"]
    assert rows[2]["verdict"] == "missing"
    assert rows[0]["verdict"] == ""
    assert rows[0]["item"] == "Apple Inc."
    assert rows[3]["item"] == "Apple Inc. -> TSMC"
    assert text_out.exists()
    assert "Apple Inc. designs iPhone" in text_out.read_text(encoding="utf-8")


def test_the_sheet_uses_the_newest_record_for_a_chunk(tmp_path):
    chunks_path, records_path = write_corpus(tmp_path)
    sheet = tmp_path / "review-items.csv"
    review_sheet.main(["--chunks", str(chunks_path), "--records", str(records_path),
                       "--out", str(sheet), "--text-out", str(tmp_path / "t.txt"),
                       "--count", "4"])
    text = sheet.read_text(encoding="utf-8")
    assert "an older generation" not in text


def test_the_sheet_is_not_overwritten_without_force(tmp_path, capsys):
    chunks_path, records_path = write_corpus(tmp_path)
    sheet = tmp_path / "review-items.csv"
    sheet.write_text("my verdicts\n", encoding="utf-8")
    code = review_sheet.main(["--chunks", str(chunks_path), "--records", str(records_path),
                              "--out", str(sheet), "--text-out", str(tmp_path / "t.txt")])
    assert code == 1
    assert sheet.read_text(encoding="utf-8") == "my verdicts\n"
    assert "--force" in capsys.readouterr().out


# ------------------------------------------------ scoring the review sheet

def write_items(path: Path, rows: list) -> None:
    """A sheet with the given rows, in the shape the generator writes."""
    columns = review_sheet.COLUMNS
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        full = {key: "" for key in columns}
        full.update(row)
        writer.writerow(full)
    path.write_text("# instructions\n" + handle.getvalue(), encoding="utf-8")


def test_entity_and_relationship_scores_show_the_counts_behind_them(tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_items(sheet, [
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "entity", "item": "Apple Inc.",
         "verdict": "correct"},
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "entity", "item": "Cupertino",
         "verdict": "wrong"},
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "add-entity", "item": "TSMC",
         "verdict": "missing"},
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "relationship", "item": "A -> B",
         "verdict": "correct"},
        {"case": "AAPL 10-K", "chunk_id": "c2", "kind": "relationship", "item": "A -> C",
         "verdict": ""},
    ])
    code = score_review.main(["--sheet", str(sheet)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "correct 1, wrong 1, missing 1, unreviewed 0" in printed
    assert "1/2 = 0.500" in printed
    assert "1/2 = 0.500" in printed
    assert "correct 1, wrong 0, missing 0, unreviewed 1" in printed
    assert "1/1 = 1.000" in printed


def test_a_blank_sheet_scores_nothing_and_says_so(tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_items(sheet, [{"case": "AAPL 10-K", "chunk_id": "c1", "kind": "entity",
                         "item": "Apple Inc.", "verdict": ""}])
    assert score_review.main(["--sheet", str(sheet)]) == 1
    assert "nothing to score" in capsys.readouterr().out


def test_an_impossible_verdict_is_reported_not_counted(tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_items(sheet, [
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "entity", "item": "Apple Inc.",
         "verdict": "missing"},
        {"case": "AAPL 10-K", "chunk_id": "c1", "kind": "entity", "item": "TSMC",
         "verdict": "correct"},
    ])
    score_review.main(["--sheet", str(sheet)])
    printed = capsys.readouterr().out
    assert "cannot be missing" in printed
    assert "correct 1, wrong 0, missing 0" in printed


# ------------------------------------------------ the merge pairs and the sweep

def write_pairs(path: Path, rows: list) -> None:
    """A pairs file in the shape step 04 writes."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def pair(left: str, right: str, similarity: float, settled: str = "",
         left_type: str = "ORGANIZATION", right_type: str = "ORGANIZATION") -> dict:
    """One compared pair."""
    return {"left": left, "right": right, "left_type": left_type, "right_type": right_type,
            "left_chunk": "c1", "right_chunk": "c2", "similarity": similarity,
            "blocking_key": "name", "settled_by": settled}


def test_the_sheet_takes_the_pairs_nearest_the_cut_first(tmp_path, capsys):
    rows = [pair("Far " + str(number), "Far Corp " + str(number), 0.40 + number / 100.0)
            for number in range(20)]
    rows.append(pair("Near A", "Near Corp A", 0.851))
    rows.append(pair("Near B", "Near Corp B", 0.849))
    rows.append(pair("Same", "Same Corp", 0.99, settled="identity"))
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, rows)
    sheet = tmp_path / "merge-pairs.csv"
    code = make_merge_pairs.main(["--pairs", str(pairs_path), "--out", str(sheet),
                                  "--count", "4", "--near", "2"])
    assert code == 0
    lines = sheet.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("#")
    data = [row for row in csv.DictReader([line for line in lines
                                          if not line.startswith("#")]) if row["pair_id"]]
    assert len(data) == 4
    assert [row["left_name"] for row in data[:2]] == ["Near A", "Near B"]
    assert data[0]["verdict"] == ""


def test_the_sweep_names_the_lowest_cut_with_no_wrong_merge(tmp_path, capsys):
    sheet = tmp_path / "merge-pairs.csv"
    columns = make_merge_pairs.COLUMNS
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    rows = [("p01", "A", "A Corp", 0.95, "below threshold", "same"),
            ("p02", "B", "B Corp", 0.91, "below threshold", "same"),
            ("p03", "C", "C Corp", 0.87, "below threshold", "different"),
            ("p04", "D", "D Corp", 0.83, "below threshold", "different"),
            ("p05", "E", "E Corp", 0.60, "identity", "same")]
    for pair_id, left, right, similarity, settled, verdict in rows:
        writer.writerow({"pair_id": pair_id, "left_name": left, "right_name": right,
                         "left_type": "ORGANIZATION", "right_type": "ORGANIZATION",
                         "left_chunk": "c1", "right_chunk": "c2", "similarity": similarity,
                         "settled_by": settled, "verdict": verdict, "note": ""})
    sheet.write_text(handle.getvalue(), encoding="utf-8")
    code = sweep_threshold.main(["--sheet", str(sheet), "--start", "0.80", "--stop", "0.96",
                                 "--step", "0.02"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "Every cut from 0.88 up makes no wrong merge." in printed
    assert "The one to use is 0.88" in printed
    assert "recall 1.000" in printed


def test_a_blank_merge_sheet_says_there_is_no_sweep(tmp_path, capsys):
    sheet = tmp_path / "merge-pairs.csv"
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=make_merge_pairs.COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerow({"pair_id": "p01", "left_name": "A", "right_name": "B",
                     "similarity": 0.9, "settled_by": "", "verdict": ""})
    sheet.write_text(handle.getvalue(), encoding="utf-8")
    assert sweep_threshold.main(["--sheet", str(sheet)]) == 1
    assert "no sweep to run" in capsys.readouterr().out


def test_a_pair_the_rules_settle_merges_whatever_the_cut():
    row = pair("Acme", "Acme Corp", 0.20, settled="identity")
    assert sweep_threshold.merges_at(row, 0.99) is True
    other_type = pair("Acme", "Acme Corp", 0.99, left_type="ORGANIZATION",
                      right_type="PRODUCT")
    assert sweep_threshold.merges_at(other_type, 0.50) is False


# ------------------------------------------------ step 04 writes the pairs

def test_resolve_writes_every_compared_pair_with_what_settled_it(tmp_path, monkeypatch):
    rows = []
    for number, name in enumerate(["Acme Corp", "Acme Corp", "Acme Corporation"]):
        row = record("c" + str(number), 0, 0)
        row["entities"] = [{"canonical_id": "acme_" + str(number), "canonical_name": name,
                            "aliases": [], "type": "ORGANIZATION", "description": "x"}]
        row["metadata"]["company_ticker"] = "AAPL"
        rows.append(row)
    records_path = tmp_path / "records.jsonl"
    records_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(resolve_step, "load_encoder",
                        lambda: (lambda texts: [[1.0, 0.0] for _ in texts], ""))
    monkeypatch.setattr(resolve_step, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(resolve_step, "REPORT_JSON", tmp_path / "reports" / "r.json")
    monkeypatch.setattr(resolve_step, "REPORT_MARKDOWN", tmp_path / "reports" / "r.md")
    pairs_path = tmp_path / "pairs.jsonl"
    code = resolve_step.main(["--records", str(records_path),
                              "--entities", str(tmp_path / "entities.json"),
                              "--cache", str(tmp_path / "cache.json"),
                              "--pairs-out", str(pairs_path)])
    assert code == 0
    written = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    assert written
    for row in written:
        assert set(row) == {"left", "right", "left_type", "right_type", "left_chunk",
                            "right_chunk", "similarity", "blocking_key", "settled_by"}
    settled = {row["settled_by"] for row in written}
    assert "identity" in settled


# ------------------------------------------------ the budget step

def write_trace(path: Path) -> None:
    """Two runs in one trace file: an old one that must be ignored, and the newest."""
    rows = []
    for number in range(4):
        rows.append({"chunk_id": "c" + str(number), "run_id": "run-new",
                     "requested_model": "gemini-4-hydrogen",
                     "served_model": "gemini-4-hydrogen", "input_tokens": 1000,
                     "output_tokens": 100, "latency_seconds": 30.0,
                     "extracted_at": "2026-12-16T22:0" + str(number) + ":00+00:00",
                     "accepted": True})
    rows.append({"chunk_id": "c0", "run_id": "run-new", "requested_model": "gemini-4-hydrogen",
                 "served_model": "gemini-4-hydrogen", "input_tokens": 1000, "output_tokens": 0,
                 "latency_seconds": 5.0, "extracted_at": "2026-12-16T22:05:00+00:00",
                 "accepted": False})
    rows.append({"chunk_id": "old", "run_id": "run-old", "requested_model": "gemini-4-hydrogen",
                 "input_tokens": 999999, "output_tokens": 999999, "latency_seconds": 1.0,
                 "extracted_at": "2026-12-15T22:00:00+00:00", "accepted": True})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_the_budget_measures_only_the_newest_run(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    write_trace(trace)
    chunks_path, _ = write_corpus(tmp_path)
    code = budget_step.main(["--trace", str(trace), "--chunks-file", str(chunks_path),
                             "--state", str(tmp_path / "absent.json"), "--chunks", "100"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "run-new (5 requests, 4 chunks)" in printed
    assert "1250 / 100" in printed
    assert "999999" not in printed
    assert "1.25" in printed


def test_a_run_with_no_trace_says_so_and_stops(tmp_path, capsys):
    code = budget_step.main(["--trace", str(tmp_path / "absent.jsonl"),
                             "--chunks-file", str(tmp_path / "absent.jsonl"),
                             "--state", str(tmp_path / "absent.json")])
    assert code == 1
    assert "nothing can be measured" in capsys.readouterr().out


def test_the_paid_equivalent_uses_the_published_price_per_million():
    assert budget_step.paid_cost("gemini-4-hydrogen", 1000000, 0) == 1.50
    assert budget_step.paid_cost("gemini-4-hydrogen", 0, 1000000) == 7.50
    assert budget_step.paid_cost("a-model-with-no-price", 1000, 1000) is None
