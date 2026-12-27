"""Offline tests for accuracy.py: the counts without labels, the ratios with them.

No network and no model. Every run folder is written here, so what is checked is the
arithmetic and the honesty of it: a ratio that cannot be computed is never printed, a
blank cell is never counted as wrong, and the labels file stays the review sheet's own
format so the two cannot drift apart.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import accuracy
from evals import review_sheet, score_review

QUOTE = "Acme Corp depends on Widget Labs for supply."


def body_text(suffix: str = "") -> str:
    """A chunk long enough to pass the pre-flight rules, with one quotable sentence."""
    filler = ("The company operates fabrication plants and reports segment revenue "
              "in its annual filing each year. ") * 3
    return QUOTE + " " + filler + suffix


def chunk(chunk_id: str, ticker: str = "MSFT", item_id: str = "1") -> dict:
    """One chunk in the shape step 01 writes."""
    return {"chunk_id": chunk_id, "text": body_text(chunk_id), "ticker": ticker,
            "form": "10-K", "period": "2026-06-30", "item_id": item_id,
            "filed": "2026-07-29", "accession": "0000000001-26-000001", "est_tokens": 40}


def entity(name: str, canonical_id: str, kind: str = "ORGANIZATION") -> dict:
    """One entity in her exact shape."""
    return {"canonical_id": canonical_id, "canonical_name": name, "aliases": [],
            "type": kind, "description": "A company in the chunk."}


def edge(chunk_id: str, quote: str = QUOTE, kind: str = "DEPENDS_ON") -> dict:
    """One relationship in her exact shape."""
    return {"source": "acme_corp", "target": "widget_labs", "type": kind,
            "evidence": quote, "fiscal_year": 2026, "source_chunk_id": chunk_id}


def record(chunk_id: str, entities: list, relationships: list,
           version: str = "17") -> dict:
    """One record in her exact shape, with the metadata a clean run writes."""
    return {"metadata": {"chunk_id": chunk_id, "doc_id": chunk_id.split("-")[0],
                         "company_ticker": "MSFT", "filing_type": "10-K",
                         "fiscal_year": 2026, "section": "1", "page_number": 1,
                         "run_id": "test-run", "prompt_version": version},
            "entities": entities, "relationships": relationships}


def write_run(folder: Path, chunks: list, records: list,
              with_chunks_file: bool = True) -> Path:
    """A run folder as step 02 leaves it: records, and its own chunks when it wrote them."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for one in records:
        lines.append(json.dumps(one, ensure_ascii=False) + "\n")
    (folder / "records.jsonl").write_text("".join(lines), encoding="utf-8")
    if with_chunks_file:
        chunk_lines = []
        for one in chunks:
            chunk_lines.append(json.dumps(one, ensure_ascii=False) + "\n")
        (folder / "chunks.jsonl").write_text("".join(chunk_lines), encoding="utf-8")
    return folder


def two_entities() -> list:
    """The two entities every test record carries."""
    return [entity("Acme Corp", "acme_corp"), entity("Widget Labs", "widget_labs")]


def simple_run(folder: Path) -> Path:
    """Three chunks, two entities and one edge each, one chunk with no edge."""
    chunks = [chunk("c1", "GOOGL", "7"), chunk("c2", "AMZN", "1A"), chunk("c3", "NVDA", "7")]
    records = [record("c1", two_entities(), [edge("c1")]),
               record("c2", two_entities(), []),
               record("c3", two_entities(), [edge("c3")])]
    return write_run(folder, chunks, records)


def row(chunk_id: str = "c1", kind: str = "entity", item: str = "Acme Corp",
        verdict: str = "", evidence: str = "", evidence_verdict: str = "",
        type_verdict: str = "") -> dict:
    """One labels row in the shared format, with whatever verdicts a test needs."""
    return {"case": "MSFT 10-K 2026-06-30", "chunk_id": chunk_id, "section": "1",
            "kind": kind, "item": item, "detail": "type ORGANIZATION; id acme_corp",
            "verdict": verdict, "evidence": evidence,
            "evidence_verdict": evidence_verdict, "correction": "", "note": "",
            "type_verdict": type_verdict}


def write_labels(path: Path, rows: list) -> Path:
    """A labels file the way a person leaves it, without the instruction lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=accuracy.label_columns(),
                                lineterminator="\n")
        writer.writeheader()
        for one in rows:
            writer.writerow(one)
    return path


def read_labels(path: Path) -> list:
    """Every data row of a labels file, instructions skipped, for the tests to edit."""
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        lines.append(line)
    return list(csv.DictReader(lines))


def test_without_labels_it_prints_counts_and_no_ratio(tmp_path: Path,
                                                      capsys: pytest.CaptureFixture) -> None:
    """With no labels file the output is the counts alone, never a precision."""
    run = write_run(tmp_path / "run", [chunk("c1"), chunk("c2")],
                    [record("c1", two_entities(), [edge("c1")]),
                     record("c2", [], [edge("c2", "not in the chunk at all")])])
    code = accuracy.main(["--run", str(run)])
    out = capsys.readouterr().out
    assert code == 0
    assert "are not measured" in out
    assert " = 0." not in out
    assert "[0." not in out
    assert "records with no entities" in out
    assert "records with no relationships" in out
    assert "not measured" in out


def test_without_labels_it_names_the_command_that_writes_them(
        tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The way out of the unlabelled state is one command, printed in full."""
    run = simple_run(tmp_path / "run")
    accuracy.main(["--run", str(run)])
    out = capsys.readouterr().out
    assert "--make-labels" in out
    assert str(run) in out


def test_labels_file_holds_one_row_per_item_and_two_for_misses(
        tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Every entity and edge gets a row, plus the two rows for what was missed."""
    run = simple_run(tmp_path / "run")
    code = accuracy.main(["--run", str(run), "--make-labels"])
    rows = read_labels(run / "labels.csv")
    kinds = {}
    for one in rows:
        kinds[one["kind"]] = kinds.get(one["kind"], 0) + 1
    assert code == 0
    assert kinds == {"entity": 6, "relationship": 2, "add-entity": 3,
                     "add-relationship": 3}
    assert (run / "labels-chunks.txt").exists()
    for one in rows:
        if one["kind"] in ("entity", "relationship"):
            assert one["verdict"] == ""
            assert one["type_verdict"] == ""
        else:
            assert one["verdict"] == "missing"
            assert one["item"] == ""


def test_labels_file_keeps_the_shared_columns_and_one_type_column(
        tmp_path: Path) -> None:
    """The header is the review sheet's columns, with the type verdict inserted."""
    run = simple_run(tmp_path / "run")
    accuracy.main(["--run", str(run), "--make-labels"])
    header = read_labels(run / "labels.csv")[0].keys()
    columns = list(header)
    assert accuracy.TYPE_COLUMN in columns
    assert columns.index(accuracy.TYPE_COLUMN) == columns.index("verdict") + 1
    for name in review_sheet.COLUMNS:
        assert name in columns


def test_score_review_reads_the_labels_file_unchanged(tmp_path: Path) -> None:
    """The existing scorer takes this file as it is, so the two formats cannot drift."""
    run = simple_run(tmp_path / "run")
    accuracy.main(["--run", str(run), "--make-labels"])
    rows, problems = score_review.read_sheet(run / "labels.csv")
    assert problems == []
    assert len(rows) == 14


def test_labels_file_is_not_overwritten_without_force(tmp_path: Path,
                                                      capsys: pytest.CaptureFixture) -> None:
    """A second --make-labels keeps the verdicts already in the file."""
    run = simple_run(tmp_path / "run")
    accuracy.main(["--run", str(run), "--make-labels"])
    path = run / "labels.csv"
    rows = read_labels(path)
    rows[0]["verdict"] = "correct"
    write_labels(path, rows)
    code = accuracy.main(["--run", str(run), "--make-labels"])
    assert code == 1
    assert read_labels(path)[0]["verdict"] == "correct"
    assert "already exists" in capsys.readouterr().out


def test_scored_numbers_are_the_sheet_arithmetic(tmp_path: Path,
                                                 capsys: pytest.CaptureFixture) -> None:
    """Six right, two wrong and one miss gives precision 6/8 and recall 6/7."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct", type_verdict="yes"),
            row("c1", verdict="correct", type_verdict="yes"),
            row("c2", verdict="correct", type_verdict="yes"),
            row("c2", verdict="wrong", type_verdict="no"),
            row("c3", verdict="correct", type_verdict="yes"),
            row("c3", verdict="correct"),
            row("c1", verdict="correct", type_verdict="yes"),
            row("c2", verdict="wrong", type_verdict="no"),
            row("c1", kind="add-entity", item="Foo Corp")]
    write_labels(tmp_path / "labels.csv", rows)
    code = accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert code == 0
    assert "6/8 = 0.750" in out
    assert "6/7 = 0.857" in out


def test_blank_rows_are_never_counted_as_wrong(tmp_path: Path,
                                              capsys: pytest.CaptureFixture) -> None:
    """A row left blank is unreviewed: it leaves both the numerator and the denominator."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct"),
            row("c2", verdict=""),
            row("c3", verdict="")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert "correct 1, wrong 0, missing 0, unreviewed 2" in out
    assert "1/1 = 1.000" in out


def test_type_accuracy_uses_only_answered_rows(tmp_path: Path,
                                                capsys: pytest.CaptureFixture) -> None:
    """A type verdict that is yes or no counts; a blank one is reported, not scored."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct", type_verdict="yes"),
            row("c2", verdict="correct", type_verdict="no"),
            row("c3", verdict="correct", type_verdict="")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert "type accuracy" in out
    assert "1/2 = 0.500" in out
    assert "rows with no type verdict" in out


def test_type_verdict_outside_yes_or_no_is_counted_as_blank(
        tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A typo in the type column cannot move the number; it is counted and named."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct", type_verdict="maybe")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert "type verdicts not yes or no" in out
    assert "not measured" in out


def test_evidence_pass_rate_has_the_judged_and_the_in_chunk_number(
        tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Two questions about a quote, kept apart: does it support the edge, is it in the chunk."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", kind="relationship", item="Acme Corp -> Widget Labs",
                verdict="correct", evidence=QUOTE, evidence_verdict="yes",
                type_verdict="yes"),
            row("c2", kind="relationship", item="Acme Corp -> Widget Labs",
                verdict="wrong", evidence="a quote that is not in the chunk",
                evidence_verdict="no", type_verdict="yes")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert "pass rate, judged" in out
    assert "1/2 = 0.500" in out
    assert "in the chunk, checked" in out


def test_every_ratio_carries_an_interval(tmp_path: Path,
                                         capsys: pytest.CaptureFixture) -> None:
    """A ratio without its interval would claim more than ten chunks can support."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct", type_verdict="yes"),
            row("c2", verdict="wrong", type_verdict="no"),
            row("c3", verdict="correct", type_verdict="yes")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    for label in ("precision", "recall", "f1", "type accuracy", "pass rate"):
        assert label in out
    assert out.count("[0.") >= 4


def test_wilson_bounds() -> None:
    """The interval stays inside zero and one, and nothing is reported for no rows."""
    assert accuracy.wilson(0, 0) is None
    assert accuracy.wilson(0, 10)[0] == 0.0
    assert accuracy.wilson(10, 10)[1] == 1.0
    low, high = accuracy.wilson(5, 10)
    assert low < 0.5 < high
    assert low > 0.0
    assert high < 1.0


def test_rows_from_another_run_are_not_scored(tmp_path: Path,
                                              capsys: pytest.CaptureFixture) -> None:
    """A labels file from one run must never score another run's records."""
    run = simple_run(tmp_path / "run")
    rows = [row("c1", verdict="correct"), row("zzz", verdict="wrong")]
    write_labels(tmp_path / "labels.csv", rows)
    accuracy.main(["--run", str(run), "--labels", str(tmp_path / "labels.csv")])
    out = capsys.readouterr().out
    assert "rows for a chunk this run has no record for" in out
    assert "1/1 = 1.000" in out


def test_no_run_folder_says_which_path(tmp_path: Path,
                                       capsys: pytest.CaptureFixture) -> None:
    """A wrong --run is answered with the path it looked at, not a traceback."""
    code = accuracy.main(["--run", str(tmp_path / "missing")])
    out = capsys.readouterr().out
    assert code == 1
    assert "No run folder" in out
    assert "missing" in out


def test_run_without_records_points_at_step_02(tmp_path: Path,
                                               capsys: pytest.CaptureFixture) -> None:
    """A run folder with no records is a run that has not extracted yet."""
    folder = tmp_path / "run"
    folder.mkdir()
    code = accuracy.main(["--run", str(folder)])
    out = capsys.readouterr().out
    assert code == 1
    assert "02_extract" in out


def test_run_without_chunk_file_uses_the_corpus(tmp_path: Path,
                                                capsys: pytest.CaptureFixture,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """An older run left no chunks file, so the corpus is read for the quote check."""
    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(json.dumps(chunk("c1")) + "\n", encoding="utf-8")
    monkeypatch.setattr(accuracy, "CORPUS_PATH", corpus)
    run = write_run(tmp_path / "run", [chunk("c1")],
                    [record("c1", two_entities(), [edge("c1")])], with_chunks_file=False)
    code = accuracy.main(["--run", str(run)])
    out = capsys.readouterr().out
    assert code == 0
    assert "chunks in the run" in out
    assert "1/1 = 1.000" in out


def test_prompt_version_is_read_from_the_records(tmp_path: Path,
                                                 capsys: pytest.CaptureFixture) -> None:
    """A number is anchored to the prompt that produced it, not left floating."""
    run = write_run(tmp_path / "run", [chunk("c1")],
                    [record("c1", two_entities(), [edge("c1")], version="17")])
    accuracy.main(["--run", str(run)])
    out = capsys.readouterr().out
    assert "prompt version" in out
    assert "17" in out


def test_all_labels_every_chunk(tmp_path: Path) -> None:
    """--all takes every chunk with a record, not the first ten."""
    chunks = [chunk("c" + str(number), "MSFT", str(number)) for number in range(1, 13)]
    records = [record("c" + str(number), two_entities(), []) for number in range(1, 13)]
    run = write_run(tmp_path / "run", chunks, records)
    accuracy.main(["--run", str(run), "--make-labels", "--all"])
    rows = read_labels(run / "labels.csv")
    chunk_ids = set()
    for one in rows:
        chunk_ids.add(one["chunk_id"])
    assert len(chunk_ids) == 12


def test_count_limits_the_chunks_to_label(tmp_path: Path) -> None:
    """--count is what keeps the sheet inside ten minutes of a person's evening."""
    chunks = [chunk("c" + str(number), "MSFT", str(number)) for number in range(1, 13)]
    records = [record("c" + str(number), two_entities(), []) for number in range(1, 13)]
    run = write_run(tmp_path / "run", chunks, records)
    accuracy.main(["--run", str(run), "--make-labels", "--count", "4"])
    chunk_ids = set()
    for one in read_labels(run / "labels.csv"):
        chunk_ids.add(one["chunk_id"])
    assert len(chunk_ids) == 4


def test_nothing_judged_says_so_and_names_the_file(tmp_path: Path,
                                                   capsys: pytest.CaptureFixture) -> None:
    """A labels file with no verdicts prints no ratio, only what to fill in."""
    run = simple_run(tmp_path / "run")
    accuracy.main(["--run", str(run), "--make-labels"])
    accuracy.main(["--run", str(run)])
    out = capsys.readouterr().out
    assert "Nothing has a verdict yet" in out
    assert " = 0." not in out
