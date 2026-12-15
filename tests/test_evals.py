"""The eval layer: the scaffold it writes and the score it computes.

No network and no pipeline run: labels and records are dictionaries in these tests.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str):
    """Import evals/<name>.py by path, once per session."""
    path = REPO_ROOT / "evals" / (name + ".py")
    module_name = "evals_" + name
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


score_step = load_script("score")
labels_step = load_script("make_labels")


def entity(canonical_id: str, kind: str = "ORGANIZATION", name: str = "") -> dict:
    """One entity as a label or a record writes it."""
    return {"canonical_id": canonical_id, "canonical_name": name or canonical_id,
            "type": kind, "aliases": []}


def relationship(source: str, target: str, kind: str = "DEPENDS_ON") -> dict:
    """One relationship as a label or a record writes it."""
    return {"source": source, "target": target, "type": kind, "evidence": "Acme depends on Widget",
            "fiscal_year": 2026, "source_chunk_id": "c1"}


def label_line(chunk_id: str, entities: list = None, relationships: list = None) -> dict:
    """One line of the labels file."""
    return {"metadata": {"chunk_id": chunk_id, "filing_type": "10-K", "section": "1"},
            "text": "the chunk text", "entities": entities or [],
            "relationships": relationships or []}


def record_line(chunk_id: str, entities: list = None, relationships: list = None) -> dict:
    """One record as step 02 writes it."""
    return {"metadata": {"chunk_id": chunk_id}, "entities": entities or [],
            "relationships": relationships or []}


# --------------------------------------------------------------- the score itself


def test_a_perfect_match_scores_one():
    labels = [label_line("c1", [entity("acme_corp"), entity("widget_labs")],
                         [relationship("acme_corp", "widget_labs")])]
    records = [record_line("c1", [entity("acme_corp"), entity("widget_labs")],
                           [relationship("acme_corp", "widget_labs")])]
    result = score_step.score(labels, records)
    assert result["entities"]["precision"] == 1.0
    assert result["entities"]["recall"] == 1.0
    assert result["relationships"]["precision"] == 1.0
    assert result["relationships"]["recall"] == 1.0
    assert result["scored_chunks"] == 1
    assert result["chunks_with_a_record"] == 1


def test_a_missing_relationship_lowers_recall_and_leaves_precision_alone():
    labels = [label_line("c1", [entity("acme_corp"), entity("widget_labs")],
                         [relationship("acme_corp", "widget_labs"),
                          relationship("widget_labs", "acme_corp", "SUPPLIES")])]
    records = [record_line("c1", [entity("acme_corp"), entity("widget_labs")],
                           [relationship("acme_corp", "widget_labs")])]
    result = score_step.score(labels, records)
    assert result["relationships"]["recall"] == 0.5
    assert result["relationships"]["precision"] == 1.0
    assert result["relationships"]["missing"] == 1
    assert result["relationships"]["by_type"]["SUPPLIES"]["labelled"] == 1
    assert result["relationships"]["by_type"]["SUPPLIES"]["matched"] == 0


def test_an_invented_entity_lowers_precision_and_leaves_recall_alone():
    labels = [label_line("c1", [entity("acme_corp"), entity("widget_labs")])]
    records = [record_line("c1", [entity("acme_corp"), entity("widget_labs"),
                                  entity("northwind_llc")])]
    result = score_step.score(labels, records)
    assert result["entities"]["precision"] == pytest.approx(0.6667, abs=0.0001)
    assert result["entities"]["recall"] == 1.0
    assert result["entities"]["extra"] == 1
    assert result["entities"]["by_type"]["ORGANIZATION"]["extracted"] == 3


def test_a_labelled_chunk_with_no_record_counts_everything_as_missed():
    labels = [label_line("c1", [entity("acme_corp")],
                         [relationship("acme_corp", "widget_labs")])]
    result = score_step.score(labels, [])
    assert result["chunks_with_no_record"] == 1
    assert result["entities"]["recall"] == 0.0
    assert result["relationships"]["recall"] == 0.0


def test_a_partial_name_never_matches():
    labels = [label_line("c1", [entity("acme")])]
    records = [record_line("c1", [entity("acme_corp")])]
    result = score_step.score(labels, records)
    assert result["entities"]["matched"] == 0
    assert result["entities"]["missing"] == 1
    assert result["entities"]["extra"] == 1


def test_the_same_entity_written_differently_still_matches():
    labels = [label_line("c1", [entity("ACME CORP")])]
    records = [record_line("c1", [entity("acme_corp")])]
    result = score_step.score(labels, records)
    assert result["entities"]["matched"] == 1
    assert result["entities"]["precision"] == 1.0


def test_a_blank_canonical_id_falls_back_to_the_name():
    labelled = {"canonical_id": "", "canonical_name": "Acme Corp", "type": "ORGANIZATION"}
    assert score_step.entity_key(labelled) == "acme_corp"


def test_a_relationship_with_a_blank_end_is_not_a_label():
    labels = [label_line("c1", [entity("acme_corp")],
                         [{"source": "", "target": "widget_labs", "type": "DEPENDS_ON"}])]
    result = score_step.score(labels, [record_line("c1", [entity("acme_corp")])])
    assert result["relationships"]["labelled"] == 0
    assert result["relationships"]["recall"] is None


def test_an_empty_label_file_reports_nothing_to_score(tmp_path, capsys):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps(label_line("c1")) + "\n", encoding="utf-8")
    records = tmp_path / "records.jsonl"
    records.write_text("", encoding="utf-8")
    code = score_step.main(["--labels", str(labels), "--records", str(records)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "Nothing to score yet" in printed
    assert "no entities or relationships filled in" in printed


def test_scoring_no_labels_at_all_does_not_divide_by_zero():
    result = score_step.score([], [])
    assert result["entities"]["recall"] is None
    assert result["entities"]["precision"] is None
    assert result["relationships"]["recall"] is None
    assert result["scored_chunks"] == 0


def test_a_run_with_no_records_file_scores_zero_instead_of_crashing(tmp_path, capsys):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps(label_line("c1", [entity("acme_corp")])) + "\n",
                      encoding="utf-8")
    code = score_step.main(["--labels", str(labels),
                            "--records", str(tmp_path / "absent.jsonl")])
    printed = capsys.readouterr().out
    assert code == 0
    assert "No records at" in printed
    assert "counts as missed" in printed
    assert "recall 0.0" in printed


# ------------------------------------------------------------ the labelling scaffold


def body_text(seed: int) -> str:
    """Real-looking prose long enough to pass the pre-flight rule."""
    return ("The company reported revenue of " + str(seed) + " million for the year, driven by "
            "demand from Acme Corp and Widget Labs across several segments. Supply agreements "
            "with those partners were renewed during the period, and the company expects the "
            "arrangement to continue into the next fiscal year.")


def corpus_chunk(chunk_id: str, form: str = "10-K", section: str = "1", seed: int = 1,
                 text: str = None) -> dict:
    """One selected chunk, in the shape step 01 writes."""
    return {"chunk_id": chunk_id, "text": text if text is not None else body_text(seed),
            "ticker": "MSFT", "form": form, "period": "2026-06-30", "item_id": section,
            "filed": "2026-07-29", "accession": "0000000001-26-000001", "est_tokens": 40,
            "page_number": 12}


def write_chunks(path: Path, chunks: list) -> Path:
    """A chunks file, one JSON object per line."""
    lines = []
    for chunk in chunks:
        lines.append(json.dumps(chunk))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


COVER_PAGE = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 "
              "FORM 10-K Commission File Number 001-12345 Registrant: Acme Corp Title of each "
              "class of securities: Common Stock Trading Symbol: ACME")


def scaffold_corpus() -> list:
    """Two filing types, three sections, plus a short chunk and a cover page to skip."""
    return [corpus_chunk("c-10k-1-a", "10-K", "1", 1),
            corpus_chunk("c-10k-1-b", "10-K", "1", 2),
            corpus_chunk("c-10k-1a", "10-K", "1A", 3),
            corpus_chunk("c-10q-7-a", "10-Q", "7", 4),
            corpus_chunk("c-10q-7-b", "10-Q", "7", 5),
            corpus_chunk("c-short", "10-K", "1", 6, text="Too short to hold a relationship."),
            corpus_chunk("c-cover", "10-K", "1", 7, text=COVER_PAGE)]


def test_the_scaffold_is_deterministic(tmp_path):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    first = tmp_path / "labels-one.jsonl"
    second = tmp_path / "labels-two.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(first), "--count", "4"]) == 0
    assert labels_step.main(["--chunks", str(chunks), "--out", str(second), "--count", "4"]) == 0
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_the_scaffold_does_not_depend_on_the_order_of_the_file(tmp_path):
    rows = scaffold_corpus()
    straight = write_chunks(tmp_path / "straight.jsonl", rows)
    shuffled_rows = list(rows)
    random.Random(7).shuffle(shuffled_rows)
    shuffled = write_chunks(tmp_path / "shuffled.jsonl", shuffled_rows)
    one = tmp_path / "one.jsonl"
    two = tmp_path / "two.jsonl"
    assert labels_step.main(["--chunks", str(straight), "--out", str(one), "--count", "4"]) == 0
    assert labels_step.main(["--chunks", str(shuffled), "--out", str(two), "--count", "4"]) == 0
    assert one.read_text(encoding="utf-8") == two.read_text(encoding="utf-8")


def test_the_scaffold_covers_every_filing_type_and_section(tmp_path):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    out = tmp_path / "labels.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "4"]) == 0
    rows = []
    for line in out.read_text(encoding="utf-8").splitlines():
        rows.append(json.loads(line))
    assert len(rows) == 4
    seen = set()
    for row in rows:
        meta = row["metadata"]
        seen.add((meta["filing_type"], meta["section"]))
    assert seen == {("10-K", "1"), ("10-K", "1A"), ("10-Q", "7")}


def test_the_scaffold_skips_short_and_boilerplate_chunks(tmp_path):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    out = tmp_path / "labels.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "10"]) == 0
    ids = []
    for line in out.read_text(encoding="utf-8").splitlines():
        ids.append(json.loads(line)["metadata"]["chunk_id"])
    assert "c-short" not in ids
    assert "c-cover" not in ids
    assert len(ids) == 5


def test_the_scaffold_writes_empty_labels_and_filled_metadata(tmp_path):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    out = tmp_path / "labels.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "2"]) == 0
    rows = []
    for line in out.read_text(encoding="utf-8").splitlines():
        rows.append(json.loads(line))
    for row in rows:
        assert row["entities"] == []
        assert row["relationships"] == []
        assert row["metadata"]["doc_id"] == "0000000001-26-000001"
        assert row["metadata"]["company_ticker"] == "MSFT"
        assert row["metadata"]["page_number"] == 12
        assert row["text"]


def test_the_scaffold_refuses_to_overwrite_typed_labels(tmp_path):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    out = tmp_path / "labels.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "2"]) == 0
    typed = out.read_text(encoding="utf-8") + "typed by hand\n"
    out.write_text(typed, encoding="utf-8")
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "2"]) == 1
    assert out.read_text(encoding="utf-8") == typed


def test_the_scaffold_says_which_command_comes_next(tmp_path, capsys):
    chunks = write_chunks(tmp_path / "chunks.jsonl", scaffold_corpus())
    out = tmp_path / "labels.jsonl"
    assert labels_step.main(["--chunks", str(chunks), "--out", str(out), "--count", "3"]) == 0
    printed = capsys.readouterr().out
    assert "python evals/score.py" in printed
    assert "sections: 1, 1A, 7" in printed
