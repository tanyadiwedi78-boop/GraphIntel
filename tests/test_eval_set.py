"""A fixed eval set, and a scorer that says which field got it wrong."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from app.evaluation.extraction_benchmark import benchmark, identity

MAKE_LABELS = importlib.util.spec_from_file_location(
    "make_labels", Path(__file__).resolve().parent.parent / "scripts" / "make_labels.py")
LABELS_SCRIPT = importlib.util.module_from_spec(MAKE_LABELS)
MAKE_LABELS.loader.exec_module(LABELS_SCRIPT)

RUN_SCRIPT = importlib.util.spec_from_file_location(
    "run_backend_extraction",
    Path(__file__).resolve().parent.parent / "scripts" / "run_backend_extraction.py")
RUNNER = importlib.util.module_from_spec(RUN_SCRIPT)
RUN_SCRIPT.loader.exec_module(RUNNER)

SOURCE = "Acme develops Widget."
TRUTH_ENTITIES = [{"canonical_name": "Acme", "entity_type": "Company"},
                  {"canonical_name": "Widget", "entity_type": "Technology"}]
TRUTH_EDGE = {"relationship_type": "DEVELOPS", "source_entity": "Acme",
              "target_entity": "Widget"}


def scored():
    predicted_entities = [{"canonical_name": "Acme", "entity_type": "Company"},
                          {"canonical_name": "Widget", "entity_type": "Industry"}]
    predicted_edge = dict(TRUTH_EDGE, evidence=SOURCE, confidence=0.9)
    observation = {"accepted": True, "entities": predicted_entities,
                   "relationships": [predicted_edge]}
    labels = {"c": {"reviewed": True, "source_hash": identity(SOURCE),
                    "entities": TRUTH_ENTITIES, "relationships": [TRUTH_EDGE]}}
    return benchmark({"c": SOURCE}, {"c": observation}, labels=labels,
                     expanded_contract=True)


def test_a_right_name_with_the_wrong_type_shows_up_in_the_type_number_only():
    report = scored()
    assert report["entity_precision"]["value"] == 0.5
    assert report["entity_name_precision"]["value"] == 1.0
    assert report["entity_name_recall"]["value"] == 1.0
    assert report["entity_type_accuracy"]["value"] == 0.5
    assert report["relationship_endpoint_precision"]["value"] == 1.0
    assert report["relationship_type_accuracy"]["value"] == 1.0


def chunk(number, form="10-K", item_id="1A", table=False):
    return {"chunk_id": "c" + str(number), "text": "Acme text " + str(number),
            "form": form, "item_id": item_id, "is_table": table,
            "ticker": "ACME", "accession": "a" + str(number), "est_tokens": 10}


def write_chunks(path, chunks):
    path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    return path


def run_labels(tmp_path, argv):
    old = sys.argv
    sys.argv = ["make_labels.py"] + argv
    try:
        assert LABELS_SCRIPT.main() == 0
    finally:
        sys.argv = old


def test_the_eval_set_and_its_labels_are_written_together_and_repeat_exactly(tmp_path):
    chunks = [chunk(1), chunk(2), chunk(3, form="10-Q", item_id="DOCUMENT"),
              chunk(4, table=True)]
    source = write_chunks(tmp_path / "chunks.jsonl", chunks)
    first = tmp_path / "eval_set.jsonl"
    run_labels(tmp_path, ["--chunks", str(source), "--count", "3",
                          "--out", str(tmp_path / "labels.json"),
                          "--chunks-out", str(first),
                          "--manifest", str(tmp_path / "manifest.json")])
    picked = [json.loads(line) for line in first.read_text().splitlines()]
    template = json.loads((tmp_path / "labels.json").read_text())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(picked) == 3
    assert sorted(template) == sorted(c["chunk_id"] for c in picked)
    assert all(entry["reviewed"] is False for entry in template.values())
    assert all(entry["entities"] == [] for entry in template.values())
    assert manifest["count"] == 3
    assert len(manifest["chunk_ids_sha256"]) == 64

    second = tmp_path / "again.jsonl"
    run_labels(tmp_path, ["--chunks", str(source), "--count", "3",
                          "--out", str(tmp_path / "labels2.json"),
                          "--chunks-out", str(second),
                          "--manifest", str(tmp_path / "manifest2.json")])
    assert first.read_text() == second.read_text()
    assert manifest["chunk_ids_sha256"] == json.loads(
        (tmp_path / "manifest2.json").read_text())["chunk_ids_sha256"]


def test_a_run_can_be_pinned_to_one_chunk_file(tmp_path):
    source = write_chunks(tmp_path / "eval_set.jsonl", [chunk(9)])
    args = RUNNER.parse_args(["--chunks-file", str(source), "--chunks", "200"])
    assert args.chunks_file == str(source)
    assert RUNNER.read_chunks(Path(args.chunks_file), 200)[0]["chunk_id"] == "c9"
