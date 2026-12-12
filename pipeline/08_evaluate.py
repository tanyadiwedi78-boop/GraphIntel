"""Stage 08: score the extraction and write one report to paste into the README.

Reuses the tested benchmark in app/evaluation/extraction_benchmark.py: per-field
precision and recall against reviewed labels, quote containment, coverage and
schema pass rate. Beside those it reports the numbers the rest of the pipeline
measured: the schema error rate from the run, the empty rate, what the boilerplate
filter saved and how many records verification held back.

Without a labels file the precision and recall stay "Not measured" instead of
becoming a made-up number, and the label-free measures still run, so a fresh
corpus has an honest report on day one.

Run:  python pipeline/08_evaluate.py
      python pipeline/08_evaluate.py --labels pipeline/labels/example.json
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.extraction_benchmark import benchmark
from app.graph.ontology import OntologyError, load_ontology
from pipeline import support

CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks_kept.jsonl"
RECORDS_PATH = support.DATA_DIR / "extraction" / "verified.jsonl"
RUN_REPORT_PATH = support.DATA_DIR / "extraction" / "run_report.json"
VERIFICATION_PATH = support.DATA_DIR / "extraction" / "verification_report.json"
FILTER_REPORT_PATH = support.DATA_DIR / "chunks" / "filter_report.json"
NODES_PATH = support.DATA_DIR / "graph" / "nodes.json"
EDGES_PATH = support.DATA_DIR / "graph" / "edges.json"
ONTOLOGY_PATH = support.REPO_ROOT / "configs" / "ontology.json"
REPORT_JSON = support.REPORTS_DIR / "eval_report.json"
REPORT_MARKDOWN = support.REPORTS_DIR / "eval_report.md"

QUALITY_METRICS = ("entity_precision", "entity_recall", "entity_f1",
                   "entity_name_precision", "entity_name_recall",
                   "entity_type_accuracy",
                   "relationship_precision", "relationship_recall", "relationship_f1",
                   "relationship_endpoint_precision", "relationship_endpoint_recall",
                   "relationship_type_accuracy",
                   "quote_containment_rate", "exact_quote_containment_rate",
                   "json_schema_pass_rate")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One optional flag: a reviewed labels file to score precision and recall against."""
    parser = argparse.ArgumentParser(description="Score the extraction and write the eval report.")
    parser.add_argument("--labels", default="",
                        help="reviewed labels JSON; without it only label-free measures are reported")
    return parser.parse_args(argv)


def chunk_texts(chunks: List[dict]) -> Dict[str, str]:
    """chunk id -> text, the shape the benchmark scores against."""
    texts: Dict[str, str] = {}
    for chunk in chunks:
        texts[chunk["chunk_id"]] = chunk["text"]
    return texts


def observations(records: List[dict]) -> Dict[str, dict]:
    """chunk id -> what the extraction returned, for the chunks that have a saved result."""
    rows: Dict[str, dict] = {}
    for record in records:
        rows[record["chunk_id"]] = {"raw_text": record.get("raw_text"),
                                    "accepted": record["accepted"],
                                    "entities": record.get("entities") or [],
                                    "relationships": record.get("relationships") or [],
                                    "latency_seconds": record.get("latency_seconds")}
    return rows


def ratio(numerator: int, denominator: int) -> Optional[float]:
    """A share, or nothing when the denominator is zero, never a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def empty_findings(records: List[dict]) -> Dict[str, Any]:
    """How often an accepted answer carried nothing, which is the quiet failure mode."""
    accepted = 0
    empty_entities = 0
    empty_relationships = 0
    stored_empty = 0
    for record in records:
        if record.get("empty"):
            stored_empty = stored_empty + 1
        if not record["accepted"]:
            continue
        accepted = accepted + 1
        if not record["entities"]:
            empty_entities = empty_entities + 1
        if not record["relationships"]:
            empty_relationships = empty_relationships + 1
    return {"accepted_chunks": accepted,
            "chunks_with_no_entities": empty_entities,
            "chunks_with_no_relationships": empty_relationships,
            "empty_entity_rate": ratio(empty_entities, accepted),
            "empty_relationship_rate": ratio(empty_relationships, accepted),
            "answers_stored_as_empty": stored_empty}


def schema_rate_findings() -> Dict[str, Any]:
    """The schema error rate the extraction run measured, carried into the eval report."""
    if not RUN_REPORT_PATH.exists():
        return {"status": "no run report; run python pipeline/04_extract.py"}
    report = support.read_json(RUN_REPORT_PATH)
    schema = report.get("schema_errors") or {}
    return {"status": "measured in the extraction run",
            "schema_error_rate": schema.get("schema_error_rate"),
            "schema_error_attempts": schema.get("schema_error_attempts"),
            "attempts": schema.get("attempts"),
            "repair_rate": schema.get("repair_rate"),
            "by_problem": schema.get("by_problem")}


def verification_findings() -> Dict[str, Any]:
    """How many records verification held back, and why."""
    if not VERIFICATION_PATH.exists():
        return {"status": "no verification report; run python pipeline/05_verify_extraction.py"}
    report = support.read_json(VERIFICATION_PATH)
    return {"status": "checked", "records_checked": report["records_checked"],
            "records_passed": report["records_passed"],
            "records_failed": report["records_failed"],
            "by_reason": report["by_reason"]}


def filter_findings() -> Dict[str, Any]:
    """What the boilerplate filter kept out of the model, in chunks and estimated tokens."""
    if not FILTER_REPORT_PATH.exists():
        return {"status": "no filter report; run python pipeline/03_filter_boilerplate.py"}
    report = support.read_json(FILTER_REPORT_PATH)
    return {"status": "measured", "chunks_dropped": report["chunks_dropped"],
            "tokens_dropped": report["tokens_dropped"],
            "token_saving_share": report["token_saving_share"],
            "by_reason": report["by_reason"]}


def graph_findings() -> Dict[str, Any]:
    """Graph size when stage 07 has run, so one report holds the whole picture."""
    if not NODES_PATH.exists() or not EDGES_PATH.exists():
        return {"status": "not built yet; run python pipeline/07_build_graph.py"}
    nodes = support.read_json(NODES_PATH)
    edges = support.read_json(EDGES_PATH)
    return {"status": "built", "nodes": len(nodes), "edges": len(edges)}


def build_report(chunks: List[dict], records: List[dict], labels: Dict[str, Any],
                 labels_source: str, ontology: Any) -> Dict[str, Any]:
    """The benchmark result plus the measures the rest of the pipeline reports beside it."""
    scored = benchmark(chunk_texts(chunks), observations(records), labels=labels,
                       expanded_contract=True, ontology=ontology)
    metrics: Dict[str, Any] = {}
    for name in QUALITY_METRICS:
        metric = scored.get(name)
        if isinstance(metric, dict):
            metrics[name] = {"value": metric.get("value"), "status": metric.get("status"),
                             "numerator": metric.get("numerator"),
                             "denominator": metric.get("denominator")}
    return {"stage": "08_evaluate", "built_at": datetime.now(timezone.utc).isoformat(),
            "chunks_planned": len(chunks), "records_with_a_result": len(records),
            "chunks_without_a_result": len(chunks) - len(records),
            "labels": labels_source, "metrics": metrics,
            "empty": empty_findings(records), "schema": schema_rate_findings(),
            "verification": verification_findings(), "filter": filter_findings(),
            "graph": graph_findings(),
            "coverage": scored.get("coverage"), "benchmark": scored,
            "not_measured": not_measured_notes(labels, scored)}


def not_measured_notes(labels: Dict[str, Any], scored: Dict[str, Any]) -> List[str]:
    """What this report cannot say yet, so a reader is not left to assume it was measured."""
    notes = []
    if not labels:
        notes.append("precision and recall need reviewed labels; pass --labels to score them")
    if not scored["coverage"]["reviewed_evidence"]:
        notes.append("semantic evidence accuracy needs reviewed evidence marks; only quote "
                     "containment is measured here")
    notes.append("cost per 1000 chunks is not reported: every provider in this pipeline is free, "
                 "so there is no invoice to measure, only tokens")
    return notes


def metric_cell(metric: Optional[Dict[str, Any]]) -> str:
    """One table cell: the number when measured, otherwise the status in words."""
    if not isinstance(metric, dict):
        return "Not measured"
    value = metric.get("value")
    if not isinstance(value, (int, float)):
        return "Not measured"
    return str(round(value, 3))


def markdown_report(report: Dict[str, Any]) -> str:
    """One markdown page, so the numbers can go into a README without retyping them."""
    lines = ["# GraphIntel clean pipeline: extraction evaluation", ""]
    lines.append("Built " + report["built_at"] + ". Labels: " + report["labels"] + ".")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for name in QUALITY_METRICS:
        lines.append("| " + name + " | " + metric_cell(report["metrics"].get(name)) + " |")
    empty = report["empty"]
    lines.append("| empty_entity_rate | " + str(empty["empty_entity_rate"]) + " |")
    lines.append("| empty_relationship_rate | " + str(empty["empty_relationship_rate"]) + " |")
    schema = report["schema"]
    lines.append("| schema_error_rate | " + str(schema.get("schema_error_rate")) + " |")
    lines.append("| repair_rate | " + str(schema.get("repair_rate")) + " |")
    lines.append("")
    lines.append("| coverage | value |")
    lines.append("| --- | --- |")
    lines.append("| chunks planned | " + str(report["chunks_planned"]) + " |")
    lines.append("| chunks with a stored result | " + str(report["records_with_a_result"]) + " |")
    lines.append("| chunks without a result | " + str(report["chunks_without_a_result"]) + " |")
    coverage = report["coverage"]
    lines.append("| accepted answers | " + str(coverage["accepted"]) + " |")
    lines.append("| predicted relationships | " + str(coverage["predicted_relationships"]) + " |")
    lines.append("| reviewed labels | " + str(coverage["reviewed_labels"]) + " |")
    verification = report["verification"]
    lines.append("| records failed verification | " + str(verification.get("records_failed")) + " |")
    boilerplate = report["filter"]
    lines.append("| boilerplate chunks dropped | " + str(boilerplate.get("chunks_dropped")) + " |")
    lines.append("| boilerplate tokens saved | " + str(boilerplate.get("tokens_dropped")) + " |")
    graph = report["graph"]
    if graph.get("status") == "built":
        lines.append("| graph nodes | " + str(graph["nodes"]) + " |")
        lines.append("| graph edges | " + str(graph["edges"]) + " |")
    lines.append("")
    lines.append("Not measured:")
    for note in report["not_measured"]:
        lines.append("- " + note)
    return "\n".join(lines) + "\n"


def print_report(report: Dict[str, Any]) -> None:
    """The same numbers in the terminal, in the order a reader asks for them."""
    support.show_step("08", "evaluation")
    support.show_row("chunks planned", report["chunks_planned"])
    support.show_row("chunks with a stored result", report["records_with_a_result"])
    support.show_row("labels", report["labels"])
    for name in QUALITY_METRICS:
        support.show_row(name, metric_cell(report["metrics"].get(name)))
    empty = report["empty"]
    support.show_row("empty entity rate", empty["empty_entity_rate"])
    support.show_row("empty relationship rate", empty["empty_relationship_rate"])
    support.show_row("schema error rate", report["schema"].get("schema_error_rate"))
    support.show_row("records failed verification",
                     report["verification"].get("records_failed"))
    support.show_row("boilerplate tokens saved", report["filter"].get("tokens_dropped"))
    support.show_row("graph", report["graph"])
    support.show_row("report", support.repo_path(REPORT_MARKDOWN))


def load_labels(path: str) -> Dict[str, Any]:
    """The reviewed labels file, or an empty map when none was given."""
    if not path:
        return {}
    labels = support.read_json(Path(path))
    if not isinstance(labels, dict):
        raise SystemExit("The labels file must be a JSON object keyed by chunk id.")
    return labels


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(CHUNKS_PATH, "python pipeline/03_filter_boilerplate.py")
    support.require_file(RECORDS_PATH, "python pipeline/05_verify_extraction.py")
    chunks = support.read_jsonl(CHUNKS_PATH)
    records = support.read_jsonl(RECORDS_PATH)
    try:
        ontology = load_ontology(ONTOLOGY_PATH)
    except OntologyError as error:
        print("Ontology problem: " + str(error))
        return 1
    labels = load_labels(args.labels)
    labels_source = "none (label-free measures only)"
    if args.labels:
        labels_source = args.labels
    report = build_report(chunks, records, labels, labels_source, ontology)
    support.write_json(REPORT_JSON, report)
    REPORT_MARKDOWN.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MARKDOWN.write_text(markdown_report(report), encoding="utf-8")
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
