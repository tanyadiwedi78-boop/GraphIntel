"""Stage 07: build the graph: nodes, edges with their citation, and the Neo4j plan.

The graph document is written every run, because it is what a reader can check:
one node per proposed entity, one edge per extracted relationship, each edge
carrying its chunk id, its verbatim evidence, the filing it came from and the
run that produced it, so any node can be traced back to its sentence.

Only records that passed stage 05 are used. The Neo4j plan is written only from
a review file: app/graph/construction.py refuses to build write statements for
an entity or an edge that no person has marked as supported by its source, and
that refusal is kept here rather than worked around.

Run:  python pipeline/07_build_graph.py
      python pipeline/07_build_graph.py --evidence-reviews reviews/graph-reviews.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.extraction_benchmark import identity
from app.graph.construction import graph_plan
from pipeline import support

RECORDS_PATH = support.DATA_DIR / "extraction" / "verified.jsonl"
ENTITIES_PATH = support.DATA_DIR / "graph" / "entities.json"
NODES_PATH = support.DATA_DIR / "graph" / "nodes.json"
EDGES_PATH = support.DATA_DIR / "graph" / "edges.json"
PLAN_PATH = support.DATA_DIR / "graph" / "neo4j_plan.json"

PLAN_WITHOUT_REVIEWS = ("no Neo4j plan was written: app/graph/construction.py needs a reviewed "
                        "supported mark for every entity and every edge, and this run has no "
                        "review file. The nodes and edges files above are the reviewable graph.")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One optional flag: the review file the Neo4j plan is built from."""
    parser = argparse.ArgumentParser(description="Build the graph document and the Neo4j plan.")
    parser.add_argument("--evidence-reviews", default="",
                        help="JSON file of reviewed supported marks; without it no Neo4j plan is written")
    return parser.parse_args(argv)


def usable_records(records: List[dict]) -> List[dict]:
    """Records that were accepted and passed verification."""
    usable = []
    for record in records:
        if not record["accepted"]:
            continue
        verification = record.get("verification") or {}
        if verification.get("passed") is not True:
            continue
        usable.append(record)
    return usable


def node_by_mention(nodes: List[dict]) -> Dict[str, str]:
    """mention id -> node id, from the grouping stage 06 wrote."""
    lookup: Dict[str, str] = {}
    for node in nodes:
        for mention_id in node["mention_ids"]:
            lookup[mention_id] = node["id"]
    return lookup


def node_of_name(mentions: List[dict], mention_to_node: Dict[str, str]) -> Dict[Tuple[str, str], str]:
    """(chunk id, extracted name) -> node id, which is how a relationship names its endpoints."""
    lookup: Dict[Tuple[str, str], str] = {}
    for mention in mentions:
        key = (mention["chunk_id"], mention["canonical_name"])
        lookup[key] = mention_to_node[mention["mention_id"]]
    return lookup


def build_edges(records: List[dict], endpoints: Dict[Tuple[str, str], str]) -> List[dict]:
    """One edge per extracted relationship, with the citation fields the graph needs."""
    edges = []
    for record in records:
        if not record["accepted"]:
            continue
        for edge in record["relationships"]:
            source_id = endpoints.get((record["chunk_id"], edge["source_entity"]))
            target_id = endpoints.get((record["chunk_id"], edge["target_entity"]))
            if source_id is None or target_id is None:
                continue
            edges.append({"id": identity([record["chunk_id"], edge]),
                          "source_id": source_id, "target_id": target_id,
                          "source_name": edge["source_entity"],
                          "target_name": edge["target_entity"],
                          "relationship_type": edge["relationship_type"],
                          "source_chunk_id": record["chunk_id"],
                          "evidence": edge["evidence"],
                          "confidence": edge.get("confidence"),
                          "company": record.get("company"), "form": record.get("form"),
                          "period": record.get("period"), "section": record.get("section"),
                          "accession": record.get("accession"), "filed": record.get("filed"),
                          "provider": record.get("provider"),
                          "served_model": record.get("served_model"),
                          "run_id": record.get("run_id"),
                          "extracted_at": record.get("extracted_at")})
    return edges


def company_lookup(companies: List[dict]) -> Dict[str, str]:
    """Every name and alias of a corpus company, casefolded, pointing at the company name."""
    lookup: Dict[str, str] = {}
    for company in companies:
        names = [company["name"]] + list(company.get("aliases") or [])
        for name in names:
            lookup[name.casefold()] = company["name"]
    return lookup


def company_of(node: Optional[dict], lookup: Dict[str, str]) -> Optional[str]:
    """Which corpus company this node is, or nothing when it is not one of the three."""
    if node is None:
        return None
    return lookup.get(str(node["name"]).casefold())


def graph_counts(nodes: List[dict], edges: List[dict], companies: List[dict]) -> Dict[str, Any]:
    """Edge counts by type, plus the cross-company edges the corpus was chosen for."""
    nodes_by_id = {}
    for node in nodes:
        nodes_by_id[node["id"]] = node
    lookup = company_lookup(companies)
    by_type: Dict[str, int] = {}
    cross_company: Dict[str, int] = {}
    partner_edges = 0
    for edge in edges:
        relation = edge["relationship_type"]
        by_type[relation] = by_type.get(relation, 0) + 1
        source_company = company_of(nodes_by_id.get(edge["source_id"]), lookup)
        target_company = company_of(nodes_by_id.get(edge["target_id"]), lookup)
        if source_company is not None and target_company is not None:
            if source_company == target_company:
                continue
            pair = source_company + " -> " + target_company
            cross_company[pair] = cross_company.get(pair, 0) + 1
            continue
        if source_company is not None or target_company is not None:
            partner_edges = partner_edges + 1
    return {"nodes": len(nodes), "edges": len(edges), "edges_by_type": by_type,
            "cross_company_edges": sum(cross_company.values()),
            "cross_company_by_pair": cross_company,
            "edges_with_one_corpus_company": partner_edges}


def evidence_review_map(review_file: Dict[str, Any], records: List[dict]) -> Dict[str, Dict[str, dict]]:
    """A yes/no review file as the source-bound map graph_plan expects.

    The file names a chunk id, then the hashes of the entities and relationships a
    person marked as supported by that chunk's text. Only true marks are passed on.
    """
    by_chunk = {}
    for record in records:
        by_chunk[record["chunk_id"]] = record
    reviews = review_file.get("reviews") or {}
    mapped: Dict[str, Dict[str, dict]] = {}
    for chunk_id in reviews:
        record = by_chunk.get(chunk_id)
        if record is None:
            raise SystemExit("The review file names a chunk this run has no record for: " + chunk_id)
        decisions = reviews[chunk_id]
        chunk_map: Dict[str, dict] = {}
        for entity in record["entities"]:
            if decisions.get("entities", {}).get(identity(entity)) is True:
                chunk_map[identity(entity)] = {"reviewed": True, "supported": True,
                                               "source_hash": record["source_hash"]}
        for edge in record["relationships"]:
            if decisions.get("relationships", {}).get(identity(edge)) is True:
                chunk_map[identity(edge)] = {"reviewed": True, "supported": True,
                                             "source_hash": record["source_hash"]}
        mapped[chunk_id] = chunk_map
    return mapped


def write_plan(records: List[dict], review_path: str) -> Dict[str, Any]:
    """The Neo4j plan from a review file, or the reason it was not written."""
    if not review_path:
        return {"status": "not written", "reason": PLAN_WITHOUT_REVIEWS}
    review_file = support.read_json(Path(review_path))
    reviews = evidence_review_map(review_file, records)
    merges = review_file.get("merges") or []
    try:
        plan = graph_plan(records, merges, reviews)
    except ValueError as error:
        return {"status": "not written", "reason": str(error)}
    support.write_json(PLAN_PATH, plan)
    return {"status": "written", "file": support.repo_path(PLAN_PATH),
            "statements": len(plan["statements"]),
            "writes_performed": plan["writes_performed"]}


def print_output(counts: Dict[str, Any], plan: Dict[str, Any]) -> None:
    """Graph size, edge types and the cross-company edges, then the plan status."""
    support.show_step("07", "graph")
    support.show_row("nodes", counts["nodes"])
    support.show_row("edges", counts["edges"])
    support.show_row("edges by type", counts["edges_by_type"])
    support.show_row("cross-company edges", counts["cross_company_edges"])
    for pair in counts["cross_company_by_pair"]:
        print("    " + str(counts["cross_company_by_pair"][pair]).rjust(4) + "  " + pair)
    support.show_row("edges naming one corpus company", counts["edges_with_one_corpus_company"])
    support.show_row("nodes file", support.repo_path(NODES_PATH))
    support.show_row("edges file", support.repo_path(EDGES_PATH))
    support.show_row("Neo4j plan", plan["status"])
    if plan["status"] != "written":
        print("    " + plan["reason"])


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(ENTITIES_PATH, "python pipeline/06_resolve_entities.py")
    support.require_file(RECORDS_PATH, "python pipeline/05_verify_extraction.py")
    entities = support.read_json(ENTITIES_PATH)
    records = usable_records(support.read_jsonl(RECORDS_PATH))
    config = support.read_json(support.CORPUS_CONFIG)
    nodes = entities["nodes"]
    endpoints = node_of_name(entities["mentions"], node_by_mention(nodes))
    edges = build_edges(records, endpoints)
    counts = graph_counts(nodes, edges, config["companies"])
    support.write_json(NODES_PATH, nodes)
    support.write_json(EDGES_PATH, edges)
    plan = write_plan(records, args.evidence_reviews)
    print_output(counts, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
