"""Stage 06: resolve source-local mentions into the entities the graph will hold.

Reuses the tested resolution code in app/graph/construction.py: every mention
stays bound to its chunk and hash, and nothing is merged by similarity. This
stage adds the step a small corpus needs to be readable: mentions that share a
normalized name and an entity type become one proposed node, and every group
keeps the mention list it was built from, so a reader can check the grouping.

Only records that passed stage 05 are resolved: an extraction whose quote or
name could not be found in its own source never becomes a node.

Run:  python pipeline/06_resolve_entities.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.extraction_benchmark import identity
from app.graph.construction import normalized, resolve
from pipeline import support

RECORDS_PATH = support.DATA_DIR / "extraction" / "verified.jsonl"
ENTITIES_PATH = support.DATA_DIR / "graph" / "entities.json"

RESOLUTION_POLICY = ("mentions are grouped into one proposed node when the normalized name and the "
                     "entity type are equal; no similarity merge, no fuzzy match, no alias merge")
EMBEDDING_NOTE = ("app/graph/resolution.py can merge by calibrated embedding similarity, but it needs a "
                  "locally installed embedding model and reviewed match/non-match pairs; this corpus "
                  "has neither yet, so that step is not run here")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One flag: how many nodes the terminal lists."""
    parser = argparse.ArgumentParser(description="Resolve mentions into proposed entities.")
    parser.add_argument("--top", type=int, default=10,
                        help="how many nodes with the most mentions to print (default: 10)")
    return parser.parse_args(argv)


def usable_records(records: List[dict]) -> List[dict]:
    """Records that were accepted and passed verification; anything else contributes no mention."""
    usable = []
    for record in records:
        if not record["accepted"]:
            continue
        verification = record.get("verification") or {}
        if verification.get("passed") is not True:
            continue
        usable.append(record)
    return usable


def mention_chunks(records: List[dict]) -> Dict[str, str]:
    """mention id -> the chunk it came from.

    app/graph/construction.py keys a mention by source hash, chunk id and the
    entity itself, so the same key recovers the chunk the mention belongs to
    without changing that tested code.
    """
    mapping: Dict[str, str] = {}
    for record in records:
        for entity in record["entities"]:
            key = identity([record["source_hash"], record["chunk_id"], entity])
            mapping[key] = record["chunk_id"]
    return mapping


def node_id(normalized_name: str, entity_type: str) -> str:
    """A stable node id from the two things the grouping uses, so a rerun makes the same ids."""
    return identity([normalized_name, entity_type])


def proposed_nodes(mentions: List[dict]) -> List[dict]:
    """One node per normalized name and entity type, in the order mentions first appear."""
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    order: List[Tuple[str, str]] = []
    for mention in mentions:
        key = (normalized(mention["canonical_name"]), mention["entity_type"])
        if key not in groups:
            groups[key] = {"id": node_id(key[0], key[1]),
                           "name": mention["canonical_name"],
                           "normalized_name": key[0], "entity_type": key[1],
                           "aliases": [], "mention_ids": [], "chunk_ids": [],
                           "descriptions": []}
            order.append(key)
        node = groups[key]
        node["mention_ids"].append(mention["mention_id"])
        if mention["chunk_id"] not in node["chunk_ids"]:
            node["chunk_ids"].append(mention["chunk_id"])
        for alias in mention.get("aliases") or []:
            if alias not in node["aliases"]:
                node["aliases"].append(alias)
        node["descriptions"].append({"chunk_id": mention["chunk_id"],
                                     "description": mention.get("description")})
    nodes = []
    for key in order:
        node = groups[key]
        node["mentions"] = len(node["mention_ids"])
        nodes.append(node)
    return nodes


def type_counts(nodes: List[dict]) -> Dict[str, int]:
    """How many nodes each entity type holds."""
    counts: Dict[str, int] = {}
    for node in nodes:
        counts[node["entity_type"]] = counts.get(node["entity_type"], 0) + 1
    return counts


def top_nodes(nodes: List[dict], limit: int) -> List[dict]:
    """The nodes with the most mentions, most first, then by name for a stable order."""
    ordered = sorted(nodes, key=node_order)
    return ordered[:limit]


def node_order(node: Dict[str, Any]) -> Tuple[int, str]:
    """Sort key: most mentions first, then name."""
    return (-node["mentions"], node["normalized_name"])


def build_output(records: List[dict]) -> Dict[str, Any]:
    """The resolution result for one corpus: mentions, proposed nodes and the candidates."""
    usable = usable_records(records)
    resolved = resolve(usable)
    chunks_of = mention_chunks(usable)
    mentions = []
    for mention in resolved["mentions"]:
        mentions.append(dict(mention, chunk_id=chunks_of.get(mention["mention_id"])))
    nodes = proposed_nodes(mentions)
    counts = {"records_with_a_result": len(records), "records_usable": len(usable),
              "records_excluded_by_verification": len(records) - len(usable),
              "mentions": len(mentions), "proposed_nodes": len(nodes),
              "mentions_grouped_into_a_node": len(mentions) - len(nodes),
              "resolution_candidates": len(resolved["resolution_candidates"]),
              "resolved_edges": len(resolved["relationships"]),
              "nodes_by_type": type_counts(nodes)}
    return {"stage": "06_resolve_entities", "policy": RESOLUTION_POLICY,
            "embedding_step": EMBEDDING_NOTE, "counts": counts, "nodes": nodes,
            "mentions": mentions,
            "resolution_candidates": resolved["resolution_candidates"]}


def print_output(output: Dict[str, Any], top: int) -> None:
    """The counts, then the nodes that hold the most mentions."""
    support.show_step("06", "entity resolution")
    counts = output["counts"]
    support.show_row("records usable", str(counts["records_usable"]) + " of "
                     + str(counts["records_with_a_result"]))
    support.show_row("records excluded by verification", counts["records_excluded_by_verification"])
    support.show_row("mentions", counts["mentions"])
    support.show_row("proposed nodes", counts["proposed_nodes"])
    support.show_row("mentions grouped into a node", counts["mentions_grouped_into_a_node"])
    support.show_row("nodes by type", counts["nodes_by_type"])
    support.show_row("same-name candidates left for review", counts["resolution_candidates"])
    print("  most mentioned nodes:")
    for node in top_nodes(output["nodes"], top):
        print("    " + str(node["mentions"]).rjust(4) + "  " + node["entity_type"].ljust(16)
              + node["name"])
    support.show_row("entities file", support.repo_path(ENTITIES_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(RECORDS_PATH, "python pipeline/05_verify_extraction.py")
    records = support.read_jsonl(RECORDS_PATH)
    if not records:
        print("verified.jsonl holds no record, so there is nothing to resolve.")
        print("Run python pipeline/04_extract.py, then python pipeline/05_verify_extraction.py.")
        return 1
    output = build_output(records)
    support.write_json(ENTITIES_PATH, output)
    print_output(output, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
