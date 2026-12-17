"""Step 05 of the extraction phase: write the resolved graph to Neo4j.

Step 04 produces one entity per cluster; the records still point at the per-chunk
entity ids extraction wrote. This step maps every relationship endpoint through the
cluster it belongs to, so an edge joins two real nodes, and writes the result.

The write is idempotent by construction, which is what architecture.md asks for: MERGE
rather than CREATE, a uniqueness constraint on the entity id, and an edge keyed by its
source chunk so a re-run updates the evidence instead of duplicating the edge. The
relationship type travels as a property, never as Cypher text, so nothing a model wrote
can become part of a statement.

Nothing touches a database unless --write is passed. The default run is a dry run: it
writes the plan, the node rows and the edge rows under data/extraction_phase/, prints
what would be written, and connects to nothing. With --write it reads the connection
from NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD, from .env or from the environment, and a
value already in the environment wins; the password is never asked for in chat. If the
driver is missing or the server is not reachable, the plan is still written and the
reason is printed.

Every edge carries the evidence sentence, the fiscal year and the source chunk id as
properties, so any node in the graph can be traced back to the sentence that justified
it.

Run:  python app/extraction/05_write_graph.py
      python app/extraction/05_write_graph.py --write
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import (newest_record_per_chunk, read_json_lines,
                                            say_unreadable)
from app.extraction.extract_prompts import load_vocabulary

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
RECORDS_PATH = DATA_DIR / "records.jsonl"
ENTITIES_PATH = DATA_DIR / "entities.json"
PLAN_PATH = DATA_DIR / "graph_plan.json"
NODES_PATH = DATA_DIR / "graph_nodes.json"
EDGES_PATH = DATA_DIR / "graph_edges.json"

NODE_LABEL = "Entity"
EDGE_LABEL = "RELATED"
BATCH_ROWS = 500
MAX_PLAN_ROWS = 20
DEFAULT_URI = "bolt://localhost:7687"
DEFAULT_USER = "neo4j"

CONSTRAINT_STATEMENT = ("CREATE CONSTRAINT entity_id IF NOT EXISTS "
                        "FOR (e:" + NODE_LABEL + ") REQUIRE e.id IS UNIQUE")
NODE_STATEMENT = ("UNWIND $rows AS row\n"
                  "MERGE (e:" + NODE_LABEL + " {id: row.id})\n"
                  "SET e.name = row.name, e.type = row.type, e.aliases = row.aliases, "
                  "e.descriptions = row.descriptions, e.chunk_ids = row.chunk_ids")
# The edge key includes the chunk, so two chunks asserting the same edge keep two
# pieces of evidence and a re-run updates them instead of adding a third.
EDGE_STATEMENT = ("UNWIND $rows AS row\n"
                  "MATCH (s:" + NODE_LABEL + " {id: row.source_id})\n"
                  "MATCH (t:" + NODE_LABEL + " {id: row.target_id})\n"
                  "MERGE (s)-[r:" + EDGE_LABEL + " {type: row.type, "
                  "source_chunk_id: row.source_chunk_id}]->(t)\n"
                  "SET r.evidence = row.evidence, r.fiscal_year = row.fiscal_year")


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_env_file(path: Path = None) -> None:
    """Read .env into the environment, leaving anything already set alone.

    This has to run before parse_args: NEO4J_URI and NEO4J_USER are read from the
    environment as the flag defaults, so a value that arrives later never becomes one.
    A missing python-dotenv is not an error, because a shell that exports the values
    itself never needed the file.
    """
    env_path = Path(path) if path is not None else REPO_ROOT / ".env"
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_path, override=False)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """What to read, and whether to actually write."""
    parser = argparse.ArgumentParser(description="Write the resolved graph to Neo4j.")
    parser.add_argument("--records", default=str(RECORDS_PATH), help="the records file")
    parser.add_argument("--entities", default=str(ENTITIES_PATH),
                        help="the resolved entities step 04 wrote")
    parser.add_argument("--write", action="store_true",
                        help="write to Neo4j; without it this is a dry run that writes the plan only")
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", DEFAULT_URI),
                        help="Neo4j URI (default: NEO4J_URI or " + DEFAULT_URI + ")")
    parser.add_argument("--user", default=os.environ.get("NEO4J_USER", DEFAULT_USER),
                        help="Neo4j user (default: NEO4J_USER or " + DEFAULT_USER + ")")
    parser.add_argument("--batch-rows", type=int, default=BATCH_ROWS,
                        help="rows per write batch (default: " + str(BATCH_ROWS) + ")")
    return parser.parse_args(argv)


def load_json_list(path: Path, what: str) -> List[Dict[str, Any]]:
    """A JSON array from disk, or a clear stop when it is missing or not an array."""
    if not Path(path).exists():
        raise SystemExit("The " + what + " file does not exist: " + str(path)
                         + "\nRun the step before this one first.")
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise SystemExit("The " + what + " file is not a JSON array: " + str(path))
    return loaded


def load_json_lines(path: Path) -> List[Dict[str, Any]]:
    """Every record line, or a clear stop when the file is missing."""
    if not Path(path).exists():
        raise SystemExit("The records file does not exist: " + str(path)
                         + "\nRun python app/extraction/02_extract.py first.")
    rows, bad = read_json_lines(Path(path))
    say_unreadable(Path(path), bad)
    return rows


def entity_index(entities: List[Dict[str, Any]]) -> Dict[Tuple[str, str], str]:
    """(chunk id, the id extraction wrote) -> the resolved cluster id."""
    index: Dict[Tuple[str, str], str] = {}
    for entity in entities:
        canonical_id = str(entity.get("canonical_id") or "")
        for mention in entity.get("mentions") or []:
            chunk_id = str(mention.get("chunk_id") or "")
            record_id = str(mention.get("record_id") or "")
            if chunk_id and record_id:
                index[(chunk_id, record_id)] = canonical_id
    return index


def build_nodes(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per cluster, in the shape the node statement expects."""
    nodes = []
    for entity in entities:
        canonical_id = str(entity.get("canonical_id") or "")
        if not canonical_id:
            continue
        nodes.append({"id": canonical_id,
                      "name": str(entity.get("canonical_name") or ""),
                      "type": str(entity.get("type") or ""),
                      "aliases": [str(alias) for alias in entity.get("aliases") or []],
                      "descriptions": [str(text) for text in entity.get("descriptions") or []],
                      "chunk_ids": [str(chunk) for chunk in entity.get("chunk_ids") or []]})
    return nodes


def build_edges(records: List[Dict[str, Any]], index: Dict[Tuple[str, str], str],
                vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """One row per relationship, with its endpoints resolved and its citation kept."""
    allowed = list(vocabulary["relationship_types"].keys())
    edges: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str, str, str], int] = {}
    unknown_type = 0
    missing_endpoint = 0
    self_loop = 0
    duplicates = 0
    for record in records:
        metadata = record.get("metadata") or {}
        chunk_id = str(metadata.get("chunk_id") or "")
        for row in record.get("relationships") or []:
            kind = str(row.get("type") or "")
            if kind not in allowed:
                unknown_type = unknown_type + 1
                continue
            source_id = index.get((chunk_id, str(row.get("source") or "")))
            target_id = index.get((chunk_id, str(row.get("target") or "")))
            if not source_id or not target_id:
                missing_endpoint = missing_endpoint + 1
                continue
            if source_id == target_id:
                # Two spellings of one entity, joined by resolution: the edge is now a loop.
                self_loop = self_loop + 1
                continue
            key = (source_id, kind, target_id, chunk_id)
            if key in seen:
                duplicates = duplicates + 1
                continue
            seen[key] = 1
            edges.append({"source_id": source_id, "target_id": target_id, "type": kind,
                          "evidence": str(row.get("evidence") or ""),
                          "fiscal_year": row.get("fiscal_year"),
                          "source_chunk_id": chunk_id})
    return {"edges": edges, "unknown_type": unknown_type,
            "missing_endpoint": missing_endpoint, "self_loop": self_loop,
            "duplicates": duplicates}


def build_plan(nodes: List[Dict[str, Any]], built: Dict[str, Any]) -> Dict[str, Any]:
    """What a dry run writes: the statements, the counts, and the first rows of each."""
    edges = built["edges"]
    return {"step": "05_write_graph", "built_at": datetime.now(timezone.utc).isoformat(),
            "written": False, "uri": "",
            "label": NODE_LABEL, "edge_label": EDGE_LABEL,
            "constraint": CONSTRAINT_STATEMENT,
            "statements": {"nodes": NODE_STATEMENT, "edges": EDGE_STATEMENT},
            "counts": {"nodes": len(nodes), "edges": len(edges),
                       "edges_unknown_type": built["unknown_type"],
                       "edges_missing_endpoint": built["missing_endpoint"],
                       "edges_self_loop": built["self_loop"],
                       "edges_duplicate": built["duplicates"]},
            "sample_nodes": nodes[:MAX_PLAN_ROWS],
            "sample_edges": edges[:MAX_PLAN_ROWS]}


def open_driver(uri: str, user: str, password: str) -> Tuple[Optional[Any], str]:
    """A Neo4j driver, or the reason there is none, with the package named."""
    try:
        from neo4j import GraphDatabase
    except ImportError:
        return None, ("the neo4j package is not installed in this environment. "
                      "Install it with: pip install neo4j")
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
    except Exception as error:
        return None, ("could not reach Neo4j at " + uri + " (" + type(error).__name__
                      + "). Start it, or set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD.")
    return driver, ""


def run_statement(driver: Any, statement: str, rows: List[Dict[str, Any]] = None) -> None:
    """Run one statement, with parameters when it takes a batch of rows."""
    if rows is None:
        driver.execute_query(statement)
        return
    driver.execute_query(statement, {"rows": rows})


def batches(rows: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    """The rows in batches, so one request never carries the whole graph."""
    if size <= 0:
        size = BATCH_ROWS
    grouped = []
    start = 0
    while start < len(rows):
        grouped.append(rows[start:start + size])
        start = start + size
    return grouped


def write_graph(driver: Any, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]],
                batch_rows: int) -> Dict[str, int]:
    """Constraint first, then the nodes, then the edges, each in batches."""
    run_statement(driver, CONSTRAINT_STATEMENT)
    node_batches = batches(nodes, batch_rows)
    for rows in node_batches:
        run_statement(driver, NODE_STATEMENT, rows)
    edge_batches = batches(edges, batch_rows)
    for rows in edge_batches:
        run_statement(driver, EDGE_STATEMENT, rows)
    return {"nodes": len(nodes), "edges": len(edges),
            "node_batches": len(node_batches), "edge_batches": len(edge_batches)}


def print_summary(plan: Dict[str, Any], written: Optional[Dict[str, int]],
                  reason: str) -> None:
    """What would be written, and what was."""
    counts = plan["counts"]
    print("")
    print("Step 05: write the graph")
    print("  " + "nodes".ljust(36) + str(counts["nodes"]))
    print("  " + "edges".ljust(36) + str(counts["edges"]))
    print("  " + "edges dropped, unknown type".ljust(36) + str(counts["edges_unknown_type"]))
    print("  " + "edges dropped, endpoint missing".ljust(36)
          + str(counts["edges_missing_endpoint"]))
    print("  " + "edges dropped, both ends one entity".ljust(36)
          + str(counts["edges_self_loop"]))
    print("  " + "edges dropped, duplicate in run".ljust(36)
          + str(counts["edges_duplicate"]))
    if written is None:
        print("  " + "database".ljust(36) + "not touched (dry run)")
        if reason:
            print("    " + reason)
        print("  " + "plan".ljust(36) + shown_path(PLAN_PATH))
        print("  " + "nodes for review".ljust(36) + shown_path(NODES_PATH))
        print("  " + "edges for review".ljust(36) + shown_path(EDGES_PATH))
        print("  nothing was written. Add --write to write it.")
        return
    print("  " + "written to".ljust(36) + plan["uri"])
    print("  " + "nodes written".ljust(36) + str(written["nodes"])
          + " in " + str(written["node_batches"]) + " batches")
    print("  " + "edges written".ljust(36) + str(written["edges"])
          + " in " + str(written["edge_batches"]) + " batches")
    print("  " + "plan".ljust(36) + shown_path(PLAN_PATH))


def main(argv: List[str] = None) -> int:
    load_env_file()
    args = parse_args(argv)
    entities = load_json_list(Path(args.entities), "entities")
    records = load_json_lines(Path(args.records))
    records, older = newest_record_per_chunk(records)
    if older:
        print("  " + str(older) + " older record(s) skipped: a chunk is graphed from the "
              "newest line written for it")
    vocabulary = load_vocabulary()
    nodes = build_nodes(entities)
    if not nodes:
        print("No resolved entity to write: " + shown_path(Path(args.entities)) + " is empty.")
        print("Run python app/extraction/04_resolve.py first.")
        return 1
    index = entity_index(entities)
    built = build_edges(records, index, vocabulary)
    plan = build_plan(nodes, built)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    NODES_PATH.write_text(json.dumps(nodes, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    EDGES_PATH.write_text(json.dumps(built["edges"], ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    if not args.write:
        PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        print_summary(plan, None, "")
        return 0
    password = os.environ.get("NEO4J_PASSWORD", "")
    if not password:
        plan["write_error"] = "NEO4J_PASSWORD is not set in the environment"
        PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        print_summary(plan, None, plan["write_error"]
                      + "; set it in the environment, never in chat")
        return 1
    driver, reason = open_driver(args.uri, args.user, password)
    if driver is None:
        plan["write_error"] = reason
        PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        print_summary(plan, None, reason)
        return 1
    try:
        written = write_graph(driver, nodes, built["edges"], args.batch_rows)
    except Exception as error:
        plan["write_error"] = "the write failed (" + type(error).__name__ + "): " + str(error)
        PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        print_summary(plan, None, plan["write_error"])
        return 1
    finally:
        driver.close()
    plan["written"] = True
    plan["uri"] = args.uri
    PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary(plan, written, "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
