"""Build the one file the live link serves from: chunk text, vectors and graph.

The Space that answers questions must not load sentence-transformers, must not reach
Neo4j, and must not read a laptop's data folder. Everything it needs is this bundle:
the chunk text a citation points at, the vectors step 09 already paid for, and the
resolved graph. Building it is a separate step that runs where the data is.

Nothing here calls a model. A missing file is reported with the step that produces it,
and the bundle is written anyway with that part empty, so a corpus with no graph yet
still gives a link that answers from the passages and says so on the page.

Run:  python serve/bundle.py
      python serve/bundle.py --chunks data/extraction_phase/chunks.jsonl
      python serve/bundle.py --out serve/artifacts/bundle.json.gz --max-chars 6000
"""
from __future__ import annotations

import argparse
import array
import base64
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

EXTRACTION_DIR = REPO_ROOT / "data" / "extraction_phase"
CLEAN_DIR = REPO_ROOT / "data" / "clean_pipeline"
DEFAULT_CHUNKS = EXTRACTION_DIR / "chunks.jsonl"
CLEAN_CHUNKS = CLEAN_DIR / "chunks" / "chunks_kept.jsonl"
DEFAULT_VECTORS = EXTRACTION_DIR / "chunk_embeddings.json"
DEFAULT_OUT = REPO_ROOT / "serve" / "artifacts" / "bundle.json.gz"
COMPANIES_PATH = REPO_ROOT / "configs" / "companies.json"

# The two places a resolved graph is written. The extraction phase writes the first
# pair (step 04 and step 05); the clean numbered pipeline writes the second (stage 06
# and stage 07). The bundle carries whichever exists, in one shape.
GRAPH_SOURCES = (
    ("extraction phase", EXTRACTION_DIR / "entities.json", EXTRACTION_DIR / "graph_edges.json"),
    ("clean pipeline", CLEAN_DIR / "graph" / "nodes.json", CLEAN_DIR / "graph" / "edges.json"),
)

MAX_BUNDLE_BYTES = 40 * 1024 * 1024
DEFAULT_MAX_CHARS = 6000


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Where the data is, where the bundle goes, and how much text one chunk may carry."""
    parser = argparse.ArgumentParser(
        description="Build the bundle the live link answers from.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="the chunks file")
    parser.add_argument("--vectors", default=str(DEFAULT_VECTORS),
                        help="the vectors file step 09 wrote")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the bundle to write")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                        help="longest chunk text kept, in characters")
    return parser.parse_args(argv)


def read_json_lines(path: Path) -> List[Dict[str, Any]]:
    """One JSON object per line; a missing file reads as no rows."""
    rows: List[Dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                loaded = json.loads(line)
            except ValueError:
                continue
            if isinstance(loaded, dict):
                rows.append(loaded)
    return rows


def read_json(path: Path) -> Any:
    """One JSON file, or nothing when it is not there or not readable."""
    if not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        return None


def company_by_cik(path: Path = None) -> Dict[str, str]:
    """CIK to company name, so a chunk says whose filing it is without a lookup."""
    document = read_json(Path(path) if path is not None else COMPANIES_PATH) or {}
    names: Dict[str, str] = {}
    for company in document.get("companies") or []:
        cik = str(company.get("cik") or "").strip()
        name = str(company.get("name") or "").strip()
        if cik and name:
            names[cik] = name
    return names


def encode_vector(values: List[float]) -> str:
    """One vector as base64 of 4-byte floats: a third of the size of the JSON list."""
    packed = array.array("f", [float(value) for value in values])
    if packed.itemsize != 4:
        raise SystemExit("This machine's float is not 4 bytes, so the bundle would not "
                         "be readable elsewhere.")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def decode_vector(text: str) -> List[float]:
    """The numbers back out of a stored vector. The engine uses this at load time."""
    packed = array.array("f")
    packed.frombytes(base64.b64decode(text))
    return list(packed)


def chunk_rows(path: Path, companies: Dict[str, str], max_chars: int) -> Tuple[List[Dict[str, Any]], int]:
    """Every chunk with the text a citation shows, and how many were dropped for no text."""
    chunks: List[Dict[str, Any]] = []
    dropped = 0
    for row in read_json_lines(path):
        chunk_id = str(row.get("chunk_id") or "").strip()
        text = " ".join(str(row.get("text") or "").split())
        if not chunk_id or not text:
            dropped = dropped + 1
            continue
        cik = str(row.get("cik") or "").strip()
        chunks.append({
            "id": chunk_id,
            "text": text[:max_chars],
            "company": companies.get(cik, ""),
            "form": str(row.get("form") or ""),
            "period": str(row.get("period") or ""),
            "filed": str(row.get("filed") or ""),
            "section": str(row.get("item_id") or row.get("section") or ""),
            "accession": str(row.get("accession") or ""),
            "cik": cik,
        })
    return chunks, dropped


def load_vectors(path: Path, keep: List[str]) -> Tuple[str, Dict[str, str], int]:
    """The model that made the vectors, the ones worth shipping, and how many were skipped.

    Only chunks that are in the bundle get a vector: a vector whose text is not there
    can never be shown as a citation, so it would be weight for nothing.
    """
    document = read_json(path)
    if not isinstance(document, dict) or not isinstance(document.get("vectors"), dict):
        return "", {}, 0
    model = str(document.get("model") or "")
    wanted = set(keep)
    vectors: Dict[str, str] = {}
    skipped = 0
    for chunk_id, entry in document["vectors"].items():
        if chunk_id not in wanted:
            skipped = skipped + 1
            continue
        values = (entry or {}).get("values") if isinstance(entry, dict) else None
        if not isinstance(values, list) or not values:
            skipped = skipped + 1
            continue
        vectors[str(chunk_id)] = encode_vector(values)
    return model, vectors, skipped


def first_graph() -> Tuple[str, Any, Any]:
    """The graph that exists, as (where it came from, entities or nodes, edges)."""
    for label, entities_path, edges_path in GRAPH_SOURCES:
        entities = read_json(entities_path)
        edges = read_json(edges_path)
        if isinstance(entities, list) and entities:
            return label, entities, edges if isinstance(edges, list) else []
    return "", [], []


def normalise_nodes(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One node shape for both writers: an id, a name, a type and its aliases."""
    nodes: List[Dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        node_id = str(entry.get("canonical_id") or entry.get("id") or "").strip()
        name = str(entry.get("canonical_name") or entry.get("name") or "").strip()
        if not node_id or not name:
            continue
        aliases = [str(alias) for alias in (entry.get("aliases") or []) if str(alias).strip()]
        nodes.append({"id": node_id, "name": name,
                      "type": str(entry.get("entity_type") or ""),
                      "aliases": aliases[:8]})
    return nodes


def normalise_edges(raw: List[Dict[str, Any]], chunk_ids: set) -> Tuple[List[Dict[str, Any]], int]:
    """One edge shape for both writers, keeping only edges whose citation can be shown."""
    edges: List[Dict[str, Any]] = []
    dropped = 0
    seen = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source_id") or "").strip()
        target = str(entry.get("target_id") or "").strip()
        chunk_id = str(entry.get("source_chunk_id") or entry.get("chunk_id") or "").strip()
        edge_type = str(entry.get("relationship_type") or entry.get("type") or "").strip()
        if not source or not target or not chunk_id or chunk_id not in chunk_ids:
            dropped = dropped + 1
            continue
        key = (source, edge_type, target, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        edges.append({"source": source, "target": target, "type": edge_type,
                      "chunk_id": chunk_id,
                      "evidence": " ".join(str(entry.get("evidence") or "").split())[:400],
                      "company": str(entry.get("company") or ""),
                      "period": str(entry.get("period") or ""),
                      "confidence": entry.get("confidence")})
    return edges, dropped


def build(chunks_path: Path, vectors_path: Path, max_chars: int) -> Dict[str, Any]:
    """The bundle document: what the page, the search and the graph walk all read."""
    companies = company_by_cik()
    chunks, dropped_chunks = chunk_rows(chunks_path, companies, max_chars)
    if not chunks:
        raise SystemExit("No chunk text at " + str(chunks_path) + ".\n"
                         "The bundle is built from the chunks a citation points at, so one "
                         "of these has to exist first:\n"
                         "  python pipeline/01b_select_existing.py   (writes "
                         + str(CLEAN_CHUNKS) + ")\n"
                         "  python app/extraction/01_select_chunks.py (writes "
                         + str(DEFAULT_CHUNKS) + ")\n"
                         "or pass the file you have with --chunks.")
    model, vectors, skipped_vectors = load_vectors(vectors_path, [c["id"] for c in chunks])
    graph_from, raw_nodes, raw_edges = first_graph()
    nodes = normalise_nodes(raw_nodes)
    edges, dropped_edges = normalise_edges(raw_edges, {c["id"] for c in chunks})
    known = {node["id"] for node in nodes}
    orphan_edges = [edge for edge in edges
                    if edge["source"] not in known or edge["target"] not in known]
    if orphan_edges:
        edges = [edge for edge in edges if edge not in orphan_edges]
    with_vector = sum(1 for chunk in chunks if chunk["id"] in vectors)
    dimensions = 0
    if vectors:
        dimensions = len(decode_vector(next(iter(vectors.values()))))
    return {
        "format": "graphintel-bundle/1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": {"chunks": str(chunks_path), "vectors": str(vectors_path),
                   "graph": graph_from},
        "embedding_model": model,
        "dimensions": dimensions,
        "chunks": chunks,
        "vectors": vectors,
        "nodes": nodes,
        "edges": edges,
        "counts": {"chunks": len(chunks), "chunks_with_vector": with_vector,
                   "nodes": len(nodes), "edges": len(edges),
                   "dropped_chunks_without_text": dropped_chunks,
                   "dropped_vectors": skipped_vectors,
                   "dropped_edges": dropped_edges + len(orphan_edges)},
        "companies": sorted({chunk["company"] for chunk in chunks if chunk["company"]}),
        "periods": sorted({chunk["period"] for chunk in chunks if chunk["period"]}),
        "forms": sorted({chunk["form"] for chunk in chunks if chunk["form"]}),
    }


def write_bundle(document: Dict[str, Any], out_path: Path) -> int:
    """Write the bundle gzipped, creating its folder, and say how big it is."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    packed = gzip.compress(payload, compresslevel=6, mtime=0)
    out_path.write_bytes(packed)
    return len(packed)


def print_summary(document: Dict[str, Any], out_path: Path, size: int) -> None:
    """What went into the bundle and what a reader should know about it."""
    counts = document["counts"]
    print("")
    print("The bundle the live link serves from")
    print("  " + "chunks".ljust(30) + str(counts["chunks"]))
    print("  " + "chunks with a vector".ljust(30) + str(counts["chunks_with_vector"])
          + ("   (model " + document["embedding_model"] + ", "
             + str(document["dimensions"]) + " numbers)" if document["embedding_model"]
             else "   (no vectors: the page falls back to word matching)"))
    print("  " + "graph nodes".ljust(30) + str(counts["nodes"])
          + ("   (" + document["source"]["graph"] + ")" if document["source"]["graph"] else ""))
    print("  " + "graph edges".ljust(30) + str(counts["edges"]))
    print("  " + "companies".ljust(30) + ", ".join(document["companies"] or ["none"]))
    print("  " + "dropped".ljust(30) + str(counts["dropped_chunks_without_text"]) + " chunk(s), "
          + str(counts["dropped_vectors"]) + " vector(s), "
          + str(counts["dropped_edges"]) + " edge(s) with no citation to show")
    print("  " + "bundle".ljust(30) + str(out_path) + "  (" + format(size / 1048576.0, ".1f")
          + " MB)")
    if size > MAX_BUNDLE_BYTES:
        print("  That is over " + str(MAX_BUNDLE_BYTES // 1048576)
              + " MB. Cut the corpus or the chunk length before uploading it.")
    print("")
    if not document["vectors"]:
        print("  No vectors, so a question is matched by words, not by meaning. Run")
        print("  python app/extraction/09_embed_chunks.py, then build the bundle again.")
    if not document["nodes"]:
        print("  No graph, so every question takes the vector path. Run step 04 and step 05")
        print("  (or pipeline/06 and 07), then build the bundle again.")
    print("  Next: python serve/build_space.py")


def chosen_chunks(args: argparse.Namespace) -> Path:
    """The chunks file to read: the one passed, the extraction phase's, or the pipeline's.

    Both pipelines write a chunk file and either is a valid corpus. The extraction phase's
    is tried first because that is where the vectors are; when only the clean pipeline has
    run, its kept chunks are used rather than stopping on a missing default.
    """
    chosen = Path(args.chunks)
    if str(chosen) != str(DEFAULT_CHUNKS) or chosen.exists():
        return chosen
    if CLEAN_CHUNKS.exists():
        print("  no " + str(DEFAULT_CHUNKS) + ", so reading " + str(CLEAN_CHUNKS))
        return CLEAN_CHUNKS
    return chosen


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    document = build(chosen_chunks(args), Path(args.vectors), max(200, int(args.max_chars)))
    size = write_bundle(document, Path(args.out))
    print_summary(document, Path(args.out), size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
