"""Step 06 of the extraction phase: the agent loop that answers one question at a time.

architecture.md calls for a router, a graph path, a vector path, a merge into one
answer and a citation check per claim. This step is that loop, kept small enough to
read: one question, a budget of steps, and three read tools.

Each step the model picks one of:
- graph_lookup: walk the resolved graph up to two hops from the entities the question
  names, and return the edges it walked with the evidence each edge carries;
- vector_search: the kept chunks nearest the question text, using the same local
  model step 04 uses;
- fetch_chunk: one chunk by id, when a passage needs to be read in full.
Every tool returns text plus the chunk ids and entity ids it used, so the answer can
be checked against what was actually retrieved.

Before an answer is accepted, every claim must carry evidence that appears in the text
those tools returned, and any chunk id it cites must be one of them. That is a hard
gate: an answer that fails is rejected and the loop goes on, exactly like the evidence
rule in extraction. The loop stops on an accepted answer, on the step budget, or when a
tool returns nothing twice in a row, and the record says which one fired.

Anything that costs money or writes to the database goes through gate_action and is
refused until the person confirms it. The default is to ask.

What it writes, all under data/extraction_phase/:
- agent_runs.jsonl, append only, one line per question: the question, every step with
  its tool, arguments, what came back, the answer, the evidence ids, the stop reason
  and the step count, so a run can be replayed and a failure read rather than guessed;
- agent_conversation.json, the last few turns, so a follow-up question can see them;
- agent_memory.json, a small explicit list of facts, each with the chunk it came from
  and when it was learned. Facts are added with --remember and never harvested
  automatically.

Run:  python app/extraction/06_agent.py --question "Which companies does Apple depend on?"
      python app/extraction/06_agent.py --question "And its suppliers?" --show-steps
      python app/extraction/06_agent.py --remember "Apple depends on TSMC." --from-chunk CHUNK_ID
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import qa_support as qa
from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.extract_answers import backoff_seconds, classify_error
from app.extraction.extract_client import Client, is_quota_message
from app.extraction.providers import CallFailure

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
ENTITIES_PATH = DATA_DIR / "entities.json"
EDGES_PATH = DATA_DIR / "graph_edges.json"
VECTORS_PATH = DATA_DIR / "chunk_vectors.json"
RUNS_PATH = DATA_DIR / "agent_runs.jsonl"
CONVERSATION_PATH = DATA_DIR / "agent_conversation.json"
MEMORY_PATH = DATA_DIR / "agent_memory.json"
CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"

DEFAULT_BUDGET = 8
MAX_BUDGET = 20
MAX_TURNS = 6
MAX_MEMORY_FACTS = 50
MAX_EVIDENCE_CHARS = 700
TOP_CHUNKS = 4
TOP_ENTITIES = 8
GRAPH_HOPS = 2
MAX_OUTPUT_TOKENS = 800
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOOL_NAMES = ("graph_lookup", "vector_search", "fetch_chunk", "graph_write")
COSTLY_ACTIONS = ("graph_write", "paid_api_call", "database_write")
STOP_ACCEPTED = "accepted_answer"
STOP_BUDGET = "step_budget"
STOP_EMPTY_TWICE = "tool_returned_nothing_twice"
STOP_CONFIRMATION = "needs_confirmation"
STOP_NO_STEP = "no_usable_step"
STOP_NO_EVIDENCE = "no_evidence_retrieved"
STOP_ANSWER_REJECTED = "answer_rejected"

WORD_PATTERN = re.compile(r"[^a-z0-9]+")
# A chunk id ends in its position in the document, so a neighbour is arithmetic on it.
CHUNK_NUMBER = re.compile(r"^(?P<prefix>.*-document-)(?P<number>\d+)$")


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question, the budget, and the two deliberate writes: memory and confirmation."""
    parser = argparse.ArgumentParser(description="Answer one question through the graph and the chunks.")
    parser.add_argument("--question", default="", help="the question to answer")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                        help="how many steps the loop may take (default: "
                             + str(DEFAULT_BUDGET) + ")")
    parser.add_argument("--remember", default="",
                        help="a fact to add to memory; needs --from-chunk")
    parser.add_argument("--from-chunk", default="", dest="from_chunk",
                        help="the chunk id the remembered fact came from")
    parser.add_argument("--confirm-write", action="store_true", dest="confirm_write",
                        help="confirm an action that writes or spends, for this run only")
    parser.add_argument("--history", action="store_true",
                        help="print the recent turns and stop")
    parser.add_argument("--show-steps", action="store_true", dest="show_steps",
                        help="print every step of the loop")
    return parser.parse_args(argv)


def now_iso() -> str:
    """The current time, so a record says when it was made."""
    return datetime.now(timezone.utc).isoformat()


def normalise(text: str) -> str:
    """Lower case words separated by single spaces, for matching a name to a question."""
    return " ".join(WORD_PATTERN.sub(" ", str(text or "").casefold()).split())


def squash(text: str) -> str:
    """Whitespace collapsed and case folded, for comparing an evidence quote to the text."""
    return " ".join(str(text or "").casefold().split())


def read_json_object(path: Path, empty: Dict[str, Any]) -> Dict[str, Any]:
    """A JSON object from disk, or the empty value when it is absent or unreadable."""
    if not Path(path).exists():
        return dict(empty)
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        return dict(empty)
    if not isinstance(loaded, dict):
        return dict(empty)
    return loaded


def read_json_lines(path: Path) -> List[Dict[str, Any]]:
    """Every JSON line of a file, and nothing when the file is absent."""
    rows: List[Dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def write_json(path: Path, value: Any) -> None:
    """Write one JSON document, creating its directory when it is not there yet."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


def append_line(path: Path, row: Dict[str, Any]) -> None:
    """Append one record, so a run file is only ever added to."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def gate_action(action: str, confirmed: bool) -> Dict[str, Any]:
    """Whether an action that spends money or writes may run. The default is to ask.

    This is the one gate: nothing that costs or writes reaches a database or a paid
    endpoint without passing through it with confirmed True.
    """
    if not action:
        return {"action": "", "allowed": False, "asked": False, "reason": "no action named"}
    if action not in COSTLY_ACTIONS:
        return {"action": action, "allowed": True, "asked": False,
                "reason": "no cost and no write"}
    if confirmed:
        return {"action": action, "allowed": True, "asked": True,
                "reason": "confirmed by the person"}
    return {"action": action, "allowed": False, "asked": True,
            "reason": "waiting for confirmation: " + action}


def load_memory(path: Path) -> List[Dict[str, Any]]:
    """The remembered facts, newest last, capped so the prompt cannot grow without limit."""
    stored = read_json_object(path, {"facts": []})
    facts = stored.get("facts")
    if not isinstance(facts, list):
        return []
    return facts[-MAX_MEMORY_FACTS:]


def save_memory(path: Path, facts: List[Dict[str, Any]]) -> None:
    """Write the memory list back, keeping the cap."""
    write_json(path, {"facts": facts[-MAX_MEMORY_FACTS:]})


def memory_id(fact: str, chunk_id: str) -> str:
    """A short stable id, so an answer can say which fact it used."""
    digest = hashlib.sha256((chunk_id + "\n" + fact).encode("utf-8")).hexdigest()
    return "m" + digest[:8]


def add_memory(path: Path, fact: str, chunk_id: str) -> Dict[str, Any]:
    """Add one fact deliberately, with the chunk it came from and when it was learned."""
    cleaned = " ".join(str(fact or "").split())
    if not cleaned or not chunk_id:
        raise SystemExit("--remember needs a fact and --from-chunk with the chunk id it came from.")
    facts = load_memory(path)
    entry = {"id": memory_id(cleaned, chunk_id), "fact": cleaned, "chunk_id": chunk_id,
             "learned_at": now_iso()}
    for existing in facts:
        if existing.get("id") == entry["id"]:
            return existing
    facts.append(entry)
    save_memory(path, facts)
    return entry


def load_conversation(path: Path) -> Dict[str, Any]:
    """The recent turns, capped at MAX_TURNS so a follow-up cannot grow without limit."""
    stored = read_json_object(path, {"turns": []})
    turns = stored.get("turns")
    if not isinstance(turns, list):
        return {"turns": []}
    return {"turns": turns[-MAX_TURNS:]}


def save_turn(path: Path, question: str, answer: str, stop_reason: str) -> Dict[str, Any]:
    """Add this question and answer to the conversation, keeping the cap."""
    conversation = load_conversation(path)
    turns = conversation["turns"]
    turns.append({"question": question, "answer": answer, "stop_reason": stop_reason,
                  "at": now_iso()})
    write_json(path, {"turns": turns[-MAX_TURNS:]})
    return {"turns": turns[-MAX_TURNS:]}


def load_chunks(path: Path) -> Dict[str, Dict[str, Any]]:
    """The kept chunks by chunk id, which is what the read tools return from."""
    chunks: Dict[str, Dict[str, Any]] = {}
    for row in read_json_lines(path):
        chunk_id = str(row.get("chunk_id") or "")
        if chunk_id:
            chunks[chunk_id] = row
    return chunks


def load_entities(path: Path) -> List[Dict[str, Any]]:
    """The resolved entities step 04 wrote, or nothing when it has not run yet."""
    if not Path(path).exists():
        return []
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        return []
    return loaded


def load_edges(path: Path) -> List[Dict[str, Any]]:
    """The edges step 05 wrote: a JSON array, or one JSON object per line."""
    if not Path(path).exists():
        return []
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        return read_json_lines(path)
    if isinstance(loaded, dict):
        return [loaded]
    if not isinstance(loaded, list):
        return []
    return loaded


def entity_names(entity: Dict[str, Any]) -> List[str]:
    """Every name a cluster answers to: its canonical name and its aliases."""
    names = [str(entity.get("canonical_name") or "")]
    for alias in entity.get("aliases") or []:
        names.append(str(alias))
    return names


def match_entities(question: str, entities: List[Dict[str, Any]]) -> List[str]:
    """The ids of the entities the question names, by canonical name or alias."""
    lowered = " " + normalise(question) + " "
    found: List[str] = []
    for entity in entities:
        for name in entity_names(entity):
            normalised = normalise(name)
            if not normalised:
                continue
            if " " + normalised + " " in lowered and normalised not in ("the", "and"):
                found.append(str(entity.get("canonical_id") or ""))
                break
    return found[:TOP_ENTITIES]


def graph_index(entities: List[Dict[str, Any]],
                edges: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Names to ids, ids to entities, and an adjacency list of edges in both directions."""
    by_name: Dict[str, str] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for entity in entities:
        canonical_id = str(entity.get("canonical_id") or "")
        if not canonical_id:
            continue
        by_id[canonical_id] = entity
        for name in entity_names(entity):
            normalised = normalise(name)
            if normalised:
                by_name[normalised] = canonical_id
    adjacency: Dict[str, List[Dict[str, Any]]] = {}
    for edge in edges:
        source = str(edge.get("source_id") or "")
        target = str(edge.get("target_id") or "")
        if not source or not target:
            continue
        adjacency.setdefault(source, []).append(edge)
        adjacency.setdefault(target, []).append(edge)
    return {"by_name": by_name, "by_id": by_id, "adjacency": adjacency}


def names_starting_with(normalised: str, index: Dict[str, Any]) -> List[str]:
    """Ids of graph names whose words begin with the asked words, whole words only.

    A question says "Microsoft" and the graph holds "Microsoft Corp"; that is the same
    company and the walk should reach it. Two names starting the same way is a genuine
    ambiguity, so nothing is resolved rather than one of them being picked.
    """
    found: List[str] = []
    if not normalised:
        return found
    for graph_name in sorted(index["by_name"]):
        if graph_name == normalised:
            continue
        if not graph_name.startswith(normalised + " "):
            continue
        canonical_id = index["by_name"][graph_name]
        if canonical_id not in found:
            found.append(canonical_id)
    return found


def resolve_names(names: List[str], index: Dict[str, Any]) -> List[str]:
    """Entity ids for the names a tool call asked about, dropping the ones not in the graph."""
    found: List[str] = []
    for name in names:
        normalised = normalise(name)
        canonical_id = index["by_name"].get(normalised, "")
        if not canonical_id and normalised in index["by_id"]:
            canonical_id = normalised
        if not canonical_id:
            candidates = names_starting_with(normalised, index)
            if len(candidates) == 1:
                canonical_id = candidates[0]
        if canonical_id and canonical_id not in found:
            found.append(canonical_id)
    return found


def graph_names_text(graph: Dict[str, Any], limit: int = 8) -> str:
    """A few names the graph does hold, so an empty lookup says what it could have matched."""
    names: List[str] = []
    for canonical_id in sorted(graph["by_id"]):
        entity = graph["by_id"][canonical_id] or {}
        name = str(entity.get("canonical_name") or canonical_id)
        if name and name not in names:
            names.append(name)
    if not names:
        return "no entities"
    shown = names[:limit]
    if len(names) > limit:
        shown.append("and " + str(len(names) - limit) + " more")
    return ", ".join(shown)


def walk_graph(start_ids: List[str], index: Dict[str, Any],
               hops: int) -> Dict[str, Any]:
    """Every edge within hops of the start entities, with the nodes it reached."""
    reached = set()
    frontier = []
    for canonical_id in start_ids:
        if canonical_id in index["by_id"]:
            reached.add(canonical_id)
            frontier.append(canonical_id)
    walked: List[Dict[str, Any]] = []
    seen_edges: List[str] = []
    for _ in range(max(1, hops)):
        next_frontier = []
        for canonical_id in frontier:
            for edge in index["adjacency"].get(canonical_id, []):
                key = (str(edge.get("source_id")) + "|" + str(edge.get("type")) + "|"
                       + str(edge.get("target_id")) + "|" + str(edge.get("source_chunk_id")))
                if key in seen_edges:
                    continue
                seen_edges.append(key)
                walked.append(edge)
                for end in (str(edge.get("source_id") or ""), str(edge.get("target_id") or "")):
                    if end and end not in reached:
                        reached.add(end)
                        next_frontier.append(end)
        frontier = next_frontier
    return {"edges": walked, "nodes": sorted(reached)}


def plural(count: int, singular: str, plural_form: str) -> str:
    """A count with the word that agrees with it, so a step line reads as English."""
    if count == 1:
        return str(count) + " " + singular
    return str(count) + " " + plural_form


def edge_lines(edges: List[Dict[str, Any]], index: Dict[str, Any]) -> List[str]:
    """One readable line per edge, with the evidence the edge carries."""
    lines = []
    for edge in edges:
        source = str(edge.get("source_id") or "")
        target = str(edge.get("target_id") or "")
        source_name = str((index["by_id"].get(source) or {}).get("canonical_name") or source)
        target_name = str((index["by_id"].get(target) or {}).get("canonical_name") or target)
        evidence = str(edge.get("evidence") or "")[:MAX_EVIDENCE_CHARS]
        lines.append(source_name + " --" + str(edge.get("type") or "") + "--> " + target_name
                     + " (chunk " + str(edge.get("source_chunk_id") or "") + ", fiscal year "
                     + str(edge.get("fiscal_year")) + "): " + evidence)
    return lines


def tool_graph_lookup(arguments: Dict[str, Any], graph: Dict[str, Any],
                      question: str = "") -> Dict[str, Any]:
    """Walk the resolved graph from the entities the call names, or the question names."""
    names = [str(name) for name in arguments.get("entities") or []]
    hops = arguments.get("hops")
    if not isinstance(hops, int) or hops < 1:
        hops = GRAPH_HOPS
    start_ids = resolve_names(names, graph)
    if not start_ids and question:
        start_ids = match_entities(question, list(graph["by_id"].values()))
    if not start_ids:
        return {"text": "", "chunk_ids": [], "entity_ids": [],
                "note": "no entity in the graph matches " + str(names) + "; the graph has "
                        + graph_names_text(graph)}
    walked = walk_graph(start_ids, graph, min(hops, GRAPH_HOPS))
    lines = edge_lines(walked["edges"], graph)
    chunk_ids: List[str] = []
    for edge in walked["edges"]:
        chunk_id = str(edge.get("source_chunk_id") or "")
        if chunk_id and chunk_id not in chunk_ids:
            chunk_ids.append(chunk_id)
    return {"text": "\n".join(lines), "chunk_ids": chunk_ids, "entity_ids": walked["nodes"],
            "note": "walked " + plural(len(walked["edges"]), "edge", "edges") + " from "
                    + plural(len(start_ids), "entity", "entities")}


def cosine(left: List[float], right: List[float]) -> float:
    """Cosine similarity, zero when either vector has no length."""
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for position in range(len(left)):
        dot = dot + left[position] * right[position]
        left_norm = left_norm + left[position] * left[position]
        right_norm = right_norm + right[position] * right[position]
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def load_encoder() -> Tuple[Optional[Callable[[List[str]], List[List[float]]]], str]:
    """The local sentence-transformers encoder, or the reason there is none."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None, ("sentence-transformers is not installed in this environment. "
                      "Install it with: pip install sentence-transformers")
    try:
        model = SentenceTransformer(MODEL_NAME, device="cpu")
    except Exception as error:
        return None, ("the local model " + MODEL_NAME + " could not load ("
                      + type(error).__name__ + ")")

    def encode(texts: List[str]) -> List[List[float]]:
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=False)
        return vectors.tolist()

    return encode, ""


def text_key(text: str) -> str:
    """The vector cache key for one chunk under one model."""
    digest = hashlib.sha256()
    digest.update(MODEL_NAME.encode("utf-8"))
    digest.update(b"\n")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def chunk_vectors(chunks: Dict[str, Dict[str, Any]], cache_path: Path,
                  encoder: Callable[[List[str]], List[List[float]]]) -> Dict[str, Any]:
    """A vector per chunk, embedding only the chunks whose text is not cached yet."""
    cache = read_json_object(cache_path, {})
    wanted: List[str] = []
    wanted_keys: List[str] = []
    for chunk_id in sorted(chunks):
        text = str(chunks[chunk_id].get("text") or "")
        key = text_key(text)
        if key in cache or key in wanted_keys:
            continue
        wanted_keys.append(key)
        wanted.append(text)
    if wanted:
        vectors = encoder(wanted)
        if len(vectors) != len(wanted):
            raise SystemExit("The embedding model returned " + str(len(vectors))
                             + " vectors for " + str(len(wanted)) + " chunks.")
        for position, key in enumerate(wanted_keys):
            cache[key] = list(vectors[position])
        write_json(cache_path, cache)
    by_chunk: Dict[str, List[float]] = {}
    for chunk_id in sorted(chunks):
        by_chunk[chunk_id] = cache[text_key(str(chunks[chunk_id].get("text") or ""))]
    return {"vectors": by_chunk, "embedded": len(wanted)}


def neighbour_ids(chunk_id: str, chunks: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """The chunk before and after this one in its own document, by the number in its id.

    A lookup, not a search: the id carries the document and the position, and a
    neighbour is returned only when that id is one of the kept chunks.
    """
    match = CHUNK_NUMBER.match(chunk_id)
    if match is None:
        return {"previous": "", "next": ""}
    width = len(match.group("number"))
    number = int(match.group("number"))
    previous_id = match.group("prefix") + str(number - 1).zfill(width)
    next_id = match.group("prefix") + str(number + 1).zfill(width)
    previous = previous_id if number > 0 and previous_id in chunks else ""
    following = next_id if next_id in chunks else ""
    return {"previous": previous, "next": following}


def embedded_ids(path: Path = None) -> List[str]:
    """The chunk ids that have an embedding, which is the corpus both answer paths share."""
    store = qa.load_vectors(Path(path) if path is not None else qa.VECTORS_PATH)
    return sorted(str(chunk_id) for chunk_id in store["vectors"])


def search_corpus(chunks: Dict[str, Dict[str, Any]],
                  embedded: List[str]) -> Dict[str, Dict[str, Any]]:
    """Only the chunks that have an embedding, so neither path searches what the other cannot."""
    return {chunk_id: chunks[chunk_id] for chunk_id in embedded if chunk_id in chunks}


def scope_line(searcher: Dict[str, Any]) -> str:
    """One line saying which corpus vector search reads, and where the embeddings are."""
    return ("vector search: " + str(searcher.get("embedded", 0)) + " of "
            + str(searcher.get("total", 0)) + " chunks, the ones with an embedding in "
            + str(searcher.get("embedded_path") or qa.VECTORS_PATH))


def tool_vector_search(arguments: Dict[str, Any], searcher: Dict[str, Any]) -> Dict[str, Any]:
    """The chunks nearest the query, by cosine over the local vectors."""
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"text": "", "chunk_ids": [], "entity_ids": [], "note": "no query given"}
    if not searcher.get("vectors", {}).get("vectors"):
        return {"text": "", "chunk_ids": [], "entity_ids": [],
                "note": searcher.get("reason") or ("no chunk in this run has an embedding at "
                                                   + str(searcher.get("embedded_path") or "")
                                                   + "; run step 09 first")}
    encoder = searcher.get("encoder")
    if encoder is None:
        return {"text": "", "chunk_ids": [], "entity_ids": [],
                "note": searcher.get("reason", "no embedding model available")}
    vectors = searcher["vectors"]["vectors"]
    query_vector = encoder([query])[0]
    scored: List[Tuple[float, str]] = []
    for chunk_id in vectors:
        scored.append((cosine(query_vector, vectors[chunk_id]), chunk_id))
    scored.sort()
    scored.reverse()
    top = arguments.get("top")
    if not isinstance(top, int) or top < 1:
        top = TOP_CHUNKS
    hits = scored[:top]
    lines: List[str] = []
    chunk_ids: List[str] = []
    hit_ids: List[str] = []
    neighbour_list: List[str] = []
    # Hits first, so a neighbour can never push a real hit out of the result.
    for score, chunk_id in hits:
        text = str(searcher["chunks"][chunk_id].get("text") or "")
        lines.append("hit " + chunk_id + " (score " + str(round(score, 3)) + "): "
                     + text[:MAX_EVIDENCE_CHARS])
        chunk_ids.append(chunk_id)
        hit_ids.append(chunk_id)
    for chunk_id in hit_ids:
        neighbours = neighbour_ids(chunk_id, searcher["chunks"])
        for side in ("previous", "next"):
            neighbour = neighbours[side]
            if not neighbour or neighbour in chunk_ids:
                continue
            text = str(searcher["chunks"][neighbour].get("text") or "")
            lines.append("neighbour of hit " + chunk_id + ", " + side + " chunk "
                         + neighbour + ": " + text[:MAX_EVIDENCE_CHARS])
            chunk_ids.append(neighbour)
            neighbour_list.append(neighbour)
    return {"text": "\n".join(lines), "chunk_ids": chunk_ids, "entity_ids": [],
            "hits": hit_ids, "neighbour_chunk_ids": neighbour_list,
            "note": "searched " + plural(len(vectors), "chunk", "chunks") + ", "
                    + plural(len(hit_ids), "hit", "hits") + " and "
                    + plural(len(neighbour_list), "neighbour", "neighbours")}


def tool_fetch_chunk(arguments: Dict[str, Any], chunks: Dict[str, Dict[str, Any]],
                     outside: Dict[str, Dict[str, Any]] = None) -> Dict[str, Any]:
    """One chunk by id, in full, when a passage has to be read rather than searched for."""
    chunk_id = str(arguments.get("chunk_id") or "").strip()
    if not chunk_id or chunk_id not in chunks:
        if outside and chunk_id in outside:
            return {"text": "", "chunk_ids": [], "entity_ids": [],
                    "note": "chunk " + chunk_id + " has no embedding, so it is outside this "
                            "run; run step 09 to include it"}
        return {"text": "", "chunk_ids": [], "entity_ids": [],
                "note": "no chunk with id " + chunk_id}
    text = str(chunks[chunk_id].get("text") or "")
    return {"text": "chunk " + chunk_id + ": " + text[:MAX_EVIDENCE_CHARS * 3],
            "chunk_ids": [chunk_id], "entity_ids": [], "note": "read one chunk"}


def build_tools(chunks: Dict[str, Dict[str, Any]], graph: Dict[str, Any],
                searcher: Dict[str, Any],
                question: str = "") -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """The read tools the loop may call, each taking the arguments the model supplied."""

    def graph_lookup(arguments: Dict[str, Any]) -> Dict[str, Any]:
        return tool_graph_lookup(arguments, graph, question)

    def vector_search(arguments: Dict[str, Any]) -> Dict[str, Any]:
        return tool_vector_search(arguments, searcher)

    def fetch_chunk(arguments: Dict[str, Any]) -> Dict[str, Any]:
        return tool_fetch_chunk(arguments, searcher["chunks"], outside=chunks)

    return {"graph_lookup": graph_lookup, "vector_search": vector_search,
            "fetch_chunk": fetch_chunk}


def system_prompt() -> str:
    """The instructions, identical for every step and every question."""
    return """You answer questions over a knowledge graph built from SEC filings.

Each turn you take ONE step. Return one JSON object and nothing else.

To call a tool:
{"action": "tool", "tool": "graph_lookup", "arguments": {"entities": ["Acme Corp"], "hops": 2}}
{"action": "tool", "tool": "vector_search", "arguments": {"query": "supply dependence", "top": 4}}
{"action": "tool", "tool": "fetch_chunk", "arguments": {"chunk_id": "CHUNK_ID"}}

To answer:
{"action": "answer", "claims": [{"text": "Acme Corp depends on Widget Labs.",
 "evidence": "the exact sentence from the tool output", "chunk_id": "CHUNK_ID",
 "entity_ids": ["acme_corp", "widget_labs"]}], "used_memory": []}

RULES:
1. Only the tools above exist. graph_write exists but needs the person's confirmation.
2. Every claim needs one evidence sentence copied from the text a tool returned, and the
   chunk id that text came with. An answer whose evidence is not in the tool output is
   rejected and you will be asked again.
3. Do not answer from memory of the filings. If the tools have not returned it, look it up.
4. Answer only what the question asks. If the tools return nothing relevant, say so in one
   claim with the evidence that shows it, or keep looking.
5. When a remembered fact is relevant, use it and name its id in used_memory."""


def tool_list_text() -> str:
    """The tools and what each returns, so the model can choose one."""
    return ("graph_lookup: walks the resolved graph up to two hops from the entities you "
            "name; returns edges with their evidence, the chunk ids and the entity ids.\n"
            "vector_search: the chunks nearest your query; returns text with the chunk ids.\n"
            "fetch_chunk: one chunk by id, in full.")


def memory_text(facts: List[Dict[str, Any]]) -> str:
    """The remembered facts as lines with their ids, or a line saying there are none."""
    if not facts:
        return "no remembered facts"
    lines = []
    for fact in facts:
        lines.append(str(fact.get("id")) + " (chunk " + str(fact.get("chunk_id")) + "): "
                     + str(fact.get("fact")))
    return "\n".join(lines)


def conversation_text(turns: List[Dict[str, Any]]) -> str:
    """The previous turns, so a follow-up can see what was already asked and answered."""
    if not turns:
        return "no previous turns"
    lines = []
    for turn in turns:
        lines.append("Q: " + str(turn.get("question")) + "\nA: " + str(turn.get("answer")))
    return "\n".join(lines)


def step_history_text(history: List[Dict[str, Any]]) -> str:
    """What has already happened in this run, in the order it happened."""
    if not history:
        return "no steps yet"
    lines = []
    for step in history:
        if step.get("action") == "tool":
            lines.append("step " + str(step.get("step")) + ": called " + str(step.get("tool"))
                         + " with " + json.dumps(step.get("arguments") or {})
                         + " and got: " + str(step.get("text") or "(nothing)"))
            continue
        lines.append("step " + str(step.get("step")) + ": answered, and the answer was "
                     + ("accepted" if step.get("accepted") else "rejected: "
                        + "; ".join(step.get("reasons") or [])))
    return "\n".join(lines)


def user_message(question: str, facts: List[Dict[str, Any]], turns: List[Dict[str, Any]],
                 history: List[Dict[str, Any]], step: int, budget: int) -> str:
    """Everything the model needs for this step, and nothing it does not."""
    return ("question: " + question
            + "\n\nstep " + str(step) + " of " + str(budget)
            + "\n\nTools:\n" + tool_list_text()
            + "\n\nRemembered facts:\n" + memory_text(facts)
            + "\n\nPrevious turns:\n" + conversation_text(turns)
            + "\n\nThis run so far:\n" + step_history_text(history))


def parse_decision(raw_text: str) -> Dict[str, Any]:
    """The model's step as a dictionary, or a rejection with the reason."""
    if not raw_text:
        return {"action": "", "problems": ["the model returned no text"]}
    text = str(raw_text).strip()
    if text.startswith("```"):
        text = text[3:]
        if text[:4].lower() == "json":
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
    try:
        decision = json.loads(text.strip())
    except ValueError:
        return {"action": "", "problems": ["the step was not JSON"]}
    if not isinstance(decision, dict):
        return {"action": "", "problems": ["the step was not a JSON object"]}
    action = str(decision.get("action") or "")
    if not action:
        return {"action": "", "problems": ["the step has no action field"]}
    if action == "answer":
        claims = decision.get("claims")
        if not isinstance(claims, list) or not claims:
            return {"action": "", "problems": ["an answer needs a claims list"]}
        return {"action": "answer", "claims": claims,
                "used_memory": [str(item) for item in decision.get("used_memory") or []],
                "problems": []}
    if action == "tool":
        tool = str(decision.get("tool") or "")
        if tool not in TOOL_NAMES:
            return {"action": "", "problems": ["unknown tool: " + tool]}
        arguments = decision.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        return {"action": "tool", "tool": tool, "arguments": arguments, "problems": []}
    return {"action": "", "problems": ["unknown action: " + action]}


def check_answer(claims: List[Dict[str, Any]], retrieved_text: str,
                 chunk_ids: List[str]) -> Dict[str, Any]:
    """Whether every claim's evidence appears in what the tools returned.

    This is a gate, not a score: one claim without evidence in the retrieved text
    rejects the whole answer, the same way an extraction quote that is not in its
    chunk is refused.
    """
    problems: List[str] = []
    haystack = squash(retrieved_text)
    for position, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            problems.append("claim " + str(position) + " is not an object")
            continue
        text = str(claim.get("text") or "").strip()
        evidence = str(claim.get("evidence") or "").strip()
        chunk_id = str(claim.get("chunk_id") or "").strip()
        if not text:
            problems.append("claim " + str(position) + " has no text")
        if not evidence:
            problems.append("claim " + str(position) + " has no evidence")
            continue
        if squash(evidence) not in haystack:
            problems.append("claim " + str(position) + " evidence is not in what the tools "
                            "returned")
        if chunk_id and chunk_id not in chunk_ids:
            problems.append("claim " + str(position) + " cites chunk " + chunk_id
                            + ", which no tool returned")
    return {"accepted": not problems, "reasons": problems}


def run_agent(question: str, model: Callable[[str, str], str],
              tools: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
              budget: int, facts: List[Dict[str, Any]], turns: List[Dict[str, Any]],
              confirmed: bool, gate: Callable[[str, bool], Dict[str, Any]] = gate_action,
              model_name: str = "") -> Dict[str, Any]:
    """One question, one loop, one record: every step kept so the run can be replayed."""
    started = now_iso()
    run_id = "agent-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    history: List[Dict[str, Any]] = []
    retrieved_texts: List[str] = []
    retrieved_chunks: List[str] = []
    retrieved_entities: List[str] = []
    empty_streak = 0
    rejected_steps = 0
    rejected_answers = 0
    last_answer_problem = ""
    first_step_problem = ""
    stop_reason = STOP_BUDGET
    answer: Optional[Dict[str, Any]] = None
    steps_used = 0
    for step in range(1, max(1, budget) + 1):
        steps_used = step
        raw = model(system_prompt(), user_message(question, facts, turns, history, step, budget))
        decision = parse_decision(raw)
        if decision["problems"]:
            rejected_steps = rejected_steps + 1
            if not first_step_problem:
                first_step_problem = "; ".join(decision["problems"])
            history.append({"step": step, "action": "rejected_step",
                            "reasons": decision["problems"]})
            continue
        if decision["action"] == "answer":
            check = check_answer(decision["claims"], "\n".join(retrieved_texts), retrieved_chunks)
            history.append({"step": step, "action": "answer", "claims": decision["claims"],
                            "used_memory": decision["used_memory"],
                            "accepted": check["accepted"], "reasons": check["reasons"]})
            if check["accepted"]:
                answer = {"claims": decision["claims"],
                          "used_memory": decision["used_memory"]}
                stop_reason = STOP_ACCEPTED
                break
            rejected_answers = rejected_answers + 1
            last_answer_problem = "; ".join(check["reasons"])
            continue
        tool_name = decision["tool"]
        gate_result = gate(tool_name, confirmed)
        if not gate_result["allowed"]:
            # A blocked action is a decision for the person, not an empty result: stop here
            # and let the caller ask, rather than spending the rest of the budget on it.
            history.append({"step": step, "action": "tool", "tool": tool_name,
                            "arguments": decision["arguments"], "gate": gate_result,
                            "text": "", "empty": True})
            stop_reason = STOP_CONFIRMATION
            break
        if tool_name not in tools:
            history.append({"step": step, "action": "tool", "tool": tool_name,
                            "arguments": decision["arguments"], "text": "",
                            "empty": True, "note": "this tool is not available in this run"})
            empty_streak = empty_streak + 1
            if empty_streak >= 2:
                stop_reason = STOP_EMPTY_TWICE
                break
            continue
        result = tools[tool_name](decision["arguments"])
        text = str(result.get("text") or "")
        empty = not text.strip()
        if empty:
            empty_streak = empty_streak + 1
        else:
            empty_streak = 0
        retrieved_texts.append(text)
        for chunk_id in result.get("chunk_ids") or []:
            if chunk_id not in retrieved_chunks:
                retrieved_chunks.append(chunk_id)
        for entity_id in result.get("entity_ids") or []:
            if entity_id not in retrieved_entities:
                retrieved_entities.append(entity_id)
        history.append({"step": step, "action": "tool", "tool": tool_name,
                        "arguments": decision["arguments"], "text": text[:MAX_EVIDENCE_CHARS * 2],
                        "chunk_ids": list(result.get("chunk_ids") or []),
                        "entity_ids": list(result.get("entity_ids") or []),
                        "note": str(result.get("note") or ""), "empty": empty})
        if empty and empty_streak >= 2:
            stop_reason = STOP_EMPTY_TWICE
            break
    memory_used = []
    if answer is not None:
        memory_used = answer["used_memory"]
    # Running out of steps is three different failures, and the record has to say which.
    if stop_reason == STOP_BUDGET and steps_used:
        if rejected_steps == steps_used:
            stop_reason = STOP_NO_STEP
        elif not retrieved_chunks:
            stop_reason = STOP_NO_EVIDENCE
        elif rejected_answers:
            stop_reason = STOP_ANSWER_REJECTED
    return {"run_id": run_id, "question": question, "started_at": started,
            "finished_at": now_iso(), "model": model_name, "budget": budget,
            "steps_used": steps_used, "stop_reason": stop_reason,
            "first_step_problem": first_step_problem,
            "last_answer_problem": last_answer_problem,
            "answer": answer, "steps": history,
            "evidence_chunk_ids": retrieved_chunks,
            "evidence_entity_ids": retrieved_entities,
            "memory_used": memory_used, "memory_available": len(facts)}


def answer_text(record: Dict[str, Any]) -> str:
    """The answer as one line per claim, or a plain statement that there was none."""
    answer = record.get("answer")
    if not answer:
        return "no answer: the loop stopped on " + str(record.get("stop_reason"))
    lines = []
    for claim in answer.get("claims") or []:
        lines.append(str(claim.get("text") or ""))
    return "\n".join(lines)


def no_answer_reason(record: Dict[str, Any]) -> str:
    """One plain line saying which failure stopped the loop, so it is not guessed at."""
    if record.get("stop_reason") == STOP_NO_STEP:
        return ("every step the model returned was rejected; first reason: "
                + str(record.get("first_step_problem") or "(not recorded)"))
    if record.get("stop_reason") == STOP_ANSWER_REJECTED:
        return ("the model answered and the evidence gate refused it every time; last "
                "reason: " + str(record.get("last_answer_problem") or "(not recorded)"))
    steps = record.get("steps") or []
    tool_steps = [step for step in steps if step.get("action") == "tool"]
    if not tool_steps:
        return ("the model never called a tool, and an answer with no retrieved evidence "
                "is refused")
    return ("the tools were called " + plural(len(tool_steps), "time", "times")
            + " and returned nothing usable; the steps name what was asked for")


def print_record(record: Dict[str, Any], show_steps: bool) -> None:
    """The answer, the stop reason, and optionally every step."""
    print("")
    print("Question: " + str(record.get("question")))
    print("")
    print(answer_text(record))
    print("")
    print("  " + "stop reason".ljust(30) + str(record.get("stop_reason")))
    print("  " + "steps used".ljust(30) + str(record.get("steps_used"))
          + " of " + str(record.get("budget")))
    print("  " + "evidence chunks".ljust(30) + str(len(record.get("evidence_chunk_ids") or [])))
    print("  " + "evidence entities".ljust(30)
          + str(len(record.get("evidence_entity_ids") or [])))
    print("  " + "memory facts used".ljust(30) + str(record.get("memory_used")))
    if record.get("stop_reason") in (STOP_NO_STEP, STOP_NO_EVIDENCE, STOP_ANSWER_REJECTED):
        print("  " + "why there is no answer".ljust(30)
              + no_answer_reason(record))
    if show_steps:
        print("")
        print("  steps:")
        for step in record.get("steps") or []:
            label = str(step.get("tool") or step.get("action"))
            print("    " + str(step.get("step")).rjust(2) + " " + label.ljust(15)
                  + str(step.get("note") or "")
                  + ("  [empty]" if step.get("empty") else ""))
            if step.get("gate"):
                print("       gate: " + str(step["gate"]["reason"]))
            if step.get("reasons"):
                print("       rejected: " + "; ".join(step["reasons"]))
    print("  run record -> " + shown_path(RUNS_PATH))


RETRY_ATTEMPTS = 3
RETRYABLE_KINDS = ("rate_limit", "server", "transport")
MAX_RETRY_WAIT = 30.0


def retryable(error: CallFailure) -> bool:
    """True when waiting and asking again can work; a key, a payment or a bad request cannot."""
    if is_quota_message(error):
        return False
    return classify_error(error) in RETRYABLE_KINDS


def wait_seconds(error: CallFailure, attempt: int) -> float:
    """How long to wait: the retry-after the provider names, capped, or the backoff for this attempt."""
    wait = error.retry_after
    if isinstance(wait, (int, float)) and float(wait) > 0:
        return min(float(wait), MAX_RETRY_WAIT)
    return backoff_seconds(attempt)


def failure_text(error: CallFailure) -> str:
    """One line on a failed call: what it was, its status, what class it is, what the provider said."""
    status = "" if error.status is None else " " + str(error.status)
    said = " ".join(str(error.message or "").split())
    return (str(error.kind) + status + " (" + classify_error(error) + ")"
            + (": " + said[:120] if said else ""))


def call_with_retry(client: Any, system: str, user: str,
                    sleep: Callable[[float], None] = None) -> str:
    """One model call, retried on a limit or a server error, never on a key or a payment wall."""
    pause = time.sleep if sleep is None else sleep
    attempt = 1
    while True:
        try:
            result = client.call(system, user, {})
            return str(result.get("raw_text") or "")
        except CallFailure as error:
            if attempt >= RETRY_ATTEMPTS or not retryable(error):
                raise SystemExit("the model call failed after " + str(attempt)
                                 + (" attempt" if attempt == 1 else " attempts")
                                 + ": " + failure_text(error)) from None
            wait = wait_seconds(error, attempt)
            print("  model call failed: " + failure_text(error) + ", waiting "
                  + str(round(wait, 1)) + "s (retry " + str(attempt) + " of "
                  + str(RETRY_ATTEMPTS - 1) + ")")
            pause(wait)
            attempt = attempt + 1


def provider_model(plan: Any) -> Tuple[Optional[Callable[[str, str], str]], str, str]:
    """A model callable over the free-tier provider in configs/backend.yaml."""
    spec = None
    for provider in plan.providers:
        if provider.provider == "gemini":
            spec = provider
            break
    if spec is None and plan.providers:
        spec = plan.providers[0]
    if spec is None:
        return None, "", "configs/backend.yaml names no provider"
    client = Client(spec.provider, spec.model, MAX_OUTPUT_TOKENS)
    try:
        client.ready()
    except ValueError as error:
        return None, "", str(error)
    # A step is either a tool call or an answer, and a strict schema cannot express that
    # choice; the empty schema this used to send pinned the model to an empty object, so
    # every step came back as {} and was rejected. Ask for JSON and let the prompt carry
    # the shape, which is what the worked examples are for.
    client.use_json_object()

    def ask(system: str, user: str) -> str:
        return call_with_retry(client, system, user)

    return ask, spec.provider + "/" + spec.model, ""


def build_searcher(chunks: Dict[str, Dict[str, Any]],
                   embeddings_path: Path = None) -> Dict[str, Any]:
    """The vector side, built once per run, over the chunks that have an embedding."""
    path = Path(embeddings_path) if embeddings_path is not None else qa.VECTORS_PATH
    corpus = search_corpus(chunks, embedded_ids(path))
    encoder, reason = load_encoder()
    searcher = {"encoder": encoder, "reason": reason, "chunks": corpus,
                "vectors": {"vectors": {}}, "embedded": len(corpus), "total": len(chunks),
                "embedded_path": str(path)}
    if not corpus:
        searcher["reason"] = ("no chunk in the corpus has an embedding at " + str(path)
                              + "; run step 09 first. Vector search reads only chunks "
                                "with embeddings.")
        return searcher
    if encoder is None:
        return searcher
    searcher["vectors"] = chunk_vectors(corpus, VECTORS_PATH, encoder)
    return searcher


def most_first(item: Tuple[str, int]) -> Tuple[int, str]:
    """Biggest count first, then the name, so the order never depends on dict order."""
    return (-item[1], item[0])


def graph_inventory(entities: List[Dict[str, Any]], edges: List[Dict[str, Any]],
                    limit: int = 8) -> List[str]:
    """The entities with the most edges and the edge types, so a run says what it can answer."""
    graph = graph_index(entities, edges)
    counts: Dict[str, int] = {}
    for canonical_id in graph["adjacency"]:
        counts[canonical_id] = len(graph["adjacency"][canonical_id])
    lines: List[str] = []
    shown: List[str] = []
    for canonical_id, count in sorted(counts.items(), key=most_first):
        entity = graph["by_id"].get(canonical_id) or {}
        name = str(entity.get("canonical_name") or canonical_id)
        if name in shown:
            continue
        shown.append(name)
        lines.append(name + ": " + plural(count, "edge", "edges"))
        if len(lines) >= limit:
            break
    type_counts: Dict[str, int] = {}
    for edge in edges:
        kind = str(edge.get("type") or "")
        if kind:
            type_counts[kind] = type_counts.get(kind, 0) + 1
    if type_counts:
        parts: List[str] = []
        for kind, count in sorted(type_counts.items(), key=most_first):
            parts.append(kind + " " + str(count))
        lines.append("edge types: " + ", ".join(parts))
    return lines


def print_inventory(chunks: Dict[str, Dict[str, Any]], entities: List[Dict[str, Any]],
                    edges: List[Dict[str, Any]], searcher: Dict[str, Any]) -> None:
    """What this run loaded and from where, printed before the loop spends a single step."""
    print("")
    print("  " + "chunks".ljust(10) + str(len(chunks)).rjust(5) + "  " + shown_path(CHUNKS_PATH))
    print("  " + "entities".ljust(10) + str(len(entities)).rjust(5) + "  "
          + shown_path(ENTITIES_PATH))
    print("  " + "edges".ljust(10) + str(len(edges)).rjust(5) + "  " + shown_path(EDGES_PATH))
    print("  " + "vectors".ljust(10)
          + str(len(searcher["vectors"]["vectors"])).rjust(5) + "  " + shown_path(VECTORS_PATH))
    print("  " + scope_line(searcher))
    if not edges:
        print("  warning: there are no edges, so graph_lookup has nothing to walk and only")
        print("  vector_search can answer. Run python app/extraction/05_write_graph.py first.")
        return
    print("  most connected entities:")
    for line in graph_inventory(entities, edges):
        print("    " + line)
    print("")


def index_problems(chunks: Dict[str, Dict[str, Any]], entities: List[Dict[str, Any]],
                   searcher: Dict[str, Any]) -> List[str]:
    """Everything that would make the tools return nothing, with the path each one needs."""
    problems: List[str] = []
    if not chunks:
        problems.append("no kept chunks at " + shown_path(CHUNKS_PATH)
                        + "; run python app/extraction/01_select_chunks.py first")
    if not entities:
        problems.append("no resolved entities at " + shown_path(ENTITIES_PATH)
                        + "; run python app/extraction/04_resolve.py first")
    if searcher.get("encoder") is None:
        problems.append("vector_search cannot run: "
                        + str(searcher.get("reason") or "no embedding model available"))
    elif "chunks" in searcher and not searcher["chunks"]:
        problems.append("vector_search has no chunk to search: "
                        + str(searcher.get("reason") or "no embeddings"))
    return problems


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    if args.history:
        conversation = load_conversation(CONVERSATION_PATH)
        if not conversation["turns"]:
            print("No previous turns.")
            return 0
        for turn in conversation["turns"]:
            print("Q: " + str(turn.get("question")))
            print("A: " + str(turn.get("answer")))
            print("")
        return 0
    if args.remember:
        entry = add_memory(MEMORY_PATH, args.remember, args.from_chunk)
        print("Remembered " + entry["id"] + " from chunk " + entry["chunk_id"] + ": "
              + entry["fact"])
        return 0
    question = " ".join(str(args.question or "").split())
    if not question:
        print("Pass --question, or --remember with --from-chunk, or --history.")
        return 1
    try:
        plan = load_backend_config(CONFIG_PATH)
    except BackendConfigError as error:
        print("Cannot use " + shown_path(CONFIG_PATH) + ": " + str(error))
        return 1
    if not plan.live_authorized:
        print("configs/backend.yaml has live_authorized: false.")
        print("Set it to true on run day; the model is not called before that.")
        return 2
    model, model_name, reason = provider_model(plan)
    if model is None:
        print("No model available: " + reason)
        return 1
    chunks = load_chunks(CHUNKS_PATH)
    entities = load_entities(ENTITIES_PATH)
    searcher = build_searcher(chunks)
    problems = index_problems(chunks, entities, searcher)
    if problems:
        print("Cannot answer yet; the index is not ready:")
        for problem in problems:
            print("  " + problem)
        return 1
    edges = load_edges(EDGES_PATH)
    print_inventory(chunks, entities, edges, searcher)
    graph = graph_index(entities, edges)
    tools = build_tools(chunks, graph, searcher, question)
    facts = load_memory(MEMORY_PATH)
    conversation = load_conversation(CONVERSATION_PATH)
    budget = args.budget
    if budget < 1 or budget > MAX_BUDGET:
        print("--budget must be between 1 and " + str(MAX_BUDGET) + "; using "
              + str(DEFAULT_BUDGET) + ".")
        budget = DEFAULT_BUDGET
    record = run_agent(question, model, tools, budget, facts, conversation["turns"],
                       args.confirm_write, gate_action, model_name)
    append_line(RUNS_PATH, record)
    save_turn(CONVERSATION_PATH, question, answer_text(record), record["stop_reason"])
    print_record(record, args.show_steps)
    return 0 if record["stop_reason"] == STOP_ACCEPTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
