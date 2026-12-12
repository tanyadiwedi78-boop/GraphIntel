"""Stage 09: answer one question two ways, changing only the retrieval.

The graph path finds the question's entities among the node names, walks up to
two hops over the edges, and answers from the sentences the records cite. The
vector path embeds the kept chunks once, caches the vectors beside them, takes
the top k by cosine similarity, and answers from those chunks.

Both paths send the same prompt template, to the same configured model, with the
same k, so the only thing that changes between them is what retrieval handed the
model. Every answer carries the ids of the evidence lines it used, because the
comparison in stage 10 scores the citation, not the wording.

Run:  python pipeline/09_ask.py
      python pipeline/09_ask.py --question "Which companies does NVIDIA name as competitors?"
      python pipeline/09_ask.py --question-id q02 --k 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.contracts import squash_spaces
from app.extraction.providers import CallFailure, JSONProvider
from pipeline import embed, support

CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks_kept.jsonl"
RECORDS_PATH = support.DATA_DIR / "extraction" / "verified.jsonl"
NODES_PATH = support.DATA_DIR / "graph" / "nodes.json"
EDGES_PATH = support.DATA_DIR / "graph" / "edges.json"
EMBEDDING_DIR = support.DATA_DIR / "embeddings"
VECTORS_PATH = EMBEDDING_DIR / "vectors.jsonl"
VECTORS_META_PATH = EMBEDDING_DIR / "vectors_meta.json"
ASK_REPORT_PATH = support.REPORTS_DIR / "ask_report.json"
ASK_CONFIG_PATH = support.REPO_ROOT / "pipeline" / "ask.json"
QUESTIONS_PATH = support.REPO_ROOT / "pipeline" / "questions.json"
BACKEND_CONFIG_PATH = support.REPO_ROOT / "configs" / "backend.yaml"

MAX_HOPS = 2
DEFAULT_K = 5
DEFAULT_TEMPERATURE = 0.0
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

NO_GRAPH_REASON = ("no graph file: stage 09 has no nodes.json and edges.json to walk. "
                   "Run python pipeline/07_build_graph.py, then this stage again.")

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "insufficient_evidence": {"type": "boolean"},
    },
    "required": ["answer", "evidence_ids", "insufficient_evidence"],
}

PROMPT_TEMPLATE = """Answer the question using only the evidence lines below.

Question: {question}

Evidence lines:
{evidence}

Rules:
- Use only the evidence lines above. Do not add outside knowledge.
- If the lines do not contain the answer, say so in one sentence and return an empty evidence_ids list.
- Answer in one short paragraph.
- Put the ids of the lines your answer relies on in evidence_ids.

Return JSON with answer, evidence_ids and insufficient_evidence.
"""


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The flags a single question or the whole file needs."""
    parser = argparse.ArgumentParser(description="Answer one question over the graph and the vectors.")
    parser.add_argument("--question", default="", help="one question, asked outside the question file")
    parser.add_argument("--question-id", default="", help="ask only this id from pipeline/questions.json")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--k", type=int, default=0,
                        help="evidence lines per path (default: from pipeline/ask.json)")
    parser.add_argument("--embedder", default="auto", choices=["auto", "local", "gemini"],
                        help="which embedder to use (default: local, then the Gemini fallback)")
    parser.add_argument("--show-evidence", type=int, default=10,
                        help="how many evidence lines to print per answer (default: 10)")
    return parser.parse_args(argv)


def load_ask_config(path: Path = None) -> Dict[str, Any]:
    """The stage settings, with the one number the report needs when nothing is set."""
    config = support.read_json(Path(path or ASK_CONFIG_PATH))
    answer = config.get("answer") or {}
    embedding = config.get("embedding") or {}
    return {"k": int(answer.get("k") or DEFAULT_K),
            "max_output_tokens": int(answer.get("max_output_tokens") or 700),
            "temperature": float(answer.get("temperature", DEFAULT_TEMPERATURE)),
            "local_model": str(embedding.get("local_model") or ""),
            "local_dimensions": int(embedding.get("local_dimensions") or 0),
            "gemini_fallback_model": str(embedding.get("gemini_fallback_model") or "").strip(),
            "batch_size": int(embedding.get("batch_size") or 20)}


def answer_model(config_path: Path = None) -> Dict[str, Any]:
    """The provider and model both paths answer with, read from the configured chain."""
    try:
        plan = load_backend_config(Path(config_path or BACKEND_CONFIG_PATH))
    except BackendConfigError as error:
        raise SystemExit("The backend config cannot be read: " + str(error)) from None
    first = plan.providers[0]
    return {"provider": first.provider, "model": first.model,
            "max_output_tokens": first.max_output_tokens}


def questions_from_file(path: Path) -> List[Dict[str, Any]]:
    """The question rows, refusing a file that does not hold the shape stage 10 scores."""
    document = support.read_json(Path(path))
    rows = document.get("questions")
    if not isinstance(rows, list) or not rows:
        raise SystemExit("The question file holds no questions: " + str(path))
    for row in rows:
        for field in ("id", "question", "expected_answer"):
            if not str(row.get(field) or "").strip():
                raise SystemExit("A question in " + str(path) + " has no " + field + ".")
    return rows


def name_pattern(name: str) -> re.Pattern:
    """A word-boundary match, so 'AMD' does not match inside another word."""
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(name.strip()) + r"(?![A-Za-z0-9])",
                      re.IGNORECASE)


def name_in_question(name: str, question: str) -> bool:
    """True when the name appears in the question as a whole word."""
    if not name or not name.strip():
        return False
    return name_pattern(name).search(question) is not None


def names_in_question(names: List[str], question: str) -> bool:
    """True when any of these names appears in the question as a whole word."""
    for name in names:
        if name_in_question(name, question):
            return True
    return False


def matched_nodes(question: str, nodes: List[dict]) -> List[dict]:
    """Every node the question names, by its name or one of its aliases."""
    matched = []
    for node in nodes:
        names = [str(node.get("name") or "")]
        for alias in node.get("aliases") or []:
            names.append(str(alias))
        if names_in_question(names, question):
            matched.append(node)
    return matched


def edges_by_node(edges: List[dict]) -> Dict[str, List[dict]]:
    """Every edge that touches a node, in file order, for the walk."""
    index: Dict[str, List[dict]] = {}
    for edge in edges:
        for side in (edge["source_id"], edge["target_id"]):
            index.setdefault(side, []).append(edge)
    return index


def walk(edges: List[dict], seed_ids: List[str], max_hops: int) -> Dict[str, Any]:
    """Breadth-first from the seeds, up to max_hops, keeping the hop each edge was found at."""
    index = edges_by_node(edges)
    visited = set(seed_ids)
    frontier = list(seed_ids)
    walked: List[Dict[str, Any]] = []
    seen_edges = set()
    hops_used = 0
    for hop in range(1, max_hops + 1):
        next_frontier: List[str] = []
        for node_id in frontier:
            for edge in index.get(node_id, []):
                if edge["id"] in seen_edges:
                    continue
                seen_edges.add(edge["id"])
                walked.append({"edge": edge, "hop": hop})
                other = edge["target_id"] if edge["source_id"] == node_id else edge["source_id"]
                if other not in visited:
                    visited.add(other)
                    next_frontier.append(other)
        if next_frontier:
            hops_used = hop
        frontier = next_frontier
    return {"node_ids": list(visited), "edges": walked, "hops_used": hops_used}


def records_by_chunk(records: List[dict]) -> Dict[str, dict]:
    """chunk id -> the verified record, which is where every citation lives."""
    lookup: Dict[str, dict] = {}
    for record in records:
        lookup[record["chunk_id"]] = record
    return lookup


def usable_record(record: Optional[dict]) -> bool:
    """Only a record that passed stage 05 may supply evidence."""
    if record is None:
        return False
    if not record.get("accepted"):
        return False
    verification = record.get("verification") or {}
    return verification.get("passed") is True


def node_lines(node: dict, records: Dict[str, dict], limit: int) -> List[Dict[str, Any]]:
    """The cited sentences of one node, one per chunk, deduplicated by their text."""
    lines: List[Dict[str, Any]] = []
    seen = set()
    for chunk_id in node.get("chunk_ids") or []:
        record = records.get(chunk_id)
        if not usable_record(record):
            continue
        for entity in record.get("entities") or []:
            if squash_spaces(str(entity.get("canonical_name") or "")).casefold() != \
                    squash_spaces(str(node.get("name") or "")).casefold():
                continue
            text = squash_spaces(str(entity.get("evidence") or ""))
            if not text or text in seen:
                continue
            seen.add(text)
            lines.append({"text": text, "chunk_id": chunk_id, "hop": 0, "kind": "entity"})
            if len(lines) >= limit:
                return lines
    return lines


def collect(lines: List[Dict[str, Any]], seen: set, candidates: List[Dict[str, Any]],
            k: int) -> None:
    """Append candidate lines until the budget is spent, skipping a repeated sentence."""
    for line in candidates:
        if len(lines) >= k:
            return
        if line["text"] in seen:
            continue
        seen.add(line["text"])
        lines.append(line)


def number_lines(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Give every evidence line one id, from its chunk and its place in the list."""
    numbered = []
    for position, line in enumerate(lines):
        numbered.append(dict(line, id=line["chunk_id"] + "#E" + str(position)))
    return numbered


def edge_lines(walked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The cited sentence of every walked edge, in hop order, deduplicated by text."""
    lines: List[Dict[str, Any]] = []
    seen = set()
    for item in walked:
        edge = item["edge"]
        text = squash_spaces(str(edge.get("evidence") or ""))
        if not text or text in seen:
            continue
        seen.add(text)
        lines.append({"text": text, "chunk_id": edge["source_chunk_id"], "hop": item["hop"],
                      "kind": "relationship"})
    return lines


def graph_evidence(question: str, nodes: List[dict], edges: List[dict],
                   records: Dict[str, dict], k: int) -> Dict[str, Any]:
    """The evidence the graph path answers from: seed sentences first, then walked edges."""
    seeds = matched_nodes(question, nodes)
    if not seeds:
        return {"status": "no entity", "reason": "no node name or alias appears in the question",
                "lines": [], "seeds": [], "hops_used": 0}
    walked = walk(edges, [node["id"] for node in seeds], MAX_HOPS)
    lines: List[Dict[str, Any]] = []
    seen: set = set()
    for node in seeds:
        collect(lines, seen, node_lines(node, records, k), k)
    collect(lines, seen, edge_lines(walked["edges"]), k)
    return {"status": "ok", "reason": "", "lines": number_lines(lines),
            "seeds": [node["name"] for node in seeds],
            "hops_used": walked["hops_used"], "nodes_reached": len(walked["node_ids"])}


def answer_prompt(question: str, lines: List[Dict[str, Any]]) -> str:
    """One template for both paths, so only the evidence differs between them."""
    rendered = []
    for line in lines:
        rendered.append("[" + line["id"] + "] " + line["text"])
    return PROMPT_TEMPLATE.format(question=question.strip(), evidence="\n".join(rendered))


def token_counts(usage: Any) -> Dict[str, Optional[int]]:
    """Input and output tokens from either provider's usage block, never a made-up zero."""
    if not isinstance(usage, dict):
        return {"input": None, "output": None}
    prompt = usage.get("promptTokenCount")
    if prompt is None:
        prompt = usage.get("prompt_tokens")
    output = usage.get("candidatesTokenCount")
    if output is None:
        output = usage.get("completion_tokens")
    return {"input": prompt if isinstance(prompt, int) else None,
            "output": output if isinstance(output, int) else None}


def parse_answer(raw_text: Optional[str]) -> Dict[str, Any]:
    """The model's JSON answer, or a ValueError that says what was wrong with it."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("the model returned no usable text")
    document = json.loads(raw_text)
    if not isinstance(document, dict):
        raise ValueError("the answer was not a JSON object")
    answer = document.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("the answer field is empty")
    cited = document.get("evidence_ids")
    if not isinstance(cited, list):
        raise ValueError("evidence_ids is not a list")
    cited_ids = [str(item) for item in cited]
    return {"answer": answer.strip(), "cited_ids": cited_ids,
            "insufficient": bool(document.get("insufficient_evidence"))}


def provider_answerer(provider: str, model: str, max_output_tokens: int,
                      temperature: float) -> Callable[[str], Dict[str, Any]]:
    """One plain answer call, over the same tested transport the extraction uses."""
    client = JSONProvider(provider=provider, model=model, max_output_tokens=max_output_tokens,
                          temperature=temperature)
    try:
        client.ready()
    except ValueError as error:
        raise SystemExit("The answer model cannot run: " + str(error) + "\nSet "
                         + client.key_variable() + " in .env, then run this stage again.") from None

    def answer(prompt: str) -> Dict[str, Any]:
        return client.call(prompt, ANSWER_SCHEMA)

    return answer


def temperature_status(message: Any) -> str:
    """What the provider said about the temperature, so a silent ignore is not read as honoured."""
    text = str(message or "").casefold()
    if "temperature" in text:
        return "rejected: " + str(message)
    if text:
        return "not confirmed: the call failed before an answer (" + str(message) + ")"
    return "not confirmed: the call failed before an answer"


def ask(question: str, lines: List[Dict[str, Any]],
        answerer: Callable[[str], Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Send one prompt and keep the answer, its citations, its tokens and its latency."""
    prompt = answer_prompt(question, lines)
    started = time.monotonic()
    try:
        result = answerer(prompt)
    except (CallFailure, ValueError) as error:
        message = getattr(error, "message", None) or str(error)
        return {"answer": None, "cited_ids": [], "usage": {"input": None, "output": None},
                "seconds": round(time.monotonic() - started, 3), "error": str(error),
                "temperature_status": temperature_status(message)}
    seconds = round(time.monotonic() - started, 3)
    try:
        parsed = parse_answer(result.get("raw_text"))
    except (ValueError, TypeError) as error:
        return {"answer": None, "cited_ids": [], "usage": token_counts(result.get("usage")),
                "seconds": seconds, "error": str(error),
                "temperature_status": "not confirmed: the answer was unusable"}
    return {"answer": parsed["answer"], "cited_ids": parsed["cited_ids"],
            "insufficient": parsed["insufficient"], "usage": token_counts(result.get("usage")),
            "seconds": seconds, "error": None,
            "temperature_status": "accepted without error"}


def chunk_lines(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One evidence line per retrieved chunk, named so the answer can cite it."""
    lines = []
    for chunk in chunks:
        lines.append({"id": chunk["chunk_id"] + "#chunk", "text": chunk["text"],
                      "chunk_id": chunk["chunk_id"], "hop": None, "kind": "chunk",
                      "score": chunk["score"]})
    return lines


def empty_result(path: str, status: str, reason: str,
                 settings: Dict[str, Any]) -> Dict[str, Any]:
    """A path that could not answer, saying why, so a missing graph is never a silent blank."""
    return {"path": path, "status": status, "reason": reason, "answer": None,
            "cited_ids": [], "evidence": [], "hops_used": None, "seeds": [],
            "usage": {"input": None, "output": None}, "seconds": 0.0, "error": None,
            "provider": settings["provider"], "model": settings["model"],
            "temperature": settings["temperature"],
            "temperature_status": "not sent: no answer was asked for"}


def answered_result(path: str, found: Dict[str, Any], answered: Dict[str, Any],
                    settings: Dict[str, Any]) -> Dict[str, Any]:
    """One path's answer with the evidence lines it was allowed to use."""
    status = "answered" if answered["error"] is None else "error"
    return {"path": path, "status": status, "reason": "", "answer": answered["answer"],
            "cited_ids": answered["cited_ids"], "evidence": found["lines"],
            "hops_used": found.get("hops_used"), "seeds": found.get("seeds") or [],
            "usage": answered["usage"], "seconds": answered["seconds"],
            "error": answered["error"], "provider": settings["provider"],
            "model": settings["model"], "temperature": settings["temperature"],
            "temperature_status": answered["temperature_status"]}


def graph_path(question: str, context: Dict[str, Any], k: int,
               answerer: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    """Find the question's entities, walk the edges, answer from the cited sentences."""
    if not context["has_graph"]:
        return empty_result("graph", "no graph", NO_GRAPH_REASON, context["settings"])
    found = graph_evidence(question, context["nodes"], context["edges"], context["records"], k)
    if found["status"] != "ok":
        return empty_result("graph", "no evidence", found["reason"], context["settings"])
    if not found["lines"]:
        return empty_result("graph", "no evidence",
                            "the graph holds no cited sentence for this question",
                            context["settings"])
    answered = ask(question, found["lines"], answerer, context["settings"])
    return answered_result("graph", found, answered, context["settings"])


def vector_path(question: str, context: Dict[str, Any], k: int,
                answerer: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    """Embed the question, take the top k chunks by similarity, answer from those chunks."""
    if not context["chunks"]:
        return empty_result("vector", "no corpus",
                            "no kept chunks to embed; run python pipeline/03_filter_boilerplate.py",
                            context["settings"])
    question_vectors = context["embedder"]([question])
    if len(question_vectors) != 1:
        return empty_result("vector", "error", "the embedder returned no vector for the question",
                            context["settings"])
    retrieved = embed.top_chunks(question_vectors[0], context["vectors"], k)
    found = {"lines": chunk_lines(retrieved), "hops_used": None, "seeds": []}
    answered = ask(question, found["lines"], answerer, context["settings"])
    return answered_result("vector", found, answered, context["settings"])


def print_answer(result: Dict[str, Any], show: int) -> None:
    """One answer, its status, its citations and the evidence lines behind it."""
    support.show_row("path", result["path"])
    status = result["status"]
    if result["reason"]:
        status = status + ": " + result["reason"]
    support.show_row("status", status)
    support.show_row("answer", result["answer"] or "no answer")
    support.show_row("evidence ids", ", ".join(result["cited_ids"]) or "none")
    support.show_row("tokens in / out", str(result["usage"]["input"]) + " / "
                     + str(result["usage"]["output"]))
    support.show_row("seconds", result["seconds"])
    if result["hops_used"] is not None:
        support.show_row("hops used", result["hops_used"])
    for line in result["evidence"][:show]:
        print("    [" + line["id"] + "] " + line["text"][:160])


def select_questions(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """The one question on the command line, or the rows of the question file."""
    if args.question.strip():
        return [{"id": "adhoc", "question": args.question.strip(), "expected_answer": "",
                 "entities": [], "hops": 0}]
    rows = questions_from_file(Path(args.questions))
    if not args.question_id:
        return rows
    chosen = []
    for row in rows:
        if row["id"] == args.question_id:
            chosen.append(row)
    if not chosen:
        raise SystemExit("No question with id " + args.question_id + " in " + args.questions)
    return chosen


def report_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """One result as the run report keeps it: the answer, the ids and the cost, not the text."""
    evidence_ids = []
    for line in result["evidence"]:
        evidence_ids.append(line["id"])
    return {"status": result["status"], "reason": result["reason"],
            "answer": result["answer"], "cited_ids": result["cited_ids"],
            "evidence_ids": evidence_ids, "hops_used": result["hops_used"],
            "usage": result["usage"], "seconds": result["seconds"], "error": result["error"],
            "provider": result["provider"], "model": result["model"],
            "temperature": result["temperature"],
            "temperature_status": result["temperature_status"]}


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(CHUNKS_PATH, "python pipeline/03_filter_boilerplate.py")
    config = load_ask_config()
    k = args.k if args.k > 0 else config["k"]
    chunks = support.read_jsonl(CHUNKS_PATH)
    records = support.read_jsonl(RECORDS_PATH)
    has_graph = NODES_PATH.exists() and EDGES_PATH.exists()
    nodes = support.read_json(NODES_PATH) if has_graph else []
    edges = support.read_json(EDGES_PATH) if has_graph else []
    embedder, embedder_name = embed.resolve_embedder(args.embedder, config)
    vector_store = embed.chunk_vectors(chunks, embedder, embedder_name,
                                       VECTORS_PATH, VECTORS_META_PATH)
    model = answer_model()
    settings = {"provider": model["provider"], "model": model["model"],
                "temperature": config["temperature"], "k": k, "embedder": embedder_name,
                "vectors": vector_store["meta"]["count"], "chunks": len(chunks),
                "nodes": len(nodes), "edges": len(edges),
                "graph": "built" if has_graph else "no graph file"}
    answerer = provider_answerer(model["provider"], model["model"],
                                 config["max_output_tokens"], config["temperature"])
    context = {"nodes": nodes, "edges": edges, "records": records_by_chunk(records),
               "has_graph": has_graph, "chunks": chunks, "vectors": vector_store["vectors"],
               "embedder": embedder, "embedder_name": embedder_name, "settings": settings}
    support.show_step("09", "answer two ways")
    support.show_row("answer model", settings["provider"] + " " + settings["model"])
    support.show_row("temperature sent", str(settings["temperature"]) + " on both paths")
    support.show_row("evidence lines per path", k)
    support.show_row("embedder", embedder_name)
    support.show_row("vectors", str(vector_store["meta"]["count"]) + " for "
                     + str(len(chunks)) + " chunks"
                     + (" (reused from cache)" if vector_store["reused"] else " (built now)"))
    support.show_row("graph", "nodes " + str(len(nodes)) + ", edges " + str(len(edges))
                     if has_graph else "no graph file")
    answers = []
    for row in select_questions(args):
        print("")
        print("Question " + row["id"] + ": " + row["question"])
        graph_result = graph_path(row["question"], context, k, answerer)
        vector_result = vector_path(row["question"], context, k, answerer)
        for result in (graph_result, vector_result):
            print_answer(result, args.show_evidence)
        answers.append({"id": row["id"], "question": row["question"],
                        "graph": report_result(graph_result),
                        "vector": report_result(vector_result)})
    report = {"stage": "09_ask", "built_at": datetime.now(timezone.utc).isoformat(),
              "settings": settings, "answers": answers}
    support.write_json(ASK_REPORT_PATH, report)
    support.show_row("run report", support.repo_path(ASK_REPORT_PATH))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
