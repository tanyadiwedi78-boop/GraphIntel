"""The two answer paths as plain callables, so stage 12 can run either one.

The graph path is step 06's loop: tools over the resolved graph, the vector index and the
chunks, with the evidence gate it already has. The vector path is step 11: retrieve the
nearest chunks, ask, and check the cited ids. Neither path is rewritten here; this file
only wires what those two steps already expose into one shape.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

from app.extraction import qa_support as qa
from app.extraction.backend_config import load_backend_config
from app.extraction.step_files import load_step

GRAPH_BUDGET = 4
EVIDENCE_CHARS = 300
BACKEND_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "backend.yaml"

Answerer = Callable[[str], Dict[str, Any]]


def evidence_rows(chunk_ids: List[str], texts: Dict[str, str]) -> List[Dict[str, str]]:
    """The opening of each cited chunk, so a reader can check the citation without a lookup."""
    rows: List[Dict[str, str]] = []
    for chunk_id in chunk_ids:
        text = " ".join(str(texts.get(chunk_id, "")).split())
        rows.append({"chunk_id": chunk_id, "opening": text[:EVIDENCE_CHARS]})
    return rows


def graph_answerer() -> Answerer:
    """Step 06's agent loop, one question at a time, over the files it already reads."""
    step06 = load_step("06_agent.py")
    chunks = step06.load_chunks(step06.CHUNKS_PATH)
    entities = step06.load_entities(step06.ENTITIES_PATH)
    edges = step06.load_edges(step06.EDGES_PATH)
    if not entities or not edges:
        raise SystemExit("The graph is missing: run step 04 and step 05 first.")
    graph = step06.graph_index(entities, edges)
    searcher = step06.build_searcher(chunks)
    print("  graph path: " + str(searcher["embedded"]) + " chunks with embeddings, "
          + str(len(edges)) + " edges")
    tools = step06.build_tools(chunks, graph, searcher)
    plan = load_backend_config(BACKEND_CONFIG_PATH)
    model, provider, problem = step06.provider_model(plan)
    if model is None:
        raise SystemExit("No model for the graph path: " + problem)
    texts = {chunk_id: str(row.get("text") or "") for chunk_id, row in chunks.items()}

    def answer(question: str) -> Dict[str, Any]:
        """One question through the graph loop."""
        record = step06.run_agent(question, model, tools, GRAPH_BUDGET, [], [], False)
        cited = list(record.get("evidence_chunk_ids") or [])
        return {"answer": step06.answer_text(record), "cited": cited,
                "status": str(record.get("stop_reason") or ""), "model": provider,
                "evidence": evidence_rows(cited, texts)}

    return answer


def vector_answerer() -> Answerer:
    """Step 11's vector path: retrieve, ask, check the citations."""
    step11 = load_step("11_answer_question.py")
    qa.load_env_file()
    settings = qa.load_settings()
    store = qa.load_vectors()
    if not store["vectors"]:
        raise SystemExit("No vectors: run step 09 first.")
    print("  vector path: " + str(len(store["vectors"])) + " chunks with embeddings")
    texts = qa.chunk_texts()
    key = qa.gemini_key()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set, so a question cannot be embedded.")
    client, model_name = qa.answer_model(settings)

    def answer(question: str) -> Dict[str, Any]:
        """One question through the vector path."""
        found = qa.retrieve(question, store, settings, key)
        raw_text = qa.ask(client, step11.SYSTEM, step11.user_message(question, found, texts))
        verdict = step11.judge(raw_text, found)
        cited = list(verdict["cited"])
        return {"answer": verdict["answer"], "cited": cited,
                "status": verdict["verdict"], "model": model_name,
                "evidence": evidence_rows(cited, texts)}

    return answer
