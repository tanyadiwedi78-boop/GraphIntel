"""Step 07 of the extraction phase: the agent loop as an API, and one page to ask it.

This step adds no answering logic of its own. Every route calls the functions step 06
already has: run_agent for the loop, gate_action for the confirmation gate, append_line
and save_turn for the record and the conversation. What it adds is a way to reach them
from a browser and to inspect a run afterwards.

Routes:
- POST /ask: {"question": "..."} runs the loop and returns the answer, the evidence it
  used with chunk and entity ids, the stop reason, the steps used and the run id. An
  answer that failed the evidence gate, or a loop that ran out of steps, comes back as
  422 with the reason, never as a 200 with an empty body.
- GET /health: five plain booleans with one line each: the graph file, the entity file,
  the chunk vectors, whether sentence-transformers can be imported, and whether a
  free-tier provider key is set. This is the first thing to check when nothing answers.
- GET /runs/{run_id}: one run record out of agent_runs.jsonl, so a wrong answer can be
  read through the API.
- POST /confirm: {"run_id": "..."} finishes a run that stopped at the gate. A step that
  would write or spend is never taken on the first pass: /ask returns 409 with what the
  action is, and only a confirmation for that run id runs it.

The page at / is one file with no framework, no build step and no CDN: a question box,
a button, and a result area that also renders a rejected answer and a run that stopped
because a tool returned nothing.

Run:  python -m app.extraction.07_api
      python -m uvicorn app.extraction.07_api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

PROVIDER_KEYS = ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY")
DEFAULT_PORT = 8000


def load_agent() -> Any:
    """Step 06 loaded by path: its file name starts with a digit, so it cannot be imported."""
    path = Path(__file__).resolve().parent / "06_agent.py"
    name = "app_extraction_agent"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AGENT = load_agent()

app = FastAPI(title="GraphIntel", version="1.0")

# Filled once per process, and replaced by the tests with fakes.
RUNTIME: Optional[Dict[str, Any]] = None
# run id -> the question a confirmation would finish, for runs stopped at the gate.
PENDING: Dict[str, Dict[str, Any]] = {}


class AskRequest(BaseModel):
    """One question, and an optional step budget."""

    question: str = ""
    budget: int = 0


class ConfirmRequest(BaseModel):
    """The run a confirmation belongs to."""

    run_id: str = ""


def key_present() -> str:
    """The name of the provider key that is set, or an empty string."""
    for name in PROVIDER_KEYS:
        if os.environ.get(name, "").strip():
            return name
    return ""


def build_runtime() -> Tuple[Optional[Dict[str, Any]], str]:
    """The model, the tools and the stored state, or the reason they cannot be built."""
    try:
        plan = AGENT.load_backend_config(AGENT.CONFIG_PATH)
    except Exception as error:
        return None, "cannot read configs/backend.yaml: " + str(error)
    if not plan.live_authorized:
        return None, ("configs/backend.yaml has live_authorized: false, so no model is called. "
                      "Set it to true on run day.")
    model, model_name, reason = AGENT.provider_model(plan)
    if model is None:
        return None, "no model available: " + reason
    chunks = AGENT.load_chunks(AGENT.CHUNKS_PATH)
    if not chunks:
        return None, ("no kept chunks at " + AGENT.shown_path(AGENT.CHUNKS_PATH)
                      + "; run python app/extraction/01_select_chunks.py first")
    entities = AGENT.load_entities(AGENT.ENTITIES_PATH)
    if not entities:
        return None, ("no resolved entities at " + AGENT.shown_path(AGENT.ENTITIES_PATH)
                      + "; run python app/extraction/04_resolve.py first")
    edges = AGENT.load_edges(AGENT.EDGES_PATH)
    graph = AGENT.graph_index(entities, edges)
    tools = AGENT.build_tools(chunks, graph, AGENT.build_searcher(chunks))
    return {"model": model, "model_name": model_name, "tools": tools,
            "facts": AGENT.load_memory(AGENT.MEMORY_PATH),
            "turns": AGENT.load_conversation(AGENT.CONVERSATION_PATH)["turns"],
            "budget": AGENT.DEFAULT_BUDGET}, ""


def runtime() -> Tuple[Optional[Dict[str, Any]], str]:
    """The process-wide runtime, built on first use."""
    global RUNTIME
    if RUNTIME is None:
        bundle, reason = build_runtime()
        if bundle is None:
            return None, reason
        RUNTIME = bundle
    return RUNTIME, ""


def health_item(ok: bool, means: str) -> Dict[str, Any]:
    """One check: a plain boolean and the line that says what it means."""
    return {"ok": bool(ok), "means": means}


def health() -> Dict[str, Any]:
    """What has to be true before a question can be answered."""
    edges = Path(AGENT.EDGES_PATH)
    entities = Path(AGENT.ENTITIES_PATH)
    vectors = Path(AGENT.VECTORS_PATH)
    key = key_present()
    return {
        "graph_file": health_item(edges.exists(), "the edges step 05 wrote; without it "
                                  "graph_lookup has nothing to walk"),
        "entity_file": health_item(entities.exists(), "the clusters step 04 wrote; without "
                                   "it the graph has no nodes"),
        "chunk_vectors": health_item(vectors.exists(), "the cached chunk vectors; "
                                    "vector_search builds this on its first use"),
        "sentence_transformers": health_item(
            importlib.util.find_spec("sentence_transformers") is not None,
            "the local embedding package; without it vector_search returns nothing"),
        "provider_key": health_item(bool(key), "a free-tier model key in the environment; "
                                 "without it no question can be answered"),
        "key_name": key,
        "paths": {"edges": AGENT.shown_path(edges), "entities": AGENT.shown_path(entities),
                  "vectors": AGENT.shown_path(vectors),
                  "runs": AGENT.shown_path(Path(AGENT.RUNS_PATH))},
    }


def pending_action(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The action a run is waiting to be allowed to take, or None when it is not waiting."""
    for step in record.get("steps") or []:
        gate = step.get("gate")
        if not gate:
            continue
        if gate.get("asked") and not gate.get("allowed"):
            return {"action": gate.get("action"), "reason": gate.get("reason"),
                    "step": step.get("step")}
    return None


def rejections(record: Dict[str, Any]) -> List[str]:
    """Every reason an answer was refused, so a failed run can be read from the response."""
    reasons: List[str] = []
    for step in record.get("steps") or []:
        for reason in step.get("reasons") or []:
            reasons.append(str(reason))
    return reasons


def steps_summary(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Each step, small enough to send and complete enough to read."""
    rows = []
    for step in record.get("steps") or []:
        rows.append({"step": step.get("step"), "action": step.get("action"),
                     "tool": step.get("tool"), "arguments": step.get("arguments"),
                     "note": step.get("note"), "empty": step.get("empty"),
                     "accepted": step.get("accepted"), "reasons": step.get("reasons"),
                     "gate": step.get("gate")})
    return rows


def response_of(record: Dict[str, Any], waiting: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The run as the API returns it: the answer, its evidence, and why it stopped."""
    answer = record.get("answer") or {}
    return {"run_id": record.get("run_id"), "question": record.get("question"),
            "answer": answer.get("claims") if answer else None,
            "answer_text": AGENT.answer_text(record),
            "stop_reason": record.get("stop_reason"), "steps_used": record.get("steps_used"),
            "budget": record.get("budget"),
            "evidence": {"chunk_ids": record.get("evidence_chunk_ids") or [],
                         "entity_ids": record.get("evidence_entity_ids") or []},
            "memory_used": record.get("memory_used") or [],
            "rejections": rejections(record), "needs_confirmation": waiting,
            "steps": steps_summary(record), "model": record.get("model")}


def finish(record: Dict[str, Any]) -> None:
    """Keep the run and the turn, the same two writes step 06 makes on its own."""
    AGENT.append_line(AGENT.RUNS_PATH, record)
    AGENT.save_turn(AGENT.CONVERSATION_PATH, str(record.get("question")),
                    AGENT.answer_text(record), str(record.get("stop_reason")))


@app.get("/health")
def health_route() -> Dict[str, Any]:
    """The five checks, each a boolean with the line that says what it means."""
    return health()


@app.post("/ask")
def ask_route(request: AskRequest) -> Any:
    """One question through the loop, with no write and no cost taken without confirmation."""
    question = " ".join(str(request.question or "").split())
    if not question:
        raise HTTPException(status_code=422, detail="a question is required")
    bundle, reason = runtime()
    if bundle is None:
        raise HTTPException(status_code=503, detail=reason)
    budget = request.budget if request.budget > 0 else bundle["budget"]
    record = AGENT.run_agent(question, bundle["model"], bundle["tools"], budget,
                             bundle["facts"], bundle["turns"], False, AGENT.gate_action,
                             bundle["model_name"])
    finish(record)
    waiting = pending_action(record)
    if waiting is not None:
        # Nothing that writes or spends runs until a confirmation names this run.
        PENDING[record["run_id"]] = {"question": question, "budget": budget}
        return JSONResponse(status_code=409, content=response_of(record, waiting))
    if record.get("answer") is None:
        raise HTTPException(status_code=422, detail={
            "message": "No answer was accepted: the loop stopped on "
                       + str(record.get("stop_reason")),
            "stop_reason": record.get("stop_reason"),
            "rejections": rejections(record),
            "run_id": record.get("run_id"),
            "steps_used": record.get("steps_used"),
            "steps": steps_summary(record)})
    return response_of(record, None)


@app.post("/confirm")
def confirm_route(request: ConfirmRequest) -> Any:
    """Run a question that stopped at the gate, now that the person has confirmed it."""
    pending = PENDING.get(request.run_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="no run is waiting for confirmation with "
                                                   "that id")
    bundle, reason = runtime()
    if bundle is None:
        raise HTTPException(status_code=503, detail=reason)
    record = AGENT.run_agent(pending["question"], bundle["model"], bundle["tools"],
                             pending["budget"], bundle["facts"], bundle["turns"], True,
                             AGENT.gate_action, bundle["model_name"])
    finish(record)
    PENDING.pop(request.run_id, None)
    body = response_of(record, None)
    body["confirmed_from"] = request.run_id
    if record.get("answer") is None:
        raise HTTPException(status_code=422, detail=body)
    return body


@app.get("/runs/{run_id}")
def run_route(run_id: str) -> Dict[str, Any]:
    """One run record from agent_runs.jsonl, so a wrong answer can be inspected."""
    path = Path(AGENT.RUNS_PATH)
    if not path.exists():
        raise HTTPException(status_code=404, detail="no run file at "
                                                   + AGENT.shown_path(path))
    found = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if str(row.get("run_id")) == run_id:
                found = row
    if found is None:
        raise HTTPException(status_code=404, detail="no run with id " + run_id)
    return found


@app.get("/", response_class=HTMLResponse)
def page_route() -> str:
    """The one page: a question box, a button, and the result area."""
    return PAGE


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GraphIntel</title>
<style>
  :root { color-scheme: light; }
  body { margin: 0; font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
         background: #f6f7f9; color: #16181d; }
  main { max-width: 780px; margin: 0 auto; padding: 40px 20px 64px; }
  h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
  .sub { color: #5b6270; margin: 0 0 24px; font-size: 14px; }
  form { display: flex; gap: 8px; }
  input { flex: 1; padding: 11px 13px; border: 1px solid #ccd1d9; border-radius: 8px;
          font-size: 15px; background: #fff; }
  input:focus { outline: 2px solid #2f6df6; outline-offset: 1px; border-color: #2f6df6; }
  button { padding: 11px 18px; border: 0; border-radius: 8px; background: #2f6df6;
           color: #fff; font-size: 15px; cursor: pointer; }
  button:disabled { background: #9db4e8; cursor: default; }
  button.ghost { background: #fff; color: #16181d; border: 1px solid #ccd1d9; }
  .card { margin-top: 24px; background: #fff; border: 1px solid #e3e6eb;
          border-radius: 10px; padding: 18px 20px; }
  .hidden { display: none; }
  .answer { font-size: 16px; margin: 0 0 12px; white-space: pre-wrap; }
  .meta { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 12px; }
  .tag { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #eef1f6;
         color: #3b4250; }
  .tag.ok { background: #e6f4ea; color: #1e6b34; }
  .tag.warn { background: #fdf0e3; color: #8a4b12; }
  .tag.bad { background: #fdeaea; color: #8f2222; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em;
       color: #5b6270; margin: 18px 0 8px; }
  ul { margin: 0; padding-left: 18px; }
  li { margin: 4px 0; }
  code { font: 13px/1.4 ui-monospace, "Cascadia Mono", Consolas, monospace;
         background: #f1f3f7; padding: 1px 5px; border-radius: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #eef0f4;
           vertical-align: top; }
  th { color: #5b6270; font-weight: 600; }
  .note { color: #5b6270; font-size: 13px; }
  .error { border-color: #f0c9c9; background: #fffafa; }
</style>
</head>
<body>
<main>
  <h1>GraphIntel</h1>
  <p class="sub">Ask a question over the filing graph. Every answer carries the chunks it came from.</p>
  <form id="ask-form">
    <input id="question" name="question" placeholder="Which companies does Apple depend on?"
           autocomplete="off" autofocus>
    <button id="ask" type="submit">Ask</button>
  </form>
  <div id="result" class="card hidden"></div>
</main>
<script>
const result = document.getElementById("result");
const askButton = document.getElementById("ask");
const questionBox = document.getElementById("question");

function escapeText(value) {
  const node = document.createElement("span");
  node.textContent = value === null || value === undefined ? "" : String(value);
  return node.innerHTML;
}

function tag(text, kind) {
  return '<span class="tag ' + (kind || "") + '">' + escapeText(text) + "</span>";
}

function evidenceList(evidence) {
  const chunks = (evidence && evidence.chunk_ids) || [];
  const entities = (evidence && evidence.entity_ids) || [];
  if (!chunks.length && !entities.length) {
    return '<p class="note">No evidence was retrieved.</p>';
  }
  let html = "";
  if (chunks.length) {
    html += "<h2>Evidence chunks</h2><ul>";
    for (const id of chunks) { html += "<li><code>" + escapeText(id) + "</code></li>"; }
    html += "</ul>";
  }
  if (entities.length) {
    html += "<h2>Entities used</h2><ul>";
    for (const id of entities) { html += "<li><code>" + escapeText(id) + "</code></li>"; }
    html += "</ul>";
  }
  return html;
}

function stepTable(steps) {
  if (!steps || !steps.length) { return ""; }
  let html = "<h2>Steps</h2><table><thead><tr><th>#</th><th>Step</th><th>What happened</th></tr></thead><tbody>";
  for (const step of steps) {
    let what = step.note || "";
    if (step.empty) { what += " (returned nothing)"; }
    if (step.accepted === true) { what += "answer accepted"; }
    if (step.accepted === false) { what += " rejected: " + (step.reasons || []).join("; "); }
    if (step.gate) { what += " gate: " + step.gate.reason; }
    html += "<tr><td>" + escapeText(step.step) + "</td><td><code>"
         + escapeText(step.tool || step.action) + "</code></td><td>" + escapeText(what)
         + "</td></tr>";
  }
  return html + "</tbody></table>";
}

function renderRecord(body) {
  const stop = body.stop_reason || "";
  const kind = stop === "accepted_answer" ? "ok" : "warn";
  let html = '<p class="answer">' + escapeText(body.answer_text || "No answer.") + "</p>";
  html += '<div class="meta">' + tag(stop, kind)
       + tag("steps " + body.steps_used + " / " + body.budget)
       + tag("run " + body.run_id) + "</div>";
  if (body.rejections && body.rejections.length) {
    html += "<h2>Why it was rejected</h2><ul>";
    for (const reason of body.rejections) { html += "<li>" + escapeText(reason) + "</li>"; }
    html += "</ul>";
  }
  html += evidenceList(body.evidence);
  html += stepTable(body.steps);
  return html;
}

function renderConfirmation(body) {
  const waiting = body.needs_confirmation || {};
  let html = '<p class="answer">This question wants to run <code>'
       + escapeText(waiting.action) + "</code>, which writes or spends. Nothing has run yet.</p>";
  html += '<div class="meta">' + tag("needs confirmation", "warn")
       + tag("run " + body.run_id) + "</div>";
  html += '<p class="note">' + escapeText(waiting.reason || "") + "</p>";
  html += '<button id="confirm" type="button">Confirm and run it</button>';
  html += evidenceList(body.evidence);
  html += stepTable(body.steps);
  return html;
}

function renderFailure(detail) {
  const info = typeof detail === "string" ? { message: detail } : (detail || {});
  let html = '<p class="answer">' + escapeText(info.message || "The question could not be answered.")
       + "</p>";
  html += '<div class="meta">' + tag(info.stop_reason || "failed", "bad");
  if (info.steps_used) { html += tag("steps " + info.steps_used); }
  if (info.run_id) { html += tag("run " + info.run_id); }
  html += "</div>";
  if (info.rejections && info.rejections.length) {
    html += "<h2>Why it was rejected</h2><ul>";
    for (const reason of info.rejections) { html += "<li>" + escapeText(reason) + "</li>"; }
    html += "</ul>";
  }
  html += stepTable(info.steps);
  return html;
}

async function ask() {
  const question = questionBox.value.trim();
  if (!question) { return; }
  askButton.disabled = true;
  result.classList.remove("hidden", "error");
  result.innerHTML = '<p class="note">Thinking through the graph and the chunks...</p>';
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question})
    });
    const body = await response.json();
    if (response.status === 409) {
      result.innerHTML = renderConfirmation(body);
      const confirm = document.getElementById("confirm");
      confirm.addEventListener("click", function () { confirmRun(body.run_id); });
      return;
    }
    if (!response.ok) {
      result.classList.add("error");
      result.innerHTML = renderFailure(body.detail);
      return;
    }
    result.innerHTML = renderRecord(body);
  } catch (error) {
    result.classList.add("error");
    result.innerHTML = renderFailure("The request failed: " + error);
  } finally {
    askButton.disabled = false;
  }
}

async function confirmRun(runId) {
  result.innerHTML = '<p class="note">Confirmed. Running the action...</p>';
  try {
    const response = await fetch("/confirm", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({run_id: runId})
    });
    const body = await response.json();
    if (!response.ok) {
      result.classList.add("error");
      result.innerHTML = renderFailure(body.detail);
      return;
    }
    result.innerHTML = renderRecord(body);
  } catch (error) {
    result.classList.add("error");
    result.innerHTML = renderFailure("The request failed: " + error);
  }
}

document.getElementById("ask-form").addEventListener("submit", function (event) {
  event.preventDefault();
  ask();
});
</script>
</body>
</html>
"""


def main() -> int:
    """Serve the app on the loopback address, so nothing is exposed by accident."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=DEFAULT_PORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
