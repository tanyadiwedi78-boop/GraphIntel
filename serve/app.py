"""The page and the two routes behind it: ask a question, and say what this build holds.

This is the live link. It reads one bundle built by serve/bundle.py, so it starts with
no data folder, no Neo4j and no local model. Every answer carries the path that answered
(vector, graph or both), the reason that path was chosen, and the citations behind it.

Routes:
- GET /: one page, one question box, one answer, its badge and its citations.
- POST /ask: {"question": "..."} returns the answer, the path, the reason, the citations
  and how long it took. A question that cannot be answered comes back as a refusal with
  the reason, never as an empty answer.
- GET /healthz: what the bundle holds and which keys are set, so a blank page can be
  diagnosed without reading a log.

Run:  python serve/bundle.py && uvicorn serve.app:app --port 8000
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from serve import answer, engine, router

DEFAULT_BUNDLE = HERE / "artifacts" / "bundle.json.gz"
PAGE_PATH = HERE / "page" / "index.html"
MAX_QUESTION_CHARS = 400

app = FastAPI(title="GraphIntel", docs_url=None, redoc_url=None)

STATE: Dict[str, Any] = {"bundle": None, "problem": "", "chain": None, "asked": 0}


class AskRequest(BaseModel):
    """One question, which is the only thing the page sends."""

    question: str


def bundle_path() -> Path:
    """Where the bundle is: the Space's own copy, unless BUNDLE_PATH says otherwise."""
    return Path(os.environ.get("BUNDLE_PATH", str(DEFAULT_BUNDLE)))


def load_bundle() -> Optional[engine.Bundle]:
    """Load the bundle once, and remember the reason when it cannot be loaded."""
    if STATE["bundle"] is not None or STATE["problem"]:
        return STATE["bundle"]
    try:
        STATE["bundle"] = engine.load(bundle_path())
    except SystemExit as error:
        STATE["problem"] = str(error)
    except ValueError as error:
        STATE["problem"] = "the bundle at " + str(bundle_path()) + " is not readable: " + str(error)
    return STATE["bundle"]


def chain() -> List[Dict[str, Any]]:
    """The provider chain, read once from the chain file beside this package."""
    if STATE["chain"] is None:
        STATE["chain"] = answer.load_chain(HERE)
    return STATE["chain"]


@app.get("/")
def page() -> FileResponse:
    """The one page. No build step, no framework, no CDN."""
    if not PAGE_PATH.exists():
        raise HTTPException(status_code=500, detail="the page file is missing from this build")
    return FileResponse(str(PAGE_PATH), media_type="text/html")


@app.get("/healthz")
def healthz() -> JSONResponse:
    """What this build holds, and which of the model keys are set."""
    bundle = load_bundle()
    keys = {provider: bool(engine.api_key(provider))
            for provider in ("gemini", "openrouter", "groq")}
    body: Dict[str, Any] = {"ok": bundle is not None, "problem": STATE["problem"],
                            "bundle_path": str(bundle_path()), "keys": keys,
                            "chain": [spec.get("provider", "") + "/" + spec.get("model", "")
                                      for spec in chain()],
                            "asked": STATE["asked"]}
    if bundle is not None:
        body["bundle"] = bundle.summary()
    return JSONResponse(body, status_code=200 if bundle is not None else 503)


@app.post("/ask")
def ask_route(request: AskRequest) -> JSONResponse:
    """Answer one question from the bundle, with the path, the reason and the citations."""
    started = time.time()
    question = " ".join(str(request.question or "").split())
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Type a question first.")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=400, detail="Keep the question under "
                                                    + str(MAX_QUESTION_CHARS) + " characters.")
    bundle = load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail=STATE["problem"] or "no bundle is loaded")
    decision = router.route(question, bundle.nodes, bundle.companies)
    question_vector = None
    embed_note = ""
    key = engine.api_key("gemini")
    if bundle.vectors and bundle.embedding_model and key:
        try:
            question_vector = engine.embed_question(question, bundle.embedding_model, key)
        except ValueError as error:
            embed_note = "the question could not be embedded (" + str(error)[:120] + ")"
    collected = engine.collect(bundle, decision, question, question_vector)
    result = answer.ask(question, bundle, collected, chain())
    if embed_note and collected["search"] == "words":
        result["reason"] = result["reason"] + "; " + embed_note
    rows = engine.citations(bundle, collected)
    cited = [row for row in rows if row["chunk_id"] in set(result["cited"])]
    shown = cited or rows[:3]
    elapsed = int((time.time() - started) * 1000)
    STATE["asked"] = int(STATE["asked"]) + 1
    body = {"question": question, "path": decision["path"], "route_reason": decision["reason"],
            "entities": [entity["name"] for entity in decision["entities"]],
            "answer": result["answer"], "status": result["status"], "reason": result["reason"],
            "model": result.get("model", ""), "search": collected["search"],
            "counts": collected["counts"], "citations": shown,
            "citations_cited": bool(cited), "latency_ms": elapsed,
            "bundle": bundle.summary()}
    print(str(elapsed).rjust(6) + " ms  " + decision["path"].ljust(6) + "  "
          + result["status"].ljust(13) + "  " + question, flush=True)
    return JSONResponse(body)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
