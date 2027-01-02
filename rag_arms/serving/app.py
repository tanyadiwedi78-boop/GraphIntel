"""The API and the page.

Started with: uvicorn serving.app:app --reload  (from the rag_arms folder)
The arm it serves is the winner of the last report, or vector_top5 when no report exists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag_arms.answering.answer import answer_question
from rag_arms.config import Settings, load_config
from rag_arms.evaluation.report import winning_arm
from rag_arms.evaluation.run import SUMMARY_FILE, read_rows
from rag_arms.evaluation.score import ScoreRow
from rag_arms.evaluation.report import summarise_arm
from rag_arms.retrieval.arms import Resources, Retriever, build_arm, load_resources

DEFAULT_ARM = "vector_top5"
PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rag_arms</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 46rem; padding: 0 1rem; line-height: 1.5; }}
input[type=text] {{ width: 100%; padding: 0.6rem; font-size: 1rem; }}
button {{ margin-top: 0.6rem; padding: 0.5rem 1rem; font-size: 1rem; }}
pre {{ white-space: pre-wrap; background: #f4f4f4; padding: 1rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.3rem 0.5rem; text-align: left; }}
</style>
</head>
<body>
<h1>rag_arms</h1>
<p>Arm in use: <strong>{arm}</strong>. Corpus fingerprint: <code>{fingerprint}</code>.</p>
<input id="question" type="text" placeholder="Ask a question about the filings">
<button id="ask" type="button">Ask</button>
<pre id="answer">No answer yet.</pre>
<h2>Last report</h2>
{table}
<script>
document.getElementById("ask").addEventListener("click", async function () {{
  const question = document.getElementById("question").value;
  const output = document.getElementById("answer");
  output.textContent = "Asking...";
  const response = await fetch("/ask", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ question: question }})
  }});
  const data = await response.json();
  let text = data.answer || "(no answer)";
  text += "\\n\\nrefused: " + data.refused + "   arm: " + data.arm + "   " + Math.round(data.latency_ms) + " ms";
  for (const citation of data.citations) {{
    text += "\\n\\n[" + citation.chunk_id + "] " + citation.quote;
  }}
  output.textContent = text;
}});
</script>
</body>
</html>
"""


class AskRequest(BaseModel):
    """What the page and any client sends."""

    question: str
    arm: str = ""


class AnswerResponse(BaseModel):
    """What comes back: the answer, the quotes, and what it cost in time."""

    answer: str
    citations: List[Dict[str, str]]
    refused: bool
    latency_ms: float
    arm: str


def load_serving_arm(settings: Settings, report_path: Path) -> tuple:
    """Build only the winning arm, and the resources it needs."""
    arm_name = DEFAULT_ARM
    summaries = read_summaries(report_path)
    winner = winning_arm(summaries)
    if winner:
        arm_name = winner
    resources = load_resources(settings)
    retriever = build_arm(arm_name, settings, resources)
    return arm_name, retriever, resources


def read_summaries(report_path: Path) -> List[Any]:
    """The table rows from the last report, or none when nothing has been run."""
    run_dir = Path(report_path)
    summaries: List[Any] = []
    if not run_dir.exists():
        return summaries
    for arm_dir in sorted(run_dir.iterdir()):
        if not arm_dir.is_dir():
            continue
        rows_path = arm_dir / "rows.jsonl"
        if not rows_path.exists():
            continue
        rows = read_rows(rows_path)
        summaries.append(summarise_arm(arm_dir.name, rows))
    return summaries


def report_table_html(report_path: Path) -> str:
    """The table the report wrote, as plain HTML rows."""
    summaries = read_summaries(report_path)
    if not summaries:
        return "<p>No runs yet. Run scripts/03_run_arm.py first.</p>"
    header = "<tr><th>arm</th><th>questions</th><th>retrieved</th><th>grounded</th><th>accepted</th><th>p50</th><th>p95</th></tr>"
    rows: List[str] = [header]
    for summary in summaries:
        rows.append(
            "<tr>"
            f"<td>{summary.arm}</td>"
            f"<td>{summary.questions}</td>"
            f"<td>{summary.retrieved}</td>"
            f"<td>{summary.grounded}</td>"
            f"<td>{summary.accepted}</td>"
            f"<td>{summary.retrieval_p50:.0f} ms</td>"
            f"<td>{summary.retrieval_p95:.0f} ms</td>"
            "</tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def create_app(settings: Settings) -> FastAPI:
    """Build the app. The index and the model load on the first question, not at import."""
    app = FastAPI(title="rag_arms")
    state: Dict[str, Any] = {"arm_name": "", "retriever": None, "resources": None}

    def ensure_loaded() -> None:
        if state["retriever"] is not None:
            return
        arm_name, retriever, resources = load_serving_arm(settings, settings.run_dir)
        state["arm_name"] = arm_name
        state["retriever"] = retriever
        state["resources"] = resources

    @app.get("/health")
    def health_route() -> Dict[str, Any]:
        """Is the index loaded, which arm, and which corpus."""
        ensure_loaded()
        resources: Resources = state["resources"]
        return {
            "index_loaded": True,
            "chunks": len(resources.index.chunks),
            "windows": len(resources.index.windows),
            "arm": state["arm_name"],
            "corpus_fingerprint": resources.index.fingerprint(),
        }

    @app.post("/ask")
    def ask_route(request: AskRequest) -> AnswerResponse:
        """One question through the serving arm, through the same answering path as the runs."""
        ensure_loaded()
        retriever: Retriever = state["retriever"]
        resources: Resources = state["resources"]
        if resources.client is None:
            return AnswerResponse(
                answer="",
                citations=[],
                refused=True,
                latency_ms=0.0,
                arm=state["arm_name"],
            )
        chunks = retriever.retrieve(request.question)
        answer = answer_question(request.question, chunks, resources.client, resources.answer_prompt)
        citations: List[Dict[str, str]] = []
        for citation in answer.citations:
            citations.append({"chunk_id": citation.chunk_id, "quote": citation.quote})
        return AnswerResponse(
            answer=answer.text,
            citations=citations,
            refused=answer.refused,
            latency_ms=answer.latency_ms,
            arm=state["arm_name"],
        )

    @app.get("/", response_class=HTMLResponse)
    def page_route() -> str:
        """The ask box, the answer, its quotes, and the table the report wrote."""
        ensure_loaded()
        resources: Resources = state["resources"]
        fingerprint = str(resources.index.fingerprint().get("sha256", ""))[:12]
        return PAGE_TEMPLATE.format(
            arm=state["arm_name"],
            fingerprint=fingerprint,
            table=report_table_html(settings.run_dir),
        )

    return app


settings = load_config()
app = create_app(settings)
