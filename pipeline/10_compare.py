"""Stage 10: run the question file through both paths and score the citations.

The rule this stage exists for: an answer counts as correct only when the
evidence it cites contains the expected answer. A right answer with the wrong
citation scores zero, because a graph answer that cannot be traced to a filing
sentence is not what the graph is for.

Per question and in total it reports whether the answer matched, which path got
it, how many hops the graph needed, and the tokens and latency each path spent.
Two files are written: compare_report.json for the numbers, and compare_report.md,
a table to paste into the README.

A question whose expected answer still starts with REPLACE is not scored: it is
counted and printed as a placeholder, so an unchecked answer cannot look like a
win.

Run:  python pipeline/10_compare.py
      python pipeline/10_compare.py --k 5 --questions pipeline/questions.json
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.contracts import squash_spaces
from pipeline import embed, support

STAGE_09_PATH = support.REPO_ROOT / "pipeline" / "09_ask.py"
QUESTIONS_PATH = support.REPO_ROOT / "pipeline" / "questions.json"
REPORT_JSON = support.REPORTS_DIR / "compare_report.json"
REPORT_MARKDOWN = support.REPORTS_DIR / "compare_report.md"
PLACEHOLDER_PREFIX = "replace"

RULE = ("an answer is correct only when the expected answer appears in the text of the evidence "
        "lines it cites, and the answer itself matches; a right answer with a wrong citation "
        "scores zero")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The question file, the evidence budget and the embedder choice."""
    parser = argparse.ArgumentParser(description="Compare the graph path with the vector path.")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="the question file")
    parser.add_argument("--k", type=int, default=0, help="evidence lines per path (default: from ask.json)")
    parser.add_argument("--embedder", default="auto", choices=["auto", "local", "gemini"],
                        help="which embedder to use (default: local, then the Gemini fallback)")
    parser.add_argument("--show", type=int, default=20, help="how many questions to print (default: 20)")
    return parser.parse_args(argv)


def load_ask_stage(path: Path = None) -> ModuleType:
    """Import stage 09 by path, because a file named 09_ask.py has no importable name."""
    source = Path(path or STAGE_09_PATH)
    module_name = "clean_pipeline_09_ask"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise SystemExit("Cannot load stage 09 from " + str(source))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def normalised(text: str) -> str:
    """Case and whitespace folded, so a citation check is about words, not layout."""
    return squash_spaces(str(text)).casefold()


def is_placeholder(expected: str) -> bool:
    """True for an expected answer nobody has checked against a filing yet."""
    return normalised(expected).startswith(PLACEHOLDER_PREFIX)


def contains_expected(expected: str, texts: List[str]) -> bool:
    """True when the expected answer appears inside the given text."""
    target = normalised(expected)
    if not target:
        return False
    return target in normalised(" ".join(texts))


def cited_evidence(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The evidence lines the answer actually cited, by id."""
    by_id: Dict[str, dict] = {}
    for line in result["evidence"]:
        by_id[line["id"]] = line
    cited = []
    for evidence_id in result["cited_ids"]:
        line = by_id.get(evidence_id)
        if line is not None:
            cited.append(line)
    return cited


def unknown_citations(result: Dict[str, Any]) -> List[str]:
    """Ids the answer cited that were never offered to it, which is a citation failure."""
    offered = set()
    for line in result["evidence"]:
        offered.add(line["id"])
    unknown = []
    for evidence_id in result["cited_ids"]:
        if evidence_id not in offered:
            unknown.append(evidence_id)
    return unknown


def score_path(result: Dict[str, Any], expected: str) -> Dict[str, Any]:
    """The correctness rule: the cited text has to hold the expected answer."""
    cited = cited_evidence(result)
    answer_match = contains_expected(expected, [result["answer"] or ""])
    citation_ok = contains_expected(expected, [line["text"] for line in cited])
    return {"answer_match": answer_match, "citation_ok": citation_ok,
            "correct": bool(answer_match and citation_ok),
            "cited": [line["id"] for line in cited],
            "unknown_citations": unknown_citations(result)}


def unscored_path(result: Dict[str, Any]) -> Dict[str, Any]:
    """A path result for a placeholder question: nothing is called right or wrong."""
    return {"answer_match": None, "citation_ok": None, "correct": False,
            "cited": [line["id"] for line in cited_evidence(result)],
            "unknown_citations": unknown_citations(result)}


def winner(graph: Dict[str, Any], vector: Dict[str, Any], scored: bool) -> str:
    """Which path answered correctly, in one word for the table."""
    if not scored:
        return "unscored"
    if graph["correct"] and vector["correct"]:
        return "both"
    if graph["correct"]:
        return "graph"
    if vector["correct"]:
        return "vector"
    return "neither"


def compare_one(row: Dict[str, Any], context: Dict[str, Any], k: int,
                answerer: Callable[[str], Dict[str, Any]],
                ask: ModuleType) -> Dict[str, Any]:
    """Both paths for one question, each scored against the same expected answer."""
    expected = str(row.get("expected_answer") or "")
    scored = not is_placeholder(expected)
    graph_result = ask.graph_path(row["question"], context, k, answerer)
    vector_result = ask.vector_path(row["question"], context, k, answerer)
    if scored:
        graph_score = score_path(graph_result, expected)
        vector_score = score_path(vector_result, expected)
    else:
        graph_score = unscored_path(graph_result)
        vector_score = unscored_path(vector_result)
    return {"id": row["id"], "question": row["question"], "expected_answer": expected,
            "declared_hops": row.get("hops"), "scored": scored,
            "graph": dict(graph_result, **graph_score),
            "vector": dict(vector_result, **vector_score),
            "winner": winner(graph_score, vector_score, scored)}


def token_total(result: Dict[str, Any]) -> Optional[int]:
    """Input plus output tokens for one answer, or nothing when the provider said neither."""
    used = result["usage"]
    if used["input"] is None and used["output"] is None:
        return None
    return (used["input"] or 0) + (used["output"] or 0)


def sum_tokens(rows: List[Dict[str, Any]], path: str) -> Optional[int]:
    """Tokens for one path across the questions, or nothing when no call reported any."""
    total = 0
    seen = False
    for row in rows:
        count = token_total(row[path])
        if count is None:
            continue
        seen = True
        total = total + count
    if not seen:
        return None
    return total


def sum_seconds(rows: List[Dict[str, Any]], path: str) -> float:
    """Wall-clock seconds for one path across the questions."""
    total = 0.0
    for row in rows:
        total = total + float(row[path]["seconds"] or 0.0)
    return round(total, 3)


def mean_hops(rows: List[Dict[str, Any]]) -> Optional[float]:
    """The average hops the graph path walked, over the questions it could answer."""
    values = []
    for row in rows:
        hops = row["graph"].get("hops_used")
        if hops is None:
            continue
        values.append(hops)
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def count_status(rows: List[Dict[str, Any]], path: str, status: str) -> int:
    """How many questions one path finished in a given status."""
    count = 0
    for row in rows:
        if row[path]["status"] == status:
            count = count + 1
    return count


def model_order(row: Dict[str, Any]) -> str:
    """Sort key: model name, so the temperature table is stable between runs."""
    return row["model"]


def temperature_findings(rows: List[Dict[str, Any]], sent: Any) -> Dict[str, Any]:
    """What each model did with the temperature it was sent, counted per call."""
    models: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        for path in ("graph", "vector"):
            result = row[path]
            name = (str(result.get("provider") or "unknown") + " "
                    + str(result.get("model") or "")).strip()
            entry = models.setdefault(name, {"model": name, "calls": 0, "accepted": 0,
                                             "rejected": 0, "not_confirmed": 0,
                                             "temperature": result.get("temperature")})
            entry["calls"] = entry["calls"] + 1
            status = str(result.get("temperature_status") or "")
            if status.startswith("rejected"):
                entry["rejected"] = entry["rejected"] + 1
            elif status.startswith("accepted"):
                entry["accepted"] = entry["accepted"] + 1
            else:
                entry["not_confirmed"] = entry["not_confirmed"] + 1
    ordered = sorted(models.values(), key=model_order)
    return {"sent": sent, "by_model": ordered, "honoured": honoured_line(ordered, sent)}


def honoured_line(rows: List[Dict[str, Any]], sent: Any) -> str:
    """One line naming which models accepted the temperature, and what acceptance proves."""
    if not rows:
        return "no answer call was made, so nothing is claimed about the temperature"
    parts = []
    for row in rows:
        if row["rejected"]:
            parts.append(row["model"] + " rejected it on " + str(row["rejected"]) + " call(s)")
        elif row["accepted"]:
            parts.append(row["model"] + " accepted it on " + str(row["accepted"]) + " call(s)")
        else:
            parts.append(row["model"] + " never confirmed it")
    return ("temperature " + str(sent) + " was sent on both paths: " + "; ".join(parts)
            + ". Accepted means the provider returned an answer with that value in the request; "
              "no provider here reports the temperature it actually applied")


def build_report(rows: List[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    """The per-question rows plus the totals a reader asks for first."""
    scored = []
    for row in rows:
        if row["scored"]:
            scored.append(row)
    totals = {
        "questions": len(rows),
        "scored": len(scored),
        "placeholders": len(rows) - len(scored),
        "graph_correct": count_winner(scored, "graph") + count_winner(scored, "both"),
        "vector_correct": count_winner(scored, "vector") + count_winner(scored, "both"),
        "both_correct": count_winner(scored, "both"),
        "graph_only": count_winner(scored, "graph"),
        "vector_only": count_winner(scored, "vector"),
        "neither": count_winner(scored, "neither"),
        "graph_unavailable": count_status(rows, "graph", "no graph"),
        "graph_no_evidence": count_status(rows, "graph", "no evidence"),
        "vector_no_evidence": count_status(rows, "vector", "no evidence"),
        "errors": count_status(rows, "graph", "error") + count_status(rows, "vector", "error"),
        "mean_hops_used": mean_hops(rows),
        "graph_tokens": sum_tokens(rows, "graph"),
        "vector_tokens": sum_tokens(rows, "vector"),
        "graph_seconds": sum_seconds(rows, "graph"),
        "vector_seconds": sum_seconds(rows, "vector"),
    }
    return {"stage": "10_compare", "built_at": datetime.now(timezone.utc).isoformat(),
            "rule": RULE, "settings": settings, "totals": totals, "questions": rows,
            "temperature": temperature_findings(rows, settings["temperature"]),
            "not_proven": not_proven_notes(totals)}


def count_winner(rows: List[Dict[str, Any]], label: str) -> int:
    """How many scored questions have this winner."""
    count = 0
    for row in rows:
        if row["winner"] == label:
            count = count + 1
    return count


def not_proven_notes(totals: Dict[str, Any]) -> List[str]:
    """What a result here cannot show, written down so the table is not over-read."""
    notes = ["a win on a handful of questions shows the retrieval wiring works on those questions; "
             "it does not show the graph is better in general, because the question set is small, "
             "chosen by hand and scored on one expected answer each",
             "a graph evidence line is one cited sentence and a vector evidence line is one whole "
             "chunk, so the two paths are given the same number of lines, not the same amount of text"]
    if totals["placeholders"]:
        notes.append(str(totals["placeholders"]) + " question(s) still hold a REPLACE placeholder, "
                     "so they are not scored and no total should be read as final")
    if totals["graph_unavailable"]:
        notes.append(str(totals["graph_unavailable"]) + " question(s) ran with no graph file, so the "
                     "graph path could not answer at all")
    return notes


def path_cell(result: Dict[str, Any]) -> str:
    """One table cell: the outcome of one path on one question."""
    if result["status"] == "no graph":
        return "no graph"
    if result["status"] == "no evidence":
        return "no evidence"
    if result["status"] == "error":
        return "error"
    if result["correct"]:
        return "correct"
    if result["answer_match"]:
        return "wrong citation"
    return "wrong"


def number_cell(value: Optional[int]) -> str:
    """A count or a dash, never a zero that means nothing was reported."""
    if value is None:
        return "-"
    return str(value)


def markdown_report(report: Dict[str, Any], show: int) -> str:
    """The table to paste into the README, plus the rule and the caveats."""
    settings = report["settings"]
    lines = ["# GraphIntel: graph retrieval versus vector retrieval", ""]
    lines.append("Built " + report["built_at"] + ".")
    lines.append("")
    lines.append("Answer model: " + settings["model_label"] + ". Temperature: "
                 + str(settings["temperature"]) + " on both paths. Evidence lines per path: "
                 + str(settings["k"]) + ". Embedder: " + settings["embedder"]
                 + " (" + str(settings["vectors"]) + " vectors over "
                 + str(settings["chunks"]) + " chunks).")
    lines.append("")
    lines.append(report["temperature"]["honoured"] + ".")
    lines.append("")
    lines.append("Rule: " + report["rule"] + ".")
    lines.append("")
    lines.append("| question | graph | vector | winner | hops asked / used | tokens g / v "
                 "| seconds g / v |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in report["questions"][:show]:
        asked = row["declared_hops"] if row["declared_hops"] is not None else "-"
        used = row["graph"].get("hops_used")
        hops = str(asked) + " / " + ("-" if used is None else str(used))
        tokens = number_cell(token_total(row["graph"])) + " / " + number_cell(token_total(row["vector"]))
        seconds = str(row["graph"]["seconds"]) + " / " + str(row["vector"]["seconds"])
        lines.append("| " + row["id"] + " | " + path_cell(row["graph"]) + " | "
                     + path_cell(row["vector"]) + " | " + row["winner"] + " | " + hops + " | "
                     + tokens + " | " + seconds + " |")
    totals = report["totals"]
    lines.append("")
    lines.append("| total | value |")
    lines.append("| --- | --- |")
    lines.append("| questions | " + str(totals["questions"]) + " |")
    lines.append("| scored | " + str(totals["scored"]) + " |")
    lines.append("| placeholders not scored | " + str(totals["placeholders"]) + " |")
    lines.append("| graph correct | " + str(totals["graph_correct"]) + " |")
    lines.append("| vector correct | " + str(totals["vector_correct"]) + " |")
    lines.append("| both correct | " + str(totals["both_correct"]) + " |")
    lines.append("| graph only | " + str(totals["graph_only"]) + " |")
    lines.append("| vector only | " + str(totals["vector_only"]) + " |")
    lines.append("| neither | " + str(totals["neither"]) + " |")
    lines.append("| mean hops used | " + str(totals["mean_hops_used"]) + " |")
    lines.append("| graph tokens | " + number_cell(totals["graph_tokens"]) + " |")
    lines.append("| vector tokens | " + number_cell(totals["vector_tokens"]) + " |")
    lines.append("| graph seconds | " + str(totals["graph_seconds"]) + " |")
    lines.append("| vector seconds | " + str(totals["vector_seconds"]) + " |")
    lines.append("")
    lines.append("Not proven by this table:")
    for note in report["not_proven"]:
        lines.append("- " + note)
    return "\n".join(lines) + "\n"


def print_report(report: Dict[str, Any], show: int) -> None:
    """The per-question outcome, then the totals."""
    support.show_step("10", "graph versus vector")
    for row in report["questions"][:show]:
        print("  " + row["id"].ljust(6) + path_cell(row["graph"]).ljust(14)
              + path_cell(row["vector"]).ljust(14) + row["winner"])
    support.show_row("temperature sent", str(report["settings"]["temperature"])
                     + " on both paths")
    print("  " + report["temperature"]["honoured"])
    totals = report["totals"]
    support.show_row("questions", totals["questions"])
    support.show_row("scored", totals["scored"])
    support.show_row("placeholders not scored", totals["placeholders"])
    support.show_row("graph correct", totals["graph_correct"])
    support.show_row("vector correct", totals["vector_correct"])
    support.show_row("graph only", totals["graph_only"])
    support.show_row("vector only", totals["vector_only"])
    support.show_row("neither", totals["neither"])
    support.show_row("graph unavailable", totals["graph_unavailable"])
    support.show_row("mean hops used", totals["mean_hops_used"])
    support.show_row("graph tokens / seconds", str(number_cell(totals["graph_tokens"])) + " / "
                     + str(totals["graph_seconds"]))
    support.show_row("vector tokens / seconds", str(number_cell(totals["vector_tokens"])) + " / "
                     + str(totals["vector_seconds"]))
    support.show_row("report", support.repo_path(REPORT_MARKDOWN))
    support.show_row("numbers", support.repo_path(REPORT_JSON))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    ask = load_ask_stage()
    support.require_file(ask.CHUNKS_PATH, "python pipeline/03_filter_boilerplate.py")
    config = ask.load_ask_config()
    k = args.k if args.k > 0 else config["k"]
    chunks = support.read_jsonl(ask.CHUNKS_PATH)
    records = support.read_jsonl(ask.RECORDS_PATH)
    has_graph = ask.NODES_PATH.exists() and ask.EDGES_PATH.exists()
    nodes = support.read_json(ask.NODES_PATH) if has_graph else []
    edges = support.read_json(ask.EDGES_PATH) if has_graph else []
    embedder, embedder_name = embed.resolve_embedder(args.embedder, config)
    vector_store = embed.chunk_vectors(chunks, embedder, embedder_name,
                                      ask.VECTORS_PATH, ask.VECTORS_META_PATH)
    model = ask.answer_model()
    answerer = ask.provider_answerer(model["provider"], model["model"],
                                     config["max_output_tokens"], config["temperature"])
    settings = {"provider": model["provider"], "model": model["model"],
                "model_label": model["provider"] + " " + model["model"], "k": k,
                "embedder": embedder_name, "vectors": vector_store["meta"]["count"],
                "chunks": len(chunks), "nodes": len(nodes), "edges": len(edges),
                "graph": "built" if has_graph else "no graph file",
                "temperature": config["temperature"],
                "temperature_source": "pipeline/ask.json, sent explicitly on both paths"}
    context = {"nodes": nodes, "edges": edges, "records": ask.records_by_chunk(records),
               "has_graph": has_graph, "chunks": chunks, "vectors": vector_store["vectors"],
               "embedder": embedder, "embedder_name": embedder_name, "settings": settings}
    rows = []
    for row in ask.questions_from_file(Path(args.questions)):
        rows.append(compare_one(row, context, k, answerer, ask))
    report = build_report(rows, settings)
    support.write_json(REPORT_JSON, report)
    REPORT_MARKDOWN.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MARKDOWN.write_text(markdown_report(report, args.show), encoding="utf-8")
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
