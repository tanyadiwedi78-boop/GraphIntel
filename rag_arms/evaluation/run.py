"""The harness: questions in, rows out, resumable.

One rows.jsonl per arm, one line per question, appended the moment that question
finishes. A quota wall at question 60 costs 60 questions, not the whole arm.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from rag_arms.answering.answer import answer_from_table_rows, answer_question, refusal_answer
from rag_arms.config import Settings
from rag_arms.corpus.index import file_fingerprint
from rag_arms.evaluation.report import summarise_arm
from rag_arms.evaluation.score import ScoreRow, score_row
from rag_arms.retrieval.arms import Resources, Retriever

ROWS_FILE = "rows.jsonl"
SUMMARY_FILE = "summary.json"
REQUIRED_FIELDS = ["id", "question", "stratum", "in_scope", "gold_chunk_ids"]
STRATA = ["single_hop", "two_hop", "three_hop", "aggregation", "out_of_scope"]


def read_questions(path: Path) -> List[Dict[str, Any]]:
    """Read the question set read-only and check every row before a run starts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Question file not found: {path}. Put the question set there, or point 'paths.questions' at it in rag_arms/config.yaml."
        )

    questions: List[Dict[str, Any]] = []
    seen: Dict[str, bool] = {}
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number}: not valid JSON ({error})") from error

            for field in REQUIRED_FIELDS:
                if field not in row:
                    raise ValueError(f"{path} line {number}: missing field '{field}'")

            question_id = str(row.get("id") or "").strip()
            if not question_id:
                raise ValueError(f"{path} line {number}: field 'id' is empty")
            if question_id in seen:
                raise ValueError(f"{path} line {number}: duplicate id '{question_id}'")
            seen[question_id] = True

            text = str(row.get("question") or "").strip()
            if not text:
                raise ValueError(f"{path} line {number}: field 'question' is empty for id '{question_id}'")

            stratum = str(row.get("stratum") or "").strip()
            if stratum not in STRATA:
                raise ValueError(f"{path} line {number}: stratum '{stratum}' is not one of {', '.join(STRATA)}")

            in_scope = row.get("in_scope")
            if not isinstance(in_scope, bool):
                raise ValueError(f"{path} line {number}: field 'in_scope' should be true or false")

            gold = row.get("gold_chunk_ids")
            if in_scope and not gold:
                raise ValueError(
                    f"{path} line {number}: in-scope question '{question_id}' has no gold_chunk_ids"
                )
            if not in_scope and gold:
                raise ValueError(
                    f"{path} line {number}: out-of-scope question '{question_id}' should have null gold_chunk_ids"
                )

            questions.append(row)

    if not questions:
        raise ValueError(f"{path}: no questions found")
    return questions


def row_from_dict(row: Dict[str, Any]) -> ScoreRow:
    """A ScoreRow read back from rows.jsonl."""
    return ScoreRow(
        question_id=str(row.get("question_id", "")),
        arm=str(row.get("arm", "")),
        stratum=str(row.get("stratum", "")),
        retrieved_gold=bool(row.get("retrieved_gold", False)),
        grounded=bool(row.get("grounded", False)),
        accepted=bool(row.get("accepted", False)),
        refused=bool(row.get("refused", False)),
        refusal_expected=bool(row.get("refusal_expected", False)),
        refusal_correct=bool(row.get("refusal_correct", False)),
        retrieval_ms=float(row.get("retrieval_ms", 0.0)),
        answer_ms=float(row.get("answer_ms", 0.0)),
        tokens_in=int(row.get("tokens_in", 0)),
        tokens_out=int(row.get("tokens_out", 0)),
        rewrite_tokens=int(row.get("rewrite_tokens", 0)),
        cost_usd=row.get("cost_usd"),
        error=str(row.get("error", "")),
    )


def read_rows(rows_path: Path) -> List[ScoreRow]:
    """Every row already written for an arm."""
    rows_path = Path(rows_path)
    if not rows_path.exists():
        return []
    rows: List[ScoreRow] = []
    with rows_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(row_from_dict(json.loads(line)))
    return rows


def load_done_ids(rows_path: Path) -> set:
    """The question ids already answered in this arm, so a resumed run skips them."""
    done: set = set()
    for row in read_rows(rows_path):
        done.add(row.question_id)
    return done


def append_row(rows_path: Path, row: ScoreRow) -> None:
    """One line, written and flushed the moment the question finishes."""
    rows_path = Path(rows_path)
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(row)) + "\n")
        handle.flush()


def run_arm(
    arm_name: str,
    questions: Sequence[Dict[str, Any]],
    retriever: Retriever,
    resources: Resources,
    run_dir: Path,
) -> List[ScoreRow]:
    """Time retrieval, answer, score and append, one question at a time."""
    arm_dir = Path(run_dir) / arm_name
    rows_path = arm_dir / ROWS_FILE
    done = load_done_ids(rows_path)
    rows = read_rows(rows_path)

    if retriever.uses_model and resources.client is None:
        raise ValueError(
            f"The arm '{arm_name}' answers with a model and {resources.settings.api_key_env} is not set."
        )

    for question in questions:
        question_id = str(question.get("id") or "")
        if question_id in done:
            continue
        question_text = str(question.get("question") or "")

        started = time.perf_counter()
        try:
            chunks = retriever.retrieve(question_text)
            retrieval_ms = (time.perf_counter() - started) * 1000.0

            if retriever.uses_model:
                answer = answer_question(question_text, chunks, resources.client, resources.answer_prompt)
            else:
                answer = answer_from_table_rows(question_text, chunks)
        except Exception as error:
            retrieval_ms = (time.perf_counter() - started) * 1000.0
            chunks = []
            answer = refusal_answer(f"{type(error).__name__}: {error}", 0.0)

        rewrite_tokens = int(getattr(retriever, "last_rewrite_tokens", 0))
        row = score_row(question, chunks, answer, retrieval_ms, arm=arm_name, rewrite_tokens=rewrite_tokens)
        append_row(rows_path, row)
        rows.append(row)

    return rows


def write_summary(arm_name: str, rows: Sequence[ScoreRow], settings: Settings, path: Path) -> Dict[str, Any]:
    """The arm's table row plus both input fingerprints, so two runs are comparable."""
    summary = summarise_arm(arm_name, rows, settings.answer_model, settings.prices)
    corpus = {}
    questions = {}
    try:
        corpus = file_fingerprint(settings.corpus_path)
    except FileNotFoundError:
        corpus = {"path": str(settings.corpus_path), "error": "missing"}
    try:
        questions = file_fingerprint(settings.questions_path)
    except FileNotFoundError:
        questions = {"path": str(settings.questions_path), "error": "missing"}

    payload: Dict[str, Any] = {
        "arm": arm_name,
        "answer_model": settings.answer_model,
        "embedding_model": settings.embedding_model,
        "summary": asdict(summary),
        "corpus": corpus,
        "questions": questions,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
