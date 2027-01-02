"""Phase 1 step 3: run one arm by name and append its rows.

Run from the repository root:
    python rag_arms/scripts/03_run_arm.py --arm vector_top5

Rows are appended per question, so running the same arm again resumes where it stopped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_arms.config import Settings, load_config
from rag_arms.evaluation.report import percent
from rag_arms.evaluation.run import SUMMARY_FILE, read_questions, run_arm, write_summary
from rag_arms.evaluation.score import ArmSummary
from rag_arms.evaluation.report import summarise_arm
from rag_arms.retrieval.arms import ARM_NAMES, build_arm, load_resources


def run_one_arm(arm_name: str, settings: Settings) -> ArmSummary:
    """Load the resources once, run every question not yet done, and write the summary."""
    questions = read_questions(settings.questions_path)
    resources = load_resources(settings)
    retriever = build_arm(arm_name, settings, resources)
    print(f"  arm                   {retriever.describe()}")
    print(f"  questions             {len(questions)}")

    rows = run_arm(arm_name, questions, retriever, resources, settings.run_dir)
    summary_path = Path(settings.run_dir) / arm_name / SUMMARY_FILE
    write_summary(arm_name, rows, settings, summary_path)
    return summarise_arm(arm_name, rows, settings.answer_model, settings.prices)


def print_arm_row(summary: ArmSummary) -> None:
    """One row, the same columns the report uses."""
    print("")
    print(f"  arm                   {summary.arm}")
    print(f"  questions             {summary.questions}")
    print(f"  retrieved             {summary.retrieved} ({percent(summary.retrieved, summary.questions)})")
    print(f"  grounded              {summary.grounded} ({percent(summary.grounded, summary.questions)})")
    print(f"  accepted              {summary.accepted} ({percent(summary.accepted, summary.questions)})")
    print(f"  refusal correct       {summary.refusal_correct}/{summary.refusal_total}")
    print(f"  refused in scope      {summary.refused_in_scope}")
    print(f"  retrieval p50 / p95   {summary.retrieval_p50:.0f} ms / {summary.retrieval_p95:.0f} ms")
    print(f"  answer p50 / p95      {summary.answer_p50:.0f} ms / {summary.answer_p95:.0f} ms")
    print(f"  tokens in / out       {summary.tokens_in} / {summary.tokens_out}")
    print(f"  rewrite tokens        {summary.rewrite_tokens}")
    print(f"  errors                {summary.errors}")


def parse_args(argv: List[str]) -> argparse.Namespace:
    """The one flag: which arm."""
    parser = argparse.ArgumentParser(description="Run one rag_arms arm over the question set.")
    parser.add_argument("--arm", default="vector_top5", help="arm name: " + ", ".join(ARM_NAMES))
    return parser.parse_args(argv)


def main(argv: List[str] = None) -> int:
    """Run one arm and print its row."""
    args = parse_args(argv or sys.argv[1:])
    settings = load_config()
    print(f"rag_arms run: {args.arm}")
    print(f"  run dir               {settings.run_dir}")
    summary = run_one_arm(args.arm, settings)
    print_arm_row(summary)
    print("")
    print(f"arm done: {summary.accepted}/{summary.questions} accepted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
