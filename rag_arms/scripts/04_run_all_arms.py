"""Run every arm in config.yaml, one after another, and print the table.

Run from the repository root:
    python rag_arms/scripts/04_run_all_arms.py

Nine arms at 92 questions is about 740 answer calls. If the daily quota is 500, run
the arms on separate days: rows resume by question id, so nothing is paid for twice.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_arms.config import Settings, load_config
from rag_arms.evaluation.report import print_table, summarise_arm
from rag_arms.evaluation.run import SUMMARY_FILE, read_questions, run_arm, write_summary
from rag_arms.evaluation.score import ArmSummary
from rag_arms.retrieval.arms import build_arm, list_arms, load_resources


def run_each_arm(arm_names: List[str], settings: Settings) -> List[ArmSummary]:
    """One arm at a time, each with its own rows file and summary."""
    questions = read_questions(settings.questions_path)
    resources = load_resources(settings)
    summaries: List[ArmSummary] = []
    for arm_name in arm_names:
        print(f"  running               {arm_name}")
        retriever = build_arm(arm_name, settings, resources)
        rows = run_arm(arm_name, questions, retriever, resources, settings.run_dir)
        summary_path = Path(settings.run_dir) / arm_name / SUMMARY_FILE
        write_summary(arm_name, rows, settings, summary_path)
        summaries.append(summarise_arm(arm_name, rows, settings.answer_model, settings.prices))
    return summaries


def main() -> int:
    """Run every configured arm and print the table."""
    settings = load_config()
    arm_names = list_arms(settings)
    print(f"rag_arms run all: {len(arm_names)} arms")
    summaries = run_each_arm(arm_names, settings)
    print_table(summaries)
    print(f"arms done: {len(summaries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
