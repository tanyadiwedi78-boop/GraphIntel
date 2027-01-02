"""Rows in, one table out. Writes the report file and prints the table.

Run from the repository root:
    python rag_arms/scripts/05_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_arms.config import Settings, load_config
from rag_arms.evaluation import report
from rag_arms.evaluation.run import read_rows
from rag_arms.evaluation.score import ArmSummary, ScoreRow

REPORT_MARKDOWN = "report.md"
REPORT_JSON = "report.json"


def load_rows(run_dir: Path) -> Dict[str, List[ScoreRow]]:
    """Every arm's rows, from the rows.jsonl files under the run directory."""
    run_dir = Path(run_dir)
    rows_by_arm: Dict[str, List[ScoreRow]] = {}
    if not run_dir.exists():
        return rows_by_arm
    for arm_dir in sorted(run_dir.iterdir()):
        if not arm_dir.is_dir():
            continue
        rows_path = arm_dir / "rows.jsonl"
        if not rows_path.exists():
            continue
        rows_by_arm[arm_dir.name] = read_rows(rows_path)
    return rows_by_arm


def write_report(rows_by_arm: Dict[str, List[ScoreRow]], settings: Settings) -> List[ArmSummary]:
    """Summarise every arm, write both report files, and return the table rows."""
    summaries: List[ArmSummary] = []
    for arm_name in rows_by_arm:
        summaries.append(summarise_arm(arm_name, rows_by_arm[arm_name], settings.answer_model, settings.prices))

    markdown_path = Path(settings.run_dir) / REPORT_MARKDOWN
    json_path = Path(settings.run_dir) / REPORT_JSON
    stratum_table = report.build_stratum_table(rows_by_arm)
    report.write_report(summaries, markdown_path, json_path, stratum_table)
    return summaries


def main() -> int:
    """Read every arm's rows, write the report, print the table."""
    settings = load_config()
    rows_by_arm = load_rows(settings.run_dir)
    if not rows_by_arm:
        print(f"no rows under {settings.run_dir}; run scripts/03_run_arm.py first")
        return 1
    summaries = write_report(rows_by_arm, settings)
    report.print_table(summaries)
    winner = report.winning_arm(summaries)
    print(f"  winner                {winner}")
    print(f"  report                {Path(settings.run_dir) / REPORT_MARKDOWN}")
    print(f"arms reported: {len(summaries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
