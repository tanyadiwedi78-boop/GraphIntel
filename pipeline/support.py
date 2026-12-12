"""Small shared helpers for the numbered pipeline stages.

Every stage reads and writes under data/clean_pipeline and reports/clean_pipeline,
so this pipeline never reads an older run's folders, cache or labels.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "clean_pipeline"
REPORTS_DIR = REPO_ROOT / "reports" / "clean_pipeline"
CORPUS_CONFIG = REPO_ROOT / "pipeline" / "corpus.json"


def read_json(path: Path) -> Any:
    """Read one JSON file; a missing file is the caller's problem, never a silent empty value."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write one JSON file, creating its folder, so a rerun overwrites only its own output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> List[dict]:
    """Read a JSON-lines file into a list of rows; a missing file reads as no rows."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write rows as JSON lines, one row per line, so a long run stays greppable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def show_step(number: str, title: str) -> None:
    """One heading line, so terminal output names the stage that produced it."""
    print("")
    print("Stage " + number + ": " + title)


def show_row(label: str, value: Any) -> None:
    """One aligned key and value line."""
    print("  " + label.ljust(36) + str(value))


def require_file(path: Path, command: str) -> None:
    """Stop with the command that produces the missing file instead of failing deeper down."""
    if Path(path).exists():
        return
    raise SystemExit("Missing " + str(path) + ".\nRun " + command + " first.")


def repo_path(path: Path) -> str:
    """A path as written in a report: relative to the repo root when it lives there."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)
