"""The cache key and a local result store for the extraction phase.

The key names three things: the chunk text, the prompt version and the model id.
Change any of them and the key changes, so an answer produced by an older prompt
or a different model can never be read back as if it were current.

Why this file exists instead of importing pipeline/cache.py: the extraction phase
has to run on a checkout where the `pipeline` directory is not there, and
pipeline/cache.py pulls in Redis at import time. This store is the part the phase
actually uses, kept small: a JSON-lines file where every saved answer is appended,
and the newest value for a key wins when the file is read back. Do not reconnect
the two later.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import read_json_lines, say_unreadable


def cache_key(text: str, prompt_version: str, model_ids: List[str],
              schema_version: str = "") -> str:
    """SHA-256 over the chunk text, the prompt version, the model ids and the schema.

    The schema version is in the key because a changed vocabulary changes the allowed
    types without touching the prompt text, and an answer written under the old types
    must not be read back under the new ones.
    """
    digest = hashlib.sha256()
    digest.update(text.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(prompt_version.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(",".join(model_ids).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(schema_version.encode("utf-8"))
    return digest.hexdigest()


class FileStore:
    """Saved answers in one file, so a run finishes and a later run reuses its answers."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.values: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Read the saved answers, keeping the newest value for each key."""
        if not self.path.exists():
            return
        rows, bad = read_json_lines(self.path)
        say_unreadable(self.path, bad)
        for row in rows:
            key = row.get("key")
            if key:
                self.values[str(key)] = row.get("value")

    def append(self, key: str, value: str) -> None:
        """Keep one saved answer on disk, so a later run reuses it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}) + "\n")

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Optional[Any]:
        return self.values.get(key)

    async def set(self, key: str, value: Any, nx: bool = False,
                  ex: Optional[int] = None) -> bool:
        if nx and key in self.values:
            return False
        self.values[key] = value
        if isinstance(value, str) and ":result:" in key:
            self.append(key, value)
        return True

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)

    async def aclose(self) -> None:
        return None
