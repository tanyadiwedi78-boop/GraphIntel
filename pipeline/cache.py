"""The extraction cache key, and a local store for when Redis is not running.

The key names three things: the chunk text, the prompt version and the model
ids. Change any of them and the key changes, so an answer produced by an older
prompt or a different model can never be read back as if it were current.

Redis is the first choice. When it is unreachable, FileStore gives the runner
the same small set of methods and keeps every saved result in one JSON-lines
file, so a run finishes and a later run reuses its answers. Locks, counters and
the breaker live in memory in that mode: it is a one-process fallback, not a
shared queue.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from redis.exceptions import WatchError


def cache_key(text: str, prompt_version: str, model_ids: List[str]) -> str:
    """SHA-256 over the chunk text, the prompt version and the model ids, in that order."""
    digest = hashlib.sha256()
    digest.update(text.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(prompt_version.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(",".join(model_ids).encode("utf-8"))
    return digest.hexdigest()


def model_fingerprint(model_ids: List[str]) -> str:
    """A short stable tag for the provider chain, usable inside a Redis key prefix."""
    digest = hashlib.sha256(",".join(model_ids).encode("utf-8"))
    return digest.hexdigest()[:8]


def cache_prefix(base: str, prompt_version: str, model_ids: List[str]) -> str:
    """The Redis key prefix for this prompt and this provider chain.

    The tested runner builds its result key from the chunk text, the ontology
    version and this prefix, so naming the prompt version and the model chain
    here is what makes a prompt or model change land in a different cache.
    """
    return base + ":" + prompt_version + ":" + model_fingerprint(model_ids)


class LocalPipeline:
    """The few pipeline calls the cache uses, with the same compare-and-delete rule."""

    def __init__(self, store: "FileStore") -> None:
        self.store = store
        self.watched_key: Optional[str] = None
        self.watched_value: Any = None
        self.queued: List[str] = []

    async def __aenter__(self) -> "LocalPipeline":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> bool:
        return False

    async def watch(self, key: str) -> None:
        self.watched_key = key
        self.watched_value = await self.store.get(key)

    async def unwatch(self) -> None:
        self.watched_key = None
        self.watched_value = None

    def multi(self) -> None:
        self.queued = []

    def delete(self, key: str) -> None:
        self.queued.append(key)

    async def execute(self) -> None:
        if self.watched_key is not None:
            current = await self.store.get(self.watched_key)
            if current != self.watched_value:
                raise WatchError("the watched key changed")
        for key in self.queued:
            await self.store.delete(key)
        self.queued = []


class FileStore:
    """A small in-process store with the Redis methods the extraction runner uses.

    Saved results are appended to one file, so they survive the process. The
    rest (locks, counters, breaker state, the dead-letter queue) stays in memory.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.values: Dict[str, Any] = {}
        self.expiry: Dict[str, float] = {}
        self.hashes: Dict[str, Dict[str, str]] = {}
        self.lists: Dict[str, List[str]] = {}
        self.load()

    def load(self) -> None:
        """Read the saved results, keeping the newest value for each key."""
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.values[row["key"]] = row["value"]

    def append(self, key: str, value: str) -> None:
        """Keep one saved result on disk, so a later run reuses it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}) + "\n")

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Any:
        self.drop_if_expired(key)
        return self.values.get(key)

    async def set(self, key: str, value: Any, nx: bool = False,
                  ex: Optional[int] = None) -> bool:
        self.drop_if_expired(key)
        if nx and key in self.values:
            return False
        self.values[key] = value
        if ex is not None:
            self.expiry[key] = time.monotonic() + ex
        if isinstance(value, str) and ":result:" in key:
            self.append(key, value)
        return True

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)
        self.expiry.pop(key, None)

    async def incr(self, key: str) -> int:
        return await self.incrby(key, 1)

    async def incrby(self, key: str, amount: int) -> int:
        current = self.values.get(key)
        if not isinstance(current, int):
            current = int(current) if isinstance(current, str) else 0
        self.values[key] = current + amount
        return self.values[key]

    async def decrby(self, key: str, amount: int) -> int:
        return await self.incrby(key, -amount)

    async def hgetall(self, key: str) -> Dict[str, str]:
        return dict(self.hashes.get(key, {}))

    async def hset(self, key: str, mapping: Dict[str, Any] = None) -> None:
        fields = self.hashes.setdefault(key, {})
        for field in mapping or {}:
            fields[str(field)] = str(mapping[field])

    async def hincrby(self, key: str, field: str, amount: int) -> int:
        fields = self.hashes.setdefault(key, {})
        current = int(fields.get(str(field), 0))
        fields[str(field)] = str(current + amount)
        return current + amount

    async def rpush(self, key: str, value: str) -> int:
        entries = self.lists.setdefault(key, [])
        entries.append(value)
        return len(entries)

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def pipeline(self, transaction: bool = True) -> LocalPipeline:
        return LocalPipeline(self)

    async def aclose(self) -> None:
        return None

    def drop_if_expired(self, key: str) -> None:
        """A key past its expiry is gone, exactly as Redis would have removed it."""
        expires_at = self.expiry.get(key)
        if expires_at is None:
            return
        if time.monotonic() < expires_at:
            return
        self.values.pop(key, None)
        self.expiry.pop(key, None)
