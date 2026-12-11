"""Chunk-level idempotency in Redis: a saved result is never recomputed.

The key binds chunk_id + ontology version + text hash. A cached result is
reused, so a stopped or crashed run resumes without re-sending a finished
chunk, and a held lock makes a second worker skip that chunk. This cannot
prove a request never reached a provider: retries and failover send the
same chunk again on purpose, and after an ambiguous timeout, a crash after
the provider answered but before the save, or a lock that expired mid-call,
a provider may have seen the same text more than once. On a free model a
duplicate costs request quota; on a priced one, fractions of a cent. The
config gates priced models behind allow_paid.
"""
from __future__ import annotations

import json
import uuid
from typing import Optional

from redis.exceptions import WatchError

from app.evaluation.extraction_benchmark import identity
from app.extraction.backend_config import DEFAULT_KEY_PREFIX

def chunk_text_hash(chunk: dict) -> str:
    return identity(chunk["text"])


def result_key(ontology_version: str, chunk: dict,
               prefix: str = DEFAULT_KEY_PREFIX) -> str:
    return (prefix + ":result:" + ontology_version + ":"
            + chunk["chunk_id"] + ":" + chunk_text_hash(chunk))


def lock_key(ontology_version: str, chunk: dict,
             prefix: str = DEFAULT_KEY_PREFIX) -> str:
    return (prefix + ":lock:" + ontology_version + ":"
            + chunk["chunk_id"] + ":" + chunk_text_hash(chunk))


async def read_result(store, key: str) -> Optional[dict]:
    raw = await store.get(key)
    if raw is None:
        return None
    return json.loads(raw)


async def claim(store, key: str, ttl_seconds: int) -> str:
    """Return the lock token when claimed, else an empty string."""
    token = uuid.uuid4().hex
    claimed = await store.set(key, token, nx=True, ex=ttl_seconds)
    if not claimed:
        return ""
    return token


async def store_result(store, key: str, record: dict, ttl_seconds: int) -> None:
    body = json.dumps(record, ensure_ascii=False, sort_keys=True)
    await store.set(key, body, ex=ttl_seconds)


async def release(store, key: str, token: str) -> None:
    """Release only our own lock; a token mismatch leaves the lock alone.

    WATCH + MULTI makes the compare-and-delete atomic, so a lock that
    expired and was reclaimed by another worker is never deleted here.
    """
    async with store.pipeline(transaction=True) as pipe:
        while True:
            try:
                await pipe.watch(key)
                if await pipe.get(key) != token:
                    await pipe.unwatch()
                    return
                pipe.multi()
                pipe.delete(key)
                await pipe.execute()
                return
            except WatchError:
                continue
