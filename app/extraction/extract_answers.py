"""The answer side of step 02: reading a model answer, counting what went wrong, pacing.

Kept apart from 02_extract.py so neither file grows past what one sitting can read.
Nothing here decides what the model is asked; the prompt and schema live in
app/extraction/pipeline.py and 02_extract.py. This module only looks at what came back:
whether it parses, whether each entity's mention_text is really in the chunk, which
model actually served the answer, what it cost in tokens, and which of the twelve edge
cases the run just met.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from app.extraction.contracts import squash_spaces
from app.extraction.pacer import Pacer
from app.extraction.providers import CallFailure

MENTION_FIELD = "mention_text"
CHARS_PER_TOKEN = 4
MAX_REASON_CHARS = 90
MAX_SLOWDOWN = 8.0

EDGE_CASES = ("schema_failure", "malformed_json", "empty_but_valid", "model_rejected",
              "daily_cap", "partial_batch", "duplicate_result", "unknown_chunk_id",
              "provider_down", "cache_hit", "resumed_run", "rate_limit_failed")


def parse_payload(raw_text: Any) -> Optional[dict]:
    """A model answer as a dictionary, or None when it is not a JSON object."""
    if not isinstance(raw_text, str):
        return None
    try:
        payload = json.loads(raw_text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def strip_mentions(payload: dict) -> dict:
    """The payload without mention_text, which is what the shared strict contract accepts."""
    cleaned = dict(payload)
    entities = []
    for entity in payload.get("entities") or []:
        if not isinstance(entity, dict):
            entities.append(entity)
            continue
        trimmed = dict(entity)
        trimmed.pop(MENTION_FIELD, None)
        entities.append(trimmed)
    cleaned["entities"] = entities
    return cleaned


def mention_problems(payload: Optional[dict], chunk_text: str) -> List[str]:
    """Every entity whose mention_text is missing or is not in the chunk, as reasons."""
    if payload is None:
        return []
    source = squash_spaces(chunk_text).casefold()
    problems = []
    entities = payload.get("entities") or []
    for position, entity in enumerate(entities):
        if not isinstance(entity, dict):
            problems.append("entity " + str(position) + " is not an object")
            continue
        mention = entity.get(MENTION_FIELD)
        if not isinstance(mention, str) or not mention.strip():
            problems.append("entity " + str(position) + " has no mention_text")
            continue
        if squash_spaces(mention).casefold() not in source:
            problems.append("entity " + str(position) + " mention_text is not in the chunk")
    return problems


def mention_texts(payload: Optional[dict]) -> List[str]:
    """The exact mentions the model returned, kept with the record as evidence."""
    if payload is None:
        return []
    found = []
    for entity in payload.get("entities") or []:
        if isinstance(entity, dict) and isinstance(entity.get(MENTION_FIELD), str):
            found.append(entity[MENTION_FIELD])
    return found


def served_model_of(result: Dict[str, Any], requested: str) -> str:
    """The model the provider says answered, or the one asked for when it does not say."""
    envelope = result.get("raw_envelope")
    if not isinstance(envelope, str):
        return requested
    try:
        data = json.loads(envelope)
    except ValueError:
        return requested
    if not isinstance(data, dict):
        return requested
    for key in ("model", "modelVersion", "model_version"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return requested


def token_counts(usage: Any) -> Dict[str, Optional[int]]:
    """Input and output tokens from either provider shape, never a made-up zero."""
    if not isinstance(usage, dict):
        return {"input": None, "output": None}
    prompt = usage.get("promptTokenCount")
    if prompt is None:
        prompt = usage.get("prompt_tokens")
    output = usage.get("candidatesTokenCount")
    if output is None:
        output = usage.get("completion_tokens")
    return {"input": prompt if isinstance(prompt, int) else None,
            "output": output if isinstance(output, int) else None}


def classify_error(error: CallFailure) -> str:
    """One word for what went wrong, because a 429, a 400 and a transport failure differ."""
    status = error.status
    if status == 429:
        return "rate_limit"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "bad_model"
    if status is not None and 400 <= status < 500:
        return "bad_request"
    if status is not None and status >= 500:
        return "server"
    if "transport" in str(error.kind):
        return "transport"
    return "other"


def reason_of(problem: str) -> str:
    """A schema problem shortened to one readable reason."""
    text = " ".join(str(problem).split())
    if len(text) <= MAX_REASON_CHARS:
        return text
    return text[:MAX_REASON_CHARS] + "..."


def new_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The mutable state of one provider's run: counters, pacer, slowdown and status."""
    counters = {"chunks": 0, "attempted": 0, "cached": 0, "reused": 0, "valid": 0,
                "schema_errors": 0, "mention_errors": 0, "empty": 0, "retried": 0,
                "failed": 0, "refusals": 0, "waited_seconds": 0.0,
                "input_tokens": 0, "output_tokens": 0, "wall_seconds": 0.0,
                "batches": 0, "batch_chunks": 0, "by_reason": {}, "by_kind": {},
                "by_mode": {"single": {"attempted": 0, "valid": 0, "schema_errors": 0,
                                       "input_tokens": 0, "output_tokens": 0},
                            "batch": {"attempted": 0, "valid": 0, "schema_errors": 0,
                                      "input_tokens": 0, "output_tokens": 0}}}
    return {"spec": spec, "counters": counters, "edge": empty_edges(),
            "pacer": Pacer(max(0.1, spec["rpm"]), spec["tpm"]), "slowdown": 1.0,
            "disabled": False, "status": "ran", "records": [], "requests": 0}


def empty_edges() -> Dict[str, int]:
    """One zero for every defined edge case."""
    edges: Dict[str, int] = {}
    for name in EDGE_CASES:
        edges[name] = 0
    return edges


def count_reason(run: Dict[str, Any], reason: str) -> None:
    """One more occurrence of one schema reason."""
    reasons = run["counters"]["by_reason"]
    reasons[reason] = reasons.get(reason, 0) + 1


def count_kind(run: Dict[str, Any], kind: str) -> None:
    """One more failed call of one kind."""
    kinds = run["counters"]["by_kind"]
    kinds[kind] = kinds.get(kind, 0) + 1


def slow_down(run: Dict[str, Any]) -> None:
    """Backpressure: a provider that refuses gets a longer gap before the next request."""
    spec = run["spec"]
    run["slowdown"] = min(MAX_SLOWDOWN, run["slowdown"] * 2)
    run["pacer"] = Pacer(max(0.1, spec["rpm"] / run["slowdown"]), spec["tpm"])


def daily_cap_reached(run: Dict[str, Any]) -> bool:
    """True when this provider has used its configured daily request allowance."""
    cap = run["spec"].get("daily_request_cap")
    if not isinstance(cap, int) or cap <= 0:
        return False
    return run["requests"] >= cap


def reserved_tokens(text: str) -> int:
    """An estimate of the request size, which is what the pacer's token window needs."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


