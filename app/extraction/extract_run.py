"""Running one provider's pass: the calls, the retries, the breaker and the writes.

02_extract.py decides what runs and in what order; this module does the work for one
provider pass. Every exit path a chunk can take is counted here, so a report can
say how many chunks were reused, refused, failed, skipped or answered with nothing.

The record written to disk is her structure exactly: a metadata block we filled
from the chunk record, then entities and relationships. The per-call facts
(provider, tokens, latency, cache key) go to trace.jsonl instead, joined by chunk id,
so the record itself never grows a field she did not ask for.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.extraction import company_names, result_cache
from app.extraction.extract_answers import (MAX_MINUTE_LIMITS, MAX_SERVER_ATTEMPTS,
                                            MAX_SERVER_STREAK,
                                            backoff_seconds, breaker_reason,
                                            classify_error, failure_info, limit_type,
                                            remember_failure, truncated_failure,
                                            truncated_response,
                                            count_kind, count_reason, daily_cap_reached,
                                            fiscal_year_of, judge_answer, new_run,
                                            remember_example, reserved_tokens, served_model_of,
                                            slow_down, token_counts)
from app.extraction.extract_client import Client, is_quota_message, rejects_strict_schema
from app.extraction.extract_prompts import (MAX_BACKOFF_SECONDS, PROMPT_VERSION, TEMPERATURE,
                                            user_message)
from app.extraction.pacer import Pacer
from app.extraction.providers import CallFailure

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "extraction_phase"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
PROBE_TEXT = ("Acme Corp depends on Widget Labs for supply. Widget Labs is a supplier to "
              "Acme Corp, and Acme Corp reports segment revenue in its annual filing.")


def records_target(mode: str, provider: str) -> Path:
    """Chain mode writes one corpus file; compare mode keeps one file per provider."""
    if mode == "chain":
        return RECORDS_PATH
    return RECORDS_DIR / (provider + ".jsonl")


def set_records_dir(records: Path, records_dir: Path) -> None:
    """Point this phase's records at one run's own folder, for a run that must not mix.

    A clean run writes into its own directory, so nothing it produces can land beside a
    record an older prompt version wrote. Nothing else in this module changes.
    """
    global RECORDS_PATH, RECORDS_DIR
    RECORDS_PATH = Path(records)
    RECORDS_DIR = Path(records_dir)


class Writer:
    """One lock around every append, so two workers can never interleave a line."""

    def __init__(self, trace_path: Path) -> None:
        self.lock = asyncio.Lock()
        self.trace_path = Path(trace_path)
        self.handles: Dict[str, Any] = {}
        self.recorded: Dict[str, set] = {}
        self.written = 0
        self.duplicates = 0
        self.by_form: Dict[str, Dict[str, int]] = {}
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def handle_for(self, path: Path) -> Any:
        """The open handle for one output file, opened on first use in append mode.

        The chunk ids already in that file are read once, here, so the duplicate
        guard costs a set lookup per write rather than a file scan.
        """
        key = str(path)
        handle = self.handles.get(key)
        if handle is not None:
            return handle
        path.parent.mkdir(parents=True, exist_ok=True)
        self.recorded[key] = recorded_ids(path)
        handle = path.open("a", encoding="utf-8")
        self.handles[key] = handle
        return handle

    async def write_record(self, path: Path, record: Dict[str, Any]) -> bool:
        """One extraction record on its own line, unless that chunk is already there.

        A resumed run must never append a second line for a chunk it recorded
        yesterday: the checkpoint stops the call, and this stops the append.
        """
        async with self.lock:
            handle = self.handle_for(Path(path))
            chunk_id = str((record.get("metadata") or {}).get("chunk_id") or "")
            known = self.recorded.get(str(path), set())
            if chunk_id and chunk_id in known:
                self.duplicates = self.duplicates + 1
                return False
            if chunk_id:
                known.add(chunk_id)
            self.recorded[str(path)] = known
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            self.written = self.written + 1
            self.count_form(record)
            return True

    def count_form(self, record: Dict[str, Any]) -> None:
        """One more record for its filing type, and the relationships it carries.

        This is what makes a pilot readable on its own: the report's whole-file yield
        averages every record ever written, including ones an older prompt produced.
        """
        meta = record.get("metadata") or {}
        form = str(meta.get("filing_type") or "unknown")
        bucket = self.by_form.setdefault(form, {"records": 0, "relationships": 0, "zero": 0})
        count = len(record.get("relationships") or [])
        bucket["records"] = bucket["records"] + 1
        bucket["relationships"] = bucket["relationships"] + count
        if count == 0:
            bucket["zero"] = bucket["zero"] + 1

    async def write_trace(self, row: Dict[str, Any]) -> None:
        """The per-call facts that do not belong inside the record."""
        async with self.lock:
            handle = self.handle_for(self.trace_path)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

    def close(self) -> None:
        """Close every open file once the run is over."""
        for handle in self.handles.values():
            handle.close()
        self.handles = {}


def record_for(prepared: Dict[str, Any], judged: Dict[str, Any],
               run_id: str = "") -> Dict[str, Any]:
    """Her structure exactly: metadata we filled, then entities and relationships.

    The metadata also carries the prompt version and the run id, both filled by code
    from facts known before the call, never by the model. Without them a record in a
    shared results file cannot be traced to the run and the prompt that produced it,
    which is exactly how the older records came to mix versions v4 to v15.
    """
    metadata = dict(prepared["metadata"])
    metadata["prompt_version"] = PROMPT_VERSION
    if run_id:
        metadata["run_id"] = run_id
    return {"metadata": metadata, "entities": judged["entities"],
            "relationships": judged["relationships"]}


def trace_row(spec: Dict[str, Any], prepared: Dict[str, Any], run_id: str, key: str,
              settings: Dict[str, Any], judged: Optional[Dict[str, Any]],
              result: Optional[Dict[str, Any]], latency: Optional[float],
              mode: str, limit: str = "", failure: Optional[Dict[str, Any]] = None,
              cap: int = 0, escalated: bool = False,
              server_retries: int = 0) -> Dict[str, Any]:
    """The call facts: provider, tokens, latency, cache key, and what the answer scored."""
    tokens = {"input": None, "output": None}
    served = spec["model"]
    if result is not None:
        tokens = token_counts(result.get("usage"))
        served = served_model_of(result, spec["model"])
    return {"chunk_id": prepared["chunk_id"], "provider": spec["provider"],
            "requested_model": spec["model"], "served_model": served,
            "input_tokens": tokens["input"], "output_tokens": tokens["output"],
            "latency_seconds": latency, "run_id": run_id, "cache_key": key,
            "prompt_version": settings["prompt_version"],
            "schema_version": settings["schema_version"], "mode": mode,
            "response_mode": result.get("mode") if result else settings.get("response_mode", ""),
            "accepted": bool(judged and judged["accepted"]),
            "empty": bool(judged and judged["empty"]),
            "reasons": list(judged["reasons"]) if judged else [],
            "limit_type": limit,
            "output_cap": cap,
            "truncated_escalated": bool(escalated),
            "server_retries": server_retries,
            "http_status": (failure or {}).get("status"),
            "finish_reason": ((failure or {}).get("finish_reason")
                              or str((result or {}).get("finish_reason") or "")),
            "body_excerpt": (failure or {}).get("body_excerpt", ""),
            "fiscal_year": fiscal_year_of(prepared["chunk"]),
            "extracted_at": datetime.now(timezone.utc).isoformat()}


def count_call_failure(run: Dict[str, Any], error: CallFailure) -> None:
    """One failed attempt, counted by what came back, and the server streak it feeds."""
    counters = run["counters"]
    status = error.status
    if status is not None and status >= 500:
        counters["calls_503"] = counters["calls_503"] + 1
        counters["server_streak"] = counters["server_streak"] + 1
        return
    if status == 429:
        counters["calls_429"] = counters["calls_429"] + 1
        return
    counters["calls_other_error"] = counters["calls_other_error"] + 1


def count_call_accepted(run: Dict[str, Any]) -> None:
    """One answered attempt: the server streak ends here, because the provider answered."""
    run["counters"]["calls_accepted"] = run["counters"]["calls_accepted"] + 1
    run["counters"]["server_streak"] = 0


def count_dropped_edges(run: Dict[str, Any], judged: Dict[str, Any]) -> None:
    """The edges this answer lost, by the reason each was dropped, and the records left bare.

    A dropped edge is not a failed call and not a rejected record: the chunk was answered,
    the entities are kept, and only the edges that broke a rule are gone. Counting them
    here is what keeps that visible instead of silent.
    """
    counters = run["counters"]
    counters["relationships_dropped"] = (counters["relationships_dropped"]
                                         + int(judged.get("relationships_dropped") or 0))
    for reason in (judged.get("dropped_by_reason") or {}):
        count = int((judged.get("dropped_by_reason") or {})[reason])
        counters["dropped_by_reason"][reason] = (counters["dropped_by_reason"].get(reason, 0)
                                                 + count)
    if judged.get("all_edges_dropped"):
        counters["all_edges_dropped"] = counters["all_edges_dropped"] + 1
    if int(judged.get("evidence_rejected") or 0):
        run["edge"]["evidence_not_located"] = (run["edge"]["evidence_not_located"]
                                               + int(judged.get("evidence_rejected") or 0))


def server_breaker_message(run: Dict[str, Any]) -> str:
    """Why the run stopped when the provider answered 5xx to everything."""
    return ("the provider refused every call: " + str(MAX_SERVER_STREAK)
            + " server errors in a row")


def trip_server_breaker(run: Dict[str, Any], prepared: Dict[str, Any]) -> bool:
    """Stop the provider when it has answered 5xx to every call in a row, and say so once."""
    if run["breaker"] or run["counters"]["server_streak"] < MAX_SERVER_STREAK:
        return False
    run["breaker"] = server_breaker_message(run)
    run["status"] = "stopped: " + run["breaker"]
    run["breaker_chunk"] = str(prepared.get("chunk_id") or "")
    run["breaker_requests"] = run["requests"]
    run["counters"]["breaker_opens"] = run["counters"]["breaker_opens"] + 1
    print("  " + str(run["spec"]["provider"]) + " stopped: " + run["breaker"]
          + "; " + str(run["requests"]) + " requests spent; the chunks not yet sent are skipped")
    return True


async def call_once(run: Dict[str, Any], client: Client, prepared: Dict[str, Any],
                    settings: Dict[str, Any]) -> Dict[str, Any]:
    """One request, with the schema-to-json_object fallback for a provider that refuses."""
    async with settings["global_sem"]:
        return await call_in_provider_slot(run, client, prepared, settings)


async def call_in_provider_slot(run: Dict[str, Any], client: Client,
                                prepared: Dict[str, Any],
                                settings: Dict[str, Any]) -> Dict[str, Any]:
    """One request, holding one of this provider's slots and one of the run's slots."""
    async with settings["provider_sem"]:
        if run["breaker"]:
            # The breaker is checked again here, after waiting, because every task
            # passes the first check before the first call has even returned.
            return {"result": None, "error": None, "stopped": True}
        if run["skipped"]:
            # Same reason as the breaker: a provider set aside for too many minute limits
            # must not be asked again by the tasks already queued behind this slot.
            return {"result": None, "error": None, "stopped": True}
        cap = int(getattr(client, "max_output_tokens", 0) or settings.get("output_cap") or 0)
        try:
            paused, cause = await settings["pacer"].acquire(
                reserved_tokens(prepared["text"], settings.get("system", ""), cap))
        except ValueError as error:
            # A request bigger than the whole window can never be paced into it, so the
            # provider stops with the reason rather than waiting for a window that will
            # never be big enough, and the next provider takes its chunks.
            run["breaker"] = str(error)
            run["status"] = "stopped: " + str(error)
            print("  " + str(run["spec"]["provider"]) + " stopped: " + str(error))
            return {"result": None, "error": None, "stopped": True}
        if paused and paused > 0:
            if cause == "tokens":
                run["counters"]["token_waits"] = run["counters"]["token_waits"] + 1
                run["counters"]["token_wait_seconds"] = (run["counters"]["token_wait_seconds"]
                                                         + float(paused))
            else:
                run["counters"]["rpm_waits"] = run["counters"]["rpm_waits"] + 1
                run["counters"]["rpm_wait_seconds"] = (run["counters"]["rpm_wait_seconds"]
                                                       + float(paused))
        run["requests"] = run["requests"] + 1
        try:
            # The transport blocks, so it runs in a worker thread: without this the
            # semaphores would only queue work the event loop then does one at a time.
            result = await asyncio.to_thread(client.call, settings["system"],
                                             settings["user_for"](prepared), settings["schema"])
            count_call_accepted(run)
            return {"result": result, "error": None}
        except CallFailure as error:
            count_call_failure(run, error)
            if settings.get("ladder") and client.mode == "schema" and rejects_strict_schema(error):
                client.use_json_object()
                run["counters"]["json_object_switches"] = \
                    run["counters"]["json_object_switches"] + 1
                run["edge"]["json_object_switch"] = run["edge"]["json_object_switch"] + 1
                try:
                    result = await asyncio.to_thread(client.call, settings["system"],
                                                     settings["user_for"](prepared),
                                                     settings["schema"])
                except CallFailure as second:
                    count_call_failure(run, second)
                    return {"result": None, "error": second}
                count_call_accepted(run)
                return {"result": result, "error": None}
            return {"result": None, "error": error}


async def record_probe_failure(run: Dict[str, Any], settings: Dict[str, Any],
                               error: CallFailure) -> None:
    """A failed probe goes on the trace with its body, and says so on the console.

    A probe that reports only "unusable_response" is what cost her an evening of guessing.
    """
    info = failure_info(error)
    run["counters"]["probe_failures"] = run["counters"]["probe_failures"] + 1
    row = {"chunk_id": "format-probe", "provider": run["spec"]["provider"],
           "requested_model": run["spec"]["model"], "served_model": run["spec"]["model"],
           "mode": "probe", "accepted": False, "reasons": [str(error.message or str(error))],
           "prompt_version": settings.get("prompt_version", ""),
           "http_status": info.get("status"), "finish_reason": info.get("finish_reason"),
           "body_excerpt": info.get("body_excerpt"),
           "extracted_at": datetime.now(timezone.utc).isoformat()}
    await settings["writer"].write_trace(row)
    print("  " + str(run["spec"]["provider"]) + ": format probe failed (http "
          + str(info.get("status"))
          + (", finish " + str(info.get("finish_reason")) if info.get("finish_reason") else "")
          + ", body: " + str(info.get("body_excerpt") or "(empty)") + ")")


async def probe_format(run: Dict[str, Any], client: Client,
                       settings: Dict[str, Any]) -> str:
    """One request before the run, so the answer format is decided once, not per chunk.

    Returns "schema" or "json_object" when the provider accepted that format, and
    "ladder" when the probe could not settle it: then this provider keeps the
    schema-first, json_object-on-refusal behaviour for its chunks.
    """
    user = "chunk_id: format-probe\n\n" + PROBE_TEXT
    run["requests"] = run["requests"] + 1
    run["counters"]["probe_requests"] = run["counters"]["probe_requests"] + 1
    try:
        await asyncio.to_thread(client.call, settings["system"], user, settings["schema"])
        run["probe"] = "schema"
        return "schema"
    except CallFailure as error:
        if not rejects_strict_schema(error):
            await record_probe_failure(run, settings, error)
            run["probe"] = "ladder (probe failed: " + str(error)[:80] + ")"
            return "ladder"
    client.use_json_object()
    run["requests"] = run["requests"] + 1
    run["counters"]["probe_requests"] = run["counters"]["probe_requests"] + 1
    try:
        await asyncio.to_thread(client.call, settings["system"], user, settings["schema"])
        run["probe"] = "json_object"
        return "json_object"
    except CallFailure as error:
        await record_probe_failure(run, settings, error)
        run["probe"] = "ladder (probe failed: " + str(error)[:80] + ")"
        return "ladder"


def truncation(outcome: Dict[str, Any]) -> bool:
    """True when this call stopped at the output cap, whether or not text came back."""
    if outcome.get("result") is not None:
        return truncated_response(outcome["result"])
    return truncated_failure(outcome.get("failure") or {})


def failure_of_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """What a truncated answer left behind, in the shape the failure log uses."""
    return {"kind": "truncated", "status": result.get("http_status"),
            "finish_reason": str(result.get("finish_reason") or ""),
            "body_excerpt": " ".join(str(result.get("raw_text") or "").split())[:300],
            "message": "the answer was cut off at the output cap"}


async def escalate_cap(run: Dict[str, Any], client: Client, prepared: Dict[str, Any],
                       settings: Dict[str, Any], outcome: Dict[str, Any],
                       cap_used: int) -> Tuple[Dict[str, Any], int, bool]:
    """One retry at double the cap, because an answer cut off at the cap is not a bad answer.

    The cap is restored afterwards, so the next chunk starts where this one did, and it
    never goes past the provider's own ceiling.
    """
    original = int(getattr(client, "max_output_tokens", 0) or 0)
    ceiling = int(settings.get("provider_ceiling") or 0)
    target = original * 2
    if ceiling > 0:
        target = min(target, ceiling)
    if original <= 0 or target <= original:
        return outcome, cap_used, False
    client.max_output_tokens = target
    run["counters"]["truncated_retried"] = run["counters"]["truncated_retried"] + 1
    try:
        retried = await call_with_retries(run, client, prepared, settings)
    finally:
        client.max_output_tokens = original
    return retried, target, True


def wait_seconds(error: CallFailure, attempt: int) -> float:
    """How long to wait before the next attempt: the provider's retry-after when it says."""
    wait = error.retry_after
    if isinstance(wait, (int, float)) and float(wait) > 0:
        return min(float(wait), MAX_BACKOFF_SECONDS)
    return backoff_seconds(attempt)


async def call_with_retries(run: Dict[str, Any], client: Client, prepared: Dict[str, Any],
                            settings: Dict[str, Any]) -> Dict[str, Any]:
    """Attempts with jittered backoff on a refusal, and a breaker on the reasons retries cannot fix."""
    attempts = settings["attempts"]
    last: Optional[CallFailure] = None
    retries = 0
    server_retries = 0
    for attempt in range(attempts):
        if run["breaker"]:
            return {"result": None, "kind": "breaker", "retries": retries,
                    "error": run["breaker"]}
        if run["skipped"]:
            return {"result": None, "kind": "throttled", "retries": retries,
                    "error": run["status"]}
        outcome = await call_once(run, client, prepared, settings)
        if outcome.get("stopped"):
            run["edge"]["breaker_trip"] = run["edge"]["breaker_trip"] + 1
            return {"result": None, "kind": "breaker", "retries": retries,
                    "error": run["breaker"]}
        if outcome["error"] is None:
            run["counters"]["minute_streak"] = 0
            run["last_limit"] = ""
            return {"result": outcome["result"], "kind": "", "retries": retries, "error": ""}
        last = outcome["error"]
        kind = classify_error(last)
        reason = breaker_reason(last)
        if reason:
            run["breaker"] = reason
            run["status"] = "stopped: " + reason
            return {"result": None, "kind": kind, "retries": retries, "error": str(last),
                    "failure": failure_info(last)}
        if kind == "rate_limit":
            # A 429 names which limit was hit. A daily one waits for UTC midnight and stops
            # this provider; a per-minute one clears in seconds and must not.
            limit = limit_type(last)
            run["last_limit"] = limit
            if limit == "per_day":
                run["counters"]["daily_limits"] = run["counters"]["daily_limits"] + 1
                run["breaker"] = "daily limit reached"
                run["status"] = "stopped: daily limit reached"
                return {"result": None, "kind": kind, "retries": retries, "error": str(last),
                        "failure": failure_info(last)}
            run["counters"]["minute_limits"] = run["counters"]["minute_limits"] + 1
            run["counters"]["minute_streak"] = run["counters"]["minute_streak"] + 1
            if run["counters"]["minute_streak"] > MAX_MINUTE_LIMITS:
                # A provider this saturated would stall the run, so it is set aside rather
                # than tripping the breaker: the next provider takes its chunks.
                if not run["skipped"]:
                    run["counters"]["throttle_skips"] = run["counters"]["throttle_skips"] + 1
                run["skipped"] = True
                run["status"] = ("skipped: " + str(MAX_MINUTE_LIMITS)
                                 + " per-minute limits in a row")
                return {"result": None, "kind": "throttled", "retries": retries,
                        "error": str(last), "failure": failure_info(last)}
            run["counters"]["refusals"] = run["counters"]["refusals"] + 1
            slow_down(run)
            settings["pacer"].rpm = max(0.1, settings["pacer"].rpm / 2.0)
            pause = wait_seconds(last, attempt)
            run["counters"]["waited_seconds"] = run["counters"]["waited_seconds"] + pause
            await asyncio.sleep(pause)
            retries = retries + 1
            run["counters"]["retried"] = run["counters"]["retried"] + 1
            continue
        if kind == "server":
            # A 503 is the provider under load, not a request that will never work. It gets
            # its own small budget of jittered retries and never trips the breaker; once the
            # budget is spent the chunk moves to the next provider.
            run["counters"]["server_errors"] = run["counters"]["server_errors"] + 1
            if trip_server_breaker(run, prepared):
                return {"result": None, "kind": "breaker", "retries": retries,
                        "error": run["breaker"]}
            while server_retries < MAX_SERVER_ATTEMPTS:
                server_retries = server_retries + 1
                run["counters"]["server_retries"] = run["counters"]["server_retries"] + 1
                # The wait grows with the server retry, not with the outer attempt, which
                # never moves inside this loop: about 1, 2 and 4 seconds.
                pause = backoff_seconds(server_retries - 1)
                run["counters"]["waited_seconds"] = run["counters"]["waited_seconds"] + pause
                print("  " + str(run["spec"]["provider"]) + ": http " + str(last.status)
                      + " from the provider, retrying in " + str(round(pause, 1))
                      + "s (retry " + str(server_retries) + " of "
                      + str(MAX_SERVER_ATTEMPTS) + ")")
                await asyncio.sleep(pause)
                retries = retries + 1
                run["counters"]["retried"] = run["counters"]["retried"] + 1
                outcome = await call_once(run, client, prepared, settings)
                if outcome.get("stopped"):
                    run["edge"]["breaker_trip"] = run["edge"]["breaker_trip"] + 1
                    return {"result": None, "kind": "breaker", "retries": retries,
                            "error": run["breaker"]}
                if outcome["error"] is None:
                    run["counters"]["minute_streak"] = 0
                    run["last_limit"] = ""
                    return {"result": outcome["result"], "kind": "", "retries": retries,
                            "error": "", "server_retries": server_retries}
                last = outcome["error"]
                if classify_error(last) != "server":
                    break
                run["counters"]["server_errors"] = run["counters"]["server_errors"] + 1
                if trip_server_breaker(run, prepared):
                    return {"result": None, "kind": "breaker", "retries": retries,
                            "error": run["breaker"]}
            if trip_server_breaker(run, prepared):
                return {"result": None, "kind": "breaker", "retries": retries,
                        "error": run["breaker"]}
            return {"result": None, "kind": classify_error(last), "retries": retries,
                    "error": str(last), "failure": failure_info(last),
                    "server_retries": server_retries}
        if is_quota_message(last):
            # A quota or payment wall that is not a 429: no retry can fix it.
            run["breaker"] = "quota exhausted"
            run["status"] = "stopped: quota exhausted"
            return {"result": None, "kind": kind, "retries": retries, "error": str(last),
                    "failure": failure_info(last)}
        return {"result": None, "kind": kind, "retries": retries, "error": str(last),
                "failure": failure_info(last)}
    kind = "unknown"
    message = "no attempt was made"
    if last is not None:
        kind = classify_error(last)
        message = str(last)
    return {"result": None, "kind": kind, "retries": retries, "error": message}


def recorded_ids(path: Path) -> set:
    """The chunk ids already present in a records file, read once when it is opened."""
    ids = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
            if chunk_id:
                ids.add(chunk_id)
    return ids


def write_dump(path: str, run: Dict[str, Any], prepared: Dict[str, Any],
               result: Optional[Dict[str, Any]], judged: Dict[str, Any]) -> None:
    """The first answer that failed the schema, exactly as the model returned it."""
    payload = {"chunk_id": prepared["chunk_id"], "provider": run["spec"]["provider"],
               "requested_model": run["spec"]["model"],
               "response_mode": (result or {}).get("mode", ""),
               "reasons": judged["reasons"], "problems": judged["problems"],
               "raw_text": (result or {}).get("raw_text"),
               "chunk_text": prepared["text"]}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")


async def write_empty(run: Dict[str, Any], prepared: Dict[str, Any], run_id: str,
                      settings: Dict[str, Any], reason: str) -> None:
    """An empty record for a boilerplate chunk: correct, and it costs no request."""
    judged = {"accepted": True, "empty": True, "reasons": [], "entities": [],
              "relationships": []}
    run["counters"]["boilerplate_records"] = run["counters"]["boilerplate_records"] + 1
    run["counters"]["empty"] = run["counters"]["empty"] + 1
    run["edge"]["empty_but_valid"] = run["edge"]["empty_but_valid"] + 1
    key = result_key(prepared, settings["model"], settings.get("schema_version", ""))
    await settings["writer"].write_record(settings["record_path"],
                                          record_for(prepared, judged, run_id))
    await settings["writer"].write_trace(trace_row(run["spec"], prepared, run_id, key, settings,
                                                   judged, None, None, reason))


def count_merged_duplicates(run: Dict[str, Any], judged: Dict[str, Any]) -> None:
    """One count per merged duplicate id, and per merge that joined two different types."""
    counters = run["counters"]
    counters["merged_duplicate_ids"] = (counters["merged_duplicate_ids"]
                                        + int(judged.get("merged_duplicate_ids") or 0))
    counters["duplicate_type_conflicts"] = (counters["duplicate_type_conflicts"]
                                            + int(judged.get("duplicate_type_conflicts") or 0))


def result_key(prepared: Dict[str, Any], model: str, schema_version: str = "") -> str:
    """The cache key: chunk text, prompt version, model id and schema, under a known prefix."""
    return "extractionphase:result:" + result_cache.cache_key(
        prepared["text"], PROMPT_VERSION, [model], schema_version)


async def run_chunk(run: Dict[str, Any], client: Client, prepared: Dict[str, Any],
                    run_id: str, settings: Dict[str, Any]) -> None:
    """One chunk: cache, call, judge, write, count. Every exit path is counted."""
    counters = run["counters"]
    if run["breaker"]:
        run["edge"]["breaker_trip"] = run["edge"]["breaker_trip"] + 1
        return
    if run["skipped"]:
        return
    if daily_cap_reached(run):
        run["breaker"] = "daily request cap reached"
        run["status"] = "stopped: daily request cap reached"
        run["edge"]["daily_cap"] = run["edge"]["daily_cap"] + 1
        return
    if prepared["empty"]:
        await write_empty(run, prepared, run_id, settings, "boilerplate")
        return
    key = result_key(prepared, settings["model"], settings.get("schema_version", ""))
    stored = None
    if settings.get("use_cache", True):
        stored = await settings["store"].get(key)
    else:
        # The cache is bypassed, not cleared: count what was skipped so the run says so,
        # and leave the stored answer alone for a resumed run to use later.
        if await settings["store"].get(key) is not None:
            counters["cache_ignored"] = counters["cache_ignored"] + 1
    if isinstance(stored, str):
        cached = json.loads(stored)
        counters["cached"] = counters["cached"] + 1
        counters["reused"] = counters["reused"] + 1
        run["edge"]["cache_hit"] = run["edge"]["cache_hit"] + 1
        judged = {"accepted": bool(cached.get("accepted")), "empty": bool(cached.get("empty")),
                  "reasons": list(cached.get("reasons") or []),
                  "entities": list(cached.get("entities") or []),
                  "relationships": list(cached.get("relationships") or []),
                  "evidence_rejected": int(cached.get("evidence_rejected") or 0),
                  "heading_entities_dropped": 0,
                  "heading_relationships_dropped": 0,
                  "relationships_dropped": int(cached.get("relationships_dropped") or 0),
                  "dropped_by_reason": dict(cached.get("dropped_by_reason") or {}),
                  "all_edges_dropped": bool(cached.get("all_edges_dropped")),
                  "entity_only": bool(cached.get("entities")) and not cached.get("relationships"),
                  "merged_duplicate_ids": int(cached.get("merged_duplicate_ids") or 0),
                  "duplicate_type_conflicts": int(cached.get("duplicate_type_conflicts") or 0)}
        if judged.get("entity_only"):
            counters["entity_only"] = counters["entity_only"] + 1
        count_merged_duplicates(run, judged)
        count_dropped_edges(run, judged)
        if judged["accepted"]:
            counters["reused_accepted"] = counters["reused_accepted"] + 1
            counters["entities_total"] = counters["entities_total"] + len(judged["entities"])
            counters["relationships_total"] = counters["relationships_total"] + len(
                judged["relationships"])
            await settings["writer"].write_record(settings["record_path"],
                                                  record_for(prepared, judged, run_id))
        else:
            # A stored refusal is a reused answer, not a call: counting it as a schema
            # error would blame this provider for a request it never sent.
            counters["reused_rejected"] = counters["reused_rejected"] + 1
        await settings["writer"].write_trace(trace_row(run["spec"], prepared, run_id, key,
                                                       settings, judged, None, None, "cache"))
        if judged["accepted"]:
            settings["accepted"].add(prepared["chunk_id"])
        return
    if prepared.get("tail"):
        counters["tail_requests"] = counters["tail_requests"] + 1
    started = time.monotonic()
    outcome = await call_with_retries(run, client, prepared, settings)
    cap_used = int(settings.get("output_cap") or 0)
    escalated = False
    if truncation(outcome):
        outcome, cap_used, escalated = await escalate_cap(run, client, prepared, settings,
                                                          outcome, cap_used)
    latency = round(time.monotonic() - started, 3)
    if outcome["kind"] == "breaker":
        return
    counters["attempted"] = counters["attempted"] + 1
    if truncation(outcome):
        # Still cut off after one bigger try: a failed call, not an answer that broke a rule.
        info = (failure_of_result(outcome["result"]) if outcome.get("result") is not None
                else (outcome.get("failure") or {}))
        counters["truncated_failed"] = counters["truncated_failed"] + 1
        counters["failed"] = counters["failed"] + 1
        counters["calls_without_record"] = (counters["calls_without_record"]
                                           + 1 + int(outcome.get("retries") or 0))
        count_kind(run, "truncated")
        remember_failure(run, "truncated", info)
        await settings["writer"].write_trace(trace_row(run["spec"], prepared, run_id, key,
                                                       settings, None, None, latency, "failed",
                                                       "", info, cap_used, escalated))
        return
    if outcome["result"] is None:
        counters["failed"] = counters["failed"] + 1
        counters["calls_without_record"] = (counters["calls_without_record"]
                                           + 1 + int(outcome.get("retries") or 0))
        count_kind(run, outcome["kind"])
        remember_failure(run, outcome["kind"], outcome.get("failure") or {})
        if outcome["kind"] == "rate_limit":
            run["edge"]["rate_limit_failed"] = run["edge"]["rate_limit_failed"] + 1
        if outcome["kind"] == "auth":
            run["edge"]["model_rejected"] = run["edge"]["model_rejected"] + 1
        await settings["writer"].write_trace(trace_row(run["spec"], prepared, run_id, key,
                                                       settings, None, None, latency, "failed",
                                                       run["last_limit"],
                                                       outcome.get("failure") or {},
                                                       cap_used, escalated,
                                                       int(outcome.get("server_retries") or 0)))
        return
    result = outcome["result"]
    tokens = token_counts(result.get("usage"))
    if tokens["input"] is not None:
        counters["input_tokens"] = counters["input_tokens"] + tokens["input"]
    if tokens["output"] is not None:
        counters["output_tokens"] = counters["output_tokens"] + tokens["output"]
    counters["latencies"].append(latency)
    counters["generation_seconds"] = counters["generation_seconds"] + float(
        result.get("request_seconds") or 0.0)
    judged = judge_answer(result.get("raw_text"), prepared["chunk"],
                          settings["vocabulary"],
                          company=company_names.name_for(prepared["chunk"]))
    counters["evidence_rejected"] = (counters["evidence_rejected"]
                                     + int(judged.get("evidence_rejected") or 0))
    count_dropped_edges(run, judged)
    counters["catch_all_dropped"] = (counters["catch_all_dropped"]
                                     + int(judged.get("catch_all_dropped") or 0))
    counters["heading_entities_dropped"] = (counters["heading_entities_dropped"]
                                            + int(judged.get("heading_entities_dropped") or 0))
    counters["heading_relationships_dropped"] = (
        counters["heading_relationships_dropped"]
        + int(judged.get("heading_relationships_dropped") or 0))
    if judged.get("entity_only"):
        counters["entity_only"] = counters["entity_only"] + 1
    count_merged_duplicates(run, judged)
    if judged["malformed"]:
        run["edge"]["malformed_json"] = run["edge"]["malformed_json"] + 1
    else:
        counters["json_parsed"] = counters["json_parsed"] + 1
    if judged["accepted"]:
        counters["valid"] = counters["valid"] + 1
        if judged["empty"]:
            counters["empty"] = counters["empty"] + 1
            run["edge"]["empty_but_valid"] = run["edge"]["empty_but_valid"] + 1
        for fix in judged["fixes"]:
            run["edge"][fix] = run["edge"][fix] + 1
        self_reference = judged.get("self_reference") or {}
        if self_reference.get("resolved"):
            run["edge"]["self_reference_resolved"] = (run["edge"]["self_reference_resolved"]
                                                      + self_reference["resolved"])
        if self_reference.get("dropped") or self_reference.get("loops"):
            run["edge"]["self_reference_dropped"] = (
                run["edge"]["self_reference_dropped"] + self_reference.get("dropped", 0)
                + self_reference.get("loops", 0))
        counters["entities_total"] = counters["entities_total"] + len(judged["entities"])
        counters["relationships_total"] = counters["relationships_total"] + len(
            judged["relationships"])
        await settings["writer"].write_record(settings["record_path"],
                                              record_for(prepared, judged, run_id))
        if settings.get("use_cache", True):
            await settings["store"].set(key, json.dumps({"accepted": True,
                                                         "empty": judged["empty"],
                                                         "reasons": [],
                                                         "entities": judged["entities"],
                                                         "relationships": judged["relationships"],
                                                         "evidence_rejected":
                                                             judged.get("evidence_rejected", 0),
                                                         "relationships_dropped":
                                                             judged.get("relationships_dropped",
                                                                       0),
                                                         "dropped_by_reason":
                                                             judged.get("dropped_by_reason",
                                                                       {}),
                                                         "all_edges_dropped":
                                                             judged.get("all_edges_dropped",
                                                                       False),
                                                         "merged_duplicate_ids":
                                                             judged.get("merged_duplicate_ids",
                                                                       0),
                                                         "duplicate_type_conflicts":
                                                             judged.get("duplicate_type_conflicts",
                                                                        0)}))
        settings["accepted"].add(prepared["chunk_id"])
    else:
        counters["schema_errors"] = counters["schema_errors"] + 1
        counters["calls_without_record"] = (counters["calls_without_record"]
                                           + 1 + int(outcome.get("retries") or 0))
        run["edge"]["schema_failure"] = run["edge"]["schema_failure"] + 1
        dump = settings.get("dump_path")
        if dump and not settings.get("dumped"):
            settings["dumped"].append(prepared["chunk_id"])
            write_dump(dump, run, prepared, result, judged)
        for position, reason in enumerate(judged["reasons"]):
            count_reason(run, reason)
            remember_example(run, reason, judged["problems"][position])
        if settings.get("use_cache", True):
            await settings["store"].set(key, json.dumps({"accepted": False, "empty": False,
                                                         "reasons": judged["reasons"],
                                                         "entities": [],
                                                         "relationships": []}))
    await settings["writer"].write_trace(trace_row(run["spec"], prepared, run_id, key, settings,
                                                   judged, result, latency, "model", "",
                                                   None, cap_used, escalated,
                                                   int(outcome.get("server_retries") or 0)))


async def run_provider(spec: Dict[str, Any], prepared: List[Dict[str, Any]], run_id: str,
                       vocabulary: Dict[str, Any], store: result_cache.FileStore,
                       writer: Writer, mode: str, settings_base: Dict[str, Any],
                       done: set) -> Dict[str, Any]:
    """One provider's pass over the chunks it was given, with its own limit and breaker."""
    run = new_run(spec)
    client = Client(spec["provider"], spec["model"], spec["max_output_tokens"],
                    temperature=TEMPERATURE)
    run["status"] = "ran"
    try:
        client.ready()
    except ValueError as error:
        run["status"] = "not started: " + str(error)
        run["edge"]["provider_down"] = run["edge"]["provider_down"] + 1
        return run
    accepted = set()
    settings = dict(settings_base)
    settings.update({"model": spec["model"],
                     "output_cap": spec.get("output_cap"),
                     "provider_ceiling": spec.get("provider_ceiling", 0),
                     "provider_sem": asyncio.Semaphore(spec["concurrency"]),
                     "pacer": Pacer(spec["rpm"], spec["tpm"]), "writer": writer,
                     "store": store,
                     "record_path": records_target(mode, spec["provider"]),
                     "accepted": accepted})
    if settings.get("probe") and prepared:
        # A provider that has no chunks to send is not probed: that call would cost one
        # of its daily requests to learn a format nothing will use.
        await probe_format(run, client, settings)
    started = time.monotonic()
    tasks = []
    for item in prepared:
        tasks.append(run_chunk(run, client, item, run_id, settings))
    await asyncio.gather(*tasks)
    run["counters"]["wall_seconds"] = round(time.monotonic() - started, 3)
    if run["breaker"]:
        run["counters"]["breaker_trips"] = run["counters"]["breaker_trips"] + 1
    for chunk_id in accepted:
        done.add(chunk_id)
    return run


def spec_cap(run: Dict[str, Any]) -> int:
    """The output cap this provider ran with, so a report can say which applied."""
    return int(run["spec"].get("output_cap") or 0)


def provider_row(run: Dict[str, Any]) -> Dict[str, Any]:
    """One provider's numbers, with the latency summary the report prints."""
    counters = run["counters"]
    attempted = counters["attempted"]
    latencies = sorted(counters["latencies"])
    return {"provider": run["spec"]["provider"], "model": run["spec"]["model"],
            "status": run["status"], "concurrency": run["spec"]["concurrency"],
            "format": run["probe"], "probe_requests": counters["probe_requests"],
            "requests": run["requests"],
            "json_parsed": counters["json_parsed"],
            "entities_total": counters["entities_total"],
            "relationships_total": counters["relationships_total"],
            "generation_seconds": round(counters["generation_seconds"], 3),
            "examples": dict(counters["examples"]),
            "attempted": attempted, "reused": counters["reused"], "valid": counters["valid"],
            "reused_accepted": counters["reused_accepted"],
            "reused_rejected": counters["reused_rejected"],
            "boilerplate_records": counters["boilerplate_records"],
            "records": counters["valid"] + counters["reused_accepted"]
                       + counters["boilerplate_records"],
            "schema_errors": counters["schema_errors"], "empty": counters["empty"],
            "failed": counters["failed"], "refusals": counters["refusals"],
            "retries": counters["retried"], "waited_seconds": round(counters["waited_seconds"], 2),
            "breaker_trips": counters["breaker_trips"], "breaker_reason": run["breaker"],
            "json_object_switches": counters["json_object_switches"],
            "skipped_checkpoint": counters["skipped_checkpoint"],
            "minute_limits": counters["minute_limits"],
            "evidence_rejected": counters["evidence_rejected"],
            "relationships_dropped": counters["relationships_dropped"],
            "all_edges_dropped": counters["all_edges_dropped"],
            "dropped_by_reason": dict(counters["dropped_by_reason"]),
            "catch_all_dropped": counters["catch_all_dropped"],
            "heading_entities_dropped": counters["heading_entities_dropped"],
            "heading_relationships_dropped": counters["heading_relationships_dropped"],
            "merged_duplicate_ids": counters["merged_duplicate_ids"],
            "duplicate_type_conflicts": counters["duplicate_type_conflicts"],
            "entity_only": counters["entity_only"],
            "failed_examples": dict(counters["failed_examples"]),
            "daily_limits": counters["daily_limits"],
            "throttle_skips": counters["throttle_skips"],
            "server_errors": counters["server_errors"],
            "server_retries": counters["server_retries"],
            "server_streak": counters["server_streak"],
            "calls_accepted": counters["calls_accepted"],
            "calls_503": counters["calls_503"],
            "calls_429": counters["calls_429"],
            "calls_other_error": counters["calls_other_error"],
            "calls_without_record": counters["calls_without_record"],
            "breaker_opens": counters["breaker_opens"],
            "breaker_chunk": run.get("breaker_chunk", ""),
            "breaker_requests": run.get("breaker_requests", 0),
            "probe_failures": counters["probe_failures"],
            "tail_requests": counters["tail_requests"],
            "token_waits": counters["token_waits"],
            "token_wait_seconds": round(counters["token_wait_seconds"], 2),
            "rpm_waits": counters["rpm_waits"],
            "rpm_wait_seconds": round(counters["rpm_wait_seconds"], 2),
            "input_tokens": counters["input_tokens"],
            "output_tokens": counters["output_tokens"],
            "latency_p50": latency_percentile(latencies, 50),
            "latency_p95": latency_percentile(latencies, 95),
            "latency_mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "wall_seconds": counters["wall_seconds"],
            "success_rate": share(counters["valid"], attempted),
            "schema_error_rate": share(counters["schema_errors"], attempted),
            "schema_errors_by_reason": dict(counters["by_reason"]),
            "failed_by_kind": dict(counters["by_kind"])}


def backpressure_block(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What the calls cost when the provider pushed back, summed over every provider."""
    requests = 0
    accepted = 0
    http_503 = 0
    http_429 = 0
    other_error = 0
    retries = 0
    wait_seconds = 0.0
    wasted = 0
    records = 0
    breaker_opens = 0
    breaker_chunk = ""
    breaker_requests = 0
    for row in rows:
        requests = requests + int(row.get("requests") or 0)
        accepted = accepted + int(row.get("calls_accepted") or 0)
        http_503 = http_503 + int(row.get("calls_503") or 0)
        http_429 = http_429 + int(row.get("calls_429") or 0)
        other_error = other_error + int(row.get("calls_other_error") or 0)
        retries = retries + int(row.get("retries") or 0)
        wait_seconds = wait_seconds + float(row.get("waited_seconds") or 0.0)
        wasted = wasted + int(row.get("calls_without_record") or 0)
        records = records + int(row.get("records") or 0)
        breaker_opens = breaker_opens + int(row.get("breaker_opens") or 0)
        if row.get("breaker_chunk"):
            breaker_chunk = str(row["breaker_chunk"])
            breaker_requests = int(row.get("breaker_requests") or 0)
    per_record = None
    if records > 0:
        per_record = round(float(requests) / float(records), 3)
    return {"requests": requests, "accepted_calls": accepted,
            "http_503": http_503, "http_429": http_429, "other_error": other_error,
            "retries": retries, "retry_wait_seconds": round(wait_seconds, 2),
            "calls_on_chunks_without_record": wasted, "records_written": records,
            "calls_per_accepted_record": per_record,
            "breaker_opens": breaker_opens, "breaker_chunk": breaker_chunk,
            "breaker_requests": breaker_requests}


def backpressure_lines(block: Dict[str, Any]) -> List[str]:
    """The backpressure numbers as lines, so a terminal and a report say the same thing."""
    per_record = block["calls_per_accepted_record"]
    if per_record is None:
        per_record_text = "no records written, so no ratio"
    else:
        per_record_text = str(per_record)
    lines = ["backpressure",
             "  requests made                  " + str(block["requests"]),
             "  answered by the provider       " + str(block["accepted_calls"]),
             "  503                            " + str(block["http_503"]),
             "  429                            " + str(block["http_429"]),
             "  other error                    " + str(block["other_error"]),
             "  retries                        " + str(block["retries"]),
             "  time spent waiting to retry    " + str(block["retry_wait_seconds"]) + " s",
             "  calls on chunks with no record " + str(block["calls_on_chunks_without_record"]),
             "  calls per accepted record      " + per_record_text]
    if block["breaker_opens"]:
        lines.append("  breaker opened                 " + str(block["breaker_opens"])
                     + " time(s), at chunk " + str(block["breaker_chunk"])
                     + " after " + str(block["breaker_requests"]) + " requests")
    else:
        lines.append("  breaker opened                 never")
    return lines


def share(numerator: int, denominator: int) -> Optional[float]:
    """A fraction, or None when the denominator is zero rather than a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def latency_percentile(values: List[float], percent: int) -> Optional[float]:
    """The nearest-rank percentile of a latency list, or None when it is empty."""
    if not values:
        return None
    position = int(round((percent / 100.0) * len(values) + 0.5)) - 1
    if position < 0:
        position = 0
    if position >= len(values):
        position = len(values) - 1
    return values[position]


def build_user_message(prepared: Dict[str, Any]) -> str:
    """The chunk id, the registrant's ticker and the chunk text: all the message carries."""
    return user_message(prepared["chunk"], prepared["text"])


