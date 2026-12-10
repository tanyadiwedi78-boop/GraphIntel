"""Phase 1 extraction backend: bounded async workers over one provider.

Per chunk the flow is: reuse a cached result, claim the chunk lock, call the
provider, retry bounded times, and dead-letter a chunk whose failures
persist. A chunk failure never crashes the run. The breaker, per-provider
counters and locks live in Redis, so a crashed or finished run resumes
without re-sending chunks whose results were saved. Retries and ambiguous
timeouts can still send one chunk's text to the provider more than once; on
a free model that costs request quota, on a priced one fractions of a cent.

There is one configured provider, so there is no failover: when its breaker
is open the chunk dead-letters with no_provider_available instead of moving
to a second provider. The breaker, dead-letter queue and idempotency keep
the run safe; a stopped run resumes on the next launch.

A rate limit, an auth or quota rejection, or an opened breaker stops the
whole run cleanly: finished chunks stay saved, unstarted chunks are left
untouched, and the summary prints where the run stopped. Nothing crashes;
the next launch resumes from there.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.extraction import budget, circuit_breaker, idempotency
from app.extraction.backend_config import BackendPlan
from app.extraction.failures import Failure, classify_failure
from app.extraction.pacer import Pacer
from app.extraction.pipeline import build_prompt, common_schema, save_new, validated_record
from app.extraction.providers import CallFailure, JSONProvider
from app.extraction.reporting import token_counts
from app.graph.construction import normalized

STATS_PREFIX = "graphintel:stats:"
DLQ_KEY = "graphintel:dlq"
POLICY_VERSION = "backend-single-provider-v1"

# Failures that stop the whole run at once, on the first occurrence: her
# golden gate (stop on the first 401/402/403/429) plus a spent token budget.
STOP_NOW = frozenset({"rate_limit", "authentication_error", "request_error",
                      "budget_exhausted", "daily_cap"})

HUMAN_REASONS = {
    "rate_limit": "the provider rate limit was hit",
    "server_error": "the provider returned a server error",
    "authentication_error": "the provider rejected the key",
    "safety_block": "the provider blocked or filtered this chunk",
    "truncated_output": "the provider hit the output token limit",
    "schema_error": "the response failed schema or source-evidence checks",
    "empty_output": "the provider returned no usable text",
    "timeout": "the request timed out",
    "unknown_error": "the request failed in transport",
    "request_error": "the provider rejected the request",
    "request_too_large": "one request was larger than the provider's token limit",
    "no_provider_available": "every provider circuit breaker was open",
    "budget_exhausted": "the provider token budget was spent",
    "daily_cap": "the daily request cap was reached",
    "unexpected": "an unexpected error while processing this chunk",
}


def human_reason(category: str) -> str:
    return HUMAN_REASONS.get(category, "an unclassified failure (" + category + ")")


class BackendRunner:
    def __init__(self, plan: BackendPlan, ontology, store, reports_root: Path,
                 providers: Optional[list] = None) -> None:
        self.plan = plan
        self.ontology = ontology
        self.store = store
        self.schema = common_schema(ontology)
        self.run_id = uuid.uuid4().hex[:12]
        self.folder = Path(reports_root) / ("backend-" + self.run_id)
        self._mentions = 0
        self._node_keys: set = set()
        if providers is not None:
            self.providers = providers
        else:
            self.providers = [JSONProvider(item.provider, item.model,
                                           item.max_output_tokens,
                                           max_prompt_price_per_million=item.max_prompt_price_per_million,
                                           max_completion_price_per_million=item.max_completion_price_per_million,
                                           fallback_models=list(item.fallback_models))
                              for item in plan.providers]
        rpm_by_name = {item.provider: item for item in plan.providers}
        self.pacers = {name: Pacer(item.rpm, item.tpm)
                       for name, item in rpm_by_name.items()}
        self.breakers = {provider.provider: circuit_breaker.CircuitBreaker(
            store, provider.provider, plan.breaker) for provider in self.providers}
        self.budgets = {item.provider: item.token_budget for item in plan.providers}
        self.daily_caps = {item.provider: item.daily_request_cap for item in plan.providers}
        self._stop_failure: Optional[Failure] = None

    async def preflight(self) -> None:
        if not self.plan.live_authorized:
            raise ValueError(
                "live_authorized is false in configs/backend.yaml; set it true only "
                "on run day, after the OpenRouter pick passes check_models.py "
                "and the Gemini pick is confirmed in AI Studio")
        await self.store.ping()
        for provider in self.providers:
            models = [provider.model] + list(getattr(provider, "fallback_models", []))
            if (provider.provider == "openrouter"
                    and not all(model.endswith(":free") for model in models)
                    and not self.plan.allow_paid):
                raise ValueError("OpenRouter backend execution is free-only unless "
                                 "allow_paid: true is set after a spend limit is "
                                 "approved; the model must end in :free")
            provider.ready()
            problem = provider.check_dns()
            if problem is not None:
                raise ValueError(problem)

    @staticmethod
    def _may_be_billed(result: dict) -> bool:
        """True when the provider may have charged tokens we cannot count."""
        if result.get("http_status") == 200:
            return True
        return str(result.get("outcome", "")).startswith("transport")

    def _reserved_tokens(self, provider, prompt: str) -> int:
        return (len(prompt.encode()) + len(json.dumps(self.schema).encode())
                + 4096 + provider.max_output_tokens)

    async def _call(self, provider, prompt: str) -> dict:
        try:
            return await asyncio.to_thread(provider.call, prompt, self.schema)
        except CallFailure as error:
            # The provider's own error code travels with the result so the
            # classifier can tell a failed generation from a broken request.
            return {"raw_envelope": None, "raw_text": None, "http_status": error.status,
                    "outcome": error.kind, "retry_after": error.retry_after,
                    "provider_codes": error.provider_codes,
                    "usage": None, "request_seconds": None}
        except ValueError:
            return {"raw_envelope": None, "raw_text": None, "http_status": None,
                    "outcome": "request_error", "retry_after": None,
                    "usage": None, "request_seconds": None}

    async def _record_stats(self, provider, result: dict,
                            failure: Optional[Failure]) -> None:
        key = STATS_PREFIX + provider.provider
        await self.store.hincrby(key, "calls", 1)
        if failure is None:
            await self.store.hincrby(key, "accepted", 1)
        else:
            await self.store.hincrby(key, "failures_" + failure.category, 1)
        usage = token_counts(result.get("usage"))
        if usage.get("input") is not None:
            await self.store.hincrby(key, "input_tokens", usage["input"])
        if usage.get("output") is not None:
            await self.store.hincrby(key, "output_tokens", usage["output"])

    async def _backoff(self, attempt: int, result: dict) -> bool:
        """Bounded wait before a retry; False when Retry-After exceeds the bound."""
        wait = min(self.plan.retry.max_wait_seconds,
                   self.plan.retry.base_seconds * 2 ** max(0, attempt - 1))
        retry_after = result.get("retry_after")
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            if retry_after > self.plan.retry.max_wait_seconds:
                return False
            wait = max(wait, retry_after)
        await asyncio.sleep(wait)
        return True

    async def _provider_attempts(self, provider, chunk: dict,
                                 prompt: str) -> Tuple[bool, Optional[Failure]]:
        failure: Optional[Failure] = None
        result: dict = {}
        breaker = self.breakers[provider.provider]
        for attempt in range(self.plan.retry.per_provider_attempts):
            if attempt > 0 and not await self._backoff(attempt, result):
                return False, failure
            if not await self._take_daily_request(provider):
                failure = Failure("daily_cap", "Daily request cap reached.")
                self._log_event("daily_cap", chunk["chunk_id"],
                                cap=self.daily_caps[provider.provider],
                                what_happened=human_reason("daily_cap"))
                # Not a run stop here: a later provider may still serve this
                # chunk. _extract_with_retries stops the run once every
                # provider has failed with a run-level category.
                return False, failure
            reserved = self._reserved_tokens(provider, prompt)
            if not await budget.reserve(self.store, provider.provider, reserved,
                                        self.budgets[provider.provider]):
                failure = Failure("budget_exhausted",
                                  "Provider token budget is spent.")
                self._log_event("budget_exhausted", chunk["chunk_id"],
                                what_happened=human_reason("budget_exhausted"))
                # Same deferred stop as daily_cap: try the next provider first.
                return False, failure
            await self.pacers[provider.provider].acquire(reserved)
            result = await self._call(provider, prompt)
            actual = token_counts(result.get("usage"))
            actual_total = None
            if actual.get("input") is not None and actual.get("output") is not None:
                actual_total = actual["input"] + actual["output"]
            # Conservative dollar accounting: the reservation is refunded only
            # when the request was clearly never billed (a definitive HTTP
            # error response). A completed response without usage, and an
            # ambiguous transport failure that may have finished server-side,
            # both keep the full reservation so counted tokens never fall
            # below billed tokens. A crashed process leaves its reservation in
            # Redis, which also overcounts, never under.
            if actual_total is None and self._may_be_billed(result):
                actual_total = reserved
            await budget.settle(self.store, provider.provider, reserved, actual_total,
                                self.budgets[provider.provider])
            record = validated_record(result.get("raw_text"), chunk, self.ontology)
            failure = classify_failure(result, record)
            await self._record_stats(provider, result, failure)
            if failure is None:
                await breaker.record_success()
                tokens = token_counts(result.get("usage"))
                record.update(provider=provider.provider, model=provider.model,
                              served_model=self._served_model(result, provider.model),
                              policy=POLICY_VERSION, run_id=self.run_id,
                              latency_seconds=result.get("request_seconds"))
                key = idempotency.result_key(self.ontology.fingerprint(), chunk)
                await idempotency.store_result(self.store, key, record,
                                               self.plan.result_ttl_seconds)
                self._write_result(chunk, record, cache_hit=False,
                                   tokens=tokens, requests=attempt + 1)
                return True, None
            self._log_event("attempt_failed", chunk["chunk_id"],
                            category=failure.category, reason=failure.reason,
                            http_status=result.get("http_status"),
                            provider_codes=result.get("provider_codes"),
                            retry_after=result.get("retry_after"),
                            attempt=attempt + 1,
                            what_happened=human_reason(failure.category))
            counted = failure.category in circuit_breaker.BREAKER_CATEGORIES
            state = await breaker.record_failure(counted)
            if state.state == circuit_breaker.OPEN:
                # A 429 is provider-specific: fall through to the next
                # provider; the stop is set after the loop only when every
                # provider has failed with a run-level category.
                if (self._stop_failure is None
                        and failure.category != "rate_limit"):
                    self._stop_failure = failure
                return False, failure
            if failure.category in STOP_NOW:
                if (self._stop_failure is None
                        and failure.category != "rate_limit"):
                    self._stop_failure = failure
                return False, failure
            if not failure.retryable:
                return False, failure
        return False, failure

    async def _dead_letter(self, chunk: dict, category: str) -> None:
        entry = {"run_id": self.run_id,
                 "chunk_id": chunk["chunk_id"],
                 "category": category,
                 "what_happened": human_reason(category),
                 "policy": POLICY_VERSION,
                 "at": datetime.now(timezone.utc).isoformat()}
        body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        await self.store.rpush(DLQ_KEY, body)
        self._log_event("dead_lettered", chunk["chunk_id"], category=category)
        with (self.folder / "dead-letter.jsonl").open("a", encoding="utf-8") as out:
            out.write(body + "\n")

    async def _take_daily_request(self, provider) -> bool:
        """Count one request against today's UTC cap; False once the cap is used up."""
        cap = self.daily_caps.get(provider.provider)
        if cap is None:
            return True
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        used = await self.store.incr("graphintel:daily:" + provider.provider + ":" + day)
        return used <= cap

    @staticmethod
    def _served_model(result: dict, requested: str) -> str:
        """Model that answered, read from the provider response envelope."""
        try:
            served = json.loads(result.get("raw_envelope") or "{}").get("model")
        except (ValueError, AttributeError):
            served = None
        if isinstance(served, str) and served:
            return served
        return "unavailable (provider did not report; requested " + requested + ")"

    def _log_event(self, kind: str, chunk_id: Optional[str] = None, **details) -> None:
        """Append one line to events.jsonl: every failure, limit and stop, with time."""
        line = {"at": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id,
                "event": kind, "chunk_id": chunk_id}
        line.update(details)
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")

    def _count_nodes(self, record: dict) -> None:
        """Count entity mentions and unique normalized nodes (name + type)."""
        for entity in record.get("entities", []):
            self._mentions += 1
            self._node_keys.add((normalized(str(entity.get("canonical_name", ""))),
                                 entity.get("entity_type")))

    def _write_result(self, chunk: dict, record: dict, cache_hit: bool,
                      tokens: Optional[dict] = None,
                      requests: Optional[int] = None) -> None:
        self._count_nodes(record)
        if cache_hit:
            shown_input = "not applicable (reused from cache)"
            shown_output = "not applicable (reused from cache)"
            shown_requests = 0
        else:
            tokens = tokens or {}
            shown_input = tokens.get("input")
            shown_output = tokens.get("output")
            if shown_input is None:
                shown_input = "unavailable (provider did not report)"
            if shown_output is None:
                shown_output = "unavailable (provider did not report)"
            shown_requests = requests
        line = {"run_id": self.run_id, "chunk_id": chunk["chunk_id"],
                "cache_hit": cache_hit, "accepted": record.get("accepted"),
                "provider": record.get("provider"),
                "model": record.get("model"),
                "served_model": record.get("served_model", "unavailable (no successful response)"),
                "requests": shown_requests,
                "input_tokens": shown_input,
                "output_tokens": shown_output,
                "entities": len(record.get("entities", [])),
                "relationships": len(record.get("relationships", []))}
        with (self.folder / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")

    async def _extract_with_retries(self, chunk: dict) -> str:
        prompt = build_prompt(chunk, self.ontology)
        last_failure: Optional[Failure] = None
        for provider in self.providers:
            decision = await self.breakers[provider.provider].allow_request()
            if decision == "deny":
                continue
            accepted, failure = await self._provider_attempts(provider, chunk, prompt)
            if accepted:
                return "accepted"
            last_failure = failure
        # Every provider failed with a run-level category (cap, budget,
        # rate limit, auth): stop the run now, after the fall-through.
        if (self._stop_failure is None and last_failure is not None
                and last_failure.category in STOP_NOW):
            self._stop_failure = last_failure
        # A chunk stopped by a run-level condition is not dead-lettered: it
        # needs no review, only the next launch. Chunk-specific failures
        # (schema, safety, truncation) still dead-letter for her review.
        if self._stop_failure is not None and (
                last_failure is None
                or last_failure.category in STOP_NOW
                or last_failure.category in circuit_breaker.BREAKER_CATEGORIES):
            return "remaining"
        category = last_failure.category if last_failure else "no_provider_available"
        await self._dead_letter(chunk, category)
        return "dead_lettered"

    async def process_chunk(self, chunk: dict) -> str:
        version = self.ontology.fingerprint()
        key = idempotency.result_key(version, chunk)
        cached = await idempotency.read_result(self.store, key)
        if cached is not None:
            self._write_result(chunk, cached, cache_hit=True)
            return "cached"
        lock = idempotency.lock_key(version, chunk)
        token = await idempotency.claim(self.store, lock, self.plan.lock_ttl_seconds)
        if not token:
            return "locked"
        try:
            return await self._extract_with_retries(chunk)
        except Exception as error:
            await self._dead_letter(chunk, "unexpected")
            return "dead_lettered"
        finally:
            await idempotency.release(self.store, lock, token)

    async def _provider_summary(self, provider) -> Dict[str, Any]:
        raw = await self.store.hgetall(STATS_PREFIX + provider.provider)
        numbers = {name: int(value) for name, value in raw.items()}
        failures = {name.replace("failures_", ""): value
                    for name, value in numbers.items() if name.startswith("failures_")}
        return {"provider": provider.provider, "model": provider.model,
                "calls": numbers.get("calls", 0),
                "accepted": numbers.get("accepted", 0),
                "failures": failures,
                "input_tokens": numbers.get("input_tokens"),
                "output_tokens": numbers.get("output_tokens"),
                "token_budget_used": await budget.used(self.store, provider.provider),
                "token_budget": self.budgets[provider.provider],
                "spend_usd": "not measured by this runner; token counts are measured",
                "breaker": (await self.breakers[provider.provider].state()).state}

    async def _quality(self, chunks: List[dict]) -> Dict[str, Any]:
        """Score the run against her reviewed labels; unavailable stays unavailable."""
        if self.plan.labels_path is None:
            return {"status": "unavailable",
                    "reason": "no labels_path in configs/backend.yaml"}
        path = Path(self.plan.labels_path)
        if not path.exists():
            return {"status": "unavailable",
                    "reason": "labels file not found: " + str(path)}
        labels = json.loads(path.read_text(encoding="utf-8"))
        version = self.ontology.fingerprint()
        observations = {}
        for chunk in chunks:
            record = await idempotency.read_result(
                self.store, idempotency.result_key(version, chunk))
            if record is not None:
                observations[chunk["chunk_id"]] = record
        texts = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
        try:
            from app.evaluation.extraction_benchmark import benchmark
            report = benchmark(texts, observations, labels=labels,
                               expanded_contract=True, ontology=self.ontology)
        except ValueError as error:
            return {"status": "not scored", "reason": str(error)}
        report["status"] = "scored against reviewed labels"
        return report

    async def _summary(self, chunks: List[dict], outcomes: Dict[str, int],
                       wall_seconds: float) -> Dict[str, Any]:
        providers = [await self._provider_summary(provider)
                     for provider in self.providers]
        return {"run_id": self.run_id,
                "policy": POLICY_VERSION,
                "chunks_selected": len(chunks),
                "outcomes": outcomes,
                "stopped_early": ({"category": self._stop_failure.category,
                                   "what_happened": human_reason(self._stop_failure.category)}
                                  if self._stop_failure is not None else None),
                "chunks_per_request": 1,
                "graph_nodes": {"entity_mentions": self._mentions,
                                "unique_nodes": len(self._node_keys),
                                "duplicates_merged": self._mentions - len(self._node_keys),
                                "rule": "same normalized name (casefold, single spaces) and type is one node"},
                "events_file": str(self.folder / "events.jsonl"),
                "quality": await self._quality(chunks),
                "dead_lettered_waiting_review": await self.store.llen(DLQ_KEY),
                "wall_seconds": round(wall_seconds, 2),
                "chunks_per_minute": (round(len(chunks) / (wall_seconds / 60), 1)
                                      if wall_seconds > 0 else "unavailable"),
                "providers": providers,
                "reports_folder": str(self.folder),
                "measured": "calls, tokens and wall time are measured from this run",
                "not_measured": "spend is not measured; accuracy is not measured here"}

    async def run(self, chunks: List[dict]) -> Dict[str, Any]:
        await self.preflight()
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "events.jsonl").touch()
        queue: asyncio.Queue = asyncio.Queue()
        for chunk in chunks:
            queue.put_nowait(chunk)
        outcomes = {"accepted": 0, "cached": 0, "locked": 0, "dead_lettered": 0,
                    "remaining": 0}
        guard = asyncio.Lock()
        semaphore = asyncio.Semaphore(min(self.plan.concurrency, len(chunks)))

        async def worker() -> None:
            while True:
                try:
                    chunk = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if self._stop_failure is not None:
                    # Run-level stop: leave unstarted chunks untouched so the
                    # next launch reprocesses them. No lock, no call, no DLQ.
                    async with guard:
                        outcomes["remaining"] += 1
                    queue.task_done()
                    continue
                async with semaphore:
                    outcome = await self.process_chunk(chunk)
                async with guard:
                    outcomes[outcome] += 1
                queue.task_done()

        started = time.monotonic()
        workers = [asyncio.create_task(worker())
                   for _ in range(min(self.plan.concurrency, len(chunks)))]
        await asyncio.gather(*workers)
        wall = time.monotonic() - started
        if self._stop_failure is not None:
            self._log_event("run_stopped", None, category=self._stop_failure.category,
                            what_happened=human_reason(self._stop_failure.category),
                            not_started=outcomes["remaining"])
        summary = await self._summary(chunks, outcomes, wall)
        save_new(self.folder / "summary.json", summary)
        return summary
