"""Phase 1 extraction backend: bounded async workers over a provider chain.

Per chunk the flow is: reuse a cached result, claim the chunk lock, call the
first provider, retry bounded times, then move the chunk to the next provider
before dead-lettering it. A chunk failure never crashes the run. The breaker,
per-provider counters and locks live in Redis, so a crashed or finished run
resumes without re-sending chunks whose results were saved. Retries and
ambiguous timeouts can still send one chunk's text to the provider more than
once; on a free model that costs request quota, on a priced one fractions of
a cent.

Providers are tried in configured order, and one provider's problem never ends
a run another provider could still finish. A rejected key (401, 403) disables
that provider for the rest of the run and the others carry on. The run stops
only when nothing is left that could take the next chunk: every provider
disabled, every breaker open, or every remaining provider rejected this same
chunk with a run-level category (request error, spent budget, daily cap, rate
limit). Then finished chunks stay saved, unstarted chunks are left untouched,
and the summary prints where the run stopped. Nothing crashes; the next launch
resumes from there.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.corpus.chunking import estimate_tokens
from app.extraction import budget, circuit_breaker, idempotency
from app.extraction.backend_config import DEFAULT_KEY_PREFIX, BackendPlan
from app.extraction.failures import (Failure, classify_failure, envelope_failure,
                                    finish_reason, transport_failure)
from app.extraction.pacer import Pacer
from app.extraction.pipeline import (build_batch_prompt, build_prompt, common_schema,
                                     repair_prompt, save_new, split_batch_results,
                                     validated_record)
from app.extraction.providers import CallFailure, JSONProvider
from app.extraction.reporting import token_counts
from app.graph.construction import normalized

def dlq_key(prefix: str = DEFAULT_KEY_PREFIX) -> str:
    """The cross-run dead-letter queue, which outlives every run that adds to it."""
    return prefix + ":dlq"


RAW_BODY_LIMIT = 20000
POLICY_VERSION = "backend-multi-provider-v1"

# Failures that stop the whole run at once, on the first occurrence: her
# golden gate (stop on the first 401/402/403/429) plus a spent token budget.
STOP_NOW = frozenset({"rate_limit", "authentication_error", "request_error",
                      "budget_exhausted", "daily_cap"})
# Categories that can end a run, but only once no provider is left to try.
RUN_STOP_CATEGORIES = STOP_NOW
# A chunk stopped by one of these was never really tried, so it waits for the
# next run instead of going to the dead-letter queue for review.
WAITING_CATEGORIES = frozenset(STOP_NOW | {"model_unavailable"})

HUMAN_REASONS = {
    "rate_limit": "the provider rate limit was hit",
    "server_error": "the provider returned a server error",
    "authentication_error": "the provider rejected the key",
    "safety_block": "the provider blocked or filtered this chunk",
    "truncated_output": "the provider hit the output token limit",
    "schema_error": "the response failed schema or source-evidence checks",
    "empty_output": "the provider returned no usable text",
    "model_unavailable": "the provider rejected the model id",
    "empty_extraction": "the response was valid but listed no entities",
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


TOKEN_SPLIT_BASIS = "estimated at 4 characters per token, the same basis as the chunker's est_tokens"


def prompt_token_split(prompt: str, text: str, schema: dict) -> dict:
    # Split what the model receives into fixed overhead (rules, ontology, schema) and the chunk text.
    if not text or not prompt.endswith(text):
        return {"prompt_fixed_tokens": None, "chunk_text_tokens": None}
    fixed = prompt[:-len(text)] + json.dumps(schema, sort_keys=True)
    return {"prompt_fixed_tokens": estimate_tokens(fixed),
            "chunk_text_tokens": estimate_tokens(text)}


def _error_order(row: dict):
    # Most frequent first, then by status and message, so the list is stable.
    return (-row["count"], str(row["http_status"]), row["message"])


def _short(value):
    # One failed body is kept whole unless it is very large; the cut is marked.
    if not isinstance(value, str) or len(value) <= RAW_BODY_LIMIT:
        return value
    return value[:RAW_BODY_LIMIT] + "... truncated at " + str(RAW_BODY_LIMIT) + " characters"


def _shown(value, missing: str):
    # A missing number is said out loud rather than printed as null.
    return value if value is not None else missing


def _empty_failure(record: dict) -> Optional[Failure]:
    # Valid JSON with no entities is not an extraction; the next provider gets a turn.
    if not record.get("accepted") or record.get("entities"):
        return None
    return Failure("empty_extraction", "The response passed the schema but listed no entities.")


def _reusable(cached: dict) -> bool:
    # Reuse needs entities, or an empty answer this code version verified across providers.
    if cached.get("entities"):
        return True
    return bool(cached.get("empty")) and cached.get("policy") == POLICY_VERSION


class BackendRunner:
    def __init__(self, plan: BackendPlan, ontology, store, reports_root: Path,
                 providers: Optional[list] = None,
                 overrides: Optional[dict] = None,
                 batch_size: int = 1) -> None:
        self.plan = plan
        # What this run changed from the config, so a report can say which arm it was.
        self.overrides = overrides or {}
        # Off unless asked for on the command line: 1 is one chunk per request, as always.
        self.batch_size = batch_size
        self._batched: set = set()
        self._batch_calls = 0
        self._batches_attempted = 0
        self.ontology = ontology
        self.store = store
        self.schema = common_schema(ontology)
        self.run_id = uuid.uuid4().hex[:12]
        self.folder = Path(reports_root) / ("backend-" + self.run_id)
        self._mentions = 0
        self._node_keys: set = set()
        self._attempt_statuses: List[Optional[int]] = []
        self._disabled: Dict[str, str] = {}
        # Valid-but-empty answers held per chunk until every provider has had a turn.
        self._empties: Dict[str, tuple] = {}
        self._rejected_empty = 0
        # What each provider actually said when it refused, so a run can be explained.
        self._error_counts: Dict[str, Dict[tuple, int]] = {}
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
            store, provider.provider, plan.breaker, plan.key_prefix)
            for provider in self.providers}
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
                    "provider_codes": error.provider_codes, "error_body": error.body,
                    "error_message": error.message,
                    "usage": None, "request_seconds": None}
        except ValueError:
            return {"raw_envelope": None, "raw_text": None, "http_status": None,
                    "outcome": "request_error", "retry_after": None,
                    "usage": None, "request_seconds": None}

    @staticmethod
    def _reported_model(result: dict) -> Optional[str]:
        """The model that answered, when the response envelope names one."""
        raw = result.get("raw_envelope")
        if not isinstance(raw, str):
            return None
        try:
            envelope = json.loads(raw)
        except (ValueError, TypeError):
            return None
        if not isinstance(envelope, dict):
            return None
        name = envelope.get("model") or envelope.get("modelVersion")
        return name if isinstance(name, str) and name else None

    def _count_error(self, name: str, result: dict, failure: Failure) -> None:
        # Deduplicated per provider: one row per distinct status and message.
        message = result.get("error_message") or failure.reason
        status = result.get("http_status")
        counts = self._error_counts.setdefault(name, {})
        counts[(status, message)] = counts.get((status, message), 0) + 1

    def _error_list(self, name: str) -> List[Dict[str, Any]]:
        counts = self._error_counts.get(name, {})
        rows = []
        for (status, message), count in counts.items():
            rows.append({"http_status": status, "message": message, "count": count})
        rows.sort(key=_error_order)
        return rows

    def _stats_key(self, provider) -> str:
        return self.plan.key_prefix + ":stats:" + provider.provider

    async def _record_stats(self, provider, result: dict,
                            failure: Optional[Failure]) -> None:
        key = self._stats_key(provider)
        await self.store.hincrby(key, "calls", 1)
        if failure is None:
            await self.store.hincrby(key, "accepted", 1)
        else:
            await self.store.hincrby(key, "failures_" + failure.category, 1)
            self._count_error(provider.provider, result, failure)
        # One provider can serve several models, so the count follows the one that answered.
        served = self._reported_model(result)
        if served is not None:
            await self.store.hincrby(key + ":model:calls", served, 1)
            if failure is None:
                await self.store.hincrby(key + ":model:accepted", served, 1)
            else:
                await self.store.hincrby(key + ":model:failures",
                                         served + "|" + failure.category, 1)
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

    def _providers_left(self) -> List[str]:
        return [provider.provider for provider in self.providers
                if provider.provider not in self._disabled]

    async def _usable_providers(self) -> List[str]:
        usable = []
        for name in self._providers_left():
            state = await self.breakers[name].state()
            if state.state != circuit_breaker.OPEN:
                usable.append(name)
        return usable

    def _disable_provider(self, name: str, reason: Optional[str] = None) -> None:
        # A rejected key or model id cannot be fixed by the next chunk, so the run
        # moves on without this provider and says why in the summary.
        if name in self._disabled:
            return
        self._disabled[name] = reason or human_reason("authentication_error")
        self._log_event("provider_disabled", None, provider=name,
                        what_happened=self._disabled[name])

    async def _provider_attempts(self, provider, chunk: dict,
                                 prompt: str) -> Tuple[bool, Optional[Failure]]:
        failure: Optional[Failure] = None
        result: dict = {}
        repair: Optional[dict] = None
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
            ask = prompt
            if attempt > 0 and repair is not None:
                # A rejected answer gets the reasons and the same source text back.
                ask = repair_prompt(prompt, repair.get("problems") or [],
                                    repair.get("raw_text"))
            reserved = self._reserved_tokens(provider, ask)
            if not await budget.reserve(self.store, provider.provider, reserved,
                                        self.budgets[provider.provider],
                                        self.plan.key_prefix):
                failure = Failure("budget_exhausted",
                                  "Provider token budget is spent.")
                self._log_event("budget_exhausted", chunk["chunk_id"],
                                what_happened=human_reason("budget_exhausted"))
                # Same deferred stop as daily_cap: try the next provider first.
                return False, failure
            await self.pacers[provider.provider].acquire(reserved)
            result = await self._call(provider, ask)
            self._attempt_statuses.append(result.get("http_status"))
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
                                self.budgets[provider.provider], self.plan.key_prefix)
            record = validated_record(result.get("raw_text"), chunk, self.ontology)
            failure = classify_failure(result, record) or _empty_failure(record)
            await self._record_stats(provider, result, failure)
            if failure is None:
                await breaker.record_success()
                tokens = token_counts(result.get("usage"))
                self._stamp(record, provider, result)
                key = idempotency.result_key(self.ontology.fingerprint(), chunk,
                                             self.plan.key_prefix)
                await idempotency.store_result(self.store, key, record,
                                               self.plan.result_ttl_seconds)
                self._write_result(chunk, record, cache_hit=False,
                                   tokens=tokens, requests=attempt + 1,
                                   split=prompt_token_split(prompt, chunk["text"],
                                                            self.schema))
                return True, None
            self._log_event("attempt_failed", chunk["chunk_id"],
                            category=failure.category, reason=failure.reason,
                            http_status=result.get("http_status"),
                            provider_codes=result.get("provider_codes"),
                            retry_after=result.get("retry_after"),
                            attempt=attempt + 1,
                            finish_reason=finish_reason(result),
                            error_message=result.get("error_message"),
                            what_happened=human_reason(failure.category))
            self._record_raw_failure(chunk, provider, attempt + 1, result, failure)
            repair = record if failure.category == "schema_error" else None
            if failure.category == "empty_extraction":
                # Kept in case every provider answers empty; then it is stored as empty.
                self._stamp(record, provider, result)
                self._empties[chunk["chunk_id"]] = (record, token_counts(result.get("usage")))
            counted = failure.category in circuit_breaker.BREAKER_CATEGORIES
            state = await breaker.record_failure(counted)
            if failure.category == "authentication_error":
                # A rejected key belongs to this provider, not to the chunk.
                self._disable_provider(provider.provider)
                return False, failure
            if failure.category == "model_unavailable":
                # A rejected model id is the provider's whole run, not one chunk.
                said = result.get("error_message") or provider.model
                self._disable_provider(provider.provider,
                                       human_reason("model_unavailable") + ": " + said)
                return False, failure
            if state.state == circuit_breaker.OPEN:
                return False, failure
            if failure.category in STOP_NOW:
                return False, failure
            if not failure.retryable:
                return False, failure
        return False, failure

    def _stamp(self, record: dict, provider, result: dict) -> None:
        record.update(provider=provider.provider, model=provider.model,
                      served_model=self._served_model(result, provider.model),
                      finish_reason=finish_reason(result),
                      policy=POLICY_VERSION, run_id=self.run_id,
                      latency_seconds=result.get("request_seconds"))

    async def _store_empty(self, chunk: dict, prompt: str) -> str:
        record, tokens = self._empties.pop(chunk["chunk_id"])
        record.update(accepted=False, empty=True)
        key = idempotency.result_key(self.ontology.fingerprint(), chunk,
                                     self.plan.key_prefix)
        await idempotency.store_result(self.store, key, record, self.plan.result_ttl_seconds)
        self._log_event("stored_empty", chunk["chunk_id"], provider=record["provider"],
                        what_happened="a valid answer with no entities, kept and counted as empty")
        self._write_result(chunk, record, cache_hit=False, tokens=tokens, requests=1,
                           split=prompt_token_split(prompt, chunk["text"], self.schema))
        return "empty"

    def _record_raw_failure(self, chunk: dict, provider, attempt: int,
                            result: dict, failure: Failure) -> None:
        # The failed body is the only evidence of why the answer was rejected, and
        # it is never kept in Redis, so the run folder holds it for review.
        line = {"at": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id,
                "chunk_id": chunk["chunk_id"], "provider": provider.provider,
                "model": provider.model, "attempt": attempt,
                "category": failure.category, "reason": failure.reason,
                "http_status": result.get("http_status"),
                "outcome": result.get("outcome"),
                "finish_reason": finish_reason(result),
                "provider_codes": result.get("provider_codes"),
                "error_body": _short(result.get("error_body")),
                "raw_envelope": _short(result.get("raw_envelope")),
                "raw_text": _short(result.get("raw_text"))}
        with (self.folder / "raw-failures.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")

    def _set_aside(self, chunk: dict, cached: dict) -> None:
        # The key is overwritten by the re-extraction, so the old value is kept in this run's folder.
        self._rejected_empty += 1
        reason = "empty cached record not marked verified-empty by " + POLICY_VERSION
        line = {"at": datetime.now(timezone.utc).isoformat(), "run_id_now": self.run_id,
                "chunk_id": chunk["chunk_id"], "reason": reason,
                "provider": cached.get("provider"), "served_model": cached.get("served_model"),
                "run_id": cached.get("run_id"), "schema_pass": cached.get("schema_pass"),
                "problems": cached.get("problems"), "raw_text": cached.get("raw_text")}
        with (self.folder / "superseded_cache.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        self._log_event("cache_rejected_empty", chunk["chunk_id"], what_happened=reason)

    async def _dead_letter(self, chunk: dict, category: str) -> None:
        entry = {"run_id": self.run_id,
                 "chunk_id": chunk["chunk_id"],
                 "category": category,
                 "what_happened": human_reason(category),
                 "policy": POLICY_VERSION,
                 "at": datetime.now(timezone.utc).isoformat()}
        body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        await self.store.rpush(dlq_key(self.plan.key_prefix), body)
        self._log_event("dead_lettered", chunk["chunk_id"], category=category)
        with (self.folder / "dead-letter.jsonl").open("a", encoding="utf-8") as out:
            out.write(body + "\n")

    async def _take_daily_request(self, provider) -> bool:
        """Count one request against today's UTC cap; False once the cap is used up."""
        cap = self.daily_caps.get(provider.provider)
        if cap is None:
            return True
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        used = await self.store.incr(self.plan.key_prefix + ":daily:"
                                     + provider.provider + ":" + day)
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
                      requests: Optional[int] = None,
                      split: Optional[dict] = None) -> None:
        self._count_nodes(record)
        if cache_hit:
            reused = "not applicable (reused from cache)"
            shown_input = shown_output = shown_fixed = shown_chunk = reused
            shown_requests = 0
        else:
            tokens = tokens or {}
            split = split or {}
            no_usage = "unavailable (provider did not report)"
            no_split = "unavailable (prompt could not be split)"
            shown_input = _shown(tokens.get("input"), no_usage)
            shown_output = _shown(tokens.get("output"), no_usage)
            shown_fixed = _shown(split.get("prompt_fixed_tokens"), no_split)
            shown_chunk = _shown(split.get("chunk_text_tokens"), no_split)
            shown_requests = requests
        line = {"run_id": self.run_id, "chunk_id": chunk["chunk_id"],
                "cache_hit": cache_hit, "accepted": record.get("accepted"),
                "empty": bool(record.get("empty")),
                "provider": record.get("provider"),
                "model": record.get("model"),
                "served_model": record.get("served_model", "unavailable (no successful response)"),
                "finish_reason": _shown(record.get("finish_reason"), "unavailable (not reported)"),
                "requests": shown_requests,
                "prompt_fixed_tokens": shown_fixed,
                "chunk_text_tokens": shown_chunk,
                "token_estimate_basis": TOKEN_SPLIT_BASIS,
                "input_tokens": shown_input,
                "output_tokens": shown_output,
                "entities": len(record.get("entities", [])),
                "relationships": len(record.get("relationships", []))}
        with (self.folder / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")

    async def _run_stop(self, last_failure: Optional[Failure],
                        blocked_providers: set) -> Optional[Failure]:
        # The run ends only when nothing is left that could take the next chunk.
        if not self._providers_left():
            reasons = sorted(set(self._disabled.values()))
            stopped = "authentication_error"
            for reason in reasons:
                if "model" in reason:
                    stopped = "model_unavailable"
            return Failure(stopped, "Every provider was disabled: " + "; ".join(reasons))
        if not await self._usable_providers():
            return Failure("no_provider_available",
                           "Every provider is cooling down or was disabled.")
        if (last_failure is not None
                and last_failure.category in RUN_STOP_CATEGORIES
                and set(self._providers_left()) <= blocked_providers):
            return last_failure
        return None

    async def _extract_with_retries(self, chunk: dict) -> str:
        prompt = build_prompt(chunk, self.ontology,
                              section_aware=self.plan.section_aware)
        last_failure: Optional[Failure] = None
        blocked_providers: set = set()
        self._empties.pop(chunk["chunk_id"], None)
        for provider in self.providers:
            if provider.provider in self._disabled:
                continue
            decision = await self.breakers[provider.provider].allow_request()
            if decision == "deny":
                continue
            accepted, failure = await self._provider_attempts(provider, chunk, prompt)
            if accepted:
                self._empties.pop(chunk["chunk_id"], None)
                return "accepted"
            last_failure = failure
            if failure is not None and failure.category in RUN_STOP_CATEGORIES:
                blocked_providers.add(provider.provider)
        if self._stop_failure is None:
            self._stop_failure = await self._run_stop(last_failure, blocked_providers)
        # A chunk stopped by a run-level condition is not dead-lettered: it
        # needs no review, only the next launch. Chunk-specific failures
        # (schema, safety, truncation) still dead-letter for her review.
        if self._stop_failure is not None and (
                last_failure is None
                or last_failure.category in WAITING_CATEGORIES
                or last_failure.category in circuit_breaker.BREAKER_CATEGORIES):
            return "remaining"
        if chunk["chunk_id"] in self._empties:
            return await self._store_empty(chunk, prompt)
        category = last_failure.category if last_failure else "no_provider_available"
        await self._dead_letter(chunk, category)
        return "dead_lettered"

    async def process_chunk(self, chunk: dict) -> str:
        version = self.ontology.fingerprint()
        key = idempotency.result_key(version, chunk, self.plan.key_prefix)
        cached = await idempotency.read_result(self.store, key)
        if cached is not None and _reusable(cached):
            self._write_result(chunk, cached, cache_hit=True)
            if chunk["chunk_id"] in self._batched:
                return "batched"
            return "empty" if cached.get("empty") else "cached"
        if cached is not None:
            self._set_aside(chunk, cached)
        lock = idempotency.lock_key(version, chunk, self.plan.key_prefix)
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

    async def _model_stats(self, provider) -> Dict[str, Any]:
        # Per served model, because a provider with fallbacks answers as more than one.
        key = self._stats_key(provider)
        calls = await self.store.hgetall(key + ":model:calls")
        accepted = await self.store.hgetall(key + ":model:accepted")
        failures = await self.store.hgetall(key + ":model:failures")
        models: Dict[str, Any] = {}
        for name, count in calls.items():
            models[name] = {"calls": int(count), "accepted": int(accepted.get(name, 0)),
                            "failures": {}}
        for field, count in failures.items():
            name, _, category = field.partition("|")
            models.setdefault(name, {"calls": 0, "accepted": 0, "failures": {}})
            models[name]["failures"][category] = int(count)
        return models

    async def _provider_summary(self, provider) -> Dict[str, Any]:
        raw = await self.store.hgetall(self._stats_key(provider))
        numbers = {name: int(value) for name, value in raw.items()}
        failures = {name.replace("failures_", ""): value
                    for name, value in numbers.items() if name.startswith("failures_")}
        return {"provider": provider.provider, "model": provider.model,
                "calls": numbers.get("calls", 0),
                "accepted": numbers.get("accepted", 0),
                "failures": failures,
                "models": await self._model_stats(provider),
                "errors": self._error_list(provider.provider),
                "input_tokens": numbers.get("input_tokens"),
                "output_tokens": numbers.get("output_tokens"),
                "token_budget_used": await budget.used(self.store, provider.provider,
                                                       self.plan.key_prefix),
                "token_budget": self.budgets[provider.provider],
                "spend_usd": "not measured by this runner; token counts are measured",
                "disabled": self._disabled.get(provider.provider),
                "breaker": (await self.breakers[provider.provider].state()).state}

    async def _quality(self, chunks: List[dict]) -> Dict[str, Any]:
        # Label-free metrics are reported now; precision and recall wait for her reviewed labels.
        labels: Dict[str, Any] = {}
        label_status = "no labels_path in configs/backend.yaml"
        if self.plan.labels_path is not None:
            path = Path(self.plan.labels_path)
            if path.exists():
                labels = json.loads(path.read_text(encoding="utf-8"))
                label_status = "labels file loaded; only chunks marked reviewed are scored"
            else:
                label_status = "labels file not found: " + str(path)
        version = self.ontology.fingerprint()
        observations = {}
        for chunk in chunks:
            record = await idempotency.read_result(
                self.store, idempotency.result_key(version, chunk, self.plan.key_prefix))
            if record is not None:
                observations[chunk["chunk_id"]] = record
        texts = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
        try:
            from app.evaluation.extraction_benchmark import benchmark
            report = benchmark(texts, observations, labels=labels,
                               expanded_contract=True, ontology=self.ontology,
                               submission_attempts=self._attempt_statuses or None)
        except ValueError as error:
            return {"status": "not scored", "reason": str(error),
                    "labels": {"status": label_status}}
        report["labels"] = {"status": label_status,
                            "reviewed_chunks": report["coverage"]["reviewed_labels"]}
        if report["coverage"]["reviewed_labels"]:
            report["status"] = "scored against reviewed labels"
        else:
            report["status"] = "label-free metrics only; precision and recall need labels"
        return report

    def _token_totals(self) -> Dict[str, Any]:
        # Per-run token split from this run's results.jsonl; the fixed/chunk split is estimated.
        path = self.folder / "results.jsonl"
        if not path.exists():
            return {"status": "not measured", "reason": "no results.jsonl for this run"}
        names = ("prompt_fixed_tokens", "chunk_text_tokens", "input_tokens", "output_tokens")
        totals: Dict[str, Any] = {"chunks": 0}
        for name in names:
            totals[name] = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("cache_hit"):
                continue
            totals["chunks"] += 1
            for name in names:
                value = row.get(name)
                if isinstance(value, int):
                    totals[name] += value
        if not totals["chunks"]:
            return {"status": "not measured", "reason": "no request was sent in this run"}
        totals["per_chunk"] = {name: round(totals[name] / totals["chunks"], 1)
                               for name in names}
        totals["status"] = "token counts are measured; the fixed/chunk split is estimated"
        totals["estimate_basis"] = TOKEN_SPLIT_BASIS
        return totals

    async def _summary(self, chunks: List[dict], outcomes: Dict[str, int],
                       wall_seconds: float) -> Dict[str, Any]:
        providers = [await self._provider_summary(provider)
                     for provider in self.providers]
        return {"run_id": self.run_id,
                "policy": POLICY_VERSION,
                "chunks_selected": len(chunks),
                "outcomes": outcomes,
                "cache_rejected_empty": self._rejected_empty,
                "stopped_early": ({"category": self._stop_failure.category,
                                   "reason": self._stop_failure.reason,
                                   "what_happened": human_reason(self._stop_failure.category)}
                                  if self._stop_failure is not None else None),
                "chunks_per_request": 1,
                "graph_nodes": {"entity_mentions": self._mentions,
                                "unique_nodes": len(self._node_keys),
                                "duplicates_merged": self._mentions - len(self._node_keys),
                                "rule": "same normalized name (casefold, single spaces) and type is one node"},
                "events_file": str(self.folder / "events.jsonl"),
                "token_accounting": self._token_totals(),
                "quality": await self._quality(chunks),
                "dead_lettered_waiting_review": await self.store.llen(
                    dlq_key(self.plan.key_prefix)),
                "dead_letter_queue": dlq_key(self.plan.key_prefix),
                "key_prefix": self.plan.key_prefix,
                "section_aware": self.plan.section_aware,
                "overrides": self.overrides,
                "batching": {"batch_size": self.batch_size,
                             "batches_attempted": self._batches_attempted,
                             "requests_used": self._batch_calls,
                             "chunks_filled_by_batch": len(self._batched),
                             "note": "A batch only saves calls; every chunk it does not fill "
                                     "still goes through the single-chunk path."},
                "wall_seconds": round(wall_seconds, 2),
                "chunks_per_minute": (round(len(chunks) / (wall_seconds / 60), 1)
                                      if wall_seconds > 0 else "unavailable"),
                "providers": providers,
                "reports_folder": str(self.folder),
                "measured": "calls, tokens and wall time are measured from this run",
                "not_measured": "spend is not measured; accuracy is not measured here"}

    async def _prefetch_in_batches(self, chunks: List[dict]) -> None:
        """Ask for several chunks per request first; anything short falls back later.

        A batch only ever saves calls. A chunk that comes back missing, duplicated
        or invalid is left without a result, so the normal single-chunk path below
        picks it up with the usual retries, repair and fallback.
        """
        version = self.ontology.fingerprint()
        pending = []
        for chunk in chunks:
            key = idempotency.result_key(version, chunk, self.plan.key_prefix)
            if await idempotency.read_result(self.store, key) is None:
                pending.append(chunk)
        for start in range(0, len(pending), self.batch_size):
            if self._stop_failure is not None:
                return
            group = pending[start:start + self.batch_size]
            if len(group) < 2:
                continue
            await self._one_batch(group)

    async def _one_batch(self, group: List[dict]) -> None:
        ids = [chunk["chunk_id"] for chunk in group]
        prompt = build_batch_prompt(group, self.ontology, self.plan.section_aware)
        self._batches_attempted += 1
        for provider in self.providers:
            if provider.provider in self._disabled:
                continue
            if (await self.breakers[provider.provider].allow_request()) == "deny":
                continue
            if not await self._take_daily_request(provider):
                return
            self._batch_calls += 1
            result = await self._call(provider, prompt)
            # A batch answer is judged per chunk below, so only the transport and
            # the envelope are judged here.
            failure = transport_failure(result) or envelope_failure(result)
            if failure is not None:
                self._record_stats(provider, result, failure)
                self._record_raw_failure(group[0], provider, 1, result, failure)
                if failure.category in ("authentication_error", "model_unavailable"):
                    self._disable_provider(provider.provider, human_reason(failure.category))
                continue
            answers, problems = split_batch_results(result.get("raw_text"), ids)
            for problem in problems:
                self._log_event("batch_problem", None, provider=provider.provider,
                                what_happened=problem)
            filled = 0
            for chunk in group:
                raw = answers.get(chunk["chunk_id"])
                if raw is None:
                    continue
                record = validated_record(raw, chunk, self.ontology)
                if not record.get("accepted"):
                    continue
                self._stamp(record, provider, result)
                key = idempotency.result_key(self.ontology.fingerprint(), chunk,
                                             self.plan.key_prefix)
                await idempotency.store_result(self.store, key, record,
                                               self.plan.result_ttl_seconds)
                self._batched.add(chunk["chunk_id"])
                filled += 1
            await self.breakers[provider.provider].record_success()
            self._log_event("batch_answered", None, provider=provider.provider,
                            chunks=len(group), filled=filled)
            if filled:
                return

    async def run(self, chunks: List[dict]) -> Dict[str, Any]:
        await self.preflight()
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "events.jsonl").touch()
        queue: asyncio.Queue = asyncio.Queue()
        for chunk in chunks:
            queue.put_nowait(chunk)
        outcomes = {"accepted": 0, "cached": 0, "empty": 0, "locked": 0,
                    "dead_lettered": 0, "remaining": 0, "batched": 0}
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

        if self.batch_size > 1:
            await self._prefetch_in_batches(chunks)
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
