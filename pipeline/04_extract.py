"""Stage 04: extract entities and relationships from the filtered chunks.

Reuses the tested extraction backend unchanged: the three-provider chain
(Gemini, then OpenRouter, then Groq), per-provider pacing and daily caps, the
circuit breaker, one repair attempt after a schema failure, the result cache and
the dead-letter queue. This stage adds what a run needs to be judged and traced:
a cache key that names the text, the prompt and the models; a local cache when
Redis is not running; metadata on every record; and a run report that counts
schema errors by reason, tokens per provider and per stage, rate-limit waiting
and every defined edge case.

Run:  python pipeline/04_extract.py
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import redis.asyncio as aioredis

from app.evaluation.extraction_benchmark import identity
from app.extraction import idempotency
from app.extraction.backend_config import (BackendConfigError, BackendPlan,
                                           check_chunk_count, check_key_prefix,
                                           load_backend_config)
from app.extraction.backend_runner import BackendRunner
from app.extraction.pacer import Pacer
from app.extraction.pipeline import PROMPT_VERSION, common_schema, validated_record
from app.graph.ontology import Ontology, OntologyError, load_ontology
from pipeline import cache, support

CONFIG_PATH = support.REPO_ROOT / "configs" / "backend.yaml"
ONTOLOGY_PATH = support.REPO_ROOT / "configs" / "ontology.json"
CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks_kept.jsonl"
RECORDS_PATH = support.DATA_DIR / "extraction" / "records.jsonl"
RUN_REPORT_PATH = support.DATA_DIR / "extraction" / "run_report.json"
SMOKE_REPORT_PATH = support.DATA_DIR / "extraction" / "smoke_report.json"
LOCAL_CACHE_PATH = support.DATA_DIR / "cache" / "local-cache.jsonl"
REPORTS_ROOT = support.REPORTS_DIR / "extraction"
PROMPT_SOURCE = "app/extraction/pipeline.py, build_prompt(), prompt version " + PROMPT_VERSION
MIN_RECORDED_WAIT_SECONDS = 0.05
MAX_LISTED_CHUNKS = 200
RAW_TEXT_LIMIT = 20000


class WaitedPacer:
    """Times one provider's pacing wait so the run can report time spent waiting.

    The tested runner builds and owns its pacers; wrapping the instance keeps
    that file untouched and still lets this stage total the waiting.
    """

    def __init__(self, pacer: Pacer) -> None:
        self.pacer = pacer
        self.waits: List[float] = []

    async def acquire(self, reserved_tokens: int) -> None:
        """Wait inside the provider's own window, and keep how long that took."""
        started = time.monotonic()
        await self.pacer.acquire(reserved_tokens)
        waited = time.monotonic() - started
        if waited >= MIN_RECORDED_WAIT_SECONDS:
            self.waits.append(round(waited, 3))


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Three flags: how many chunks, chunks per request, and the cache backend."""
    parser = argparse.ArgumentParser(description="Extract entities and relationships from the chunks.")
    parser.add_argument("--chunks", type=int, default=0,
                        help="send at most this many chunks (0 means every kept chunk); "
                             "--chunks 20 is the documented smoke run")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="chunks per request; 1 is one chunk per request")
    parser.add_argument("--local-cache", action="store_true",
                        help="skip Redis and use the local cache file, for a machine without it")
    return parser.parse_args(argv)


def read_chunks(limit: int) -> List[dict]:
    """The chunks stage 03 kept, in file order, optionally capped."""
    chunks = support.read_jsonl(CHUNKS_PATH)
    if limit > 0:
        return chunks[:limit]
    return chunks


def model_ids(plan: BackendPlan) -> List[str]:
    """Every model id in the chain, primary first, so the cache key names all of them."""
    ids: List[str] = []
    for item in plan.providers:
        ids.append(item.provider + "/" + item.model)
        for fallback in item.fallback_models:
            ids.append(item.provider + "/" + fallback)
    return ids


def plan_for_run(config: Dict[str, Any]) -> Tuple[BackendPlan, Dict[str, Any]]:
    """The backend config with this pipeline's own cache prefix, chunk count and no labels."""
    plan = load_backend_config(CONFIG_PATH)
    settings = config["extraction"]
    ids = model_ids(plan)
    prefix = cache.cache_prefix(check_key_prefix(settings["key_prefix"]), PROMPT_VERSION, ids)
    prefix = check_key_prefix(prefix)
    chunk_count = check_chunk_count(settings["chunk_count"])
    changes = {"key_prefix": prefix, "chunk_count": chunk_count,
               "section_aware": bool(settings["section_aware"]), "labels_path": None}
    overrides = {"key_prefix": prefix, "chunk_count": chunk_count,
                 "section_aware": changes["section_aware"],
                 "labels_path": "none: this pipeline never reads an older run's labels"}
    return replace(plan, **changes), overrides


def attach_wait_recorders(runner: BackendRunner) -> Dict[str, WaitedPacer]:
    """Replace each provider's pacer with a timing wrapper around the same pacer."""
    recorders: Dict[str, WaitedPacer] = {}
    for name in list(runner.pacers.keys()):
        recorder = WaitedPacer(runner.pacers[name])
        runner.pacers[name] = recorder
        recorders[name] = recorder
    return recorders


def result_rows(folder: Path) -> Dict[str, dict]:
    """Per-chunk token and cache facts from the run folder, keyed by chunk id."""
    rows: Dict[str, dict] = {}
    for row in support.read_jsonl(folder / "results.jsonl"):
        rows[row["chunk_id"]] = row
    return rows


def token_of(row: Optional[dict], name: str) -> Optional[int]:
    """One measured token count, or nothing when the provider did not report it."""
    if row is None:
        return None
    value = row.get(name)
    if isinstance(value, int):
        return value
    return None


def company_lookup(companies: List[dict]) -> Dict[str, str]:
    """ticker -> company name, from the corpus config."""
    names: Dict[str, str] = {}
    for company in companies:
        names[company["ticker"]] = company["name"]
    return names


def company_of_chunk(chunk: dict, names: Dict[str, str]) -> Tuple[Optional[str], str]:
    """The company name for one chunk, and whether it came from the config or from the ticker.

    A corpus selected from an existing chunks file can hold tickers the fetched
    corpus config never named, so the ticker itself is the honest fallback.
    """
    ticker = chunk.get("ticker")
    if not ticker:
        return None, "no ticker on the chunk"
    if ticker in names:
        return names[ticker], "corpus.json"
    return str(ticker), "ticker"


async def collect_records(store: Any, chunks: List[dict], ontology: Ontology, plan: BackendPlan,
                          folder: Path, companies: List[dict]) -> List[dict]:
    """Every saved result for these chunks, with the metadata that traces it back to its run.

    A chunk with no stored result was dead-lettered or never started, so it is
    absent here on purpose instead of appearing as an empty success.
    """
    version = ontology.fingerprint()
    ids = model_ids(plan)
    names = company_lookup(companies)
    rows_by_chunk = result_rows(folder)
    collected_at = datetime.now(timezone.utc).isoformat()
    rows: List[dict] = []
    for chunk in chunks:
        key = idempotency.result_key(version, chunk, plan.key_prefix)
        record = await idempotency.read_result(store, key)
        if record is None:
            continue
        measured = rows_by_chunk.get(chunk["chunk_id"])
        company_name, company_source = company_of_chunk(chunk, names)
        rows.append({"chunk_id": chunk["chunk_id"],
                     "source_hash": identity(chunk["text"]),
                     "cache_key": cache.cache_key(chunk["text"], PROMPT_VERSION, ids),
                     "company": chunk.get("ticker"),
                     "company_name": company_name,
                     "company_name_source": company_source,
                     "form": chunk.get("form"),
                     "period": chunk.get("period"),
                     "section": chunk.get("item_id"),
                     "accession": chunk.get("accession"),
                     "filed": chunk.get("filed"),
                     "accepted": bool(record.get("accepted")),
                     "empty": bool(record.get("empty")),
                     "entities": record.get("entities") or [],
                     "relationships": record.get("relationships") or [],
                     "held_relationships": record.get("held_relationships") or [],
                     "provider": record.get("provider"),
                     "model": record.get("model"),
                     "served_model": record.get("served_model"),
                     "input_tokens": token_of(measured, "input_tokens"),
                     "output_tokens": token_of(measured, "output_tokens"),
                     "latency_seconds": record.get("latency_seconds"),
                     "extracted_at": collected_at,
                     "run_id": record.get("run_id"),
                     "problems": record.get("problems") or [],
                     "raw_text": record.get("raw_text")})
    return rows


def read_run_file(folder: Path, name: str) -> List[dict]:
    """One of the runner's own JSON-lines files, or no rows when it never wrote one."""
    return support.read_jsonl(folder / name)


def attempts_in(results: List[dict]) -> int:
    """Stored answers this run produced, cache hits excluded; one per successful request."""
    total = 0
    for row in results:
        if row.get("cache_hit"):
            continue
        total = total + 1
    return total


def attempt_counts(events: List[dict], results: List[dict]) -> Tuple[int, int]:
    """Total attempts and failed attempts, so the schema error rate has a real denominator.

    The runner logs every failed attempt and writes one row for every stored
    answer, so a request either failed (logged) or produced a row. Counting both
    keeps dead-lettered chunks in the denominator instead of losing them.
    """
    failed = 0
    for event in events:
        if event.get("event") == "attempt_failed":
            failed = failed + 1
    return failed + attempts_in(results), failed


def problem_counts(failures: List[dict], chunks_by_id: Dict[str, dict],
                   ontology: Ontology) -> Dict[str, Any]:
    """Re-read each rejected answer offline and count why validation refused it.

    The saved raw answer is the evidence; re-checking it costs no request.
    """
    counts: Dict[str, int] = {}
    affected = set()
    unreadable = 0
    wrong_chunk_id = 0
    for failure in failures:
        chunk = chunks_by_id.get(failure.get("chunk_id"))
        if chunk is None:
            continue
        record = validated_record(failure.get("raw_text"), chunk, ontology)
        problems = record.get("problems") or ["no problem text recorded"]
        affected.add(failure["chunk_id"])
        for problem in problems:
            counts[problem] = counts.get(problem, 0) + 1
            if "wrong source chunk ID" in problem:
                wrong_chunk_id = wrong_chunk_id + 1
            if problem.startswith("raw response failed") or problem.startswith("the answer could not be read"):
                unreadable = unreadable + 1
    rows = []
    for problem in counts:
        rows.append({"problem": problem, "count": counts[problem],
                     "chunks": counts[problem]})
    rows.sort(key=problem_order)
    return {"by_problem": rows, "chunks_affected": len(affected),
            "unreadable_answers": unreadable, "wrong_chunk_id_answers": wrong_chunk_id}


def problem_order(row: Dict[str, Any]) -> Tuple[int, str]:
    """Most frequent first, then alphabetical, so the table is stable between runs."""
    return (-row["count"], row["problem"])


def schema_findings(folder: Path, events: List[dict], results: List[dict], records: List[dict],
                    chunks_by_id: Dict[str, dict], ontology: Ontology) -> Dict[str, Any]:
    """Schema error rate, why each one failed, and how many were fixed by the repair attempt."""
    failures = read_run_file(folder, "raw-failures.jsonl")
    schema_failures = []
    for failure in failures:
        if failure.get("category") == "schema_error":
            schema_failures.append(failure)
    findings = problem_counts(schema_failures, chunks_by_id, ontology)
    attempts, failed_attempts = attempt_counts(events, results)
    schema_attempts = 0
    for event in events:
        if event.get("event") == "attempt_failed" and event.get("category") == "schema_error":
            schema_attempts = schema_attempts + 1
    schema_chunks = set()
    for failure in schema_failures:
        schema_chunks.add(failure.get("chunk_id"))
    accepted_chunks = set()
    for record in records:
        if record["accepted"]:
            accepted_chunks.add(record["chunk_id"])
    repaired = len(schema_chunks & accepted_chunks)
    rate = None
    if attempts > 0:
        rate = round(schema_attempts / attempts, 4)
    repair_rate = None
    if schema_chunks:
        repair_rate = round(repaired / len(schema_chunks), 4)
    findings.update({"attempts": attempts, "failed_attempts": failed_attempts,
                     "schema_error_attempts": schema_attempts,
                     "schema_error_rate": rate, "chunks_with_a_schema_error": len(schema_chunks),
                     "chunks_repaired_after_one_retry": repaired,
                     "repair_rate": repair_rate,
                     "chunk_ids": sorted(schema_chunks)[:MAX_LISTED_CHUNKS],
                     "chunk_ids_truncated": len(schema_chunks) > MAX_LISTED_CHUNKS,
                     "raw_text_kept_up_to_characters": RAW_TEXT_LIMIT,
                     "basis": "every attempt is either a logged failure in events.jsonl or a "
                              "stored answer in results.jsonl; reasons are re-checked offline "
                              "from the raw answer saved in raw-failures.jsonl"})
    return findings


# Each stage and whether it can spend tokens, so the table has no silent gap.
STAGE_NOTES = [("01_fetch_filings", "no model calls"),
               ("02_chunk_filings", "no model calls"),
               ("03_filter_boilerplate", "no model calls"),
               ("04_extract", "the only stage that calls a model"),
               ("05_verify_extraction", "no model calls"),
               ("06_resolve_entities", "no model calls"),
               ("07_build_graph", "no model calls"),
               ("08_evaluate", "no model calls")]


def token_findings(summary: Dict[str, Any], results: List[dict]) -> Dict[str, Any]:
    """Input and output tokens per provider, and the per-chunk average a bigger run is priced from."""
    by_provider = []
    total_calls = 0
    total_input = 0
    total_output = 0
    for provider in summary["providers"]:
        calls = provider.get("calls") or 0
        input_tokens = provider.get("input_tokens")
        output_tokens = provider.get("output_tokens")
        total_calls = total_calls + calls
        if isinstance(input_tokens, int):
            total_input = total_input + input_tokens
        if isinstance(output_tokens, int):
            total_output = total_output + output_tokens
        by_provider.append({"provider": provider["provider"], "model": provider["model"],
                            "calls": calls, "accepted": provider.get("accepted"),
                            "input_tokens": input_tokens, "output_tokens": output_tokens,
                            "input_tokens_per_call": per_call(input_tokens, calls),
                            "output_tokens_per_call": per_call(output_tokens, calls)})
    accounting = summary.get("token_accounting") or {}
    by_stage = []
    for name, note in STAGE_NOTES:
        row = {"stage": name, "note": note, "model_calls": 0,
               "input_tokens": 0, "output_tokens": 0}
        if name == "04_extract":
            row.update(model_calls=total_calls, input_tokens=total_input,
                       output_tokens=total_output)
        by_stage.append(row)
    cached_chunks = 0
    for row in results:
        if row.get("cache_hit"):
            cached_chunks = cached_chunks + 1
    return {"by_stage": by_stage, "by_provider": by_provider,
            "per_chunk_average": accounting.get("per_chunk"),
            "per_chunk_average_status": accounting.get("status"),
            "this_run": {"requests": attempts_in(results),
                         "chunks_reused_from_cache": cached_chunks},
            "basis": "by_provider counts every call made under this cache prefix, so a resumed run "
                     "reports the whole corpus rather than one sitting; per_chunk_average comes from "
                     "this run's results.jsonl and excludes cache hits; the prompt/chunk split is an "
                     "estimate at four characters per token"}


def per_call(tokens: Optional[int], calls: int) -> Optional[float]:
    """Average tokens per call, or nothing when the provider never reported usage."""
    if not isinstance(tokens, int) or calls <= 0:
        return None
    return round(tokens / calls, 1)


def rate_limit_findings(waits: Dict[str, WaitedPacer], summary: Dict[str, Any],
                        events: List[dict]) -> Dict[str, Any]:
    """Waiting per provider, plus a daily cap reported as a stop with a reason."""
    rows = []
    total_wait = 0.0
    for name in sorted(waits):
        recorder = waits[name]
        seconds = round(sum(recorder.waits), 2)
        total_wait = total_wait + seconds
        longest = 0.0
        if recorder.waits:
            longest = max(recorder.waits)
        rows.append({"provider": name, "waits": len(recorder.waits),
                     "total_seconds": seconds, "longest_seconds": longest})
    cap_events = []
    for event in events:
        if event.get("event") == "daily_cap":
            cap_events.append({"chunk_id": event.get("chunk_id"), "cap": event.get("cap")})
    stopped = summary.get("stopped_early")
    return {"by_provider": rows, "total_wait_seconds": round(total_wait, 2),
            "daily_cap_hits": cap_events,
            "stopped_early": stopped,
            "basis": "a pacing wait is time spent inside the provider's own RPM or TPM window; "
                     "a daily cap stops the run with a reason instead of failing the chunk"}


def disabled_providers(events: List[dict]) -> List[Dict[str, Any]]:
    """Providers dropped for the rest of the run, with the reason they gave."""
    rows = []
    for event in events:
        if event.get("event") == "provider_disabled":
            rows.append({"provider": event.get("provider"),
                         "reason": event.get("what_happened")})
    return rows


def edge_case_findings(summary: Dict[str, Any], events: List[dict],
                       schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every defined edge case with its outcome and the count this run produced."""
    outcomes = summary["outcomes"]
    disabled = disabled_providers(events)
    model_rejections = 0
    for row in disabled:
        reason = str(row.get("reason") or "")
        if "model" in reason:
            model_rejections = model_rejections + 1
    rows = [
        {"case": "a chunk that produces valid but empty output",
         "outcome": "stored as empty, counted separately, never dead-lettered",
         "count": outcomes.get("empty", 0)},
        {"case": "a duplicate result for the same chunk",
         "outcome": "a cache lock lets one writer through; the second is skipped as locked",
         "count": outcomes.get("locked", 0)},
        {"case": "a result whose chunk id is not in the request",
         "outcome": "refused by the source_chunk_id check and counted as a schema error",
         "count": schema["wrong_chunk_id_answers"]},
        {"case": "a provider returning 200 with unparseable JSON",
         "outcome": "schema error, one repair attempt with the validation message, then the next provider",
         "count": schema["unreadable_answers"]},
        {"case": "a provider that rejects the model id",
         "outcome": "that provider is dropped for the rest of the run and the reason is reported",
         "count": model_rejections},
        {"case": "a daily cap reached mid-run",
         "outcome": "stop with a reason, finished chunks saved, unstarted chunks wait for the next run",
         "count": outcomes.get("remaining", 0)},
        {"case": "a partial batch",
         "outcome": "the batch fills what it can; every unfilled chunk goes through the single-chunk path",
         "count": outcomes.get("batched", 0)},
        {"case": "a cache hit, or a resumed run",
         "outcome": "a chunk with a stored result is reused and never sent again",
         "count": outcomes.get("cached", 0)},
    ]
    return rows


def cache_findings(results: List[dict], plan: BackendPlan, backend: str) -> Dict[str, Any]:
    """Hits, misses and the exact basis of the key, so a stale answer cannot hide."""
    hits = 0
    for row in results:
        if row.get("cache_hit"):
            hits = hits + 1
    return {"backend": backend, "prefix": plan.key_prefix,
            "prompt_version": PROMPT_VERSION, "models": model_ids(plan),
            "hits": hits, "misses": len(results) - hits,
            "key_basis": "the runner's result key is SHA-256 over the chunk text and the ontology "
                         "version, under this prefix; the prefix carries the prompt version and a "
                         "fingerprint of the model chain, so changing either one changes the key",
            "local_cache_file": support.repo_path(LOCAL_CACHE_PATH)}


def type_closure(ontology: Ontology, schema: Dict[str, Any],
                 schema_findings: Dict[str, Any]) -> Dict[str, Any]:
    """Proof that the schema the model answers into allows only the ontology's own types."""
    definitions = schema.get("$defs") or {}
    entity_properties = definitions.get("EntityExtraction", {}).get("properties", {})
    relation_properties = definitions.get("RelationshipExtraction", {}).get("properties", {})
    entity_enum = entity_properties.get("entity_type", {}).get("enum") or []
    relation_enum = relation_properties.get("relationship_type", {}).get("enum") or []
    closed = (set(entity_enum) == set(ontology.entity_types)
              and set(relation_enum) == set(ontology.relations))
    out_of_set = 0
    for row in schema_findings.get("by_problem") or []:
        if "outside the fixed ontology" in row["problem"]:
            out_of_set = out_of_set + row["count"]
    return {"closed": closed,
            "entity_types": list(entity_enum),
            "relationship_types": list(relation_enum),
            "enforced_by": "the JSON schema sent with every request and the local Pydantic "
                           "contract, both built from configs/ontology.json",
            "rejected_out_of_set_attempts": out_of_set,
            "note": "an invented type fails validation and never becomes a node; stage 05 also "
                    "maps near misses onto these labels and records every mapping"}


def smoke_verdict(report: Dict[str, Any]) -> Dict[str, Any]:
    """Whether the chunks that came back were clean enough to spend quota on the whole corpus."""
    sent = report["chunks"]["selected"]
    valid = report["chunks"]["accepted"]
    schema_rate = report["schema_errors"]["schema_error_rate"]
    tokens_in = 0
    tokens_out = 0
    for row in report["tokens"]["by_provider"]:
        if isinstance(row["input_tokens"], int):
            tokens_in = tokens_in + row["input_tokens"]
        if isinstance(row["output_tokens"], int):
            tokens_out = tokens_out + row["output_tokens"]
    reasons = []
    if valid < sent:
        reasons.append(str(sent - valid) + " of " + str(sent) + " chunks produced no valid record")
    if schema_rate != 0:
        reasons.append("the schema error rate is " + str(schema_rate) + ", not zero")
    if report["disabled_providers"]:
        reasons.append("a provider was dropped during the run")
    return {"chunks_sent": sent, "valid_records": valid,
            "schema_error_rate": schema_rate,
            "input_tokens": tokens_in, "output_tokens": tokens_out,
            "tokens_total": tokens_in + tokens_out,
            "safe_to_proceed": not reasons, "reasons_to_wait": reasons,
            "basis": "measured from this smoke run only; a clean twenty says the schema holds, "
                     "not that the extraction is accurate"}


def provider_findings(plan: BackendPlan) -> Dict[str, Any]:
    """The chain in the order it is tried, and whether it can spend money."""
    rows = []
    for item in plan.providers:
        rows.append({"provider": item.provider, "model": item.model,
                     "fallback_models": list(item.fallback_models),
                     "rpm": item.rpm, "daily_request_cap": item.daily_request_cap,
                     "max_output_tokens": item.max_output_tokens})
    return {"order": [item.provider for item in plan.providers], "providers": rows,
            "allow_paid": plan.allow_paid,
            "free_tier_only": plan.allow_paid is False}


def build_report(summary: Dict[str, Any], folder: Path, plan: BackendPlan, chunks: List[dict],
                 records: List[dict], waits: Dict[str, WaitedPacer], ontology: Ontology,
                 backend: str) -> Dict[str, Any]:
    """One report per run: outcomes, schema errors, tokens, waiting, cache and edge cases."""
    events = read_run_file(folder, "events.jsonl")
    results = read_run_file(folder, "results.jsonl")
    chunks_by_id: Dict[str, dict] = {}
    for chunk in chunks:
        chunks_by_id[chunk["chunk_id"]] = chunk
    schema = schema_findings(folder, events, results, records, chunks_by_id, ontology)
    return {"stage": "04_extract", "run_id": summary["run_id"],
            "run_folder": support.repo_path(folder),
            "key_prefix": plan.key_prefix,
            "prompt": {"version": PROMPT_VERSION, "source": PROMPT_SOURCE},
            "providers_configured": provider_findings(plan),
            "cache": cache_findings(results, plan, backend),
            "chunks": {"selected": len(chunks), "with_a_stored_result": len(records),
                       "accepted": count_accepted(records),
                       "without_a_result": len(chunks) - len(records)},
            "outcomes": summary["outcomes"],
            "schema_errors": schema,
            "type_closure": type_closure(ontology, common_schema(ontology), schema),
            "tokens": token_findings(summary, results),
            "rate_limits": rate_limit_findings(waits, summary, events),
            "providers": summary["providers"],
            "company_names": company_name_findings(records),
            "disabled_providers": disabled_providers(events),
            "edge_cases": edge_case_findings(summary, events, schema),
            "stopped_early": summary.get("stopped_early"),
            "wall_seconds": summary.get("wall_seconds"),
            "measured": "calls, tokens, waiting, outcomes, cache hits and schema errors are measured "
                        "from this run",
            "not_measured": "spend is not measured here, and accuracy needs stage 08 with reviewed labels"}


def company_name_findings(records: List[dict]) -> Dict[str, Any]:
    """How many records got their company name from the config, and how many from the ticker."""
    from_config = 0
    from_ticker = 0
    for record in records:
        if record.get("company_name_source") == "corpus.json":
            from_config = from_config + 1
        if record.get("company_name_source") == "ticker":
            from_ticker = from_ticker + 1
    note = "every ticker in this corpus is named in pipeline/corpus.json"
    if from_ticker:
        note = (str(from_ticker) + " record(s) carry a ticker that pipeline/corpus.json does not "
                "name, so the company name is the ticker itself")
    return {"from_config": from_config, "from_ticker": from_ticker, "note": note}


def count_accepted(records: List[dict]) -> int:
    """How many chunks hold an accepted extraction."""
    accepted = 0
    for record in records:
        if record["accepted"]:
            accepted = accepted + 1
    return accepted


async def run_stage(plan: BackendPlan, ontology: Ontology, chunks: List[dict], store: Any,
                    batch_size: int = 1, providers: Optional[list] = None,
                    reports_root: Optional[Path] = None, companies: Optional[List[dict]] = None,
                    backend: str = "redis") -> Tuple[Dict[str, Any], List[dict]]:
    """Run the tested backend over these chunks, then build this stage's report."""
    root = reports_root or REPORTS_ROOT
    runner = BackendRunner(plan, ontology, store, root, providers=providers,
                           batch_size=batch_size)
    waits = attach_wait_recorders(runner)
    summary = await runner.run(chunks)
    folder = Path(summary["reports_folder"])
    records = await collect_records(store, chunks, ontology, plan, folder, companies or [])
    report = build_report(summary, folder, plan, chunks, records, waits, ontology, backend)
    return report, records


def print_report(report: Dict[str, Any]) -> None:
    """The same numbers the report holds, in the order a reader asks for them."""
    support.show_step("04", "extraction")
    support.show_row("run folder", report["run_folder"])
    support.show_row("prompt", report["prompt"]["source"])
    support.show_row("provider order", " then ".join(report["providers_configured"]["order"]))
    support.show_row("free tier only", report["providers_configured"]["free_tier_only"])
    cache_facts = report["cache"]
    support.show_row("cache", cache_facts["backend"] + ", " + str(cache_facts["hits"]) + " hits, "
                     + str(cache_facts["misses"]) + " misses")
    support.show_row("cache prefix", cache_facts["prefix"])
    support.show_row("chunks selected", report["chunks"]["selected"])
    names = report["company_names"]
    support.show_row("company names", str(names["from_config"]) + " from corpus.json, "
                     + str(names["from_ticker"]) + " from the ticker")
    if names["from_ticker"]:
        print("    " + names["note"])
    support.show_row("chunks with a stored result", report["chunks"]["with_a_stored_result"])
    support.show_row("outcomes", report["outcomes"])
    schema = report["schema_errors"]
    shown_rate = "not measured"
    if isinstance(schema["schema_error_rate"], float):
        shown_rate = str(round(schema["schema_error_rate"] * 100, 1)) + "%"
    support.show_row("schema errors", str(schema["schema_error_attempts"]) + " of "
                     + str(schema["attempts"]) + " attempts (" + shown_rate + ")")
    support.show_row("chunks repaired after one retry", str(schema["chunks_repaired_after_one_retry"])
                     + " of " + str(schema["chunks_with_a_schema_error"]))
    for row in schema["by_problem"][:6]:
        print("    " + str(row["count"]).rjust(4) + "  " + row["problem"])
    print("  tokens:")
    for row in report["tokens"]["by_provider"]:
        print("    " + row["provider"].ljust(12) + str(row["calls"]).rjust(4) + " calls  in "
              + str(row["input_tokens"]).rjust(9) + "  out " + str(row["output_tokens"]).rjust(8))
    average = report["tokens"]["per_chunk_average"]
    if isinstance(average, dict):
        support.show_row("per chunk, this run", average)
    limits = report["rate_limits"]
    support.show_row("rate-limit waiting", str(limits["total_wait_seconds"]) + " seconds in total")
    for row in limits["by_provider"]:
        print("    " + row["provider"].ljust(12) + str(row["waits"]).rjust(4) + " waits  "
              + str(row["total_seconds"]) + " s")
    stopped = limits["stopped_early"]
    if stopped is not None:
        support.show_row("stopped early", stopped["what_happened"] + " (" + stopped["category"] + ")")
    print("  edge cases:")
    for row in report["edge_cases"]:
        print("    " + str(row["count"]).rjust(4) + "  " + row["case"])
    closure = report["type_closure"]
    support.show_row("closed entity types", str(closure["closed"]) + ": "
                     + ", ".join(closure["entity_types"]))
    support.show_row("out-of-set attempts rejected", closure["rejected_out_of_set_attempts"])
    support.show_row("report", support.repo_path(RUN_REPORT_PATH))
    support.show_row("records for the next stage", support.repo_path(RECORDS_PATH))


def print_smoke(verdict: Dict[str, Any]) -> None:
    """The smoke run's own answer: did the chunks come back clean, and may she proceed."""
    support.show_step("04", "smoke run verdict")
    support.show_row("chunks sent", verdict["chunks_sent"])
    support.show_row("valid records", verdict["valid_records"])
    support.show_row("schema error rate", verdict["schema_error_rate"])
    support.show_row("tokens, input plus output", str(verdict["input_tokens"]) + " + "
                     + str(verdict["output_tokens"]) + " = " + str(verdict["tokens_total"]))
    if verdict["safe_to_proceed"]:
        support.show_row("verdict", "clean: every chunk came back valid, proceed to the full corpus")
        return
    support.show_row("verdict", "do not spend the corpus yet")
    for reason in verdict["reasons_to_wait"]:
        print("    " + reason)


async def amain(plan: BackendPlan, ontology: Ontology, chunks: List[dict], batch_size: int,
                force_local: bool, companies: List[dict],
                smoke_requested: bool = False) -> int:
    """Open the cache, run the stage, and write its two outputs."""
    if force_local:
        store = cache.FileStore(LOCAL_CACHE_PATH)
        backend = "local file"
    else:
        store = aioredis.from_url(plan.redis_url, decode_responses=True)
        backend = "redis"
        try:
            await store.ping()
        except Exception:
            print("Redis is not answering at " + plan.redis_url + "; using the local cache file.")
            print("Locks, counters and the breaker then live in this one process only.")
            store = cache.FileStore(LOCAL_CACHE_PATH)
            backend = "local file"
    try:
        report, records = await run_stage(plan, ontology, chunks, store, batch_size,
                                          companies=companies, backend=backend)
        support.write_jsonl(RECORDS_PATH, records)
        support.write_json(RUN_REPORT_PATH, report)
        print_report(report)
        if smoke_requested:
            verdict = smoke_verdict(report)
            support.write_json(SMOKE_REPORT_PATH, verdict)
            print_smoke(verdict)
    finally:
        await store.aclose()
    return 0


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(CHUNKS_PATH, "python pipeline/03_filter_boilerplate.py")
    config = support.read_json(support.CORPUS_CONFIG)
    try:
        plan, overrides = plan_for_run(config)
        ontology = load_ontology(ONTOLOGY_PATH)
    except (BackendConfigError, OntologyError) as error:
        print("Config problem: " + str(error))
        return 1
    if not plan.live_authorized:
        print("configs/backend.yaml has live_authorized: false.")
        print("Set it to true on run day, then run this stage again. No request is sent before that.")
        return 2
    chunks = read_chunks(args.chunks)
    if len(chunks) > plan.chunk_count:
        print("Capping this run at chunk_count " + str(plan.chunk_count) + " of "
              + str(len(chunks)) + " chunks; the next run continues from the rest.")
        chunks = chunks[:plan.chunk_count]
    if not chunks:
        print("No chunks to send. Run python pipeline/03_filter_boilerplate.py first.")
        return 1
    print("Sending " + str(len(chunks)) + " chunks, cache prefix '" + plan.key_prefix
          + "', providers: " + " then ".join(item.provider for item in plan.providers))
    print("Overrides for this pipeline: " + str(overrides))
    return asyncio.run(amain(plan, ontology, chunks, args.batch_size, args.local_cache,
                             config["companies"], args.chunks > 0))


if __name__ == "__main__":
    raise SystemExit(main())
