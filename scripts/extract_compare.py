"""Run the same extraction over the same chunks with Gemini, Groq and OpenRouter, and compare.

Nothing about the method differs between providers. The prompt, the JSON schema,
the ontology and the validation are imported from the code the pipeline already
uses, not retyped here:

- build_prompt() and PROMPT_VERSION from app/extraction/pipeline.py, the same
  prompt builder and version stage 04 sends;
- common_schema() from the same module, the same strict JSON schema;
- validated_record() from the same module, the same local contract and the same
  source checks, so a schema failure is counted the same way for every provider;
- load_ontology() from app/graph/ontology.py, the same closed type sets;
- JSONProvider from app/extraction/providers.py, the same request envelope, and
  it is built without a temperature, exactly as the pipeline builds it;
- Pacer from app/extraction/pacer.py, one instance per provider, so each provider
  is paced on its own RPM;
- cache.cache_key() and cache.FileStore from pipeline/cache.py, so a re-run reads
  its own answers and a prompt or model change cannot.

Chunks come from pipeline/01b_select_existing.py, imported by path and called
with the same filters, so this file selects its corpus exactly as that stage
does rather than with a second, drifting copy of the rules.

Two kinds of metadata, kept apart on purpose:

- Attached by this file, identical for every provider and never asked of the
  model: company, form, period, section, chunk id, provider, requested model,
  served model, input and output tokens, latency, run id, cache key, prompt
  version, schema version and extraction timestamp. None of it changes the JSON.
- Produced by the model inside the JSON: the existing schema already carries an
  evidence sentence and a confidence on every entity and every relationship, so
  nothing was added there. What was genuinely missing is mention_text, the exact
  words the entity is mentioned by in the chunk. It is added to the schema and
  to the prompt, and this file checks it appears verbatim in the chunk.

That second change alters the prompt, so these numbers are NOT comparable with
her older 12,000-chunk run or with stage 04's report. The comparison that
matters here is Gemini against Groq against OpenRouter on one identical prompt
and one identical schema, and that stays fair because all three send exactly the
same text.

Run:  python scripts/extract_compare.py
      python scripts/extract_compare.py --tickers MSFT,NVDA --years 2026 --max-chunks 1200
      python scripts/extract_compare.py --chunks "data/chunks/chunks.jsonl" --providers gemini,groq
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.backend_config import BackendConfigError, BackendPlan, load_backend_config
from app.extraction.pacer import Pacer
from app.extraction.contracts import squash_spaces
from app.extraction.pipeline import PROMPT_VERSION, build_prompt, common_schema, validated_record
from app.extraction.providers import CallFailure, JSONProvider
from app.graph.ontology import Ontology, OntologyError, load_ontology
from pipeline import cache, support

CONFIG_PATH = support.REPO_ROOT / "configs" / "backend.yaml"
ONTOLOGY_PATH = support.REPO_ROOT / "configs" / "ontology.json"
SELECT_STAGE_PATH = support.REPO_ROOT / "pipeline" / "01b_select_existing.py"
CACHE_PATH = support.DATA_DIR / "extraction_compare" / "cache.jsonl"
RECORDS_PATH = support.DATA_DIR / "extraction_compare" / "records.jsonl"
REPORT_JSON = support.REPORTS_DIR / "extraction_compare" / "compare_report.json"
REPORT_MARKDOWN = support.REPORTS_DIR / "extraction_compare" / "compare_report.md"

TARGET_MIN_CHUNKS = 1000
TARGET_MAX_CHUNKS = 2000
DEFAULT_ATTEMPTS = 2
BASE_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 30.0
CHARS_PER_TOKEN = 4
MAX_REASON_CHARS = 90

COLUMNS = ("provider", "model", "status", "chunks", "attempted", "cached", "valid",
           "schema_errors", "mention_errors", "empty", "retried", "failed", "unreadable",
           "input_tokens", "output_tokens", "wall_seconds", "success_rate",
           "schema_error_rate")

MENTION_FIELD = "mention_text"

MENTION_INSTRUCTIONS = """
Every entity also needs mention_text: the exact words the entity is mentioned by in the source text,
copied character for character from the source, not the canonical name and not a paraphrase. Example:
for the sentence "Acme Corp acquired Widget Labs in 2024." the mention_text of the entity Acme Corp is
"Acme Corp" and the mention_text of Widget Labs is "Widget Labs". Each entity and each relationship
keeps its own evidence sentence and its own confidence, exactly as the schema below requires."""


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The source file, the same three selection filters, and how many attempts per call."""
    parser = argparse.ArgumentParser(
        description="Compare three providers on the same chunks with the same extraction.")
    parser.add_argument("--chunks", default=str(SELECT_STAGE_PATH.parent.parent
                                                / "data" / "chunks" / "chunks.jsonl"),
                        help="the existing chunks file to select from")
    parser.add_argument("--tickers", default="", help="comma-separated tickers to keep")
    parser.add_argument("--years", default="", help="comma-separated filing years to keep")
    parser.add_argument("--max-chunks", type=int, default=TARGET_MAX_CHUNKS,
                        help="keep at most this many chunks (default: " + str(TARGET_MAX_CHUNKS) + ")")
    parser.add_argument("--providers", default="gemini,groq,openrouter",
                        help="which providers to compare, in this order")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS,
                        help="attempts per chunk per provider (default: " + str(DEFAULT_ATTEMPTS) + ")")
    parser.add_argument("--show", type=int, default=6, help="how many kept filings to print")
    return parser.parse_args(argv)


def load_selection_stage(path: Path = None) -> ModuleType:
    """Import stage 01b by path, so its selection rules are reused rather than copied."""
    source = Path(path or SELECT_STAGE_PATH)
    module_name = "extract_compare_selection"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise SystemExit("Cannot load the selection stage from " + str(source))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def select_chunks(selection: ModuleType, args: argparse.Namespace) -> Dict[str, Any]:
    """The selected chunks and the count at every step, using stage 01b's own rules."""
    rows = selection.load_rows(Path(args.chunks))
    forms = selection.keep_forms(rows)
    tickers = selection.ticker_list(args.tickers)
    years = selection.year_list(args.years)
    by_ticker, dropped_ticker = selection.keep_tickers(forms["kept"], tickers)
    by_year, dropped_year = selection.keep_years(by_ticker, years)
    kept, dropped_cap = selection.apply_cap(by_year, args.max_chunks)
    counts = {"rows_read": len(rows), "kept_by_form": len(forms["kept"]),
              "dropped_other_form": len(forms["other"]),
              "dropped_missing_form": len(forms["missing"]),
              "kept_by_ticker": len(by_ticker), "dropped_by_ticker": len(dropped_ticker),
              "kept_by_year": len(by_year), "dropped_by_year": len(dropped_year),
              "dropped_by_cap": len(dropped_cap), "chunks_kept": len(kept)}
    return {"chunks": kept, "counts": counts, "source": selection.file_facts(Path(args.chunks)),
            "filters": {"tickers": tickers, "years": years, "max_chunks": args.max_chunks},
            "by_form": forms["by_form"], "by_ticker": selection.ticker_counts(kept),
            "filings": selection.filing_rows(kept)}


def print_selection(selected: Dict[str, Any], show: int) -> None:
    """The count at every step, so the corpus behind the comparison is visible."""
    counts = selected["counts"]
    print("")
    print("Selection")
    support.show_row("source", selected["source"]["path"])
    support.show_row("rows read", counts["rows_read"])
    support.show_row("kept by form (10-K, 8-K)", counts["kept_by_form"])
    support.show_row("dropped, other form", counts["dropped_other_form"])
    support.show_row("dropped, no form field", counts["dropped_missing_form"])
    support.show_row("kept after ticker filter", counts["kept_by_ticker"])
    support.show_row("kept after year filter", counts["kept_by_year"])
    support.show_row("dropped by the cap", counts["dropped_by_cap"])
    support.show_row("chunks kept", counts["chunks_kept"])
    support.show_row("by ticker", selected["by_ticker"])
    if counts["chunks_kept"] < TARGET_MIN_CHUNKS:
        print("    below the " + str(TARGET_MIN_CHUNKS) + "-" + str(TARGET_MAX_CHUNKS)
              + " band: only " + str(counts["chunks_kept"]) + " chunks matched the filters")
    for row in selected["filings"][:show]:
        print("  " + row["ticker"].ljust(6) + row["form"].ljust(5) + str(row["filed"]).ljust(12)
              + str(row["chunks"]).rjust(5) + " chunks")


def provider_specs(plan: BackendPlan, wanted: List[str]) -> List[Dict[str, Any]]:
    """One spec per provider asked for, in the order asked, from the configured plan."""
    specs = []
    for name in wanted:
        found = None
        for item in plan.providers:
            if item.provider == name:
                found = item
        if found is None:
            print("Provider " + name + " is not in configs/backend.yaml; skipping it.")
            continue
        specs.append({"provider": found.provider, "model": found.model,
                      "max_output_tokens": found.max_output_tokens, "rpm": found.rpm,
                      "tpm": found.tpm, "daily_request_cap": found.daily_request_cap})
    return specs


def cap_warning(spec: Dict[str, Any], chunk_count: int) -> str:
    """A warning when the corpus is bigger than the provider's own daily request cap.

    Without it, a cap would show up in the table as provider failures, which would
    be a wrong reading of the comparison.
    """
    cap = spec.get("daily_request_cap")
    if not isinstance(cap, int) or cap <= 0 or chunk_count <= cap:
        return ""
    return (spec["provider"] + " allows " + str(cap) + " requests a day on this config, and "
            + str(chunk_count) + " chunks were selected: everything past " + str(cap)
            + " will fail on a 429, so run it over several days or cap the corpus")


def build_client(spec: Dict[str, Any]) -> JSONProvider:
    """The provider client, built exactly as the pipeline builds it, with no temperature."""
    return JSONProvider(provider=spec["provider"], model=spec["model"],
                        max_output_tokens=spec["max_output_tokens"])


def client_ready(client: JSONProvider) -> Tuple[bool, str]:
    """Whether the provider's key is present, and the reason it is not."""
    try:
        client.ready()
    except ValueError as error:
        return False, str(error)
    return True, ""


def reserved_tokens(prompt: str) -> int:
    """An estimate of the prompt size, which is what the pacer's token window needs."""
    return max(1, math.ceil(len(prompt) / CHARS_PER_TOKEN))


def classify_error(error: CallFailure) -> str:
    """One word for what went wrong, because a 429, a 400 and a schema failure differ."""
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


def backoff_seconds(attempt: int, retry_after: Optional[float]) -> float:
    """How long to wait before the next attempt: the provider's own delay, or exponential."""
    if retry_after is not None and retry_after > 0:
        return min(float(retry_after), MAX_BACKOFF_SECONDS)
    return min(BASE_BACKOFF_SECONDS * (2 ** attempt), MAX_BACKOFF_SECONDS)


async def call_with_retries(client: JSONProvider, prompt: str, schema: Dict[str, Any],
                            pacer: Pacer, attempts: int) -> Dict[str, Any]:
    """One call, retried on a transport, rate-limit or server failure, never on a 400."""
    retries = 0
    last: Optional[CallFailure] = None
    for attempt in range(attempts):
        await pacer.acquire(reserved_tokens(prompt))
        try:
            return {"result": client.call(prompt, schema), "error": None, "kind": "",
                    "retries": retries}
        except CallFailure as error:
            last = error
            kind = classify_error(error)
            if kind in ("auth", "bad_model", "bad_request"):
                return {"result": None, "error": str(error), "kind": kind, "retries": retries}
            if attempt + 1 >= attempts:
                break
            retries = retries + 1
            await asyncio.sleep(backoff_seconds(attempt, error.retry_after))
    kind = "unknown"
    message = "no attempt was made"
    if last is not None:
        kind = classify_error(last)
        message = str(last)
    return {"result": None, "error": message, "kind": kind, "retries": retries}


def extended_schema(ontology: Ontology) -> Dict[str, Any]:
    """The shared schema with one added entity field: mention_text.

    Everything else is the schema the pipeline sends, untouched: the entity and
    relationship definitions, their evidence and their confidence all come from
    common_schema(ontology).
    """
    schema = common_schema(ontology)
    entity = schema.get("$defs", {}).get("EntityExtraction")
    if entity is None:
        raise SystemExit("The shared schema has no EntityExtraction definition to extend.")
    entity.setdefault("properties", {})[MENTION_FIELD] = {
        "type": "string",
        "description": "the exact words this entity is mentioned by in the source text"}
    required = entity.setdefault("required", [])
    if MENTION_FIELD not in required:
        required.append(MENTION_FIELD)
    return schema


def extended_prompt(chunk: dict, ontology: Ontology, section_aware: bool) -> str:
    """The shared prompt builder's text, with the mention_text instruction appended."""
    return build_prompt(chunk, ontology, section_aware=section_aware) + MENTION_INSTRUCTIONS


def parse_payload(raw_text: Any) -> Optional[dict]:
    """The model's answer as a dictionary, or None when it is not a JSON object."""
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


def company_names() -> Dict[str, str]:
    """ticker -> company name from pipeline/corpus.json, when it names the ticker."""
    path = support.REPO_ROOT / "pipeline" / "corpus.json"
    if not path.exists():
        return {}
    config = support.read_json(path)
    names: Dict[str, str] = {}
    for company in config.get("companies") or []:
        names[company["ticker"]] = company["name"]
    return names


def company_of(chunk: dict, names: Dict[str, str]) -> Optional[str]:
    """The company a chunk belongs to, falling back to its ticker, as stage 04 does."""
    ticker = chunk.get("ticker")
    if not ticker:
        return None
    return names.get(ticker, str(ticker))


def reason_of(problem: str) -> str:
    """A schema problem shortened to one readable reason, so the table stays readable."""
    text = " ".join(str(problem).split())
    if len(text) <= MAX_REASON_CHARS:
        return text
    return text[:MAX_REASON_CHARS] + "..."


def result_key(chunk: dict, model: str) -> str:
    """The cache key: chunk text, prompt version and the model id, under a key FileStore keeps."""
    return "extractcompare:result:" + cache.cache_key(str(chunk.get("text") or ""),
                                                      PROMPT_VERSION, [model])


def empty_counters() -> Dict[str, Any]:
    """A fresh set of counters for one provider."""
    return {"chunks": 0, "attempted": 0, "cached": 0, "valid": 0, "schema_errors": 0,
            "mention_errors": 0, "empty": 0, "retried": 0, "failed": 0, "unreadable": 0,
            "input_tokens": 0, "output_tokens": 0, "by_reason": {}, "by_kind": {},
            "records": [], "status": "ran"}


def count_reason(counters: Dict[str, Any], reason: str) -> None:
    """One more occurrence of one schema reason."""
    counters["by_reason"][reason] = counters["by_reason"].get(reason, 0) + 1


def count_kind(counters: Dict[str, Any], kind: str) -> None:
    """One more failed call of one kind."""
    counters["by_kind"][kind] = counters["by_kind"].get(kind, 0) + 1


def add_tokens(counters: Dict[str, Any], usage: Any) -> None:
    """Input and output tokens from the provider's usage block, when it reported any."""
    if not isinstance(usage, dict):
        return
    for name, key in (("input_tokens", "promptTokenCount"), ("output_tokens", "candidatesTokenCount")):
        value = usage.get(key)
        if value is None:
            value = usage.get(key.replace("TokenCount", "_tokens"))
        if isinstance(value, int):
            counters[name] = counters[name] + value


def attached_metadata(spec: Dict[str, Any], chunk: dict, run_id: str, key: str,
                      settings: Dict[str, Any], names: Dict[str, str]) -> Dict[str, Any]:
    """The metadata this file attaches to every record, the same for every provider."""
    return {"company": company_of(chunk, names), "form": chunk.get("form"),
            "period": chunk.get("period"), "section": chunk.get("item_id"),
            "chunk_id": chunk.get("chunk_id"), "provider": spec["provider"],
            "requested_model": spec["model"], "run_id": run_id, "cache_key": key,
            "prompt_version": PROMPT_VERSION, "schema_version": settings["schema_version"],
            "extracted_at": datetime.now(timezone.utc).isoformat()}


def chunk_record(spec: Dict[str, Any], chunk: dict, run_id: str, key: str,
                 settings: Dict[str, Any], names: Dict[str, str], from_cache: bool,
                 accepted: bool, usage: Any, latency: Optional[float],
                 mentions: List[str], served: str) -> Dict[str, Any]:
    """One record: the attached metadata, the provider's answer facts and the mentions."""
    row = attached_metadata(spec, chunk, run_id, key, settings, names)
    tokens = usage if isinstance(usage, dict) else {}
    row.update({"served_model": served, "from_cache": from_cache, "accepted": accepted,
                "input_tokens": tokens.get("promptTokenCount"),
                "output_tokens": tokens.get("candidatesTokenCount"),
                "latency_seconds": latency, "mention_texts": mentions})
    return row


def cached_record(spec: Dict[str, Any], chunk: dict, run_id: str, key: str,
                  settings: Dict[str, Any], names: Dict[str, str],
                  cached: Dict[str, Any]) -> Dict[str, Any]:
    """A record served from the cache, which carries the run that produced the answer."""
    return chunk_record(spec, chunk, run_id, key, settings, names, True,
                        bool(cached.get("accepted")), None, None,
                        cached.get("mention_texts") or [],
                        str(cached.get("served_model") or spec["model"]))


def count_cached(counters: Dict[str, Any], cached: Dict[str, Any]) -> None:
    """Count one cached answer the same way a fresh one is counted."""
    counters["cached"] = counters["cached"] + 1
    if cached.get("mention_errors"):
        counters["mention_errors"] = counters["mention_errors"] + 1
    if not cached.get("accepted"):
        counters["schema_errors"] = counters["schema_errors"] + 1
        for reason in cached.get("reasons") or ["cached schema failure"]:
            count_reason(counters, reason)
        return
    counters["valid"] = counters["valid"] + 1
    if cached.get("empty"):
        counters["empty"] = counters["empty"] + 1


async def run_chunk(spec: Dict[str, Any], client: JSONProvider, chunk: dict, ontology: Ontology,
                    schema: Dict[str, Any], pacer: Pacer, store: cache.FileStore, run_id: str,
                    attempts: int, section_aware: bool, counters: Dict[str, Any],
                    settings: Dict[str, Any], names: Dict[str, str]) -> None:
    """One chunk through one provider: cache, call, validate, count, and keep the trace."""
    key = result_key(chunk, spec["model"])
    stored = await store.get(key)
    if isinstance(stored, str):
        cached = json.loads(stored)
        count_cached(counters, cached)
        counters["records"].append(cached_record(spec, chunk, run_id, key, settings, names,
                                                 cached))
        return
    prompt = extended_prompt(chunk, ontology, section_aware)
    started = time.monotonic()
    outcome = await call_with_retries(client, prompt, schema, pacer, attempts)
    latency = round(time.monotonic() - started, 3)
    counters["attempted"] = counters["attempted"] + 1
    counters["retried"] = counters["retried"] + outcome["retries"]
    if outcome["result"] is None:
        counters["failed"] = counters["failed"] + 1
        count_kind(counters, outcome["kind"])
        counters["records"].append(chunk_record(spec, chunk, run_id, key, settings, names, False,
                                                False, None, latency, [], spec["model"]))
        return
    result = outcome["result"]
    usage = result.get("usage")
    add_tokens(counters, usage)
    served = served_model_of(result, spec["model"])
    raw_text = result.get("raw_text")
    payload = parse_payload(raw_text)
    mentions = mention_texts(payload)
    mention_failures = mention_problems(payload, str(chunk.get("text") or ""))
    if raw_text is None:
        counters["unreadable"] = counters["unreadable"] + 1
    checked_text = raw_text
    if payload is not None:
        checked_text = json.dumps(strip_mentions(payload))
    record = validated_record(checked_text, chunk, ontology)
    empty = not record.get("entities") and not record.get("relationships")
    reasons: List[str] = []
    for problem in mention_failures:
        reasons.append(reason_of(problem))
    if mention_failures:
        counters["mention_errors"] = counters["mention_errors"] + 1
    if raw_text is None:
        reasons.append("no usable response text")
    if record.get("accepted") and not mention_failures:
        counters["valid"] = counters["valid"] + 1
        if empty:
            counters["empty"] = counters["empty"] + 1
    else:
        counters["schema_errors"] = counters["schema_errors"] + 1
        for problem in record.get("problems") or []:
            reasons.append(reason_of(problem))
        if not reasons:
            reasons.append("schema failure with no reason")
    for reason in reasons:
        count_reason(counters, reason)
    accepted = bool(record.get("accepted")) and not mention_failures
    await store.set(key, json.dumps({"accepted": accepted, "empty": empty, "reasons": reasons,
                                     "run_id": run_id, "served_model": served,
                                     "mention_texts": mentions}))
    counters["records"].append(chunk_record(spec, chunk, run_id, key, settings, names, False,
                                            accepted, usage, latency, mentions, served))


async def run_provider(spec: Dict[str, Any], chunks: List[dict], ontology: Ontology,
                       store: cache.FileStore, run_id: str, attempts: int,
                       section_aware: bool, settings: Dict[str, Any],
                       client: Optional[JSONProvider] = None) -> Dict[str, Any]:
    """Every chunk through one provider, alone, so a failure here cannot reach the others."""
    counters = empty_counters()
    counters["chunks"] = len(chunks)
    warning = cap_warning(spec, len(chunks))
    if warning:
        print("  " + warning)
    client = client or build_client(spec)
    ready, reason = client_ready(client)
    if not ready:
        counters["status"] = "skipped: " + reason
        return counters
    schema = extended_schema(ontology)
    pacer = Pacer(spec["rpm"], spec["tpm"])
    names = company_names()
    started = time.monotonic()
    for chunk in chunks:
        await run_chunk(spec, client, chunk, ontology, schema, pacer, store, run_id, attempts,
                        section_aware, counters, settings, names)
    counters["wall_seconds"] = round(time.monotonic() - started, 2)
    if warning:
        counters["status"] = "ran, but " + warning
    return counters


def provider_row(spec: Dict[str, Any], counters: Dict[str, Any]) -> Dict[str, Any]:
    """One table row, with the same columns for every provider."""
    attempted = counters["attempted"]
    success_rate = None
    schema_rate = None
    if attempted > 0:
        success_rate = round(counters["valid"] / attempted, 4)
        schema_rate = round(counters["schema_errors"] / attempted, 4)
    return {"provider": spec["provider"], "model": spec["model"],
            "status": counters["status"], "chunks": counters["chunks"],
            "attempted": attempted, "cached": counters["cached"],
            "valid": counters["valid"], "schema_errors": counters["schema_errors"],
            "mention_errors": counters["mention_errors"],
            "empty": counters["empty"], "retried": counters["retried"],
            "failed": counters["failed"], "unreadable": counters["unreadable"],
            "input_tokens": counters["input_tokens"], "output_tokens": counters["output_tokens"],
            "wall_seconds": counters.get("wall_seconds", 0.0),
            "success_rate": success_rate, "schema_error_rate": schema_rate,
            "schema_errors_by_reason": counters["by_reason"],
            "failed_by_kind": counters["by_kind"]}


def build_report(rows: List[Dict[str, Any]], selected: Dict[str, Any], run_id: str,
                 settings: Dict[str, Any]) -> Dict[str, Any]:
    """The three rows plus the corpus and method facts a reader needs to trust them."""
    return {"run_id": run_id, "built_at": datetime.now(timezone.utc).isoformat(),
            "method": settings,
            "corpus": {"source": selected["source"], "filters": selected["filters"],
                       "counts": selected["counts"], "by_form": selected["by_form"],
                       "by_ticker": selected["by_ticker"]},
            "columns": list(COLUMNS), "providers": rows,
            "record_fields": {"attached_by_this_file": [
                "company", "form", "period", "section", "chunk_id", "provider",
                "requested_model", "served_model", "input_tokens", "output_tokens",
                "latency_seconds", "run_id", "cache_key", "prompt_version", "schema_version",
                "extracted_at"],
                "produced_by_the_model": ["mention_text on every entity, new here",
                                          "evidence and confidence on every entity and every "
                                          "relationship, already in the shared schema"],
                "not_asked_of_the_model": "every field in the first list is attached after the "
                                          "call, so it cannot differ between providers"},
            "comparable_with": ("nothing older than this file: the prompt and the schema carry "
                                "mention_text, so these numbers are not comparable with her "
                                "12,000-chunk run or with stage 04's report. The three providers "
                                "here are comparable with each other because they send the same "
                                "prompt and the same schema"),
            "not_measured": ["no live provider call was made when this file was tested; the "
                             "numbers only exist after a real run",
                             "cost in money is not measured: every configured model is free tier",
                             "whether a provider honours mention_text at all is measured here, "
                             "not assumed: a missing mention counts as a schema error"]}


def cell(value: Any) -> str:
    """A table cell, with None written as a dash rather than a zero that means nothing."""
    if value is None:
        return "-"
    return str(value)


def markdown_report(report: Dict[str, Any]) -> str:
    """One table, one row per provider, the same columns for all three."""
    lines = ["# Extraction comparison across providers", ""]
    lines.append("Run " + report["run_id"] + ", built " + report["built_at"] + ".")
    lines.append("")
    lines.append("Corpus: " + str(report["corpus"]["counts"]["chunks_kept"]) + " chunks from "
                 + report["corpus"]["source"]["path"] + ", forms 10-K and 8-K.")
    lines.append("")
    lines.append("| " + " | ".join(COLUMNS) + " |")
    lines.append("| " + " | ".join(["---"] * len(COLUMNS)) + " |")
    for row in report["providers"]:
        lines.append("| " + " | ".join(cell(row[name]) for name in COLUMNS) + " |")
    lines.append("")
    lines.append("| provider | schema errors by reason | failed by kind |")
    lines.append("| --- | --- | --- |")
    for row in report["providers"]:
        reasons = ", ".join(name + " x" + str(count)
                            for name, count in sorted(row["schema_errors_by_reason"].items()))
        kinds = ", ".join(name + " x" + str(count)
                          for name, count in sorted(row["failed_by_kind"].items()))
        lines.append("| " + row["provider"] + " | " + (reasons or "none") + " | "
                     + (kinds or "none") + " |")
    lines.append("")
    lines.append("Method, shared by all three: " + report["method"]["prompt"] + "; "
                 + report["method"]["schema"] + "; " + report["method"]["validation"] + ".")
    lines.append("")
    lines.append("Comparability: " + report["comparable_with"] + ".")
    lines.append("")
    lines.append("Not measured:")
    for note in report["not_measured"]:
        lines.append("- " + note)
    return "\n".join(lines) + "\n"


def print_report(report: Dict[str, Any]) -> None:
    """The same table in the terminal."""
    print("")
    print("Stage: extraction comparison, run " + report["run_id"])
    print("  " + "provider".ljust(12) + "attempted".rjust(10) + "valid".rjust(7)
          + "schema".rjust(8) + "empty".rjust(7) + "retried".rjust(9) + "failed".rjust(8)
          + "tokens in".rjust(11) + "tokens out".rjust(12) + "seconds".rjust(9))
    for row in report["providers"]:
        print("  " + str(row["provider"]).ljust(12) + str(row["attempted"]).rjust(10)
              + str(row["valid"]).rjust(7) + str(row["schema_errors"]).rjust(8)
              + str(row["empty"]).rjust(7) + str(row["retried"]).rjust(9)
              + str(row["failed"]).rjust(8) + str(row["input_tokens"]).rjust(11)
              + str(row["output_tokens"]).rjust(12) + str(row["wall_seconds"]).rjust(9))
        if row["status"] != "ran":
            print("    " + row["status"])
    for row in report["providers"]:
        for name, count in sorted(row["schema_errors_by_reason"].items()):
            print("    " + row["provider"] + ": " + str(count) + " x " + name)
    support.show_row("report", support.repo_path(REPORT_MARKDOWN))
    support.show_row("numbers", support.repo_path(REPORT_JSON))


async def run_comparison(specs: List[Dict[str, Any]], chunks: List[dict], ontology: Ontology,
                         store: cache.FileStore, run_id: str, attempts: int,
                         section_aware: bool, settings: Dict[str, Any],
                         clients: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]],
                                                                             List[Dict[str, Any]]]:
    """Each provider in turn, each one isolated, then one row per provider and every record."""
    rows = []
    records: List[Dict[str, Any]] = []
    for spec in specs:
        client = None
        if clients is not None:
            client = clients.get(spec["provider"])
        try:
            counters = await run_provider(spec, chunks, ontology, store, run_id, attempts,
                                          section_aware, settings, client)
        except Exception as error:  # one provider's crash must not end the other two
            counters = empty_counters()
            counters["chunks"] = len(chunks)
            counters["status"] = "stopped: " + type(error).__name__ + ": " + str(error)
        rows.append(provider_row(spec, counters))
        records.extend(counters["records"])
        print("  " + spec["provider"] + ": " + str(counters["valid"]) + " valid of "
              + str(counters["attempted"]) + " attempted")
    return rows, records


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    selection = load_selection_stage()
    selected = select_chunks(selection, args)
    if not selected["chunks"]:
        print("No chunk matched the filters, so there is nothing to compare.")
        return 1
    print_selection(selected, args.show)
    try:
        plan = load_backend_config(CONFIG_PATH)
        ontology = load_ontology(ONTOLOGY_PATH)
    except (BackendConfigError, OntologyError) as error:
        print("Config problem: " + str(error))
        return 1
    if not plan.live_authorized:
        print("configs/backend.yaml has live_authorized: false.")
        print("Set it to true on run day; no provider is called before that.")
        return 2
    specs = provider_specs(plan, [name.strip() for name in args.providers.split(",")
                                  if name.strip()])
    if not specs:
        print("None of the providers asked for are configured in configs/backend.yaml.")
        return 1
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    store = cache.FileStore(CACHE_PATH)
    settings = {"prompt": "build_prompt() from app/extraction/pipeline.py, version " + PROMPT_VERSION
                          + ", plus one appended mention_text instruction",
                "schema": "common_schema(ontology) from the same module, plus one entity field, "
                          "mention_text",
                "validation": "validated_record() from the same module, on the answer with "
                              "mention_text removed, plus a verbatim mention check here",
                "ontology": "configs/ontology.json through app/graph/ontology.py",
                "schema_version": ontology.fingerprint(),
                "temperature": "none: JSONProvider is built without one, as the pipeline builds it",
                "section_aware": plan.section_aware, "attempts_per_chunk": args.attempts,
                "cache_key": "SHA-256 over chunk text, prompt version and the model id"}
    print("")
    print("Providers, one at a time: " + ", ".join(spec["provider"] for spec in specs))
    rows, records = asyncio.run(run_comparison(specs, selected["chunks"], ontology, store, run_id,
                                               args.attempts, plan.section_aware, settings))
    report = build_report(rows, selected, run_id, settings)
    support.write_json(REPORT_JSON, report)
    REPORT_MARKDOWN.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MARKDOWN.write_text(markdown_report(report), encoding="utf-8")
    support.write_jsonl(RECORDS_PATH, records)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
