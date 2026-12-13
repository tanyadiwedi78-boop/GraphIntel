"""Step 02 of the extraction phase: run one extraction over the selected chunks per provider.

Every provider gets the same chunks, the same prompt and the same schema. Nothing
that decides what the model is asked, or what counts as valid, is written here:

- build_prompt() and PROMPT_VERSION from app/extraction/pipeline.py;
- build_batch_prompt() and split_batch_results() from the same module, for batching;
- common_schema() and validated_record() from the same module;
- load_ontology() from app/graph/ontology.py;
- JSONProvider from app/extraction/providers.py, built without a temperature;
- Pacer from app/extraction/pacer.py, one instance per provider;
- cache.cache_key() and cache.FileStore from pipeline/cache.py.

Two additions on top of the shared schema, the same for every provider: the entity
field mention_text (the exact words an entity is mentioned by in the chunk), and
a wrapper schema for batching that asks for one result per chunk.

No semantic cache, deliberately. The schema requires the evidence quote verbatim
in the chunk, and a semantic cache answers a new chunk with an old chunk's quote,
which would silently break that guarantee. The cache key is the chunk text, the
prompt version and the model id, so only an identical request is reused.

Run:  python app/extraction/02_extract.py
      python app/extraction/02_extract.py --providers gemini,groq --batch-size 2
      python app/extraction/02_extract.py --chunks data/extraction_phase/chunks.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.extract_answers import (MENTION_FIELD, classify_error, count_kind,
                                            count_reason, daily_cap_reached,
                                            mention_problems, mention_texts, new_run,
                                            parse_payload, reason_of, reserved_tokens,
                                            served_model_of, slow_down, strip_mentions,
                                            token_counts)
from app.extraction.pipeline import (PROMPT_VERSION, build_batch_prompt, build_prompt,
                                     common_schema, split_batch_results, validated_record)
from app.extraction.providers import CallFailure, JSONProvider
from app.graph.ontology import Ontology, OntologyError, load_ontology
from pipeline import cache

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
CACHE_PATH = DATA_DIR / "cache.jsonl"
CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"
ONTOLOGY_PATH = REPO_ROOT / "configs" / "ontology.json"
CORPUS_CONFIG_PATH = REPO_ROOT / "pipeline" / "corpus.json"

MENTION_INSTRUCTIONS = """
Every entity also needs mention_text: the exact words the entity is mentioned by in the source text,
copied character for character from the source, not the canonical name and not a paraphrase. Example:
for the sentence "Acme Corp acquired Widget Labs in 2024." the mention_text of the entity Acme Corp is
"Acme Corp" and the mention_text of Widget Labs is "Widget Labs". Each entity and each relationship
keeps its own evidence sentence and its own confidence, exactly as the schema below requires."""

DEFAULT_ATTEMPTS = 2
BASE_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 30.0
def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def result_key(chunk: dict, model: str) -> str:
    """The cache key: chunk text, prompt version and model id, under a prefix FileStore keeps."""
    return "extractionphase:result:" + cache.cache_key(str(chunk.get("text") or ""),
                                                       PROMPT_VERSION, [model])


def company_names() -> Dict[str, str]:
    """ticker -> company name from pipeline/corpus.json, when it names the ticker."""
    if not CORPUS_CONFIG_PATH.exists():
        return {}
    config = json.loads(CORPUS_CONFIG_PATH.read_text(encoding="utf-8"))
    names: Dict[str, str] = {}
    for company in config.get("companies") or []:
        names[company["ticker"]] = company["name"]
    return names


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which chunks, which providers, how many chunks per request, and how many attempts."""
    parser = argparse.ArgumentParser(description="Run the same extraction per provider.")
    parser.add_argument("--chunks", default=str(CHUNKS_PATH), help="the selected chunks file")
    parser.add_argument("--providers", default="gemini,groq,openrouter",
                        help="which providers to run, in this order")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="chunks per request (default: 1, one chunk per request)")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS,
                        help="attempts per request (default: " + str(DEFAULT_ATTEMPTS) + ")")
    parser.add_argument("--rpm-scale", type=float, default=1.0,
                        help="multiply every provider's configured rpm (default: 1.0)")
    return parser.parse_args(argv)


def extended_schema(ontology: Ontology) -> Dict[str, Any]:
    """The shared schema plus one entity field, mention_text; nothing else differs."""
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


def batch_schema(ontology: Ontology) -> Dict[str, Any]:
    """One result per chunk: the shared payload wrapped in a results list."""
    single = extended_schema(ontology)
    definitions = single.pop("$defs", {})
    wrapper = {"type": "object",
               "properties": {"results": {"type": "array", "items": single}},
               "required": ["results"], "$defs": definitions}
    return wrapper


def prompt_for(chunk: dict, ontology: Ontology, section_aware: bool) -> str:
    """The shared prompt builder's text with the mention_text instruction appended."""
    return build_prompt(chunk, ontology, section_aware=section_aware) + MENTION_INSTRUCTIONS


def batch_prompt_for(chunks: List[dict], ontology: Ontology, section_aware: bool) -> str:
    """The shared batch prompt with the same mention_text instruction appended."""
    return build_batch_prompt(chunks, ontology, section_aware) + MENTION_INSTRUCTIONS


async def call_with_retries(run: Dict[str, Any], client: JSONProvider, prompt: str,
                            schema: Dict[str, Any], attempts: int) -> Dict[str, Any]:
    """One request, retried with backoff, slowing the provider down on every refusal."""
    counters = run["counters"]
    retries = 0
    last: Optional[CallFailure] = None
    for attempt in range(attempts):
        if daily_cap_reached(run):
            run["edge"]["daily_cap"] = run["edge"]["daily_cap"] + 1
            run["status"] = "stopped: daily request cap of " + str(run["spec"]["daily_request_cap"])
            return {"result": None, "kind": "daily_cap", "retries": retries,
                    "error": run["status"]}
        started = time.monotonic()
        await run["pacer"].acquire(reserved_tokens(prompt))
        waited = time.monotonic() - started
        if waited >= 0.05:
            counters["waited_seconds"] = round(counters["waited_seconds"] + waited, 2)
        run["requests"] = run["requests"] + 1
        try:
            return {"result": client.call(prompt, schema), "kind": "", "retries": retries,
                    "error": None}
        except CallFailure as error:
            last = error
            kind = classify_error(error)
            if kind == "rate_limit":
                counters["refusals"] = counters["refusals"] + 1
                slow_down(run)
            if kind in ("auth", "bad_model"):
                run["disabled"] = True
                run["edge"]["model_rejected"] = run["edge"]["model_rejected"] + 1
                return {"result": None, "kind": kind, "retries": retries, "error": str(error)}
            if kind == "bad_request" or attempt + 1 >= attempts:
                break
            retries = retries + 1
            counters["retried"] = counters["retried"] + 1
            pause = error.retry_after if error.retry_after else BASE_BACKOFF_SECONDS * (2 ** attempt)
            pause = min(float(pause), MAX_BACKOFF_SECONDS)
            counters["waited_seconds"] = round(counters["waited_seconds"] + pause, 2)
            await asyncio.sleep(pause)
    kind = "unknown"
    message = "no attempt was made"
    if last is not None:
        kind = classify_error(last)
        message = str(last)
    return {"result": None, "kind": kind, "retries": retries, "error": message}


def record_row(spec: Dict[str, Any], chunk: dict, run_id: str, key: str, settings: Dict[str, Any],
               names: Dict[str, str], accepted: bool, usage: Any, latency: Optional[float],
               mentions: List[str], served: str, mode: str) -> Dict[str, Any]:
    """One record: attached metadata, the provider's answer facts, and the mentions."""
    tokens = token_counts(usage)
    return {"company": names.get(str(chunk.get("ticker")), chunk.get("ticker")),
            "form": chunk.get("form"), "period": chunk.get("period"),
            "section": chunk.get("item_id"), "chunk_id": chunk.get("chunk_id"),
            "provider": spec["provider"], "requested_model": spec["model"],
            "served_model": served, "input_tokens": tokens["input"],
            "output_tokens": tokens["output"], "latency_seconds": latency, "run_id": run_id,
            "cache_key": key, "prompt_version": PROMPT_VERSION,
            "schema_version": settings["schema_version"],
            "extracted_at": datetime.now(timezone.utc).isoformat(), "mode": mode,
            "from_cache": False, "accepted": accepted, "mention_texts": mentions}


def judge(run: Dict[str, Any], chunk: dict, raw_text: Any, ontology: Ontology) -> Dict[str, Any]:
    """Judge one answer for one chunk: shared contract plus the mention check."""
    counters = run["counters"]
    payload = parse_payload(raw_text)
    mentions = mention_texts(payload)
    mention_failures = mention_problems(payload, str(chunk.get("text") or ""))
    checked = raw_text
    if payload is not None:
        checked = json.dumps(strip_mentions(payload))
    record = validated_record(checked, chunk, ontology)
    reasons: List[str] = []
    for problem in mention_failures:
        reasons.append(reason_of(problem))
    if mention_failures:
        counters["mention_errors"] = counters["mention_errors"] + 1
    if payload is None:
        # Text that will not parse and text that never arrived are both unreadable answers.
        run["edge"]["malformed_json"] = run["edge"]["malformed_json"] + 1
        reasons.append("no usable response text")
    accepted = bool(record.get("accepted")) and not mention_failures
    empty = not record.get("entities") and not record.get("relationships")
    if accepted:
        counters["valid"] = counters["valid"] + 1
        if empty:
            counters["empty"] = counters["empty"] + 1
            run["edge"]["empty_but_valid"] = run["edge"]["empty_but_valid"] + 1
    else:
        counters["schema_errors"] = counters["schema_errors"] + 1
        run["edge"]["schema_failure"] = run["edge"]["schema_failure"] + 1
        for problem in record.get("problems") or []:
            reasons.append(reason_of(problem))
        if not reasons:
            reasons.append("schema failure with no reason")
    for reason in reasons:
        count_reason(run, reason)
    return {"accepted": accepted, "empty": empty, "reasons": reasons, "mentions": mentions}


async def store_answer(store: cache.FileStore, key: str, judged: Dict[str, Any], run_id: str,
                       served: str) -> None:
    """Keep the answer so a re-run costs nothing."""
    await store.set(key, json.dumps({"accepted": judged["accepted"], "empty": judged["empty"],
                                     "reasons": judged["reasons"], "run_id": run_id,
                                     "served_model": served,
                                     "mention_texts": judged["mentions"]}))


def count_mode(run: Dict[str, Any], mode: str, key: str, amount: int) -> None:
    """Add to one counter for one mode, so batched and single numbers stay apart."""
    mode_counters = run["counters"]["by_mode"][mode]
    mode_counters[key] = mode_counters.get(key, 0) + amount


async def run_single(run: Dict[str, Any], client: JSONProvider, chunk: dict, ontology: Ontology,
                     schema: Dict[str, Any], store: cache.FileStore, run_id: str,
                     attempts: int, settings: Dict[str, Any], names: Dict[str, str]) -> None:
    """One chunk in one request: cache, call, judge, count, and keep the trace."""
    spec = run["spec"]
    counters = run["counters"]
    key = result_key(chunk, spec["model"])
    stored = await store.get(key)
    if isinstance(stored, str):
        cached = json.loads(stored)
        counters["cached"] = counters["cached"] + 1
        counters["reused"] = counters["reused"] + 1
        run["edge"]["cache_hit"] = run["edge"]["cache_hit"] + 1
        if cached.get("accepted"):
            counters["valid"] = counters["valid"] + 1
        else:
            counters["schema_errors"] = counters["schema_errors"] + 1
        run["records"].append(record_row(spec, chunk, run_id, key, settings, names,
                                         bool(cached.get("accepted")), None, None,
                                         cached.get("mention_texts") or [],
                                         str(cached.get("served_model") or spec["model"]),
                                         "cache"))
        return
    if run["disabled"]:
        return
    prompt = prompt_for(chunk, ontology, settings["section_aware"])
    started = time.monotonic()
    outcome = await call_with_retries(run, client, prompt, schema, attempts)
    latency = round(time.monotonic() - started, 3)
    counters["attempted"] = counters["attempted"] + 1
    count_mode(run, "single", "attempted", 1)
    if outcome["result"] is None:
        counters["failed"] = counters["failed"] + 1
        count_kind(run, outcome["kind"])
        if outcome["kind"] == "rate_limit":
            run["edge"]["rate_limit_failed"] = run["edge"]["rate_limit_failed"] + 1
        run["records"].append(record_row(spec, chunk, run_id, key, settings, names, False, None,
                                         latency, [], spec["model"], "single"))
        return
    result = outcome["result"]
    usage = result.get("usage")
    tokens = token_counts(usage)
    if tokens["input"] is not None:
        counters["input_tokens"] = counters["input_tokens"] + tokens["input"]
        count_mode(run, "single", "input_tokens", tokens["input"])
    if tokens["output"] is not None:
        counters["output_tokens"] = counters["output_tokens"] + tokens["output"]
        count_mode(run, "single", "output_tokens", tokens["output"])
    judged = judge(run, chunk, result.get("raw_text"), ontology)
    if judged["accepted"]:
        count_mode(run, "single", "valid", 1)
    else:
        count_mode(run, "single", "schema_errors", 1)
    served = served_model_of(result, spec["model"])
    await store_answer(store, key, judged, run_id, served)
    run["records"].append(record_row(spec, chunk, run_id, key, settings, names,
                                     judged["accepted"], usage, latency, judged["mentions"],
                                     served, "single"))


async def run_batch(run: Dict[str, Any], client: JSONProvider, group: List[dict],
                    ontology: Ontology, schema: Dict[str, Any], store: cache.FileStore,
                    run_id: str, attempts: int, settings: Dict[str, Any],
                    names: Dict[str, str], single_schema: Dict[str, Any]) -> None:
    """Several chunks in one request, judged one by one; anything missing goes single."""
    spec = run["spec"]
    counters = run["counters"]
    ids = []
    for chunk in group:
        ids.append(chunk["chunk_id"])
    prompt = batch_prompt_for(group, ontology, settings["section_aware"])
    started = time.monotonic()
    outcome = await call_with_retries(run, client, prompt, schema, attempts)
    latency = round(time.monotonic() - started, 3)
    counters["batches"] = counters["batches"] + 1
    counters["batch_chunks"] = counters["batch_chunks"] + len(group)
    if outcome["result"] is None:
        counters["failed"] = counters["failed"] + len(group)
        count_kind(run, outcome["kind"])
        for chunk in group:
            run["records"].append(record_row(spec, chunk, run_id, result_key(chunk, spec["model"]),
                                             settings, names, False, None, latency, [],
                                             spec["model"], "batch"))
        return
    result = outcome["result"]
    tokens = token_counts(result.get("usage"))
    if tokens["input"] is not None:
        counters["input_tokens"] = counters["input_tokens"] + tokens["input"]
        count_mode(run, "batch", "input_tokens", tokens["input"])
    if tokens["output"] is not None:
        counters["output_tokens"] = counters["output_tokens"] + tokens["output"]
        count_mode(run, "batch", "output_tokens", tokens["output"])
    answers, problems = split_batch_results(result.get("raw_text"), ids)
    short_batch = False
    for problem in problems:
        if "came back twice" in problem:
            run["edge"]["duplicate_result"] = run["edge"]["duplicate_result"] + 1
        if "not in the batch" in problem:
            run["edge"]["unknown_chunk_id"] = run["edge"]["unknown_chunk_id"] + 1
        if "no result came back" in problem:
            short_batch = True
        count_reason(run, reason_of(problem))
    if short_batch:
        # One short batch is one event, however many chunks it left unanswered.
        run["edge"]["partial_batch"] = run["edge"]["partial_batch"] + 1
    served = served_model_of(result, spec["model"])
    missing = []
    for chunk in group:
        raw = answers.get(chunk["chunk_id"])
        if raw is None:
            missing.append(chunk)
            continue
        counters["attempted"] = counters["attempted"] + 1
        count_mode(run, "batch", "attempted", 1)
        judged = judge(run, chunk, raw, ontology)
        if judged["accepted"]:
            count_mode(run, "batch", "valid", 1)
        else:
            count_mode(run, "batch", "schema_errors", 1)
        key = result_key(chunk, spec["model"])
        await store_answer(store, key, judged, run_id, served)
        run["records"].append(record_row(spec, chunk, run_id, key, settings, names,
                                         judged["accepted"], None, latency, judged["mentions"],
                                         served, "batch"))
    for chunk in missing:
        # A chunk the batch did not answer goes through the single path, which owns its retries.
        await run_single(run, client, chunk, ontology, single_schema, store, run_id, attempts,
                         settings, names)


async def run_provider(spec: Dict[str, Any], chunks: List[dict], ontology: Ontology,
                       store: cache.FileStore, run_id: str, attempts: int,
                       settings: Dict[str, Any], resumed: bool,
                       client: Optional[JSONProvider] = None) -> Dict[str, Any]:
    """Every chunk through one provider, alone, so a failure here cannot reach the others."""
    run = new_run(spec)
    run["counters"]["chunks"] = len(chunks)
    if resumed:
        run["edge"]["resumed_run"] = run["edge"]["resumed_run"] + 1
    client = client or JSONProvider(provider=spec["provider"], model=spec["model"],
                                    max_output_tokens=spec["max_output_tokens"])
    ready = True
    reason = ""
    try:
        client.ready()
    except ValueError as error:
        ready = False
        reason = str(error)
    if not ready:
        run["status"] = "skipped: " + reason
        return run
    single_schema = extended_schema(ontology)
    grouped_schema = batch_schema(ontology)
    names = company_names()
    batch_size = max(1, settings["batch_size"])
    started = time.monotonic()
    for start in range(0, len(chunks), batch_size):
        group = chunks[start:start + batch_size]
        if run["disabled"]:
            break
        if batch_size > 1 and len(group) > 1:
            await run_batch(run, client, group, ontology, grouped_schema, store, run_id,
                            attempts, settings, names, single_schema)
            continue
        for chunk in group:
            if run["disabled"]:
                break
            await run_single(run, client, chunk, ontology, single_schema, store, run_id,
                             attempts, settings, names)
    run["counters"]["wall_seconds"] = round(time.monotonic() - started, 2)
    counters = run["counters"]
    if counters["attempted"] > 0 and counters["valid"] == 0 and counters["failed"] > 0:
        run["edge"]["provider_down"] = run["edge"]["provider_down"] + 1
        if run["status"] == "ran":
            run["status"] = "stopped: every attempt failed"
    return run


def provider_row(run: Dict[str, Any]) -> Dict[str, Any]:
    """One table row: the same columns for every provider."""
    counters = run["counters"]
    attempted = counters["attempted"]
    success_rate = None
    schema_rate = None
    if attempted > 0:
        success_rate = round(counters["valid"] / attempted, 4)
        schema_rate = round(counters["schema_errors"] / attempted, 4)
    return {"provider": run["spec"]["provider"], "model": run["spec"]["model"],
            "status": run["status"], "chunks": counters["chunks"],
            "attempted": attempted, "cached": counters["cached"],
            "reused": counters["reused"], "valid": counters["valid"],
            "schema_errors": counters["schema_errors"],
            "mention_errors": counters["mention_errors"], "empty": counters["empty"],
            "retried": counters["retried"], "failed": counters["failed"],
            "refusals": counters["refusals"],
            "waited_seconds": counters["waited_seconds"],
            "input_tokens": counters["input_tokens"],
            "output_tokens": counters["output_tokens"],
            "wall_seconds": counters["wall_seconds"], "batches": counters["batches"],
            "success_rate": success_rate, "schema_error_rate": schema_rate,
            "schema_errors_by_reason": counters["by_reason"],
            "failed_by_kind": counters["by_kind"], "by_mode": counters["by_mode"]}


def load_selection() -> Dict[str, Any]:
    """The selection manifest, so the run state carries the corpus it ran on."""
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    try:
        plan = load_backend_config(CONFIG_PATH)
        ontology = load_ontology(ONTOLOGY_PATH)
    except (BackendConfigError, OntologyError) as error:
        print("Config problem: " + str(error))
        return 1
    if not plan.live_authorized:
        # The gate comes first: nothing is read or called while live calls are switched off.
        print("configs/backend.yaml has live_authorized: false.")
        print("Set it to true on run day; no provider is called before that.")
        return 2
    chunks_path = Path(args.chunks)
    if not chunks_path.exists():
        print("No selected chunks at " + str(chunks_path) + ".")
        print("Run python app/extraction/01_select_chunks.py first.")
        return 1
    chunks = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    if not chunks:
        print("The chunks file holds no chunk, so there is nothing to extract.")
        return 1
    specs = []
    wanted = [name.strip() for name in args.providers.split(",") if name.strip()]
    for name in wanted:
        found = None
        for item in plan.providers:
            if item.provider == name:
                found = item
        if found is None:
            print("Provider " + name + " is not in configs/backend.yaml; skipping it.")
            continue
        specs.append({"provider": found.provider, "model": found.model,
                      "max_output_tokens": found.max_output_tokens,
                      "rpm": max(0.1, found.rpm * args.rpm_scale), "tpm": found.tpm,
                      "daily_request_cap": found.daily_request_cap})
    if not specs:
        print("None of the providers asked for are configured in configs/backend.yaml.")
        return 1
    resumed = RUN_STATE_PATH.exists()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    settings = {"schema_version": ontology.fingerprint(), "section_aware": plan.section_aware,
                "batch_size": max(1, args.batch_size), "attempts": args.attempts,
                "rpm_scale": args.rpm_scale,
                "prompt": "build_prompt() and build_batch_prompt() from "
                          "app/extraction/pipeline.py, version " + PROMPT_VERSION
                          + ", plus the mention_text instruction",
                "schema": "common_schema(ontology) plus the entity field mention_text, and a "
                          "results wrapper for batching",
                "validation": "validated_record() from the same module on the answer without "
                              "mention_text, plus a verbatim mention check here",
                "temperature": "none: JSONProvider is built without one",
                "cache": "SHA-256 over chunk text, prompt version and model id; no semantic "
                         "cache, because a quote from another chunk would break the evidence rule"}
    store = cache.FileStore(CACHE_PATH)
    print("")
    print("Step 02: extract, one provider at a time: "
          + ", ".join(spec["provider"] for spec in specs))
    print("  chunks " + str(len(chunks)) + ", batch size " + str(settings["batch_size"])
          + ", attempts " + str(args.attempts))
    runs = []
    for spec in specs:
        run = asyncio.run(run_provider(spec, chunks, ontology, store, run_id, args.attempts,
                                       settings, resumed))
        runs.append(run)
        counters = run["counters"]
        print("  " + spec["provider"] + ": " + str(counters["valid"]) + " valid of "
              + str(counters["attempted"]) + " attempted, " + str(counters["reused"])
              + " reused, " + str(counters["refusals"]) + " refusals")
    rows = []
    records = []
    for run in runs:
        rows.append(provider_row(run))
        records.extend(run["records"])
    edges: Dict[str, int] = {}
    for run in runs:
        for name, count in run["edge"].items():
            edges[name] = edges.get(name, 0) + count
    state = {"step": "02_extract", "run_id": run_id,
             "built_at": datetime.now(timezone.utc).isoformat(), "settings": settings,
             "selection": load_selection(), "chunks": len(chunks),
             "providers": rows, "edge_cases": edges}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with RECORDS_PATH.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    RUN_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print("  records " + str(len(records)) + " -> " + shown_path(RECORDS_PATH))
    print("  run state -> " + shown_path(RUN_STATE_PATH))
    print("  next: python app/extraction/03_report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
