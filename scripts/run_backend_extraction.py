"""Run the Phase 1 extraction backend over the first N saved chunks.

Setup, in order:
1. Start Redis on this laptop (see the Redis notes in configs/backend.yaml).
2. Fill the provider model in configs/backend.yaml (OpenRouter; a priced
   model also needs allow_paid: true after a spend limit is approved).
3. Put your key in .env (OPENROUTER_API_KEY).
4. Set live_authorized: true in configs/backend.yaml, then:
   python scripts/run_backend_extraction.py

A re-run is safe for finished chunks: a chunk with a saved result is never
sent again. Retries and ambiguous timeouts can still send one chunk's text
to the provider more than once; on a free model that costs request quota,
on a priced one fractions of a cent.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import redis.asyncio as aioredis

from app.extraction import idempotency
from app.extraction.backend_config import (
    BackendConfigError, check_batch_size, check_chunk_count, check_key_prefix,
    check_labels_path, check_max_output_tokens, check_section_aware,
    load_backend_config,
)
from app.extraction.backend_runner import BackendRunner
from app.graph.ontology import OntologyError, load_ontology

CONFIG_PATH = Path("configs/backend.yaml")
# A stop in one of these needs a person: the same command would fail the same
# way, so the loop hands the corpus back instead of spending quota on it.
NEEDS_A_PERSON = frozenset({"authentication_error", "model_unavailable",
                            "request_error", "budget_exhausted"})
ONTOLOGY_PATH = Path("configs/ontology.json")
CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
REPORTS_ROOT = Path("reports")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the Phase 1 extraction backend over the first N saved chunks.")
    parser.add_argument("--chunks", type=int,
                        help="override chunk_count for this run only")
    parser.add_argument("--section-aware",
                        help="true or false, overrides section_aware for this run only")
    parser.add_argument("--key-prefix",
                        help="override key_prefix for this run only")
    parser.add_argument("--chunks-file",
                        help="read chunks from this file instead of " + str(CHUNKS_PATH))
    parser.add_argument("--labels",
                        help="score against this labels file for this run only")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="chunks per request; 1 (the default) is one chunk per request, "
                             "exactly as before. Nothing in the config can switch this on.")
    parser.add_argument("--max-output-tokens", type=int,
                        help="override max_output_tokens for every provider, this run only")
    parser.add_argument("--until-done", action="store_true",
                        help="keep running passes over the file until every chunk has a result")
    parser.add_argument("--max-wait-hours", type=float, default=12.0,
                        help="longest wait for a daily cap before handing back, default 12")
    return parser.parse_args(argv)


def apply_overrides(plan, args):
    """The plan with this run's command-line overrides, and what they were."""
    changes = {}
    recorded = {}
    if args.chunks is not None:
        changes["chunk_count"] = check_chunk_count(args.chunks)
        recorded["chunk_count"] = changes["chunk_count"]
    if args.section_aware is not None:
        if args.section_aware not in ("true", "false"):
            raise BackendConfigError("section_aware must be true or false")
        changes["section_aware"] = check_section_aware(args.section_aware == "true")
        recorded["section_aware"] = changes["section_aware"]
    if args.key_prefix is not None:
        changes["key_prefix"] = check_key_prefix(args.key_prefix)
        recorded["key_prefix"] = changes["key_prefix"]
    if args.labels is not None:
        changes["labels_path"] = check_labels_path(args.labels)
        recorded["labels_path"] = changes["labels_path"]
    if args.max_output_tokens is not None:
        size = check_max_output_tokens(args.max_output_tokens)
        changes["providers"] = [replace(item, max_output_tokens=size)
                                for item in plan.providers]
        recorded["max_output_tokens"] = size
    if args.batch_size != 1:
        recorded["batch_size"] = check_batch_size(args.batch_size)
    if not changes:
        return plan, recorded
    return replace(plan, **changes), recorded


async def unfinished_chunks(store, chunks, ontology, prefix):
    """The chunks with no stored result yet, so a pass never re-sends a finished one."""
    version = ontology.fingerprint()
    pending = []
    for chunk in chunks:
        key = idempotency.result_key(version, chunk, prefix)
        if not await store.exists(key):
            pending.append(chunk)
    return pending


def seconds_until_utc_midnight(now=None):
    """How long a daily cap has to clear, in seconds."""
    moment = now or datetime.now(timezone.utc)
    tomorrow = (moment + timedelta(days=1)).date()
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day,
                        tzinfo=timezone.utc)
    return max(0.0, (midnight - moment).total_seconds())


def read_chunks(path: Path, count: int) -> list:
    chunks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
            if len(chunks) >= count:
                break
    return chunks


def print_summary(summary: dict) -> None:
    print("")
    print("Run " + summary["run_id"] + " finished.")
    print("Chunks selected: " + str(summary["chunks_selected"]))
    outcomes = summary["outcomes"]
    print("  extracted now:        " + str(outcomes["accepted"]))
    print("  reused from cache:    " + str(outcomes["cached"]))
    print("  valid but empty:      " + str(outcomes["empty"]))
    print("  locked by another:    " + str(outcomes["locked"]))
    print("  dead-lettered:        " + str(outcomes["dead_lettered"]))
    print("  not started:          " + str(outcomes["remaining"]))
    print("  total accounted:      " + str(sum(outcomes.values())) + " of "
          + str(summary["chunks_selected"]))
    overrides = summary.get("overrides") or {}
    if overrides:
        print("Overrides for this run only: " + ", ".join(
            name + "=" + str(value) for name, value in sorted(overrides.items())))
    else:
        print("Overrides for this run only: none, config values as written")
    stopped = summary.get("stopped_early")
    if stopped is not None:
        print("")
        print("Stopped early: " + stopped["what_happened"] + ".")
        print("All finished chunks are saved; nothing crashed.")
        print("Run the same command again to continue from where it stopped.")
    print("")
    print("Benchmarks (measured this run):")
    print("  chunks per request: " + str(summary["chunks_per_request"])
          + " (one chunk per API call, by design; retries add calls, not chunks)")
    print("Wall time: " + str(summary["wall_seconds"]) + " seconds"
          + " (" + str(summary["chunks_per_minute"]) + " chunks/minute, measured)")
    for provider in summary["providers"]:
        print("")
        print("Provider " + provider["provider"] + " (" + provider["model"] + "):")
        print("  calls: " + str(provider["calls"]) + ", accepted: " + str(provider["accepted"]))
        print("  failures: " + (json.dumps(provider["failures"], sort_keys=True)
                               if provider["failures"] else "none"))
        print("  input tokens: " + str(provider["input_tokens"])
              + ", output tokens: " + str(provider["output_tokens"]))
        if provider["token_budget"] is not None:
            print("  token budget: " + str(provider["token_budget_used"]) + " of "
                  + str(provider["token_budget"])
                  + " counted (conservative: counted never falls below billed)")
        print("  spend: " + str(provider["spend_usd"]))
        print("  circuit breaker: " + provider["breaker"])
    print("")
    waiting = summary["dead_lettered_waiting_review"]
    if waiting:
        queue = summary.get("dead_letter_queue", "graphintel:dlq")
        print(str(waiting) + " chunk(s) sit in the cross-run dead-letter queue " + queue
              + " in Redis.")
        print("That queue keeps every chunk dead-lettered by any run until it is cleared, "
              "so it is not this run's count.")
        if outcomes["dead_lettered"]:
            print("This run added " + str(outcomes["dead_lettered"])
                  + "; those entries are in " + summary["reports_folder"] + "/dead-letter.jsonl")
    print_quality(summary["quality"])
    nodes = summary["graph_nodes"]
    print("Graph nodes: " + str(nodes["entity_mentions"]) + " mentions -> "
          + str(nodes["unique_nodes"]) + " unique nodes (" + str(nodes["duplicates_merged"])
          + " duplicates merged; " + nodes["rule"] + ")")
    print("Event log (every failure, limit and stop): " + summary["events_file"])
    print("Per-chunk outcomes and tokens: " + summary["reports_folder"] + "/results.jsonl")
    print("Summary saved to " + summary["reports_folder"] + "/summary.json")
    print(summary["measured"] + ". " + summary["not_measured"] + ".")


def print_quality(quality: dict) -> None:
    status = quality.get("status")
    if status != "scored against reviewed labels":
        print("Quality: " + str(status) + " - " + str(quality.get("reason")))
        return
    print("Quality against your reviewed labels (measured):")
    for name in ("entity_f1", "entity_precision", "entity_recall",
                 "relationship_f1", "relationship_precision", "relationship_recall",
                 "quote_containment_rate"):
        metric = quality.get(name, {})
        value = metric.get("value")
        shown = str(round(value, 3)) if isinstance(value, float) else "unavailable"
        print("  " + name + ": " + shown + " (" + str(metric.get("status")) + ")")
    coverage = quality.get("coverage", {})
    print("  reviewed labels: " + str(coverage.get("reviewed_labels"))
          + ", unreviewed: " + str(coverage.get("unreviewed_labels")))


async def run_until_done(store, ontology, plan, all_chunks, overrides,
                         max_wait_hours, batch_size=1):
    """Run pass after pass until every chunk has a result, or a person is needed."""
    pass_number = 0
    while True:
        pending = await unfinished_chunks(store, all_chunks, ontology, plan.key_prefix)
        print("")
        print("Pass " + str(pass_number + 1) + ": " + str(len(pending)) + " of "
              + str(len(all_chunks)) + " chunks still have no stored result.")
        if not pending:
            print("Every chunk has a stored result. Nothing left to send.")
            return 0
        batch = pending[:plan.chunk_count]
        runner = BackendRunner(plan, ontology, store, REPORTS_ROOT, overrides=overrides,
                               batch_size=batch_size)
        summary = await runner.run(batch)
        print_summary(summary)
        pass_number += 1
        stopped = summary.get("stopped_early")
        outcomes = summary["outcomes"]
        if stopped is not None and stopped["category"] in NEEDS_A_PERSON:
            print("")
            print("Stopped for a person: " + stopped["reason"])
            print("Fix that, then run the same command again to continue.")
            return 1
        if outcomes["accepted"] + outcomes["empty"] == 0:
            print("")
            print("No chunk was stored this pass, so another pass would repeat it.")
            print("Look at the run folder above, then run the same command again later.")
            return 1
        if stopped is not None and stopped["category"] == "daily_cap":
            wait = seconds_until_utc_midnight()
            if wait > max_wait_hours * 3600:
                print("")
                print("Daily cap reached and the next UTC day is "
                      + str(round(wait / 3600, 1)) + " hours away, past the "
                      + str(max_wait_hours) + " hour limit.")
                print("Run the same command again after the cap resets.")
                return 1
            print("")
            print("Daily cap reached. Waiting " + str(round(wait / 60, 1))
                  + " minutes for the next UTC day, then continuing.")
            await asyncio.sleep(wait)


async def amain(argv=None) -> int:
    args = parse_args(argv)
    try:
        plan = load_backend_config(CONFIG_PATH)
        ontology = load_ontology(ONTOLOGY_PATH)
        plan, overrides = apply_overrides(plan, args)
    except (BackendConfigError, OntologyError) as error:
        print("Config problem: " + str(error))
        return 1
    if not CHUNKS_PATH.exists():
        print("No chunks at " + str(CHUNKS_PATH) + ". Run scripts/build_chunks.py first.")
        return 1
    store = aioredis.from_url(plan.redis_url, decode_responses=True)
    try:
        await store.ping()
    except Exception:
        print("Cannot reach Redis at " + plan.redis_url + ".")
        print("Start Redis first, then run again. On Windows the simplest option")
        print("is Memurai (memurai.com, free developer edition) or Redis inside WSL:")
        print("  wsl --install, then in Ubuntu: sudo apt install redis-server")
        print("  and: redis-server")
        return 1
    source = Path(args.chunks_file) if args.chunks_file else CHUNKS_PATH
    if not source.exists():
        print("No chunks at " + str(source) + ". Run scripts/build_chunks.py first.")
        return 1
    all_chunks = read_chunks(source, 10 ** 9)
    chunks = all_chunks[:plan.chunk_count]
    if len(chunks) < plan.chunk_count:
        print("Only " + str(len(chunks)) + " chunks exist; running on those.")
    print("Selected " + str(len(chunks)) + " chunks, concurrency "
          + str(plan.concurrency) + ", providers: "
          + " then ".join(item.provider for item in plan.providers) + ".")
    try:
        if args.until_done:
            return await run_until_done(store, ontology, plan, all_chunks, overrides,
                                        args.max_wait_hours, args.batch_size)
        runner = BackendRunner(plan, ontology, store, REPORTS_ROOT, overrides=overrides,
                               batch_size=args.batch_size)
        summary = await runner.run(chunks)
    except ValueError as error:
        print("Run blocked: " + str(error))
        return 1
    finally:
        await store.aclose()
    print_summary(summary)
    return 0


def main() -> int:
    return asyncio.run(amain(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
