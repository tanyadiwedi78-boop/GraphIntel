"""Step 02 of the extraction phase: extract every selected chunk, one chunk per request.

The prompt and the schema are in extract_prompts.py, the request envelope in
extract_client.py, the pre-flight rules and the validator in extract_answers.py, and
the calls themselves in extract_run.py. This file decides what runs, in what order,
and what gets written.

What it does, in the order it does it:
- loads the selected chunks and prepares them once: sanitise the text, slice it to
  3,500 characters, drop the chunks that cannot hold a relationship, and mark the
  boilerplate chunks that will get an empty record without a request;
- loads the chunk ids already recorded and skips them before spawning any task;
- runs one provider at a time with a global semaphore (default 4) and a second
  semaphore per provider (Gemini 10, OpenRouter 6, Groq 3), so a slow provider
  cannot hold every worker;
- writes run_state.json, which step 03 turns into the report.

Two modes. `chain` (default) fills one corpus: the first provider takes chunks
until its cap or breaker stops it, then the next provider takes what is left. That
is how 2,000 chunks get done on free keys. `compare` sends every chunk to every
provider, which is the only way the three columns are comparable, and writes one
records file per provider.

Run:  python app/extraction/02_extract.py
      python app/extraction/02_extract.py --mode compare --providers gemini,groq
      python app/extraction/02_extract.py --limit 5 --concurrency 2
      python app/extraction/02_extract.py --per-form 5 --concurrency 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import result_cache
from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.extract_answers import (boilerplate_rule, empty_edges, metadata_block,
                                            preflight, sanitise, slice_text)
from app.extraction.extract_prompts import (MAX_ATTEMPTS, MAX_CHUNK_CHARS, MAX_ENTITIES,
                                            MAX_OUTPUT_TOKENS, MAX_RELATIONSHIPS, MIN_WORDS,
                                            TEMPERATURE, load_vocabulary, strict_schema,
                                            system_prompt)
from app.extraction.extract_run import (PROMPT_VERSION, Writer, build_user_message,
                                        provider_row, recorded_ids, run_provider)

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
TRACE_PATH = DATA_DIR / "trace.jsonl"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
CACHE_PATH = DATA_DIR / "cache.jsonl"
CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"

PROVIDER_CONCURRENCY = {"gemini": 10, "openrouter": 6, "groq": 3}
DEFAULT_CONCURRENCY = 4
DEFAULT_PROVIDERS = "gemini,openrouter,groq"


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which chunks, which providers, how many at once, and how patient to be."""
    parser = argparse.ArgumentParser(description="Extract every selected chunk, one per request.")
    parser.add_argument("--chunks", default=str(CHUNKS_PATH), help="the selected chunks file")
    parser.add_argument("--mode", default="chain", choices=("chain", "compare"),
                        help="chain fills one corpus across providers (default); "
                             "compare sends every chunk to every provider")
    parser.add_argument("--providers", default=DEFAULT_PROVIDERS,
                        help="which providers, in this order (default: " + DEFAULT_PROVIDERS + ")")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help="workers at once across all providers (default: "
                             + str(DEFAULT_CONCURRENCY) + ")")
    parser.add_argument("--gemini-concurrency", type=int, default=PROVIDER_CONCURRENCY["gemini"],
                        help="workers at once for Gemini")
    parser.add_argument("--openrouter-concurrency", type=int,
                        default=PROVIDER_CONCURRENCY["openrouter"],
                        help="workers at once for OpenRouter")
    parser.add_argument("--groq-concurrency", type=int, default=PROVIDER_CONCURRENCY["groq"],
                        help="workers at once for Groq")
    parser.add_argument("--attempts", type=int, default=MAX_ATTEMPTS,
                        help="attempts per chunk (default: " + str(MAX_ATTEMPTS) + ")")
    parser.add_argument("--rpm-scale", type=float, default=1.0,
                        help="multiply every provider's configured rpm (default: 1.0)")
    parser.add_argument("--no-probe-formats", dest="probe_formats", action="store_false",
                        help="skip the one probe call per provider and use the schema-first "
                             "ladder instead")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false",
                        help="ignore stored answers for this run, so a pilot after a fix "
                             "really calls the providers again")
    parser.add_argument("--no-export-json", dest="export_json", action="store_false",
                        help="skip writing records.json at the end of the run")
    parser.add_argument("--clean-records", action="store_true",
                        help="remove duplicate lines from the records files, keeping the newest "
                             "line per chunk id, then stop; nothing is extracted")
    parser.add_argument("--dump-raw", default="",
                        help="write the raw answer of the first chunk that fails the schema "
                             "to this path, once, so the failure can be read")
    parser.add_argument("--limit", type=int, default=0,
                        help="extract only the first N prepared chunks (0 means all)")
    parser.add_argument("--per-form", type=int, default=0, dest="per_form",
                        help="pilot sample: up to N chunks of each filing type, skipping the "
                             "chunks already recorded and the boilerplate ones (0 means off)")
    return parser.parse_args(argv)


def build_specs(plan: Any, args: argparse.Namespace) -> List[Dict[str, Any]]:
    """One spec per provider, in the order asked for, with its own worker limit."""
    overrides = {"gemini": args.gemini_concurrency, "openrouter": args.openrouter_concurrency,
                 "groq": args.groq_concurrency}
    specs = []
    wanted = []
    for name in str(args.providers or "").split(","):
        cleaned = name.strip()
        if cleaned:
            wanted.append(cleaned)
    for name in wanted:
        found = None
        for item in plan.providers:
            if item.provider == name:
                found = item
        if found is None:
            print("Provider " + name + " is not in configs/backend.yaml; skipping it.")
            continue
        output_limit = MAX_OUTPUT_TOKENS
        cap_source = "the constant MAX_OUTPUT_TOKENS"
        if found.max_output_tokens and found.max_output_tokens < output_limit:
            output_limit = found.max_output_tokens
            cap_source = "configs/backend.yaml (" + str(found.max_output_tokens) + ")"
        specs.append({"provider": found.provider, "model": found.model,
                      "max_output_tokens": output_limit, "output_cap": output_limit,
                      "cap_source": cap_source,
                      "provider_ceiling": found.max_output_tokens or 0,
                      "rpm": max(0.1, found.rpm * args.rpm_scale), "tpm": found.tpm,
                      "daily_request_cap": found.daily_request_cap,
                      "concurrency": max(1, overrides.get(name, 1))})
    return specs


def load_chunks(path: Path) -> List[dict]:
    """Every selected chunk, in file order."""
    if not path.exists():
        return []
    chunks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def prepare_chunk(chunk: dict, counts: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """Sanitise, slice and screen one chunk; None when a pre-flight rule drops it."""
    text, changed = sanitise(chunk.get("text"))
    if changed:
        counts["sanitised_text"] = counts["sanitised_text"] + 1
    text, sliced = slice_text(text, MAX_CHUNK_CHARS)
    if sliced:
        counts["sliced_text"] = counts["sliced_text"] + 1
    checked = preflight(text)
    if not checked["ok"]:
        counts[checked["reason"]] = counts[checked["reason"]] + 1
        return None
    rule = boilerplate_rule(text)
    empty = rule != ""
    if empty:
        counts["boilerplate_empty"] = counts["boilerplate_empty"] + 1
        name = "boilerplate_" + rule
        counts[name] = counts.get(name, 0) + 1
    prepared = {"chunk": chunk, "chunk_id": str(chunk.get("chunk_id") or ""), "text": text,
                "metadata": metadata_block(chunk), "empty": empty}
    return prepared


def tail_segment(chunk: dict, head: Dict[str, Any],
                 counts: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """The text past the slice, as its own request with its own chunk id.

    Her chunker keeps some chunks whole, and those are the only ones long enough to be
    cut, so the tail used to be lost. It gets a "#tail" id: an entity that appears in
    both halves is then two records for two windows, never one entity counted twice.
    """
    source, _ = sanitise(chunk.get("text"))
    if len(source) <= len(head["text"]):
        return None
    rest = source[len(head["text"]):].lstrip()
    if not rest:
        return None
    tail_text, cut_again = slice_text(rest, MAX_CHUNK_CHARS)
    if cut_again:
        # A chunk over twice the limit still loses text; counted so it is never silent.
        counts["tail_cut_again"] = counts["tail_cut_again"] + 1
    checked = preflight(tail_text)
    if not checked["ok"]:
        counts["tail_dropped_short"] = counts["tail_dropped_short"] + 1
        return None
    rule = boilerplate_rule(tail_text)
    empty = rule != ""
    if empty:
        counts["boilerplate_empty"] = counts["boilerplate_empty"] + 1
        name = "boilerplate_" + rule
        counts[name] = counts.get(name, 0) + 1
    counts["tail_chunks"] = counts["tail_chunks"] + 1
    tail_id = head["chunk_id"] + "#tail"
    tail_chunk = dict(chunk)
    tail_chunk["chunk_id"] = tail_id
    tail_chunk["text"] = tail_text
    metadata = metadata_block(chunk)
    metadata["chunk_id"] = tail_id
    return {"chunk": tail_chunk, "chunk_id": tail_id, "text": tail_text,
            "metadata": metadata, "empty": empty, "tail": True}


def prepare_chunks(chunks: List[dict]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Prepare every chunk once, so no provider pays the screening twice.

    One drop rule, so the arithmetic closes: rows read minus dropped equals
    prepared. Boilerplate is not a drop, it is a prepared chunk that gets an empty
    record without a call, and it is counted inside prepared.
    """
    counts = {"rows_read": len(chunks), "preflight_short": 0, "sliced_text": 0,
              "sanitised_text": 0, "boilerplate_empty": 0, "boilerplate_cover_page": 0,
              "boilerplate_furniture": 0, "kept": 0, "tail_chunks": 0,
              "tail_dropped_short": 0, "tail_cut_again": 0}
    prepared = []
    for chunk in chunks:
        item = prepare_chunk(chunk, counts)
        if item is None:
            continue
        prepared.append(item)
        tail = tail_segment(chunk, item, counts)
        if tail is not None:
            prepared.append(tail)
    counts["kept"] = len(prepared)
    return prepared, counts


def prepared_by_form(prepared: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many prepared chunks each filing type holds, so a pilot's share is visible."""
    counts: Dict[str, int] = {}
    for item in prepared:
        form = str((item.get("metadata") or {}).get("filing_type") or "")
        counts[form] = counts.get(form, 0) + 1
    return counts


def per_form_sample(prepared: List[Dict[str, Any]], done: set,
                    per_form: int) -> Dict[str, Any]:
    """Up to per_form chunks of each filing type, the ones that still need a call.

    A pilot has to cover more than one filing type, or its relationship yield says
    nothing about which form is worth extracting. A chunk that is already recorded
    would be skipped anyway, and a boilerplate chunk gets an empty record without a
    request, so neither may take a slot: the sample is all real calls.
    """
    picked: List[Dict[str, Any]] = []
    by_form: Dict[str, int] = {}
    skipped_recorded = 0
    skipped_boilerplate = 0
    for item in prepared:
        if item["chunk_id"] in done:
            skipped_recorded = skipped_recorded + 1
            continue
        if item["empty"]:
            skipped_boilerplate = skipped_boilerplate + 1
            continue
        form = str((item.get("metadata") or {}).get("filing_type") or "")
        if by_form.get(form, 0) >= per_form:
            continue
        by_form[form] = by_form.get(form, 0) + 1
        picked.append(item)
    return {"chunks": picked, "by_form": by_form, "prepared_by_form": prepared_by_form(prepared),
            "skipped_recorded": skipped_recorded, "skipped_boilerplate": skipped_boilerplate}


def ratio(numerator: int, denominator: int) -> Optional[float]:
    """A fraction, or None when the denominator is zero rather than a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 3)


def shown_ratio(value: Optional[float]) -> str:
    """A ratio as text, with a dash when there is no denominator to divide by."""
    if value is None:
        return "-"
    return str(value)


def pilot_yield_block(by_form: Dict[str, Dict[str, int]],
                      rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What this run produced itself, per filing type, with its calls counted apart.

    Step 03's whole-file yield averages every record ever written, so a record an
    older prompt version produced would sit inside the same number. This block is
    only this run: the records this run wrote and the calls that made them, with the
    format probe counted separately from the extraction calls.
    """
    records = 0
    relationships = 0
    forms: Dict[str, Dict[str, Any]] = {}
    for form in sorted(by_form):
        bucket = by_form[form]
        records = records + bucket["records"]
        relationships = relationships + bucket["relationships"]
        forms[form] = {"records": bucket["records"],
                       "relationships": bucket["relationships"],
                       "per_record": ratio(bucket["relationships"], bucket["records"]),
                       "zero": bucket["zero"]}
    extraction_calls = 0
    schema_valid = 0
    empty = 0
    probe_requests = 0
    tail_requests = 0
    for row in rows:
        extraction_calls = extraction_calls + int(row.get("attempted") or 0)
        schema_valid = schema_valid + int(row.get("valid") or 0)
        empty = empty + int(row.get("empty") or 0)
        probe_requests = probe_requests + int(row.get("probe_requests") or 0)
        tail_requests = tail_requests + int(row.get("tail_requests") or 0)
    return {"prompt_version": PROMPT_VERSION, "records": records,
            "relationships": relationships, "per_record": ratio(relationships, records),
            "by_form": forms, "extraction_calls": extraction_calls,
            "schema_valid": schema_valid, "empty": empty,
            "probe_requests": probe_requests, "tail_requests": tail_requests}


def checkpoint_pairs(path: Path) -> Tuple[set, set]:
    """Chunk ids already extracted, and the (provider, chunk id) pairs behind them.

    Reads the trace file, so an accepted answer counts as done and a failed one
    does not: a chunk that failed still deserves its next provider.
    """
    chunks_done = set()
    pairs = set()
    if not path.exists():
        return chunks_done, pairs
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id:
                chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
            if not chunk_id:
                continue
            if row.get("accepted") is False:
                continue
            chunks_done.add(chunk_id)
            pairs.add((str(row.get("provider") or ""), chunk_id))
    return chunks_done, pairs


def summarise(rows: List[Dict[str, Any]], mode: str, prepared_total: int,
              prep_counts: Dict[str, int], edge: Dict[str, int],
              prepared: List[Dict[str, Any]], done: set, records_written: int,
              resumed: bool, limit: int, skipped_in_run: int,
              pilot: Dict[str, Any] = None) -> Dict[str, Any]:
    """Everything step 03 needs, in one document.

    `selected` is the number of rows step 01 wrote, `prepared` is what survived the
    one drop rule, and `for_this_run` is what the limit left. Keeping the three
    apart is what makes the printed arithmetic close.
    """
    by_provider: Dict[str, int] = {}
    for row in rows:
        by_provider[row["provider"]] = row["valid"]
    never = 0
    for item in prepared:
        if item["chunk_id"] not in done:
            never = never + 1
    for name in ("preflight_short", "boilerplate_empty", "boilerplate_cover_page",
                 "boilerplate_furniture", "sliced_text", "sanitised_text",
                 "tail_chunks", "tail_dropped_short", "tail_cut_again"):
        edge[name] = prep_counts.get(name, 0)
    return {"step": "02_extract", "built_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "chunks": {"selected": prep_counts.get("rows_read", 0),
                       "prepared": prepared_total,
                       "for_this_run": len(prepared),
                       "limit": limit,
                       "dropped_short": prep_counts.get("preflight_short", 0),
                       "dropped_other": 0,
                       "skipped_checkpoint": skipped_in_run,
                       "records_written": records_written,
                       "never_extracted": never,
                       "by_provider": by_provider},
            "reconciliation": reconcile({"for_this_run": len(prepared),
                                         "skipped_checkpoint": skipped_in_run,
                                         "records_written": records_written,
                                         "never_extracted": never}),
            "preflight": prep_counts, "providers": rows, "edge_cases": edge,
            "resumed": resumed, "pilot": pilot or {}}


def reconcile(chunks: Dict[str, int]) -> Dict[str, Any]:
    """Every chunk in the run in exactly one terminal bucket, and whether they add up."""
    total = (chunks["skipped_checkpoint"] + chunks["records_written"]
             + chunks["never_extracted"])
    return {"skipped_checkpoint": chunks["skipped_checkpoint"],
            "records_written": chunks["records_written"],
            "never_extracted": chunks["never_extracted"],
            "sum": total, "in_run": chunks["for_this_run"],
            "ok": total == chunks["for_this_run"],
            "difference": total - chunks["for_this_run"]}


def edge_count(state: Dict[str, Any], name: str) -> int:
    """How many times one edge case happened, from the run's own counters."""
    return int((state.get("edge_cases") or {}).get(name, 0))


def limit_line(provider: str, run: Dict[str, Any]) -> str:
    """One line saying which limit the provider hit, so a throttle is never read as a wall."""
    counters = run["counters"]
    waits = int(counters.get("minute_limits") or 0)
    days = int(counters.get("daily_limits") or 0)
    if run.get("skipped"):
        return ("  " + provider + ": " + str(waits) + " per-minute limits in a row, provider "
                "skipped for this run; its chunks go to the next provider")
    if days:
        return ("  " + provider + ": " + str(waits) + " per-minute waits, "
                + str(days) + " daily limit, breaker tripped (daily limit reached)")
    if waits == 1:
        return "  " + provider + ": 1 per-minute wait, breaker not tripped"
    return "  " + provider + ": " + str(waits) + " per-minute waits, breaker not tripped"


def print_summary(state: Dict[str, Any]) -> None:
    """The numbers a person reads before trusting the run."""
    print("")
    print("Step 02: extract, mode " + state["mode"])
    chunks = state["chunks"]
    print("  " + "chunks selected".ljust(40) + str(chunks["selected"]))
    print("  " + ("dropped, under " + str(MIN_WORDS) + " words").ljust(40)
          + str(chunks["dropped_short"]))
    tails = int((state.get("preflight") or {}).get("tail_chunks") or 0)
    print("  " + "chunks prepared".ljust(40) + str(chunks["prepared"])
          + "   (= " + str(chunks["selected"]) + " read - " + str(chunks["dropped_short"])
          + " dropped + " + str(tails) + " tails)")
    if chunks["limit"]:
        print("  " + "limit applied".ljust(40) + str(chunks["limit"])
              + "   (this run used " + str(chunks["for_this_run"]) + ")")
    pilot = state.get("pilot") or {}
    if pilot:
        print("  " + "pilot sample, per filing type".ljust(40)
              + str(chunks["for_this_run"]) + " chunks, all of them calls")
        for form in sorted(pilot.get("by_form") or {}):
            print("    " + str(form).ljust(10) + str(pilot["by_form"][form])
                  + " of " + str((pilot.get("prepared_by_form") or {}).get(form, 0))
                  + " prepared")
        print("  " + "  skipped, already recorded".ljust(40)
              + str(pilot.get("skipped_recorded", 0)))
        print("  " + "  skipped, boilerplate".ljust(40)
              + str(pilot.get("skipped_boilerplate", 0)))
    pilot_yield = state.get("pilot_yield") or {}
    if pilot_yield:
        print("  " + "pilot yield, this run only".ljust(40)
              + str(pilot_yield.get("prompt_version", "")))
        print("    " + "extraction calls".ljust(32) + str(pilot_yield["extraction_calls"])
              + "   (+ " + str(pilot_yield["probe_requests"]) + " format probe)")
        print("    " + "records written".ljust(32) + str(pilot_yield["records"]))
        print("    " + "schema valid".ljust(32) + str(pilot_yield["schema_valid"]))
        print("    " + "empty but valid".ljust(32) + str(pilot_yield["empty"]))
        print("    " + "relationships per record".ljust(32)
              + shown_ratio(pilot_yield["per_record"]))
        print("    " + "of those, tail requests".ljust(32)
              + str(pilot_yield.get("tail_requests", 0))
              + "   (the text past the cut, one extra call each)")
        for form in sorted(pilot_yield["by_form"]):
            bucket = pilot_yield["by_form"][form]
            print("    " + ("form " + form).ljust(32) + str(bucket["records"])
                  + " records, " + str(bucket["relationships"]) + " rel, "
                  + shown_ratio(bucket["per_record"]) + "/record, "
                  + str(bucket["zero"]) + " zero")
    print("  " + "boilerplate, no call".ljust(40) + str(state["preflight"]["boilerplate_empty"])
          + "   (counted inside prepared)")
    print("  " + "  cover page rule".ljust(40)
          + str(state["preflight"].get("boilerplate_cover_page", 0)))
    print("  " + "  furniture rule".ljust(40)
          + str(state["preflight"].get("boilerplate_furniture", 0)))
    cache = state.get("cache") or {}
    if cache.get("bypassed"):
        print("  " + "answer cache bypassed".ljust(40) + str(cache.get("ignored", 0))
              + " stored answers ignored, nothing written to it")
    print("  " + "records written".ljust(40) + str(chunks["records_written"]))
    print("  " + "chunks never extracted".ljust(40) + str(chunks["never_extracted"]))
    print("  " + "already recorded, skipped".ljust(40) + str(chunks["skipped_checkpoint"]))
    check = state["reconciliation"]
    line = ("  " + str(check["skipped_checkpoint"]) + " skipped + "
            + str(check["records_written"]) + " recorded + "
            + str(check["never_extracted"]) + " never = " + str(check["sum"])
            + " of " + str(check["in_run"]) + " in this run")
    print("  " + "reconciliation".ljust(40) + line)
    if not check["ok"]:
        print("    DOES NOT CLOSE: off by " + str(check["difference"]))
    print("")
    print("  " + "provider".ljust(12) + "attempted".rjust(10) + "valid".rjust(8)
          + "schema".rjust(8) + "failed".rjust(8) + "retries".rjust(9)
          + "breaker".rjust(9) + "p50s".rjust(8) + "p95s".rjust(8) + "tokens in/out".rjust(16))
    for row in state["providers"]:
        print("  " + str(row["provider"]).ljust(12) + str(row["attempted"]).rjust(10)
              + str(row["valid"]).rjust(8) + str(row["schema_errors"]).rjust(8)
              + str(row["failed"]).rjust(8) + str(row["retries"]).rjust(9)
              + str(row["breaker_trips"]).rjust(9) + str(row["latency_p50"]).rjust(8)
              + str(row["latency_p95"]).rjust(8)
              + (str(row["input_tokens"]) + "/" + str(row["output_tokens"])).rjust(16))
        if row["status"] != "ran":
            print("    " + row["status"])
    print("")
    print("  output cap per provider")
    for row in state["providers"]:
        print("    " + str(row["provider"]).ljust(11) + str(row.get("output_cap", "")).ljust(8)
              + "tokens, from " + str(row.get("cap_source", "")))
    print("  requests-a-minute waits")
    print("    " + str(sum(int(row.get("rpm_waits") or 0) for row in state["providers"]))
          + "   ("
          + str(round(sum(float(row.get("rpm_wait_seconds") or 0.0)
                          for row in state["providers"]), 1))
          + " seconds held back by the requests-a-minute limit)")
    print("  token window waits")
    print("    " + str(sum(int(row.get("token_waits") or 0) for row in state["providers"]))
          + "   ("
          + str(round(sum(float(row.get("token_wait_seconds") or 0.0)
                          for row in state["providers"]), 1))
          + " seconds held back by the tokens-a-minute budget)")
    print("  server errors, retried")
    print("    " + str(sum(int(row.get("server_retries") or 0) for row in state["providers"]))
          + "   (5xx from "
          + str(sum(int(row.get("server_errors") or 0) for row in state["providers"]))
          + " responses; never trips the breaker)")
    print("  truncated, retried at a higher cap")
    print("    " + str(sum(int(row.get("truncated_retried") or 0) for row in state["providers"]))
          + "   (still truncated after the retry: "
          + str(sum(int(row.get("truncated_failed") or 0) for row in state["providers"])) + ")")
    print("")
    print("  answers with entities but no relationships")
    print("    " + str(sum(int(row.get("entity_only") or 0) for row in state["providers"]))
          + "   (the model returned no relationship for a chunk that named entities)")
    print("  relationships rejected for evidence not in the chunk")
    print("    " + str(sum(int(row.get("evidence_rejected") or 0)
                          for row in state["providers"]))
          + "   (one rejected relationship rejects its whole record)")
    print("")
    print("  failed calls, with the body that came back:")
    shown = 0
    for row in state["providers"]:
        for kind in sorted(row.get("failed_examples") or {}):
            shown = shown + 1
            print("    " + str(row["provider"]).ljust(11) + kind.ljust(20)
                  + str(row["failed_examples"][kind]))
    if shown == 0:
        print("    none")
    print("")
    print("  format probes, one decision per provider:")
    for row in state["providers"]:
        print("    " + str(row["provider"]).ljust(11) + str(row.get("format", "")).ljust(34)
              + str(row.get("probe_requests", 0)) + " call(s)")
    print("")
    print("  schema failures, with an example each:")
    failures = 0
    for row in state["providers"]:
        reasons = row.get("schema_errors_by_reason") or {}
        examples = row.get("examples") or {}
        for reason in sorted(reasons):
            failures = failures + reasons[reason]
            print("    " + str(row["provider"]).ljust(11) + str(reasons[reason]).rjust(4)
                  + " x " + reason)
            example = examples.get(reason, "")
            if example:
                print("        example: " + example)
    if failures == 0:
        print("    none")
    print("")
    print("  " + "self-references resolved".ljust(40)
          + str(edge_count(state, "self_reference_resolved"))
          + "   (renamed to the ticker's canonical id)")
    print("  " + "self-reference entities dropped".ljust(40)
          + str(edge_count(state, "self_reference_dropped"))
          + "   (no ticker, or a relationship that would point at itself)")
    print("  run state -> " + shown_path(RUN_STATE_PATH))
    print("  records   -> " + shown_path(RECORDS_PATH if state["mode"] == "chain"
                                         else RECORDS_DIR))
    print("  trace     -> " + shown_path(TRACE_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    if args.clean_records:
        return clean_records()
    if args.per_form > 0 and args.limit > 0:
        print("--limit and --per-form pick a run's chunks in two different ways.")
        print("Use --per-form for a pilot that covers every filing type, or --limit for the "
              "first N chunks of the file, not both.")
        return 1
    try:
        plan = load_backend_config(CONFIG_PATH)
    except BackendConfigError as error:
        # The model and the limits are named in that file, so the message names it too.
        print("Cannot use " + shown_path(CONFIG_PATH) + ": " + str(error))
        if "model" in str(error):
            print("The key is 'model:', under backend.providers in that file.")
        return 1
    if not plan.live_authorized:
        # The gate comes first: nothing is read or called while live calls are switched off.
        print("configs/backend.yaml has live_authorized: false.")
        print("Set it to true on run day; no provider is called before that.")
        return 2
    vocabulary = load_vocabulary()
    chunks = load_chunks(Path(args.chunks))
    if not chunks:
        print("No selected chunks at " + str(args.chunks) + ".")
        print("Run python app/extraction/01_select_chunks.py first.")
        return 1
    specs = build_specs(plan, args)
    if not specs:
        print("None of the providers asked for are configured in configs/backend.yaml.")
        return 1
    prepared, prep_counts = prepare_chunks(chunks)
    prepared_total = len(prepared)
    resumed = RUN_STATE_PATH.exists()
    done, pairs = checkpoint_pairs(TRACE_PATH)
    if args.mode == "compare":
        done = set()
    if args.mode == "chain":
        # Records are the other half of the checkpoint: a chunk that has a line in the
        # records file is already done, even if its trace row never landed.
        for path in record_files():
            done = done | recorded_ids(path)
    pilot = None
    if args.per_form > 0:
        # The sample needs the checkpoint first: a chunk that is already recorded must
        # not take one of its slots.
        pilot = per_form_sample(prepared, done, args.per_form)
        prepared = pilot["chunks"]
    elif args.limit > 0:
        prepared = prepared[:args.limit]
    skipped_in_run = 0
    for item in prepared:
        if item["chunk_id"] in done:
            skipped_in_run = skipped_in_run + 1
    prep_counts["checkpoint_skipped"] = skipped_in_run
    settings_base = {"system": system_prompt(vocabulary), "vocabulary": vocabulary,
                     "schema": strict_schema(vocabulary),
                     "attempts": max(1, args.attempts),
                     "prompt_version": PROMPT_VERSION,
                     "schema_version": vocabulary.get("schema_version", ""),
                     "response_mode": "schema, json_object on refusal",
                     "user_for": build_user_message,
                     "probe": args.probe_formats, "ladder": not args.probe_formats,
                     "use_cache": args.use_cache,
                     "dump_path": args.dump_raw, "dumped": [],
                     "global_sem": asyncio.Semaphore(max(1, args.concurrency))}
    writer = Writer(TRACE_PATH)
    store = result_cache.FileStore(CACHE_PATH)
    run_id = ("run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-"
              + uuid.uuid4().hex[:6])
    edge = empty_edges()
    rows = []
    for spec in specs:
        if args.mode == "compare":
            remaining = prepared
        else:
            remaining = []
            for item in prepared:
                if item["chunk_id"] not in done:
                    remaining.append(item)
        # How many of this provider's chunks an earlier run had already recorded.
        skipped = len(prepared) - len(remaining)
        run = asyncio.run(run_provider(spec, remaining, run_id, vocabulary, store, writer,
                                       args.mode, settings_base, done))
        if args.mode == "chain" and skipped:
            run["counters"]["skipped_checkpoint"] = run["counters"]["skipped_checkpoint"] + skipped
            run["edge"]["checkpoint_skipped"] = run["edge"]["checkpoint_skipped"] + skipped
        for name, count in run["edge"].items():
            edge[name] = edge.get(name, 0) + count
        rows.append(provider_row(run))
        if args.mode == "chain" and run["breaker"]:
            print(spec["provider"] + " stopped: " + run["breaker"]
                  + "; the chunks it did not reach go to the next provider")
        if run["counters"].get("minute_limits") or run["counters"].get("daily_limits"):
            print(limit_line(spec["provider"], run))
    writer.close()
    if args.export_json:
        for path in record_files():
            if path.exists():
                written_json = export_records_json(path)
                print("  records json -> " + shown_path(path.with_suffix(".json"))
                      + "  (" + str(written_json) + " records)")
    if args.dump_raw:
        if settings_base["dumped"]:
            print("Raw answer of chunk " + str(settings_base["dumped"][0])
                  + " written to " + str(args.dump_raw))
        else:
            print("--dump-raw was set but no answer failed the schema, so nothing was written.")
    written = writer.written
    edge["duplicate_record_skipped"] = writer.duplicates
    pilot_yield = pilot_yield_block(writer.by_form, rows)
    cache_ignored = 0
    for row in rows:
        cache_ignored = cache_ignored + int(row.get("cache_ignored") or 0)
    state = summarise(rows, args.mode, prepared_total, prep_counts, edge, prepared, done,
                      written, resumed, args.limit, skipped_in_run, pilot)
    state["run_id"] = run_id
    state["pilot_yield"] = pilot_yield
    state["cache"] = {"bypassed": not args.use_cache, "ignored": cache_ignored}
    state["settings"] = {"concurrency": args.concurrency, "attempts": args.attempts,
                         "temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS,
                         "max_entities": MAX_ENTITIES, "max_relationships": MAX_RELATIONSHIPS,
                         "chunk_char_limit": MAX_CHUNK_CHARS,
                         "prompt_version": PROMPT_VERSION,
                         "schema_version": vocabulary.get("schema_version", ""),
                         "response_mode": "schema, json_object on refusal"}
    manifest = load_manifest()
    if manifest:
        state["selection"] = {"source": manifest.get("source"),
                              "filters": manifest.get("filters"),
                              "counts": manifest.get("counts"),
                              "by_ticker": manifest.get("by_ticker")}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUN_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print_summary(state)
    return 0


def clean_records() -> int:
    """Keep the newest line per chunk id in every records file, and say what was removed.

    This never runs as part of an extraction: it is a deliberate flag, because
    deleting a line from her results file is her decision, not a side effect.
    """
    targets = [RECORDS_PATH]
    if RECORDS_DIR.exists():
        for item in sorted(RECORDS_DIR.glob("*.jsonl")):
            targets.append(item)
    cleaned = 0
    for path in targets:
        if not path.exists():
            continue
        lines = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    lines.append(line.rstrip("\n"))
        newest: Dict[str, str] = {}
        order: List[str] = []
        for line in lines:
            row = json.loads(line)
            chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
            if chunk_id not in newest:
                order.append(chunk_id)
            newest[chunk_id] = line
        kept = []
        for chunk_id in order:
            kept.append(newest[chunk_id])
        temp = path.with_name(path.name + ".tmp")
        temp.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        temp.replace(path)
        dropped = len(lines) - len(kept)
        print("Records cleanup: " + shown_path(path))
        print("  " + "lines read".ljust(18) + str(len(lines)))
        print("  " + "chunks kept".ljust(18) + str(len(kept)))
        print("  " + "lines dropped".ljust(18) + str(dropped))
        print("  " + "written".ljust(18) + str(len(kept))
              + " lines, the newest line kept for each chunk id")
        exported = export_records_json(path)
        print("  " + "records json".ljust(18) + shown_path(path.with_suffix(".json"))
              + "  (" + str(exported) + " records)")
        cleaned = cleaned + 1
    if cleaned == 0:
        print("No records file to clean at " + shown_path(RECORDS_PATH) + ".")
    return 0


def export_records_json(path: Path) -> int:
    """Her records as one JSON array, newest line per chunk id, keys in her order.

    This is a view of the jsonl file, not a second source of truth: it is rewritten
    from the jsonl every time, so the two can never drift.
    """
    newest: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
                if chunk_id not in newest:
                    order.append(chunk_id)
                newest[chunk_id] = row
    records = []
    for chunk_id in order:
        row = newest[chunk_id]
        records.append({"metadata": row.get("metadata") or {},
                        "entities": row.get("entities") or [],
                        "relationships": row.get("relationships") or []})
    out = path.with_suffix(".json")
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(records)


def record_files() -> List[Path]:
    """Every records file this phase writes to."""
    paths = [RECORDS_PATH]
    if RECORDS_DIR.exists():
        for item in sorted(RECORDS_DIR.glob("*.jsonl")):
            paths.append(item)
    return paths


def count_lines(path: Path) -> int:
    """How many lines a file holds, without reading it into memory."""
    if not path.exists():
        return 0
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                total = total + 1
    return total


def count_lines_dir(path: Path) -> int:
    """How many record lines every file in a directory holds."""
    if not path.exists():
        return 0
    total = 0
    for item in sorted(path.glob("*.jsonl")):
        total = total + count_lines(item)
    return total


def load_manifest() -> Dict[str, Any]:
    """The selection manifest, when step 01 has written one."""
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
