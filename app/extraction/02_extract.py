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
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import result_cache
from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.extract_answers import empty_edges, is_boilerplate, metadata_block, preflight, sanitise, slice_text
from app.extraction.extract_prompts import (MAX_ATTEMPTS, MAX_CHUNK_CHARS, MAX_ENTITIES,
                                            MAX_OUTPUT_TOKENS, MAX_RELATIONSHIPS, TEMPERATURE,
                                            load_vocabulary, strict_schema, system_prompt)
from app.extraction.extract_run import (PROMPT_VERSION, Writer, build_user_message,
                                        provider_row, run_provider)

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
TRACE_PATH = DATA_DIR / "trace.jsonl"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
CACHE_PATH = DATA_DIR / "cache.jsonl"
CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"

# The extraction model for Gemini. configs/backend.yaml names gemini-4-hydrogen,
# whose free tier allows about 20 requests a day, which cannot carry a 2,000-chunk
# run; gemini-3.5-flash-lite carries the free daily allowance this phase needs.
# Change this one line to extract with another Gemini model.
GEMINI_EXTRACTION_MODEL = "gemini-3.5-flash-lite"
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
    parser.add_argument("--limit", type=int, default=0,
                        help="extract only the first N prepared chunks (0 means all)")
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
        if found.max_output_tokens and found.max_output_tokens < output_limit:
            output_limit = found.max_output_tokens
        model = found.model
        if found.provider == "gemini":
            model = GEMINI_EXTRACTION_MODEL
        specs.append({"provider": found.provider, "model": model,
                      "max_output_tokens": output_limit,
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
    empty = is_boilerplate(text)
    if empty:
        counts["boilerplate_empty"] = counts["boilerplate_empty"] + 1
    prepared = {"chunk": chunk, "chunk_id": str(chunk.get("chunk_id") or ""), "text": text,
                "metadata": metadata_block(chunk), "empty": empty}
    return prepared


def prepare_chunks(chunks: List[dict]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Prepare every chunk once, so no provider pays the screening twice."""
    counts = {"preflight_short": 0, "preflight_low_alpha": 0, "sliced_text": 0,
              "sanitised_text": 0, "boilerplate_empty": 0, "kept": 0}
    prepared = []
    for chunk in chunks:
        item = prepare_chunk(chunk, counts)
        if item is None:
            continue
        prepared.append(item)
    counts["kept"] = len(prepared)
    return prepared, counts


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


def summarise(rows: List[Dict[str, Any]], mode: str, prepared: List[Dict[str, Any]],
              prep_counts: Dict[str, int], edge: Dict[str, int], done: set,
              records_written: int, resumed: bool) -> Dict[str, Any]:
    """Everything step 03 needs, in one document."""
    by_provider: Dict[str, int] = {}
    for row in rows:
        by_provider[row["provider"]] = row["valid"]
    never = 0
    for item in prepared:
        if item["chunk_id"] not in done:
            never = never + 1
    for name in ("preflight_short", "preflight_low_alpha", "boilerplate_empty",
                 "sliced_text", "sanitised_text"):
        edge[name] = prep_counts.get(name, 0)
    return {"step": "02_extract", "built_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode, "chunks": {"selected": len(prepared) + prep_counts["preflight_short"]
                                     + prep_counts["preflight_low_alpha"],
                                     "prepared": len(prepared),
                                     "records_written": records_written,
                                     "never_extracted": never,
                                     "by_provider": by_provider},
            "preflight": prep_counts, "providers": rows, "edge_cases": edge,
            "resumed": resumed}


def print_summary(state: Dict[str, Any]) -> None:
    """The numbers a person reads before trusting the run."""
    print("")
    print("Step 02: extract, mode " + state["mode"])
    print("  " + "chunks selected".ljust(32) + str(state["chunks"]["selected"]))
    print("  " + "chunks prepared".ljust(32) + str(state["chunks"]["prepared"]))
    print("  " + "records written".ljust(32) + str(state["chunks"]["records_written"]))
    print("  " + "chunks never extracted".ljust(32) + str(state["chunks"]["never_extracted"]))
    print("  " + "dropped, under 35 words".ljust(32) + str(state["preflight"]["preflight_short"]))
    print("  " + "dropped, under 55% letters".ljust(32)
          + str(state["preflight"]["preflight_low_alpha"]))
    print("  " + "boilerplate, no call".ljust(32) + str(state["preflight"]["boilerplate_empty"]))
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
    print("  run state -> " + shown_path(RUN_STATE_PATH))
    print("  records   -> " + shown_path(RECORDS_PATH if state["mode"] == "chain"
                                         else RECORDS_DIR))
    print("  trace     -> " + shown_path(TRACE_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    try:
        plan = load_backend_config(CONFIG_PATH)
    except BackendConfigError as error:
        print("Config problem: " + str(error))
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
    if args.limit > 0:
        prepared = prepared[:args.limit]
        prep_counts["kept"] = len(prepared)
    resumed = RUN_STATE_PATH.exists()
    done, pairs = checkpoint_pairs(TRACE_PATH)
    if args.mode == "compare":
        done = set()
    settings_base = {"system": system_prompt(vocabulary), "vocabulary": vocabulary,
                     "schema": strict_schema(vocabulary),
                     "attempts": max(1, args.attempts),
                     "prompt_version": PROMPT_VERSION,
                     "schema_version": vocabulary.get("schema_version", ""),
                     "response_mode": "schema, json_object on refusal",
                     "user_for": build_user_message,
                     "global_sem": asyncio.Semaphore(max(1, args.concurrency))}
    writer = Writer(TRACE_PATH)
    store = result_cache.FileStore(CACHE_PATH)
    run_id = "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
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
        skipped = len(prepared) - len(remaining)
        run = asyncio.run(run_provider(spec, remaining, run_id, vocabulary, store, writer,
                                       args.mode, settings_base, done))
        if args.mode == "chain" and skipped:
            run["counters"]["skipped_checkpoint"] = run["counters"]["skipped_checkpoint"] + skipped
            run["edge"]["checkpoint_skipped"] = run["edge"]["checkpoint_skipped"] + skipped
            prep_counts["checkpoint_skipped"] = prep_counts.get("checkpoint_skipped", 0) + skipped
        for name, count in run["edge"].items():
            edge[name] = edge.get(name, 0) + count
        rows.append(provider_row(run))
        if args.mode == "chain" and run["breaker"]:
            print(spec["provider"] + " stopped: " + run["breaker"]
                  + "; the chunks it did not reach go to the next provider")
    writer.close()
    written = accepted_records(TRACE_PATH, run_id)
    state = summarise(rows, args.mode, prepared, prep_counts, edge, done, written, resumed)
    state["run_id"] = run_id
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


def accepted_records(path: Path, run_id: str) -> int:
    """How many records this run wrote, counted from the trace it wrote them from."""
    if not path.exists():
        return 0
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("run_id") == run_id and row.get("accepted"):
                total = total + 1
    return total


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
