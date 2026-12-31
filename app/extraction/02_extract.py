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

One clean run of its own, that cannot mix with anything already extracted:

      python app/extraction/02_extract.py --out-dir data/runs/2026-12-26-night \
          --sample 20 --concurrency 4 --no-cache

--out-dir puts every file the run writes in that folder, so the records, the trace, the
cache and the run state of an older run are neither read nor appended to. --sample N
picks N chunks spread over filing type, section and company, each one exactly one call
and one record, and writes their text into the same folder so the review sheet and the
scorer can read the run on its own.

Run:  python app/extraction/02_extract.py
      python app/extraction/02_extract.py --mode compare --providers gemini,groq
      python app/extraction/02_extract.py --limit 5 --concurrency 2
      python app/extraction/02_extract.py --per-form 5 --concurrency 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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
                                            preflight, read_json_lines, sanitise,
                                            say_unreadable, slice_text)
from app.extraction.extract_prompts import (MAX_ATTEMPTS, MAX_CHUNK_CHARS, MAX_ENTITIES,
                                            MAX_OUTPUT_TOKENS, MAX_RELATIONSHIPS, MIN_WORDS,
                                            TEMPERATURE, load_vocabulary, strict_schema,
                                            system_prompt)
from app.extraction.extract_run import (PROMPT_VERSION, Writer, backpressure_block,
                                        backpressure_lines, build_user_message, provider_row,
                                        recorded_ids, run_provider, set_records_dir)

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = DATA_DIR / "selection_manifest.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
TRACE_PATH = DATA_DIR / "trace.jsonl"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
CACHE_PATH = DATA_DIR / "cache.jsonl"
CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"
ENV_PATH = REPO_ROOT / ".env"
# Step 01's selection is shared by every run; a run folder keeps its own copy.
SELECTED_CHUNKS_PATH = REPO_ROOT / "data" / "extraction_phase" / "chunks.jsonl"

PROVIDER_CONCURRENCY = {"gemini": 10, "openrouter": 6, "groq": 3}
DEFAULT_CONCURRENCY = 4
DEFAULT_PROVIDERS = "gemini,openrouter,groq"


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run_paths(out_dir: str) -> Dict[str, Path]:
    """Every file one run writes, all inside the folder that run owns.

    With no --out-dir this is data/extraction_phase, exactly as before, so an ordinary
    run is unchanged. With one, nothing outside that folder is read or written: the
    records file, the trace, the cache and the run state belong to this run alone.
    """
    base = Path(out_dir).expanduser() if out_dir else DATA_DIR
    if not base.is_absolute():
        base = REPO_ROOT / base
    return {"base": base,
            "chunks": base / "chunks.jsonl",
            "manifest": base / "selection_manifest.json",
            "records": base / "records.jsonl",
            "records_dir": base / "records",
            "trace": base / "trace.jsonl",
            "state": base / "run_state.json",
            "cache": base / "cache.jsonl"}


def use_run_dir(paths: Dict[str, Path]) -> None:
    """Rebase this step, and the record writer, onto one run's own folder."""
    global DATA_DIR, CHUNKS_PATH, MANIFEST_PATH, RECORDS_PATH, RECORDS_DIR
    global TRACE_PATH, RUN_STATE_PATH, CACHE_PATH
    DATA_DIR = paths["base"]
    CHUNKS_PATH = paths["chunks"]
    MANIFEST_PATH = paths["manifest"]
    RECORDS_PATH = paths["records"]
    RECORDS_DIR = paths["records_dir"]
    TRACE_PATH = paths["trace"]
    RUN_STATE_PATH = paths["state"]
    CACHE_PATH = paths["cache"]
    set_records_dir(RECORDS_PATH, RECORDS_DIR)


def env_pairs(path: Path) -> List[Tuple[str, str]]:
    """KEY=VALUE lines from an env file: comments skipped, quotes stripped, order kept."""
    pairs: List[Tuple[str, str]] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return pairs
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            pairs.append((key, value))
    return pairs


def load_env_file(path: Path = None) -> None:
    """Read .env into the environment, leaving anything already set alone.

    A key that lives in .env is then found the same way a key exported in the shell is,
    which is what the README has always claimed. python-dotenv is used when it is
    installed; without it the same file is read directly, so a missing package can never
    turn into "provider key missing" halfway through a run.
    """
    env_path = Path(path) if path is not None else ENV_PATH
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for key, value in env_pairs(env_path):
            if key not in os.environ:
                os.environ[key] = value
        return
    load_dotenv(env_path, override=False)


def sample_pool(prepared: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The chunks a clean sample can be drawn from: one call and one record each.

    A boilerplate chunk gets an empty record without a request, so it is not a case worth
    a person's time. A chunk longer than the slice becomes two records under two chunk
    ids, so it would make the sample larger than the number asked for; both halves stay
    out, and the number left out is printed rather than hidden.
    """
    split = set()
    for item in prepared:
        if item.get("tail"):
            split.add(str(item["chunk_id"])[:-len("#tail")])
    pool = []
    for item in prepared:
        if item["empty"] or item.get("tail"):
            continue
        if str(item["chunk_id"]) in split:
            continue
        pool.append(item)
    return pool


def spread_by_ticker(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One chunk per company before any company gets a second, so no ticker dominates."""
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        ticker = str((item.get("metadata") or {}).get("company_ticker") or "")
        by_ticker.setdefault(ticker, []).append(item)
    for ticker in by_ticker:
        by_ticker[ticker].sort(key=lambda row: str(row["chunk_id"]))
    ordered: List[Dict[str, Any]] = []
    depth = 0
    while True:
        added = 0
        for ticker in sorted(by_ticker):
            rows = by_ticker[ticker]
            if depth < len(rows):
                ordered.append(rows[depth])
                added = added + 1
        if added == 0:
            break
        depth = depth + 1
    return ordered


def sample_chunks(pool: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """A stratified pick: one from each filing type and section before any gets a second.

    The pick is deterministic, so the same corpus always gives the same twenty chunks and
    a score taken tonight is comparable with one taken later. The result comes back in
    chunk id order, which is how it is written into the run folder.
    """
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for item in pool:
        metadata = item.get("metadata") or {}
        key = (str(metadata.get("filing_type") or ""), str(metadata.get("section") or ""))
        groups.setdefault(key, []).append(item)
    for key in groups:
        groups[key] = spread_by_ticker(groups[key])
    keys = sorted(groups)
    picked: List[Dict[str, Any]] = []
    depth = 0
    while len(picked) < count:
        added = 0
        for key in keys:
            if depth < len(groups[key]):
                picked.append(groups[key][depth])
                added = added + 1
                if len(picked) >= count:
                    break
        if added == 0:
            break
        depth = depth + 1
    return sorted(picked, key=lambda row: str(row["chunk_id"]))


def write_run_chunks(path: Path, prepared: List[Dict[str, Any]]) -> int:
    """The chunks this run extracted, in the run's own folder, with the text it sent.

    The review sheet, the scorer and the later stages all need the chunk text of exactly
    this run. Writing it beside the records means the run is readable on its own and a
    sheet can never be built from a different selection than the one that was extracted.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in prepared:
            row = dict(item["chunk"])
            row["text"] = item["text"]
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(prepared)


def print_sample(picked: List[Dict[str, Any]], asked: int, pool: int) -> None:
    """The chunks this run will call, one line each, printed before any call is made."""
    print("")
    print("Sample: " + str(len(picked)) + " chunk(s) asked for " + str(asked)
          + ", drawn from " + str(pool) + " usable chunk(s)")
    for item in picked:
        metadata = item.get("metadata") or {}
        print("  " + str(metadata.get("company_ticker") or "").ljust(7)
              + str(metadata.get("filing_type") or "").ljust(6)
              + ("Item " + str(metadata.get("section") or "")).ljust(10)
              + str(item["chunk_id"]).ljust(42)
              + str(len(item["text"])) + " chars")
    if len(picked) < asked:
        print("  only " + str(len(picked)) + " usable chunk(s) were available, not "
              + str(asked) + "; the score will rest on fewer cases than planned")
    print("")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which chunks, which providers, how many at once, and how patient to be."""
    parser = argparse.ArgumentParser(description="Extract every selected chunk, one per request.")
    parser.add_argument("--chunks", default="",
                        help="the selected chunks file (default: the run folder's own copy, "
                             "else data/extraction_phase/chunks.jsonl)")
    parser.add_argument("--out-dir", default="",
                        help="the folder this run owns; every file it writes goes there and "
                             "nothing outside it is read or appended to")
    parser.add_argument("--sample", type=int, default=0,
                        help="pick N chunks spread over filing type, section and company, one "
                             "call and one record each (0 means off)")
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
    rows, bad = read_json_lines(path)
    say_unreadable(path, bad)
    for row in rows:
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
    print("  duplicate canonical ids merged, the record kept")
    print("    " + str(sum(int(row.get("merged_duplicate_ids") or 0)
                          for row in state["providers"]))
          + "   (two names that slug to one id are one entity; the second name is an alias)")
    print("    of those, two different types merged")
    print("      " + str(sum(int(row.get("duplicate_type_conflicts") or 0)
                            for row in state["providers"]))
          + "   (the first type was kept; these are the ones to review)")
    print("  relationships dropped, the record kept")
    dropped = sum(int(row.get("relationships_dropped") or 0) for row in state["providers"])
    print("    " + str(dropped) + "   (one bad edge costs one edge, never the chunk)")
    by_reason: Dict[str, int] = {}
    for row in state["providers"]:
        for reason in (row.get("dropped_by_reason") or {}):
            by_reason[reason] = (by_reason.get(reason, 0)
                                 + int((row.get("dropped_by_reason") or {})[reason]))
    for reason in sorted(by_reason):
        print("      " + reason.ljust(44) + str(by_reason[reason]))
    print("  records written with every relationship dropped")
    print("    " + str(sum(int(row.get("all_edges_dropped") or 0)
                      for row in state["providers"]))
          + "   (the entities are kept and the record is written)")
    print("  catch-all edges dropped")
    print("    " + str(sum(int(row.get("catch_all_dropped") or 0) for row in state["providers"]))
          + "   (a MENTIONS edge: the record keeps its entities and its real edges)")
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
    sample = state.get("sample") or {}
    if sample:
        print("  " + "sample for this run".ljust(40) + str(sample.get("picked")) + " of "
              + str(sample.get("asked")) + " asked, " + str(sample.get("pool"))
              + " usable in the corpus")
    print("  " + "run folder".ljust(40) + str(state.get("run_dir") or shown_path(DATA_DIR)))
    print("  run state -> " + shown_path(RUN_STATE_PATH))
    print("  records   -> " + shown_path(RECORDS_PATH if state["mode"] == "chain"
                                         else RECORDS_DIR))
    print("  trace     -> " + shown_path(TRACE_PATH))


def main(argv: List[str] = None) -> int:
    load_env_file()
    args = parse_args(argv)
    paths = run_paths(args.out_dir)
    if args.out_dir:
        use_run_dir(paths)
    if args.clean_records:
        return clean_records()
    pickers = []
    for name, value in (("--limit", args.limit), ("--per-form", args.per_form),
                        ("--sample", args.sample)):
        if value > 0:
            pickers.append(name)
    if len(pickers) > 1:
        print(" and ".join(pickers) + " pick a run's chunks in different ways.")
        print("Use --sample for a spread of chunks, --per-form for a pilot that covers every "
              "filing type, or --limit for the first N chunks of the file, not more than one.")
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
    if args.chunks:
        chunks_path = Path(args.chunks)
    elif args.out_dir and paths["chunks"].exists():
        # A run folder that already has its own chunks is a resumed run of that sample.
        chunks_path = paths["chunks"]
    else:
        chunks_path = SELECTED_CHUNKS_PATH
    chunks = load_chunks(chunks_path)
    if not chunks:
        print("No selected chunks at " + str(chunks_path) + ".")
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
    sample = {}
    if args.sample > 0:
        # A clean sample is drawn before the checkpoint can shrink it, so the run folder
        # holds exactly the chunks this run was asked to extract.
        pool = sample_pool(prepared)
        prepared = sample_chunks(pool, args.sample)
        sample = {"asked": args.sample, "picked": len(prepared), "pool": len(pool)}
        print_sample(prepared, args.sample, len(pool))
        if args.out_dir:
            written_chunks = write_run_chunks(paths["chunks"], prepared)
            sample["chunks_written"] = written_chunks
    elif args.per_form > 0:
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
    state["sample"] = sample
    state["backpressure"] = backpressure_block(rows)
    state["run_dir"] = shown_path(paths["base"])
    state["allow_paid"] = bool(getattr(plan, "allow_paid", False))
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
    stopped = []
    for row in rows:
        if str(row.get("status") or "").startswith("stopped"):
            stopped.append(row)
    if stopped:
        attempted_total = 0
        for row in rows:
            attempted_total = attempted_total + int(row.get("attempted") or 0)
        print("")
        print("This run stopped before the corpus was finished: "
              + str(prepared_total - attempted_total) + " of " + str(prepared_total)
              + " chunks were not attempted.")
        for line in backpressure_lines(state["backpressure"]):
            print(line)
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
    rows, bad = read_json_lines(path)
    say_unreadable(path, bad)
    for row in rows:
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
