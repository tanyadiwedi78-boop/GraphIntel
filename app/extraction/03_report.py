"""Step 03 of the extraction phase: one report for the run step 02 recorded.

It reads data/extraction_phase/run_state.json, the records and the trace, and
writes reports/extraction_phase/report.md and report.json.

The report leads with the numbers a run is judged by: latency (p50, p95, average),
tokens in and out, tokens per second, valid JSON percentage, schema validation
percentage, entities and relationships per chunk, and requests per 1,000 chunks.
Valid JSON and schema validation are kept apart on purpose: the first is "it parsed
as JSON at all", the second is "it parsed and satisfied the structure". Neither
implies the other.

Money is not printed as a currency figure, because every configured model is free
tier and a fake rupee number would be worse than none. The real budget figure on a
free tier is requests per 1,000 chunks, so that is the one reported.

Schema failures are listed with their reason, a count and one truncated example,
so a line like "entity 1 type COMPANY is not in the vocabulary" can be acted on.

Precision, recall and F1 need gold labels: pass --labels with a JSON file mapping
chunk id to reviewed entities and relationships. Without it the report says they
are not measured rather than printing zero.

Run:  python app/extraction/03_report.py
      python app/extraction/03_report.py --labels data/gold_labels.json
      python app/extraction/03_report.py --last 19
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import (is_the_registrant, read_json_lines,
                                                say_unreadable, slugify)
from app.extraction.extract_run import backpressure_block, backpressure_lines

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
RUN_STATE_PATH = DATA_DIR / "run_state.json"
RECORDS_PATH = DATA_DIR / "records.jsonl"
RECORDS_DIR = DATA_DIR / "records"
TRACE_PATH = DATA_DIR / "trace.jsonl"
REPORTS_DIR = REPO_ROOT / "reports" / "extraction_phase"
REPORT_JSON = REPORTS_DIR / "report.json"
REPORT_MARKDOWN = REPORTS_DIR / "report.md"


def use_run_dir(out_dir: str) -> Path:
    """Read one run's own folder and write the report back into it.

    A run that was told to keep its files to itself must not have its report read from,
    or written over, the folder an older run left behind. The default is unchanged.
    """
    global DATA_DIR, RUN_STATE_PATH, RECORDS_PATH, RECORDS_DIR, TRACE_PATH
    global REPORTS_DIR, REPORT_JSON, REPORT_MARKDOWN
    base = Path(out_dir).expanduser()
    if not base.is_absolute():
        base = REPO_ROOT / base
    DATA_DIR = base
    RUN_STATE_PATH = base / "run_state.json"
    RECORDS_PATH = base / "records.jsonl"
    RECORDS_DIR = base / "records"
    TRACE_PATH = base / "trace.jsonl"
    REPORTS_DIR = base
    REPORT_JSON = base / "report.json"
    REPORT_MARKDOWN = base / "report.md"
    return base


PROVIDER_COLUMNS = ("provider", "model", "format", "status", "attempted", "valid",
                    "reused", "records", "json_parsed", "schema_errors", "empty", "failed",
                    "refusals", "retries",
                    "breaker_trips", "requests", "input_tokens", "output_tokens",
                    "latency_p50", "latency_p95", "latency_mean", "tokens_per_second",
                    "entities_per_chunk", "relationships_per_chunk", "valid_json_percent",
                    "schema_valid_percent", "wall_seconds")

EDGE_OUTCOMES = {
    "preflight_short": "dropped before any call: under 20 words",
    "boilerplate_empty": "answered with an empty record and no call",
    "boilerplate_cover_page": "a filing cover page: registrant, Commission and form only",
    "boilerplate_furniture": "page furniture: a contents or signature page, or almost no words",
    "checkpoint_skipped": "already recorded by an earlier run, so no task was spawned",
    "cache_hit": "the stored answer was reused and the chunk was not sent again",
    "sliced_text": "cut to 3,500 characters before the call",
    "sanitised_text": "unreadable bytes and null bytes removed before the call",
    "schema_failure": "counted as a schema error with its reason; no record written",
    "malformed_json": "the answer was not JSON even after fence stripping; counted",
    "empty_but_valid": "a valid answer with no entity and no relationship; recorded as empty",
    "evidence_not_located": "a relationship's locator matched no sentence in the chunk, so "
                            "that edge was dropped and the record kept",
    "chunk_id_fixed": "the answer named another chunk id, replaced with the true one",
    "fiscal_year_fixed": "the answer gave another fiscal year, replaced with the chunk's",
    "extra_field_stripped": "a field outside her structure was removed before writing",
    "json_object_switch": "the provider refused the strict schema mid-run, json_object used",
    "duplicate_record_skipped": "that chunk already had a line in the records file, so "
                                "nothing was appended",
    "self_reference_resolved": "a name the filing uses for itself, such as The Company, "
                               "renamed to the ticker's canonical id",
    "self_reference_dropped": "a self-reference dropped for having no ticker, or a "
                              "relationship that would have pointed at itself",
    "rate_limit_failed": "refused on every attempt; the chunk was not extracted here",
    "model_rejected": "the provider refused the request outright and was stopped",
    "breaker_trip": "a chunk was skipped because the provider's breaker had tripped",
    "daily_cap": "the provider's configured daily request cap was spent",
    "provider_down": "the provider never started, so its pass recorded nothing",
    "resumed_run": "a run state already existed, so this run continued rather than started over",
}

NORMALISER = re.compile(r"[^a-z0-9]+")


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Only a switch for how much to print, and where the gold labels live."""
    parser = argparse.ArgumentParser(description="Report the extraction run.")
    parser.add_argument("--show", type=int, default=12,
                        help="how many schema reasons to print per provider (default: 12)")
    parser.add_argument("--labels", default="",
                        help="a JSON file of reviewed labels, for precision, recall and F1")
    parser.add_argument("--last", type=int, default=0,
                        help="print only the newest N records, one line each, and nothing else")
    parser.add_argument("--out-dir", default="",
                        help="the folder one run owns, as given to step 02; the report is "
                             "read from it and written back into it")
    return parser.parse_args(argv)


def load_json(path: Path) -> Dict[str, Any]:
    """One JSON document, or an empty mapping when the file is not there."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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


def ratio(numerator: int, denominator: int) -> Optional[float]:
    """A share, or None when the denominator is zero, never a fake zero."""
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def percent(numerator: int, denominator: int) -> Optional[float]:
    """A percentage with two decimals, or None when there is nothing to divide by."""
    share = ratio(numerator, denominator)
    if share is None:
        return None
    return round(share * 100, 2)


def tokens_per_second(output_tokens: int, generation_seconds: float) -> Optional[float]:
    """Output tokens over generation time only, so an instant failure cannot inflate it."""
    if generation_seconds <= 0:
        return None
    return round(output_tokens / generation_seconds, 2)


def per_thousand(requests: int, chunks: int) -> Optional[float]:
    """Requests consumed per 1,000 chunks: the budget figure on a free tier."""
    if chunks <= 0:
        return None
    return round(requests / chunks * 1000, 1)


def lead_numbers(state: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers the report leads with, summed over every provider."""
    providers = state.get("providers") or []
    attempted = 0
    schema_errors = 0
    valid = 0
    json_parsed = 0
    refusals = 0
    retries = 0
    breaker_trips = 0
    tokens_in = 0
    tokens_out = 0
    generation = 0.0
    entities = 0
    relationships = 0
    requests = 0
    for row in providers:
        attempted = attempted + row["attempted"]
        schema_errors = schema_errors + row["schema_errors"]
        valid = valid + row["valid"]
        json_parsed = json_parsed + row.get("json_parsed", 0)
        refusals = refusals + row["refusals"]
        retries = retries + row["retries"]
        breaker_trips = breaker_trips + row["breaker_trips"]
        tokens_in = tokens_in + (row["input_tokens"] or 0)
        tokens_out = tokens_out + (row["output_tokens"] or 0)
        generation = generation + float(row.get("generation_seconds") or 0.0)
        entities = entities + row.get("entities_total", 0)
        relationships = relationships + row.get("relationships_total", 0)
        requests = requests + row.get("requests", row["attempted"])
    edge = state.get("edge_cases") or {}
    chunks = state.get("chunks") or {}
    run_size = chunks.get("for_this_run", chunks.get("prepared", 0))
    allow_paid = bool(state.get("allow_paid"))
    if allow_paid:
        money = ("not computed here: configs/backend.yaml allows paid models, so step 08 with "
                 "--chunks 1000 prints the paid equivalent at the published prices")
    else:
        money = ("$0.00, every provider is on a free tier (configs/backend.yaml has "
                 "allow_paid: false); step 08 with --chunks 1000 prints the paid equivalent")
    return {"chunks_selected": chunks.get("selected", 0),
            "chunks_prepared": chunks.get("prepared", 0),
            "chunks_in_this_run": run_size,
            "chunks_recorded": chunks.get("records_written", 0),
            "chunks_never_extracted": chunks.get("never_extracted", 0),
            "attempted": attempted, "valid": valid,
            "latency_p50": worst_latency(providers, "latency_p50"),
            "latency_p95": worst_latency(providers, "latency_p95"),
            "latency_mean": worst_latency(providers, "latency_mean"),
            "input_tokens": tokens_in, "output_tokens": tokens_out,
            "generation_seconds": round(generation, 3),
            "tokens_per_second": tokens_per_second(tokens_out, generation),
            "valid_json_percent": percent(json_parsed, attempted),
            "schema_valid_percent": percent(valid, attempted),
            "entities_per_chunk": ratio(entities, valid),
            "relationships_per_chunk": ratio(relationships, valid),
            "requests": requests,
            "requests_per_thousand_chunks": per_thousand(requests, run_size),
            "cost_per_thousand_chunks": money,
            "schema_error_rate": ratio(schema_errors, attempted),
            "rate_limit_failures": refusals,
            "chunks_lost_to_rate_limits": edge.get("rate_limit_failed", 0),
            "retries": retries, "breaker_trips": breaker_trips}


def worst_latency(providers: List[Dict[str, Any]], field: str) -> Optional[float]:
    """The slowest provider's value, which is what a 2,000-chunk run is planned around."""
    best = None
    for row in providers:
        value = row.get(field)
        if value is None:
            continue
        if best is None or value > best:
            best = value
    return best


def build_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """The lead numbers, the provider table, the pre-flight table and every edge case."""
    providers = state.get("providers") or []
    edge = state.get("edge_cases") or {}
    preflight = state.get("preflight") or {}
    return {"step": "03_report", "built_at": datetime.now(timezone.utc).isoformat(),
            "run_id": state.get("run_id"), "mode": state.get("mode"),
            "lead": lead_numbers(state), "providers": providers,
            "backpressure": backpressure_block(providers),
            "settings": state.get("settings") or {},
            "reconciliation": state.get("reconciliation") or {},
            "preflight": [{"rule": name, "count": preflight.get(name, 0),
                           "outcome": EDGE_OUTCOMES.get(name, "")}
                          for name in ("preflight_short", "boilerplate_empty", "sliced_text",
                                       "sanitised_text", "checkpoint_skipped")],
            "selection": state.get("selection") or {},
            "schema_failures": schema_failure_rows(providers),
            "edge_cases": [{"case": name, "count": edge.get(name, 0),
                            "outcome": EDGE_OUTCOMES.get(name, "counted, no defined outcome")}
                           for name in EDGE_OUTCOMES],
            "money": ("every configured model is free tier, so money cost is zero; the budget "
                      "figure that matters is requests per 1,000 chunks"),
            "limitations": [
                "the ontology has no PERSON type, so a person named in a filing is forced into "
                "the nearest available type, usually ORGANIZATION. That is a deliberate choice "
                "with a known cost, not an oversight.",
                "a self-reference such as The Company resolves to the ticker's canonical id; a "
                "separate entity for the registrant's legal name is left to entity resolution.",
            ],
            "not_measured": [
                "no live provider call was made when this phase was built; the numbers only "
                "exist after a real run",
                "accuracy is not measured here: a valid record is a schema pass, not a correct "
                "extraction",
                "a provider's latency covers the requests it answered, so a provider that "
                "tripped its breaker early has a latency over fewer chunks",
            ]}


def schema_failure_rows(providers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every schema failure reason with its count and one example, so it can be acted on."""
    rows = []
    for provider in providers:
        reasons = provider.get("schema_errors_by_reason") or {}
        examples = provider.get("examples") or {}
        for reason in sorted(reasons):
            rows.append({"provider": provider["provider"], "reason": reason,
                         "count": reasons[reason], "example": examples.get(reason, "")})
    return rows


def normalise_name(name: str) -> str:
    """Lower case, punctuation to single spaces, spaces collapsed: the entity match key."""
    return NORMALISER.sub(" ", str(name).lower()).strip()


def relationship_type_counts(record: Dict[str, Any]) -> str:
    """The relationship types one record used, with a count each, in name order."""
    counts: Dict[str, int] = {}
    for row in record.get("relationships") or []:
        kind = str(row.get("type") or "unknown")
        counts[kind] = counts.get(kind, 0) + 1
    if not counts:
        return "-"
    parts = []
    for kind in sorted(counts):
        parts.append(kind + " x" + str(counts[kind]))
    return ", ".join(parts)


def record_marker(record: Dict[str, Any]) -> str:
    """One word for a record whose numbers should not be read without a look first."""
    if record.get("accepted") is False:
        return "REJECTED"
    if record.get("reasons") or record.get("problems"):
        return "REJECTED"
    entities = record.get("entities") or []
    relationships = record.get("relationships") or []
    if not entities and not relationships:
        return "EMPTY"
    if not relationships:
        return "NO EDGES"
    return ""


def newest_records(count: int) -> List[Dict[str, Any]]:
    """The newest records by the order they were written, at most count of them."""
    rows: List[Dict[str, Any]] = []
    for path in record_paths():
        read, bad = read_json_lines(path)
        say_unreadable(path, bad)
        rows = rows + read
    if count <= 0:
        return rows
    return rows[-count:]


def print_last_records(count: int) -> int:
    """One line per record, newest last, with the counts and a marker when it needs a look."""
    rows = newest_records(count)
    if not rows:
        print("No records in " + shown(RECORDS_PATH) + ".")
        print("Run python app/extraction/02_extract.py first.")
        return 1
    print("")
    print("The last " + str(len(rows)) + " record(s), newest last")
    print("")
    print("chunk id".ljust(54) + "ticker".ljust(8) + "form".ljust(7)
          + "prompt version".ljust(20) + "entities".rjust(9) + "edges".rjust(7)
          + "  relationship types")
    versions = newest_versions()
    empty = 0
    no_edges = 0
    for record in rows:
        metadata = record.get("metadata") or {}
        chunk_id = str(metadata.get("chunk_id") or "unknown")
        marker = record_marker(record)
        if marker == "EMPTY":
            empty = empty + 1
        if marker == "NO EDGES":
            no_edges = no_edges + 1
        line = (chunk_id.ljust(54)
                + str(metadata.get("company_ticker") or "-").ljust(8)
                + str(metadata.get("filing_type") or "-").ljust(7)
                + versions.get(chunk_id, "unknown").ljust(20)
                + str(len(record.get("entities") or [])).rjust(9)
                + str(len(record.get("relationships") or [])).rjust(7)
                + "  " + relationship_type_counts(record))
        if marker:
            line = line + "   <-- " + marker
        print(line)
    print("")
    print("  " + str(len(rows)) + " record(s), " + str(empty) + " empty, "
          + str(no_edges) + " with no relationships")
    print("")
    return 0


def record_paths() -> List[Path]:
    """Every records file this run could have written."""
    paths = []
    if RECORDS_PATH.exists():
        paths.append(RECORDS_PATH)
    if RECORDS_DIR.exists():
        for item in sorted(RECORDS_DIR.glob("*.jsonl")):
            paths.append(item)
    return paths


def risk_block(records: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many records named no RISK entity, and how many risk-factors chunks did.

    A risk-factors chunk that comes back with only the registrant is a valid record, so
    nothing else in this report would flag it. This counts it where it can be seen, and
    counts the Item 1A share apart, because that is the section the risk rule is for.
    """
    total = 0
    with_risk = 0
    risks = 0
    risk_chunks = 0
    risk_chunks_empty = 0
    for record in records:
        total = total + 1
        metadata = record.get("metadata") or {}
        section = str(metadata.get("section") or "").strip().upper()
        here = 0
        for entity in record.get("entities") or []:
            if str(entity.get("type") or "").strip().upper() == "RISK":
                here = here + 1
        risks = risks + here
        if here:
            with_risk = with_risk + 1
        if section == "1A":
            risk_chunks = risk_chunks + 1
            if not here:
                risk_chunks_empty = risk_chunks_empty + 1
    return {"records": total, "records_with_risk": with_risk,
            "records_without_risk": total - with_risk, "risk_entities": risks,
            "item_1a_records": risk_chunks, "item_1a_without_risk": risk_chunks_empty}


def zero_relationship_rows(providers: List[Dict[str, Any]]) -> Dict[str, int]:
    """The reasons a run can end with fewer relationships, counted apart."""
    entity_only = 0
    evidence = 0
    heading_entities = 0
    heading_relationships = 0
    catch_all = 0
    dropped = 0
    all_dropped = 0
    by_reason: Dict[str, int] = {}
    for provider in providers:
        entity_only = entity_only + int(provider.get("entity_only") or 0)
        evidence = evidence + int(provider.get("evidence_rejected") or 0)
        heading_entities = (heading_entities
                            + int(provider.get("heading_entities_dropped") or 0))
        heading_relationships = (heading_relationships
                                 + int(provider.get("heading_relationships_dropped") or 0))
        catch_all = catch_all + int(provider.get("catch_all_dropped") or 0)
        dropped = dropped + int(provider.get("relationships_dropped") or 0)
        all_dropped = all_dropped + int(provider.get("all_edges_dropped") or 0)
        for reason in (provider.get("dropped_by_reason") or {}):
            count = int((provider.get("dropped_by_reason") or {})[reason])
            by_reason[reason] = by_reason.get(reason, 0) + count
    retried = 0
    failed = 0
    for provider in providers:
        retried = retried + int(provider.get("truncated_retried") or 0)
        failed = failed + int(provider.get("truncated_failed") or 0)
    return {"entity_only": entity_only, "evidence_rejected": evidence,
            "heading_entities_dropped": heading_entities,
            "heading_relationships_dropped": heading_relationships,
            "catch_all_dropped": catch_all,
            "relationships_dropped": dropped,
            "all_edges_dropped": all_dropped,
            "dropped_by_reason": by_reason,
            "truncated_retried": retried, "truncated_failed": failed}


def failed_body_rows(providers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per kind of failed call, with the body that came back."""
    rows = []
    for provider in providers:
        examples = provider.get("failed_examples") or {}
        for kind in sorted(examples):
            rows.append({"provider": str(provider.get("provider")), "kind": kind,
                         "example": str(examples[kind])})
    return rows


def rate_limit_rows(providers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per provider that hit a limit, so the two kinds are never added together."""
    rows = []
    for provider in providers:
        waits = int(provider.get("minute_limits") or 0)
        days = int(provider.get("daily_limits") or 0)
        skips = int(provider.get("throttle_skips") or 0)
        server = int(provider.get("server_retries") or 0)
        if not waits and not days and not skips and not server:
            continue
        rows.append({"provider": provider.get("provider"), "minute_limits": waits,
                     "daily_limits": days, "throttle_skips": skips,
                     "server_retries": server})
    return rows


def load_records() -> List[Dict[str, Any]]:
    """Every written record, from the single file or the per-provider files."""
    records = []
    for path in record_paths():
        rows, bad = read_json_lines(path)
        say_unreadable(path, bad)
        records = records + rows
    return records


def empty_bucket() -> Dict[str, Any]:
    """A counter for one ticker or one filing type."""
    return {"records": 0, "relationships": 0, "zero": 0}


def add_to_bucket(bucket: Dict[str, Any], relationships: int) -> None:
    """One more record in this bucket."""
    bucket["records"] = bucket["records"] + 1
    bucket["relationships"] = bucket["relationships"] + relationships
    if relationships == 0:
        bucket["zero"] = bucket["zero"] + 1


def finish_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    """The shares for one bucket, with None where the denominator is zero."""
    return {"records": bucket["records"], "relationships": bucket["relationships"],
            "per_record": ratio(bucket["relationships"], bucket["records"]),
            "zero": bucket["zero"], "zero_share": ratio(bucket["zero"], bucket["records"])}


def yield_block(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Relationships per extracted chunk, and the share of records with none.

    A corpus of cover pages gives a thin graph whatever the model does, so this is
    the number to look at before scaling, and it is split by ticker and by form.
    """
    total = 0
    relationships = 0
    zero = 0
    tickers: Dict[str, Dict[str, Any]] = {}
    filings: Dict[str, Dict[str, Any]] = {}
    for record in records:
        meta = record.get("metadata") or {}
        count = len(record.get("relationships") or [])
        total = total + 1
        relationships = relationships + count
        if count == 0:
            zero = zero + 1
        ticker = str(meta.get("company_ticker") or "unknown")
        filing = str(meta.get("filing_type") or "unknown")
        add_to_bucket(tickers.setdefault(ticker, empty_bucket()), count)
        add_to_bucket(filings.setdefault(filing, empty_bucket()), count)
    by_ticker = {}
    for name in sorted(tickers):
        by_ticker[name] = finish_bucket(tickers[name])
    by_filing = {}
    for name in sorted(filings):
        by_filing[name] = finish_bucket(filings[name])
    return {"records": total, "relationships": relationships,
            "per_record": ratio(relationships, total),
            "zero_records": zero, "zero_share": ratio(zero, total),
            "by_ticker": by_ticker, "by_filing": by_filing}


def edge_split(records: List[Dict[str, Any]],
               versions: Dict[str, str]) -> Dict[str, Any]:
    """Edges with an end off the registrant, overall and per prompt version.

    Every edge from the company to a leaf makes a star, and a star has no path between
    two leaves, so this counts the edges that are not the registrant on either side. A
    record with no registrant entity cannot be judged and is counted apart rather than
    making its edges look like multi-hop ones.
    """
    total = 0
    source_off = 0
    target_off = 0
    unjudged = 0
    by_version: Dict[str, Dict[str, int]] = {}
    for record in records:
        meta = record.get("metadata") or {}
        ticker = str(meta.get("company_ticker") or "")
        ticker_id = slugify(ticker)
        registrant = set()
        for entity in record.get("entities") or []:
            if is_the_registrant(entity, ticker, ticker_id):
                registrant.add(str(entity.get("canonical_id") or ""))
        edges = record.get("relationships") or []
        if not registrant:
            unjudged = unjudged + len(edges)
            continue
        name = versions.get(str(meta.get("chunk_id") or ""), "unknown")
        bucket = by_version.setdefault(name, {"edges": 0, "source_off": 0, "target_off": 0})
        for row in edges:
            total = total + 1
            bucket["edges"] = bucket["edges"] + 1
            if str(row.get("source") or "") not in registrant:
                source_off = source_off + 1
                bucket["source_off"] = bucket["source_off"] + 1
            if str(row.get("target") or "") not in registrant:
                target_off = target_off + 1
                bucket["target_off"] = bucket["target_off"] + 1
    return {"edges": total, "source_off": source_off, "target_off": target_off,
            "unjudged_edges": unjudged, "by_version": by_version}


def newest_versions() -> Dict[str, str]:
    """The prompt version behind each chunk's newest accepted answer, from the trace."""
    versions: Dict[str, str] = {}
    newest: Dict[str, str] = {}
    if not TRACE_PATH.exists():
        return versions
    with TRACE_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("accepted") is False:
                continue
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id:
                continue
            stamp = str(row.get("extracted_at") or "")
            if chunk_id in newest and newest[chunk_id] > stamp:
                continue
            newest[chunk_id] = stamp
            versions[chunk_id] = str(row.get("prompt_version") or "unknown")
    return versions


def versions_of_records(records: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many records in the file each prompt version produced.

    A record line carries no version, so the newest accepted trace row for its chunk
    id is the evidence. A record with no such row is counted as unknown rather than
    assumed to be current: the whole-file yield must never look like one version's
    work when it is not.
    """
    versions = newest_versions()
    counts: Dict[str, int] = {}
    for record in records:
        chunk_id = str((record.get("metadata") or {}).get("chunk_id") or "")
        name = versions.get(chunk_id, "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def version_line(counts: Dict[str, int]) -> str:
    """The prompt versions behind a set of records, as one readable line."""
    parts = []
    for name in sorted(counts):
        parts.append(str(name) + " " + str(counts[name]))
    if not parts:
        return "no records"
    return ", ".join(parts)


def predicted_sets(record: Dict[str, Any]) -> Dict[str, Any]:
    """The entity names and the relationship triples a record asserts, normalised."""
    names: Dict[str, str] = {}
    for entity in record.get("entities") or []:
        canonical_id = str(entity.get("canonical_id") or "")
        names[canonical_id] = normalise_name(entity.get("canonical_name") or "")
    entities = set()
    for value in names.values():
        entities.add(value)
    relationships = set()
    for row in record.get("relationships") or []:
        source = names.get(str(row.get("source") or ""), "")
        target = names.get(str(row.get("target") or ""), "")
        kind = str(row.get("type") or "")
        relationships.add((source, target, kind))
    return {"entities": entities, "relationships": relationships}


def gold_sets(label: Dict[str, Any]) -> Dict[str, Any]:
    """The reviewed entity names and relationship triples, normalised the same way."""
    entities = set()
    for name in label.get("entities") or []:
        entities.add(normalise_name(name))
    relationships = set()
    for row in label.get("relationships") or []:
        relationships.add((normalise_name(row.get("source") or ""),
                           normalise_name(row.get("target") or ""),
                           str(row.get("type") or "")))
    return {"entities": entities, "relationships": relationships}


def score(labels: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Precision, recall and F1 for entities and relationships over the labelled chunks."""
    scored = 0
    found = 0
    counts = {"entity_true": 0, "entity_false": 0, "entity_missed": 0,
              "relationship_true": 0, "relationship_false": 0, "relationship_missed": 0}
    for record in records:
        chunk_id = str((record.get("metadata") or {}).get("chunk_id") or "")
        if chunk_id not in labels:
            continue
        scored = scored + 1
        predicted = predicted_sets(record)
        gold = gold_sets(labels[chunk_id])
        found = found + 1
        for name in predicted["entities"]:
            if name in gold["entities"]:
                counts["entity_true"] = counts["entity_true"] + 1
            else:
                counts["entity_false"] = counts["entity_false"] + 1
        for name in gold["entities"]:
            if name not in predicted["entities"]:
                counts["entity_missed"] = counts["entity_missed"] + 1
        for triple in predicted["relationships"]:
            if triple in gold["relationships"]:
                counts["relationship_true"] = counts["relationship_true"] + 1
            else:
                counts["relationship_false"] = counts["relationship_false"] + 1
        for triple in gold["relationships"]:
            if triple not in predicted["relationships"]:
                counts["relationship_missed"] = counts["relationship_missed"] + 1
    return {"labelled_chunks": len(labels), "chunks_scored": scored,
            "chunks_with_a_record": found, "counts": counts,
            "entity": scores_from(counts["entity_true"], counts["entity_false"],
                                  counts["entity_missed"]),
            "relationship": scores_from(counts["relationship_true"],
                                        counts["relationship_false"],
                                        counts["relationship_missed"])}


def scores_from(true: int, false: int, missed: int) -> Dict[str, Optional[float]]:
    """Precision, recall and F1 from the three counts, None where the denominator is zero."""
    precision = None
    if true + false > 0:
        precision = round(true / (true + false), 4)
    recall = None
    if true + missed > 0:
        recall = round(true / (true + missed), 4)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    return {"precision": precision, "recall": recall, "f1": f1,
            "true": true, "false": false, "missed": missed}


def accuracy_block(labels_path: str) -> Dict[str, Any]:
    """The scored block, or a plain statement that nothing was measured."""
    if not labels_path:
        return {"measured": False,
                "note": "P/R/F1 not measured, no labelled set"}
    path = Path(labels_path)
    if not path.exists():
        return {"measured": False,
                "note": "P/R/F1 not measured, labelled set not found: " + str(path)}
    labels = json.loads(path.read_text(encoding="utf-8"))
    records = load_records()
    block = score(labels, records)
    block["measured"] = True
    block["labels_path"] = str(path)
    block["normalisation"] = ("canonical names lower cased, every run of characters that is "
                              "not a-z or 0-9 turned into one space, spaces collapsed and "
                              "trimmed; no suffix stripping, no fuzzy matching")
    return block


def cell(value: Any) -> str:
    """A table cell, with None written as a dash rather than a meaningless zero."""
    if value is None:
        return "-"
    return str(value)


def markdown_report(report: Dict[str, Any]) -> str:
    """The whole report: lead numbers, providers, schema reasons, pre-flight, accuracy."""
    lead = report["lead"]
    lines = ["# Extraction phase: one corpus, mode " + str(report["mode"]), ""]
    lines.append("Run " + str(report["run_id"]) + ", built " + report["built_at"] + ".")
    lines.append("")
    lines.append("| number | value |")
    lines.append("| --- | --- |")
    lines.append("| chunks selected | " + str(lead["chunks_selected"]) + " |")
    lines.append("| chunks prepared | " + str(lead["chunks_prepared"]) + " |")
    lines.append("| chunks in this run | " + str(lead["chunks_in_this_run"]) + " |")
    lines.append("| records written | " + str(lead["chunks_recorded"]) + " |")
    lines.append("| chunks never extracted | " + str(lead["chunks_never_extracted"]) + " |")
    lines.append("| p50 latency (s) | " + cell(lead["latency_p50"]) + " |")
    lines.append("| p95 latency (s) | " + cell(lead["latency_p95"]) + " |")
    lines.append("| average latency (s) | " + cell(lead["latency_mean"]) + " |")
    lines.append("| input tokens | " + str(lead["input_tokens"]) + " |")
    lines.append("| output tokens | " + str(lead["output_tokens"]) + " |")
    lines.append("| tokens per second | " + cell(lead["tokens_per_second"]) + " |")
    lines.append("| valid JSON percentage | " + cell(lead["valid_json_percent"]) + " |")
    lines.append("| schema validation percentage | " + cell(lead["schema_valid_percent"]) + " |")
    lines.append("| entities per chunk | " + cell(lead["entities_per_chunk"]) + " |")
    lines.append("| relationships per chunk | " + cell(lead["relationships_per_chunk"]) + " |")
    lines.append("| requests per 1,000 chunks | "
                 + cell(lead["requests_per_thousand_chunks"]) + " |")
    lines.append("| cost per 1,000 chunks | " + str(lead["cost_per_thousand_chunks"]) + " |")
    zeroes = report.get("zero_relationship") or {}
    if zeroes:
        lines.append("| catch-all edges dropped | "
                     + str(zeroes.get("catch_all_dropped", 0)) + " |")
    risks = report.get("risks") or {}
    if risks:
        lines.append("| records with no RISK entity | " + str(risks["records_without_risk"])
                     + " of " + str(risks["records"]) + " |")
        lines.append("| Item 1A chunks with no RISK entity | "
                     + str(risks["item_1a_without_risk"]) + " of "
                     + str(risks["item_1a_records"]) + " |")
    lines.append("| schema error rate | " + cell(lead["schema_error_rate"]) + " |")
    lines.append("| rate-limit failures | " + str(lead["rate_limit_failures"]) + " |")
    lines.append("| chunks lost to rate limits | " + str(lead["chunks_lost_to_rate_limits"]) + " |")
    lines.append("| retries | " + str(lead["retries"]) + " |")
    lines.append("| breaker trips | " + str(lead["breaker_trips"]) + " |")
    lines.append("")
    lines.append("Tokens per second is output tokens over generation time only, the time "
                 "the provider spent answering; a call that failed instantly is not in it.")
    lines.append("Valid JSON is \"it parsed at all\"; schema validation is \"it parsed and "
                 "satisfied the structure\". They are separate on purpose.")
    lines.append("Money cost is zero: every configured model is free tier. The budget figure "
                 "is requests per 1,000 chunks.")
    lines.append("")
    lines.append("| " + " | ".join(PROVIDER_COLUMNS) + " |")
    lines.append("| " + " | ".join(["---"] * len(PROVIDER_COLUMNS)) + " |")
    for row in report["providers"]:
        lines.append("| " + " | ".join(cell(row.get(name)) for name in PROVIDER_COLUMNS) + " |")
    lines.append("")
    check = report.get("reconciliation") or {}
    if check:
        lines.append("## Where every chunk in the run ended")
        lines.append("")
        lines.append("| bucket | chunks |")
        lines.append("| --- | --- |")
        lines.append("| already recorded, skipped | " + str(check.get("skipped_checkpoint")) + " |")
        lines.append("| records written this run | " + str(check.get("records_written")) + " |")
        lines.append("| never extracted | " + str(check.get("never_extracted")) + " |")
        lines.append("| sum | " + str(check.get("sum")) + " of " + str(check.get("in_run"))
                     + " in this run (" + ("closes" if check.get("ok") else "DOES NOT CLOSE")
                     + ") |")
        lines.append("")
    lines.append("## Schema failures, with an example each")
    lines.append("")
    if report["schema_failures"]:
        lines.append("| provider | reason | count | example |")
        lines.append("| --- | --- | --- | --- |")
        for row in report["schema_failures"]:
            lines.append("| " + row["provider"] + " | " + row["reason"] + " | "
                         + str(row["count"]) + " | " + row["example"] + " |")
    else:
        lines.append("No schema failure was recorded.")
    lines.append("")
    lines.append("## Pre-flight")
    lines.append("")
    lines.append("| rule | chunks | outcome |")
    lines.append("| --- | --- | --- |")
    for row in report["preflight"]:
        lines.append("| " + row["rule"] + " | " + str(row["count"]) + " | " + row["outcome"] + " |")
    lines.append("")
    cache = report.get("cache") or {}
    if cache.get("bypassed"):
        lines.append("The answer cache was bypassed for this run: "
                     + str(cache.get("ignored")) + " stored answers were ignored and nothing "
                     "was written to it.")
        lines.append("")
    zeroes = report.get("zero_relationship") or {}
    if zeroes:
        lines.append("## Where relationships went")
        lines.append("")
        lines.append("| number | value |")
        lines.append("| --- | --- |")
        lines.append("| answers with entities but no relationships | "
                     + str(zeroes["entity_only"]) + " |")
        lines.append("| relationships dropped, the record kept | "
                     + str(zeroes.get("relationships_dropped", 0)) + " |")
        for reason in sorted(zeroes.get("dropped_by_reason") or {}):
            lines.append("| of those: " + reason + " | "
                         + str((zeroes["dropped_by_reason"])[reason]) + " |")
        lines.append("| records written with every relationship dropped | "
                     + str(zeroes.get("all_edges_dropped", 0)) + " |")
        lines.append("| entities dropped because the name is only a heading | "
                     + str(zeroes["heading_entities_dropped"]) + " |")
        lines.append("| relationships dropped with those entities | "
                     + str(zeroes["heading_relationships_dropped"]) + " |")
    risks = report.get("risks") or {}
    if risks:
        print("  " + "records with no RISK entity".ljust(40)
              + str(risks["records_without_risk"]) + " of " + str(risks["records"])
              + "   (" + str(risks["risk_entities"]) + " RISK entities in the run)")
        print("  " + "  of the Item 1A chunks".ljust(40)
              + str(risks["item_1a_without_risk"]) + " of " + str(risks["item_1a_records"])
              + " came back with none")
    split = report.get("edge_split") or {}
    if split:
        lines.append("")
        lines.append("## Where the edges point")
        lines.append("")
        lines.append("| number | value |")
        lines.append("| --- | --- |")
        lines.append("| edges | " + str(split["edges"]) + " |")
        lines.append("| edges with a source off the registrant | "
                     + str(split["source_off"]) + " ("
                     + str(percent(split["source_off"], split["edges"])) + "%) |")
        lines.append("| edges with a target off the registrant | "
                     + str(split["target_off"]) + " ("
                     + str(percent(split["target_off"], split["edges"])) + "%) |")
        if split["unjudged_edges"]:
            lines.append("| edges in records with no registrant, not counted | "
                         + str(split["unjudged_edges"]) + " |")
        if split["by_version"]:
            lines.append("")
            lines.append("| prompt version | edges | source off registrant | "
                         "target off registrant |")
            lines.append("| --- | --- | --- | --- |")
            for name in sorted(split["by_version"]):
                row = split["by_version"][name]
                lines.append("| " + name + " | " + str(row["edges"]) + " | "
                             + str(row["source_off"]) + " | " + str(row["target_off"]) + " |")
        lines.append("| truncated, retried at a higher cap | "
                     + str(zeroes["truncated_retried"]) + " |")
        lines.append("| still truncated after the retry | "
                     + str(zeroes["truncated_failed"]) + " |")
        lines.append("")
    failures = report.get("failed_bodies") or []
    if failures:
        lines.append("## Failed calls, with the body that came back")
        lines.append("")
        lines.append("| provider | kind | http status, finish reason, body |")
        lines.append("| --- | --- | --- |")
        for row in failures:
            lines.append("| " + row["provider"] + " | " + row["kind"] + " | "
                         + row["example"].replace("|", "/") + " |")
        lines.append("")
    limits = report.get("rate_limits") or []
    if limits:
        lines.append("## Rate limits by provider")
        lines.append("")
        lines.append("A per-minute limit clears in seconds and is waited out; a per-day limit "
                     "waits for UTC midnight and stops that provider for the run. A 5xx is the "
                     "provider under load: it is retried with backoff, never trips the breaker, "
                     "and is counted on its own line.")
        lines.append("")
        waits = sum(int(provider.get("token_waits") or 0) for provider in report["providers"])
        held = round(sum(float(provider.get("token_wait_seconds") or 0.0)
                         for provider in report["providers"]), 1)
        request_waits = sum(int(provider.get("rpm_waits") or 0)
                            for provider in report["providers"])
        request_held = round(sum(float(provider.get("rpm_wait_seconds") or 0.0)
                                 for provider in report["providers"]), 1)
        lines.append("Requests-a-minute waits: " + str(request_waits) + " request(s), "
                     + str(request_held) + " seconds held back by the requests limit.")
        lines.append("")
        lines.append("Token-window waits: " + str(waits) + " request(s), " + str(held)
                     + " seconds held back by the tokens-a-minute budget.")
        lines.append("")
        lines.append("| provider | per-minute waits | daily limits | server errors retried | "
                     "skipped for the run |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in limits:
            lines.append("| " + row["provider"] + " | " + str(row["minute_limits"]) + " | "
                         + str(row["daily_limits"]) + " | " + str(row["server_retries"]) + " | "
                         + ("yes" if row["throttle_skips"] else "no") + " |")
        lines.append("")
    yields = report.get("yield") or {}
    if yields:
        lines.append("## Relationship yield, every record in the file")
        lines.append("")
        lines.append("Prompt versions behind these records, from the trace: "
                     + version_line(report.get("yield_versions") or {})
                     + ". A record with no accepted trace row is unknown. This figure "
                     "averages every record ever written, so it can mix prompt versions; "
                     "the next section is this run only.")
        lines.append("")
        lines.append("| number | value |")
        lines.append("| --- | --- |")
        lines.append("| records | " + str(yields["records"]) + " |")
        lines.append("| relationships | " + str(yields["relationships"]) + " |")
        lines.append("| relationships per record | " + cell(yields["per_record"]) + " |")
        lines.append("| records with zero relationships | " + str(yields["zero_records"])
                     + " |")
        lines.append("| share of records with zero relationships | "
                     + cell(yields["zero_share"]) + " |")
        lines.append("")
        lines.append("| group | records | relationships | per record | zero relationships |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, bucket in yields["by_ticker"].items():
            lines.append("| ticker " + name + " | " + str(bucket["records"]) + " | "
                         + str(bucket["relationships"]) + " | " + cell(bucket["per_record"])
                         + " | " + str(bucket["zero"]) + " |")
        for name, bucket in yields["by_filing"].items():
            lines.append("| form " + name + " | " + str(bucket["records"]) + " | "
                         + str(bucket["relationships"]) + " | " + cell(bucket["per_record"])
                         + " | " + str(bucket["zero"]) + " |")
        lines.append("")
    pilot_yield = report.get("pilot_yield") or {}
    if pilot_yield:
        lines.append("## Relationship yield, this run only")
        lines.append("")
        lines.append("Prompt " + str(pilot_yield.get("prompt_version")) + ", run "
                     + str(report.get("run_id")) + ": the records this run wrote, so no "
                     "earlier record is averaged in.")
        lines.append("")
        lines.append("| number | value |")
        lines.append("| --- | --- |")
        lines.append("| extraction calls | " + str(pilot_yield.get("extraction_calls")) + " |")
        lines.append("| format probe calls | " + str(pilot_yield.get("probe_requests")) + " |")
        lines.append("| of the extraction calls, tail requests | "
                     + str(pilot_yield.get("tail_requests", 0)) + " |")
        lines.append("| records written | " + str(pilot_yield.get("records")) + " |")
        lines.append("| schema valid | " + str(pilot_yield.get("schema_valid")) + " |")
        lines.append("| empty but valid | " + str(pilot_yield.get("empty")) + " |")
        lines.append("| relationships per record | " + cell(pilot_yield.get("per_record"))
                     + " |")
        lines.append("")
        lines.append("| form | records | relationships | per record | zero relationships |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, bucket in (pilot_yield.get("by_form") or {}).items():
            lines.append("| " + name + " | " + str(bucket["records"]) + " | "
                         + str(bucket["relationships"]) + " | " + cell(bucket["per_record"])
                         + " | " + str(bucket["zero"]) + " |")
        lines.append("")
    accuracy = report.get("accuracy") or {"measured": False,
                                          "note": "P/R/F1 not measured, no labelled set"}
    lines.append("## Accuracy")
    lines.append("")
    if accuracy.get("measured"):
        lines.append("Computed on " + str(accuracy["labelled_chunks"]) + " labelled chunks, "
                     + str(accuracy["chunks_scored"]) + " of which have a record.")
        lines.append("Labels: " + str(accuracy.get("labels_path")) + ".")
        lines.append("Normalisation: " + str(accuracy.get("normalisation")) + ".")
        lines.append("")
        lines.append("| kind | precision | recall | F1 | true | false | missed |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for kind in ("entity", "relationship"):
            block = accuracy[kind]
            lines.append("| " + kind + " | " + cell(block["precision"]) + " | "
                         + cell(block["recall"]) + " | " + cell(block["f1"]) + " | "
                         + str(block["true"]) + " | " + str(block["false"]) + " | "
                         + str(block["missed"]) + " |")
    else:
        lines.append(accuracy.get("note", "P/R/F1 not measured, no labelled set"))
    lines.append("")
    lines.append("## Edge cases")
    lines.append("")
    lines.append("| edge case | count | outcome |")
    lines.append("| --- | --- | --- |")
    for row in report["edge_cases"]:
        lines.append("| " + row["case"] + " | " + str(row["count"]) + " | " + row["outcome"] + " |")
    lines.append("")
    lines.append("Known limitations:")
    for note in report.get("limitations") or []:
        lines.append("- " + note)
    lines.append("")
    lines.append("Not measured:")
    for note in report["not_measured"]:
        lines.append("- " + note)
    lines.append("")
    backpressure = report.get("backpressure") or backpressure_block([])
    lines.append("")
    lines.append("## Backpressure")
    lines.append("")
    lines.append("What the calls cost when the provider pushed back. Every attempt counts, "
                 "retries included, because the provider counts them too.")
    lines.append("")
    lines.append("| measure | value |")
    lines.append("| --- | --- |")
    lines.append("| requests made | " + str(backpressure["requests"]) + " |")
    lines.append("| answered by the provider | " + str(backpressure["accepted_calls"]) + " |")
    lines.append("| 503 | " + str(backpressure["http_503"]) + " |")
    lines.append("| 429 | " + str(backpressure["http_429"]) + " |")
    lines.append("| other error | " + str(backpressure["other_error"]) + " |")
    lines.append("| retries | " + str(backpressure["retries"]) + " |")
    lines.append("| time spent waiting to retry (s) | "
                 + str(backpressure["retry_wait_seconds"]) + " |")
    lines.append("| calls on chunks that never produced a record | "
                 + str(backpressure["calls_on_chunks_without_record"]) + " |")
    lines.append("| records written | " + str(backpressure["records_written"]) + " |")
    per_record = backpressure["calls_per_accepted_record"]
    if per_record is None:
        per_record_text = "no records written, so no ratio"
    else:
        per_record_text = str(per_record)
    lines.append("| calls per accepted record | " + per_record_text + " |")
    if backpressure["breaker_opens"]:
        lines.append("| breaker opened | " + str(backpressure["breaker_opens"])
                     + " time(s) at chunk " + str(backpressure["breaker_chunk"])
                     + " after " + str(backpressure["breaker_requests"]) + " requests |")
    else:
        lines.append("| breaker opened | never |")
    return "\n".join(lines) + "\n"


def print_report(report: Dict[str, Any], show: int) -> None:
    """The lead numbers, the provider table, the schema reasons and the edge cases."""
    lead = report["lead"]
    print("")
    print("Step 03: extraction report, run " + str(report["run_id"])
          + ", mode " + str(report["mode"]))
    print("  " + "chunks selected".ljust(40) + str(lead["chunks_selected"]))
    print("  " + "chunks prepared".ljust(40) + str(lead["chunks_prepared"]))
    print("  " + "chunks in this run".ljust(40) + str(lead["chunks_in_this_run"]))
    print("  " + "records written".ljust(40) + str(lead["chunks_recorded"]))
    print("  " + "chunks never extracted".ljust(40) + str(lead["chunks_never_extracted"]))
    print("  " + "p50 / p95 / average latency".ljust(40) + str(lead["latency_p50"]) + " / "
          + str(lead["latency_p95"]) + " / " + str(lead["latency_mean"]))
    print("  " + "input / output tokens".ljust(40) + str(lead["input_tokens"]) + " / "
          + str(lead["output_tokens"]))
    print("  " + "tokens per second".ljust(40) + str(lead["tokens_per_second"]))
    print("  " + "valid JSON %".ljust(40) + str(lead["valid_json_percent"]))
    print("  " + "schema validation %".ljust(40) + str(lead["schema_valid_percent"]))
    print("  " + "entities / relationships per chunk".ljust(40)
          + str(lead["entities_per_chunk"]) + " / " + str(lead["relationships_per_chunk"]))
    print("  " + "requests per 1,000 chunks".ljust(40)
          + str(lead["requests_per_thousand_chunks"]))
    print("  " + "cost per 1,000 chunks".ljust(40) + str(lead["cost_per_thousand_chunks"]))
    print("  " + "rate-limit failures".ljust(40) + str(lead["rate_limit_failures"]))
    print("  " + "retries".ljust(40) + str(lead["retries"]))
    print("  " + "breaker trips".ljust(40) + str(lead["breaker_trips"]))
    for line in backpressure_lines(report.get("backpressure") or backpressure_block([])):
        print(line)
    check = report.get("reconciliation") or {}
    if check:
        print("  " + "chunks in this run".ljust(40) + str(check.get("in_run")))
        print("  " + "  already recorded, skipped".ljust(40)
              + str(check.get("skipped_checkpoint")))
        print("  " + "  records written this run".ljust(40)
              + str(check.get("records_written")))
        print("  " + "  never extracted".ljust(40) + str(check.get("never_extracted")))
        verdict = "closes" if check.get("ok") else ("off by " + str(check.get("difference")))
        print("  " + "  reconciliation".ljust(40) + verdict)
    print("")
    print("  " + "provider".ljust(12) + "format".rjust(12) + "attempted".rjust(10)
          + "valid".rjust(7) + "json".rjust(7) + "schema".rjust(8) + "failed".rjust(8)
          + "p50s".rjust(8) + "tok/s".rjust(8) + "ent/ch".rjust(8))
    for row in report["providers"]:
        print("  " + str(row["provider"]).ljust(12) + str(row.get("format", "")).rjust(12)
              + str(row["attempted"]).rjust(10) + str(row["valid"]).rjust(7)
              + str(row.get("json_parsed", 0)).rjust(7) + str(row["schema_errors"]).rjust(8)
              + str(row["failed"]).rjust(8) + cell(row["latency_p50"]).rjust(8)
              + cell(row.get("tokens_per_second")).rjust(8)
              + cell(row.get("entities_per_chunk")).rjust(8))
        if row["status"] != "ran":
            print("    " + row["status"])
    print("")
    print("  schema failures, with an example each:")
    for row in report["schema_failures"][:show]:
        print("    " + row["provider"].ljust(11) + str(row["count"]).rjust(4) + " x "
              + row["reason"])
        if row["example"]:
            print("        example: " + row["example"])
    cache = report.get("cache") or {}
    if cache.get("bypassed"):
        print("  " + "answer cache bypassed".ljust(40) + str(cache.get("ignored"))
              + " stored answers ignored")
    zeroes = report.get("zero_relationship") or {}
    if zeroes:
        print("  " + "entities but no relationships".ljust(40) + str(zeroes["entity_only"]))
        print("  " + "relationships dropped, record kept".ljust(40)
              + str(zeroes.get("relationships_dropped", 0)))
        for reason in sorted(zeroes.get("dropped_by_reason") or {}):
            print("    " + reason.ljust(42)
                  + str((zeroes["dropped_by_reason"])[reason]))
        print("  " + "records left with no relationship".ljust(40)
              + str(zeroes.get("all_edges_dropped", 0)))
        print("  " + "entities dropped as a heading".ljust(40)
              + str(zeroes["heading_entities_dropped"]))
        print("  " + "relationships dropped with them".ljust(40)
              + str(zeroes["heading_relationships_dropped"]))
        print("  " + "catch-all edges dropped".ljust(40)
              + str(zeroes.get("catch_all_dropped", 0))
              + "   (a MENTIONS edge: no query value, so it never becomes one)")
    split = report.get("edge_split") or {}
    if split:
        print("  " + "edges off the registrant as source".ljust(40)
              + str(split["source_off"]) + " of " + str(split["edges"]) + " ("
              + str(percent(split["source_off"], split["edges"])) + "%)")
        print("  " + "edges off the registrant as target".ljust(40)
              + str(split["target_off"]) + " of " + str(split["edges"]) + " ("
              + str(percent(split["target_off"], split["edges"])) + "%)")
        if split["unjudged_edges"]:
            print("  " + "edges in records with no registrant".ljust(40)
                  + str(split["unjudged_edges"]) + ", not counted")
        print("  " + "truncated, retried at a higher cap".ljust(40)
              + str(zeroes["truncated_retried"]))
    limits = report.get("rate_limits") or []
    for row in limits:
        print("  " + str(row["provider"]).ljust(12) + str(row["minute_limits"]) + " per-minute "
              "waits, " + str(row["daily_limits"]) + " daily limits, "
              + str(row["server_retries"]) + " server errors retried, "
              + ("skipped for this run" if row["throttle_skips"] else "not skipped"))
    yields = report.get("yield") or {}
    if yields:
        print("  relationship yield, every record in the file")
        print("    " + "prompt versions".ljust(32)
              + version_line(report.get("yield_versions") or {}))
        print("    " + "records".ljust(32) + str(yields["records"]))
        print("    " + "relationships".ljust(32) + str(yields["relationships"]))
        print("    " + "relationships per record".ljust(32) + cell(yields["per_record"]))
        print("    " + "records with zero relationships".ljust(32) + str(yields["zero_records"])
              + "  (" + cell(yields["zero_share"]) + ")")
        for name, bucket in yields["by_ticker"].items():
            print("    " + ("by ticker " + name).ljust(32) + str(bucket["records"]) + " records, "
                  + str(bucket["relationships"]) + " rel, "
                  + cell(bucket["per_record"]) + "/record, "
                  + str(bucket["zero"]) + " zero")
        for name, bucket in yields["by_filing"].items():
            print("    " + ("by filing type " + name).ljust(32) + str(bucket["records"])
                  + " records, " + str(bucket["relationships"]) + " rel, "
                  + cell(bucket["per_record"]) + "/record, "
                  + str(bucket["zero"]) + " zero")
    pilot_yield = report.get("pilot_yield") or {}
    if pilot_yield:
        print("  relationship yield, this run only (prompt "
              + str(pilot_yield.get("prompt_version")) + ")")
        print("    " + "extraction calls".ljust(32) + str(pilot_yield.get("extraction_calls"))
              + "   (+ " + str(pilot_yield.get("probe_requests")) + " format probe)")
        print("    " + "records written".ljust(32) + str(pilot_yield.get("records")))
        print("    " + "schema valid".ljust(32) + str(pilot_yield.get("schema_valid")))
        print("    " + "empty but valid".ljust(32) + str(pilot_yield.get("empty")))
        print("    " + "of those, tail requests".ljust(32)
              + str(pilot_yield.get("tail_requests", 0)))
        print("    " + "relationships per record".ljust(32)
              + cell(pilot_yield.get("per_record")))
        for name, bucket in (pilot_yield.get("by_form") or {}).items():
            print("    " + ("form " + name).ljust(32) + str(bucket["records"])
                  + " records, " + str(bucket["relationships"]) + " rel, "
                  + cell(bucket["per_record"]) + "/record, "
                  + str(bucket["zero"]) + " zero")
    accuracy = report.get("accuracy") or {}
    if accuracy.get("measured"):
        print("  accuracy on " + str(accuracy["labelled_chunks"]) + " labelled chunks: "
              + "entity F1 " + cell(accuracy["entity"]["f1"]) + ", relationship F1 "
              + cell(accuracy["relationship"]["f1"]))
    else:
        print("  " + accuracy.get("note", "P/R/F1 not measured, no labelled set"))
    print("  report -> " + shown(REPORT_MARKDOWN))
    print("  numbers -> " + shown(REPORT_JSON))


def shown(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    if args.out_dir:
        use_run_dir(args.out_dir)
    if args.last > 0:
        return print_last_records(args.last)
    state = load_json(RUN_STATE_PATH)
    if not state:
        print("No run state at " + str(RUN_STATE_PATH) + ".")
        print("Run python app/extraction/02_extract.py first.")
        return 1
    report = build_report(state)
    for row in report["providers"]:
        row["tokens_per_second"] = tokens_per_second(row["output_tokens"] or 0,
                                                     float(row.get("generation_seconds") or 0))
        records = row.get("records", row["valid"])
        row["entities_per_chunk"] = ratio(row.get("entities_total", 0), records)
        row["relationships_per_chunk"] = ratio(row.get("relationships_total", 0), row["valid"])
        row["valid_json_percent"] = percent(row.get("json_parsed", 0), row["attempted"])
        row["schema_valid_percent"] = percent(row["valid"], row["attempted"])
    report["accuracy"] = accuracy_block(args.labels)
    report["rate_limits"] = rate_limit_rows(report["providers"])
    report["zero_relationship"] = zero_relationship_rows(report["providers"])
    report["cache"] = state.get("cache") or {}
    report["failed_bodies"] = failed_body_rows(report["providers"])
    records = load_records()
    report["risks"] = risk_block(records)
    report["yield"] = yield_block(records)
    report["yield_versions"] = versions_of_records(records)
    report["edge_split"] = edge_split(records, newest_versions())
    report["pilot_yield"] = state.get("pilot_yield") or {}
    report["files"] = {"records": shown(RECORDS_PATH),
                       "records_by_provider": shown(RECORDS_DIR),
                       "trace_lines": count_lines(TRACE_PATH),
                       "record_lines": count_lines(RECORDS_PATH)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    REPORT_MARKDOWN.write_text(markdown_report(report), encoding="utf-8")
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
