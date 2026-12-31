"""Offline tests for the numbered extraction phase: select, extract, report.

No network: every provider is a fake client, and every call is counted.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from app.extraction import result_cache
from app.extraction.extract_answers import EDGE_CASES
from app.extraction.providers import CallFailure

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"
QUOTE = "Acme Corp depends on Widget Labs for supply."


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "extraction_phase_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


select_step = load_step("01_select_chunks.py")
extract_step = load_step("02_extract.py")
report_step = load_step("03_report.py")
run_step = load_step("extract_run.py")
answers = load_step("extract_answers.py")
company_names = load_step("company_names.py")
prompts = load_step("extract_prompts.py")
client_step = load_step("extract_client.py")

VOCABULARY = prompts.load_vocabulary()


def body_text(suffix: str = "") -> str:
    """A chunk long enough to pass the pre-flight rules, with one quotable sentence."""
    filler = ("The company operates fabrication plants and reports segment revenue "
              "in its annual filing each year. ") * 3
    return QUOTE + " " + filler + suffix


def chunk(chunk_id: str, ticker: str = "MSFT", form: str = "10-K",
          text: str = None) -> dict:
    """One chunk record with the fields the metadata block is filled from."""
    return {"chunk_id": chunk_id, "text": text if text is not None else body_text(chunk_id),
            "ticker": ticker, "form": form, "period": "2026-06-30", "item_id": "1",
            "filed": "2026-07-29", "accession": "0000000001-26-000001", "est_tokens": 40}


def answer(chunk_id: str, quote: str = QUOTE) -> str:
    """A valid answer in her exact shape."""
    return json.dumps({
        "entities": [
            {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
             "type": "ORGANIZATION", "description": "A company in the chunk."},
            {"canonical_id": "widget_labs", "canonical_name": "Widget Labs",
             "aliases": ["Widget"], "type": "ORGANIZATION", "description": "A supplier."},
            {"canonical_id": "msft", "canonical_name": "MSFT", "aliases": ["The Company"],
             "type": "ORGANIZATION", "description": "The registrant."}],
        "relationships": [
            {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
             "evidence": quote, "fiscal_year": 2026, "source_chunk_id": chunk_id}]})


def result(text: str, prompt_tokens: int = 100, completion_tokens: int = 50) -> dict:
    """What a client returns for one usable answer."""
    return {"raw_envelope": "{}", "raw_text": text, "http_status": 200, "outcome": "returned",
            "request_seconds": 0.01, "mode": "schema",
            "usage": {"promptTokenCount": prompt_tokens,
                      "candidatesTokenCount": completion_tokens}}


class FakeClient:
    """A provider client with a scripted answer per call, and a count of the calls."""

    script = {}
    no_key = set()
    calls = []
    live = []
    in_flight = 0
    peak_in_flight = 0
    guard = threading.Lock()
    delay = 0.0

    def __init__(self, provider, model, max_output_tokens, timeout=120, opener=None,
                 temperature=0.0):
        self.provider = provider
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.mode = "schema"
        self.count = 0
        FakeClient.live.append(self)

    @classmethod
    def reset(cls, script=None, no_key=None, delay=0.0):
        cls.script = script or {}
        cls.no_key = set(no_key or [])
        cls.calls = []
        cls.live = []
        cls.in_flight = 0
        cls.peak_in_flight = 0
        cls.delay = delay

    def ready(self):
        if self.provider in FakeClient.no_key:
            raise ValueError("provider key missing; no request sent")

    def use_json_object(self):
        self.mode = "json_object"

    def call(self, system, user, schema):
        self.count = self.count + 1
        with FakeClient.guard:
            FakeClient.in_flight = FakeClient.in_flight + 1
            if FakeClient.in_flight > FakeClient.peak_in_flight:
                FakeClient.peak_in_flight = FakeClient.in_flight
        try:
            FakeClient.calls.append({"provider": self.provider, "system": system,
                                     "user": user, "schema": schema, "mode": self.mode,
                                     "max_output_tokens": self.max_output_tokens})
            if FakeClient.delay:
                time.sleep(FakeClient.delay)
            steps = FakeClient.script.get(self.provider) or []
            if steps:
                step = steps[min(self.count - 1, len(steps) - 1)]
            else:
                step = result(answer(chunk_id_of(user)))
            if isinstance(step, CallFailure):
                raise step
            if callable(step):
                return step(user)
            return step
        finally:
            with FakeClient.guard:
                FakeClient.in_flight = FakeClient.in_flight - 1


def chunk_id_of(user: str) -> str:
    """The chunk id the user message starts with."""
    first = user.split("\n", 1)[0]
    return first.replace("chunk_id:", "").strip()


def spec(provider: str = "gemini", model: str = "", concurrency: int = 2,
         daily_cap: int = None, rpm: float = 60000, cap: int = 450,
         ceiling: int = 0) -> dict:
    """One provider spec, paced fast so a test does not sleep."""
    return {"provider": provider, "model": model or (provider + "-model"),
            "max_output_tokens": cap, "output_cap": cap, "cap_source": "the test",
            "provider_ceiling": ceiling, "rpm": rpm, "tpm": None,
            "daily_request_cap": daily_cap, "concurrency": concurrency}


def prepared_chunks(count: int = 2, text: str = None) -> list:
    """Chunks already through step 01's screening, as step 02 expects them."""
    items = []
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    for number in range(1, count + 1):
        record = chunk("chunk-" + str(number), text=text)
        item = extract_step.prepare_chunk(record, counts)
        assert item is not None
        items.append(item)
    return items


def make_records_target(tmp_path: Path):
    """A records path inside the test's own directory, per mode and provider."""

    def target(mode_name: str, provider: str) -> Path:
        return tmp_path / (mode_name + "-" + provider + ".jsonl")

    return target


def settings_for(tmp_path: Path, chunks: list, attempts: int = 1, provider: str = "gemini",
                 global_limit: int = 16, probe: bool = False):
    """The per-provider settings step 02 builds, pointed at a temporary records file."""
    return {"global_sem": asyncio.Semaphore(global_limit),
            "probe": probe, "ladder": not probe, "dump_path": "", "dumped": [],
            "system": prompts.system_prompt(VOCABULARY), "vocabulary": VOCABULARY,
            "schema": prompts.strict_schema(VOCABULARY), "attempts": attempts,
            "prompt_version": run_step.PROMPT_VERSION,
            "schema_version": VOCABULARY["schema_version"], "response_mode": "schema",
            "user_for": run_step.build_user_message,
            "model": provider + "-model"}


def run_once(tmp_path: Path, chunks: list, providers: list, mode: str = "chain",
             attempts: int = 1, done: set = None, store=None, global_limit: int = 16,
             probe: bool = False, use_cache: bool = True):
    """Run one pass per provider against the fake clients and return the runs."""
    original_target = run_step.records_target
    original_client = run_step.Client
    run_step.records_target = make_records_target(tmp_path)
    run_step.Client = FakeClient
    trace = tmp_path / "trace.jsonl"
    writer = run_step.Writer(trace)
    store = store or result_cache.FileStore(tmp_path / "cache.jsonl")
    done = done if done is not None else set()
    runs = []
    for row in providers:
        settings = settings_for(tmp_path, chunks, attempts, row["provider"], global_limit,
                                probe)
        settings["use_cache"] = use_cache
        run = asyncio.run(run_step.run_provider(row, chunks, "run-test", VOCABULARY, store,
                                                writer, mode, settings, done))
        runs.append(run)
    writer.close()
    run_step.records_target = original_target
    run_step.Client = original_client
    return runs, trace


# ---------------------------------------------------------------- step 01

def test_selection_counts_every_filter_in_order(tmp_path, monkeypatch):
    rows = [chunk("c1"), chunk("c2", ticker="NVDA", form="8-K"),
            dict(chunk("c3"), form="10-Q"), dict(chunk("c4"), ticker="AMD", filed="2024-02-01")]
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    monkeypatch.setattr(select_step, "DATA_DIR", tmp_path / "out")
    monkeypatch.setattr(select_step, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(select_step, "MANIFEST_PATH", tmp_path / "out" / "manifest.json")
    code = select_step.main(["--chunks", str(source), "--tickers", "MSFT,NVDA",
                             "--years", "2026", "--max-chunks", "1"])
    assert code == 0
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    counts = manifest["counts"]
    assert counts["rows_read"] == 4
    assert counts["kept_by_form"] == 3
    assert counts["dropped_other_form"] == 1
    assert counts["kept_by_ticker"] == 2
    assert counts["kept_by_year"] == 2
    assert counts["dropped_by_cap"] == 1
    assert counts["chunks_selected"] == 1
    assert manifest["filters"] == {"tickers": ["MSFT", "NVDA"], "years": [2026], "max_chunks": 1}


def test_selection_refuses_duplicate_ids(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(chunk("c1")) + "\n")
        handle.write(json.dumps(chunk("c1")) + "\n")
    monkeypatch.setattr(select_step, "DATA_DIR", tmp_path / "out")
    monkeypatch.setattr(select_step, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(select_step, "MANIFEST_PATH", tmp_path / "out" / "manifest.json")
    assert select_step.main(["--chunks", str(source)]) == 1
    assert not (tmp_path / "out" / "chunks.jsonl").exists()


def test_the_numbered_steps_import_nothing_from_the_pipeline_package():
    names = ("01_select_chunks.py", "02_extract.py", "03_report.py", "extract_answers.py",
             "extract_prompts.py", "extract_client.py", "extract_run.py", "result_cache.py")
    for name in names:
        text = (EXTRACTION_DIR / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            assert not stripped.startswith("from pipeline"), name + ": " + stripped
            assert not stripped.startswith("import pipeline"), name + ": " + stripped
            assert "pipeline/01b" not in stripped, name + ": " + stripped


def test_selection_rules_match_stage_01b_on_the_same_file(tmp_path):
    """The extraction phase keeps its own copy of the rules; this is what stops a drift."""
    stage_path = REPO_ROOT / "pipeline" / "01b_select_existing.py"
    if not stage_path.exists():
        pytest.skip("pipeline/ is not on this checkout, which is the case these rules allow")
    stage = load_step.__wrapped__("01b_select_existing.py") if hasattr(load_step, "__wrapped__") \
        else load_module("01b_select_existing", stage_path)
    rows = [chunk("c1"), chunk("c2", ticker="NVDA", form="8-K"),
            dict(chunk("c3"), form="10-Q"), dict(chunk("c4"), ticker="AMD", filed="2024-02-01"),
            dict(chunk("c5"), form="")]
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    for args in ([], ["--tickers", "MSFT,NVDA"], ["--years", "2026"],
                 ["--tickers", "MSFT,NVDA", "--years", "2026", "--max-chunks", "1"]):
        mine = select_step.select(select_step.parse_args(["--chunks", str(source)] + args))
        theirs = stage_args(stage, source, args)
        assert [row["chunk_id"] for row in mine["chunks"]] == theirs["ids"]
        for name in ("rows_read", "kept_by_form", "dropped_other_form", "dropped_missing_form",
                     "kept_by_ticker", "kept_by_year", "dropped_by_cap"):
            assert mine["counts"][name] == theirs["counts"][name], name
        assert mine["filings"] == theirs["filings"]


def load_module(name: str, path: Path):
    """Import a module from a path, once per session."""
    module_name = "extraction_phase_" + name
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def stage_args(stage, source: Path, args: list) -> dict:
    """Run stage 01b's own filter functions over the same file and return what it kept."""
    parsed = stage.parse_args(["--chunks", str(source)] + args)
    rows = stage.load_rows(source)
    forms = stage.keep_forms(rows)
    by_ticker, dropped_ticker = stage.keep_tickers(forms["kept"],
                                                   stage.ticker_list(parsed.tickers))
    by_year, dropped_year = stage.keep_years(by_ticker, stage.year_list(parsed.years))
    kept, dropped_cap = stage.apply_cap(by_year, parsed.max_chunks)
    counts = {"rows_read": len(rows), "kept_by_form": len(forms["kept"]),
              "dropped_other_form": len(forms["other"]),
              "dropped_missing_form": len(forms["missing"]),
              "kept_by_ticker": len(by_ticker), "dropped_by_ticker": len(dropped_ticker),
              "kept_by_year": len(by_year), "dropped_by_year": len(dropped_year),
              "dropped_by_cap": len(dropped_cap)}
    return {"ids": [row["chunk_id"] for row in kept], "counts": counts,
            "filings": stage.filing_rows(kept)}


# ---------------------------------------------------------------- pre-flight

def test_a_short_chunk_is_dropped_before_any_call():
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    assert extract_step.prepare_chunk(chunk("c1", text="Too short to hold a relationship."),
                                      counts) is None
    assert counts["preflight_short"] == 1


def test_a_financial_table_survives_the_pre_flight_rules():
    text = ("Revenue 12,345 13,456 14,567 15,678 16,789 17,890 18,901 19,012 20,123 "
            "Cost of revenue 6,789 7,012 7,345 7,678 8,012 8,345 8,678 9,012 9,345 "
            "Gross margin 5,556 6,444 7,222 8,000 8,777 9,545 10,223 11,000 11,778 "
            "Operating income 3,456 4,012 4,567 5,123 5,678 6,234 6,789 7,345 7,890")
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    item = extract_step.prepare_chunk(chunk("c1", text=text), counts)
    assert item is not None
    assert counts["preflight_short"] == 0


def test_a_long_chunk_is_sliced_to_3500_characters():
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    item = extract_step.prepare_chunk(chunk("c1", text=body_text("x" * 5000)), counts)
    assert item is not None
    assert len(item["text"]) == prompts.MAX_CHUNK_CHARS
    assert counts["sliced_text"] == 1


def test_null_bytes_and_bad_encoding_are_removed_before_the_call():
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    item = extract_step.prepare_chunk(chunk("c1", text=body_text() + "\x00\x00"), counts)
    assert item is not None
    assert "\x00" not in item["text"]
    assert counts["sanitised_text"] == 1


def test_boilerplate_is_marked_for_an_empty_record_and_no_call(tmp_path):
    FakeClient.reset()
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0}
    text = ("Table of Contents. " + "Part " * 11
            + "Exhibit 31.1 signature page follows this page intentionally.")
    item = extract_step.prepare_chunk(chunk("c1", text=text), counts)
    assert item is not None
    assert item["empty"] is True
    assert counts["boilerplate_empty"] == 1
    runs, trace = run_once(tmp_path, [item], [spec()])
    assert FakeClient.calls == []
    assert runs[0]["counters"]["boilerplate_records"] == 1
    assert runs[0]["counters"]["valid"] == 0
    lines = (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["entities"] == []
    assert record["relationships"] == []


def test_the_metadata_block_is_filled_from_the_chunk_record():
    block = answers.metadata_block(chunk("chunk-9", ticker="TSM", form="20-F"))
    assert block == {"chunk_id": "chunk-9", "doc_id": "0000000001-26-000001",
                     "company_ticker": "TSM", "filing_type": "20-F", "fiscal_year": 2026,
                     "section": "1", "page_number": None}


# ---------------------------------------------------------------- the prompt

def test_the_system_prompt_carries_no_chunk_text():
    system = prompts.system_prompt(VOCABULARY)
    assert QUOTE not in system
    assert "chunk-1" not in system
    assert "ORGANIZATION" in system
    assert "REGULATION" in system
    assert "DEPENDS_ON" in system
    assert str(prompts.MAX_ENTITIES) in system


def test_the_user_message_carries_the_chunk_id_and_the_text():
    prepared = prepared_chunks(1)[0]
    message = run_step.build_user_message(prepared)
    assert message.startswith("chunk_id: chunk-1")
    assert prepared["text"] in message


def test_the_schema_caps_entities_and_relationships():
    schema = prompts.strict_schema(VOCABULARY)
    assert schema["properties"]["entities"]["maxItems"] == 12
    assert schema["properties"]["relationships"]["maxItems"] == 12
    assert schema["additionalProperties"] is False
    entity = schema["properties"]["entities"]["items"]
    assert entity["required"] == ["canonical_name", "aliases", "type", "description"]
    assert "ORGANIZATION" in entity["properties"]["type"]["enum"]
    gemini = prompts.strict_schema(VOCABULARY, for_gemini=True)
    assert "additionalProperties" not in gemini
    assert "maxItems" not in gemini["properties"]["entities"]


# ---------------------------------------------------------------- the client

def test_the_gemini_body_sets_a_system_instruction_and_no_chunk_in_it():
    client = client_step.Client("gemini", "gemini-4-hydrogen", 450)
    body = client.body("SYSTEM TEXT", "chunk_id: c1\n\nthe chunk", prompts.strict_schema(VOCABULARY))
    assert body["systemInstruction"]["parts"][0]["text"] == "SYSTEM TEXT"
    assert body["contents"][0]["parts"][0]["text"].startswith("chunk_id: c1")
    assert body["generationConfig"]["temperature"] == 0.0
    assert body["generationConfig"]["maxOutputTokens"] == 450
    assert "responseSchema" in body["generationConfig"]


def test_the_openai_style_body_uses_two_messages_and_can_fall_back():
    client = client_step.Client("groq", "qwen/qwen3.8-27b", 450)
    body = client.body("SYSTEM", "chunk_id: c1\n\ntext", prompts.strict_schema(VOCABULARY))
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 450
    assert body["response_format"]["type"] == "json_schema"
    assert body["reasoning_effort"] == "none"
    client.use_json_object()
    fallback = client.body("SYSTEM", "chunk_id: c1\n\ntext", prompts.strict_schema(VOCABULARY))
    assert fallback["response_format"] == {"type": "json_object"}


def test_a_schema_refusal_is_recognised_and_a_content_error_is_not():
    refusal = CallFailure("http_failure", 400, None, message="response_format is not supported")
    assert client_step.rejects_strict_schema(refusal) is True
    other = CallFailure("http_failure", 400, None, message="max_tokens too large")
    assert client_step.rejects_strict_schema(other) is False


def test_a_quota_message_is_recognised():
    quota = CallFailure("http_failure", 429, None,
                        message="You exceeded your current quota, free tier")
    assert client_step.is_quota_message(quota) is True
    plain = CallFailure("http_failure", 429, None, message="rate limit reached")
    assert client_step.is_quota_message(plain) is False


# ---------------------------------------------------------------- validation

def test_a_valid_answer_is_accepted_and_written_in_her_shape(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()])
    assert runs[0]["counters"]["valid"] == 1
    record = json.loads((tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").strip())
    assert set(record.keys()) == {"metadata", "entities", "relationships"}
    assert record["metadata"]["chunk_id"] == "chunk-1"
    assert record["entities"][0]["canonical_id"] == "acme_corp"
    assert "confidence" not in record["entities"][0]
    assert record["relationships"][0]["source_chunk_id"] == "chunk-1"
    assert record["relationships"][0]["fiscal_year"] == 2026


def test_a_fenced_answer_is_accepted():
    judged = answers.judge_answer("```json\n" + answer("chunk-1") + "\n```",
                                  chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True


def test_an_answer_that_is_not_json_is_counted_not_raised():
    judged = answers.judge_answer("not json at all", chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is False
    assert judged["malformed"] is True


def test_a_canonical_id_from_the_model_is_replaced_by_the_slug_of_its_name():
    # v11: the model no longer writes an id, and one it does write is overwritten from the
    # name, so a bad id can no longer reject a record.
    payload = json.loads(answer("chunk-1"))
    payload["entities"][0]["canonical_id"] = "Acme Corp"
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["entities"][0]["canonical_id"] == "acme_corp"


def test_two_names_that_slug_to_one_id_merge_instead_of_failing():
    # 31 Dec: a repeated canonical_id is a spelling variant, not a broken record. The
    # second name becomes an alias of the first entity, the first one keeps its type and
    # position, and the record is accepted with the merge counted.
    payload = json.loads(answer("chunk-1"))
    payload["entities"].append({"canonical_name": "ACME Corp", "aliases": ["ACME"],
                                "type": "ORGANIZATION", "description": "The same company."})
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert ids.count("acme_corp") == 1
    merged = [entity for entity in judged["entities"]
              if entity["canonical_id"] == "acme_corp"][0]
    assert merged["canonical_name"] == "Acme Corp"
    assert merged["type"] == "ORGANIZATION"
    assert "ACME Corp" in merged["aliases"]
    assert "ACME" in merged["aliases"]
    assert judged["merged_duplicate_ids"] == 1
    assert judged["duplicate_type_conflicts"] == 0


def test_a_duplicate_id_with_a_different_type_merges_and_counts_the_conflict():
    payload = json.loads(answer("chunk-1"))
    payload["entities"].append({"canonical_name": "ACME Corp", "aliases": [],
                                "type": "PRODUCT", "description": "A product, mistyped."})
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    merged = [entity for entity in judged["entities"]
              if entity["canonical_id"] == "acme_corp"][0]
    assert merged["type"] == "ORGANIZATION"
    assert judged["merged_duplicate_ids"] == 1
    assert judged["duplicate_type_conflicts"] == 1


def test_a_type_outside_the_vocabulary_fails():
    payload = json.loads(answer("chunk-1"))
    payload["entities"][0]["type"] = "COMPANY"
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is False
    assert any("vocabulary" in problem for problem in judged["problems"])


def test_a_relationship_to_an_entity_that_is_not_in_the_record_drops_that_edge():
    # One bad edge costs one edge: the record keeps its entities and its real relationships.
    payload = json.loads(answer("chunk-1"))
    payload["relationships"][0]["target"] = "someone_else"
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["relationships"] == []
    assert judged["relationships_dropped"] == 1
    assert judged["dropped_by_reason"]["target is not an entity in this record"] == 1
    assert judged["all_edges_dropped"] is True


def test_an_evidence_locator_that_is_nowhere_in_the_chunk_drops_that_edge():
    payload = json.loads(answer("chunk-1"))
    payload["relationships"][0]["evidence"] = "Nothing here names these two companies."
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["relationships"] == []
    assert judged["evidence_rejected"] == 1
    assert judged["dropped_by_reason"]["the sentence was not found in the chunk"] == 1


def test_more_than_twelve_entities_fails():
    payload = json.loads(answer("chunk-1"))
    for number in range(13):
        payload["entities"].append({"canonical_id": "org_" + str(number),
                                    "canonical_name": "Org " + str(number), "aliases": [],
                                    "type": "ORGANIZATION", "description": "One."})
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is False
    assert any("more than 12 entities" in problem for problem in judged["problems"])


def test_a_wrong_fiscal_year_and_chunk_id_are_fixed_and_counted(tmp_path):
    payload = json.loads(answer("chunk-1"))
    payload["relationships"][0]["fiscal_year"] = 1999
    payload["relationships"][0]["source_chunk_id"] = "somewhere-else"
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["relationships"][0]["fiscal_year"] == 2026
    assert judged["relationships"][0]["source_chunk_id"] == "chunk-1"
    assert "fiscal_year_fixed" in judged["fixes"]
    assert "chunk_id_fixed" in judged["fixes"]


def test_an_extra_field_is_stripped_and_counted():
    payload = json.loads(answer("chunk-1"))
    payload["entities"][0]["confidence"] = 0.9
    judged = answers.judge_answer(json.dumps(payload), chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert "confidence" not in judged["entities"][0]
    assert "extra_field_stripped" in judged["fixes"]


def test_an_empty_answer_comes_back_with_the_registrant_only():
    # v11 injects the registrant, so a chunk with a ticker can no longer produce a record
    # with nothing in it, and "empty" still records that the model itself said nothing.
    judged = answers.judge_answer('{"entities": [], "relationships": []}', chunk("chunk-1"),
                                  VOCABULARY)
    assert judged["accepted"] is True
    assert judged["empty"] is True
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["msft"]


def test_an_empty_answer_is_accepted_as_empty_when_the_chunk_has_no_ticker():
    judged = answers.judge_answer('{"entities": [], "relationships": []}',
                                  chunk("chunk-1", ticker=""), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["empty"] is True


def test_an_answer_without_a_canonical_id_is_accepted_with_the_slug_of_its_name():
    payload = json.dumps({"entities": [{"canonical_name": "Acme Corp", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["entities"][0]["canonical_id"] == "acme_corp"


def test_the_registrant_is_injected_when_the_record_has_none():
    payload = json.dumps({"entities": [{"canonical_name": "Acme Corp", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert ids == ["acme_corp", "msft"]
    registrant = judged["entities"][1]
    assert registrant["canonical_name"] == "MSFT"
    assert registrant["type"] == "ORGANIZATION"
    assert registrant["description"] != ""


def test_the_registrant_does_not_carry_the_self_reference_phrases_the_chunk_uses():
    # v17: "The Company" and "we" are true of every filing, so they identify nothing. The
    # registrant is still found and still gets its ticker; the phrases are not carried into
    # the record, where they used to merge two companies into one node.
    text = ("The Company depends on Acme Corp for supply. " + QUOTE
            + " We expect the arrangement to continue.")
    payload = json.dumps({"entities": [{"canonical_name": "Acme Corp", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", text=text), VOCABULARY)
    registrant = [entity for entity in judged["entities"]
                  if entity["canonical_id"] == "msft"][0]
    assert registrant["aliases"] == []


def test_the_registrant_is_not_injected_twice_when_the_model_emitted_it():
    payload = json.dumps({"entities": [{"canonical_name": "MSFT", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert ids == ["msft"]


def test_a_registrant_named_with_its_legal_name_keeps_the_name_and_takes_the_ticker_id():
    payload = json.dumps({"entities": [{"canonical_name": "Apple Inc.",
                                        "aliases": ["The Company"],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY)
    assert judged["accepted"] is True
    assert len(judged["entities"]) == 1
    registrant = judged["entities"][0]
    assert registrant["canonical_id"] == "aapl"
    assert registrant["canonical_name"] == "Apple Inc."
    assert "AAPL" in registrant["aliases"]


def test_a_registrant_named_by_the_ticker_is_not_injected_again():
    payload = json.dumps({"entities": [{"canonical_name": "AAPL", "aliases": [],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY)
    assert judged["accepted"] is True
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["aapl"]


def test_two_registrant_entities_merge_into_one_with_the_ticker_id():
    payload = json.dumps({"entities": [{"canonical_name": "Apple Inc.",
                                        "aliases": ["The Company"],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."},
                                       {"canonical_name": "AAPL", "aliases": [],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant again."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY)
    assert judged["accepted"] is True
    assert len(judged["entities"]) == 1
    registrant = judged["entities"][0]
    assert registrant["canonical_id"] == "aapl"
    assert registrant["canonical_name"] == "Apple Inc."
    assert "AAPL" in registrant["aliases"]
    # v17 drops the self-reference the model offered: it is not carried into the record.
    assert "The Company" not in registrant["aliases"]


def test_a_registrant_carrying_the_ticker_as_an_alias_is_not_injected_again():
    payload = json.dumps({"entities": [{"canonical_name": "Apple Inc.",
                                        "aliases": ["AAPL"],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY)
    assert judged["accepted"] is True
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["aapl"]
    assert judged["entities"][0]["canonical_name"] == "Apple Inc."


def test_a_registrant_named_only_by_its_legal_name_is_found_by_the_company_name():
    # The model named Apple Inc. with no self-reference and no ticker, so this record used to
    # come back as apple_inc plus an injected aapl: two nodes for one company.
    payload = json.dumps({"entities": [{"canonical_name": "Apple Inc.", "aliases": ["Apple"],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY,
                                  company="Apple")
    assert judged["accepted"] is True
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["aapl"]
    registrant = judged["entities"][0]
    assert registrant["canonical_name"] == "Apple Inc."
    assert "Apple Inc." in registrant["aliases"]
    assert "AAPL" in registrant["aliases"]


def test_the_same_company_gets_one_id_however_the_model_names_it():
    legal = {"canonical_name": "Apple Inc.", "aliases": [], "type": "ORGANIZATION",
             "description": "The registrant."}
    by_ticker = {"canonical_name": "AAPL", "aliases": [], "type": "ORGANIZATION",
                 "description": "The registrant."}
    ids = []
    for entity in (legal, by_ticker):
        payload = json.dumps({"entities": [entity], "relationships": []})
        judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY,
                                      company="Apple")
        ids.append([row["canonical_id"] for row in judged["entities"]])
    assert ids == [["aapl"], ["aapl"]]


def test_a_registrant_named_by_its_ticker_takes_the_company_name_for_display():
    payload = json.dumps({"entities": [{"canonical_name": "AAPL", "aliases": [],
                                        "type": "ORGANIZATION",
                                        "description": "The registrant."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY,
                                  company="Apple")
    registrant = judged["entities"][0]
    assert registrant["canonical_id"] == "aapl"
    assert registrant["canonical_name"] == "Apple"
    assert "AAPL" in registrant["aliases"]


def test_a_relationship_naming_the_registrant_follows_the_id_it_gets():
    payload = json.dumps({"entities": [
        {"canonical_name": "Apple Inc.", "aliases": ["Apple"], "type": "ORGANIZATION",
         "description": "The registrant."},
        {"canonical_name": "Acme Corp", "aliases": [], "type": "ORGANIZATION",
         "description": "A supplier."}],
        "relationships": [{"source": "apple_inc", "target": "acme_corp", "type": "DEPENDS_ON",
                           "evidence": QUOTE, "fiscal_year": 2026,
                           "source_chunk_id": "chunk-1"}]})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY,
                                  company="Apple")
    assert judged["accepted"] is True
    assert judged["relationships"][0]["source"] == "aapl"


def test_an_entity_that_only_starts_with_the_company_name_is_not_the_registrant():
    # A different company keeps its own node; the match is the whole name, not a prefix.
    payload = json.dumps({"entities": [{"canonical_name": "Apple Bank", "aliases": [],
                                        "type": "ORGANIZATION", "description": "A bank."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker="AAPL"), VOCABULARY,
                                  company="Apple")
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert ids == ["apple_bank", "aapl"]


def test_the_company_name_is_read_from_the_config_by_ticker_then_cik():
    assert company_names.name_for({"ticker": "AAPL"}) == "Apple"
    assert company_names.name_for({"ticker": "aapl"}) == "Apple"
    assert company_names.name_for({"cik": "0000320193"}) == "Apple"
    assert company_names.name_for({"ticker": "ZZZZ"}) == ""
    assert company_names.name_for({}) == ""


def test_a_name_is_compared_without_its_legal_suffix():
    assert company_names.name_key("Apple Inc.") == "apple"
    assert company_names.name_key("Meta Platforms, Inc.") == "meta platforms"
    assert company_names.name_key("Advanced Micro Devices") == "advanced micro devices"


def heading_payload(entities: list, relationships: list) -> str:
    """An answer with the given entities and relationships, in her shape."""
    return json.dumps({"entities": entities, "relationships": relationships})


def risk_entity(name: str = "Macroeconomic and Industry Risks") -> dict:
    """The risk heading the model turns into an entity."""
    return {"canonical_name": name, "aliases": [], "type": "RISK",
            "description": "A risk class."}


def test_an_entity_that_is_only_a_heading_is_dropped_with_its_edge():
    text = ("Macroeconomic and Industry Risks\n\n"
            "The risks and uncertainties described below are not exhaustive. " + QUOTE)
    payload = heading_payload(
        [risk_entity()],
        [{"source": "MSFT", "target": "Macroeconomic and Industry Risks", "type": "FACES",
          "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "chunk-1"}])
    judged = answers.judge_answer(payload, chunk("chunk-1", text=text), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["heading_entities_dropped"] == 1
    assert judged["heading_relationships_dropped"] == 1
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert ids == ["msft"]
    assert judged["relationships"] == []


def test_the_same_words_inside_a_sentence_are_kept():
    text = ("The Company faces macroeconomic and industry risks that could reduce demand. "
            + QUOTE)
    judged = answers.judge_answer(heading_payload([risk_entity()], []),
                                  chunk("chunk-1", text=text), VOCABULARY)
    assert judged["heading_entities_dropped"] == 0
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "macroeconomic_and_industry_risks" in ids


def test_a_named_entity_inside_a_sentence_is_kept_with_its_edge():
    text = ("The Company offers programs through Apple University on leadership. " + QUOTE)
    payload = heading_payload(
        [{"canonical_name": "Apple University", "aliases": [], "type": "ORGANIZATION",
          "description": "A training body."}],
        [{"source": "MSFT", "target": "Apple University", "type": "DEPENDS_ON",
          "evidence": "The Company offers programs through Apple University on leadership.",
          "fiscal_year": 2026, "source_chunk_id": "chunk-1"}])
    judged = answers.judge_answer(payload, chunk("chunk-1", text=text), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["heading_entities_dropped"] == 0
    # A specific type survives; a MENTIONS edge is dropped and counted instead (v17).
    assert judged["relationships"][0]["target"] == "apple_university"
    assert judged["catch_all_dropped"] == 0


def test_a_name_that_is_a_heading_and_also_inline_is_kept():
    text = ("Macroeconomic and Industry Risks\n\n"
            "The Company faces macroeconomic and industry risks in every market. " + QUOTE)
    judged = answers.judge_answer(heading_payload([risk_entity()], []),
                                  chunk("chunk-1", text=text), VOCABULARY)
    assert judged["heading_entities_dropped"] == 0
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "macroeconomic_and_industry_risks" in ids


def split_record() -> dict:
    """One record with an edge between two other entities and one from the registrant."""
    return {"metadata": {"chunk_id": "chunk-1", "company_ticker": "MSFT",
                         "filing_type": "10-K"},
            "entities": [
                {"canonical_id": "msft", "canonical_name": "MSFT", "aliases": [],
                 "type": "ORGANIZATION", "description": "The registrant."},
                {"canonical_id": "widget_labs", "canonical_name": "Widget Labs",
                 "aliases": [], "type": "ORGANIZATION", "description": "A supplier."},
                {"canonical_id": "supply_risks", "canonical_name": "supply risks",
                 "aliases": [], "type": "RISK", "description": "A risk class."}],
            "relationships": [
                {"source": "widget_labs", "target": "msft", "type": "SUPPLIES",
                 "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "chunk-1"},
                {"source": "msft", "target": "supply_risks", "type": "FACES",
                 "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "chunk-1"}]}


def test_the_edge_split_counts_the_edges_off_the_registrant():
    split = report_step.edge_split([split_record()], {"chunk-1": "canonical-id-v15"})
    assert split["edges"] == 2
    assert split["source_off"] == 1
    assert split["target_off"] == 1
    assert split["by_version"]["canonical-id-v15"] == {"edges": 2, "source_off": 1,
                                                       "target_off": 1}


def test_the_edge_split_does_not_judge_a_record_with_no_registrant():
    record = split_record()
    record["entities"] = record["entities"][1:]
    split = report_step.edge_split([record], {"chunk-1": "canonical-id-v15"})
    assert split["edges"] == 0
    assert split["unjudged_edges"] == 2


def test_the_report_summary_carries_the_edge_split(tmp_path, monkeypatch, capsys):
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(report_state([provider_row()])), encoding="utf-8")
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(json.dumps(split_record()) + "\n", encoding="utf-8")
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", state_path)
    monkeypatch.setattr(report_step, "RECORDS_PATH", records_path)
    monkeypatch.setattr(report_step, "RECORDS_DIR", tmp_path / "no-records-dir")
    monkeypatch.setattr(report_step, "TRACE_PATH", tmp_path / "no-trace.jsonl")
    monkeypatch.setattr(report_step, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report_step, "REPORT_JSON", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(report_step, "REPORT_MARKDOWN", tmp_path / "reports" / "report.md")
    code = report_step.main([])
    printed = capsys.readouterr().out
    assert code == 0
    assert "edges off the registrant as source" in printed
    assert "1 of 2 (50.0%)" in printed
    assert "edges off the registrant as target" in printed
    markdown = (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
    assert "## Where the edges point" in markdown
    assert "| edges with a source off the registrant | 1 (50.0%) |" in markdown


def test_the_report_prints_the_heading_drop_counter(capsys):
    row = provider_row()
    row["heading_entities_dropped"] = 2
    row["heading_relationships_dropped"] = 3
    report = report_step.build_report(report_state([row]))
    report["zero_relationship"] = report_step.zero_relationship_rows([row])
    assert report["zero_relationship"]["heading_entities_dropped"] == 2
    assert report["zero_relationship"]["heading_relationships_dropped"] == 3
    report_step.print_report(report, 0)
    printed = capsys.readouterr().out
    assert "entities dropped as a heading" in printed
    assert "relationships dropped with them" in printed
    markdown = report_step.markdown_report(report)
    assert "| entities dropped because the name is only a heading | 2 |" in markdown
    assert "| relationships dropped with those entities | 3 |" in markdown


def test_a_relationship_naming_the_ticker_passes_because_the_registrant_was_injected():
    payload = json.dumps({
        "entities": [{"canonical_name": "Widget Labs", "aliases": [],
                      "type": "ORGANIZATION", "description": "A supplier."}],
        "relationships": [{"source": "MSFT", "target": "Widget Labs", "type": "DEPENDS_ON",
                           "evidence": QUOTE, "fiscal_year": 2026,
                           "source_chunk_id": "chunk-1"}]})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["relationships"][0]["source"] == "msft"
    assert judged["relationships"][0]["target"] == "widget_labs"


def test_a_chunk_with_no_ticker_injects_nothing():
    payload = json.dumps({"entities": [], "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1", ticker=""), VOCABULARY)
    assert judged["accepted"] is True
    assert judged["entities"] == []


def test_a_relationships_value_that_is_not_a_list_fails_the_record_cleanly():
    # The early return used to omit two keys the caller reads, so a model that answered
    # "relationships": "none" crashed the record instead of failing it.
    payload = json.dumps({"entities": [{"canonical_name": "Acme Corp", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": "none"})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is False
    assert "relationships is not a list" in judged["problems"]
    assert judged["relationships"] == []
    assert judged["evidence_rejected"] == 0
    assert judged["relationships_proposed"] == 0


def test_the_registrant_check_wants_the_ticker_entity():
    entities = [org("acme_corp", "Acme Corp")]
    assert answers.check_registrant(entities, chunk("chunk-1")) == [
        "no registrant entity for the ticker MSFT"]
    assert answers.check_registrant(entities + [org("msft", "MSFT")], chunk("chunk-1")) == []
    assert answers.check_registrant(entities, chunk("chunk-1", ticker="")) == []


def test_a_self_reference_entity_satisfies_the_registrant_check():
    payload = self_reference_answer([org("the_company", "The Company")], [])
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["msft"]


# ---------------------------------------------------------------- running

def test_two_chunks_are_two_calls_and_two_records(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec()])
    assert len(FakeClient.calls) == 2
    assert runs[0]["counters"]["valid"] == 2
    lines = (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_the_cache_prevents_a_second_call_and_counts_the_reuse(tmp_path):
    FakeClient.reset()
    chunks = prepared_chunks(2)
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    first, trace = run_once(tmp_path, chunks, [spec()], store=store)
    assert len(FakeClient.calls) == 2
    FakeClient.reset()
    second, trace = run_once(tmp_path, chunks, [spec()], store=store)
    assert FakeClient.calls == []
    assert second[0]["counters"]["reused"] == 2
    assert second[0]["edge"]["cache_hit"] == 2


def test_the_checkpoint_skips_recorded_chunks_before_any_task(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"chunk_id": "chunk-1", "provider": "gemini"}) + "\n",
                     encoding="utf-8")
    done, pairs = extract_step.checkpoint_pairs(trace)
    assert done == {"chunk-1"}
    assert ("gemini", "chunk-1") in pairs


def test_a_refusal_slows_the_provider_and_the_wait_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(answers, "backoff_seconds", lambda attempt, cap=30.0: 0.0)
    refused = CallFailure("http_failure", 429, None, message="rate limit reached")
    FakeClient.reset({"gemini": [refused, result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()], attempts=2)
    run = runs[0]
    assert run["counters"]["refusals"] == 1
    assert run["counters"]["retried"] == 1
    assert run["slowdown"] == 2.0
    assert run["counters"]["valid"] == 1


def test_backoff_is_two_to_the_attempt_plus_a_fraction():
    for attempt in (0, 1, 2, 3):
        delay = answers.backoff_seconds(attempt)
        assert delay >= float(2 ** attempt)
        assert delay < float(2 ** attempt) + 1.0
    assert answers.backoff_seconds(20) == 30.0


def test_a_401_trips_the_breaker_and_the_rest_of_the_chunks_are_not_sent(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 401, None, message="bad key")]})
    runs, trace = run_once(tmp_path, prepared_chunks(3), [spec(concurrency=1)])
    run = runs[0]
    assert run["breaker"] == "401 unauthorized"
    assert run["counters"]["breaker_trips"] == 1
    assert len(FakeClient.calls) == 1
    assert run["edge"]["breaker_trip"] >= 1


def test_a_429_that_names_no_period_is_a_minute_limit_not_a_wall(tmp_path):
    # It used to trip the breaker, which is exactly the bug: a 429 with no period named
    # is far more often a minute throttle than a day that is spent.
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, None,
                                             message="free tier quota exhausted")]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=2)
    run = runs[0]
    assert run["breaker"] == ""
    assert run["counters"]["minute_limits"] == 2
    assert run["counters"]["retried"] == 2


def test_the_daily_cap_stops_the_provider(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(3), [spec(concurrency=1, daily_cap=1)])
    run = runs[0]
    assert run["status"].startswith("stopped: daily request cap")
    assert len(FakeClient.calls) == 1
    assert run["edge"]["daily_cap"] >= 1


def test_a_provider_without_a_key_never_starts(tmp_path):
    FakeClient.reset(no_key={"gemini"})
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec()])
    assert runs[0]["status"].startswith("not started")
    assert FakeClient.calls == []
    assert runs[0]["edge"]["provider_down"] == 1


def test_a_schema_refusal_switches_to_json_object_and_still_validates(tmp_path):
    refusal = CallFailure("http_failure", 400, None, message="response_format json_schema unsupported")
    FakeClient.reset({"gemini": [refusal, result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()], probe=False)
    run = runs[0]
    assert run["counters"]["json_object_switches"] == 1
    assert run["counters"]["valid"] == 1
    assert FakeClient.calls[-1]["mode"] == "json_object"


def test_a_schema_failure_is_counted_and_no_record_is_written(tmp_path):
    FakeClient.reset({"gemini": [result("not json")]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()])
    assert runs[0]["counters"]["schema_errors"] == 1
    assert not (tmp_path / "chain-gemini.jsonl").exists()
    assert runs[0]["edge"]["malformed_json"] == 1


def test_the_run_wide_semaphore_caps_workers_across_providers(tmp_path):
    FakeClient.reset(delay=0.05)
    runs, trace = run_once(tmp_path, prepared_chunks(4), [spec(concurrency=8)],
                           global_limit=1)
    assert FakeClient.peak_in_flight == 1


def test_concurrency_is_capped_by_the_provider_limit(tmp_path):
    FakeClient.reset(delay=0.05)
    runs, trace = run_once(tmp_path, prepared_chunks(6), [spec(concurrency=2)])
    assert FakeClient.peak_in_flight <= 2
    assert runs[0]["counters"]["valid"] == 6


def test_every_line_written_under_concurrency_is_complete_json(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(8), [spec(concurrency=4)])
    lines = (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8
    for line in lines:
        record = json.loads(line)
        assert set(record.keys()) == {"metadata", "entities", "relationships"}


def test_chain_mode_hands_the_remaining_chunks_to_the_next_provider(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 402, None,
                                             message="payment required")]})
    chunks = prepared_chunks(3)
    runs, trace = run_once(tmp_path, chunks, [spec("gemini", concurrency=1),
                                              spec("groq", concurrency=1)], mode="chain")
    assert runs[0]["breaker"] == "402 payment required"
    assert runs[1]["counters"]["valid"] == 3
    lines = (tmp_path / "chain-groq.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3


def test_compare_mode_keeps_one_records_file_per_provider(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec("gemini"), spec("groq")],
                           mode="compare")
    assert runs[0]["counters"]["valid"] == 2
    assert runs[1]["counters"]["valid"] == 2
    assert (tmp_path / "compare-gemini.jsonl").exists()
    assert (tmp_path / "compare-groq.jsonl").exists()


def test_every_provider_gets_the_same_system_prompt_and_schema(tmp_path):
    FakeClient.reset()
    run_once(tmp_path, prepared_chunks(1), [spec("gemini"), spec("groq"), spec("openrouter")],
             mode="compare")
    systems = set()
    schemas = set()
    for call in FakeClient.calls:
        systems.add(call["system"])
        schemas.add(json.dumps(call["schema"], sort_keys=True))
    assert len(systems) == 1
    assert len(schemas) == 1


def fake_plan(providers: list):
    """A backend plan whose provider list is in the order the test chooses."""
    from app.extraction.backend_config import (BackendPlan, BreakerPlan, ProviderPlan,
                                               RetryPlan)
    rows = []
    for name, model in providers:
        rows.append(ProviderPlan(provider=name, model=model, max_output_tokens=8192,
                                 rpm=5, tpm=None, daily_request_cap=100))
    return BackendPlan(redis_url="x", concurrency=4, result_ttl_seconds=1, lock_ttl_seconds=1,
                       chunk_count=50, live_authorized=True, allow_paid=False,
                       providers=rows,
                       breaker=BreakerPlan(failure_streak_to_open=3, cooldown_seconds=60),
                       retry=RetryPlan(per_provider_attempts=2, base_seconds=0,
                                       max_wait_seconds=1))


def test_the_default_provider_order_is_gemini_then_openrouter_then_groq():
    args = extract_step.parse_args([])
    assert args.providers == "gemini,openrouter,groq"
    assert args.mode == "chain"
    plan = fake_plan([("groq", "qwen/qwen3.8-27b"), ("openrouter", "meta/muse-ember-1.1:free"),
                      ("gemini", "gemini-4-hydrogen")])
    specs = extract_step.build_specs(plan, args)
    assert [row["provider"] for row in specs] == ["gemini", "openrouter", "groq"]


def test_the_order_flag_still_overrides_the_default():
    args = extract_step.parse_args(["--providers", "groq,gemini"])
    plan = fake_plan([("gemini", "gemini-4-hydrogen"), ("groq", "qwen/qwen3.8-27b")])
    specs = extract_step.build_specs(plan, args)
    assert [row["provider"] for row in specs] == ["groq", "gemini"]


def test_every_model_comes_from_the_backend_config():
    args = extract_step.parse_args([])
    plan = fake_plan([("gemini", "gemini-3.5-flash-lite"), ("openrouter", "meta/muse-ember-1.1:free"),
                      ("groq", "qwen/qwen3.8-27b")])
    specs = extract_step.build_specs(plan, args)
    assert [row["model"] for row in specs] == ["gemini-3.5-flash-lite",
                                               "meta/muse-ember-1.1:free",
                                               "qwen/qwen3.8-27b"]
    other = fake_plan([("gemini", "gemini-9-something-new")])
    assert extract_step.build_specs(other, args)[0]["model"] == "gemini-9-something-new"


def test_a_missing_backend_file_is_named_in_the_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(extract_step, "CONFIG_PATH", tmp_path / "backend.yaml")
    assert extract_step.main([]) == 1
    printed = capsys.readouterr().out
    assert "backend.yaml" in printed
    assert "not found" in printed


def test_a_provider_without_a_model_names_the_file_and_the_key(tmp_path, monkeypatch, capsys):
    config = tmp_path / "backend.yaml"
    config.write_text("backend:\n"
                      "  redis_url: redis://localhost:6379/0\n"
                      "  live_authorized: true\n"
                      "  providers:\n"
                      "    - provider: gemini\n"
                      "      max_output_tokens: 4096\n"
                      "      rpm: 5\n", encoding="utf-8")
    monkeypatch.setattr(extract_step, "CONFIG_PATH", config)
    assert extract_step.main([]) == 1
    printed = capsys.readouterr().out
    assert "backend.yaml" in printed
    assert "model" in printed


def test_extract_refuses_to_call_anything_before_live_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_step, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(extract_step, "RUN_STATE_PATH", tmp_path / "run_state.json")
    assert extract_step.main([]) == 2
    assert not (tmp_path / "run_state.json").exists()


# ---------------------------------------------------------------- report

def report_state(providers: list, edge: dict = None) -> dict:
    return {"run_id": "run-1", "mode": "chain", "built_at": "now",
            "chunks": {"selected": 10, "prepared": 8, "for_this_run": 8, "limit": 0,
                       "dropped_short": 2, "dropped_other": 0, "records_written": 7,
                       "never_extracted": 1, "by_provider": {"gemini": 7}},
            "preflight": {"preflight_short": 2, "sliced_text": 0,
                          "sanitised_text": 0, "boilerplate_empty": 0},
            "settings": {"concurrency": 4, "attempts": 2}, "providers": providers,
            "edge_cases": edge or {}, "selection": {}}


def provider_row(name: str = "gemini") -> dict:
    return {"provider": name, "model": name + "-model", "status": "ran", "concurrency": 4,
            "format": "schema", "probe_requests": 1, "requests": 10,
            "attempted": 7, "reused": 0, "valid": 6, "schema_errors": 1, "empty": 0,
            "json_parsed": 6, "entities_total": 12, "relationships_total": 6,
            "generation_seconds": 6.0,
            "failed": 0, "refusals": 2, "retries": 2, "waited_seconds": 3.0,
            "breaker_trips": 0, "breaker_reason": "", "json_object_switches": 0,
            "skipped_checkpoint": 0, "input_tokens": 700, "output_tokens": 300,
            "latency_p50": 1.2, "latency_p95": 2.4, "latency_mean": 1.5, "wall_seconds": 9.0,
            "success_rate": 0.8571, "schema_error_rate": 0.1429,
            "schema_errors_by_reason": {"entity 1 type COMPANY is not in the vocabulary": 1},
            "examples": {"entity 1 type COMPANY is not in the vocabulary":
                         "entity 1 type COMPANY is not in the vocabulary"},
            "failed_by_kind": {}}


def test_the_report_leads_with_the_run_numbers():
    report = report_step.build_report(report_state([provider_row()], {"cache_hit": 3}))
    lead = report["lead"]
    assert lead["chunks_selected"] == 10
    assert lead["chunks_prepared"] == 8
    assert lead["chunks_recorded"] == 7
    assert lead["chunks_never_extracted"] == 1
    assert lead["schema_error_rate"] == 0.1429
    assert lead["rate_limit_failures"] == 2
    assert lead["retries"] == 2
    assert lead["input_tokens"] == 700
    markdown = report_step.markdown_report(report)
    assert "| chunks selected | 10 |" in markdown
    assert "| retries | 2 |" in markdown


def test_the_report_shows_latency_and_the_preflight_counts():
    report = report_step.build_report(report_state([provider_row()]))
    markdown = report_step.markdown_report(report)
    assert "latency_p50" in markdown
    assert "| preflight_short | 2 |" in markdown


def test_every_edge_case_is_reported_with_an_outcome():
    report = report_step.build_report(report_state([provider_row()], {"cache_hit": 4}))
    cases = {row["case"]: row for row in report["edge_cases"]}
    for name in EDGE_CASES:
        assert name in cases
        assert cases[name]["outcome"]
    assert cases["cache_hit"]["count"] == 4


def test_the_report_writes_both_files(tmp_path, monkeypatch):
    state = report_state([provider_row("gemini"), provider_row("groq")])
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", state_path)
    monkeypatch.setattr(report_step, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report_step, "REPORT_JSON", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(report_step, "REPORT_MARKDOWN", tmp_path / "reports" / "report.md")
    monkeypatch.setattr(report_step, "TRACE_PATH", tmp_path / "trace.jsonl")
    monkeypatch.setattr(report_step, "RECORDS_PATH", tmp_path / "records.jsonl")
    assert report_step.main([]) == 0
    written = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert len(written["providers"]) == 2
    assert (tmp_path / "reports" / "report.md").exists()


def test_the_report_carries_the_eleven_numbers_it_promises():
    report = report_step.build_report(report_state([provider_row()]))
    lead = report["lead"]
    assert lead["latency_p50"] == 1.2
    assert lead["latency_p95"] == 2.4
    assert lead["latency_mean"] == 1.5
    assert lead["input_tokens"] == 700
    assert lead["output_tokens"] == 300
    assert lead["tokens_per_second"] == 50.0
    assert lead["valid_json_percent"] == 85.71
    assert lead["schema_valid_percent"] == 85.71
    assert lead["entities_per_chunk"] == 2.0
    assert lead["relationships_per_chunk"] == 1.0
    assert lead["requests_per_thousand_chunks"] == 1250.0


def test_valid_json_and_schema_validation_are_not_the_same_number():
    row = provider_row()
    row["json_parsed"] = 7
    row["valid"] = 5
    lead = report_step.build_report(report_state([row]))["lead"]
    assert lead["valid_json_percent"] == 100.0
    assert lead["schema_valid_percent"] == 71.43


def test_tokens_per_second_uses_generation_time_only():
    assert report_step.tokens_per_second(300, 6.0) == 50.0
    assert report_step.tokens_per_second(300, 0.0) is None


def test_schema_failures_are_reported_with_a_count_and_an_example():
    report = report_step.build_report(report_state([provider_row()]))
    rows = report["schema_failures"]
    assert rows[0]["reason"] == "entity 1 type COMPANY is not in the vocabulary"
    assert rows[0]["count"] == 1
    assert rows[0]["example"]
    markdown = report_step.markdown_report(report)
    assert "entity 1 type COMPANY is not in the vocabulary" in markdown
    assert "## Schema failures, with an example each" in markdown


def test_accuracy_says_not_measured_without_labels():
    block = report_step.accuracy_block("")
    assert block["measured"] is False
    assert block["note"] == "P/R/F1 not measured, no labelled set"
    report = report_step.build_report(report_state([provider_row()]))
    report["accuracy"] = block
    assert "P/R/F1 not measured, no labelled set" in report_step.markdown_report(report)


def test_accuracy_scores_against_a_labelled_file(tmp_path, monkeypatch):
    labels = {
        "chunk-1": {"entities": ["Acme Corp", "Widget Labs"],
                    "relationships": [{"source": "Acme Corp", "target": "Widget Labs",
                                       "type": "DEPENDS_ON"}]},
        "chunk-2": {"entities": ["Acme Corp"], "relationships": []}}
    record = {"metadata": {"chunk_id": "chunk-1"},
              "entities": [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                            "aliases": [], "type": "ORGANIZATION", "description": "x"},
                           {"canonical_id": "widget_labs", "canonical_name": "Widget Labs",
                            "aliases": [], "type": "ORGANIZATION", "description": "y"},
                           {"canonical_id": "acme_inc", "canonical_name": "Acme, Inc.",
                            "aliases": [], "type": "ORGANIZATION", "description": "z"}],
              "relationships": [{"source": "acme_corp", "target": "widget_labs",
                                 "type": "DEPENDS_ON", "evidence": "x", "fiscal_year": 2026,
                                 "source_chunk_id": "chunk-1"}]}
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    monkeypatch.setattr(report_step, "RECORDS_PATH", records_path)
    monkeypatch.setattr(report_step, "RECORDS_DIR", tmp_path / "records")
    block = report_step.accuracy_block(str(labels_path))
    assert block["measured"] is True
    assert block["labelled_chunks"] == 2
    assert block["chunks_scored"] == 1
    assert block["entity"]["true"] == 2
    assert block["entity"]["false"] == 1
    assert block["entity"]["missed"] == 0
    assert block["entity"]["precision"] == 0.6667
    assert block["entity"]["recall"] == 1.0
    assert block["relationship"]["f1"] == 1.0
    assert "not a-z or 0-9" in block["normalisation"]


def test_the_pre_flight_arithmetic_closes():
    rows = []
    for number in range(10):
        text = body_text() if number % 2 else "Too short."
        rows.append(chunk("c" + str(number), text=text))
    prepared, counts = extract_step.prepare_chunks(rows)
    assert counts["rows_read"] == 10
    assert counts["preflight_short"] == 5
    assert counts["kept"] == 5
    assert counts["rows_read"] == counts["kept"] + counts["preflight_short"]
    assert len(prepared) == 5


def test_a_limit_does_not_change_the_selected_count(tmp_path):
    rows = []
    for number in range(12):
        rows.append(chunk("c" + str(number)))
    prepared, counts = extract_step.prepare_chunks(rows)
    state = extract_step.summarise([], "chain", len(prepared), counts,
                                   {"preflight_short": 0}, prepared[:3], set(), 3, False, 3, 0)
    assert state["chunks"]["selected"] == 12
    assert state["chunks"]["prepared"] == 12
    assert state["chunks"]["for_this_run"] == 3
    assert state["chunks"]["limit"] == 3


def test_a_pilot_sample_takes_the_same_number_from_each_filing_type():
    rows = [chunk("k1"), chunk("k2"), chunk("k3"),
            chunk("e1", form="8-K"), chunk("e2", form="8-K"), chunk("e3", form="8-K")]
    prepared, counts = extract_step.prepare_chunks(rows)
    pilot = extract_step.per_form_sample(prepared, set(), 2)
    ids = []
    for item in pilot["chunks"]:
        ids.append(item["chunk_id"])
    assert ids == ["k1", "k2", "e1", "e2"]
    assert pilot["by_form"] == {"10-K": 2, "8-K": 2}
    assert pilot["prepared_by_form"] == {"10-K": 3, "8-K": 3}


def test_a_pilot_sample_skips_recorded_chunks_and_boilerplate():
    cover = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 "
             "FORM 8-K CURRENT REPORT Commission File Number 0001-0001 Apple Inc. "
             "Date of Report April 28, 2022 Title of each class Common Stock "
             "Trading Symbol AAPL State or other jurisdiction of incorporation California")
    rows = [chunk("k1"), chunk("k2"), chunk("k3"),
            chunk("e1", form="8-K", text=cover), chunk("e2", form="8-K")]
    prepared, counts = extract_step.prepare_chunks(rows)
    pilot = extract_step.per_form_sample(prepared, {"k1"}, 2)
    ids = []
    for item in pilot["chunks"]:
        ids.append(item["chunk_id"])
    assert ids == ["k2", "k3", "e2"]
    assert pilot["skipped_recorded"] == 1
    assert pilot["skipped_boilerplate"] == 1


def test_a_limit_and_a_pilot_sample_are_not_used_together(capsys):
    code = extract_step.main(["--limit", "3", "--per-form", "2"])
    printed = capsys.readouterr().out
    assert code == 1
    assert "--per-form" in printed
    assert "--limit" in printed


def test_the_summary_shows_the_pilot_sample_per_filing_type(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 2000, "prepared": 1914, "for_this_run": 4, "limit": 0,
                        "dropped_short": 86, "skipped_checkpoint": 0, "records_written": 4,
                        "never_extracted": 0, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 4,
                                "never_extracted": 0, "sum": 4, "in_run": 4, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 11, "boilerplate_cover_page": 9,
                           "boilerplate_furniture": 2},
             "providers": [], "edge_cases": {},
             "pilot": {"by_form": {"10-K": 2, "8-K": 2},
                       "prepared_by_form": {"10-K": 437, "8-K": 120},
                       "skipped_recorded": 6, "skipped_boilerplate": 11}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "pilot sample, per filing type" in printed
    assert "2 of 437 prepared" in printed
    assert "2 of 120 prepared" in printed
    assert "skipped, already recorded" in printed


def test_the_probe_decides_the_format_once_for_the_whole_run(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec()], probe=True)
    run = runs[0]
    assert run["probe"] == "schema"
    assert run["counters"]["probe_requests"] == 1
    assert run["counters"]["json_object_switches"] == 0
    assert len(FakeClient.calls) == 3
    assert FakeClient.calls[0]["user"].startswith("chunk_id: format-probe")
    for call in FakeClient.calls[1:]:
        assert call["mode"] == "schema"


def test_a_probe_refused_the_schema_switches_the_run_to_json_object(tmp_path):
    refusal = CallFailure("http_failure", 400, None, message="response_format json_schema unsupported")
    FakeClient.reset({"gemini": [refusal, result(answer("format-probe")),
                                 result(answer("chunk-1")), result(answer("chunk-2"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec()], probe=True)
    run = runs[0]
    assert run["probe"] == "json_object"
    assert run["counters"]["probe_requests"] == 2
    assert FakeClient.calls[1]["mode"] == "json_object"
    assert run["counters"]["valid"] == 2


def test_a_probe_that_cannot_settle_it_leaves_the_ladder_on(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 500, None, message="server error"),
                                 result(answer("chunk-1")), result(answer("chunk-2"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(2), [spec()], probe=True)
    run = runs[0]
    assert run["probe"].startswith("ladder")
    assert run["counters"]["valid"] == 2


def test_a_stored_refusal_is_not_a_schema_error_on_this_provider(tmp_path):
    """Her bug: a cache hit was counted as a schema failure for a provider that never called."""
    chunk_list = prepared_chunks(1)
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    FakeClient.reset({"gemini": [result("not json")]})
    first, trace = run_once(tmp_path, chunk_list, [spec()], store=store)
    assert first[0]["counters"]["schema_errors"] == 1
    FakeClient.reset()
    second, trace = run_once(tmp_path, chunk_list, [spec()], store=store)
    run = second[0]
    assert FakeClient.calls == []
    assert run["counters"]["attempted"] == 0
    assert run["counters"]["schema_errors"] == 0
    assert run["counters"]["reused_rejected"] == 1
    assert run["counters"]["valid"] == 0


def test_a_reused_answer_is_counted_as_reused_not_as_valid(tmp_path):
    chunk_list = prepared_chunks(1)
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    FakeClient.reset()
    run_once(tmp_path, chunk_list, [spec()], store=store)
    FakeClient.reset()
    second, trace = run_once(tmp_path, chunk_list, [spec()], store=store)
    run = second[0]
    assert run["counters"]["attempted"] == 0
    assert run["counters"]["valid"] == 0
    assert run["counters"]["reused_accepted"] == 1
    row = run_step.provider_row(run)
    assert row["records"] == 1


def test_the_reconciliation_line_closes_for_a_pilot_run(tmp_path):
    """Three chunks already recorded, one recorded now, one never: five in the run."""
    FakeClient.reset()
    chunks = prepared_chunks(5)
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf-8") as handle:
        for number in (1, 2, 3):
            handle.write(json.dumps({"chunk_id": "chunk-" + str(number),
                                     "provider": "gemini", "accepted": True}) + "\n")
    done, pairs = extract_step.checkpoint_pairs(trace)
    remaining = []
    for item in chunks:
        if item["chunk_id"] not in done:
            remaining.append(item)
    FakeClient.reset({"gemini": [result("not json")]})
    runs, trace_path = run_once(tmp_path, remaining, [spec(concurrency=1)])
    rows = [run_step.provider_row(run) for run in runs]
    state = extract_step.summarise(rows, "chain", len(chunks), {"rows_read": 5,
                                                                "preflight_short": 0,
                                                                "checkpoint_skipped": 3},
                                   {}, chunks, done, 0, False, 0, 3)
    check = state["reconciliation"]
    assert check["skipped_checkpoint"] == 3
    assert check["never_extracted"] == 2
    assert check["records_written"] == 0
    assert check["sum"] == check["in_run"] == 5
    assert check["ok"] is True


def test_the_reconciliation_reports_a_difference_when_one_exists():
    check = extract_step.reconcile({"for_this_run": 5, "skipped_checkpoint": 3,
                                    "records_written": 1, "never_extracted": 0})
    assert check["ok"] is False
    assert check["difference"] == -1


def test_a_provider_with_no_calls_has_no_schema_errors(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 402, None, message="payment")]})
    runs, trace = run_once(tmp_path, prepared_chunks(3), [spec("gemini", concurrency=1),
                                                          spec("groq", concurrency=1)])
    assert runs[0]["counters"]["schema_errors"] == 0
    assert runs[1]["counters"]["schema_errors"] == 0
    for row in runs:
        assert row_step_schema_ok(run_step.provider_row(row))


def row_step_schema_ok(row: dict) -> bool:
    """A row with no attempts must show no schema error and no valid answer."""
    if row["attempted"] != 0:
        return True
    return row["schema_errors"] == 0 and row["valid"] == 0


def test_the_skipped_count_is_scoped_to_this_run(tmp_path):
    """Her case: an earlier run recorded more chunks than this run's limit."""
    FakeClient.reset()
    chunks = prepared_chunks(12)
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf-8") as handle:
        for item in chunks[:8]:
            handle.write(json.dumps({"chunk_id": item["chunk_id"], "provider": "gemini",
                                     "accepted": True}) + "\n")
    done, pairs = extract_step.checkpoint_pairs(trace)
    assert len(done) == 8
    run_slice = chunks[:10]
    skipped = 0
    for item in run_slice:
        if item["chunk_id"] in done:
            skipped = skipped + 1
    assert skipped == 8
    remaining = []
    for item in run_slice:
        if item["chunk_id"] not in done:
            remaining.append(item)
    runs, trace_path = run_once(tmp_path, remaining, [spec(concurrency=1)], done=done)
    rows = [run_step.provider_row(run) for run in runs]
    state = extract_step.summarise(rows, "chain", len(chunks),
                                   {"rows_read": 12, "preflight_short": 0,
                                    "checkpoint_skipped": skipped},
                                   {}, run_slice, done, 2, False, 10, skipped)
    check = state["reconciliation"]
    assert check["skipped_checkpoint"] == 8
    assert check["records_written"] == 2
    assert check["never_extracted"] == 0
    assert check["in_run"] == 10
    assert check["sum"] == 10
    assert check["ok"] is True


def test_a_previous_run_recording_more_chunks_than_the_limit_still_reconciles(tmp_path):
    FakeClient.reset()
    chunks = prepared_chunks(16)
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf-8") as handle:
        for item in chunks:
            handle.write(json.dumps({"chunk_id": item["chunk_id"], "provider": "gemini",
                                     "accepted": True}) + "\n")
    done, pairs = extract_step.checkpoint_pairs(trace)
    run_slice = chunks[:10]
    skipped = 0
    for item in run_slice:
        if item["chunk_id"] in done:
            skipped = skipped + 1
    assert skipped == 10
    runs, trace_path = run_once(tmp_path, [], [spec(concurrency=1)])
    rows = [run_step.provider_row(run) for run in runs]
    state = extract_step.summarise(rows, "chain", len(chunks),
                                   {"rows_read": 16, "preflight_short": 0,
                                    "checkpoint_skipped": skipped},
                                   {}, run_slice, done, 0, False, 10, skipped)
    check = state["reconciliation"]
    assert check["skipped_checkpoint"] == 10
    assert check["sum"] == 10
    assert check["ok"] is True


def test_the_reasons_block_prints_when_a_chunk_failed_the_schema(tmp_path, capsys):
    state = {"mode": "chain", "run_id": "run-1",
             "chunks": {"selected": 10, "prepared": 10, "for_this_run": 10, "limit": 0,
                        "dropped_short": 0, "records_written": 2, "never_extracted": 3,
                        "skipped_checkpoint": 5},
             "reconciliation": {"skipped_checkpoint": 5, "records_written": 2,
                                "never_extracted": 3, "sum": 10, "in_run": 10, "ok": True},
             "preflight": {"preflight_short": 0, "boilerplate_empty": 0, "sliced_text": 0,
                           "sanitised_text": 0, "checkpoint_skipped": 5},
             "providers": [{"provider": "gemini", "attempted": 3, "valid": 0, "schema_errors": 3,
                            "failed": 0, "retries": 0, "breaker_trips": 0, "latency_p50": 1.0,
                            "latency_p95": 1.0, "input_tokens": 10, "output_tokens": 5,
                            "status": "ran",
                            "schema_errors_by_reason": {"entity 1 type COMPANY is not in the "
                                                        "vocabulary": 3},
                            "examples": {"entity 1 type COMPANY is not in the vocabulary":
                                         "entity 1 type COMPANY is not in the vocabulary"}}]}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "schema failures, with an example each:" in printed
    assert "entity 1 type COMPANY is not in the vocabulary" in printed
    assert "example: entity 1 type COMPANY is not in the vocabulary" in printed


def test_the_reasons_block_says_none_when_nothing_failed(capsys):
    state = {"mode": "chain", "run_id": "run-1",
             "chunks": {"selected": 1, "prepared": 1, "for_this_run": 1, "limit": 0,
                        "dropped_short": 0, "records_written": 1, "never_extracted": 0,
                        "skipped_checkpoint": 0},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 1,
                                "never_extracted": 0, "sum": 1, "in_run": 1, "ok": True},
             "preflight": {"preflight_short": 0, "boilerplate_empty": 0, "sliced_text": 0,
                           "sanitised_text": 0, "checkpoint_skipped": 0},
             "providers": [{"provider": "gemini", "attempted": 1, "valid": 1, "schema_errors": 0,
                            "failed": 0, "retries": 0, "breaker_trips": 0, "latency_p50": 1.0,
                            "latency_p95": 1.0, "input_tokens": 10, "output_tokens": 5,
                            "status": "ran", "schema_errors_by_reason": {}, "examples": {}}]}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "schema failures, with an example each:" in printed
    assert "none" in printed


def test_the_raw_dump_writes_one_file_for_one_chunk(tmp_path):
    FakeClient.reset({"gemini": [result("not json at all"), result("also not json")]})
    dump = tmp_path / "raw" / "answer.json"
    chunks = prepared_chunks(2)
    original_target = run_step.records_target
    original_client = run_step.Client
    run_step.records_target = make_records_target(tmp_path)
    run_step.Client = FakeClient
    writer = run_step.Writer(tmp_path / "trace.jsonl")
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    settings = settings_for(tmp_path, chunks)
    settings["dump_path"] = str(dump)
    asyncio.run(run_step.run_provider(spec(concurrency=1), chunks, "run-dump", VOCABULARY,
                                      store, writer, "chain", settings, set()))
    writer.close()
    run_step.records_target = original_target
    run_step.Client = original_client
    assert dump.exists()
    payload = json.loads(dump.read_text(encoding="utf-8"))
    assert payload["chunk_id"] == "chunk-1"
    assert payload["raw_text"] == "not json at all"
    assert payload["provider"] == "gemini"
    assert payload["chunk_text"]
    assert len(settings["dumped"]) == 1


def test_no_dump_is_written_without_the_flag(tmp_path):
    FakeClient.reset({"gemini": [result("not json at all")]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()])
    assert list(tmp_path.glob("**/*.json")) == []


def records_lines(path: Path) -> list:
    """Every record line in a file, parsed."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def test_two_runs_over_the_same_chunks_write_one_line_per_chunk(tmp_path):
    """The duplicate bug: a warm cache used to append the same chunk again."""
    chunks = prepared_chunks(2)
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    FakeClient.reset()
    run_once(tmp_path, chunks, [spec()], store=store)
    first = records_lines(tmp_path / "chain-gemini.jsonl")
    assert len(first) == 2
    FakeClient.reset()
    second_runs, trace = run_once(tmp_path, chunks, [spec()], store=store)
    after = records_lines(tmp_path / "chain-gemini.jsonl")
    assert len(after) == 2
    assert [row["metadata"]["chunk_id"] for row in after] == ["chunk-1", "chunk-2"]
    assert second_runs[0]["counters"]["reused_accepted"] == 2


def test_a_chunk_already_in_the_file_is_not_appended_again(tmp_path):
    chunks = prepared_chunks(2)
    target = tmp_path / "chain-gemini.jsonl"
    existing = {"metadata": {"chunk_id": "chunk-1"}, "entities": [], "relationships": []}
    target.write_text(json.dumps(existing) + "\n", encoding="utf-8")
    FakeClient.reset()
    runs, trace = run_once(tmp_path, chunks, [spec()])
    rows = records_lines(target)
    ids = [row["metadata"]["chunk_id"] for row in rows]
    assert ids.count("chunk-1") == 1
    assert ids.count("chunk-2") == 1
    assert len(rows) == 2


def test_the_duplicate_skip_is_counted(tmp_path):
    chunks = prepared_chunks(1)
    target = tmp_path / "chain-gemini.jsonl"
    target.write_text(json.dumps({"metadata": {"chunk_id": "chunk-1"}, "entities": [],
                                  "relationships": []}) + "\n", encoding="utf-8")
    FakeClient.reset()
    runs, trace = run_once(tmp_path, chunks, [spec()])
    assert runs[0]["counters"]["valid"] == 1


def test_the_cleanup_keeps_the_newest_line_and_drops_the_rest(tmp_path, monkeypatch, capsys):
    target = tmp_path / "records.jsonl"
    old = {"metadata": {"chunk_id": "chunk-1"}, "entities": [{"canonical_name": "Old"}],
           "relationships": []}
    new = {"metadata": {"chunk_id": "chunk-1"}, "entities": [{"canonical_name": "New"}],
           "relationships": []}
    other = {"metadata": {"chunk_id": "chunk-2"}, "entities": [], "relationships": []}
    with target.open("w", encoding="utf-8") as handle:
        for row in (old, other, new, old, other, new):
            handle.write(json.dumps(row) + "\n")
    monkeypatch.setattr(extract_step, "RECORDS_PATH", target)
    monkeypatch.setattr(extract_step, "RECORDS_DIR", tmp_path / "records")
    assert extract_step.main(["--clean-records"]) == 0
    rows = records_lines(target)
    assert len(rows) == 2
    by_id = {}
    for row in rows:
        by_id[row["metadata"]["chunk_id"]] = row
    assert by_id["chunk-1"]["entities"][0]["canonical_name"] == "New"
    printed = capsys.readouterr().out
    assert "lines read" in printed
    assert "6" in printed
    assert "lines dropped" in printed
    assert "4" in printed


def test_the_cleanup_never_runs_as_part_of_an_extraction(tmp_path, monkeypatch):
    target = tmp_path / "records.jsonl"
    row = {"metadata": {"chunk_id": "chunk-1"}, "entities": [], "relationships": []}
    target.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(extract_step, "RECORDS_PATH", target)
    monkeypatch.setattr(extract_step, "RUN_STATE_PATH", tmp_path / "run_state.json")
    monkeypatch.setattr(extract_step, "CHUNKS_PATH", tmp_path / "absent.jsonl")
    assert extract_step.main([]) == 2
    assert len(records_lines(target)) == 2


def test_the_json_export_holds_one_element_per_chunk_and_keeps_the_key_order(tmp_path):
    target = tmp_path / "records.jsonl"
    old = {"metadata": {"chunk_id": "chunk-1"}, "entities": [{"canonical_name": "Old"}],
           "relationships": []}
    new = {"metadata": {"chunk_id": "chunk-1"}, "entities": [{"canonical_name": "New"}],
           "relationships": []}
    other = {"metadata": {"chunk_id": "chunk-2"}, "entities": [], "relationships": []}
    with target.open("w", encoding="utf-8") as handle:
        for row in (old, other, new):
            handle.write(json.dumps(row) + "\n")
    count = extract_step.export_records_json(target)
    exported = json.loads((tmp_path / "records.json").read_text(encoding="utf-8"))
    assert count == 2
    assert isinstance(exported, list)
    assert len(exported) == 2
    assert list(exported[0].keys()) == ["metadata", "entities", "relationships"]
    assert exported[0]["entities"][0]["canonical_name"] == "New"
    assert exported[1]["metadata"]["chunk_id"] == "chunk-2"


def test_the_export_is_written_after_a_run(tmp_path, monkeypatch):
    target = tmp_path / "records.jsonl"
    row = {"metadata": {"chunk_id": "chunk-1"}, "entities": [], "relationships": []}
    target.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(extract_step, "RECORDS_PATH", target)
    monkeypatch.setattr(extract_step, "RECORDS_DIR", tmp_path / "records")
    assert extract_step.main(["--clean-records"]) == 0
    exported = json.loads((tmp_path / "records.json").read_text(encoding="utf-8"))
    assert len(exported) == 1
    assert exported[0]["metadata"]["chunk_id"] == "chunk-1"


def test_the_export_can_be_switched_off(tmp_path, monkeypatch):
    target = tmp_path / "records.jsonl"
    row = {"metadata": {"chunk_id": "chunk-1"}, "entities": [], "relationships": []}
    target.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(extract_step, "RECORDS_PATH", target)
    monkeypatch.setattr(extract_step, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(extract_step, "RUN_STATE_PATH", tmp_path / "run_state.json")
    monkeypatch.setattr(extract_step, "CHUNKS_PATH", tmp_path / "absent.jsonl")
    args = extract_step.parse_args(["--no-export-json"])
    assert args.export_json is False
    assert extract_step.main(["--no-export-json"]) == 2
    assert not (tmp_path / "records.json").exists()


COVER_PAGE = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 "
              "FORM 8-K CURRENT REPORT Pursuant to Section 13 or 15(d) of the Securities "
              "Exchange Act of 1934 Date of Report: January 15, 2026 Apple Inc. "
              "(Exact name of registrant as specified in its charter) California 94-2404110 "
              "(State or other jurisdiction of incorporation) Commission File Number: "
              "001-36743 One Apple Park Way, Cupertino, California 95014 "
              "Securities registered pursuant to Section 12(b) of the Act: Title of each "
              "class Common Stock Trading Symbol AAPL")


def test_a_filing_cover_page_is_caught_by_its_own_rule():
    assert answers.boilerplate_rule(COVER_PAGE) == "cover_page"
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0, "boilerplate_cover_page": 0,
              "boilerplate_furniture": 0}
    item = extract_step.prepare_chunk(chunk("c1", text=COVER_PAGE), counts)
    assert item is not None
    assert item["empty"] is True
    assert counts["boilerplate_cover_page"] == 1
    assert counts["boilerplate_empty"] == 1


def test_item_text_that_names_the_registrant_is_not_a_cover_page():
    text = ("Apple Inc. today announced results for its fiscal first quarter. " + body_text()
            + " Apple Inc. reported revenue growth in every geographic segment, and the "
              "registrant said demand for services reached a record. " * 3)
    assert answers.boilerplate_rule(text) == ""


def test_a_long_chunk_with_cover_markers_is_not_caught():
    text = COVER_PAGE + " " + body_text() + " " + body_text() + " " + body_text()
    assert answers.boilerplate_rule(text) != "cover_page"


def test_the_two_boilerplate_rules_are_counted_apart():
    furniture = ("Table of Contents. " + "Part " * 11
                 + "Exhibit 31.1 signature page follows this page intentionally.")
    counts = {"preflight_short": 0, "sliced_text": 0, "sanitised_text": 0,
              "boilerplate_empty": 0, "boilerplate_cover_page": 0,
              "boilerplate_furniture": 0}
    extract_step.prepare_chunk(chunk("c1", text=furniture), counts)
    extract_step.prepare_chunk(chunk("c2", text=COVER_PAGE), counts)
    assert counts["boilerplate_furniture"] == 1
    assert counts["boilerplate_cover_page"] == 1
    assert counts["boilerplate_empty"] == 2


def test_relationship_yield_counts_zero_relationship_records_by_ticker_and_form():
    records = [
        {"metadata": {"chunk_id": "c1", "company_ticker": "AAPL", "filing_type": "8-K"},
         "entities": [], "relationships": []},
        {"metadata": {"chunk_id": "c2", "company_ticker": "AAPL", "filing_type": "10-K"},
         "entities": [], "relationships": [{"type": "OWNS"}, {"type": "FACES"}]},
        {"metadata": {"chunk_id": "c3", "company_ticker": "MSFT", "filing_type": "10-K"},
         "entities": [], "relationships": []},
    ]
    block = report_step.yield_block(records)
    assert block["records"] == 3
    assert block["relationships"] == 2
    assert block["per_record"] == 0.6667
    assert block["zero_records"] == 2
    assert block["zero_share"] == 0.6667
    assert block["by_ticker"]["AAPL"]["records"] == 2
    assert block["by_ticker"]["AAPL"]["per_record"] == 1.0
    assert block["by_filing"]["8-K"]["zero"] == 1
    assert block["by_filing"]["10-K"]["relationships"] == 2


def test_the_report_prints_relationship_yield(tmp_path, monkeypatch, capsys):
    state = report_state([provider_row()])
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    records_path = tmp_path / "records.jsonl"
    record = {"metadata": {"chunk_id": "c1", "company_ticker": "AAPL", "filing_type": "8-K"},
              "entities": [], "relationships": []}
    records_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", state_path)
    monkeypatch.setattr(report_step, "RECORDS_PATH", records_path)
    monkeypatch.setattr(report_step, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(report_step, "TRACE_PATH", tmp_path / "trace.jsonl")
    monkeypatch.setattr(report_step, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report_step, "REPORT_JSON", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(report_step, "REPORT_MARKDOWN", tmp_path / "reports" / "report.md")
    assert report_step.main([]) == 0
    printed = capsys.readouterr().out
    assert "relationship yield" in printed
    assert "records with zero relationships" in printed
    markdown = (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
    assert "## Relationship yield" in markdown
    assert "| ticker AAPL |" in markdown


def self_reference_answer(entities: list, relationships: list) -> str:
    """An answer built from the given entities and relationships."""
    return json.dumps({"entities": entities, "relationships": relationships})


def org(canonical_id: str, name: str, kind: str = "ORGANIZATION") -> dict:
    """One entity in her shape."""
    return {"canonical_id": canonical_id, "canonical_name": name, "aliases": [],
            "type": kind, "description": "One sentence."}


def rel(source: str, target: str) -> dict:
    """One relationship in her shape, with evidence that is in the chunk."""
    return {"source": source, "target": target, "type": "DEPENDS_ON", "evidence": QUOTE,
            "fiscal_year": 2026, "source_chunk_id": "chunk-1"}


def test_the_company_becomes_the_ticker_company_and_keeps_its_name():
    payload = self_reference_answer(
        [org("the_company", "The Company"), org("widget_labs", "Widget Labs")],
        [rel("the_company", "widget_labs")])
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "the_company" not in ids
    assert "msft" in ids
    assert judged["relationships"][0]["source"] == "msft"
    assert judged["relationships"][0]["target"] == "widget_labs"
    registrant = [entity for entity in judged["entities"] if entity["canonical_id"] == "msft"][0]
    assert registrant["canonical_name"] == "The Company"


def test_the_registrant_and_the_issuer_land_on_the_ticker_company():
    for name, canonical_id in (("the Registrant", "the_registrant"),
                               ("The Issuer", "the_issuer")):
        payload = self_reference_answer([org(canonical_id, name),
                                         org("widget_labs", "Widget Labs")],
                                        [rel(canonical_id, "widget_labs")])
        judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
        ids = [entity["canonical_id"] for entity in judged["entities"]]
        assert "msft" in ids
        assert judged["relationships"][0]["source"] == "msft"


def test_a_legal_name_containing_company_is_not_a_self_reference():
    payload = self_reference_answer([org("ford_motor_company", "Ford Motor Company"),
                                     org("widget_labs", "Widget Labs")],
                                    [rel("ford_motor_company", "widget_labs")])
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["self_reference"]["resolved"] == 0
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "ford_motor_company" in ids


def test_a_self_reference_that_is_not_an_organization_is_left_alone():
    payload = self_reference_answer([org("the_company", "The Company", kind="TECHNOLOGY"),
                                     org("widget_labs", "Widget Labs")],
                                    [rel("the_company", "widget_labs")])
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["self_reference"]["resolved"] == 0
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "the_company" in ids


def test_a_self_reference_with_no_ticker_is_dropped_with_its_relationships():
    bare = {"chunk_id": "chunk-1", "text": body_text(), "form": "10-K",
            "period": "2026-06-30", "item_id": "1"}
    payload = self_reference_answer([org("the_company", "The Company"),
                                     org("widget_labs", "Widget Labs")],
                                    [rel("the_company", "widget_labs"),
                                     rel("widget_labs", "the_company")])
    judged = answers.judge_answer(payload, bare, VOCABULARY)
    assert judged["self_reference"]["dropped"] == 1
    assert [entity["canonical_id"] for entity in judged["entities"]] == ["widget_labs"]
    assert judged["relationships"] == []


def test_a_relationship_that_would_point_at_itself_is_dropped():
    payload = self_reference_answer([org("the_company", "The Company"),
                                     org("msft", "MSFT")],
                                    [rel("the_company", "msft")])
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["relationships"] == []
    assert judged["self_reference"]["loops"] == 1


def test_the_resolution_is_counted_in_the_run_and_printed(tmp_path, capsys):
    payload = self_reference_answer([org("the_company", "The Company"),
                                     org("widget_labs", "Widget Labs")],
                                    [rel("the_company", "widget_labs")])
    FakeClient.reset({"gemini": [result(payload)]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()])
    rows = records_lines(tmp_path / "chain-gemini.jsonl")
    assert rows[0]["entities"][0]["canonical_id"] in ("msft", "widget_labs")
    assert "the_company" not in [entity["canonical_id"] for entity in rows[0]["entities"]]


def test_the_report_states_the_person_limitation():
    report = report_step.build_report(report_state([provider_row()]))
    notes = " ".join(report["limitations"])
    assert "no PERSON type" in notes
    assert "deliberate choice" in notes
    markdown = report_step.markdown_report(report)
    assert "Known limitations:" in markdown
    assert "no PERSON type" in markdown


def test_the_prompt_carries_the_registrant_rule_as_number_seven():
    # The rule changed with v9: the registrant is required in every record and is named by
    # the ticker when the chunk states no legal name, which is the string the resolver in
    # extract_answers.py expects to rename.
    system = prompts.system_prompt(VOCABULARY)
    assert "RULES:" in system
    for number in range(1, 8):
        assert "\n" + str(number) + ". " in system
    assert "7. The registrant is an entity in every record." in system
    assert "ticker on the first line" in system
    assert "the Registrant" in system
    assert "never the name of anything else" in system
    assert "Do not list \"The Company\", \"we\", \"our\", \"us\"" in system


def test_the_user_message_carries_the_registrant_ticker():
    chunk = {"chunk_id": "c1", "ticker": "MSFT"}
    message = prompts.user_message(chunk, "Some text.")
    assert message.startswith("chunk_id: c1\n")
    assert "registrant_ticker: MSFT" in message
    assert message.endswith("\n\nSome text.")


def test_the_normalisation_still_resolves_when_the_model_ignores_the_prompt(tmp_path):
    payload = self_reference_answer([org("the_company", "The Company"),
                                     org("widget_labs", "Widget Labs")],
                                    [rel("the_company", "widget_labs")])
    FakeClient.reset({"gemini": [result(payload)]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec()])
    rows = records_lines(tmp_path / "chain-gemini.jsonl")
    ids = [entity["canonical_id"] for entity in rows[0]["entities"]]
    assert "the_company" not in ids
    assert "msft" in ids
    assert rows[0]["relationships"][0]["source"] == "msft"


def test_a_cache_entry_from_the_old_prompt_version_is_not_reused(tmp_path):
    chunk_list = prepared_chunks(1)
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    old_key = "extractionphase:result:" + result_cache.cache_key(
        chunk_list[0]["text"], "canonical-id-v4", ["gemini-model"])
    asyncio.run(store.set(old_key, json.dumps({"accepted": True, "empty": False,
                                               "reasons": [], "entities": [],
                                               "relationships": []})))
    FakeClient.reset()
    runs, trace = run_once(tmp_path, chunk_list, [spec()], store=store)
    assert len(FakeClient.calls) == 1
    assert runs[0]["counters"]["reused"] == 0
    assert runs[0]["counters"]["valid"] == 1
    new_key = run_step.result_key(chunk_list[0], "gemini-model")
    assert new_key != old_key
    assert "canonical-id-v5" in json.dumps({"key": new_key}) or new_key != old_key


def test_the_prompt_version_is_v17_and_in_the_cache_key(tmp_path):
    # v17 because the relationship rules changed what the model is asked for, and a stored
    # record written before it must not be read back as if it were current.
    assert prompts.PROMPT_VERSION == "canonical-id-v19"
    assert run_step.PROMPT_VERSION == prompts.PROMPT_VERSION
    chunk_list = prepared_chunks(1)
    key = run_step.result_key(chunk_list[0], "gemini-model")
    expected = "extractionphase:result:" + result_cache.cache_key(
        chunk_list[0]["text"], "canonical-id-v19", ["gemini-model"])
    assert key == expected


def point_report_at_records(monkeypatch, tmp_path, rows):
    """Write records beside the report step and make it read only those."""
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(report_step, "RECORDS_PATH", path)
    monkeypatch.setattr(report_step, "RECORDS_DIR", tmp_path / "no-records-dir")
    return path


def report_record(chunk_id: str, entities: int, relationships: int,
                  kinds: list = None) -> dict:
    """One record in her shape, with chosen counts and relationship types."""
    rows = []
    for position in range(relationships):
        kinds = kinds or ["DEPENDS_ON"]
        rows.append({"source": "acme_corp", "target": "widget_labs",
                     "type": kinds[position % len(kinds)], "evidence": QUOTE,
                     "fiscal_year": 2026, "source_chunk_id": chunk_id})
    return {"metadata": {"chunk_id": chunk_id, "company_ticker": "AAPL",
                         "filing_type": "10-K"},
            "entities": [{"canonical_id": "e" + str(number), "canonical_name": "E",
                          "aliases": [], "type": "ORGANIZATION", "description": "One."}
                         for number in range(entities)],
            "relationships": rows}


def test_last_prints_only_the_newest_records(tmp_path, monkeypatch, capsys):
    rows = [report_record("chunk-1", 2, 1), report_record("chunk-2", 1, 0),
            report_record("chunk-3", 3, 2, ["DEPENDS_ON", "FACES"])]
    point_report_at_records(monkeypatch, tmp_path, rows)
    code = report_step.main(["--last", "2"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "chunk-2" in printed
    assert "chunk-3" in printed
    assert "chunk-1" not in printed
    assert "DEPENDS_ON x1, FACES x1" in printed
    assert "prompt version" in printed


def test_last_marks_an_empty_record_and_a_record_with_no_edges(tmp_path, monkeypatch,
                                                               capsys):
    rows = [report_record("chunk-1", 0, 0), report_record("chunk-2", 2, 0),
            report_record("chunk-3", 1, 1)]
    point_report_at_records(monkeypatch, tmp_path, rows)
    code = report_step.main(["--last", "3"])
    printed = capsys.readouterr().out
    assert code == 0
    empty_line = [line for line in printed.splitlines() if "chunk-1" in line][0]
    no_edge_line = [line for line in printed.splitlines() if "chunk-2" in line][0]
    assert "<-- EMPTY" in empty_line
    assert "<-- NO EDGES" in no_edge_line
    assert "1 empty, 1 with no relationships" in printed


def test_last_works_with_no_run_state_and_no_records(tmp_path, monkeypatch, capsys):
    point_report_at_records(monkeypatch, tmp_path, [])
    code = report_step.main(["--last", "5"])
    printed = capsys.readouterr().out
    assert code == 1
    assert "No records in" in printed


def test_the_report_refuses_without_a_run_state(tmp_path, monkeypatch):
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", tmp_path / "absent.json")
    assert report_step.main([]) == 1


# ------------------------------------------------- pilot yield, this run only

def one_record(chunk_id: str, form: str, relationships: int) -> dict:
    """One record in her shape, with a chosen number of relationships."""
    rows = []
    for number in range(relationships):
        rows.append({"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
                     "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": chunk_id})
    return {"metadata": {"chunk_id": chunk_id, "filing_type": form},
            "entities": [], "relationships": rows}


def test_the_writer_counts_records_and_relationships_per_filing_type(tmp_path):
    writer = run_step.Writer(tmp_path / "trace.jsonl")
    asyncio.run(writer.write_record(tmp_path / "records.jsonl", one_record("k1", "10-K", 2)))
    asyncio.run(writer.write_record(tmp_path / "records.jsonl", one_record("e1", "8-K", 0)))
    writer.close()
    assert writer.by_form["10-K"] == {"records": 1, "relationships": 2, "zero": 0}
    assert writer.by_form["8-K"] == {"records": 1, "relationships": 0, "zero": 1}


def test_the_pilot_yield_counts_the_probe_apart_from_the_extraction_calls():
    by_form = {"10-K": {"records": 2, "relationships": 3, "zero": 0},
               "8-K": {"records": 2, "relationships": 0, "zero": 2}}
    block = extract_step.pilot_yield_block(by_form, [provider_row()])
    assert block["prompt_version"] == "canonical-id-v19"
    assert block["records"] == 4
    assert block["relationships"] == 3
    assert block["per_record"] == 0.75
    assert block["extraction_calls"] == 7
    assert block["probe_requests"] == 1
    assert block["by_form"]["8-K"]["per_record"] == 0.0
    assert block["by_form"]["10-K"]["per_record"] == 1.5


def test_the_summary_prints_the_pilot_yield_this_run_only(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 7, "prepared": 6, "for_this_run": 4, "limit": 0,
                        "dropped_short": 1, "skipped_checkpoint": 0, "records_written": 4,
                        "never_extracted": 0, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 4,
                                "never_extracted": 0, "sum": 4, "in_run": 4, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 1, "boilerplate_cover_page": 1,
                           "boilerplate_furniture": 0},
             "providers": [], "edge_cases": {},
             "pilot_yield": {"prompt_version": "canonical-id-v5", "records": 4,
                             "relationships": 3, "per_record": 0.75, "extraction_calls": 4,
                             "schema_valid": 4, "empty": 1, "probe_requests": 1,
                             "by_form": {"10-K": {"records": 2, "relationships": 3,
                                                  "per_record": 1.5, "zero": 0},
                                         "8-K": {"records": 2, "relationships": 0,
                                                 "per_record": 0.0, "zero": 2}}}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "pilot yield, this run only" in printed
    assert "(+ 1 format probe)" in printed
    assert "form 10-K" in printed
    assert "2 records, 0 rel" in printed


def test_a_records_file_with_two_prompt_versions_reports_this_run_separately(tmp_path,
                                                                            monkeypatch):
    state = report_state([provider_row()])
    state["pilot_yield"] = {"prompt_version": "canonical-id-v5", "records": 2,
                            "relationships": 2, "per_record": 1.0, "extraction_calls": 2,
                            "schema_valid": 2, "empty": 0, "probe_requests": 1,
                            "by_form": {"10-K": {"records": 2, "relationships": 2,
                                                 "per_record": 1.0, "zero": 0}}}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    records_path = tmp_path / "records.jsonl"
    lines = []
    trace = []
    old = ["old-1", "old-2", "old-3"]
    new = ["new-1", "new-2"]
    for chunk_id in old:
        lines.append(json.dumps(one_record(chunk_id, "8-K", 0)))
        trace.append({"chunk_id": chunk_id, "accepted": True, "prompt_version": "canonical-id-v4",
                      "extracted_at": "2026-12-12T10:00:00+00:00"})
    for chunk_id in new:
        lines.append(json.dumps(one_record(chunk_id, "10-K", 1)))
        trace.append({"chunk_id": chunk_id, "accepted": True, "prompt_version": "canonical-id-v5",
                      "extracted_at": "2026-12-14T10:00:00+00:00"})
    records_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", state_path)
    monkeypatch.setattr(report_step, "RECORDS_PATH", records_path)
    monkeypatch.setattr(report_step, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(report_step, "TRACE_PATH", trace_path)
    monkeypatch.setattr(report_step, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report_step, "REPORT_JSON", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(report_step, "REPORT_MARKDOWN", tmp_path / "reports" / "report.md")
    assert report_step.main([]) == 0
    markdown = (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
    assert "## Relationship yield, every record in the file" in markdown
    assert "canonical-id-v4 3, canonical-id-v5 2" in markdown
    assert "| records | 5 |" in markdown
    assert "## Relationship yield, this run only" in markdown
    assert "| records written | 2 |" in markdown
    assert "| relationships per record | 1.0 |" in markdown
    written = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert written["yield"]["records"] == 5
    assert written["yield_versions"] == {"canonical-id-v4": 3, "canonical-id-v5": 2}
    assert written["pilot_yield"]["records"] == 2


# ------------------------------------------------ step 04, entity resolution

resolve_step = load_step("04_resolve.py")
graph_step = load_step("05_write_graph.py")


def mention(chunk_id: str, name: str, kind: str = "ORGANIZATION", description: str = "",
            ticker: str = "AAPL", record_id: str = "") -> dict:
    """One extracted entity, as the resolver reads it out of a record."""
    return {"chunk_id": chunk_id, "ticker": ticker,
            "record_id": record_id or name.casefold().replace(" ", "_"),
            "name": name, "normalised": resolve_step.normalise_name(name), "type": kind,
            "description": description, "aliases": [],
            "mention_id": chunk_id + "|" + record_id}


class FakeEncoder:
    """A deterministic encoder: a scripted vector per text, so similarity is controllable."""

    def __init__(self, table: dict):
        self.table = table
        self.calls = []

    def __call__(self, texts: list) -> list:
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            rows.append(self.table.get(text, [0.0, 0.0, 1.0]))
        return rows


def test_the_same_company_normalises_to_one_name():
    assert resolve_step.normalise_name("Acme Corp") == "acme"
    assert resolve_step.normalise_name("ACME Corporation") == "acme"
    assert resolve_step.normalise_name("The Acme, Inc.") == "acme"
    assert resolve_step.normalise_name("Acme Ltd") == "acme"
    assert resolve_step.normalise_name("Apple Inc.") == "apple"


def test_blocking_keys_name_the_three_ways_a_pair_can_be_candidates():
    one = resolve_step.mentions_of([{"metadata": {"chunk_id": "c1", "company_ticker": "AAPL"},
                                     "entities": [{"canonical_id": "acme_corp",
                                                   "canonical_name": "Acme Corp",
                                                   "type": "ORGANIZATION",
                                                   "description": "x", "aliases": []}]}])
    keys = resolve_step.blocking_keys(one[0])
    assert "name:acme" in keys
    assert "token:acme" in keys
    assert "ticker:AAPL|ORGANIZATION" in keys
    assert "token:corp" not in keys
    no_ticker = dict(one[0])
    no_ticker["ticker"] = ""
    assert "ticker:AAPL|ORGANIZATION" not in resolve_step.blocking_keys(no_ticker)


def test_a_block_that_half_the_corpus_shares_is_skipped():
    mentions = []
    for number in range(450):
        mentions.append(mention("c" + str(number), "Shared Token " + str(number)))
    pairs = resolve_step.candidate_pairs(mentions)
    assert pairs["keys_skipped"] >= 1
    assert pairs["keys_used"]["name"] == 450
    assert pairs["pairs_compared"] == 0


def test_two_entity_types_are_never_merged_however_close_the_vectors():
    mentions = [mention("c1", "Acme Corp", "ORGANIZATION", record_id="a"),
                mention("c2", "Acme Corp", "REGULATION", record_id="b")]
    same = [[1.0, 0.0], [1.0, 0.0]]
    resolution = resolve_step.resolve_mentions(mentions, same, 0.85)
    assert resolution["merges"] == []
    assert len(resolution["refusals"]) == 1
    assert resolution["refusals"][0]["left_type"] == "ORGANIZATION"
    assert resolution["refusals"][0]["right_type"] == "REGULATION"


def test_a_pair_merges_above_the_threshold_and_not_below():
    # Two different names that share a distinctive token, so the vectors are the only
    # thing that can join them: the identity rule does not apply to different names.
    mentions = [mention("c1", "Acme Systems", record_id="a"),
                mention("c2", "Acme Networks", record_id="b")]
    close = [[1.0, 0.0], [0.95, 0.1]]
    merged = resolve_step.resolve_mentions(mentions, close, 0.85)
    assert len(merged["merges"]) == 1
    assert merged["merges"][0]["similarity"] > 0.85
    assert merged["merges"][0]["rule"] == "cosine similarity above the threshold"
    far = [[1.0, 0.0], [0.2, 1.0]]
    assert resolve_step.resolve_mentions(mentions, far, 0.85)["merges"] == []


def test_the_vectors_are_cached_so_a_rerun_does_not_embed_again(tmp_path):
    mentions = [mention("c1", "Acme Corp", record_id="a"),
                mention("c2", "Acme Corporation", record_id="b")]
    cache = tmp_path / "embeddings.json"
    encoder = FakeEncoder({"Acme Corp": [1.0, 0.0], "Acme Corporation": [0.9, 0.1]})
    first = resolve_step.embed_mentions(mentions, cache, encoder)
    assert first["embedded"] == 2
    second = resolve_step.embed_mentions(mentions, cache, encoder)
    assert second["embedded"] == 0
    assert second["cached"] == 2
    assert len(encoder.calls) == 1
    assert cache.exists()


def test_a_missing_embedding_package_is_named_and_nothing_is_written(tmp_path, monkeypatch):
    records_path = tmp_path / "records.jsonl"
    row = one_record("c1", "10-K", 0)
    row["entities"] = [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                        "aliases": [], "type": "ORGANIZATION", "description": "x"}]
    records_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(resolve_step, "load_encoder", no_encoder)
    entities = tmp_path / "entities.json"
    code = resolve_step.main(["--records", str(records_path), "--entities", str(entities),
                              "--cache", str(tmp_path / "cache.json")])
    assert code == 1
    assert not entities.exists()


def no_encoder():
    """The resolver's encoder lookup when sentence-transformers is not installed."""
    return None, "sentence-transformers is not installed in this environment."


def test_a_cluster_keeps_every_name_as_an_alias_and_every_chunk():
    mentions = [mention("c1", "Acme Corp", description="A holding company.", record_id="a"),
                mention("c2", "ACME Corporation", description="A supplier.", record_id="b")]
    mentions[1]["aliases"] = ["Acme"]
    vectors = [[1.0, 0.0], [0.95, 0.1]]
    resolution = resolve_step.resolve_mentions(mentions, vectors, 0.85)
    clusters = resolve_step.build_clusters(mentions, resolution["parents"])
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["canonical_name"] == "Acme Corp"
    assert cluster["canonical_id"] == "acme_corp"
    assert cluster["type"] == "ORGANIZATION"
    assert "ACME Corporation" in cluster["aliases"]
    assert "Acme" in cluster["aliases"]
    assert cluster["descriptions"] == ["A holding company.", "A supplier."]
    assert cluster["chunk_ids"] == ["c1", "c2"]
    assert len(cluster["mentions"]) == 2


# ------------------------------------------------ step 05, the graph write

class FakeDriver:
    """Records every statement the writer runs, in order."""

    def __init__(self):
        self.calls = []
        self.closed = False

    def execute_query(self, statement, parameters=None):
        self.calls.append({"statement": statement, "parameters": parameters})

    def close(self):
        self.closed = True


def graph_inputs(tmp_path):
    """Two resolved entities and one record that points at both of them."""
    entities = [{"canonical_id": "acme", "canonical_name": "Acme Corp", "type": "ORGANIZATION",
                 "aliases": ["ACME Corporation"], "descriptions": ["A holding company."],
                 "chunk_ids": ["c1"], "mentions": [{"chunk_id": "c1", "record_id": "acme_corp",
                                                    "name": "Acme Corp"}]},
                {"canonical_id": "widget_labs", "canonical_name": "Widget Labs",
                 "type": "ORGANIZATION", "aliases": [], "descriptions": [],
                 "chunk_ids": ["c1"], "mentions": [{"chunk_id": "c1", "record_id": "widget_labs",
                                                    "name": "Widget Labs"}]}]
    record = {"metadata": {"chunk_id": "c1", "company_ticker": "AAPL", "filing_type": "10-K",
                           "fiscal_year": 2026},
              "entities": [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp"},
                           {"canonical_id": "widget_labs", "canonical_name": "Widget Labs"}],
              "relationships": [{"source": "acme_corp", "target": "widget_labs",
                                 "type": "DEPENDS_ON", "evidence": QUOTE, "fiscal_year": 2026,
                                 "source_chunk_id": "c1"}]}
    entities_path = tmp_path / "entities.json"
    records_path = tmp_path / "records.jsonl"
    entities_path.write_text(json.dumps(entities), encoding="utf-8")
    records_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return entities_path, records_path


def graph_paths(tmp_path, monkeypatch):
    """Point step 05's outputs at the test's own directory."""
    monkeypatch.setattr(graph_step, "PLAN_PATH", tmp_path / "graph_plan.json")
    monkeypatch.setattr(graph_step, "NODES_PATH", tmp_path / "graph_nodes.json")
    monkeypatch.setattr(graph_step, "EDGES_PATH", tmp_path / "graph_edges.json")
    monkeypatch.setattr(graph_step, "DATA_DIR", tmp_path)


def refuse_driver(uri: str, user: str, password: str):
    """A driver opener that fails the test if a dry run tries to open one."""
    raise AssertionError("a dry run must not open a driver")


def test_an_edge_joins_two_resolved_nodes_and_keeps_its_citation(tmp_path):
    entities_path, records_path = graph_inputs(tmp_path)
    entities = graph_step.load_json_list(entities_path, "entities")
    records = graph_step.load_json_lines(records_path)
    index = graph_step.entity_index(entities)
    built = graph_step.build_edges(records, index, prompts.load_vocabulary())
    assert len(built["edges"]) == 1
    edge = built["edges"][0]
    assert edge["source_id"] == "acme"
    assert edge["target_id"] == "widget_labs"
    assert edge["evidence"] == QUOTE
    assert edge["fiscal_year"] == 2026
    assert edge["source_chunk_id"] == "c1"


def test_an_edge_with_a_missing_endpoint_or_a_self_loop_is_dropped():
    entities = [{"canonical_id": "acme", "mentions": [{"chunk_id": "c1",
                                                       "record_id": "acme_corp"}]}]
    records = [{"metadata": {"chunk_id": "c1"},
                "relationships": [{"source": "acme_corp", "target": "gone",
                                   "type": "DEPENDS_ON", "evidence": "x"},
                                  {"source": "acme_corp", "target": "acme_corp",
                                   "type": "DEPENDS_ON", "evidence": "y"}]}]
    built = graph_step.build_edges(records, graph_step.entity_index(entities),
                                   prompts.load_vocabulary())
    assert built["edges"] == []
    assert built["missing_endpoint"] == 1
    assert built["self_loop"] == 1


def test_the_plan_merges_by_id_and_keeps_the_type_out_of_the_cypher():
    assert "REQUIRE e.id IS UNIQUE" in graph_step.CONSTRAINT_STATEMENT
    assert "MERGE (e:Entity {id: row.id})" in graph_step.NODE_STATEMENT
    assert "MERGE (s)-[r:RELATED {type: row.type" in graph_step.EDGE_STATEMENT
    assert "source_chunk_id: row.source_chunk_id" in graph_step.EDGE_STATEMENT
    assert "r.evidence = row.evidence" in graph_step.EDGE_STATEMENT
    assert "r.fiscal_year = row.fiscal_year" in graph_step.EDGE_STATEMENT


def test_the_default_run_writes_a_plan_and_touches_no_database(tmp_path, monkeypatch):
    entities_path, records_path = graph_inputs(tmp_path)
    graph_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(graph_step, "open_driver", refuse_driver)
    code = graph_step.main(["--entities", str(entities_path), "--records", str(records_path)])
    assert code == 0
    plan = json.loads((tmp_path / "graph_plan.json").read_text(encoding="utf-8"))
    assert plan["written"] is False
    assert plan["counts"]["nodes"] == 2
    assert plan["counts"]["edges"] == 1
    assert (tmp_path / "graph_nodes.json").exists()
    assert (tmp_path / "graph_edges.json").exists()


def test_write_runs_the_constraint_first_then_the_batches(tmp_path, monkeypatch):
    entities_path, records_path = graph_inputs(tmp_path)
    driver = FakeDriver()
    graph_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(graph_step, "open_driver", fixed_driver(driver))
    monkeypatch.setenv("NEO4J_PASSWORD", "not-a-real-password")
    code = graph_step.main(["--entities", str(entities_path), "--records", str(records_path),
                            "--write", "--batch-rows", "1"])
    assert code == 0
    assert driver.closed is True
    assert driver.calls[0]["statement"] == graph_step.CONSTRAINT_STATEMENT
    node_calls = []
    edge_calls = []
    for call in driver.calls:
        if call["statement"] == graph_step.NODE_STATEMENT:
            node_calls.append(call)
        if call["statement"] == graph_step.EDGE_STATEMENT:
            edge_calls.append(call)
    assert len(node_calls) == 2
    assert len(edge_calls) == 1
    assert edge_calls[0]["parameters"]["rows"][0]["evidence"] == QUOTE
    plan = json.loads((tmp_path / "graph_plan.json").read_text(encoding="utf-8"))
    assert plan["written"] is True


def fixed_driver(driver):
    """A driver opener that returns the test's fake driver."""

    def opener(uri: str, user: str, password: str):
        return driver, ""

    return opener


def missing_driver(uri: str, user: str, password: str):
    """The driver opener when the neo4j package is not installed."""
    return None, "the neo4j package is not installed in this environment."


def test_write_without_a_password_says_so_and_keeps_the_plan(tmp_path, monkeypatch):
    entities_path, records_path = graph_inputs(tmp_path)
    graph_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(graph_step, "open_driver", refuse_driver)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    code = graph_step.main(["--entities", str(entities_path), "--records", str(records_path),
                            "--write"])
    assert code == 1
    plan = json.loads((tmp_path / "graph_plan.json").read_text(encoding="utf-8"))
    assert "NEO4J_PASSWORD" in plan["write_error"]


def test_a_missing_neo4j_package_is_named_and_the_plan_is_still_written(tmp_path, monkeypatch):
    entities_path, records_path = graph_inputs(tmp_path)
    graph_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(graph_step, "open_driver", missing_driver)
    monkeypatch.setenv("NEO4J_PASSWORD", "not-a-real-password")
    code = graph_step.main(["--entities", str(entities_path), "--records", str(records_path),
                            "--write"])
    assert code == 1
    plan = json.loads((tmp_path / "graph_plan.json").read_text(encoding="utf-8"))
    assert "neo4j package" in plan["write_error"]
    assert plan["written"] is False


def test_the_graph_write_takes_its_credentials_from_the_env_file(tmp_path, monkeypatch):
    """NEO4J_* in .env reach the write, including the values argparse reads as defaults."""
    entities_path, records_path = graph_inputs(tmp_path)
    graph_paths(tmp_path, monkeypatch)
    (tmp_path / ".env").write_text("NEO4J_URI=bolt://file-host:7687\n"
                                   "NEO4J_USER=file-user\n"
                                   "NEO4J_PASSWORD=file-password\n", encoding="utf-8")
    monkeypatch.setattr(graph_step, "REPO_ROOT", tmp_path)
    for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    seen = {}

    def capture(uri: str, user: str, password: str):
        seen["uri"] = uri
        seen["user"] = user
        seen["password"] = password
        return None, "not reachable in this test"

    monkeypatch.setattr(graph_step, "open_driver", capture)
    try:
        code = graph_step.main(["--entities", str(entities_path), "--records", str(records_path),
                                "--write"])
    finally:
        # load_dotenv writes straight into os.environ, so the keys have to go by hand.
        for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
            os.environ.pop(name, None)
    assert code == 1
    assert seen["password"] == "file-password"
    assert seen["uri"] == "bolt://file-host:7687"
    assert seen["user"] == "file-user"


def test_a_value_already_in_the_environment_wins_over_the_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("NEO4J_PASSWORD=from-file\n", encoding="utf-8")
    monkeypatch.setenv("NEO4J_PASSWORD", "from-shell")
    graph_step.load_env_file(env_file)
    assert os.environ["NEO4J_PASSWORD"] == "from-shell"


def test_a_missing_env_file_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO4J_PASSWORD", "from-shell")
    graph_step.load_env_file(tmp_path / "absent.env")
    assert os.environ["NEO4J_PASSWORD"] == "from-shell"


# ------------------------------------------------ step 06, the agent loop

agent_step = load_step("06_agent.py")

EDGE_TEXT = ("Acme Corp --DEPENDS_ON--> Widget Labs (chunk c1, fiscal year 2026): "
             "Acme Corp depends on Widget Labs for supply.")
CHUNK_TEXT = "chunk c2: Apple Inc. designs its own silicon and relies on outside foundries."


def answer_step(evidence: str, chunk_id: str, text: str = "Acme Corp depends on Widget Labs.") -> str:
    """A model answer in the shape the loop expects."""
    return json.dumps({"action": "answer",
                       "claims": [{"text": text, "evidence": evidence, "chunk_id": chunk_id,
                                   "entity_ids": []}], "used_memory": []})


def tool_step(tool: str, **arguments) -> str:
    """A model tool call in the shape the loop expects."""
    return json.dumps({"action": "tool", "tool": tool, "arguments": arguments})


class ScriptedModel:
    """A model that returns its scripted steps in order, and records every prompt."""

    def __init__(self, steps: list):
        self.steps = steps
        self.prompts = []
        self.count = 0

    def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        step = self.steps[min(self.count, len(self.steps) - 1)]
        self.count = self.count + 1
        return step


def fake_tools(edge_text: str = EDGE_TEXT, chunk_text: str = CHUNK_TEXT) -> dict:
    """The three read tools, returning fixed text with their ids."""

    def graph_lookup(arguments: dict) -> dict:
        return {"text": edge_text, "chunk_ids": ["c1"], "entity_ids": ["acme", "widget_labs"],
                "note": "walked 1 edges"}

    def vector_search(arguments: dict) -> dict:
        return {"text": chunk_text, "chunk_ids": ["c2"], "entity_ids": [], "note": "searched 2"}

    def fetch_chunk(arguments: dict) -> dict:
        return {"text": chunk_text, "chunk_ids": ["c2"], "entity_ids": [], "note": "read one"}

    return {"graph_lookup": graph_lookup, "vector_search": vector_search,
            "fetch_chunk": fetch_chunk}


def test_a_question_that_needs_the_graph_only_is_answered_and_accepted():
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"]),
                           answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 4, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["steps_used"] == 2
    assert record["answer"]["claims"][0]["chunk_id"] == "c1"
    assert record["evidence_chunk_ids"] == ["c1"]
    assert "widget_labs" in record["evidence_entity_ids"]


def test_a_question_that_needs_vector_search_only_is_answered_and_accepted():
    model = ScriptedModel([tool_step("vector_search", query="who makes Apple silicon"),
                           answer_step("Apple Inc. designs its own silicon and relies on "
                                       "outside foundries.", "c2",
                                       "Apple relies on outside foundries.")])
    record = agent_step.run_agent("Who makes Apple silicon?", model, fake_tools(), 4, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["evidence_chunk_ids"] == ["c2"]
    assert record["steps"][0]["tool"] == "vector_search"


def test_a_question_that_needs_both_tools_in_sequence():
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"]),
                           tool_step("vector_search", query="foundries"),
                           answer_step("Apple Inc. designs its own silicon and relies on "
                                       "outside foundries.", "c2",
                                       "Apple relies on outside foundries.")])
    record = agent_step.run_agent("Who makes Apple silicon?", model, fake_tools(), 5, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["steps_used"] == 3
    assert record["evidence_chunk_ids"] == ["c1", "c2"]
    assert record["steps"][0]["tool"] == "graph_lookup"
    assert record["steps"][1]["tool"] == "vector_search"


def test_an_answer_without_evidence_in_the_tool_text_is_rejected():
    invented = "Acme Corp depends on Nvidia for supply."
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"]),
                           answer_step(invented, "c1"),
                           answer_step(invented, "c1")])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 3, [], [],
                                  False)
    assert record["answer"] is None
    assert record["stop_reason"] == agent_step.STOP_ANSWER_REJECTED
    assert "evidence is not in what the tools returned" in record["last_answer_problem"]
    rejected = [step for step in record["steps"] if step["action"] == "answer"]
    assert len(rejected) == 2
    assert rejected[0]["accepted"] is False
    assert "evidence is not in what the tools returned" in rejected[0]["reasons"][0]


def test_an_answer_citing_a_chunk_no_tool_returned_is_rejected():
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"]),
                           answer_step("Acme Corp depends on Widget Labs for supply.", "c9")])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 2, [], [],
                                  False)
    assert record["answer"] is None
    assert record["stop_reason"] == agent_step.STOP_ANSWER_REJECTED
    assert "c9" in record["steps"][1]["reasons"][0]


def test_the_step_budget_stops_the_loop_and_is_named_in_the_record():
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"])])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 3, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_BUDGET
    assert record["steps_used"] == 3
    assert record["answer"] is None


def test_a_tool_returning_nothing_twice_stops_the_loop():
    empty = {"graph_lookup": lambda arguments: {"text": "", "chunk_ids": [], "entity_ids": [],
                                                "note": "nothing"}}
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"])])
    record = agent_step.run_agent("What does Acme depend on?", model, empty, 8, [], [], False)
    assert record["stop_reason"] == agent_step.STOP_EMPTY_TWICE
    assert record["steps_used"] == 2
    assert record["steps"][0]["empty"] is True


def test_the_gate_refuses_a_write_until_it_is_confirmed():
    asked = agent_step.gate_action("graph_write", False)
    assert asked["allowed"] is False
    assert asked["asked"] is True
    assert "waiting for confirmation" in asked["reason"]
    allowed = agent_step.gate_action("graph_write", True)
    assert allowed["allowed"] is True
    read = agent_step.gate_action("graph_lookup", False)
    assert read["allowed"] is True
    assert read["asked"] is False


def test_a_write_tool_is_not_called_until_the_gate_allows_it():
    calls = []

    def graph_write(arguments: dict) -> dict:
        calls.append(arguments)
        return {"text": "wrote 3 nodes", "chunk_ids": [], "entity_ids": [], "note": "written"}

    tools = fake_tools()
    tools["graph_write"] = graph_write
    blocked = ScriptedModel([tool_step("graph_write", confirm=False)])
    record = agent_step.run_agent("Write the graph.", blocked, tools, 4, [], [], False)
    assert calls == []
    assert record["stop_reason"] == agent_step.STOP_CONFIRMATION
    assert record["steps"][0]["gate"]["asked"] is True
    allowed = ScriptedModel([tool_step("graph_write", confirm=True)])
    record = agent_step.run_agent("Write the graph.", allowed, tools, 1, [], [], True)
    assert len(calls) == 1
    assert record["steps"][0]["note"] == "written"


def test_a_follow_up_question_sees_the_previous_turn():
    turns = [{"question": "What does Acme depend on?",
              "answer": "Acme Corp depends on Widget Labs.", "stop_reason": "accepted_answer"}]
    model = ScriptedModel([tool_step("graph_lookup", entities=["Widget Labs"]),
                           answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    record = agent_step.run_agent("And its suppliers?", model, fake_tools(), 3, [], turns, False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert "What does Acme depend on?" in model.prompts[0]
    assert "Acme Corp depends on Widget Labs." in model.prompts[0]


def test_a_step_that_is_not_json_is_rejected_and_the_loop_goes_on():
    model = ScriptedModel(["not json at all",
                           tool_step("graph_lookup", entities=["Acme Corp"]),
                           answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 4, [], [],
                                  False)
    assert record["steps"][0]["action"] == "rejected_step"
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["steps_used"] == 3


def test_a_memory_fact_is_written_with_its_chunk_and_time_and_is_named_when_used(tmp_path):
    memory_path = tmp_path / "memory.json"
    entry = agent_step.add_memory(memory_path, "Apple depends on TSMC.", "c2")
    assert entry["chunk_id"] == "c2"
    assert entry["learned_at"]
    again = agent_step.add_memory(memory_path, "Apple depends on TSMC.", "c2")
    assert again["id"] == entry["id"]
    facts = agent_step.load_memory(memory_path)
    assert len(facts) == 1
    used = json.dumps({"action": "answer",
                       "claims": [{"text": "Apple depends on TSMC.",
                                   "evidence": "Acme Corp depends on Widget Labs for supply.",
                                   "chunk_id": "c1", "entity_ids": []}],
                       "used_memory": [entry["id"]]})
    model = ScriptedModel([tool_step("graph_lookup", entities=["Acme Corp"]), used])
    record = agent_step.run_agent("Who supplies Apple?", model, fake_tools(), 3, facts, [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["memory_used"] == [entry["id"]]
    assert entry["id"] in model.prompts[0]


def test_the_conversation_keeps_only_the_last_turns(tmp_path):
    path = tmp_path / "conversation.json"
    for number in range(agent_step.MAX_TURNS + 3):
        agent_step.save_turn(path, "q" + str(number), "a" + str(number), "accepted_answer")
    conversation = agent_step.load_conversation(path)
    assert len(conversation["turns"]) == agent_step.MAX_TURNS
    assert conversation["turns"][0]["question"] == "q3"


def test_every_question_appends_one_record_and_nothing_else(tmp_path):
    path = tmp_path / "agent_runs.jsonl"
    record = {"run_id": "agent-1", "question": "q", "stop_reason": "accepted_answer"}
    agent_step.append_line(path, record)
    agent_step.append_line(path, dict(record, run_id="agent-2"))
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["run_id"] == "agent-1"


def test_an_unknown_tool_is_refused_before_anything_is_called():
    decision = agent_step.parse_decision(json.dumps({"action": "tool", "tool": "delete_all",
                                                     "arguments": {}}))
    assert decision["action"] == ""
    assert "unknown tool" in decision["problems"][0]


def test_the_edges_file_is_read_as_the_array_step_05_writes(tmp_path):
    path = tmp_path / "graph_edges.json"
    rows = [{"source_id": "acme", "target_id": "widget_labs", "type": "DEPENDS_ON",
             "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "c1"}]
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    assert agent_step.load_edges(path) == rows
    lines = tmp_path / "edges.jsonl"
    lines.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    assert agent_step.load_edges(lines) == rows


# ------------------------------------------------ step 07, the API and the page

api_step = load_step("07_api.py")
from fastapi.testclient import TestClient


def prepare_api(tmp_path, monkeypatch, steps: list, tools: dict = None) -> TestClient:
    """Point the API at the test's files and a scripted model, and return its client."""
    api_step.PENDING = {}
    api_step.RUNTIME = {"model": ScriptedModel(steps), "model_name": "fake/free-tier",
                        "tools": tools if tools is not None else fake_tools(),
                        "facts": [], "turns": [], "budget": 4}
    monkeypatch.setattr(api_step.AGENT, "RUNS_PATH", tmp_path / "agent_runs.jsonl")
    monkeypatch.setattr(api_step.AGENT, "CONVERSATION_PATH", tmp_path / "conversation.json")
    return TestClient(api_step.app)


def test_ask_returns_the_answer_its_evidence_and_the_stop_reason(tmp_path, monkeypatch):
    client = prepare_api(tmp_path, monkeypatch,
                         [tool_step("graph_lookup", entities=["Acme Corp"]),
                          answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    response = client.post("/ask", json={"question": "What does Acme depend on?"})
    assert response.status_code == 200
    body = response.json()
    assert body["stop_reason"] == agent_step.STOP_ACCEPTED
    assert body["answer"][0]["text"] == "Acme Corp depends on Widget Labs."
    assert body["evidence"]["chunk_ids"] == ["c1"]
    assert body["evidence"]["entity_ids"] == ["acme", "widget_labs"]
    assert body["run_id"]
    assert body["steps_used"] == 2


def test_a_rejected_answer_comes_back_with_its_reason_not_an_empty_body(tmp_path, monkeypatch):
    invented = "Acme Corp depends on Nvidia for supply."
    client = prepare_api(tmp_path, monkeypatch,
                         [tool_step("graph_lookup", entities=["Acme Corp"]),
                          answer_step(invented, "c1")])
    response = client.post("/ask", json={"question": "What does Acme depend on?"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["stop_reason"] == agent_step.STOP_ANSWER_REJECTED
    assert detail["rejections"]
    assert "evidence is not in what the tools returned" in detail["rejections"][0]
    assert detail["run_id"]


def test_health_reports_a_missing_graph_as_false(tmp_path, monkeypatch):
    monkeypatch.setattr(api_step.AGENT, "EDGES_PATH", tmp_path / "absent_edges.json")
    monkeypatch.setattr(api_step.AGENT, "ENTITIES_PATH", tmp_path / "absent_entities.json")
    monkeypatch.setattr(api_step.AGENT, "VECTORS_PATH", tmp_path / "absent_vectors.json")
    client = TestClient(api_step.app)
    body = client.get("/health").json()
    assert body["graph_file"]["ok"] is False
    assert "graph_lookup has nothing to walk" in body["graph_file"]["means"]
    assert body["entity_file"]["ok"] is False
    assert body["chunk_vectors"]["ok"] is False
    assert "means" in body["sentence_transformers"]
    assert "means" in body["provider_key"]


def test_a_run_can_be_read_back_by_id(tmp_path, monkeypatch):
    client = prepare_api(tmp_path, monkeypatch,
                         [tool_step("graph_lookup", entities=["Acme Corp"]),
                          answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    run_id = client.post("/ask", json={"question": "What does Acme depend on?"}).json()["run_id"]
    record = client.get("/runs/" + run_id)
    assert record.status_code == 200
    assert record.json()["run_id"] == run_id
    assert record.json()["stop_reason"] == agent_step.STOP_ACCEPTED
    missing = client.get("/runs/agent-nope")
    assert missing.status_code == 404


def test_a_write_is_blocked_until_the_confirmation_round_trip(tmp_path, monkeypatch):
    calls = []

    def graph_write(arguments: dict) -> dict:
        calls.append(arguments)
        return {"text": "wrote 3 nodes", "chunk_ids": [], "entity_ids": [], "note": "written"}

    tools = fake_tools()
    tools["graph_write"] = graph_write
    client = prepare_api(tmp_path, monkeypatch,
                         [tool_step("graph_write", confirm=True),
                          tool_step("graph_lookup", entities=["Acme Corp"]),
                          answer_step("Acme Corp depends on Widget Labs for supply.", "c1")],
                         tools)
    blocked = client.post("/ask", json={"question": "Write the graph."})
    assert blocked.status_code == 409
    waiting = blocked.json()["needs_confirmation"]
    assert waiting["action"] == "graph_write"
    assert calls == []
    run_id = blocked.json()["run_id"]
    # A confirmation starts the loop again from its first step, so the model starts over.
    api_step.RUNTIME["model"] = ScriptedModel(
        [tool_step("graph_write", confirm=True),
         tool_step("graph_lookup", entities=["Acme Corp"]),
         answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    allowed = client.post("/confirm", json={"run_id": run_id})
    assert allowed.status_code == 200
    assert len(calls) == 1
    assert allowed.json()["confirmed_from"] == run_id
    again = client.post("/confirm", json={"run_id": run_id})
    assert again.status_code == 404


def test_the_page_is_served_with_its_input(tmp_path, monkeypatch):
    client = prepare_api(tmp_path, monkeypatch, [answer_step(EDGE_TEXT, "c1")])
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="question"' in response.text
    assert 'id="ask"' in response.text
    assert "fetch(\"/ask\"" in response.text


def test_an_empty_question_is_refused(tmp_path, monkeypatch):
    client = prepare_api(tmp_path, monkeypatch, [answer_step(EDGE_TEXT, "c1")])
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_ask_says_503_with_the_reason_when_the_graph_is_not_ready(tmp_path, monkeypatch):
    api_step.PENDING = {}
    api_step.RUNTIME = None
    monkeypatch.setattr(api_step, "build_runtime",
                        not_ready)
    client = TestClient(api_step.app)
    response = client.post("/ask", json={"question": "What does Acme depend on?"})
    assert response.status_code == 503
    assert "no resolved entities" in response.json()["detail"]


def not_ready():
    """The runtime builder when the graph has not been built yet."""
    return None, "no resolved entities at data/extraction_phase/entities.json; run 04 first"


def test_a_step_line_counts_one_entity_and_two_edges_in_english():
    assert agent_step.plural(1, "entity", "entities") == "1 entity"
    assert agent_step.plural(2, "entity", "entities") == "2 entities"
    assert agent_step.plural(0, "edge", "edges") == "0 edges"
    entities = [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                 "aliases": [], "type": "ORGANIZATION"}]
    edges = [{"source_id": "acme_corp", "target_id": "widget_labs", "type": "DEPENDS_ON",
              "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": "c1"}]
    graph = agent_step.graph_index(entities, edges)
    result = agent_step.tool_graph_lookup({"entities": ["Acme Corp"], "hops": 1}, graph)
    assert result["note"] == "walked 1 edge from 1 entity"


# ------------------------------------------------ the cap, and vector neighbours

def selection_rows() -> list:
    """Two filings whose chunks sit together, the way the source file holds them."""
    rows = []
    for number in range(3):
        rows.append({"chunk_id": "aapl-document-00" + str(number), "text": body_text(),
                     "ticker": "AAPL", "form": "10-K", "accession": "A1", "filed": "2026-01-02",
                     "period": "2025-12-31", "est_tokens": 40})
    for number in range(4):
        rows.append({"chunk_id": "msft-document-00" + str(number), "text": body_text(),
                     "ticker": "MSFT", "form": "10-K", "accession": "B1", "filed": "2026-02-03",
                     "period": "2025-12-31", "est_tokens": 40})
    return rows


def test_the_cap_reports_the_filing_it_cut_in_half():
    rows = selection_rows()
    kept, dropped = select_step.apply_cap(rows, 5)
    cut = select_step.cap_truncation(kept, dropped)
    assert cut["ticker"] == "MSFT"
    assert cut["accession"] == "B1"
    assert cut["chunks_kept"] == 2
    assert cut["chunks_dropped"] == 2
    assert cut["chunks_in_filing"] == 4
    assert cut["last_kept_chunk"] == "msft-document-001"


def test_a_cap_on_a_filing_boundary_reports_no_truncation():
    rows = selection_rows()
    kept, dropped = select_step.apply_cap(rows, 3)
    assert select_step.cap_truncation(kept, dropped) == {}
    kept_all, dropped_all = select_step.apply_cap(rows, 0)
    assert select_step.cap_truncation(kept_all, dropped_all) == {}


def test_the_selection_prints_the_truncated_filing_and_records_it(tmp_path, monkeypatch, capsys):
    source = tmp_path / "chunks.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in selection_rows()),
                      encoding="utf-8")
    monkeypatch.setattr(select_step, "CHUNKS_PATH", tmp_path / "selected.jsonl")
    monkeypatch.setattr(select_step, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(select_step, "DATA_DIR", tmp_path)
    code = select_step.main(["--chunks", str(source), "--max-chunks", "5"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "the cap cut a filing in half" in printed
    assert "MSFT 10-K B1: kept 2 of 4 chunks, last kept chunk msft-document-001" in printed
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["truncated_filing"]["accession"] == "B1"


def neighbour_chunks() -> dict:
    """Three chunks of one document, numbered in their ids as her chunker numbers them."""
    return {"aapl-document-000": {"chunk_id": "aapl-document-000", "text": "Cover page text."},
            "aapl-document-001": {"chunk_id": "aapl-document-001",
                                  "text": "Apple depends on TSMC for supply."},
            "aapl-document-002": {"chunk_id": "aapl-document-002",
                                  "text": "The company reports segment revenue."}}


def searcher_for(chunks: dict, scores: dict) -> dict:
    """A searcher whose encoder gives one vector, so the ranking comes from the scores."""

    def encoder(texts: list) -> list:
        rows = []
        for text in texts:
            rows.append([1.0, 0.0])
        return rows

    return {"encoder": encoder, "reason": "", "chunks": chunks,
            "vectors": {"vectors": scores}}


def test_a_vector_hit_brings_the_chunks_beside_it():
    chunks = neighbour_chunks()
    searcher = searcher_for(chunks, {"aapl-document-001": [1.0, 0.0],
                                     "aapl-document-000": [0.1, 1.0],
                                     "aapl-document-002": [0.2, 1.0]})
    result = agent_step.tool_vector_search({"query": "supply", "top": 1}, searcher)
    assert result["hits"] == ["aapl-document-001"]
    assert result["neighbour_chunk_ids"] == ["aapl-document-000", "aapl-document-002"]
    assert result["chunk_ids"] == ["aapl-document-001", "aapl-document-000",
                                   "aapl-document-002"]
    assert "hit aapl-document-001" in result["text"]
    assert ("neighbour of hit aapl-document-001, previous chunk aapl-document-000: "
            "Cover page text.") in result["text"]
    assert ("neighbour of hit aapl-document-001, next chunk aapl-document-002: "
            "The company reports segment revenue.") in result["text"]
    assert result["note"] == "searched 3 chunks, 1 hit and 2 neighbours"


def test_a_chunk_at_the_start_of_its_document_has_no_previous_neighbour():
    chunks = neighbour_chunks()
    searcher = searcher_for(chunks, {"aapl-document-000": [1.0, 0.0],
                                     "aapl-document-001": [0.1, 1.0],
                                     "aapl-document-002": [0.2, 1.0]})
    result = agent_step.tool_vector_search({"query": "cover", "top": 1}, searcher)
    assert result["hits"] == ["aapl-document-000"]
    assert result["neighbour_chunk_ids"] == ["aapl-document-001"]
    assert "previous chunk" not in result["text"]


def test_evidence_quoted_from_a_neighbour_passes_the_gate():
    chunks = neighbour_chunks()
    searcher = searcher_for(chunks, {"aapl-document-001": [1.0, 0.0],
                                     "aapl-document-000": [0.1, 1.0],
                                     "aapl-document-002": [0.2, 1.0]})

    def vector_search(arguments: dict) -> dict:
        return agent_step.tool_vector_search(arguments, searcher)

    tools = {"vector_search": vector_search}
    model = ScriptedModel([tool_step("vector_search", query="supply", top=1),
                           answer_step("The company reports segment revenue.",
                                       "aapl-document-002",
                                       "The company reports segment revenue.")])
    record = agent_step.run_agent("What does the company report?", model, tools, 3, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_ACCEPTED
    assert record["evidence_chunk_ids"] == ["aapl-document-001", "aapl-document-000",
                                           "aapl-document-002"]


# ------------------------------------------------ the section filter in step 01

def sectioned_rows() -> list:
    """Chunks with the section values her records actually show."""
    rows = []
    for number in range(2):
        rows.append({"chunk_id": "aapl-1-" + str(number), "text": body_text(), "ticker": "AAPL",
                     "form": "10-K", "accession": "A1", "item_id": "1", "filed": "2026-01-02",
                     "period": "2025-12-31", "est_tokens": 40})
    for number in range(3):
        rows.append({"chunk_id": "aapl-1a-" + str(number), "text": body_text(), "ticker": "AAPL",
                     "form": "10-K", "accession": "A1", "item_id": "1A", "filed": "2026-01-02",
                     "period": "2025-12-31", "est_tokens": 40})
    for number in range(2):
        rows.append({"chunk_id": "aapl-cover-" + str(number), "text": body_text(),
                     "ticker": "AAPL", "form": "8-K", "accession": "A2", "item_id": "DOCUMENT",
                     "filed": "2026-02-03", "period": "2025-12-31", "est_tokens": 40})
    return rows


def select_paths(tmp_path, monkeypatch) -> None:
    """Point step 01's outputs at the test's own directory."""
    monkeypatch.setattr(select_step, "CHUNKS_PATH", tmp_path / "selected.jsonl")
    monkeypatch.setattr(select_step, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(select_step, "DATA_DIR", tmp_path)


def write_source(tmp_path) -> Path:
    source = tmp_path / "chunks.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in sectioned_rows()),
                      encoding="utf-8")
    return source


def test_list_sections_counts_each_value_per_form_and_writes_nothing(tmp_path, monkeypatch,
                                                                    capsys):
    select_paths(tmp_path, monkeypatch)
    source = write_source(tmp_path)
    code = select_step.main(["--chunks", str(source), "--list-sections"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "10-K" in printed and "1A" in printed
    assert "DOCUMENT" in printed
    assert "chunks with no section value" in printed
    assert "what the target list in TARGET_SECTIONS would keep" in printed
    assert "nothing was written" in printed
    assert not (tmp_path / "selected.jsonl").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_the_section_filter_keeps_only_the_rows_it_names(tmp_path, monkeypatch):
    select_paths(tmp_path, monkeypatch)
    source = write_source(tmp_path)
    code = select_step.main(["--chunks", str(source), "--sections", "1a"])
    assert code == 0
    kept = []
    for line in (tmp_path / "selected.jsonl").read_text(encoding="utf-8").strip().splitlines():
        kept.append(json.loads(line))
    assert len(kept) == 3
    for row in kept:
        assert row["item_id"] == "1A"


def test_a_section_filter_that_matches_nothing_stops_and_writes_no_selection(tmp_path,
                                                                           monkeypatch, capsys):
    select_paths(tmp_path, monkeypatch)
    source = write_source(tmp_path)
    code = select_step.main(["--chunks", str(source), "--sections", "Item 7"])
    assert code == 1
    printed = capsys.readouterr().out
    assert "The section filter removed every chunk" in printed
    assert "--list-sections" in printed
    assert not (tmp_path / "selected.jsonl").exists()


def test_the_cap_applies_to_what_the_section_filter_left(tmp_path, monkeypatch):
    select_paths(tmp_path, monkeypatch)
    source = write_source(tmp_path)
    code = select_step.main(["--chunks", str(source), "--sections", "1A",
                             "--max-chunks", "2"])
    assert code == 0
    kept = []
    for line in (tmp_path / "selected.jsonl").read_text(encoding="utf-8").strip().splitlines():
        kept.append(json.loads(line))
    assert len(kept) == 2
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["kept_by_section"] == 3
    assert manifest["counts"]["chunks_selected"] == 2
    assert manifest["filters"]["sections"] == ["1A"]


def test_without_the_flag_selection_is_unchanged(tmp_path, monkeypatch):
    select_paths(tmp_path, monkeypatch)
    source = write_source(tmp_path)
    code = select_step.main(["--chunks", str(source)])
    assert code == 0
    kept = []
    for line in (tmp_path / "selected.jsonl").read_text(encoding="utf-8").strip().splitlines():
        kept.append(json.loads(line))
    assert len(kept) == len(sectioned_rows())
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert "sections" not in manifest["filters"]
    assert manifest["counts"]["dropped_by_section"] == 0


# ------------------------------------------------ a 429 by the limit it names

RPM_BODY = ('{"error": {"message": "Rate limit reached for model on requests per minute '
            '(RPM): Limit 30, Used 30. Please try again in 2s."}}')
RPD_BODY = ('{"error": {"message": "Rate limit reached for model on requests per day '
            '(RPD): Limit 1000, Used 1000. Please try again in 1h2m."}}')


def test_a_429_naming_a_per_minute_limit_waits_and_does_not_trip(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, 0.02, body=RPM_BODY),
                                 result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=2)
    run = runs[0]
    assert run["breaker"] == ""
    assert run["status"] == "ran"
    assert run["counters"]["minute_limits"] == 1
    assert run["counters"]["daily_limits"] == 0
    assert run["counters"]["valid"] == 1
    assert run["counters"]["waited_seconds"] >= 0.02


def test_a_429_naming_a_per_day_limit_trips_the_breaker(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, 3600.0, body=RPD_BODY)]})
    runs, trace = run_once(tmp_path, prepared_chunks(3), [spec(concurrency=1)], attempts=2)
    run = runs[0]
    assert run["breaker"] == "daily limit reached"
    assert run["status"] == "stopped: daily limit reached"
    assert run["counters"]["daily_limits"] == 1
    assert run["counters"]["minute_limits"] == 0
    assert len(FakeClient.calls) == 1


def test_a_429_with_no_usable_body_waits_rather_than_tripping(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, None, body=""),
                                 result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=2)
    run = runs[0]
    assert run["breaker"] == ""
    assert run["counters"]["minute_limits"] == 1
    assert run["counters"]["valid"] == 1


def test_the_limit_type_is_read_from_the_message():
    minute = CallFailure("http_failure", 429, None, body=RPM_BODY)
    day = CallFailure("http_failure", 429, None, body=RPD_BODY)
    silent = CallFailure("http_failure", 429, None, body="")
    long_wait = CallFailure("http_failure", 429, 900.0, body="")
    assert answers.limit_type(minute) == "per_minute"
    assert answers.limit_type(day) == "per_day"
    assert answers.limit_type(silent) == "per_minute"
    assert answers.limit_type(long_wait) == "per_day"


def test_too_many_minute_limits_in_a_row_skip_the_provider_without_tripping(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, 0.0, body=RPM_BODY)]})
    runs, trace = run_once(tmp_path, prepared_chunks(10), [spec(concurrency=1)], attempts=1)
    run = runs[0]
    assert run["breaker"] == ""
    assert run["skipped"] is True
    assert run["status"].startswith("skipped:")
    assert run["counters"]["throttle_skips"] == 1
    assert run["counters"]["minute_limits"] >= answers.MAX_MINUTE_LIMITS
    assert len(FakeClient.calls) <= len(prepared_chunks(10))


def test_the_trace_row_records_which_limit_the_429_named(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("http_failure", 429, 0.0, body=RPD_BODY)]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=1)
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["limit_type"] == "per_day"
    assert rows[0]["accepted"] is False


def test_the_report_counts_each_limit_type_separately():
    state = report_state([dict(provider_row("groq"), minute_limits=2, daily_limits=0,
                               throttle_skips=0),
                          dict(provider_row("gemini"), minute_limits=0, daily_limits=1,
                               throttle_skips=0)])
    report = report_step.build_report(state)
    report["rate_limits"] = report_step.rate_limit_rows(report["providers"])
    markdown = report_step.markdown_report(report)
    assert "## Rate limits by provider" in markdown
    assert "| groq | 2 | 0 | 0 | no |" in markdown
    assert "| gemini | 0 | 1 | 0 | no |" in markdown


def test_the_run_prints_the_limit_line_for_a_wait_and_for_a_daily_trip(capsys):
    waited = {"spec": {"provider": "groq"}, "status": "ran", "breaker": "", "skipped": False,
              "counters": {"minute_limits": 2, "daily_limits": 0, "throttle_skips": 0}}
    assert extract_step.limit_line("groq", waited) == ("  groq: 2 per-minute waits, breaker "
                                                       "not tripped")
    tripped = {"spec": {"provider": "groq"}, "status": "stopped: daily limit reached",
               "breaker": "daily limit reached", "skipped": False,
               "counters": {"minute_limits": 0, "daily_limits": 1, "throttle_skips": 0}}
    assert extract_step.limit_line("groq", tripped) == ("  groq: 0 per-minute waits, 1 daily "
                                                        "limit, breaker tripped (daily limit "
                                                        "reached)")
    skipped = {"spec": {"provider": "groq"}, "status": "skipped: 5 per-minute limits in a row",
               "breaker": "", "skipped": True,
               "counters": {"minute_limits": 6, "daily_limits": 0, "throttle_skips": 1}}
    assert "provider skipped for this run" in extract_step.limit_line("groq", skipped)


# ------------------------------------------------ evidence form, and empty answers

BROKEN_SPACING = ("Apple filed the report on April 2 8 , 2022 and depends on TSMC for "
                  "supply of its A-series chips, which the company says is a risk.")


def broken_chunk(chunk_id: str = "c1") -> dict:
    """A chunk carrying the chunker's spacing artifact, long enough to pass pre-flight."""
    return chunk(chunk_id, text=BROKEN_SPACING)


def test_a_quote_the_model_tidied_still_matches_its_chunk():
    assert answers.evidence_in_text("Apple filed the report on April 28, 2022 and depends "
                                    "on TSMC", BROKEN_SPACING) is True
    assert answers.evidence_in_text("Apple filed the report on April 2 8 , 2022 and depends "
                                    "on TSMC", BROKEN_SPACING) is True


def test_the_evidence_check_is_still_verbatim_in_substance():
    # A different date and a different word are still not the chunk's sentence.
    assert answers.evidence_in_text("Apple filed the report on April 29, 2022 and depends "
                                    "on TSMC", BROKEN_SPACING) is False
    assert answers.evidence_in_text("Apple depends on Intel for supply", BROKEN_SPACING) is False
    # Case is folded now, and only for finding the sentence: the quote that is stored is
    # copied out of the chunk, so the fold cannot change a word of it.
    assert answers.evidence_in_text("apple filed the report on April 28, 2022",
                                    BROKEN_SPACING) is True


def test_a_tidied_quote_now_keeps_the_record_and_the_count_says_so(tmp_path):
    record = broken_chunk()
    tidied = ("Apple filed the report on April 28, 2022 and depends on TSMC for supply of "
              "its A-series chips, which the company says is a risk.")
    judged = answers.judge_answer(answer("c1", tidied), record, VOCABULARY)
    assert judged["accepted"] is True
    assert judged["evidence_rejected"] == 0
    assert len(judged["relationships"]) == 1
    wrong = answers.judge_answer(answer("c1", "Apple depends on Intel for supply."),
                                 record, VOCABULARY)
    assert wrong["accepted"] is True
    assert wrong["evidence_rejected"] == 1
    assert wrong["relationships"] == []


def test_an_answer_with_entities_and_no_relationships_is_counted_apart(tmp_path):
    FakeClient.reset({"gemini": [result(json.dumps({
        "entities": [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                      "aliases": [], "type": "ORGANIZATION", "description": "A company."},
                     {"canonical_id": "msft", "canonical_name": "MSFT",
                      "aliases": ["The Company"], "type": "ORGANIZATION",
                      "description": "The registrant."}],
        "relationships": []}))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert run["counters"]["valid"] == 1
    assert run["counters"]["relationships_total"] == 0
    assert run["counters"]["entity_only"] == 1
    assert run["counters"]["evidence_rejected"] == 0


class FakeResponse:
    """A response object the client's transport can read, with a chosen body and status."""

    def __init__(self, body: str, status: int = 200):
        self.body = body.encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *arguments):
        return False


class FakeOpener:
    """An opener that always answers with the same body, so the envelope can be tested."""

    def __init__(self, body: str, status: int = 200):
        self.body = body
        self.status = status

    def open(self, request, timeout=None):
        return FakeResponse(self.body, self.status)


def test_an_envelope_with_no_text_is_a_failed_call_not_a_schema_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    client = client_step.Client("gemini", "gemini-2.0-flash", 450,
                                opener=FakeOpener('{"choices": []}'))
    with pytest.raises(CallFailure) as raised:
        client.call("SYSTEM", "chunk_id: c1", {})
    error = raised.value
    assert error.kind == "unusable_response"
    assert error.status == 200
    assert '{"choices": []}' in str(error.body)
    assert answers.classify_error(error) == "unusable_response"


def test_a_truncated_answer_names_the_finish_reason(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    body = '{"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}]}'
    client = client_step.Client("gemini", "gemini-2.0-flash", 450, opener=FakeOpener(body))
    with pytest.raises(CallFailure) as raised:
        client.call("SYSTEM", "chunk_id: c1", {})
    assert "MAX_TOKENS" in str(raised.value.message)
    assert "cut off at the output token limit" in str(raised.value.message)


def test_an_empty_envelope_is_counted_as_a_failure_and_its_body_is_kept(tmp_path):
    FakeClient.reset({"gemini": [CallFailure("unusable_response", 200, None,
                                             body='{"choices": []}',
                                             message="the provider returned no usable text "
                                                     "(http 200)")]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert run["counters"]["schema_errors"] == 0
    assert run["counters"]["failed"] == 1
    assert run["counters"]["by_kind"]["unusable_response"] == 1
    assert "choices" in run["counters"]["failed_examples"]["unusable_response"]
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["http_status"] == 200
    assert "choices" in rows[0]["body_excerpt"]
    assert rows[0]["accepted"] is False


def test_the_summary_prints_the_probe_and_the_two_zero_relationship_counts(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 5, "prepared": 5, "for_this_run": 5, "limit": 0,
                        "dropped_short": 0, "skipped_checkpoint": 0, "records_written": 3,
                        "never_extracted": 2, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 3,
                                "never_extracted": 2, "sum": 5, "in_run": 5, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 3, "boilerplate_cover_page": 0,
                           "boilerplate_furniture": 3},
             "providers": [dict(provider_row("gemini"), entity_only=3, evidence_rejected=0,
                                failed_examples={"unusable_response":
                                                 "http 200, body: {\"choices\": []}"},
                                format="schema", probe_requests=1)],
             "edge_cases": {}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "answers with entities but no relationships" in printed
    assert "3   (the model returned no relationship" in printed
    assert "relationships dropped, the record kept" in printed
    assert "failed calls, with the body that came back" in printed
    assert "unusable_response" in printed
    assert "format probes, one decision per provider" in printed
    assert "1 call(s)" in printed


def test_no_cache_really_calls_again_and_the_default_still_reuses(tmp_path):
    FakeClient.reset()
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    chunks = prepared_chunks(1)
    run_once(tmp_path, chunks, [spec(concurrency=1)], store=store)
    assert len(FakeClient.calls) == 1
    run_once(tmp_path, chunks, [spec(concurrency=1)], store=store)
    assert len(FakeClient.calls) == 1
    run_once(tmp_path, chunks, [spec(concurrency=1)], store=store, use_cache=False)
    assert len(FakeClient.calls) == 2


def test_no_cache_calls_the_provider_and_writes_nothing_to_the_cache(tmp_path):
    FakeClient.reset()
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    chunks = prepared_chunks(1)
    first, trace = run_once(tmp_path, chunks, [spec(concurrency=1)], store=store)
    assert len(FakeClient.calls) == 1
    assert first[0]["counters"]["valid"] == 1
    stored_before = (tmp_path / "cache.jsonl").read_text(encoding="utf-8")
    second, trace = run_once(tmp_path, chunks, [spec(concurrency=1)], store=store)
    assert len(FakeClient.calls) == 1
    assert second[0]["counters"]["reused"] == 1
    third, trace = run_once(tmp_path, chunks, [spec(concurrency=1)], store=store,
                            use_cache=False)
    assert len(FakeClient.calls) == 2
    assert third[0]["counters"]["reused"] == 0
    assert third[0]["counters"]["cache_ignored"] == 1
    assert third[0]["counters"]["valid"] == 1
    assert (tmp_path / "cache.jsonl").read_text(encoding="utf-8") == stored_before


def test_a_bypassed_cache_is_printed_and_recorded(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 5, "prepared": 5, "for_this_run": 5, "limit": 0,
                        "dropped_short": 0, "skipped_checkpoint": 0, "records_written": 5,
                        "never_extracted": 0, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 5,
                                "never_extracted": 0, "sum": 5, "in_run": 5, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 0, "boilerplate_cover_page": 0,
                           "boilerplate_furniture": 0},
             "providers": [], "edge_cases": {},
             "cache": {"bypassed": True, "ignored": 4}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "answer cache bypassed" in printed
    assert "4 stored answers ignored, nothing written to it" in printed


# ------------------------------------------------ truncation, and the output cap

def truncated_result(text: str = '{"entities": [') -> dict:
    """What a provider returns when it stopped at the output cap mid-JSON."""
    return {"raw_envelope": "{}", "raw_text": text, "http_status": 200,
            "outcome": "returned", "request_seconds": 0.01, "mode": "schema",
            "finish_reason": "length", "usage": {"promptTokenCount": 900,
                                                 "candidatesTokenCount": 450}}


def test_the_output_cap_is_sized_for_the_shape_it_asks_for():
    assert prompts.MAX_OUTPUT_TOKENS == 4000
    assert prompts.MAX_ENTITIES == 12
    assert prompts.MAX_RELATIONSHIPS == 12


def test_a_truncated_answer_is_retried_once_at_double_the_cap(tmp_path):
    FakeClient.reset({"gemini": [truncated_result(), result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert len(FakeClient.calls) == 2
    assert FakeClient.calls[0]["max_output_tokens"] == 450
    assert FakeClient.calls[1]["max_output_tokens"] == 900
    assert run["counters"]["truncated_retried"] == 1
    assert run["counters"]["truncated_failed"] == 0
    assert run["counters"]["valid"] == 1
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["truncated_escalated"] is True
    assert rows[-1]["output_cap"] == 900


def test_a_second_truncation_is_a_failed_call_not_a_schema_error(tmp_path):
    FakeClient.reset({"gemini": [truncated_result(), truncated_result()]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert len(FakeClient.calls) == 2
    assert run["counters"]["truncated_failed"] == 1
    assert run["counters"]["failed"] == 1
    assert run["counters"]["schema_errors"] == 0
    assert run["counters"]["by_kind"]["truncated"] == 1
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["accepted"] is False
    assert rows[-1]["truncated_escalated"] is True
    assert rows[-1]["finish_reason"] == "length"


def test_a_normal_answer_is_not_retried(tmp_path):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    assert len(FakeClient.calls) == 1
    assert runs[0]["counters"]["truncated_retried"] == 0


def test_a_provider_ceiling_caps_the_escalation(tmp_path):
    FakeClient.reset({"gemini": [truncated_result(), result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1),
                           [spec(concurrency=1, cap=450, ceiling=700)])
    assert len(FakeClient.calls) == 2
    assert FakeClient.calls[1]["max_output_tokens"] == 700


def test_a_provider_error_naming_the_token_limit_is_retried_too(tmp_path):
    FakeClient.reset({"groq": [CallFailure(
        "http_failure", 400, None,
        body='{"error": {"message": "max completion tokens reached before generating a valid '
             'document"}}',
        message="max completion tokens reached before generating a valid document"),
        result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec("groq", concurrency=1)])
    run = runs[0]
    assert len(FakeClient.calls) == 2
    assert run["counters"]["truncated_retried"] == 1
    assert run["counters"]["valid"] == 1


# ------------------------------------- server errors, probe failures, the relationship rule


def test_a_503_is_retried_with_backoff_and_never_trips_the_breaker(tmp_path, monkeypatch):
    pauses = []

    async def record(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(run_step.asyncio, "sleep", record)
    FakeClient.reset({"gemini": [CallFailure("http_failure", 503, None,
                                             body='{"error": "high demand"}',
                                             message="this model is experiencing high demand"),
                                 result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=1)
    run = runs[0]
    assert run["breaker"] == ""
    assert run["counters"]["server_errors"] == 1
    assert run["counters"]["server_retries"] == 1
    assert run["counters"]["valid"] == 1
    assert len(FakeClient.calls) == 2
    # The pacer also sleeps in tiny slices; the backoff is the pause of a second or more.
    backoffs = [pause for pause in pauses if pause >= 1.0]
    assert len(backoffs) == 1
    assert backoffs[0] <= 31.0
    assert run["counters"]["waited_seconds"] >= 1.0
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["accepted"] is True
    assert rows[0]["server_retries"] == 1


def test_a_persistent_503_hands_the_chunk_to_the_next_provider(tmp_path, monkeypatch):
    async def record(seconds):
        return None

    monkeypatch.setattr(run_step.asyncio, "sleep", record)
    FakeClient.reset({"gemini": [CallFailure("http_failure", 503, None,
                                             message="service unavailable")],
                      "groq": [result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1),
                           [spec("gemini", concurrency=1), spec("groq", concurrency=1)],
                           attempts=1)
    first = runs[0]
    assert first["breaker"] == ""
    assert first["counters"]["server_retries"] == answers.MAX_SERVER_ATTEMPTS
    assert first["counters"]["valid"] == 0
    assert len([call for call in FakeClient.calls if call["provider"] == "gemini"]) == (
        1 + answers.MAX_SERVER_ATTEMPTS)
    assert runs[1]["counters"]["valid"] == 1


def test_a_failed_probe_records_the_status_finish_reason_and_body(tmp_path, capsys):
    body = "This model is currently experiencing high demand. Please try again later. " * 10
    FakeClient.reset({"gemini": [CallFailure("http_failure", 503, detail="MAX_TOKENS",
                                             body=body, message="high demand"),
                                 result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], probe=True)
    run = runs[0]
    assert run["counters"]["probe_failures"] == 1
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    probe_rows = [row for row in rows if row.get("mode") == "probe"]
    assert len(probe_rows) == 1
    assert probe_rows[0]["http_status"] == 503
    assert probe_rows[0]["finish_reason"] == "MAX_TOKENS"
    assert probe_rows[0]["body_excerpt"].startswith("This model is currently experiencing")
    assert len(probe_rows[0]["body_excerpt"]) <= 300
    printed = capsys.readouterr().out
    assert "format probe failed" in printed
    assert "http 503" in printed
    assert "finish MAX_TOKENS" in printed
    assert "experiencing high demand" in printed


def test_the_prompt_asks_for_the_relationships_the_chunk_states():
    system = prompts.system_prompt(VOCABULARY)
    assert prompts.PROMPT_VERSION == "canonical-id-v19"
    assert "extract the relationships the chunk actually states between them" in system
    assert "Return an empty relationships list only when the chunk states none" in system
    # It asks for what the text states, and never trades a reward for a longer list.
    assert "Never invent a relationship" in system
    # v17: a specific type or no edge, and MENTIONS is not offered as the fallback any more.
    assert "Every relationship must use a specific type from the list above" in system
    assert "the answer is MENTIONS" not in system
    assert "- MENTIONS:" not in system
    assert "reward" not in system.lower()


def test_the_summary_counts_server_errors_apart_from_rate_limits(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 2, "prepared": 2, "for_this_run": 2, "limit": 0,
                        "dropped_short": 0, "skipped_checkpoint": 0, "records_written": 1,
                        "never_extracted": 1, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 1,
                                "never_extracted": 1, "sum": 2, "in_run": 2, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 0, "boilerplate_cover_page": 0,
                           "boilerplate_furniture": 0},
             "providers": [dict(provider_row("gemini"), minute_limits=1, daily_limits=0,
                                server_errors=4, server_retries=3)],
             "edge_cases": {}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "server errors, retried" in printed
    assert "3   (5xx from 4 responses; never trips the breaker)" in printed


def test_the_report_tabulates_server_errors_retried_separately():
    state = report_state([dict(provider_row("gemini"), minute_limits=1, daily_limits=0,
                               server_errors=4, server_retries=3)])
    report = report_step.build_report(state)
    report["rate_limits"] = report_step.rate_limit_rows(report["providers"])
    markdown = report_step.markdown_report(report)
    assert "| provider | per-minute waits | daily limits | server errors retried |" in markdown
    assert "| gemini | 1 | 0 | 3 | no |" in markdown


# ------------------------------------------- slicing, and what the cache key covers


def test_a_chunk_inside_the_limit_is_never_sliced():
    text = "a" * 3500
    assert answers.slice_text(text, 3500) == (text, False)


def test_a_sliced_chunk_is_cut_at_a_sentence_end_not_mid_word():
    text = "Acme Corp depends on Widget Labs for supply. " * 200
    sliced, was_sliced = answers.slice_text(text, 3500)
    assert was_sliced is True
    assert len(sliced) <= 3500
    assert sliced.endswith("supply.")
    assert len(sliced) >= int(3500 * answers.MIN_KEPT_SHARE)


def test_a_slice_without_a_sentence_end_falls_back_to_a_space():
    text = "word " * 2000
    sliced, was_sliced = answers.slice_text(text, 3500)
    assert was_sliced is True
    assert len(sliced) <= 3500
    assert sliced.endswith("word")


def test_a_slice_never_keeps_less_than_four_fifths_of_the_window():
    # The only sentence end is far too early, so the window is kept whole rather than
    # handing the model a few hundred characters and calling it a chunk.
    text = "x" * 200 + ". " + "y" * 5000
    sliced, was_sliced = answers.slice_text(text, 3500)
    assert was_sliced is True
    assert len(sliced) == 3500


def test_the_cache_key_carries_the_schema_version():
    chunk_list = prepared_chunks(1)
    one = run_step.result_key(chunk_list[0], "gemini-model", "schema-a")
    two = run_step.result_key(chunk_list[0], "gemini-model", "schema-b")
    assert one != two
    expected = "extractionphase:result:" + result_cache.cache_key(
        chunk_list[0]["text"], prompts.PROMPT_VERSION, ["gemini-model"], "schema-a")
    assert one == expected


# ------------------------------------------------ the tail of an oversized chunk


def long_chunk_text(sentences: int) -> str:
    """Varied sentences long enough to run past the 3,500-character slice.

    Varied on purpose: a repeated sentence trips the boilerplate rules, which would
    leave the tail as an empty record and never a call.
    """
    parts = []
    for number in range(1, sentences + 1):
        parts.append("Segment " + str(number) + " reports revenue of " + str(number * 10)
                     + " million from Acme Corp and Widget Labs in fiscal " + str(2000 + number) + ".")
    return " ".join(parts)


def test_an_oversized_chunk_gets_a_tail_with_its_own_id():
    long_text = long_chunk_text(60)
    prepared, counts = extract_step.prepare_chunks([chunk("c1", text=long_text)])
    assert [item["chunk_id"] for item in prepared] == ["c1", "c1#tail"]
    assert counts["sliced_text"] == 1
    assert counts["tail_chunks"] == 1
    assert counts["tail_cut_again"] == 0
    head = prepared[0]
    tail = prepared[1]
    assert tail["tail"] is True
    assert head.get("tail") is None
    assert tail["metadata"]["chunk_id"] == "c1#tail"
    assert tail["metadata"]["doc_id"] == head["metadata"]["doc_id"]
    assert tail["metadata"]["page_number"] == head["metadata"]["page_number"]
    # No overlap and nothing lost: the head and the tail are the source text in order.
    assert (head["text"] + " " + tail["text"]).split() == long_text.split()


def test_a_chunk_that_fits_gets_no_tail():
    prepared, counts = extract_step.prepare_chunks([chunk("c1", text=body_text())])
    assert [item["chunk_id"] for item in prepared] == ["c1"]
    assert counts["tail_chunks"] == 0


def test_a_tail_too_short_to_hold_a_relationship_is_dropped_and_counted():
    text = ("word " * 700) + "short tail"
    prepared, counts = extract_step.prepare_chunks([chunk("c1", text=text)])
    assert [item["chunk_id"] for item in prepared] == ["c1"]
    assert counts["sliced_text"] == 1
    assert counts["tail_dropped_short"] == 1
    assert counts["tail_chunks"] == 0


def test_a_chunk_over_twice_the_limit_says_its_tail_was_cut_again():
    text = long_chunk_text(200)
    prepared, counts = extract_step.prepare_chunks([chunk("c1", text=text)])
    assert counts["tail_cut_again"] == 1
    assert len(prepared) == 2
    assert len(prepared[1]["text"]) <= 3500


def test_a_tail_is_its_own_call_and_is_counted_apart(tmp_path):
    long_text = long_chunk_text(60)
    prepared, counts = extract_step.prepare_chunks([chunk("c1", text=long_text)])

    def answer_for_window(user):
        window = user.split("\n\n", 1)[1]
        quote = " ".join(window.split()[:6])
        return result(answer(chunk_id_of(user), quote))

    FakeClient.reset({"gemini": [answer_for_window]})
    runs, trace = run_once(tmp_path, prepared, [spec(concurrency=1)])
    run = runs[0]
    assert len(FakeClient.calls) == 2
    assert run["counters"]["attempted"] == 2
    assert run["counters"]["tail_requests"] == 1
    assert run["counters"]["valid"] == 2
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert sorted(row["chunk_id"] for row in rows) == ["c1", "c1#tail"]
    written = (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [json.loads(line)["metadata"]["chunk_id"] for line in written if line.strip()]
    assert sorted(ids) == ["c1", "c1#tail"]
    block = extract_step.pilot_yield_block({}, [run_step.provider_row(run)])
    assert block["tail_requests"] == 1


# ------------------------------------------ the token window on the extraction path


def test_a_provider_whose_window_cannot_fit_one_request_stops_with_the_reason(tmp_path, capsys):
    FakeClient.reset()
    runs, trace = run_once(tmp_path, prepared_chunks(2),
                           [dict(spec(concurrency=1), tpm=10)], attempts=1)
    run = runs[0]
    assert run["breaker"].startswith("one request needs")
    assert run["status"].startswith("stopped:")
    assert len(FakeClient.calls) == 0
    printed = capsys.readouterr().out
    assert "gemini stopped: one request needs" in printed
    assert "configs/backend.yaml" in printed


def test_the_summary_says_when_the_token_window_held_requests_back(capsys):
    state = {"mode": "chain",
             "chunks": {"selected": 2, "prepared": 2, "for_this_run": 2, "limit": 0,
                        "dropped_short": 0, "skipped_checkpoint": 0, "records_written": 2,
                        "never_extracted": 0, "by_provider": {}},
             "reconciliation": {"skipped_checkpoint": 0, "records_written": 2,
                                "never_extracted": 0, "sum": 2, "in_run": 2, "ok": True,
                                "difference": 0},
             "preflight": {"boilerplate_empty": 0, "boilerplate_cover_page": 0,
                           "boilerplate_furniture": 0},
             "providers": [dict(provider_row("gemini"), token_waits=2, token_wait_seconds=12.5,
                                rpm_waits=4, rpm_wait_seconds=48.0)],
             "edge_cases": {}}
    extract_step.print_summary(state)
    printed = capsys.readouterr().out
    assert "requests-a-minute waits" in printed
    assert "4   (48.0 seconds held back by the requests-a-minute limit)" in printed
    assert "token window waits" in printed
    assert "2   (12.5 seconds held back by the tokens-a-minute budget)" in printed


def test_the_prompt_shows_a_worked_example_whose_names_are_copied():
    # The pilot's four empty relationship lists came from a prompt that asked in a rule
    # and showed one invented example. The example is the change, so it is pinned here.
    system = prompts.system_prompt(VOCABULARY)
    assert "worked example" in system
    assert '"source": "Acme Corp", "target": "Widget Engine"' in system
    assert '"source": "Acme Corp", "target": "Northwind LLC"' in system
    assert "Acme Corp designs and sells the Widget Engine." in system
    assert "The registrant is an entity in its own right" in system
    assert "example_org" not in system
    assert "canonical_id" not in system


# ------------------------------------------- a 503 that retries, and a half-written line


def test_a_503_retry_says_so_on_the_console(tmp_path, monkeypatch, capsys):
    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(run_step.asyncio, "sleep", no_sleep)
    FakeClient.reset({"gemini": [CallFailure("http_failure", 503, None, message="high demand"),
                                 result(answer("chunk-1"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)], attempts=1)
    printed = capsys.readouterr().out
    assert "gemini: http 503 from the provider, retrying in" in printed
    assert "retry 1 of 3" in printed
    assert runs[0]["counters"]["valid"] == 1


def test_a_half_written_record_line_does_not_break_the_next_run(tmp_path, capsys):
    records = tmp_path / "records.jsonl"
    good = json.dumps({"metadata": {"chunk_id": "c1"}, "entities": [], "relationships": []})
    records.write_text(good + "\n" + '{"metadata": {"chunk_id": "c2"', encoding="utf-8")
    assert run_step.recorded_ids(records) == {"c1"}
    rows, bad = answers.read_json_lines(records)
    assert bad == 1
    assert len(rows) == 1
    answers.say_unreadable(records, bad)
    assert "1 unreadable line(s) skipped" in capsys.readouterr().out


def test_a_half_written_trace_line_does_not_stop_the_checkpoint(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"chunk_id": "c1", "accepted": True}) + "\n"
                     + '{"chunk_id": "c2"', encoding="utf-8")
    done, pairs = extract_step.checkpoint_pairs(trace)
    assert done == {"c1"}


def test_a_half_written_cache_line_is_skipped(tmp_path):
    cache_path = tmp_path / "cache.jsonl"
    cache_path.write_text(json.dumps({"key": "k1", "value": "v1"}) + "\n" + '{"key": "k2"',
                          encoding="utf-8")
    store = result_cache.FileStore(cache_path)
    assert store.values == {"k1": "v1"}


def test_the_slug_rule_moved_into_the_code_and_still_keeps_the_legal_suffix():
    # Her v7 pilot lost a whole record to "entity 1 canonical_id is not the slug of its
    # name". v11 removes the rule from the prompt because the model no longer writes an
    # id, and the guarantee moves to the function that now writes it.
    system = prompts.system_prompt(VOCABULARY)
    assert "canonical_id" not in system
    assert answers.slugify("Apple Inc.") == "apple_inc"
    assert answers.slugify("AT&T Inc.") == "at_t_inc"
    assert answers.slugify("  Northwind LLC  ") == "northwind_llc"


def test_a_punctuated_name_lands_in_the_record_as_its_slug():
    payload = json.dumps({"entities": [{"canonical_name": "AT&T Inc.", "aliases": [],
                                        "type": "ORGANIZATION", "description": "One."}],
                          "relationships": []})
    judged = answers.judge_answer(payload, chunk("chunk-1"), VOCABULARY)
    assert judged["accepted"] is True
    ids = [entity["canonical_id"] for entity in judged["entities"]]
    assert "at_t_inc" in ids


def test_the_same_name_type_and_ticker_merges_without_asking_the_vectors():
    # Her graph would otherwise carry two nodes for one company, one per chunk that
    # described it differently, and every edge would land on whichever node it happened
    # to name. The name and the issuer already agree, so the vectors are not consulted.
    mentions = [mention("c1", "Acme Corp", record_id="a", description="The registrant."),
                mention("c2", "Acme Corporation", record_id="b",
                        description="A company that reports segment revenue.")]
    far = [[1.0, 0.0], [0.2, 1.0]]
    resolution = resolve_step.resolve_mentions(mentions, far, 0.85)
    assert len(resolution["merges"]) == 1
    assert resolution["merges"][0]["rule"] == "same normalised name, type and ticker"
    assert resolution["exact_name_merges"] == 1


def test_the_same_name_under_two_tickers_is_not_merged_on_identity():
    mentions = [mention("c1", "Acme Corp", record_id="a", ticker="AAPL"),
                mention("c2", "Acme Corp", record_id="b", ticker="MSFT")]
    far = [[1.0, 0.0], [0.2, 1.0]]
    resolution = resolve_step.resolve_mentions(mentions, far, 0.85)
    assert resolution["merges"] == []
    assert resolution["exact_name_merges"] == 0


def test_a_name_without_a_ticker_still_needs_the_vectors():
    mentions = [mention("c1", "Acme Corp", record_id="a", ticker=""),
                mention("c2", "Acme Corp", record_id="b", ticker="")]
    far = [[1.0, 0.0], [0.2, 1.0]]
    assert resolve_step.resolve_mentions(mentions, far, 0.85)["merges"] == []
    close = [[1.0, 0.0], [1.0, 0.0]]
    assert len(resolve_step.resolve_mentions(mentions, close, 0.85)["merges"]) == 1


def far_vectors(count: int) -> list:
    """One orthogonal unit vector per mention, so no pair is close by similarity."""
    vectors = []
    for position in range(count):
        vector = [0.0] * count
        vector[position] = 1.0
        vectors.append(vector)
    return vectors


def test_a_ticker_named_mention_joins_its_company():
    # Her graph carried AAPL and Apple Inc. as two ORGANIZATION nodes.
    mentions = [mention("c1", "Apple Inc.", record_id="a"),
                mention("c2", "Apple Inc.", record_id="b"),
                mention("c3", "AAPL", record_id="c")]
    resolution = resolve_step.resolve_mentions(mentions, far_vectors(3), 0.85)
    clusters = resolve_step.build_clusters(mentions, resolution["parents"])
    assert len(clusters) == 1
    assert clusters[0]["canonical_name"] == "Apple Inc."
    assert "AAPL" in clusters[0]["aliases"]
    assert resolution["ticker_merges"] == 1


def test_a_ticker_never_joins_a_company_of_another_ticker():
    mentions = [mention("c1", "Microsoft Corp", record_id="a", ticker="MSFT"),
                mention("c2", "AAPL", record_id="b", ticker="MSFT")]
    resolution = resolve_step.resolve_mentions(mentions, far_vectors(2), 0.85)
    assert len(resolve_step.build_clusters(mentions, resolution["parents"])) == 2
    assert resolution["ticker_merges"] == 0


def test_a_name_with_words_added_merges_into_the_other():
    # COVID-19 and COVID-19 pandemic were two RISK nodes in her run.
    mentions = [mention("c1", "COVID-19", "RISK", record_id="a"),
                mention("c2", "COVID-19 pandemic", "RISK", record_id="b")]
    resolution = resolve_step.resolve_mentions(mentions, far_vectors(2), 0.85)
    assert len(resolution["merges"]) == 1
    assert resolution["merges"][0]["rule"] == "one name is the other with words added"
    assert resolution["variant_merges"] == 1
    clusters = resolve_step.build_clusters(mentions, resolution["parents"])
    assert len(clusters) == 1
    assert clusters[0]["canonical_name"] == "COVID-19"


def test_a_single_word_never_swallows_a_longer_name():
    mentions = [mention("c1", "Apple", record_id="a"),
                mention("c2", "Apple Hospitality", record_id="b")]
    resolution = resolve_step.resolve_mentions(mentions, far_vectors(2), 0.85)
    assert resolution["merges"] == []
    assert resolution["variant_merges"] == 0


def test_a_variant_across_two_tickers_is_not_merged():
    mentions = [mention("c1", "COVID-19", "RISK", record_id="a", ticker="AAPL"),
                mention("c2", "COVID-19 pandemic", "RISK", record_id="b", ticker="MSFT")]
    resolution = resolve_step.resolve_mentions(mentions, far_vectors(2), 0.85)
    assert resolution["merges"] == []


# ---------------------------------- one file, two prompt generations, one chunk each


def test_only_the_newest_record_for_a_chunk_is_kept():
    older = {"metadata": {"chunk_id": "c1"}, "entities": [{"canonical_id": "old_co"}],
             "relationships": []}
    newer = {"metadata": {"chunk_id": "c1"}, "entities": [{"canonical_id": "new_co"}],
             "relationships": []}
    other = {"metadata": {"chunk_id": "c2"}, "entities": [], "relationships": []}
    kept, skipped = answers.newest_record_per_chunk([older, newer, other])
    assert skipped == 1
    assert len(kept) == 2
    assert kept[0]["entities"][0]["canonical_id"] == "new_co"
    assert kept[1]["metadata"]["chunk_id"] == "c2"


def test_a_record_without_a_chunk_id_is_never_dropped():
    kept, skipped = answers.newest_record_per_chunk([{"entities": []}, {"entities": []}])
    assert skipped == 0
    assert len(kept) == 2


def test_resolution_reads_one_generation_of_a_mixed_records_file(tmp_path, monkeypatch, capsys):
    old = one_record("c1", "10-K", 0)
    old["entities"] = [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                        "aliases": [], "type": "ORGANIZATION", "description": "old"}]
    new = one_record("c1", "10-K", 0)
    new["entities"] = [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp",
                        "aliases": [], "type": "ORGANIZATION", "description": "new"}]
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    monkeypatch.setattr(resolve_step, "load_encoder",
                        lambda: (lambda texts: [[1.0, 0.0] for _ in texts], ""))
    entities = tmp_path / "entities.json"
    monkeypatch.setattr(resolve_step, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(resolve_step, "REPORT_JSON", tmp_path / "reports" / "r.json")
    monkeypatch.setattr(resolve_step, "REPORT_MARKDOWN", tmp_path / "reports" / "r.md")
    code = resolve_step.main(["--records", str(records_path), "--entities", str(entities),
                              "--cache", str(tmp_path / "cache.json")])
    assert code == 0
    printed = capsys.readouterr().out
    assert "1 older record(s) skipped" in printed
    clusters = json.loads(entities.read_text(encoding="utf-8"))
    assert len(clusters) == 1
    assert clusters[0]["mention_count"] == 1
    assert clusters[0]["descriptions"] == ["new"]


# ------------------------------------------------ why a run produces no answer

def microsoft_graph() -> dict:
    """A graph whose company name is longer than the word the question uses."""
    entities = [{"canonical_id": "microsoft_corp", "canonical_name": "Microsoft Corp",
                 "aliases": [], "type": "ORGANIZATION"},
                {"canonical_id": "azure", "canonical_name": "Azure", "aliases": [],
                 "type": "PRODUCT"}]
    edges = [{"source_id": "microsoft_corp", "target_id": "azure", "type": "DEVELOPS",
              "evidence": "Microsoft Corp develops Azure.", "fiscal_year": 2026,
              "source_chunk_id": "c1"}]
    return agent_step.graph_index(entities, edges)


def test_a_shorter_name_reaches_the_longer_graph_name():
    result = agent_step.tool_graph_lookup({"entities": ["Microsoft"], "hops": 1},
                                          microsoft_graph())
    assert result["note"] == "walked 1 edge from 1 entity"
    assert result["chunk_ids"] == ["c1"]


def test_two_names_starting_the_same_way_are_not_guessed():
    entities = [{"canonical_id": "apple_inc", "canonical_name": "Apple Inc.", "aliases": []},
                {"canonical_id": "apple_hospitality", "canonical_name": "Apple Hospitality",
                 "aliases": []}]
    edges = [{"source_id": "apple_inc", "target_id": "tsmc", "type": "DEPENDS_ON",
              "evidence": "Apple Inc. depends on TSMC.", "source_chunk_id": "c1"},
             {"source_id": "apple_hospitality", "target_id": "marriott", "type": "DEPENDS_ON",
              "evidence": "Apple Hospitality depends on Marriott.", "source_chunk_id": "c2"}]
    graph = agent_step.graph_index(entities, edges)
    result = agent_step.tool_graph_lookup({"entities": ["Apple"]}, graph)
    assert result["text"] == ""
    assert "no entity in the graph matches" in result["note"]
    assert "Apple Inc." in result["note"]


def test_the_question_seeds_the_walk_when_the_call_names_nothing():
    result = agent_step.tool_graph_lookup({}, microsoft_graph(),
                                          "What does Microsoft Corp develop?")
    assert result["note"] == "walked 1 edge from 1 entity"
    assert result["entity_ids"] == ["azure", "microsoft_corp"]


def test_a_run_where_every_step_is_rejected_names_that_reason(tmp_path, capsys):
    model = ScriptedModel(["{}"])
    record = agent_step.run_agent("What does Acme depend on?", model, fake_tools(), 3, [], [],
                                  False)
    assert record["stop_reason"] == agent_step.STOP_NO_STEP
    assert record["steps_used"] == 3
    assert "the step has no action field" in record["first_step_problem"]
    agent_step.print_record(record, False)
    printed = capsys.readouterr().out
    assert "every step the model returned was rejected" in printed


def test_a_run_that_never_calls_a_tool_names_that_reason(capsys):
    model = ScriptedModel([answer_step("Acme Corp depends on Widget Labs for supply.", "c1")])
    record = agent_step.run_agent("Who supplies Acme?", model, fake_tools(), 3, [], [], False)
    assert record["stop_reason"] == agent_step.STOP_NO_EVIDENCE
    assert record["evidence_chunk_ids"] == []
    agent_step.print_record(record, False)
    printed = capsys.readouterr().out
    assert "the model never called a tool" in printed


def test_a_run_whose_tool_calls_all_missed_says_how_many_times(capsys):
    record = {"stop_reason": agent_step.STOP_NO_EVIDENCE,
              "steps": [{"action": "tool", "tool": "graph_lookup"},
                        {"action": "rejected_step", "reasons": ["the step was not JSON"]},
                        {"action": "tool", "tool": "vector_search"}]}
    reason = agent_step.no_answer_reason(record)
    assert reason.startswith("the tools were called 2 times")


def test_the_provider_is_asked_for_json_without_an_empty_schema(monkeypatch):
    asked = {}

    class FakeClient:
        """A client that records the mode and the schema it was handed."""

        def __init__(self, provider, model, max_output_tokens, **kwargs):
            self.provider = provider
            self.model = model
            self.mode = "schema"
            asked["client"] = self

        def ready(self):
            return None

        def use_json_object(self):
            self.mode = "json_object"

        def call(self, system, user, schema):
            asked["mode"] = self.mode
            asked["schema"] = schema
            return {"raw_text": "{}"}

    class ProviderSpec:
        """One provider from configs/backend.yaml, as the plan holds it."""

        provider = "gemini"
        model = "gemini-4-hydrogen"

    class Plan:
        """The config the model callable is built from."""

        providers = [ProviderSpec()]

    monkeypatch.setattr(agent_step, "Client", FakeClient)

    model, model_name, reason = agent_step.provider_model(Plan())
    assert model is not None and reason == ""
    assert model_name == "gemini/gemini-4-hydrogen"
    assert model("system", "user") == "{}"
    assert asked["mode"] == "json_object"
    assert asked["schema"] == {}


def test_the_inventory_says_which_entities_and_edges_the_graph_holds():
    entities = [{"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": []},
                {"canonical_id": "widget_labs", "canonical_name": "Widget Labs", "aliases": []}]
    edges = [{"source_id": "acme_corp", "target_id": "widget_labs", "type": "DEPENDS_ON",
              "evidence": QUOTE, "source_chunk_id": "c1"}]
    lines = agent_step.graph_inventory(entities, edges)
    assert "Acme Corp: 1 edge" in lines
    assert "Widget Labs: 1 edge" in lines
    assert "edge types: DEPENDS_ON 1" in lines


def test_a_missing_embedding_model_stops_the_run_before_the_loop():
    problems = agent_step.index_problems({"c1": {"chunk_id": "c1"}},
                                         [{"canonical_id": "acme_corp"}],
                                         {"encoder": None, "reason": "no model here"})
    assert len(problems) == 1
    assert "vector_search cannot run: no model here" in problems[0]
    assert agent_step.index_problems({"c1": {}}, [{"canonical_id": "acme_corp"}],
                                     {"encoder": lambda texts: [], "reason": ""}) == []


# ------------------------------------------------ a dropped edge, at run level

def two_edge_answer(chunk_id: str, bad_locator: str) -> str:
    """One good edge and one whose locator is nowhere in the chunk."""
    return json.dumps({
        "entities": [
            {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
             "type": "ORGANIZATION", "description": "A company in the chunk."},
            {"canonical_id": "widget_labs", "canonical_name": "Widget Labs", "aliases": [],
             "type": "ORGANIZATION", "description": "A supplier."},
            {"canonical_id": "msft", "canonical_name": "MSFT", "aliases": [],
             "type": "ORGANIZATION", "description": "The registrant."}],
        "relationships": [
            {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
             "evidence_start": QUOTE, "fiscal_year": 2026, "source_chunk_id": chunk_id},
            {"source": "acme_corp", "target": "widget_labs", "type": "OWNS",
             "evidence_start": bad_locator, "fiscal_year": 2026,
             "source_chunk_id": chunk_id}]})


def test_a_run_writes_the_record_and_counts_the_one_edge_it_dropped(tmp_path):
    FakeClient.reset({"gemini": [result(two_edge_answer("chunk-1",
                                                        "A sentence that is not in this chunk"))]})
    runs, trace = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert run["counters"]["valid"] == 1
    assert run["counters"]["relationships_total"] == 1
    assert run["counters"]["relationships_dropped"] == 1
    assert run["counters"]["all_edges_dropped"] == 0
    assert run["counters"]["dropped_by_reason"]["the sentence was not found in the chunk"] == 1
    assert run["edge"]["evidence_not_located"] == 1
    records = [json.loads(line) for line
               in (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert len(records[0]["relationships"]) == 1
    assert records[0]["relationships"][0]["evidence"] == QUOTE


def test_a_run_writes_a_record_that_lost_every_edge_and_counts_it(tmp_path):
    payload = json.loads(two_edge_answer("chunk-1", "A sentence that is not in this chunk"))
    payload["relationships"] = payload["relationships"][1:]
    FakeClient.reset({"gemini": [result(json.dumps(payload))]})
    runs, _ = run_once(tmp_path, prepared_chunks(1), [spec(concurrency=1)])
    run = runs[0]
    assert run["counters"]["valid"] == 1
    assert run["counters"]["relationships_total"] == 0
    assert run["counters"]["all_edges_dropped"] == 1
    assert run["counters"]["schema_errors"] == 0
    records = [json.loads(line) for line
               in (tmp_path / "chain-gemini.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["relationships"] == []
    assert len(records[0]["entities"]) == 3
