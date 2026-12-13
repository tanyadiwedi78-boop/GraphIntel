"""Offline tests for the numbered extraction phase: select, extract, report."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys

import pytest
from pathlib import Path

from app.extraction.extract_answers import EDGE_CASES
from app.extraction.providers import CallFailure
from app.graph.ontology import load_ontology
from app.extraction import result_cache as cache

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"
ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")
QUOTE = "Acme Corp develops the Widget Engine in its labs."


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


def chunk(chunk_id: str, ticker: str = "MSFT", form: str = "10-K") -> dict:
    """One chunk with the quote a valid answer must carry."""
    return {"chunk_id": chunk_id, "text": QUOTE + " This is " + chunk_id + ".",
            "ticker": ticker, "form": form, "period": "2026-06-30", "item_id": "1",
            "filed": "2026-07-29", "est_tokens": 20, "accession": "0000000001-26-000001"}


def chunks(count: int = 2) -> list:
    return [chunk("chunk-" + str(number)) for number in range(1, count + 1)]


def valid_answer(chunk_id: str) -> str:
    """A valid extraction answer for one chunk, with the mention_text the schema now asks for."""
    return json.dumps({
        "entities": [
            {"canonical_name": "Acme Corp", "entity_type": "Company", "aliases": [],
             "description": "A company.", "source_chunk_id": chunk_id, "confidence": 0.9,
             "evidence": QUOTE, "mention_text": "Acme Corp"},
            {"canonical_name": "Widget Engine", "entity_type": "Technology", "aliases": [],
             "description": "A technology.", "source_chunk_id": chunk_id, "confidence": 0.9,
             "evidence": QUOTE, "mention_text": "Widget Engine"}],
        "relationships": [
            {"source_entity": "Acme Corp", "target_entity": "Widget Engine",
             "relationship_type": "DEVELOPS", "source_chunk_id": chunk_id,
             "confidence": 0.9, "evidence": QUOTE}]})


def good_result(text: str, prompt_tokens: int = 100, completion_tokens: int = 50) -> dict:
    """What JSONProvider.call returns for a usable answer."""
    return {"raw_envelope": "{}", "raw_text": text, "http_status": 200,
            "outcome": "returned", "request_seconds": 0.01,
            "usage": {"promptTokenCount": prompt_tokens,
                      "candidatesTokenCount": completion_tokens}}


class FakeClient:
    """A provider client with a scripted answer per call, and a count of the calls."""

    def __init__(self, steps: list, ready_error: str = ""):
        self.steps = steps
        self.ready_error = ready_error
        self.calls = 0
        self.prompts: list = []
        self.schemas: list = []

    def ready(self) -> None:
        if self.ready_error:
            raise ValueError(self.ready_error)

    def call(self, prompt: str, schema: dict) -> dict:
        self.calls = self.calls + 1
        self.prompts.append(prompt)
        self.schemas.append(json.dumps(schema, sort_keys=True))
        step = self.steps[min(self.calls - 1, len(self.steps) - 1)]
        if isinstance(step, CallFailure):
            raise step
        return step


def spec(name: str, model: str = "", daily_cap: int = None) -> dict:
    """One provider spec, paced fast so a test does not sleep."""
    return {"provider": name, "model": model or (name + "-model"), "max_output_tokens": 100,
            "rpm": 60000, "tpm": None, "daily_request_cap": daily_cap}


def answers(chunk_list: list, prompt_tokens: int = 100) -> list:
    return [good_result(valid_answer(item["chunk_id"]), prompt_tokens) for item in chunk_list]


SETTINGS = {"schema_version": "schema-test", "section_aware": True, "batch_size": 1,
            "attempts": 1}


def run_one(spec_row, client, chunk_list, store, settings: dict = None, resumed: bool = False):
    return asyncio.run(extract_step.run_provider(spec_row, chunk_list, ONTOLOGY, store, "run-1",
                                                 1, settings or SETTINGS, resumed, client))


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
    assert "cannot say why a filing is in the corpus" in manifest["note"]


def test_selection_leaves_the_source_file_alone(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(chunk("c1")) + "\n")
    before = source.read_bytes()
    monkeypatch.setattr(select_step, "DATA_DIR", tmp_path / "out")
    monkeypatch.setattr(select_step, "CHUNKS_PATH", tmp_path / "out" / "chunks.jsonl")
    monkeypatch.setattr(select_step, "MANIFEST_PATH", tmp_path / "out" / "manifest.json")
    assert select_step.main(["--chunks", str(source)]) == 0
    assert source.read_bytes() == before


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
             "result_cache.py")
    for name in names:
        text = (EXTRACTION_DIR / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            assert not stripped.startswith("from pipeline"), name + ": " + stripped
            assert not stripped.startswith("import pipeline"), name + ": " + stripped
            assert "pipeline/01b" not in stripped, name + ": " + stripped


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


def test_selection_rules_match_stage_01b_on_the_same_file(tmp_path):
    """The extraction phase keeps its own copy of the rules; this is what stops a drift."""
    stage_path = REPO_ROOT / "pipeline" / "01b_select_existing.py"
    if not stage_path.exists():
        pytest.skip("pipeline/ is not on this checkout, which is the case these rules allow")
    stage = load_module("01b_select_existing", stage_path)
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
        for name in ("rows_read", "kept_by_form", "dropped_other_form",
                     "dropped_missing_form", "kept_by_ticker", "kept_by_year",
                     "dropped_by_cap"):
            assert mine["counts"][name] == theirs["counts"][name], name
        assert mine["filings"] == theirs["filings"]


# ---------------------------------------------------------------- step 02

def test_one_provider_failing_leaves_the_other_two_intact(tmp_path):
    chunk_list = chunks()
    store = cache.FileStore(tmp_path / "cache.jsonl")
    good_one = FakeClient(answers(chunk_list))
    broken = FakeClient([CallFailure("http_failure", 500, message="no")])
    good_two = FakeClient(answers(chunk_list))
    first = run_one(spec("gemini"), good_one, chunk_list, store)
    second = run_one(spec("groq"), broken, chunk_list, store)
    third = run_one(spec("openrouter"), good_two, chunk_list, store)
    assert first["counters"]["valid"] == 2
    assert third["counters"]["valid"] == 2
    assert second["counters"]["valid"] == 0
    assert second["counters"]["failed"] == 2
    assert second["edge"]["provider_down"] == 1
    assert second["status"] == "stopped: every attempt failed"


def test_a_malformed_json_answer_is_counted_not_raised(tmp_path):
    run = run_one(spec("gemini"), FakeClient([good_result("not json")]), chunks(1),
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert run["counters"]["schema_errors"] == 1
    assert run["edge"]["malformed_json"] == 1
    assert run["counters"]["by_reason"]


def test_the_cache_prevents_a_second_call_and_counts_the_reuse(tmp_path):
    chunk_list = chunks()
    store = cache.FileStore(tmp_path / "cache.jsonl")
    first = FakeClient(answers(chunk_list))
    run_one(spec("gemini"), first, chunk_list, store)
    assert first.calls == 2
    second = FakeClient([CallFailure("http_failure", 500)])
    run = run_one(spec("gemini"), second, chunk_list, store)
    assert second.calls == 0
    assert run["counters"]["reused"] == 2
    assert run["counters"]["valid"] == 2
    assert run["edge"]["cache_hit"] == 2


def test_the_cache_key_names_the_chunk_the_model_and_the_prompt_version(monkeypatch):
    one = extract_step.result_key(chunk("chunk-1"), "gemini-model")
    two = extract_step.result_key(chunk("chunk-1"), "gemini-model")
    other_model = extract_step.result_key(chunk("chunk-1"), "groq-model")
    other_chunk = extract_step.result_key(chunk("chunk-2"), "gemini-model")
    assert one == two
    assert len({one, other_model, other_chunk}) == 3
    assert one.startswith("extractionphase:result:")
    monkeypatch.setattr(extract_step, "PROMPT_VERSION", "another-prompt-version")
    assert extract_step.result_key(chunk("chunk-1"), "gemini-model") != one


def test_a_refusal_slows_the_provider_and_the_wait_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_step, "BASE_BACKOFF_SECONDS", 0.0)
    refused = FakeClient([CallFailure("http_failure", 429, retry_after=0,
                                      message="rate limited")])
    run = run_one(spec("gemini"), refused, chunks(1), cache.FileStore(tmp_path / "c.jsonl"))
    assert run["counters"]["refusals"] == 1
    assert run["slowdown"] == 2.0
    assert run["pacer"].rpm < 60000
    assert run["edge"]["rate_limit_failed"] == 1
    assert run["counters"]["by_kind"] == {"rate_limit": 1}


def test_the_daily_cap_stops_the_provider_with_a_reason(tmp_path):
    chunk_list = chunks(3)
    client = FakeClient(answers(chunk_list))
    run = run_one(spec("gemini", daily_cap=1), client, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert run["edge"]["daily_cap"] >= 1
    assert run["status"].startswith("stopped: daily request cap")
    assert client.calls == 1


def test_a_rejected_model_disables_that_provider_only(tmp_path):
    chunk_list = chunks(2)
    client = FakeClient([CallFailure("http_failure", 404, message="no such model")])
    run = run_one(spec("gemini"), client, chunk_list, cache.FileStore(tmp_path / "c.jsonl"))
    assert run["edge"]["model_rejected"] == 1
    assert client.calls == 1
    other = FakeClient(answers(chunk_list))
    second = run_one(spec("groq"), other, chunk_list, cache.FileStore(tmp_path / "d.jsonl"))
    assert second["counters"]["valid"] == 2


def test_every_record_carries_the_attached_metadata(tmp_path):
    chunk_list = [chunk("chunk-1")]
    run = run_one(spec("gemini"), FakeClient([good_result(valid_answer("chunk-1"))]), chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    row = run["records"][0]
    for field in ("company", "form", "period", "section", "chunk_id", "provider",
                  "requested_model", "served_model", "input_tokens", "output_tokens",
                  "latency_seconds", "run_id", "cache_key", "prompt_version", "schema_version",
                  "extracted_at", "mode", "mention_texts"):
        assert field in row
    assert row["company"] == "MSFT"
    assert row["mode"] == "single"
    assert row["mention_texts"] == ["Acme Corp", "Widget Engine"]


def test_a_resumed_run_is_counted(tmp_path):
    run = run_one(spec("gemini"), FakeClient(answers(chunks(1))), chunks(1),
                  cache.FileStore(tmp_path / "cache.jsonl"), resumed=True)
    assert run["edge"]["resumed_run"] == 1


def test_a_missing_mention_text_counts_a_mention_error(tmp_path):
    answer = json.loads(valid_answer("chunk-1"))
    for entity in answer["entities"]:
        del entity[extract_step.MENTION_FIELD]
    run = run_one(spec("gemini"), FakeClient([good_result(json.dumps(answer))]), chunks(1),
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert run["counters"]["mention_errors"] == 1
    assert run["counters"]["valid"] == 0


def test_all_providers_get_the_identical_prompt_and_schema(tmp_path):
    chunk_list = chunks(1)
    clients = {}
    for name in ("gemini", "groq", "openrouter"):
        clients[name] = FakeClient(answers(chunk_list))
    for name in clients:
        run_one(spec(name), clients[name], chunk_list, cache.FileStore(tmp_path / (name + ".jsonl")))
    prompts = {client.prompts[0] for client in clients.values()}
    schemas = {client.schemas[0] for client in clients.values()}
    assert len(prompts) == 1
    assert len(schemas) == 1
    assert extract_step.MENTION_INSTRUCTIONS.strip() in prompts.pop()
    assert extract_step.MENTION_FIELD in schemas.pop()


def test_the_schema_sent_adds_only_mention_text():
    shared = extract_step.common_schema(ONTOLOGY)
    extended = extract_step.extended_schema(ONTOLOGY)
    assert set(extended["$defs"]["EntityExtraction"]["properties"]) - \
        set(shared["$defs"]["EntityExtraction"]["properties"]) == {extract_step.MENTION_FIELD}
    assert shared["$defs"]["RelationshipExtraction"] == \
        extended["$defs"]["RelationshipExtraction"]


# ---------------------------------------------------------------- batching

def batch_answer(chunk_list: list) -> str:
    """One batch answer: a results list, one entry per chunk."""
    results = []
    for item in chunk_list:
        payload = json.loads(valid_answer(item["chunk_id"]))
        payload["source_chunk_id"] = item["chunk_id"]
        results.append(payload)
    return json.dumps({"results": results})


def test_batching_sends_one_request_for_two_chunks_and_keeps_the_modes_apart(tmp_path):
    chunk_list = chunks(2)
    client = FakeClient([good_result(batch_answer(chunk_list), 300, 120)])
    settings = dict(SETTINGS, batch_size=2)
    run = run_one(spec("gemini"), client, chunk_list, cache.FileStore(tmp_path / "c.jsonl"),
                  settings)
    assert client.calls == 1
    assert run["counters"]["batches"] == 1
    assert run["counters"]["batch_chunks"] == 2
    assert run["counters"]["valid"] == 2
    assert run["counters"]["by_mode"]["batch"]["valid"] == 2
    assert run["counters"]["by_mode"]["single"]["valid"] == 0
    assert run["counters"]["by_mode"]["batch"]["input_tokens"] == 300


def test_a_partial_batch_falls_back_to_the_single_path(tmp_path):
    chunk_list = chunks(2)
    answered = dict(json.loads(valid_answer("chunk-1")), source_chunk_id="chunk-1")
    partial = json.dumps({"results": [answered]})
    client = FakeClient([good_result(partial), good_result(valid_answer("chunk-2"))])
    settings = dict(SETTINGS, batch_size=2)
    run = run_one(spec("gemini"), client, chunk_list, cache.FileStore(tmp_path / "c.jsonl"),
                  settings)
    assert run["edge"]["partial_batch"] == 1
    assert client.calls == 2
    assert run["counters"]["valid"] == 2
    assert run["counters"]["by_mode"]["single"]["valid"] == 1
    assert run["counters"]["by_mode"]["batch"]["valid"] == 1


def test_a_duplicate_result_and_an_unknown_chunk_are_counted(tmp_path):
    chunk_list = chunks(2)
    payload = dict(json.loads(valid_answer("chunk-1")), source_chunk_id="chunk-1")
    unknown = dict(payload, source_chunk_id="chunk-999")
    body = json.dumps({"results": [payload, payload, unknown]})
    client = FakeClient([good_result(body), good_result(valid_answer("chunk-2"))])
    settings = dict(SETTINGS, batch_size=2)
    run = run_one(spec("gemini"), client, chunk_list, cache.FileStore(tmp_path / "c.jsonl"),
                  settings)
    assert run["edge"]["duplicate_result"] == 1
    assert run["edge"]["unknown_chunk_id"] == 1


# ---------------------------------------------------------------- step 03

def report_state(providers: list, edge: dict = None, batch_size: int = 1) -> dict:
    return {"run_id": "run-1", "chunks": 2,
            "settings": {"batch_size": batch_size, "schema_version": "s"},
            "selection": {"source": {"path": "p", "bytes": 1, "sha256": "x"},
                          "filters": {"tickers": [], "years": [], "max_chunks": 0},
                          "counts": {"chunks_selected": 2}, "by_ticker": {"MSFT": 2}},
            "providers": providers, "edge_cases": edge or {}}


def provider_row(name: str = "gemini") -> dict:
    return {"provider": name, "model": name + "-model", "status": "ran", "chunks": 2,
            "attempted": 2, "cached": 0, "reused": 0, "valid": 2, "schema_errors": 0,
            "mention_errors": 0, "empty": 0, "retried": 0, "failed": 0, "refusals": 0,
            "waited_seconds": 0.0, "input_tokens": 200, "output_tokens": 100,
            "wall_seconds": 0.5, "batches": 0, "success_rate": 1.0,
            "schema_error_rate": 0.0, "schema_errors_by_reason": {}, "failed_by_kind": {},
            "by_mode": {"single": {"attempted": 2, "valid": 2, "schema_errors": 0,
                                   "input_tokens": 200, "output_tokens": 100},
                        "batch": {"attempted": 0, "valid": 0, "schema_errors": 0,
                                  "input_tokens": 0, "output_tokens": 0}}}


def test_the_report_leads_with_the_six_numbers():
    report = report_step.build_report(report_state([provider_row()], {"cache_hit": 3}), 2)
    lead = report["lead"]
    assert lead["chunks_selected"] == 2
    assert lead["chunks_extracted"] == 2
    assert lead["chunks_reused"] == 0
    assert lead["schema_error_rate"] == 0.0
    assert lead["rate_limit_failures"] == 0
    assert lead["input_tokens"] == 200
    assert lead["output_tokens"] == 100
    markdown = report_step.markdown_report(report, 10)
    assert "| chunks selected | 2 |" in markdown
    assert "| chunks reused from cache | 0 |" in markdown
    assert "| schema error rate | 0.0 |" in markdown


def test_the_report_has_one_row_per_provider_with_identical_columns():
    report = report_step.build_report(
        report_state([provider_row("gemini"), provider_row("groq"), provider_row("openrouter")]),
        6)
    assert len(report["providers"]) == 3
    for row in report["providers"]:
        for column in report_step.PROVIDER_COLUMNS:
            assert column in row
    markdown = report_step.markdown_report(report, 10)
    assert "| groq |" in markdown


def test_the_batching_split_only_appears_when_batching_was_on():
    without = report_step.build_report(report_state([provider_row()]), 2)
    assert without["batching"]["enabled"] is False
    assert "Batching was on" not in report_step.markdown_report(without, 10)
    with_batch = report_step.build_report(report_state([provider_row()], batch_size=2), 2)
    assert with_batch["batching"]["enabled"] is True
    markdown = report_step.markdown_report(with_batch, 10)
    assert "Batching was on with batch size 2" in markdown
    assert "| gemini | batch |" in markdown


def test_every_edge_case_is_reported_with_an_outcome():
    state = report_state([provider_row()], {"cache_hit": 4, "daily_cap": 1})
    report = report_step.build_report(state, 2)
    cases = {row["case"]: row for row in report["edge_cases"]}
    for name in EDGE_CASES:
        assert name in cases
        assert cases[name]["outcome"]
    assert cases["cache_hit"]["count"] == 4
    assert cases["daily_cap"]["count"] == 1
    markdown = report_step.markdown_report(report, 10)
    assert "| cache_hit | 4 |" in markdown


def test_the_report_refuses_to_run_without_a_run_state(tmp_path, monkeypatch):
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", tmp_path / "absent.json")
    assert report_step.main([]) == 1


def test_the_report_writes_both_files_from_a_run_state(tmp_path, monkeypatch):
    state = report_state([provider_row("gemini"), provider_row("groq")], {"cache_hit": 1},
                         batch_size=2)
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(report_step, "RUN_STATE_PATH", state_path)
    monkeypatch.setattr(report_step, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(report_step, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report_step, "REPORT_JSON", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(report_step, "REPORT_MARKDOWN", tmp_path / "reports" / "report.md")
    assert report_step.main([]) == 0
    written = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert written["lead"]["chunks_selected"] == 2
    assert len(written["providers"]) == 2
    assert "| chunks selected | 2 |" in (tmp_path / "reports" / "report.md").read_text(
        encoding="utf-8")


def test_extract_refuses_to_call_anything_before_live_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_step, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(extract_step, "RECORDS_PATH", tmp_path / "records.jsonl")
    monkeypatch.setattr(extract_step, "RUN_STATE_PATH", tmp_path / "run_state.json")
    assert extract_step.main([]) == 2
    assert not (tmp_path / "records.jsonl").exists()
