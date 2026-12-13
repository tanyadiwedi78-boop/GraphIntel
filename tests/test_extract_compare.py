"""Offline tests for scripts/extract_compare.py: three providers, no network."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from app.extraction.providers import CallFailure
from app.graph.ontology import load_ontology
from pipeline import cache, support
from tests.pipeline_stage_loader import REPO_ROOT

QUOTE = "Acme Corp develops the Widget Engine in its labs."


def load_script(name: str):
    """Import scripts/<name> by path, once per test session."""
    path = REPO_ROOT / "scripts" / name
    module_name = "extract_compare_" + Path(name).stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


stage = load_script("extract_compare.py")
ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")


def chunk(chunk_id: str) -> dict:
    """One chunk with the quote a valid answer must carry."""
    return {"chunk_id": chunk_id, "text": QUOTE + " This is chunk " + chunk_id + "."}


def chunks(count: int = 2) -> list:
    return [chunk("chunk-" + str(number)) for number in range(1, count + 1)]


def valid_answer(chunk_id: str) -> str:
    """A valid extraction answer for one chunk, in the pipeline's own contract."""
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

    def ready(self) -> None:
        if self.ready_error:
            raise ValueError(self.ready_error)

    def call(self, prompt: str, schema: dict) -> dict:
        self.calls = self.calls + 1
        step = self.steps[min(self.calls - 1, len(self.steps) - 1)]
        if isinstance(step, CallFailure):
            raise step
        return step


def spec(name: str, model: str = "") -> dict:
    """One provider spec, paced fast so a test does not sleep."""
    return {"provider": name, "model": model or (name + "-model"), "max_output_tokens": 100,
            "rpm": 60000, "tpm": None}


def answers(chunk_list: list, prompt_tokens: int = 100) -> list:
    return [good_result(valid_answer(item["chunk_id"]), prompt_tokens) for item in chunk_list]


SETTINGS = {"schema_version": "schema-test"}


def run(specs, clients, chunk_list, store, attempts: int = 1):
    return asyncio.run(stage.run_comparison(specs, chunk_list, ONTOLOGY, store, "run-1",
                                            attempts, True, SETTINGS, clients))


def test_one_provider_failing_leaves_the_other_two_intact(tmp_path):
    chunk_list = chunks()
    failing = FakeClient([CallFailure("http_failure", 500, message="server said no")])
    clients = {"gemini": FakeClient(answers(chunk_list)),
               "groq": failing,
               "openrouter": FakeClient(answers(chunk_list))}
    specs = [spec("gemini"), spec("groq"), spec("openrouter")]
    rows, records = run(specs, clients, chunk_list, cache.FileStore(tmp_path / "cache.jsonl"))
    by_name = {row["provider"]: row for row in rows}
    assert by_name["gemini"]["valid"] == 2
    assert by_name["openrouter"]["valid"] == 2
    assert by_name["groq"]["valid"] == 0
    assert by_name["groq"]["failed"] == 2
    assert by_name["groq"]["status"] == "ran"
    assert len(records) == 6


def test_a_malformed_json_answer_is_counted_not_raised(tmp_path):
    chunk_list = chunks(1)
    client = FakeClient([good_result("this is not json")])
    rows, _ = run([spec("gemini")], {"gemini": client}, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    row = rows[0]
    assert row["schema_errors"] == 1
    assert row["valid"] == 0
    assert row["schema_error_rate"] == 1.0
    assert row["schema_errors_by_reason"]


def test_an_unreadable_response_is_counted_as_such(tmp_path):
    chunk_list = chunks(1)
    client = FakeClient([good_result(None)])
    rows, _ = run([spec("gemini")], {"gemini": client}, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert rows[0]["unreadable"] == 1
    assert rows[0]["schema_errors"] == 1


def test_the_cache_prevents_a_second_call(tmp_path):
    chunk_list = chunks()
    store = cache.FileStore(tmp_path / "cache.jsonl")
    first = FakeClient(answers(chunk_list))
    run([spec("gemini")], {"gemini": first}, chunk_list, store)
    assert first.calls == 2
    second = FakeClient([CallFailure("http_failure", 500)])
    rows, _ = run([spec("gemini")], {"gemini": second}, chunk_list, store)
    assert second.calls == 0
    assert rows[0]["cached"] == 2
    assert rows[0]["attempted"] == 0
    assert rows[0]["valid"] == 2


def test_the_same_chunk_and_model_give_the_same_key_and_a_new_model_a_new_key():
    one = stage.result_key(chunk("chunk-1"), "gemini-model")
    two = stage.result_key(chunk("chunk-1"), "gemini-model")
    other = stage.result_key(chunk("chunk-1"), "groq-model")
    assert one == two
    assert one != other
    assert one.startswith("extractcompare:result:")


def test_the_prompt_version_is_part_of_the_key(monkeypatch):
    before = stage.result_key(chunk("chunk-1"), "gemini-model")
    monkeypatch.setattr(stage, "PROMPT_VERSION", "some-other-version")
    after = stage.result_key(chunk("chunk-1"), "gemini-model")
    assert before != after


def test_the_report_has_one_row_per_provider_with_identical_columns(tmp_path):
    chunk_list = chunks()
    specs = [spec("gemini"), spec("groq"), spec("openrouter")]
    clients = {"gemini": FakeClient(answers(chunk_list)),
               "groq": FakeClient([CallFailure("http_failure", 400)]),
               "openrouter": FakeClient(answers(chunk_list))}
    rows, _ = run(specs, clients, chunk_list, cache.FileStore(tmp_path / "cache.jsonl"))
    selected = {"chunks": chunk_list,
                "counts": {"chunks_kept": 2, "rows_read": 2, "kept_by_form": 2,
                           "dropped_other_form": 0, "dropped_missing_form": 0,
                           "kept_by_ticker": 2, "dropped_by_ticker": 0, "kept_by_year": 2,
                           "dropped_by_year": 0, "dropped_by_cap": 0},
                "source": {"path": "data/chunks/chunks.jsonl", "bytes": 10, "sha256": "abc"},
                "filters": {"tickers": [], "years": [], "max_chunks": 2000},
                "by_form": {"10-K": 2}, "by_ticker": {"MSFT": 2}, "filings": []}
    report = stage.build_report(rows, selected, "run-1", {"prompt": "p", "schema": "s",
                                                          "validation": "v"})
    assert len(report["providers"]) == 3
    for row in report["providers"]:
        for column in stage.COLUMNS:
            assert column in row
    markdown = stage.markdown_report(report)
    assert markdown.count("| gemini |") >= 1
    assert "| groq |" in markdown
    assert "| openrouter |" in markdown


def test_a_missing_key_skips_one_provider_and_the_others_still_run(tmp_path):
    chunk_list = chunks(1)
    specs = [spec("gemini"), spec("groq")]
    clients = {"gemini": FakeClient(answers(chunk_list)),
               "groq": FakeClient(answers(chunk_list), ready_error="provider key missing")}
    rows, _ = run(specs, clients, chunk_list, cache.FileStore(tmp_path / "cache.jsonl"))
    by_name = {row["provider"]: row for row in rows}
    assert by_name["gemini"]["valid"] == 1
    assert by_name["groq"]["status"].startswith("skipped")
    assert by_name["groq"]["attempted"] == 0


def test_a_bad_request_is_not_retried_and_a_server_error_is(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "BASE_BACKOFF_SECONDS", 0.0)
    chunk_list = chunks(1)
    bad = FakeClient([CallFailure("http_failure", 400, message="bad request")])
    rows, _ = run([spec("gemini")], {"gemini": bad}, chunk_list,
                  cache.FileStore(tmp_path / "a.jsonl"), attempts=3)
    assert rows[0]["failed"] == 1
    assert rows[0]["retried"] == 0
    assert rows[0]["failed_by_kind"] == {"bad_request": 1}
    assert bad.calls == 1
    server = FakeClient([CallFailure("http_failure", 503, message="unavailable")])
    rows, _ = run([spec("gemini")], {"gemini": server}, chunk_list,
                  cache.FileStore(tmp_path / "b.jsonl"), attempts=2)
    assert rows[0]["failed"] == 1
    assert rows[0]["retried"] == 1
    assert rows[0]["failed_by_kind"] == {"server": 1}
    assert server.calls == 2


def test_an_empty_but_valid_answer_is_counted_apart(tmp_path):
    chunk_list = chunks(1)
    client = FakeClient([good_result(json.dumps({"entities": [], "relationships": []}))])
    rows, _ = run([spec("gemini")], {"gemini": client}, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert rows[0]["valid"] == 1
    assert rows[0]["empty"] == 1


def test_tokens_are_summed_per_provider(tmp_path):
    chunk_list = chunks(2)
    client = FakeClient(answers(chunk_list, prompt_tokens=120))
    rows, _ = run([spec("gemini")], {"gemini": client}, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert rows[0]["input_tokens"] == 240
    assert rows[0]["output_tokens"] == 100


def test_the_selection_reuses_stage_01b_rules(tmp_path):
    rows = [{"chunk_id": "c1", "ticker": "MSFT", "form": "10-K", "filed": "2026-07-29",
             "text": QUOTE, "est_tokens": 10, "accession": "a", "period": "2026-06-30"},
            {"chunk_id": "c2", "ticker": "MSFT", "form": "10-Q", "filed": "2026-04-30",
             "text": QUOTE, "est_tokens": 10, "accession": "b", "period": "2026-03-31"},
            {"chunk_id": "c3", "ticker": "NVDA", "form": "8-K", "filed": "2026-02-25",
             "text": QUOTE, "est_tokens": 10, "accession": "c", "period": "2026-02-20"}]
    path = tmp_path / "chunks.jsonl"
    support.write_jsonl(path, rows)
    args = stage.parse_args(["--chunks", str(path), "--tickers", "MSFT,NVDA", "--max-chunks", "1"])
    selection = stage.load_selection_stage()
    selected = stage.select_chunks(selection, args)
    assert selected["counts"]["rows_read"] == 3
    assert selected["counts"]["kept_by_form"] == 2
    assert selected["counts"]["dropped_other_form"] == 1
    assert selected["counts"]["chunks_kept"] == 1
    assert selected["counts"]["dropped_by_cap"] == 1


def test_the_method_settings_name_the_shared_imports():
    args = stage.parse_args([])
    assert args.max_chunks == stage.TARGET_MAX_CHUNKS
    assert args.providers == "gemini,groq,openrouter"


def test_a_provider_missing_from_the_config_is_skipped():
    class Plan:
        providers = []

    assert stage.provider_specs(Plan(), ["gemini"]) == []


def test_the_cache_key_is_a_sha256_over_text_prompt_and_model():
    key = stage.result_key(chunk("chunk-1"), "gemini-model")
    body = key.replace("extractcompare:result:", "")
    assert len(body) == 64
    assert int(body, 16) >= 0


def test_the_schema_sent_adds_only_mention_text_to_the_shared_one():
    shared = stage.common_schema(ONTOLOGY)
    extended = stage.extended_schema(ONTOLOGY)
    shared_fields = set(shared["$defs"]["EntityExtraction"]["properties"])
    extended_fields = set(extended["$defs"]["EntityExtraction"]["properties"])
    assert extended_fields - shared_fields == {stage.MENTION_FIELD}
    assert stage.MENTION_FIELD in extended["$defs"]["EntityExtraction"]["required"]
    assert shared["$defs"]["RelationshipExtraction"] == \
        extended["$defs"]["RelationshipExtraction"]
    assert "evidence" in shared["$defs"]["RelationshipExtraction"]["properties"]
    assert "confidence" in shared["$defs"]["EntityExtraction"]["properties"]


def test_the_prompt_starts_from_the_shared_builder_and_asks_for_mention_text():
    shared = stage.build_prompt(chunk("chunk-1"), ONTOLOGY, section_aware=True)
    extended = stage.extended_prompt(chunk("chunk-1"), ONTOLOGY, True)
    assert extended.startswith(shared)
    assert stage.MENTION_INSTRUCTIONS.strip() in extended


def test_an_answer_without_mention_text_counts_a_mention_error(tmp_path):
    chunk_list = chunks(1)
    answer = json.loads(valid_answer("chunk-1"))
    for entity in answer["entities"]:
        del entity[stage.MENTION_FIELD]
    client = FakeClient([good_result(json.dumps(answer))])
    rows, records = run([spec("gemini")], {"gemini": client}, chunk_list,
                        cache.FileStore(tmp_path / "cache.jsonl"))
    assert rows[0]["mention_errors"] == 1
    assert rows[0]["schema_errors"] == 1
    assert rows[0]["valid"] == 0
    assert records[0]["accepted"] is False


def test_a_mention_text_that_is_not_in_the_chunk_counts_a_mention_error(tmp_path):
    chunk_list = chunks(1)
    answer = json.loads(valid_answer("chunk-1"))
    answer["entities"][0][stage.MENTION_FIELD] = "Acme Corporation Holdings"
    client = FakeClient([good_result(json.dumps(answer))])
    rows, _ = run([spec("gemini")], {"gemini": client}, chunk_list,
                  cache.FileStore(tmp_path / "cache.jsonl"))
    assert rows[0]["mention_errors"] == 1
    assert any("not in the chunk" in reason for reason in rows[0]["schema_errors_by_reason"])


def test_every_record_carries_the_attached_metadata(tmp_path):
    chunk_list = [dict(chunk("chunk-1"), ticker="MSFT", form="10-K", period="2026-06-30",
                       item_id="1")]
    client = FakeClient([good_result(valid_answer("chunk-1"))])
    _, records = run([spec("gemini")], {"gemini": client}, chunk_list,
                     cache.FileStore(tmp_path / "cache.jsonl"))
    row = records[0]
    for field in ("company", "form", "period", "section", "chunk_id", "provider",
                  "requested_model", "served_model", "input_tokens", "output_tokens",
                  "latency_seconds", "run_id", "cache_key", "prompt_version", "schema_version",
                  "extracted_at"):
        assert field in row
    assert row["company"] == "Microsoft"
    assert row["form"] == "10-K"
    assert row["section"] == "1"
    assert row["run_id"] == "run-1"
    assert row["mention_texts"] == ["Acme Corp", "Widget Engine"]


def test_the_served_model_comes_from_the_provider_when_it_says_so():
    gemini = {"raw_envelope": json.dumps({"modelVersion": "gemini-4-hydrogen-001"})}
    other = {"raw_envelope": json.dumps({"model": "vendor/served:free"})}
    quiet = {"raw_envelope": "{}"}
    assert stage.served_model_of(gemini, "asked") == "gemini-4-hydrogen-001"
    assert stage.served_model_of(other, "asked") == "vendor/served:free"
    assert stage.served_model_of(quiet, "asked") == "asked"
    assert stage.served_model_of({"raw_envelope": "not json"}, "asked") == "asked"


def test_the_report_says_what_is_attached_and_what_the_model_produces():
    selected = {"chunks": [], "counts": {"chunks_kept": 0, "rows_read": 0, "kept_by_form": 0,
                                         "dropped_other_form": 0, "dropped_missing_form": 0,
                                         "kept_by_ticker": 0, "dropped_by_ticker": 0,
                                         "kept_by_year": 0, "dropped_by_year": 0,
                                         "dropped_by_cap": 0},
                "source": {"path": "p", "bytes": 0, "sha256": "s"},
                "filters": {"tickers": [], "years": [], "max_chunks": 0},
                "by_form": {}, "by_ticker": {}, "filings": []}
    report = stage.build_report([], selected, "run-1", {"prompt": "p", "schema": "s",
                                                        "validation": "v"})
    fields = report["record_fields"]
    assert "served_model" in fields["attached_by_this_file"]
    assert any("mention_text" in item for item in fields["produced_by_the_model"])
    assert "not comparable" in report["comparable_with"]
    assert "12,000-chunk" in report["comparable_with"]


def test_all_three_providers_receive_the_identical_prompt_and_schema(tmp_path):
    chunk_list = chunks(1)
    seen = {}

    class RecordingClient(FakeClient):
        """A fake client that keeps the prompt and schema it was given."""

        def __init__(self, name, steps):
            FakeClient.__init__(self, steps)
            self.name = name

        def call(self, prompt, schema):
            seen.setdefault(self.name, []).append((prompt, json.dumps(schema, sort_keys=True)))
            return FakeClient.call(self, prompt, schema)

    clients = {"gemini": RecordingClient("gemini", answers(chunk_list)),
               "groq": RecordingClient("groq", answers(chunk_list)),
               "openrouter": RecordingClient("openrouter", answers(chunk_list))}
    specs = [spec("gemini"), spec("groq"), spec("openrouter")]
    run(specs, clients, chunk_list, cache.FileStore(tmp_path / "cache.jsonl"))
    prompts = {seen[name][0][0] for name in seen}
    schemas = {seen[name][0][1] for name in seen}
    assert len(seen) == 3
    assert len(prompts) == 1
    assert len(schemas) == 1
    assert stage.MENTION_INSTRUCTIONS.strip() in prompts.pop()
    assert stage.MENTION_FIELD in schemas.pop()
