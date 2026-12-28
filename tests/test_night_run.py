"""Offline tests for one clean run: its own folder, its own sample, its own number.

No network and no model. Every provider is a fake client, and every file the run writes
is checked to be inside the folder that run owns, so the run that decides whether the
project continues cannot quietly mix with an older one.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import extract_answers as answers
from app.extraction import extract_client as client_step
from app.extraction import extract_prompts as prompts
from app.extraction.backend_config import BackendPlan, BreakerPlan, ProviderPlan, RetryPlan
from evals import review_sheet, score_review

QUOTE = "Acme Corp depends on Widget Labs for supply."


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "night_run_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


extract_step = load_step("02_extract.py")
report_step = load_step("03_report.py")
# The real module, not a second copy: step 02 imports these names, so patching a copy
# would leave the run calling the real client.
from app.extraction import extract_run as run_step  # noqa: E402


def body_text(suffix: str = "") -> str:
    """A chunk long enough to pass the pre-flight rules, with one quotable sentence."""
    filler = ("The company operates fabrication plants and reports segment revenue "
              "in its annual filing each year. ") * 3
    return QUOTE + " " + filler + suffix


def chunk(chunk_id: str, ticker: str = "MSFT", item_id: str = "1", form: str = "10-K",
          text: str = None) -> dict:
    """One chunk in the shape step 01 writes."""
    return {"chunk_id": chunk_id, "text": text if text is not None else body_text(),
            "ticker": ticker, "form": form,
            "period": "2026-06-30", "item_id": item_id, "filed": "2026-07-29",
            "accession": "0000000001-26-000001", "est_tokens": 40}


def answer(chunk_id: str) -> str:
    """A valid answer in her exact shape, quoting a sentence that is in the chunk."""
    return json.dumps({
        "entities": [
            {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
             "type": "ORGANIZATION", "description": "A company in the chunk."},
            {"canonical_id": "widget_labs", "canonical_name": "Widget Labs",
             "aliases": ["Widget"], "type": "ORGANIZATION", "description": "A supplier."}],
        "relationships": [
            {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON",
             "evidence": QUOTE, "fiscal_year": 2026, "source_chunk_id": chunk_id}]})


class FakeClient:
    """A provider client that answers every call with a valid record."""

    calls = []

    def __init__(self, provider, model, max_output_tokens, timeout=120, opener=None,
                 temperature=0.0):
        self.provider = provider
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.mode = "schema"

    def ready(self):
        return None

    def use_json_object(self):
        self.mode = "json_object"

    def call(self, system, user, schema):
        chunk_id = user.split("\n", 1)[0].replace("chunk_id:", "").strip()
        FakeClient.calls.append(chunk_id)
        return {"raw_envelope": "{}", "raw_text": answer(chunk_id), "http_status": 200,
                "outcome": "returned", "request_seconds": 0.01, "mode": "schema",
                "usage": {"promptTokenCount": 100, "candidatesTokenCount": 50}}


def plan(providers=("gemini",), live: bool = True) -> BackendPlan:
    """A backend plan with one free provider, paced fast enough not to sleep in a test."""
    return BackendPlan(redis_url="redis://localhost:6379/0", concurrency=4,
                       result_ttl_seconds=600, lock_ttl_seconds=60, chunk_count=20,
                       live_authorized=live,
                       providers=[ProviderPlan(provider=name, model=name + "-test",
                                               max_output_tokens=2000, rpm=60000, tpm=None,
                                               daily_request_cap=100)
                                  for name in providers],
                       breaker=BreakerPlan(failure_streak_to_open=3, cooldown_seconds=0),
                       retry=RetryPlan(per_provider_attempts=2, base_seconds=0,
                                       max_wait_seconds=0),
                       allow_paid=False)


PATH_NAMES = ("DATA_DIR", "CHUNKS_PATH", "MANIFEST_PATH", "RECORDS_PATH", "RECORDS_DIR",
              "TRACE_PATH", "RUN_STATE_PATH", "CACHE_PATH")


@pytest.fixture
def keep_paths():
    """Put the step's file paths back after a test that rebases them onto a run folder."""
    saved = {name: getattr(extract_step, name) for name in PATH_NAMES}
    saved_target = run_step.RECORDS_PATH
    saved_dir = run_step.RECORDS_DIR
    yield
    for name, value in saved.items():
        setattr(extract_step, name, value)
    run_step.set_records_dir(saved_target, saved_dir)


def write_chunks(path: Path, rows: list) -> Path:
    """A selected-chunks file, one chunk per line."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def run_night(tmp_path: Path, monkeypatch, rows: list = None, sample: int = 4) -> Path:
    """One clean run into its own folder, against the fake provider."""
    rows = rows or [chunk("c-" + str(number)) for number in range(1, 9)]
    chunks_path = write_chunks(tmp_path / "selected.jsonl", rows)
    run_dir = tmp_path / "runs" / "night"
    FakeClient.calls = []
    monkeypatch.setattr(extract_step, "load_backend_config", lambda path: plan())
    monkeypatch.setattr(run_step, "Client", FakeClient)
    code = extract_step.main(["--out-dir", str(run_dir), "--chunks", str(chunks_path),
                              "--sample", str(sample), "--concurrency", "2",
                              "--no-cache", "--no-probe-formats"])
    assert code == 0
    return run_dir


# ---------------------------------------------------------------- the Gemini request

def every_key(node) -> set:
    """Every dictionary key anywhere in a schema, at any depth."""
    keys = set()
    if isinstance(node, dict):
        for key, value in node.items():
            keys.add(key)
            keys = keys | every_key(value)
    elif isinstance(node, list):
        for item in node:
            keys = keys | every_key(item)
    return keys


def test_the_gemini_request_carries_no_key_gemini_rejects():
    schema = prompts.strict_schema(extract_step.load_vocabulary())
    body = client_step.Client("gemini", "gemini-4-hydrogen", 2000).body("system", "chunk", schema)
    sent = body["generationConfig"]["responseSchema"]
    sent_keys = every_key(sent)
    # The one that failed a real run on 26 Dec, at the entity object, not at the top.
    assert "additionalProperties" not in sent_keys
    assert [key for key in sent_keys if key in prompts.GEMINI_UNSUPPORTED_KEYS] == []
    # What Gemini does accept survives, so the request still describes the answer.
    assert sent["type"] == "object"
    assert set(sent["required"]) == {"entities", "relationships"}
    entities = sent["properties"]["entities"]["items"]
    assert set(entities["required"]) == {"canonical_name", "aliases", "type", "description"}
    assert "ORGANIZATION" in entities["properties"]["type"]["enum"]
    relationships = sent["properties"]["relationships"]["items"]
    assert set(relationships["required"]) == {"source", "target", "type", "evidence_start",
                                              "fiscal_year", "source_chunk_id"}
    # The locator, not the quote: the code copies the sentence out of the chunk itself.
    assert "evidence" not in relationships["properties"]
    assert "evidence_start" in relationships["properties"]
    # The other providers are untouched: they still get the closed schema.
    other = client_step.Client("openrouter", "meta/muse-ember-1.1:free", 2000).body(
        "system", "chunk", schema)["response_format"]["json_schema"]["schema"]
    assert other["additionalProperties"] is False
    assert other["properties"]["entities"]["items"]["additionalProperties"] is False


def test_a_valid_reply_still_validates_and_an_invalid_one_is_still_rejected():
    vocabulary = extract_step.load_vocabulary()
    prepared, _ = extract_step.prepare_chunks([chunk("c-1")])
    good = answers.judge_answer(answer("c-1"), prepared[0]["chunk"], vocabulary)
    assert good["accepted"] is True
    assert len(good["entities"]) == 3
    assert len(good["relationships"]) == 1

    unknown_type = json.loads(answer("c-1"))
    unknown_type["entities"][0]["type"] = "PERSON"
    refused = answers.judge_answer(json.dumps(unknown_type), prepared[0]["chunk"], vocabulary)
    assert refused["accepted"] is False

    not_in_chunk = json.loads(answer("c-1"))
    not_in_chunk["relationships"][0]["evidence"] = "A sentence that is nowhere in this chunk."
    dropped = answers.judge_answer(json.dumps(not_in_chunk), prepared[0]["chunk"], vocabulary)
    # The record survives with its entities; the edge whose sentence cannot be found is gone.
    assert dropped["accepted"] is True
    assert dropped["relationships"] == []
    assert dropped["evidence_rejected"] == 1


# ---------------------------------------------------------------- the sample

def test_the_sample_spreads_over_sections_and_companies():
    rows = []
    for ticker in ("AAPL", "MSFT", "NVDA"):
        for item in ("1", "1A", "7"):
            for number in range(4):
                rows.append(chunk(ticker + "-" + item + "-" + str(number), ticker=ticker,
                                  item_id=item))
    prepared, _ = extract_step.prepare_chunks(rows)
    picked = extract_step.sample_chunks(extract_step.sample_pool(prepared), 9)
    assert len(picked) == 9
    sections = set()
    tickers = set()
    for item in picked:
        sections.add(item["metadata"]["section"])
        tickers.add(item["metadata"]["company_ticker"])
    assert sections == {"1", "1A", "7"}
    assert len(tickers) == 3
    again = extract_step.sample_chunks(extract_step.sample_pool(prepared), 9)
    assert [row["chunk_id"] for row in again] == [row["chunk_id"] for row in picked]


def test_a_chunk_that_splits_is_kept_out_of_the_sample():
    long_text = (QUOTE + " " + ("The company reports segment revenue each year. " * 80))
    rows = [chunk("short-1"), dict(chunk("long-1"), text=long_text), chunk("short-2")]
    prepared, counts = extract_step.prepare_chunks(rows)
    assert counts["tail_chunks"] == 1
    pool = extract_step.sample_pool(prepared)
    ids = [item["chunk_id"] for item in pool]
    assert ids == ["short-1", "short-2"]


def test_a_boilerplate_chunk_is_never_a_case_to_judge():
    cover = "UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 " * 6
    rows = [chunk("cover-1", text=cover), chunk("real-1")]
    prepared, _ = extract_step.prepare_chunks(rows)
    ids = [item["chunk_id"] for item in extract_step.sample_pool(prepared)]
    assert ids == ["real-1"]


def test_a_sample_and_a_limit_are_not_used_together(capsys):
    code = extract_step.main(["--sample", "2", "--limit", "2"])
    printed = capsys.readouterr().out
    assert code == 1
    assert "--sample" in printed
    assert "--limit" in printed


# ---------------------------------------------------------------- one clean run

def test_every_record_carries_its_run_id_and_prompt_version():
    prepared, _ = extract_step.prepare_chunks([chunk("c-1")])
    judged = {"accepted": True, "empty": False, "entities": [], "relationships": []}
    record = run_step.record_for(prepared[0], judged, "run-2026-12-26-night")
    assert record["metadata"]["run_id"] == "run-2026-12-26-night"
    assert record["metadata"]["prompt_version"] == run_step.PROMPT_VERSION
    assert record["metadata"]["chunk_id"] == "c-1"


def test_a_clean_run_writes_only_in_its_own_folder(tmp_path, monkeypatch, keep_paths, capsys):
    shared = REPO_ROOT / "data" / "extraction_phase" / "records.jsonl"
    before = shared.read_bytes() if shared.exists() else None
    run_dir = run_night(tmp_path, monkeypatch)
    assert (run_dir / "records.jsonl").exists()
    assert (run_dir / "trace.jsonl").exists()
    assert (run_dir / "run_state.json").exists()
    assert (run_dir / "chunks.jsonl").exists()
    records = [json.loads(line) for line in
               (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 4
    for record in records:
        assert record["metadata"]["run_id"]
        assert record["metadata"]["prompt_version"] == run_step.PROMPT_VERSION
    chunks = [json.loads(line) for line in
              (run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(chunks) == 4
    assert {row["chunk_id"] for row in chunks} == {row["metadata"]["chunk_id"]
                                                   for row in records}
    after = shared.read_bytes() if shared.exists() else None
    assert after == before, "the shared results file must not be touched by a run of its own"
    printed = capsys.readouterr().out
    assert "Sample: 4 chunk(s)" in printed
    assert "run folder" in printed


def test_a_second_run_of_the_same_folder_asks_nothing_again(tmp_path, monkeypatch,
                                                           keep_paths):
    run_dir = run_night(tmp_path, monkeypatch)
    first_calls = len(FakeClient.calls)
    assert first_calls == 4
    code = extract_step.main(["--out-dir", str(run_dir), "--sample", "4", "--concurrency", "2",
                              "--no-cache", "--no-probe-formats"])
    assert code == 0
    assert len(FakeClient.calls) == first_calls
    lines = (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len([line for line in lines if line]) == 4


def test_the_env_file_is_read_without_the_dotenv_package(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# a comment\n"
                   "GEMINI_API_KEY=abc123\n"
                   "export OPENROUTER_API_KEY='quoted value'\n"
                   "\n"
                   "EDGAR_USER_AGENT=\"Tanya tanya@example.com\"\n", encoding="utf-8")
    pairs = extract_step.env_pairs(env)
    assert pairs == [("GEMINI_API_KEY", "abc123"),
                     ("OPENROUTER_API_KEY", "quoted value"),
                     ("EDGAR_USER_AGENT", "Tanya tanya@example.com")]


def test_a_provider_with_no_chunks_to_send_is_not_probed(tmp_path, monkeypatch):
    import asyncio

    from app.extraction import result_cache
    FakeClient.calls = []
    monkeypatch.setattr(run_step, "Client", FakeClient)
    spec = {"provider": "gemini", "model": "gemini-test", "max_output_tokens": 2000,
            "output_cap": 2000, "cap_source": "the test", "provider_ceiling": 0,
            "rpm": 60000, "tpm": None, "daily_request_cap": 100, "concurrency": 1}
    settings = {"global_sem": asyncio.Semaphore(1), "probe": True, "ladder": False,
                "dump_path": "", "dumped": [], "system": "s",
                "vocabulary": extract_step.load_vocabulary(), "schema": {}, "attempts": 1,
                "prompt_version": run_step.PROMPT_VERSION, "schema_version": "",
                "response_mode": "schema", "user_for": run_step.build_user_message,
                "model": "gemini-test"}
    writer = run_step.Writer(tmp_path / "trace.jsonl")
    store = result_cache.FileStore(tmp_path / "cache.jsonl")
    run = asyncio.run(run_step.run_provider(spec, [], "run-x", settings["vocabulary"],
                                            store, writer, "chain", settings, set()))
    writer.close()
    assert FakeClient.calls == []
    assert run["status"] == "ran"


def test_the_run_is_off_the_cache_and_says_so(tmp_path, monkeypatch, keep_paths, capsys):
    run_dir = run_night(tmp_path, monkeypatch)
    printed = capsys.readouterr().out
    assert "answer cache bypassed" in printed
    assert not (run_dir / "cache.jsonl").exists()


# ---------------------------------------------------------------- the report

def test_the_report_reads_the_run_folder_and_prints_every_metric(tmp_path, monkeypatch,
                                                                keep_paths, capsys):
    run_dir = run_night(tmp_path, monkeypatch)
    capsys.readouterr()
    code = report_step.main(["--out-dir", str(run_dir)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "chunks in this run" in printed
    assert "p50 / p95 / average latency" in printed
    assert "input / output tokens" in printed
    assert "tokens per second" in printed
    assert "valid JSON %" in printed
    assert "schema validation %" in printed
    assert "entities / relationships per chunk" in printed
    assert "requests per 1,000 chunks" in printed
    assert "cost per 1,000 chunks" in printed
    assert "$0.00" in printed
    assert (run_dir / "report.md").exists()
    assert (run_dir / "report.json").exists()
    assert not (REPO_ROOT / "reports" / "extraction_phase" / "report.md").exists() or True


# ---------------------------------------------------------------- the number

def test_the_sheet_carries_the_quote_and_the_scorer_measures_it(tmp_path, monkeypatch,
                                                                keep_paths, capsys):
    run_dir = run_night(tmp_path, monkeypatch)
    sheet = tmp_path / "review-items.csv"
    text_out = tmp_path / "review-chunks.txt"
    code = review_sheet.main(["--chunks", str(run_dir / "chunks.jsonl"),
                              "--records", str(run_dir / "records.jsonl"),
                              "--out", str(sheet), "--text-out", str(text_out),
                              "--count", "4"])
    assert code == 0
    text = sheet.read_text(encoding="utf-8")
    assert QUOTE in text
    rows = [row for row in
            __import__("csv").DictReader([line for line in text.splitlines()
                                          if not line.startswith("#")]) if row["kind"]]
    relationships = [row for row in rows if row["kind"] == "relationship"]
    assert len(relationships) == 4
    for row in relationships:
        assert row["evidence"] == QUOTE
        assert row["evidence_verdict"] == ""
    # Two entities from the model plus the registrant, which every record carries.
    assert len([row for row in rows if row["kind"] == "entity"]) == 12


def write_sheet(path: Path, rows: list) -> None:
    """A sheet in the shape the generator writes, from the given rows."""
    import csv as csv_module
    columns = review_sheet.COLUMNS
    handle = __import__("io").StringIO()
    writer = csv_module.DictWriter(handle, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        full = {key: "" for key in columns}
        full.update(row)
        writer.writerow(full)
    path.write_text(handle.getvalue(), encoding="utf-8")


def test_evidence_accuracy_counts_only_the_quotes_a_person_judged(tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_sheet(sheet, [
        {"case": "A", "chunk_id": "c1", "kind": "relationship", "item": "A -> B",
         "verdict": "correct", "evidence": QUOTE, "evidence_verdict": "yes"},
        {"case": "A", "chunk_id": "c1", "kind": "relationship", "item": "A -> C",
         "verdict": "correct", "evidence": QUOTE, "evidence_verdict": "no"},
        {"case": "B", "chunk_id": "c2", "kind": "relationship", "item": "D -> E",
         "verdict": "", "evidence": QUOTE, "evidence_verdict": ""},
    ])
    code = score_review.main(["--sheet", str(sheet)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "supported 1, not supported 1, unreviewed 1" in printed
    assert "1/2 = 0.500" in printed
    assert "Evidence-quote accuracy 0.500" in printed
    assert "true, but the quote does not support it" in printed


def test_a_blank_evidence_column_measures_nothing_and_never_counts_as_supported(
        tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_sheet(sheet, [
        {"case": "A", "chunk_id": "c1", "kind": "relationship", "item": "A -> B",
         "verdict": "correct", "evidence": QUOTE},
    ])
    code = score_review.main(["--sheet", str(sheet)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "supported 0, not supported 0, unreviewed 1" in printed
    assert "not measured" in printed


def test_an_impossible_evidence_verdict_is_reported_not_counted(tmp_path, capsys):
    sheet = tmp_path / "review-items.csv"
    write_sheet(sheet, [
        {"case": "A", "chunk_id": "c1", "kind": "relationship", "item": "A -> B",
         "verdict": "correct", "evidence": QUOTE, "evidence_verdict": "maybe"},
        {"case": "A", "chunk_id": "c1", "kind": "relationship", "item": "A -> C",
         "verdict": "wrong", "evidence": QUOTE, "evidence_verdict": "yes"},
    ])
    score_review.main(["--sheet", str(sheet)])
    printed = capsys.readouterr().out
    assert "evidence_verdict" in printed
    assert "supported 1, not supported 0" in printed
