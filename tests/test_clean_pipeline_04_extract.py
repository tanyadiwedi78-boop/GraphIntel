"""Offline tests for stage 04: the run report built from a fake provider.

Every provider call here is fake and every cache is in memory, so the tests
prove the reporting and the defined edge cases, not a real model's quality.
"""
from __future__ import annotations

import asyncio
import json

import fakeredis.aioredis

from app.extraction.backend_config import BackendPlan, BreakerPlan, ProviderPlan, RetryPlan
from app.extraction.providers import CallFailure
from app.graph.ontology import load_ontology
import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from pipeline import support
from tests.pipeline_stage_loader import REPO_ROOT, load_stage

stage = load_stage("04_extract.py")

ONTOLOGY = load_ontology(REPO_ROOT / "configs" / "ontology.json")
TEXT = "Acme Corp develops the Widget Engine. Acme Corp is based in Paris."
QUOTE = "Acme Corp develops the Widget Engine."


def payload(chunk_id: str, entity_type: str = "Company", empty: bool = False) -> str:
    """A valid answer for one chunk, or a deliberately empty or invalid one."""
    if empty:
        return json.dumps({"entities": [], "relationships": []})
    return json.dumps({
        "entities": [
            {"canonical_name": "Acme Corp", "entity_type": entity_type, "aliases": [],
             "description": "A company that develops the Widget Engine.",
             "source_chunk_id": chunk_id, "confidence": 0.9, "evidence": QUOTE},
            {"canonical_name": "Widget Engine", "entity_type": "Technology", "aliases": [],
             "description": "A technology Acme Corp develops.",
             "source_chunk_id": chunk_id, "confidence": 0.9, "evidence": QUOTE}],
        "relationships": [
            {"source_entity": "Acme Corp", "target_entity": "Widget Engine",
             "relationship_type": "DEVELOPS", "source_chunk_id": chunk_id,
             "confidence": 0.9, "evidence": QUOTE}]})


def good_result(text: str) -> dict:
    return {"raw_envelope": "{}", "raw_text": text, "http_status": 200,
            "outcome": "returned", "request_seconds": 0.01,
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


class FakeProvider:
    """Answers from a script of steps, then falls back to a valid answer for the chunk."""

    def __init__(self, steps: list = None) -> None:
        self.provider = "openrouter"
        self.model = "fake:free"
        self.max_output_tokens = 4096
        self.fallback_models = []
        self.steps = list(steps or [])
        self.calls = 0

    def ready(self) -> None:
        return None

    def check_dns(self, resolver=None):
        return None

    def call(self, prompt: str, schema: dict) -> dict:
        self.calls = self.calls + 1
        if self.steps:
            step = self.steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return good_result(step)
        return good_result(payload(self.chunk_id_of(prompt)))

    @staticmethod
    def chunk_id_of(prompt: str) -> str:
        marker = "this source_chunk_id: "
        return prompt.split(marker, 1)[1].split("\n", 1)[0].strip()


def make_plan(**overrides) -> BackendPlan:
    values = dict(redis_url="redis://localhost:6379/0", concurrency=2,
                  result_ttl_seconds=600, lock_ttl_seconds=60, chunk_count=10,
                  live_authorized=True, key_prefix="cleanpipe",
                  providers=[ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None)],
                  breaker=BreakerPlan(3, 60.0), retry=RetryPlan(2, 0.01, 0.02))
    values.update(overrides)
    return BackendPlan(**values)


def make_chunk(number: int = 1) -> dict:
    return {"chunk_id": "chunk-" + str(number), "text": TEXT, "ticker": "MSFT",
            "form": "10-K", "accession": "0000000001-26-000001", "item_id": "1"}


def run_once(tmp_path, steps: list = None, chunks: list = None, store=None):
    """One stage run over fake providers; returns the report, the records and the provider."""
    cache = store or fakeredis.aioredis.FakeRedis(decode_responses=True)
    provider = FakeProvider(steps)
    selected = chunks or [make_chunk()]

    async def scenario():
        return await stage.run_stage(make_plan(), ONTOLOGY, selected, cache,
                                     providers=[provider], reports_root=tmp_path)

    report, records = asyncio.run(scenario())
    return report, records, provider, cache


def test_run_reports_outcomes_tokens_and_every_edge_case(tmp_path):
    report, records, provider, cache = run_once(tmp_path)
    assert report["outcomes"]["accepted"] == 1
    assert report["chunks"]["with_a_stored_result"] == 1
    assert records[0]["accepted"] is True
    tokens = report["tokens"]["by_provider"][0]
    assert tokens["input_tokens"] == 100
    assert tokens["output_tokens"] == 50
    assert tokens["input_tokens_per_call"] == 100.0
    stages = {row["stage"]: row for row in report["tokens"]["by_stage"]}
    assert stages["04_extract"]["model_calls"] == 1
    assert stages["01_fetch_filings"]["model_calls"] == 0
    cases = {row["case"]: row for row in report["edge_cases"]}
    assert len(cases) == 8
    for row in cases.values():
        assert row["outcome"]
    assert report["prompt"]["source"].startswith("app/extraction/pipeline.py")
    assert report["type_closure"]["closed"] is True
    assert "Company" in report["type_closure"]["entity_types"]
    assert "COMPETES_WITH" in report["type_closure"]["relationship_types"]
    assert report["providers_configured"]["order"] == ["openrouter"]
    assert report["cache"]["backend"] == "redis"
    assert report["cache"]["hits"] == 0
    assert records[0]["company"] == "MSFT"
    assert records[0]["section"] == "1"
    assert records[0]["input_tokens"] == 100
    assert records[0]["extracted_at"]
    assert records[0]["cache_key"]
    asyncio.run(cache.aclose())


def test_schema_error_is_counted_by_reason_and_repaired_once(tmp_path):
    bad = payload("chunk-1", entity_type="Alien")
    report, records, provider, cache = run_once(tmp_path, steps=[bad])
    assert provider.calls == 2
    schema = report["schema_errors"]
    assert schema["schema_error_attempts"] == 1
    assert schema["chunks_with_a_schema_error"] == 1
    assert schema["chunks_repaired_after_one_retry"] == 1
    assert schema["repair_rate"] == 1.0
    assert schema["attempts"] == 2
    assert schema["schema_error_rate"] == 0.5
    assert schema["chunk_ids"] == ["chunk-1"]
    assert schema["by_problem"]
    assert report["outcomes"]["accepted"] == 1
    asyncio.run(cache.aclose())


def test_an_answer_for_an_unknown_chunk_id_is_a_schema_error(tmp_path):
    wrong = payload("chunk-999")
    report, records, provider, cache = run_once(tmp_path, steps=[wrong, wrong])
    schema = report["schema_errors"]
    assert schema["wrong_chunk_id_answers"] >= 1
    assert report["outcomes"]["dead_lettered"] == 1
    assert records == []
    cases = {row["case"]: row for row in report["edge_cases"]}
    assert cases["a result whose chunk id is not in the request"]["count"] >= 1
    asyncio.run(cache.aclose())


def test_a_valid_but_empty_answer_is_stored_as_empty_not_dead_lettered(tmp_path):
    report, records, provider, cache = run_once(tmp_path, steps=[payload("chunk-1", empty=True)])
    assert report["outcomes"]["empty"] == 1
    assert report["outcomes"]["dead_lettered"] == 0
    assert records[0]["empty"] is True
    asyncio.run(cache.aclose())


def test_a_rejected_key_disables_the_provider_and_leaves_the_chunk(tmp_path):
    report, records, provider, cache = run_once(tmp_path, steps=[CallFailure("http_failure", 401)])
    assert report["outcomes"]["remaining"] == 1
    assert report["stopped_early"]["category"] == "authentication_error"
    assert len(report["disabled_providers"]) == 1
    asyncio.run(cache.aclose())


def test_a_rejected_model_id_is_reported_as_a_disabled_provider(tmp_path):
    rejection = CallFailure("http_failure", 404, message="model not found")
    report, records, provider, cache = run_once(tmp_path, steps=[rejection])
    reasons = [row["reason"] for row in report["disabled_providers"]]
    assert reasons and "model" in reasons[0]
    cases = {row["case"]: row for row in report["edge_cases"]}
    assert cases["a provider that rejects the model id"]["count"] == 1
    asyncio.run(cache.aclose())


def test_a_second_run_reuses_the_cache_and_sends_nothing(tmp_path):
    cache = fakeredis.aioredis.FakeRedis(decode_responses=True)
    first, first_records, provider, _ = run_once(tmp_path, store=cache)
    assert first["outcomes"]["accepted"] == 1
    calls_after_first = provider.calls

    async def second_run():
        return await stage.run_stage(make_plan(), ONTOLOGY, [make_chunk()], cache,
                                     providers=[provider], reports_root=tmp_path)

    second, second_records = asyncio.run(second_run())
    assert second["outcomes"]["cached"] == 1
    assert provider.calls == calls_after_first
    assert len(second_records) == 1
    assert second["tokens"]["this_run"]["requests"] == 0
    assert second["tokens"]["this_run"]["chunks_reused_from_cache"] == 1
    asyncio.run(cache.aclose())


def test_a_smoke_run_writes_its_own_verdict(tmp_path):
    report, records, provider, cache = run_once(tmp_path)
    verdict = stage.smoke_verdict(report)
    assert verdict["chunks_sent"] == 1
    assert verdict["valid_records"] == 1
    assert verdict["schema_error_rate"] == 0
    assert verdict["safe_to_proceed"] is True
    assert verdict["tokens_total"] == 150
    asyncio.run(cache.aclose())


def test_a_smoke_run_with_a_failure_says_wait(tmp_path):
    report, records, provider, cache = run_once(tmp_path, steps=[payload("chunk-1", empty=True)])
    verdict = stage.smoke_verdict(report)
    assert verdict["valid_records"] == 0
    assert verdict["safe_to_proceed"] is False
    assert verdict["reasons_to_wait"]
    asyncio.run(cache.aclose())


def test_waited_pacer_records_a_real_wait_and_ignores_noise():
    class SlowPacer:
        async def acquire(self, reserved_tokens: int) -> None:
            await asyncio.sleep(0.06)

    class FastPacer:
        async def acquire(self, reserved_tokens: int) -> None:
            return None

    slow = stage.WaitedPacer(SlowPacer())
    fast = stage.WaitedPacer(FastPacer())
    asyncio.run(slow.acquire(10))
    asyncio.run(fast.acquire(10))
    assert len(slow.waits) == 1
    assert slow.waits[0] >= 0.05
    assert fast.waits == []


def test_plan_for_run_uses_its_own_prefix_and_reads_no_labels():
    config = support.read_json(REPO_ROOT / "pipeline" / "corpus.json")
    plan, overrides = stage.plan_for_run(config)
    assert plan.key_prefix.startswith(config["extraction"]["key_prefix"] + ":")
    assert "expanded-source-v3" in plan.key_prefix
    assert plan.chunk_count == config["extraction"]["chunk_count"]
    assert plan.labels_path is None
    assert "never reads an older run's labels" in overrides["labels_path"]


def closed_plan(config: dict):
    """A plan that has not been authorized for live calls, as the config file starts out."""
    return make_plan(live_authorized=False), {}


def test_main_refuses_to_send_while_live_authorized_is_false(tmp_path, monkeypatch):
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(stage, "CHUNKS_PATH", chunks_path)
    monkeypatch.setattr(stage, "plan_for_run", closed_plan)
    assert stage.main([]) == 2


def test_company_of_chunk_uses_the_config_then_the_ticker():
    names = stage.company_lookup([{"ticker": "MSFT", "name": "Microsoft"}])
    assert stage.company_of_chunk({"ticker": "MSFT"}, names) == ("Microsoft", "corpus.json")
    assert stage.company_of_chunk({"ticker": "INTC"}, names) == ("INTC", "ticker")
    assert stage.company_of_chunk({}, names) == (None, "no ticker on the chunk")


def test_company_name_findings_count_the_ticker_fallback():
    records = [{"company_name_source": "corpus.json"}, {"company_name_source": "ticker"},
               {"company_name_source": "ticker"}]
    findings = stage.company_name_findings(records)
    assert findings["from_config"] == 1
    assert findings["from_ticker"] == 2
    assert "pipeline/corpus.json does not name" in findings["note"]


def test_company_name_findings_say_so_when_every_ticker_is_named():
    findings = stage.company_name_findings([{"company_name_source": "corpus.json"}])
    assert findings["from_ticker"] == 0
    assert "every ticker" in findings["note"]
