"""Offline tests for the backend runner: retries, breaker, DLQ, clean stop."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import fakeredis.aioredis

from app.extraction import circuit_breaker as cb
from app.extraction import idempotency
from app.extraction.backend_config import (
    BackendPlan, BreakerPlan, ProviderPlan, RetryPlan,
)
from app.extraction.backend_runner import BackendRunner, dlq_key
from app.extraction.providers import CallFailure
from app.graph.ontology import load_ontology

ONTOLOGY = load_ontology(Path("configs/ontology.json"))
TEXT = "Acme Corp develops the Widget Engine. Acme Corp is based in Paris."

VALID_PAYLOAD = json.dumps({
    "entities": [
        {"canonical_name": "Acme Corp", "entity_type": "Company", "aliases": [],
         "description": "a company", "source_chunk_id": "chunk-1",
         "confidence": 0.9, "evidence": "Acme Corp develops the Widget Engine."},
        {"canonical_name": "Widget Engine", "entity_type": "Technology", "aliases": [],
         "description": "a technology", "source_chunk_id": "chunk-1",
         "confidence": 0.9, "evidence": "Acme Corp develops the Widget Engine."},
    ],
    "relationships": [
        {"source_entity": "Acme Corp", "target_entity": "Widget Engine",
         "relationship_type": "DEVELOPS", "source_chunk_id": "chunk-1",
         "confidence": 0.9, "evidence": "Acme Corp develops the Widget Engine."},
    ],
})


def good_result(payload=VALID_PAYLOAD):
    return {"raw_envelope": "{}", "raw_text": payload, "http_status": 200,
            "outcome": "returned", "request_seconds": 0.01,
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "cost_usd": None}


class FakeProvider:
    def __init__(self, name, model, steps, dynamic_id=False):
        self.provider = name
        self.model = model
        self.max_output_tokens = 4096
        self.steps = list(steps)
        self.calls = 0
        self.dynamic_id = dynamic_id

    def ready(self):
        return None

    def check_dns(self, resolver=None):
        return None

    def call(self, prompt, schema):
        self.calls += 1
        if not self.steps:
            return good_result(self._payload_for(prompt))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def _payload_for(self, prompt):
        if not self.dynamic_id:
            return VALID_PAYLOAD
        marker = "this source_chunk_id: "
        chunk_id = prompt.split(marker, 1)[1].split("\n", 1)[0].strip()
        return VALID_PAYLOAD.replace("chunk-1", chunk_id)


def make_plan(**overrides):
    values = dict(
        redis_url="redis://localhost:6379/0",
        concurrency=4,
        result_ttl_seconds=600,
        lock_ttl_seconds=60,
        chunk_count=10,
        live_authorized=True,
        providers=[ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None)],
        breaker=BreakerPlan(3, 60.0),
        retry=RetryPlan(2, 0.01, 0.02),
    )
    values.update(overrides)
    return BackendPlan(**values)


def make_chunk(number=1):
    return {"chunk_id": "chunk-" + str(number), "text": TEXT}


def start(tmp_path, steps, dynamic_id=False, **overrides):
    store = fakeredis.aioredis.FakeRedis(decode_responses=True)
    provider = FakeProvider("openrouter", "fake:free", steps, dynamic_id)
    runner = BackendRunner(make_plan(**overrides), ONTOLOGY, store, tmp_path,
                           providers=[provider])
    return store, provider, runner


def test_happy_path_and_cache_resume(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        summary = await runner.run([make_chunk()])
        assert summary["outcomes"]["accepted"] == 1
        assert summary["outcomes"]["remaining"] == 0
        assert summary["stopped_early"] is None
        assert provider.calls == 1
        second = BackendRunner(make_plan(), ONTOLOGY, store, tmp_path,
                               providers=[provider])
        summary = await second.run([make_chunk()])
        assert summary["outcomes"]["cached"] == 1
        assert summary["chunks_per_request"] == 1
        assert provider.calls == 1
        stats = await store.hgetall("graphintel:stats:openrouter")
        assert stats["input_tokens"] == "100" and stats["output_tokens"] == "50"
        fresh_lines = (runner.folder / "results.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        fresh = json.loads(fresh_lines[0])
        assert fresh["requests"] == 1
        assert fresh["input_tokens"] == 100 and fresh["output_tokens"] == 50
        cached_lines = (second.folder / "results.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        cached = json.loads(cached_lines[0])
        assert cached["requests"] == 0
        assert cached["input_tokens"] == "not applicable (reused from cache)"
        await store.aclose()

    asyncio.run(scenario())


def test_retry_recovers_within_attempts(tmp_path):
    async def scenario():
        store, provider, runner = start(
            tmp_path, [CallFailure("http_failure", 503)])
        summary = await runner.run([make_chunk()])
        assert summary["outcomes"]["accepted"] == 1
        assert provider.calls == 2
        assert summary["stopped_early"] is None
        await store.aclose()

    asyncio.run(scenario())


def test_rate_limit_stops_run_cleanly_and_resume_works(tmp_path):
    async def scenario():
        store, provider, runner = start(
            tmp_path, [CallFailure("http_failure", 429)], concurrency=1,
            dynamic_id=True)
        chunks = [make_chunk(number) for number in range(1, 5)]
        summary = await runner.run(chunks)
        # Stop on the first 429: one call, no retries, nothing dead-lettered,
        # every chunk left for the next launch.
        assert provider.calls == 1
        assert summary["outcomes"]["accepted"] == 0
        assert summary["outcomes"]["dead_lettered"] == 0
        assert summary["outcomes"]["remaining"] == 4
        assert summary["stopped_early"]["category"] == "rate_limit"
        assert (runner.folder / "summary.json").exists()
        # The next launch reprocesses every chunk; none was saved or reviewed.
        provider.steps = []
        second = BackendRunner(make_plan(concurrency=1), ONTOLOGY, store, tmp_path,
                               providers=[provider])
        resumed = await second.run(chunks)
        assert resumed["outcomes"]["accepted"] == 4
        assert resumed["outcomes"]["cached"] == 0
        await store.aclose()

    asyncio.run(scenario())


def test_authentication_error_stops_on_first_call(tmp_path):
    async def scenario():
        store, provider, runner = start(
            tmp_path, [CallFailure("http_failure", 401)], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        assert provider.calls == 1
        assert summary["outcomes"]["remaining"] == 3
        assert summary["stopped_early"]["category"] == "authentication_error"
        await store.aclose()

    asyncio.run(scenario())


def test_breaker_open_stops_the_run(tmp_path):
    async def scenario():
        store, provider, runner = start(
            tmp_path, [CallFailure("http_failure", 503)] * 10, concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 5)]
        summary = await runner.run(chunks)
        # chunk 1: two failed attempts (streak 2), dead-lettered.
        # chunk 2: one failure opens the breaker (streak 3), run stops.
        assert provider.calls == 3
        assert summary["outcomes"]["dead_lettered"] == 1
        assert summary["outcomes"]["remaining"] == 3
        # Nothing can serve the next chunk while the only breaker is open.
        assert summary["stopped_early"]["category"] == "no_provider_available"
        state = await cb.load_state(store, "openrouter")
        assert state.state == cb.OPEN
        await store.aclose()

    asyncio.run(scenario())


def test_persistent_schema_failure_goes_to_dlq_without_stopping(tmp_path):
    async def scenario():
        bad = good_result('{"entities": "not-a-list"}')
        store, provider, runner = start(tmp_path, [bad] * 5, concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 3)]
        summary = await runner.run(chunks)
        assert summary["outcomes"]["dead_lettered"] == 2
        assert summary["stopped_early"] is None
        queued = await store.lrange(dlq_key(), 0, -1)
        assert len(queued) == 2
        entry = json.loads(queued[0])
        assert entry["chunk_id"] == "chunk-1"
        assert entry["category"] == "schema_error"
        assert "schema" in entry["what_happened"]
        letter = (runner.folder / "dead-letter.jsonl").read_text(encoding="utf-8")
        assert "chunk-1" in letter
        await store.aclose()

    asyncio.run(scenario())


def test_held_lock_skips_without_calling(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        runner.folder.mkdir(parents=True)
        lock = idempotency.lock_key(ONTOLOGY.fingerprint(), make_chunk())
        await idempotency.claim(store, lock, 60)
        outcome = await runner.process_chunk(make_chunk())
        assert outcome == "locked"
        assert provider.calls == 0
        await store.aclose()

    asyncio.run(scenario())


def test_many_chunks_once_each(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [], dynamic_id=True)
        chunks = [make_chunk(number) for number in range(1, 9)]
        summary = await runner.run(chunks)
        assert summary["outcomes"]["accepted"] == 8
        assert provider.calls == 8
        assert (runner.folder / "summary.json").exists()
        lines = (runner.folder / "results.jsonl").read_text(encoding="utf-8")
        assert len(lines.strip().splitlines()) == 8
        await store.aclose()

    asyncio.run(scenario())


def test_budget_cap_stops_the_run_cleanly(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [], concurrency=1)
        runner.budgets["openrouter"] = 1
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        assert provider.calls == 0
        assert summary["outcomes"]["remaining"] == 3
        assert summary["stopped_early"]["category"] == "budget_exhausted"
        provider_summary = summary["providers"][0]
        assert provider_summary["token_budget_used"] == 0
        await store.aclose()

    asyncio.run(scenario())


def test_missing_usage_keeps_the_full_reservation(tmp_path):
    async def scenario():
        result = good_result()
        result["usage"] = None
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             10 ** 9)]
        store, provider, runner = start(tmp_path, [result], providers=plan)
        summary = await runner.run([make_chunk()])
        assert summary["outcomes"]["accepted"] == 1
        # No usage was reported, so the conservative reservation stays spent.
        assert summary["providers"][0]["token_budget_used"] > 0
        line = json.loads((runner.folder / "results.jsonl").read_text(
            encoding="utf-8").strip().splitlines()[0])
        assert line["input_tokens"] == "unavailable (provider did not report)"
        await store.aclose()

    asyncio.run(scenario())


def test_transport_failure_keeps_the_reservation(tmp_path):
    async def scenario():
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             10 ** 9)]
        store, provider, runner = start(
            tmp_path, [CallFailure("transport_timeout")], providers=plan)
        summary = await runner.run([make_chunk()])
        assert summary["outcomes"]["accepted"] == 0
        # An ambiguous timeout may have finished server-side: keep the tokens.
        assert summary["providers"][0]["token_budget_used"] > 0
        await store.aclose()

    asyncio.run(scenario())


def test_http_error_response_refunds_the_reservation(tmp_path):
    async def scenario():
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             10 ** 9)]
        steps = [CallFailure("http_failure", 503),
                 CallFailure("http_failure", 503)]
        store, provider, runner = start(tmp_path, steps, providers=plan)
        summary = await runner.run([make_chunk()])
        assert summary["outcomes"]["accepted"] == 0
        # A definitive HTTP error was returned before generation: not billed.
        assert summary["providers"][0]["token_budget_used"] == 0
        await store.aclose()

    asyncio.run(scenario())


def test_quality_unavailable_without_labels(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [])
        summary = await runner.run([make_chunk()])
        quality = summary["quality"]
        # Label-free metrics still report; only precision and recall wait for labels.
        assert quality["status"] == "label-free metrics only; precision and recall need labels"
        assert quality["labels"]["status"] == "no labels_path in configs/backend.yaml"
        assert quality["coverage"]["reviewed_labels"] == 0
        assert quality["entity_f1"]["status"] == "Not measured"
        assert quality["json_schema_pass_rate"]["value"] == 1.0
        await store.aclose()

    asyncio.run(scenario())


def test_quality_scored_against_reviewed_labels(tmp_path):
    async def scenario():
        from app.evaluation.extraction_benchmark import identity
        labels = {"chunk-1": {
            "reviewed": True,
            "source_hash": identity(TEXT),
            "entities": [{"canonical_name": "Acme Corp", "entity_type": "Company"},
                         {"canonical_name": "Widget Engine", "entity_type": "Technology"}],
            "relationships": [{"relationship_type": "DEVELOPS",
                               "source_entity": "Acme Corp",
                               "target_entity": "Widget Engine"}],
        }}
        labels_path = tmp_path / "labels.json"
        labels_path.write_text(json.dumps(labels), encoding="utf-8")
        store, provider, runner = start(tmp_path, [], labels_path=str(labels_path))
        summary = await runner.run([make_chunk()])
        quality = summary["quality"]
        assert quality["status"] == "scored against reviewed labels"
        assert quality["entity_f1"]["value"] == 1.0
        assert quality["relationship_f1"]["value"] == 1.0
        assert quality["coverage"]["reviewed_labels"] == 1
        await store.aclose()

    asyncio.run(scenario())


def test_event_log_records_failures_and_stop(tmp_path):
    async def scenario():
        store, provider, runner = start(
            tmp_path, [CallFailure("http_failure", 429)], concurrency=1)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert summary["stopped_early"]["category"] == "rate_limit"
        lines = (runner.folder / "events.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        events = [json.loads(line) for line in lines]
        kinds = [event["event"] for event in events]
        assert "attempt_failed" in kinds and "run_stopped" in kinds
        failed = [event for event in events if event["event"] == "attempt_failed"][0]
        assert failed["http_status"] == 429 and failed["chunk_id"] == "chunk-1"
        await store.aclose()

    asyncio.run(scenario())


def test_duplicate_entities_merge_to_one_node(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [], dynamic_id=True)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        nodes = summary["graph_nodes"]
        assert nodes["entity_mentions"] == 4
        assert nodes["unique_nodes"] == 2
        assert nodes["duplicates_merged"] == 2
        await store.aclose()

    asyncio.run(scenario())


def test_daily_cap_stops_the_run_with_an_event(tmp_path):
    async def scenario():
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             None, None, None, (), 2)]
        store, provider, runner = start(tmp_path, [], dynamic_id=True, providers=plan,
                                        concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 6)]
        summary = await runner.run(chunks)
        assert provider.calls == 2
        assert summary["stopped_early"]["category"] == "daily_cap"
        events = (runner.folder / "events.jsonl").read_text(encoding="utf-8")
        assert "daily_cap" in events
        await store.aclose()

    asyncio.run(scenario())


def test_served_model_comes_from_the_response_envelope(tmp_path):
    async def scenario():
        result = good_result()
        result["raw_envelope"] = json.dumps({"model": "google/gemma-4-31b-it:free"})
        store, provider, runner = start(tmp_path, [result, good_result()], dynamic_id=True,
                                        concurrency=1)
        await runner.run([make_chunk(1), make_chunk(2)])
        rows = [json.loads(line) for line in
                (runner.folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        served = sorted(row["served_model"] for row in rows)
        assert served[0] == "google/gemma-4-31b-it:free"
        assert served[1].startswith("unavailable")
        await store.aclose()

    asyncio.run(scenario())


def test_daily_cap_falls_through_to_the_second_provider(tmp_path):
    async def scenario():
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             None, None, None, (), 1),
                ProviderPlan("groq", "fake-groq", 4096, 100000.0, None,
                             None, None, None, (), 55)]
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        first = FakeProvider("openrouter", "fake:free", [], dynamic_id=True)
        second = FakeProvider("groq", "fake-groq", [], dynamic_id=True)
        runner = BackendRunner(make_plan(providers=plan, concurrency=1),
                               ONTOLOGY, store, tmp_path,
                               providers=[first, second])
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        # One OpenRouter call, then its cap of 1 sends the rest to Groq.
        assert first.calls == 1
        assert second.calls == 2
        assert summary["outcomes"]["accepted"] == 3
        assert summary["outcomes"]["remaining"] == 0
        assert summary["stopped_early"] is None
        await store.aclose()

    asyncio.run(scenario())


def test_run_stops_when_every_provider_hits_its_daily_cap(tmp_path):
    async def scenario():
        plan = [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                             None, None, None, (), 1),
                ProviderPlan("groq", "fake-groq", 4096, 100000.0, None,
                             None, None, None, (), 1)]
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        first = FakeProvider("openrouter", "fake:free", [], dynamic_id=True)
        second = FakeProvider("groq", "fake-groq", [], dynamic_id=True)
        runner = BackendRunner(make_plan(providers=plan, concurrency=1),
                               ONTOLOGY, store, tmp_path,
                               providers=[first, second])
        chunks = [make_chunk(number) for number in range(1, 5)]
        summary = await runner.run(chunks)
        assert summary["outcomes"]["accepted"] == 2
        assert summary["stopped_early"]["category"] == "daily_cap"
        assert summary["outcomes"]["remaining"] == 2
        assert summary["outcomes"]["dead_lettered"] == 0
        await store.aclose()

    asyncio.run(scenario())


def two_provider_plan():
    return [ProviderPlan("openrouter", "fake:free", 4096, 100000.0, None,
                         None, None, None, (), 50),
            ProviderPlan("groq", "fake-groq", 4096, 100000.0, None,
                         None, None, None, (), 55)]


def start_two(tmp_path, first_steps, second_steps, **overrides):
    store = fakeredis.aioredis.FakeRedis(decode_responses=True)
    first = FakeProvider("openrouter", "fake:free", first_steps, dynamic_id=True)
    second = FakeProvider("groq", "fake-groq", second_steps, dynamic_id=True)
    runner = BackendRunner(make_plan(providers=two_provider_plan(), **overrides),
                           ONTOLOGY, store, tmp_path, providers=[first, second])
    return store, first, second, runner


def test_rate_limit_falls_through_to_the_second_provider(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 429)], [], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        # chunk 1: OpenRouter 429, Groq answers. chunks 2-3: OpenRouter answers.
        assert first.calls == 3
        assert second.calls == 1
        assert summary["outcomes"]["accepted"] == 3
        assert summary["stopped_early"] is None
        await store.aclose()

    asyncio.run(scenario())


def test_run_stops_when_every_provider_is_rate_limited(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 429)],
            [CallFailure("http_failure", 429)], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        assert first.calls == 1
        assert second.calls == 1
        assert summary["outcomes"]["accepted"] == 0
        assert summary["outcomes"]["dead_lettered"] == 0
        assert summary["outcomes"]["remaining"] == 3
        assert summary["stopped_early"]["category"] == "rate_limit"
        await store.aclose()

    asyncio.run(scenario())


def test_authentication_error_disables_that_provider_and_the_run_continues(tmp_path):
    async def scenario():
        store, first, second, runner = start_two(
            tmp_path, [CallFailure("http_failure", 401)], [], concurrency=1)
        chunks = [make_chunk(number) for number in range(1, 4)]
        summary = await runner.run(chunks)
        # The rejected key is OpenRouter's problem: it is dropped, Groq serves all three.
        assert first.calls == 1
        assert second.calls == 3
        assert summary["outcomes"]["accepted"] == 3
        assert summary["stopped_early"] is None
        assert summary["providers"][0]["disabled"] is not None
        lines = (runner.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        kinds = [json.loads(line)["event"] for line in lines]
        assert "provider_disabled" in kinds
        await store.aclose()

    asyncio.run(scenario())
