"""What the provider said is kept, per provider, deduplicated."""
from __future__ import annotations

import asyncio
import json

from app.extraction.providers import CallFailure, provider_error_message
from tests.test_backend_runner import good_result, make_chunk, start


def read_lines(folder, name):
    files = list(folder.glob("*/" + name))
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def test_the_providers_own_message_is_read_from_its_error_body():
    body = json.dumps({"error": {"message": "baidu/ernie-5.5-flash-preview:free is not a valid model ID",
                                 "code": 400}})
    assert provider_error_message(body) == "baidu/ernie-5.5-flash-preview:free is not a valid model ID"
    assert provider_error_message("plain text refusal") == "plain text refusal"
    assert provider_error_message(None) is None


def test_the_same_message_twice_is_one_row(tmp_path):
    async def scenario():
        failure = CallFailure("http_failure", 400,
                              provider_codes={"code": "json_validate_failed"},
                              message="Failed to validate JSON. Please adjust your prompt.")
        store, provider, runner = start(tmp_path, [failure, failure])
        summary = await runner.run([make_chunk(1)])
        assert summary["outcomes"]["dead_lettered"] == 1
        events = [row for row in read_lines(tmp_path, "events.jsonl")
                  if row["event"] == "attempt_failed"]
        assert len(events) == 2
        assert events[0]["http_status"] == 400
        assert events[0]["error_message"].startswith("Failed to validate JSON")
        assert summary["providers"][0]["errors"] == [
            {"http_status": 400,
             "message": "Failed to validate JSON. Please adjust your prompt.",
             "count": 2}]
        await store.aclose()

    asyncio.run(scenario())


def test_a_rejected_model_id_is_recorded_once(tmp_path):
    async def scenario():
        failure = CallFailure("http_failure", 404,
                              message="No endpoints found for baidu/ernie-5.5-flash-preview:free")
        store, provider, runner = start(tmp_path, [failure])
        summary = await runner.run([make_chunk(1)])
        assert summary["providers"][0]["errors"] == [
            {"http_status": 404,
             "message": "No endpoints found for baidu/ernie-5.5-flash-preview:free",
             "count": 1}]
        await store.aclose()

    asyncio.run(scenario())


def test_a_validation_failure_with_no_provider_message_still_gets_a_row(tmp_path):
    async def scenario():
        store, provider, runner = start(tmp_path, [good_result('{"entities": "not a list"}')])
        summary = await runner.run([make_chunk(1)])
        errors = summary["providers"][0]["errors"]
        assert errors[0]["http_status"] == 200
        assert errors[0]["message"].startswith("Returned text failed schema")
        await store.aclose()

    asyncio.run(scenario())
