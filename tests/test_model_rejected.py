"""A rejected model id takes that provider out of the run after one call."""
from __future__ import annotations

import asyncio

from app.extraction.failures import classify_failure, model_rejected
from app.extraction.providers import CallFailure
from tests.test_backend_runner import good_result, make_chunk, start, start_two


def test_a_model_error_is_recognised_from_codes_or_words():
    assert model_rejected({"http_status": 404, "provider_codes": {"code": "model_not_found"}})
    assert model_rejected({"http_status": 400,
                           "error_message": "baidu/ernie:free is not a valid model ID"})
    assert model_rejected({"http_status": 404,
                           "error_message": "No endpoints found for meta/muse-ember-1.1:free"})
    assert not model_rejected({"http_status": 400,
                               "provider_codes": {"code": "json_validate_failed"}})


def test_a_model_rejection_is_its_own_category_and_not_retried():
    failure = classify_failure(
        {"http_status": 404, "outcome": "http_failure",
         "error_message": "No endpoints found for gone/model:free"}, {"accepted": False})
    assert failure.category == "model_unavailable"
    assert failure.retryable is False


def test_one_rejection_disables_the_provider_and_the_next_one_finishes_the_chunk(tmp_path):
    async def scenario():
        rejected = CallFailure("http_failure", 404,
                               message="No endpoints found for gone/model:free")
        store, first, second, runner = start_two(tmp_path, [rejected], [], concurrency=1)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        # One call on the broken provider, then it is out of the run for good.
        assert first.calls == 1
        assert summary["outcomes"]["accepted"] == 2
        disabled = summary["providers"][0]["disabled"]
        assert "model id" in disabled
        assert "No endpoints found" in disabled
        await store.aclose()

    asyncio.run(scenario())


def test_every_provider_rejecting_its_model_stops_the_run_and_says_so(tmp_path):
    async def scenario():
        rejected = CallFailure("http_failure", 404, message="model not found")
        store, provider, runner = start(tmp_path, [rejected], concurrency=1)
        summary = await runner.run([make_chunk(1), make_chunk(2)])
        assert summary["stopped_early"]["category"] == "model_unavailable"
        assert "Every provider was disabled" in summary["stopped_early"]["reason"]
        # Neither chunk is dead-lettered: they need the next run, not a review.
        assert summary["outcomes"]["remaining"] == 2
        assert summary["outcomes"]["dead_lettered"] == 0
        await store.aclose()

    asyncio.run(scenario())
