"""Offline tests for the backend configuration loader."""
from __future__ import annotations

import pytest

from app.extraction.backend_config import BackendConfigError, load_backend_config

VALID = """
backend:
  redis_url: redis://localhost:6379/0
  concurrency: 4
  chunk_count: 500
  result_ttl_seconds: 604800
  lock_ttl_seconds: 300
  live_authorized: false
  allow_paid: false
  providers:
    - provider: openrouter
      model: vendor/name:free
      max_output_tokens: 4096
      rpm: 20
      tpm: null
  breaker:
    failure_streak_to_open: 3
    cooldown_seconds: 60
  retry:
    per_provider_attempts: 2
    base_seconds: 2
    max_wait_seconds: 60
"""


def write(tmp_path, text):
    path = tmp_path / "backend.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_config_loads(tmp_path):
    plan = load_backend_config(write(tmp_path, VALID))
    assert plan.concurrency == 4
    assert plan.chunk_count == 500
    assert plan.live_authorized is False
    assert plan.allow_paid is False
    assert [item.provider for item in plan.providers] == ["openrouter"]
    assert plan.providers[0].rpm == 20
    assert plan.providers[0].tpm is None
    assert plan.breaker.failure_streak_to_open == 3
    assert plan.retry.per_provider_attempts == 2


def test_allow_paid_defaults_to_false(tmp_path):
    plan = load_backend_config(write(tmp_path, VALID.replace("  allow_paid: false\n", "")))
    assert plan.allow_paid is False


def test_placeholder_model_rejected(tmp_path):
    with pytest.raises(BackendConfigError, match="no model yet"):
        load_backend_config(write(tmp_path, VALID.replace("vendor/name:free",
                                                          "FILL-ON-RUN-DAY")))


def test_openrouter_priced_model_rejected_without_allow_paid(tmp_path):
    with pytest.raises(BackendConfigError, match="allow_paid"):
        load_backend_config(write(tmp_path, VALID.replace("vendor/name:free",
                                                          "deepseek/deepseek-v4-flash")))


def test_openrouter_priced_model_loads_with_allow_paid(tmp_path):
    text = VALID.replace("vendor/name:free", "deepseek/deepseek-v4-flash")
    text = text.replace("allow_paid: false", "allow_paid: true")
    text = text.replace("      tpm: null\n",
                        "      tpm: null\n      token_budget: 2000000\n"
                        "      max_prompt_price_per_million: 0.18\n"
                        "      max_completion_price_per_million: 0.50\n")
    plan = load_backend_config(write(tmp_path, text))
    assert plan.providers[0].model == "deepseek/deepseek-v4-flash"
    assert plan.allow_paid is True
    assert plan.providers[0].token_budget == 2000000
    assert plan.providers[0].max_prompt_price_per_million == 0.18
    assert plan.providers[0].max_completion_price_per_million == 0.5


def test_priced_model_needs_budget_and_price_ceilings(tmp_path):
    text = VALID.replace("vendor/name:free", "deepseek/deepseek-v4-flash")
    text = text.replace("allow_paid: false", "allow_paid: true")
    with pytest.raises(BackendConfigError, match="verified dollar cap"):
        load_backend_config(write(tmp_path, text))


def test_price_ceilings_come_as_a_pair(tmp_path):
    text = VALID.replace("      tpm: null\n",
                         "      tpm: null\n      max_prompt_price_per_million: 0.18\n")
    with pytest.raises(BackendConfigError, match="pair"):
        load_backend_config(write(tmp_path, text))


def test_price_ceilings_are_openrouter_only(tmp_path):
    text = VALID.replace("provider: openrouter", "provider: gemini")
    text = text.replace("model: vendor/name:free", "model: gemini-4-hydrogen")
    text = text.replace("      tpm: null\n",
                        "      tpm: null\n      max_prompt_price_per_million: 0.18\n"
                        "      max_completion_price_per_million: 0.50\n")
    with pytest.raises(BackendConfigError, match="openrouter"):
        load_backend_config(write(tmp_path, text))


def test_allow_paid_must_be_boolean(tmp_path):
    with pytest.raises(BackendConfigError, match="allow_paid"):
        load_backend_config(write(tmp_path, VALID.replace("allow_paid: false",
                                                          "allow_paid: yes please")))


def test_live_flag_must_be_boolean(tmp_path):
    with pytest.raises(BackendConfigError, match="live_authorized"):
        load_backend_config(write(tmp_path, VALID.replace("live_authorized: false",
                                                          "live_authorized: yes please")))


def test_chunk_count_stays_inside_bounds(tmp_path):
    with pytest.raises(BackendConfigError, match="chunk_count"):
        load_backend_config(write(tmp_path, VALID.replace("chunk_count: 500",
                                                          "chunk_count: 5000")))


def test_duplicate_provider_rejected(tmp_path):
    second = ("    - provider: openrouter\n      model: other/name:free\n"
              "      max_output_tokens: 4096\n      rpm: 20\n      tpm: null\n")
    with pytest.raises(BackendConfigError, match="once"):
        load_backend_config(write(tmp_path, VALID.replace(
            "  breaker:", second + "  breaker:")))


FALLBACK = "      fallback_models:\n        - other/name:free\n      daily_request_cap: 50\n"


def test_fallback_models_and_daily_cap_load(tmp_path):
    text = VALID.replace("      rpm: 20\n", FALLBACK + "      rpm: 20\n")
    item = load_backend_config(write(tmp_path, text)).providers[0]
    assert item.fallback_models == ("other/name:free",)
    assert item.daily_request_cap == 50


def test_paid_fallback_rejected_without_allow_paid(tmp_path):
    text = VALID.replace("      rpm: 20\n", FALLBACK.replace("other/name:free", "other/name") + "      rpm: 20\n")
    with pytest.raises(BackendConfigError, match="fallback model"):
        load_backend_config(write(tmp_path, text))


GROQ = ("    - provider: groq\n      model: qwen/qwen3.8-27b\n"
        "      max_output_tokens: 4096\n      rpm: 2\n      tpm: null\n"
        "      daily_request_cap: 55\n")


def test_groq_free_model_loads(tmp_path):
    plan = load_backend_config(write(tmp_path, VALID.replace("      tpm: null\n",
                                                             "      tpm: null\n" + GROQ)))
    assert [item.provider for item in plan.providers] == ["openrouter", "groq"]
    assert plan.providers[1].model == "qwen/qwen3.8-27b"
    assert plan.providers[1].daily_request_cap == 55


def test_groq_model_outside_the_free_list_rejected(tmp_path):
    text = VALID.replace("      tpm: null\n",
                         "      tpm: null\n" + GROQ.replace("qwen/qwen3.8-27b", "meta-llama/llama-4-maverick-17b-128e-instruct"))
    with pytest.raises(BackendConfigError, match="free-only"):
        load_backend_config(write(tmp_path, text))


def test_groq_any_model_loads_when_paid_allowed(tmp_path):
    text = VALID.replace("  allow_paid: false", "  allow_paid: true")
    text = text.replace("      tpm: null\n",
                        "      tpm: null\n" + GROQ.replace("qwen/qwen3.8-27b", "meta-llama/llama-4-maverick-17b-128e-instruct"))
    plan = load_backend_config(write(tmp_path, text))
    assert plan.providers[1].model == "meta-llama/llama-4-maverick-17b-128e-instruct"
