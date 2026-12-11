"""Load and validate the Phase 1 backend configuration. No network, no calls."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import yaml

MAX_CONCURRENCY = 16
# Every Redis key the backend owns starts with this, so one A/B run can use a
# separate cache and separate stats without touching the real ones.
DEFAULT_KEY_PREFIX = "graphintel"
KEY_PREFIX_PATTERN = re.compile(r"^[a-z0-9][a-z0-9:_-]*$")
MAX_CHUNKS_PER_RUN = 1500
SUPPORTED_PROVIDERS = ("gemini", "openrouter", "groq")
# Groq has no :free id suffix; free-tier membership is per account, so the
# free models are an explicit list (console.groq.com/docs/rate-limits).
FREE_GROQ_MODELS = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b")
# Gemini free-tier text models (ai.google.dev/gemini-api/docs/pricing, Dec 10).
# Gemini 4 Carbon, Neon and Argon are paid only, so they are absent on purpose.
FREE_GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash",
                      "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                      "gemini-3-flash-preview")


class BackendConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ProviderPlan:
    provider: str
    model: str
    max_output_tokens: int
    rpm: float
    tpm: Optional[int]
    token_budget: Optional[int] = None
    max_prompt_price_per_million: Optional[float] = None
    max_completion_price_per_million: Optional[float] = None
    fallback_models: tuple = ()
    daily_request_cap: Optional[int] = None


@dataclass(frozen=True)
class BreakerPlan:
    failure_streak_to_open: int
    cooldown_seconds: float


@dataclass(frozen=True)
class RetryPlan:
    per_provider_attempts: int
    base_seconds: float
    max_wait_seconds: float


@dataclass(frozen=True)
class BackendPlan:
    redis_url: str
    concurrency: int
    result_ttl_seconds: int
    lock_ttl_seconds: int
    chunk_count: int
    live_authorized: bool
    providers: List[ProviderPlan]
    breaker: BreakerPlan
    retry: RetryPlan
    labels_path: Optional[str] = None
    allow_paid: bool = False
    key_prefix: str = DEFAULT_KEY_PREFIX
    section_aware: bool = True


def check_chunk_count(value) -> int:
    return _positive_int(value, "chunk_count", 1, MAX_CHUNKS_PER_RUN)


def check_key_prefix(value) -> str:
    prefix = str(value).strip()
    if not KEY_PREFIX_PATTERN.match(prefix):
        raise BackendConfigError(
            "key_prefix must start with a letter or digit and use only lowercase "
            "letters, digits, colon, dash or underscore")
    return prefix


def check_max_output_tokens(value) -> int:
    return _positive_int(value, "max_output_tokens", 1, 65536)


def check_batch_size(value) -> int:
    return _positive_int(value, "batch_size", 1, 8)


def check_labels_path(value) -> str:
    path = str(value).strip()
    if not path:
        raise BackendConfigError("labels_path must be a path or null")
    return path


def check_section_aware(value) -> bool:
    if type(value) is not bool:
        raise BackendConfigError("section_aware must be true or false")
    return value


def _positive_int(raw, name: str, minimum: int, maximum: int) -> int:
    if type(raw) is not int or not minimum <= raw <= maximum:
        raise BackendConfigError(name + " must be a whole number between "
                                 + str(minimum) + " and " + str(maximum))
    return raw


def _positive_number(raw, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise BackendConfigError(name + " must be a positive number")
    if not math.isfinite(raw) or raw <= 0:
        raise BackendConfigError(name + " must be a positive number")
    return float(raw)


def _require_free_model(provider: str, model: str, allow_paid: bool) -> None:
    # Groq and Gemini have no ":free" suffix, so their free ids are explicit lists.
    free_models = {"groq": FREE_GROQ_MODELS, "gemini": FREE_GEMINI_MODELS}.get(provider)
    if free_models is None or allow_paid or model in free_models:
        return
    raise BackendConfigError(
        provider.capitalize() + " backend execution is free-only unless "
        "allow_paid: true; the model must be one of " + ", ".join(free_models))


def _parse_provider(raw, position: int, allow_paid: bool) -> ProviderPlan:
    if not isinstance(raw, dict):
        raise BackendConfigError("provider " + str(position) + " must be a mapping")
    name = raw.get("provider")
    if name not in SUPPORTED_PROVIDERS:
        raise BackendConfigError("provider " + str(position) + " must be one of "
                                 + ", ".join(SUPPORTED_PROVIDERS))
    model = str(raw.get("model") or "").strip()
    if not model or "FILL" in model or "<" in model:
        raise BackendConfigError(
            "provider " + str(position) + " has no model yet; fill it on run "
            "day (Gemini: AI Studio free tier; OpenRouter: a :free id that "
            "passes check_models.py)")
    if name == "openrouter" and not model.endswith(":free") and not allow_paid:
        raise BackendConfigError(
            "OpenRouter backend execution is free-only unless allow_paid: true; "
            "the model must end in :free or allow_paid must be set after a "
            "spend limit is approved")
    _require_free_model(name, model, allow_paid)
    max_output = _positive_int(raw.get("max_output_tokens"), "max_output_tokens", 1, 65536)
    rpm = _positive_number(raw.get("rpm"), "rpm of provider " + str(position))
    tpm_raw = raw.get("tpm")
    tpm = None
    if tpm_raw is not None:
        tpm = _positive_int(tpm_raw, "tpm of provider " + str(position), 1, 10 ** 9)
    budget_raw = raw.get("token_budget")
    token_budget = None
    if budget_raw is not None:
        token_budget = _positive_int(budget_raw, "token_budget of provider "
                                     + str(position), 1, 10 ** 12)
    prompt_price = raw.get("max_prompt_price_per_million")
    completion_price = raw.get("max_completion_price_per_million")
    if (prompt_price is None) != (completion_price is None):
        raise BackendConfigError(
            "max_prompt_price_per_million and max_completion_price_per_million "
            "of provider " + str(position) + " come as a pair")
    if prompt_price is not None:
        if name != "openrouter":
            raise BackendConfigError(
                "price ceilings of provider " + str(position) + " only apply "
                "to openrouter routing")
        prompt_price = _positive_number(
            prompt_price, "max_prompt_price_per_million of provider " + str(position))
        completion_price = _positive_number(
            completion_price, "max_completion_price_per_million of provider " + str(position))
    if (name == "openrouter" and not model.endswith(":free") and allow_paid
            and (token_budget is None or prompt_price is None)):
        raise BackendConfigError(
            "a paid openrouter model needs token_budget and both price "
            "ceilings, so the approved spend stays a verified dollar cap")
    fallbacks = raw.get("fallback_models") or []
    if not isinstance(fallbacks, list) or not all(isinstance(m, str) and m.strip() for m in fallbacks):
        raise BackendConfigError("fallback_models must be a list of model ids")
    if fallbacks and name != "openrouter":
        raise BackendConfigError("fallback_models only apply to openrouter")
    if name == "openrouter" and not allow_paid and not all(m.endswith(":free") for m in fallbacks):
        raise BackendConfigError("every fallback model must end in :free unless allow_paid: true")
    cap_raw = raw.get("daily_request_cap")
    cap = None if cap_raw is None else _positive_int(cap_raw, "daily_request_cap", 1, 10 ** 6)
    return ProviderPlan(name, model, max_output, rpm, tpm, token_budget,
                        prompt_price, completion_price, tuple(m.strip() for m in fallbacks), cap)


def _parse_breaker(raw) -> BreakerPlan:
    if not isinstance(raw, dict):
        raise BackendConfigError("breaker settings required")
    streak = _positive_int(raw.get("failure_streak_to_open"), "failure_streak_to_open", 1, 20)
    cooldown = _positive_number(raw.get("cooldown_seconds"), "cooldown_seconds")
    return BreakerPlan(streak, cooldown)


def _parse_retry(raw) -> RetryPlan:
    if not isinstance(raw, dict):
        raise BackendConfigError("retry settings required")
    attempts = _positive_int(raw.get("per_provider_attempts"), "per_provider_attempts", 1, 4)
    base = _positive_number(raw.get("base_seconds"), "base_seconds")
    ceiling = _positive_number(raw.get("max_wait_seconds"), "max_wait_seconds")
    if base > ceiling:
        raise BackendConfigError("base_seconds exceeds max_wait_seconds")
    return RetryPlan(attempts, base, ceiling)


def load_backend_config(path: Path) -> BackendPlan:
    """Read configs/backend.yaml into a validated plan, or fail with one clear line."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BackendConfigError("backend config not found: " + str(path)) from None
    except yaml.YAMLError:
        raise BackendConfigError("backend config is not valid YAML: " + str(path)) from None
    if not isinstance(raw, dict) or not isinstance(raw.get("backend"), dict):
        raise BackendConfigError("backend config needs a top-level 'backend' mapping")
    section = raw["backend"]

    redis_url = str(section.get("redis_url") or "").strip()
    if not redis_url.startswith("redis://"):
        raise BackendConfigError("redis_url must start with redis://")
    live = section.get("live_authorized")
    if type(live) is not bool:
        raise BackendConfigError("live_authorized must be true or false")
    allow_paid = section.get("allow_paid", False)
    if type(allow_paid) is not bool:
        raise BackendConfigError("allow_paid must be true or false")

    providers_raw = section.get("providers")
    if not isinstance(providers_raw, list) or not providers_raw:
        raise BackendConfigError("at least one provider required, primary first")
    providers = [_parse_provider(item, index + 1, allow_paid)
                 for index, item in enumerate(providers_raw)]
    names = [item.provider for item in providers]
    if len(set(names)) != len(names):
        raise BackendConfigError("each provider may appear once, primary first")
    section_aware = check_section_aware(section.get("section_aware", True))
    key_prefix = check_key_prefix(section.get("key_prefix", DEFAULT_KEY_PREFIX))
    labels_path = section.get("labels_path")
    if labels_path is not None:
        labels_path = check_labels_path(labels_path)

    return BackendPlan(
        redis_url=redis_url,
        concurrency=_positive_int(section.get("concurrency"), "concurrency", 1, MAX_CONCURRENCY),
        result_ttl_seconds=_positive_int(section.get("result_ttl_seconds"), "result_ttl_seconds", 60, 30 * 86400),
        lock_ttl_seconds=_positive_int(section.get("lock_ttl_seconds"), "lock_ttl_seconds", 10, 3600),
        chunk_count=check_chunk_count(section.get("chunk_count")),
        live_authorized=live,
        providers=providers,
        breaker=_parse_breaker(section.get("breaker")),
        retry=_parse_retry(section.get("retry")),
        labels_path=str(labels_path).strip() if labels_path is not None else None,
        allow_paid=allow_paid,
        key_prefix=key_prefix,
        section_aware=section_aware,
    )
