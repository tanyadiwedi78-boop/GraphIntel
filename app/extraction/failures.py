"""Classify saved outcomes without treating unknown requests as safe retries."""

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

SAFETY_REASONS = ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "SPII")
RETRYABLE_HTTP = (500, 502, 503, 504)
# HTTP 400 codes that describe one bad generation rather than a broken request.
# Groq reports a failed strict-schema generation this way, and an over-long
# chunk the same way on some API versions.
CHUNK_LEVEL_400_CODES = frozenset({"json_validate_failed", "context_length_exceeded"})
# Codes and phrases a provider uses when the model id itself is the problem, so
# calling it again with the same id can only fail the same way.
MODEL_REJECTED_CODES = frozenset({"model_not_found", "model_not_available",
                                  "invalid_model", "model_decommissioned"})
MODEL_REJECTED_PHRASES = ("not a valid model", "no endpoints found", "model not found",
                          "model_not_found", "unknown model", "does not exist",
                          "not found for model", "is not found")


@dataclass(frozen=True)
class Failure:
    category: str
    reason: str
    retryable: bool = False
    systemic: bool = False
    ambiguous: bool = False


def envelope_failure(result: Dict[str, Any]) -> Optional[Failure]:
    raw_envelope = result.get("raw_envelope")
    if not isinstance(raw_envelope, str):
        return None
    try:
        envelope = json.loads(raw_envelope)
    except (ValueError, TypeError):
        return Failure("schema_error", "Provider envelope was not valid JSON.")
    if not isinstance(envelope, dict):
        return Failure("schema_error", "Provider envelope was not an object.")

    feedback = envelope.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return Failure("safety_block", "Provider blocked the request.", systemic=True)
    candidates = envelope.get("candidates") or []
    choices = envelope.get("choices") or []
    if not isinstance(candidates, list) or not isinstance(choices, list):
        return Failure("schema_error", "Provider candidates or choices were malformed.")
    for candidate in candidates + choices:
        if not isinstance(candidate, dict):
            continue
        finish_reason = candidate.get("finishReason") or candidate.get("finish_reason")
        message = candidate.get("message") or {}
        refused = isinstance(message, dict) and message.get("refusal")
        if (
            finish_reason in SAFETY_REASONS
            or finish_reason == "content_filter"
            or refused
        ):
            return Failure(
                "safety_block",
                "Provider refused or filtered the output.",
                systemic=True,
            )
        if finish_reason in ("MAX_TOKENS", "length"):
            return Failure(
                "truncated_output",
                "Provider reported an output limit; review token settings.",
            )
    return None


def finish_reason(result: Dict[str, Any]) -> Optional[str]:
    # The provider's own stop reason, kept even when the answer was unusable.
    recorded = result.get("finish_reason")
    if isinstance(recorded, str):
        return recorded
    raw_envelope = result.get("raw_envelope")
    if not isinstance(raw_envelope, str):
        return None
    try:
        envelope = json.loads(raw_envelope)
    except (ValueError, TypeError):
        return None
    if not isinstance(envelope, dict):
        return None
    candidates = envelope.get("candidates")
    choices = envelope.get("choices")
    both = (candidates if isinstance(candidates, list) else []) + (
        choices if isinstance(choices, list) else [])
    for candidate in both:
        if not isinstance(candidate, dict):
            continue
        reason = candidate.get("finishReason") or candidate.get("finish_reason")
        if isinstance(reason, str):
            return reason
    return None


def provider_code(result: Dict[str, Any]) -> Optional[str]:
    # The provider's own short error code, when its body carried one.
    codes = result.get("provider_codes")
    if not isinstance(codes, dict):
        return None
    for key in ("code", "type"):
        value = codes.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def model_rejected(result: Dict[str, Any]) -> bool:
    """True when the provider refused the model id rather than this request."""
    codes = result.get("provider_codes")
    if isinstance(codes, dict):
        for key in ("code", "type"):
            value = codes.get(key)
            if isinstance(value, str) and value.lower() in MODEL_REJECTED_CODES:
                return True
        for reason in codes.get("reasons") or []:
            if str(reason).lower() in MODEL_REJECTED_CODES:
                return True
    message = str(result.get("error_message") or "").lower()
    for phrase in MODEL_REJECTED_PHRASES:
        if phrase in message:
            return True
    return False


def transport_failure(result: Dict[str, Any]) -> Optional[Failure]:
    status = result.get("http_status")
    outcome = str(result.get("outcome", ""))
    if status in (401, 403):
        return Failure(
            "authentication_error",
            "Credentials or access were rejected.",
            systemic=True,
        )
    if status == 429:
        return Failure(
            "rate_limit",
            "HTTP 429: provider rate limit. With another provider configured "
            "the chunk moves on; when every provider is limited the run stops.",
            systemic=True,
        )
    if status in (400, 404) and model_rejected(result):
        # The id is wrong or withdrawn. Every later chunk would fail the same
        # way, so the provider is taken out of this run instead of retried.
        return Failure(
            "model_unavailable",
            "The provider rejected the model id.",
            systemic=True,
        )
    code = provider_code(result)
    if status == 400 and code in CHUNK_LEVEL_400_CODES:
        # One chunk's generation failed, or the chunk is longer than the model
        # can take. That is not a broken request, so it must never stop the run.
        if code == "json_validate_failed":
            return Failure(
                "schema_error",
                "Provider reported that the generated JSON failed its schema.",
                retryable=True,
            )
        return Failure(
            "request_too_large",
            "The chunk is larger than this model's context window.",
        )
    if status == 413:
        # One request above the provider's per-minute token ceiling. The same
        # bytes never fit, so the chunk moves on instead of being retried.
        return Failure(
            "request_too_large",
            "One request is larger than the provider's per-request token limit.",
        )
    if outcome == "http_failure_retry_after_unparseable":
        return Failure(
            "request_error",
            "Retry-After could not be interpreted safely.",
            systemic=True,
        )
    if "transport" in outcome:
        category = "timeout" if "timeout" in outcome else "unknown_error"
        return Failure(
            category,
            "Transport outcome needs reconciliation before another call.",
            systemic=True,
            ambiguous=True,
        )
    if status in RETRYABLE_HTTP:
        return Failure(
            "server_error",
            "Provider returned HTTP " + str(status) + ".",
            retryable=True,
        )
    if status is not None and status >= 400:
        return Failure(
            "request_error",
            "Provider rejected the request with HTTP " + str(status) + ".",
            systemic=True,
        )
    return None


def classify_failure(
    result: Dict[str, Any], record: Dict[str, Any]
) -> Optional[Failure]:
    transport = transport_failure(result)
    if transport is not None:
        return transport
    provider_failure = envelope_failure(result)
    if provider_failure is not None:
        return provider_failure
    if record.get("accepted"):
        return None
    raw_text = result.get("raw_text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return Failure(
            "empty_output",
            "No usable output text was returned; review the saved response.",
        )
    return Failure(
        "schema_error",
        "Returned text failed schema or source-evidence validation.",
        retryable=True,
    )
