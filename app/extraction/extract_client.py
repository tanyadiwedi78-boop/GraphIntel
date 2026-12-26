"""The request envelope for one extraction call: a static system message plus the chunk.

app/extraction/providers.py sends one user message and always asks for a strict
JSON schema. This phase needs two things it does not offer: the instructions in a
system message so the same bytes are sent every time (a provider that caches
prompt prefixes can then cache them), and a plain json_object request for a
provider that refuses the strict schema. So the body is built here, and the
provider class is still used for everything else: the key check, the endpoint,
reading the answer out of the envelope, and the error mapping helpers.

Nothing here retries, paces, or judges an answer; 02_extract.py owns that.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import http.client
import json
import os
import time
from typing import Any, Dict, Optional
from urllib.error import HTTPError
from urllib.request import Request

from app.extraction.extract_prompts import gemini_response_schema
from app.extraction.providers import (CallFailure, JSONProvider, error_body_text,
                                      first_finish_reason, provider_error_codes,
                                      provider_error_message, transport_cause,
                                      transport_detail, transport_kind)

SCHEMA_MODE = "schema"


def retry_after_seconds(value: Optional[str]) -> Optional[float]:
    """The Retry-After header as seconds, or None when it is absent or an HTTP date.

    A provider that says how long to wait is obeyed; one that sends a date instead is
    left to the ordinary backoff rather than parsed into a wrong number.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    if seconds < 0:
        return None
    return seconds
JSON_OBJECT_MODE = "json_object"


class Client:
    """One provider's caller: same transport, our body, and a mode that can fall back."""

    def __init__(self, provider: str, model: str, max_output_tokens: int,
                 timeout: float = 120, opener: Optional[Any] = None,
                 temperature: float = 0.0) -> None:
        self.transport = JSONProvider(provider, model, max_output_tokens, timeout=timeout,
                                      opener=opener, temperature=temperature)
        self.provider = provider
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.mode = SCHEMA_MODE

    def ready(self) -> None:
        """Fail before the first request when the key is not set."""
        self.transport.ready()

    def use_json_object(self) -> None:
        """Stop asking for a strict schema for the rest of this provider's run."""
        self.mode = JSON_OBJECT_MODE

    def body(self, system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """The documented request body for this provider, with the system message set."""
        if self.provider == "gemini":
            return self.gemini_body(system, user, schema)
        if self.provider == "openrouter":
            return self.openai_style_body(system, user, schema, groq=False)
        if self.provider == "groq":
            return self.openai_style_body(system, user, schema, groq=True)
        raise ValueError("provider not supported by this phase: " + self.provider)

    def gemini_body(self, system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Gemini takes the system message in its own field and a MIME type for JSON."""
        generation: Dict[str, Any] = {"maxOutputTokens": self.max_output_tokens,
                                      "temperature": self.temperature,
                                      "responseMimeType": "application/json",
                                      "thinkingConfig": {"thinkingLevel": "LOW"}}
        if self.mode == SCHEMA_MODE:
            # Whatever schema the caller built, Gemini only ever receives the keys its
            # responseSchema message has a field for. The full schema still judges the
            # answer on the way back.
            generation["responseSchema"] = gemini_response_schema(schema)
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": generation}

    def openai_style_body(self, system: str, user: str, schema: Dict[str, Any],
                          groq: bool) -> Dict[str, Any]:
        """OpenRouter and Groq share the chat envelope; only the extras differ."""
        body: Dict[str, Any] = {"model": self.model,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}],
                                "max_tokens": self.max_output_tokens,
                                "temperature": self.temperature}
        if self.mode == SCHEMA_MODE:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "extraction", "strict": True,
                                                       "schema": schema}}
        else:
            body["response_format"] = {"type": "json_object"}
        if groq:
            # Reasoning off, so thinking tokens cannot eat the 450 output cap.
            body["reasoning_effort"] = "none"
        if self.provider == "openrouter" and self.mode == SCHEMA_MODE:
            # Only route to endpoints that can enforce the schema.
            body["provider"] = {"require_parameters": True}
        return body

    def call(self, system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """One request, and the same answer shape JSONProvider.call returns."""
        url, headers = self.transport.endpoint()
        if not os.environ.get(self.transport.key_variable(), "").strip():
            raise ValueError("provider key missing; no request sent")
        body = self.body(system, user, schema)
        headers["Content-Type"] = "application/json"
        request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        started = time.monotonic()
        try:
            with self.transport.opener.open(request, timeout=self.transport.timeout) as response:
                raw = response.read().decode("utf-8")
                status = response.status
        except HTTPError as error:
            body_text = error_body_text(error)
            raise CallFailure("http_failure", error.code,
                              retry_after_seconds(error.headers.get("Retry-After")
                                                  if error.headers else None),
                              provider_codes=provider_error_codes(body_text),
                              body=body_text,
                              message=provider_error_message(body_text)) from None
        except (OSError, EOFError, http.client.HTTPException) as error:
            cause = transport_cause(error)
            raise CallFailure(transport_kind(cause), detail=transport_detail(cause)) from None
        elapsed = time.monotonic() - started
        data = None
        try:
            data = json.loads(raw)
            text = self.transport.output_text(data)
        except (ValueError, KeyError, TypeError, AttributeError):
            # No text came back at all. That is a failed call, not an answer that failed
            # the schema, and the body is kept so the next run can name the cause.
            reason = str(first_finish_reason(data) or "")
            message = ("the provider returned no usable text (http " + str(status)
                       + (", finish reason " + reason if reason else "") + ")")
            if reason.upper() == "MAX_TOKENS":
                message = message + "; the answer was cut off at the output token limit"
            raise CallFailure("unusable_response", status, None, detail=reason,
                              body=raw[:2000], message=message) from None
        return {"raw_envelope": raw, "raw_text": text, "http_status": status,
                "request_seconds": elapsed,
                "usage": data.get("usage") or data.get("usageMetadata"),
                "outcome": "returned", "finish_reason": first_finish_reason(data),
                "mode": self.mode}


def rejects_strict_schema(error: CallFailure) -> bool:
    """True when a provider's refusal is about the response format, not the content."""
    if error.status not in (400, 404, 422):
        return False
    text = (str(error.message or "") + " " + str(error.body or "")).lower()
    for marker in ("response_format", "json_schema", "responseformat", "responseschema",
                   "schema", "structured"):
        if marker in text:
            return True
    return False


def is_quota_message(error: CallFailure) -> bool:
    """A free-tier quota or payment wall, which no retry can fix."""
    text = (str(error.message or "") + " " + str(error.body or "")).lower()
    for marker in ("quota", "exceeded your current quota", "billing", "insufficient_quota",
                   "payment", "credit", "free tier", "free-tier", "resource_exhausted"):
        if marker in text:
            return True
    return False
