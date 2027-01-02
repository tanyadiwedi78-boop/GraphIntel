"""Prompt, model call, parsing and the evidence gate.

The gate is code, not a sentence in the prompt. An answer is accepted only if every
quote it cites appears verbatim in a chunk that was actually retrieved, so a citation
to a chunk outside the retrieved set fails the row.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rag_arms.corpus.index import RetrievedChunk

WHITESPACE_PATTERN = re.compile(r"\s+")
NON_WORD_PATTERN = re.compile(r"[^a-z0-9 ]+")
MIN_QUOTE_CHARACTERS = 10


@dataclass
class Citation:
    """One quote the answer says it took from one chunk."""

    chunk_id: str
    quote: str


@dataclass
class Answer:
    """What the answer step produced, whatever produced it."""

    text: str
    citations: List[Citation]
    refused: bool
    reason: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    grounded: bool = False
    gate_reasons: List[str] = field(default_factory=list)


@dataclass
class GateResult:
    """The gate's verdict on one answer."""

    grounded: bool
    reasons: List[str]


@dataclass
class ModelReply:
    """One call to the answer model, successful or not."""

    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    error: str


def format_evidence(chunks: Sequence[RetrievedChunk]) -> str:
    """Numbered passages, each with the chunk id the model must cite."""
    if not chunks:
        return "(no passages were retrieved)"
    lines: List[str] = []
    for position, chunk in enumerate(chunks, start=1):
        lines.append(f"[{position}] chunk_id: {chunk.chunk_id}")
        lines.append(chunk.text)
        lines.append("")
    return "\n".join(lines).strip()


def render_answer_prompt(template: str, question_text: str, chunks: Sequence[RetrievedChunk]) -> str:
    """The one answer prompt, with the question and the retrieved passages filled in."""
    prompt = template.replace("{question}", question_text)
    prompt = prompt.replace("{evidence}", format_evidence(chunks))
    return prompt


def render_rewrite_prompt(template: str, question_text: str) -> str:
    """The rewrite prompt, used by one arm before it searches."""
    return template.replace("{question}", question_text)


def parse_json_block(raw_text: str) -> Dict[str, Any]:
    """The first JSON object in the model's reply, or an empty dict."""
    if not raw_text:
        return {}
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    candidate = raw_text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return parsed


def parse_answer(raw_text: str) -> Tuple[str, List[Citation]]:
    """The answer text and its citations, from the model's JSON reply."""
    parsed = parse_json_block(raw_text)
    text = str(parsed.get("answer") or "").strip()
    citations: List[Citation] = []
    raw_citations = parsed.get("citations")
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("chunk_id") or "").strip()
            quote = str(item.get("quote") or "").strip()
            if not chunk_id or not quote:
                continue
            citations.append(Citation(chunk_id=chunk_id, quote=quote))
    return text, citations


def parse_refusal(raw_text: str) -> Tuple[bool, str]:
    """Whether the model refused, and why."""
    parsed = parse_json_block(raw_text)
    refused = bool(parsed.get("refused"))
    reason = str(parsed.get("reason") or "").strip()
    return refused, reason


def normalise(text: str) -> str:
    """Lowercase, punctuation to spaces, whitespace collapsed, so quotes compare fairly."""
    lowered = text.lower()
    stripped = NON_WORD_PATTERN.sub(" ", lowered)
    return WHITESPACE_PATTERN.sub(" ", stripped).strip()


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Is this quote, word for word, inside this chunk?"""
    cleaned_quote = normalise(quote)
    if len(cleaned_quote) < MIN_QUOTE_CHARACTERS:
        return False
    return cleaned_quote in normalise(chunk_text)


def check_gate(citations: Sequence[Citation], chunks: Sequence[RetrievedChunk]) -> GateResult:
    """Every citation must name a retrieved chunk and quote it word for word."""
    reasons: List[str] = []
    if not citations:
        reasons.append("no citation")
        return GateResult(grounded=False, reasons=reasons)

    retrieved: Dict[str, str] = {}
    for chunk in chunks:
        retrieved[chunk.chunk_id] = chunk.text

    for citation in citations:
        chunk_text = retrieved.get(citation.chunk_id)
        if chunk_text is None:
            reasons.append(f"cited chunk {citation.chunk_id} was not retrieved")
            continue
        if not quote_in_chunk(citation.quote, chunk_text):
            reasons.append(f"quote not found in chunk {citation.chunk_id}")

    return GateResult(grounded=len(reasons) == 0, reasons=reasons)


def refusal_answer(reason: str, latency_ms: float) -> Answer:
    """The answer a system gives when it declines to answer."""
    return Answer(
        text="",
        citations=[],
        refused=True,
        reason=reason,
        tokens_in=0,
        tokens_out=0,
        latency_ms=latency_ms,
        grounded=False,
        gate_reasons=[reason],
    )


class LLMClient:
    """One chat-completions endpoint, with retries. The only place the project calls a model."""

    def __init__(
        self,
        model: str,
        endpoint: str,
        api_key: str,
        timeout_seconds: int,
        retries: int,
        retry_wait_seconds: float,
        max_output_tokens: int,
    ) -> None:
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_wait_seconds = retry_wait_seconds
        self.max_output_tokens = max_output_tokens

    def ask(self, prompt: str) -> ModelReply:
        """Try the call, then wait and try again, up to the configured number of retries."""
        attempt = 0
        reply = self.request_once(prompt)
        while reply.error and attempt < self.retries:
            attempt += 1
            self.wait_before_retry(attempt)
            reply = self.request_once(prompt)
        return reply

    def request_once(self, prompt: str) -> ModelReply:
        """One call, timed, with the error kept instead of raised."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_output_tokens,
            "temperature": 0.0,
        }
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            elapsed = (time.perf_counter() - started) * 1000.0
            return ModelReply(text="", tokens_in=0, tokens_out=0, latency_ms=elapsed, error=f"http {error.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            elapsed = (time.perf_counter() - started) * 1000.0
            return ModelReply(text="", tokens_in=0, tokens_out=0, latency_ms=elapsed, error=f"request failed: {error}")
        elapsed = (time.perf_counter() - started) * 1000.0

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return ModelReply(text="", tokens_in=0, tokens_out=0, latency_ms=elapsed, error="reply was not JSON")

        text = ""
        choices = parsed.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(message, dict):
                text = str(message.get("content") or "")
        if not text:
            return ModelReply(text="", tokens_in=0, tokens_out=0, latency_ms=elapsed, error="reply held no text")

        usage = parsed.get("usage")
        tokens_in = 0
        tokens_out = 0
        if isinstance(usage, dict):
            tokens_in = int(usage.get("prompt_tokens") or 0)
            tokens_out = int(usage.get("completion_tokens") or 0)
        return ModelReply(text=text, tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=elapsed, error="")

    def wait_before_retry(self, attempt: int) -> None:
        """Back off a little longer after each failure."""
        time.sleep(self.retry_wait_seconds * attempt)


def load_api_key(env_name: str) -> str:
    """The key comes from the environment, never from the repo."""
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise ValueError(f"Environment variable {env_name} is not set. The answer model needs it; see rag_arms/README.md.")
    return key


def answer_question(
    question_text: str,
    chunks: Sequence[RetrievedChunk],
    client: LLMClient,
    template: str,
) -> Answer:
    """The shared answer path: render, call, parse, gate. Every document arm walks through it."""
    prompt = render_answer_prompt(template, question_text, chunks)
    reply = client.ask(prompt)
    if reply.error:
        return Answer(
            text="",
            citations=[],
            refused=True,
            reason=reply.error,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            latency_ms=reply.latency_ms,
            grounded=False,
            gate_reasons=[reply.error],
        )

    text, citations = parse_answer(reply.text)
    refused, reason = parse_refusal(reply.text)
    gate = check_gate(citations, chunks)
    if not text:
        refused = True
        if not reason:
            reason = "the model returned no answer text"
    return Answer(
        text=text,
        citations=citations,
        refused=refused,
        reason=reason,
        tokens_in=reply.tokens_in,
        tokens_out=reply.tokens_out,
        latency_ms=reply.latency_ms,
        grounded=gate.grounded and not refused,
        gate_reasons=gate.reasons,
    )


def answer_from_table_rows(question_text: str, chunks: Sequence[RetrievedChunk]) -> Answer:
    """The branch that skips the model: the table row is the answer, quoted as it is."""
    if not chunks:
        return refusal_answer("no table row matched", 0.0)
    chunk = chunks[0]
    words = chunk.text.split()
    quote = " ".join(words[:60])
    if not quote_in_chunk(quote, chunk.text):
        return refusal_answer("the table row could not be quoted", 0.0)
    return Answer(
        text=quote,
        citations=[Citation(chunk_id=chunk.chunk_id, quote=quote)],
        refused=False,
        reason="answered from a parsed table row, no model call",
        tokens_in=0,
        tokens_out=0,
        latency_ms=0.0,
        grounded=True,
        gate_reasons=[],
    )
