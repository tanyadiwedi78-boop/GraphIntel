"""The answer itself: one model call, a citation check, and a fallback that invents nothing.

The contract is step 11's, kept exactly: the model gets labelled evidence, it must reply
with one JSON object holding an answer and the chunk ids it used, and every id it names
is checked against the evidence that was actually put in front of it. An id that was not
there is a refusal, not a footnote. An answer with no id is not accepted as an answer.

When there is no key, or every provider fails, the page still answers: the sentence in
the evidence that shares the most words with the question is quoted with its chunk id,
and the page says it was quoted rather than written. A quoted sentence cannot be wrong
about a fact it does not state.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from serve import engine

ANSWER_TOKENS = 900
TIMEOUT_SECONDS = 90.0

SYSTEM = (
    "You answer one question using only the evidence given to you.\n"
    "Use no outside knowledge and do not guess.\n"
    "The evidence has two parts: graph facts, which were extracted from the filings, and\n"
    "passages, which are the filings' own text. Each carries the chunk id it came from.\n"
    "Reply with one JSON object and nothing else, in this shape:\n"
    '{"answer": "one or two plain sentences", "chunk_ids": ["the id of every chunk you used"]}\n'
    "Every id you name must be one of the ids in the evidence, copied exactly.\n"
    "If the evidence does not answer the question, say so in answer and give an empty\n"
    "chunk_ids list."
)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

PROVIDER_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
}


def chain_path(root: Path = None) -> Path:
    """Where the provider chain is read from: the Space's own file, beside this package."""
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    return base / "chain.json"


def load_chain(root: Path = None) -> List[Dict[str, Any]]:
    """The providers to try, in order, with the model ids this project already uses.

    The ids are never written here. They come from the chain file build_space.py copies
    out of configs/backend.yaml, so the page and the pipeline cannot disagree about which
    model answered. No chain file and no backend config means no model call at all.
    """
    path = chain_path(root)
    if path.exists():
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return []
        providers = document.get("providers") if isinstance(document, dict) else None
        return [spec for spec in (providers or []) if isinstance(spec, dict)]
    config = Path(root or Path(__file__).resolve().parent.parent) / "configs" / "backend.yaml"
    if not config.exists():
        return []
    try:
        import yaml
    except ImportError:
        return []
    try:
        loaded = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    providers = ((loaded.get("backend") or {}).get("providers")) or []
    return [{"provider": str(spec.get("provider") or ""),
             "model": str(spec.get("model") or ""),
             "max_output_tokens": spec.get("max_output_tokens")}
            for spec in providers if isinstance(spec, dict)]


def call_provider(spec: Dict[str, Any], system: str, user: str, key: str,
                  post: Any = None) -> str:
    """One call to one provider, returning the text it wrote.

    Gemini takes a system instruction and its key in a header; OpenRouter and Groq take
    an OpenAI-shaped message list and a bearer token. The reply is asked for as JSON in
    both shapes, because the answer is checked field by field.
    """
    sender = post or engine.post_json
    provider = str(spec.get("provider") or "")
    model = str(spec.get("model") or "")
    tokens = int(spec.get("max_output_tokens") or ANSWER_TOKENS)
    tokens = min(tokens, ANSWER_TOKENS)
    if not provider or not model:
        raise ValueError("the chain entry has no provider or no model id")
    if provider == "gemini":
        url = PROVIDER_URLS["gemini"] + model + ":generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": tokens,
                                     "responseMimeType": "application/json"}}
        answer = sender(url, {"x-goog-api-key": key}, body, TIMEOUT_SECONDS)
        parts = (((answer.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        text = "".join(str(part.get("text") or "") for part in parts)
        if not text:
            raise ValueError("the reply carried no text")
        return text
    if provider in ("openrouter", "groq"):
        body = {"model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": tokens,
                "response_format": {"type": "json_object"}}
        answer = sender(PROVIDER_URLS[provider],
                        {"Authorization": "Bearer " + key}, body, TIMEOUT_SECONDS)
        choices = answer.get("choices") or []
        if not choices:
            raise ValueError("the reply carried no choice")
        text = str((choices[0].get("message") or {}).get("content") or "")
        if not text:
            raise ValueError("the reply carried no text")
        return text
    raise ValueError("no request shape is known for " + provider)


def parse_reply(raw_text: str) -> Optional[Dict[str, Any]]:
    """The JSON object in the reply, with any code fence or stray prose around it removed."""
    text = str(raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        loaded = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def judge(raw_text: str, allowed: List[str]) -> Dict[str, Any]:
    """Check the model's reply against the chunk ids it was actually given.

    Four outcomes, and each one is shown to the reader as it is: accepted, nothing_found
    (the evidence does not cover the question), refused (an id that was not in the
    evidence, or no reply to check), or unparsed.
    """
    payload = parse_reply(raw_text)
    if payload is None:
        return {"status": "refused", "answer": "", "cited": [],
                "reason": "the reply was not a JSON object, so it could not be checked"}
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return {"status": "refused", "answer": "", "cited": [],
                "reason": "the reply had no answer text, so it could not be checked"}
    cited = payload.get("chunk_ids")
    if not isinstance(cited, list) or not all(isinstance(item, str) for item in cited):
        return {"status": "refused", "answer": answer.strip(), "cited": [],
                "reason": "the reply did not name the chunk ids it used"}
    cited_ids = [str(item).strip() for item in cited if str(item).strip()]
    if not cited_ids:
        return {"status": "nothing_found", "answer": answer.strip(), "cited": [],
                "reason": "the reply cited no chunk, so it is not accepted as an answer "
                          "from the evidence"}
    unknown = [chunk_id for chunk_id in cited_ids if chunk_id not in allowed]
    if unknown:
        return {"status": "refused", "answer": answer.strip(), "cited": cited_ids,
                "reason": "the reply cited " + ", ".join(unknown[:3])
                          + ", which is not in the evidence given to it"}
    return {"status": "accepted", "answer": answer.strip(), "cited": cited_ids,
            "reason": "every cited chunk id is in the evidence"}


def best_sentence(question: str, text: str) -> str:
    """The sentence of a passage that shares the most words with the question.

    The quote is the filing's own sentence, so it cannot be wrong about a fact it does
    not state. Which passage it comes from is the retrieval's job; this only picks the
    sentence inside it that the question is closest to.
    """
    asked = set(engine.words(question))
    best = ""
    best_score = 0
    for sentence in SENTENCE_SPLIT.split(" ".join(str(text or "").split())):
        if len(sentence) < 40:
            continue
        score = len(asked & set(engine.words(sentence)))
        if score > best_score:
            best, best_score = sentence, score
    if best:
        return best.strip()
    return " ".join(str(text or "").split())[:400]


def closest_edge(bundle: engine.Bundle, edges: List[Dict[str, Any]],
                 question: str) -> Dict[str, Any]:
    """The edge that shares the most words with the question, ties broken by order.

    A walk from a hub reaches dozens of edges, and the first one is rarely the one the
    question is about, so the quote is chosen the same way the sentence is.
    """
    asked = set(engine.words(question))
    best = edges[0]
    best_score = -1
    for edge in edges:
        text = (bundle.name_of(edge["source"]) + " " + str(edge["type"]) + " "
                + bundle.name_of(edge["target"]) + " " + str(edge.get("evidence") or ""))
        score = len(asked & set(engine.words(text)))
        if score > best_score:
            best, best_score = edge, score
    return best


def extractive(bundle: engine.Bundle, collected: Dict[str, Any], question: str) -> Dict[str, Any]:
    """An answer quoted from the evidence, for when no model is available.

    The quote is a sentence the filing wrote, with the chunk it came from. Nothing is
    summarised, so nothing can be added to what the filing said.
    """
    if collected["edges"]:
        edge = closest_edge(bundle, collected["edges"], question)
        if str(edge.get("evidence") or "").strip():
            return {"status": "quoted", "answer": bundle.edge_line(edge),
                    "cited": [edge["chunk_id"]],
                    "reason": "quoted from the graph edge and its source sentence; no model "
                              "was called"}
    if collected["passages"]:
        score, chunk_id = collected["passages"][0]
        return {"status": "quoted", "answer": best_sentence(question, bundle.text_of(chunk_id)),
                "cited": [chunk_id],
                "reason": "quoted from the nearest passage; no model was called"}
    return {"status": "nothing_found", "answer": "", "cited": [],
            "reason": "no passage and no edge matched this question"}


def ask(question: str, bundle: engine.Bundle, collected: Dict[str, Any],
        chain: List[Dict[str, Any]], post: Any = None,
        keys: Dict[str, str] = None) -> Dict[str, Any]:
    """Answer from the evidence, trying each provider in order, then quote instead.

    A provider that errors is not retried here: the next one is tried, and the page names
    the model that answered. The refusal path is the same for every provider, because the
    check happens on the text, not on the provider.
    """
    evidence, allowed = engine.prompt_text(bundle, collected)
    if not evidence.strip():
        return {"status": "nothing_found", "answer": "", "cited": [],
                "reason": "there was no evidence to answer from", "model": ""}
    user = ("Question: " + question + "\n\nEvidence:\n\n" + evidence
            + "\n\nReply with the JSON object only.")
    failures: List[str] = []
    for spec in chain:
        provider = str(spec.get("provider") or "")
        key = (keys or {}).get(provider, "") or engine.api_key(provider)
        if not key:
            failures.append(provider + ": no key")
            continue
        try:
            raw_text = call_provider(spec, SYSTEM, user, key, post)
        except ValueError as error:
            failures.append(provider + ": " + str(error)[:160])
            continue
        verdict = judge(raw_text, allowed)
        verdict["model"] = provider + "/" + str(spec.get("model") or "")
        if verdict["status"] == "accepted":
            return verdict
        failures.append(verdict["model"] + ": " + verdict["reason"])
        # A reply that parsed and simply found nothing is a real answer: the evidence
        # does not cover the question. Another provider would only be asked to guess.
        if verdict["status"] == "nothing_found":
            return verdict
    quoted = extractive(bundle, collected, question)
    quoted["model"] = ""
    quoted["reason"] = quoted["reason"] + (
        "; " + "; ".join(failures[:2]) if failures else "")
    return quoted
