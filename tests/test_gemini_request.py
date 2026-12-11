"""Gemini gets the documented structured-output fields and a low thinking level."""
from __future__ import annotations

from app.extraction.failures import classify_failure, finish_reason
from app.extraction.providers import JSONProvider
from tests.test_extraction_client import RecordingOpener, gemini_envelope


def gemini_call(monkeypatch, envelope):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = JSONProvider("gemini", "gemini-4-hydrogen", 4096,
                            opener=RecordingOpener(envelope))
    return provider.call("prompt", {"type": "object"})


def test_the_body_uses_the_documented_fields_and_the_lowest_thinking_level(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = JSONProvider("gemini", "gemini-4-hydrogen", 4096)
    config = provider.body("prompt", {"type": "object"})["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseSchema"] == {"type": "object"}
    assert config["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert "responseFormat" not in config


def test_a_finished_answer_records_its_finish_reason(monkeypatch):
    result = gemini_call(monkeypatch, gemini_envelope(finish="STOP"))
    assert result["finish_reason"] == "STOP"
    assert finish_reason(result) == "STOP"


def test_a_truncated_answer_is_a_truncation_with_its_finish_reason(monkeypatch):
    result = gemini_call(monkeypatch, gemini_envelope(finish="MAX_TOKENS"))
    assert result["finish_reason"] == "MAX_TOKENS"
    failure = classify_failure(result, {"accepted": False})
    assert failure.category == "truncated_output"
