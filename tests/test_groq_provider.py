"""Groq adapter: offline shape and validation tests. No network calls.

These prove the request envelope and key handling only. Live model quality
and free-tier status are verified separately before any real run.
"""
import pytest

from app.extraction.providers import JSONProvider

MODEL = 'qwen/qwen3.8-27b'


def test_groq_body_is_chat_completions_with_strict_schema_and_no_reasoning():
    provider = JSONProvider('groq', MODEL, 100)
    body = provider.body('same prompt', {'type': 'object'})
    assert body['model'] == MODEL
    assert body['messages'] == [{'role': 'user', 'content': 'same prompt'}]
    assert body['max_tokens'] == 100
    # Reasoning off: thinking tokens cannot eat the output cap.
    assert body['reasoning_effort'] == 'none'
    assert body['response_format']['type'] == 'json_schema'
    assert body['response_format']['json_schema']['strict'] is True
    assert body['response_format']['json_schema']['schema'] == {'type': 'object'}
    # No OpenRouter routing block on a direct provider.
    assert 'provider' not in body
    assert 'models' not in body


def test_groq_endpoint_and_key_variable(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-key')
    provider = JSONProvider('groq', MODEL, 100)
    assert provider.key_variable() == 'GROQ_API_KEY'
    url, headers = provider.endpoint()
    assert url == 'https://api.groq.com/openai/v1/chat/completions'
    assert headers == {'Authorization': 'Bearer test-key', 'User-Agent': 'Mozilla/5.0'}


def test_every_provider_sends_a_browser_user_agent(monkeypatch):
    # Cloudflare can 403 urllib's default UA; every provider must override it.
    monkeypatch.setenv('GROQ_API_KEY', 'test-key')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.setenv('GEMINI_API_KEY', 'test-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    for name, model in [('groq', MODEL), ('openrouter', 'vendor/model:free'),
                        ('gemini', 'gemini-3.5-flash-lite'), ('openai', 'gpt-5')]:
        _, headers = JSONProvider(name, model, 100).endpoint()
        assert headers.get('User-Agent') == 'Mozilla/5.0', name


def test_groq_output_text_reads_the_choices_envelope():
    provider = JSONProvider('groq', MODEL, 100)
    data = {'choices': [{'finish_reason': 'stop',
                         'message': {'content': '{"entities": []}'}}]}
    assert provider.output_text(data) == '{"entities": []}'
    with pytest.raises(ValueError, match='incomplete or refused'):
        provider.output_text({'choices': [{'finish_reason': 'length',
                                           'message': {'content': '{}'}}]})


def test_groq_rejects_fallback_models():
    with pytest.raises(ValueError, match='fallback models only apply'):
        JSONProvider('groq', MODEL, 100, fallback_models=['other'])
