"""Command-line overrides change one setting for one run and nothing else."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import fakeredis.aioredis
import pytest

from app.extraction.backend_config import BackendConfigError
from app.extraction.backend_runner import BackendRunner
from tests.test_backend_runner import FakeProvider, ONTOLOGY, make_chunk, make_plan

SPEC = importlib.util.spec_from_file_location(
    "run_backend_extraction",
    Path(__file__).resolve().parent.parent / "scripts" / "run_backend_extraction.py")
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def overridden(*flags):
    return SCRIPT.apply_overrides(make_plan(), SCRIPT.parse_args(list(flags)))


def test_no_flags_change_nothing():
    plan, overrides = overridden()
    assert overrides == {}
    assert plan.chunk_count == 10
    assert plan.section_aware is True
    assert plan.key_prefix == "graphintel"


def test_each_flag_changes_only_its_own_setting():
    plan, overrides = overridden("--chunks", "20")
    assert (plan.chunk_count, plan.section_aware, plan.key_prefix) == (20, True, "graphintel")
    assert overrides == {"chunk_count": 20}

    plan, overrides = overridden("--section-aware", "false")
    assert (plan.chunk_count, plan.section_aware, plan.key_prefix) == (10, False, "graphintel")
    assert overrides == {"section_aware": False}

    plan, overrides = overridden("--key-prefix", "ab_off")
    assert (plan.chunk_count, plan.section_aware, plan.key_prefix) == (10, True, "ab_off")
    assert overrides == {"key_prefix": "ab_off"}

    plan, overrides = overridden("--labels", "reports/labels-eval.json")
    assert plan.labels_path == "reports/labels-eval.json"
    assert (plan.chunk_count, plan.section_aware, plan.key_prefix) == (10, True, "graphintel")
    assert overrides == {"labels_path": "reports/labels-eval.json"}


def test_bad_values_are_rejected_with_the_configs_own_message():
    with pytest.raises(BackendConfigError) as caught:
        overridden("--key-prefix", "Bad Prefix")
    assert "key_prefix must start with a letter or digit" in str(caught.value)
    with pytest.raises(BackendConfigError) as caught:
        overridden("--section-aware", "maybe")
    assert "section_aware must be true or false" in str(caught.value)
    with pytest.raises(BackendConfigError) as caught:
        overridden("--chunks", "0")
    assert "chunk_count must be a whole number between 1 and 1500" in str(caught.value)
    with pytest.raises(BackendConfigError) as caught:
        overridden("--labels", "   ")
    assert "labels_path must be a path or null" in str(caught.value)


def test_the_summary_records_the_overrides(tmp_path):
    async def scenario():
        store = fakeredis.aioredis.FakeRedis(decode_responses=True)
        provider = FakeProvider("openrouter", "fake:free", [])
        runner = BackendRunner(make_plan(section_aware=False), ONTOLOGY, store, tmp_path,
                               providers=[provider],
                               overrides={"section_aware": False})
        summary = await runner.run([make_chunk(1)])
        assert summary["overrides"] == {"section_aware": False}
        assert summary["section_aware"] is False
        await store.aclose()

    asyncio.run(scenario())
