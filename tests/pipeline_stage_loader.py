"""Load one numbered pipeline stage by file name.

A file named 01_fetch_filings.py cannot be imported by name, so the tests load
it from its path and keep it in sys.modules for the next test.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
REPO_ROOT = PIPELINE_DIR.parent


def load_stage(file_name: str) -> ModuleType:
    """Import pipeline/<file_name> as a module, once per test session."""
    path = PIPELINE_DIR / file_name
    if not path.is_file():
        pytest.skip("pipeline/ is not on this checkout, so " + file_name + " cannot be loaded")
    module_name = "clean_pipeline_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
