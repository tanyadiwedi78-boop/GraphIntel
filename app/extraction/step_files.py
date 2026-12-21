"""Load a numbered step file as a module, since a file name starting with a digit cannot be imported."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

STEP_DIR = Path(__file__).resolve().parent


def load_step(file_name: str) -> Any:
    """Import app/extraction/<file_name> as a module and keep it in sys.modules."""
    module_name = "extraction_step_" + Path(file_name).stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = STEP_DIR / file_name
    if not path.is_file():
        raise ImportError("no step file at " + str(path))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
