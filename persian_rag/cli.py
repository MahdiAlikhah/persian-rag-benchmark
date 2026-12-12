"""Console entry points for `pip install .` from a repo clone.

Loads the canonical scripts in ../scripts/ (single source of truth, no
duplicated logic). ponytail: a PyPI wheel would need the CLI modules
moved into the package; add that when publishing.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _run(script: str) -> int:
    root = Path(__file__).resolve().parent.parent
    path = root / "scripts" / f"{script}.py"
    if not path.exists():
        print(f"error: {path} not found — run from a repo clone (pip install .) "
              "or use scripts/ directly", file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location(script, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


def eval_main() -> None:
    sys.exit(_run("evaluate_run"))


def faithfulness_main() -> None:
    sys.exit(_run("evaluate_answers"))
