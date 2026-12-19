#!/usr/bin/env python3
"""Wrapper: canonical implementation lives in persian_rag.evaluate_evidence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from persian_rag.evaluate_evidence import main

if __name__ == "__main__":
    raise SystemExit(main())
