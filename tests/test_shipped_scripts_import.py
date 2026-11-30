"""The OpenRouter catalog refresh script starts (review, 2026-11-29: it died
on a relative import before reading its arguments)."""

from __future__ import annotations

import runpy
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_openrouter_refresh_script_imports():
    module = runpy.run_path(str(REPO / "scripts" / "otr_openrouter_refresh.py"),
                            run_name="otr_refresh_import_check")
    assert callable(module["main"])
