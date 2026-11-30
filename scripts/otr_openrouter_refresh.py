#!/usr/bin/env python
"""Refresh the OpenRouter catalog cache used by the writer's slot-slug pickers.

The four-dropdown router (2026-06-01) populates openrouter_slot_a_model /
openrouter_slot_b_model from an on-disk cache so INPUT_TYPES never touches the
network. This script is the EXPLICIT operator action that fetches the live
OpenRouter /models list and atomically writes
``<repo>/models/openrouter_models.json``. It is the ONLY supported way to
refresh discovery -- nothing fetches at import or inside INPUT_TYPES.

A failed / offline fetch keeps the existing good cache and never raises (the
backend guarantees this); the script just reports it and exits non-zero so a
scheduled run can alert.

Usage -- run it with the SAME python that runs ComfyUI, from the repo root:
    Windows:  path\\to\\ComfyUI\\.venv\\Scripts\\python.exe scripts\\otr_openrouter_refresh.py
    Mac/Linux:  path/to/ComfyUI/.venv/bin/python scripts/otr_openrouter_refresh.py

It writes the cache the node dropdowns read, so it has to be the interpreter that
imports this pack -- a different python writes a cache the server never looks at.

OPENROUTER_API_KEY is read from the environment if present (recommended), but
the OpenRouter /models list is public, so a refresh works without a key too.
"""
from __future__ import annotations

import os
import sys

# Import the backend as part of the `nodes` package, the way ComfyUI loads it:
# it imports its neighbours relatively, so a bare top-level import fails. It
# pulls in no ComfyUI or torch dependency, so this works from a plain venv.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from nodes import _otr_openrouter_backend as orb  # noqa: E402
from nodes._otr_error_text import redact_paths  # noqa: E402


def _shown_path(path) -> str:
    """The cache file as printed: relative to the pack when it lives inside
    it (the default), otherwise cut by the pack's path rule to its file name,
    so a pasted run log names no account or install folder."""
    path = os.path.abspath(os.fspath(path))
    try:
        relative = os.path.relpath(path, _REPO)
    except ValueError:  # another drive on Windows
        relative = None
    if relative is not None and not relative.startswith(os.pardir):
        return relative
    return redact_paths(path)


def main() -> int:
    # ASK THE BACKEND, DO NOT READ THE VARIABLE. `openrouter_enabled()` is the
    # pack's single credentials-present check, so this script cannot drift from
    # what the dropdowns and the remote call actually decide -- a direct
    # environment read here would be a second owner of a decision the backend
    # already makes.
    if not orb.openrouter_enabled():
        print(
            "[otr-refresh] note: OPENROUTER_API_KEY is not set. The public "
            "/models list is still fetchable; set the key for account-scoped "
            "data and to enable remote runs."
        )
    catalog = orb.refresh_catalog_cache()
    meta = orb.catalog_meta()
    print(
        f"[otr-refresh] source={catalog.get('source')} "
        f"count={catalog.get('count')} "
        f"fetched_at={catalog.get('fetched_at')} "
        f"staleness={meta.get('staleness')}"
    )
    print(f"[otr-refresh] cache file: {_shown_path(orb._catalog_cache_path())}")
    if catalog.get("source") != "live":
        print(
            "[otr-refresh] WARNING: fetch did not return a live list; the "
            "previous cache (if any) was kept. Check the network / base URL."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
