"""No node switches off ComfyUI's queue-time checks for all its inputs
(review, 2026-11-29: a bad caption style failed an hour into the run)."""

from __future__ import annotations

import ast
from pathlib import Path

NODES = Path(__file__).resolve().parents[1] / "nodes"


def test_no_validate_inputs_takes_every_input():
    offenders = []
    for path in NODES.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "VALIDATE_INPUTS" and node.args.kwarg):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders
