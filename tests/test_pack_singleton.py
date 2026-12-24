"""Two custom_nodes folders must not crash ComfyUI boot.

A first-time registry install and a later Manager update are one folder
and must keep loading every node.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from nodes._otr_pack_singleton import (
    PACK_GUARD,
    PRESTARTUP_GUARD,
    claim,
)

REPO = Path(__file__).resolve().parent.parent


def test_second_folder_is_duplicate_same_folder_is_not():
    key = PACK_GUARD + "_test_claim"
    sys.modules.pop(key, None)
    try:
        assert claim(key, "C:/packs/one") is None
        assert claim(key, "C:/packs/one") is None
        assert claim(key, r"C:\packs\one") is None
        assert claim(key, "C:/packs/two") == "C:/packs/one"
    finally:
        sys.modules.pop(key, None)


def test_pack_and_prestartup_guards_are_distinct():
    assert PACK_GUARD != PRESTARTUP_GUARD
    assert PACK_GUARD.startswith("_comfyui_old_time_radio_")
    assert PRESTARTUP_GUARD.startswith("_comfyui_old_time_radio_")


def test_init_single_pack_fails_open():
    src = (REPO / "__init__.py").read_text(encoding="utf-8")
    assert "_otr_dup = None" in src
    assert "Fail OPEN" in src
    assert "if _otr_dup is not None:" in src


def test_init_skips_nodes_on_duplicate():
    src = (REPO / "__init__.py").read_text(encoding="utf-8")
    assert "DUPLICATE PACK skipped" in src
    claim_at = src.index("_otr_dup = _otr_claim_pack")
    skip_at = src.index("if _otr_dup is None:")
    assert claim_at < skip_at


def test_prestartup_is_retired():
    assert not (REPO / "prestartup_script.py").exists()
    assert not (REPO / "otr_hf_home_pin.py").exists()


@pytest.mark.parametrize("under_pytest", [True, False])
def test_init_clears_leaked_otr_test_mode_only_on_a_live_boot(monkeypatch, under_pytest):
    """The real block from __init__.py, run with ComfyUI present: a live boot
    drops a leaked OTR_TEST_MODE, and collecting tests must not."""
    import ast

    tree = ast.parse((REPO / "__init__.py").read_text(encoding="utf-8"))
    names = {alias.name for node in tree.body if isinstance(node, ast.Import)
             for alias in node.names}
    assert "sys" in names
    blocks = [node for node in tree.body
              if isinstance(node, ast.If) and "OTR_TEST_MODE" in ast.unparse(node.test)]
    assert len(blocks) == 1

    cleared = []
    env = types.SimpleNamespace(get={"OTR_TEST_MODE": "1"}.get, unpin=cleared.append)
    monkeypatch.setitem(sys.modules, "folder_paths", types.ModuleType("folder_paths"))
    fake_sys = types.SimpleNamespace(modules={"pytest": object()} if under_pytest else {})
    exec(compile(ast.Module(body=blocks, type_ignores=[]), "__init__.py", "exec"),
         {"otr_env": env, "sys": fake_sys})

    assert cleared == ([] if under_pytest else ["OTR_TEST_MODE"])


def test_init_uses_static_imports_for_all_registered_nodes():
    """No importlib.import_module in __init__.py; every declared OTR_* key has
    an explicit static NODE_CLASS_MAPPINGS['OTR_...'] = ... assignment."""
    import ast
    from nodes._otr_class_registry import new_node_modules_table

    src = (REPO / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "importlib" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "importlib"

    declared = set()
    static_assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_NODE_MODULES" and isinstance(node.value, ast.Dict):
                    declared.update(
                        k.value for k in node.value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    )
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "NODE_CLASS_MAPPINGS"
                    and isinstance(tgt.slice, ast.Constant)
                    and isinstance(tgt.slice.value, str)
                ):
                    static_assigned.add(tgt.slice.value)
    declared |= set(new_node_modules_table())
    assert len(declared) == 23
    assert static_assigned == declared, (
        f"static NODE_CLASS_MAPPINGS mismatch: missing={declared - static_assigned}, "
        f"extra={static_assigned - declared}"
    )
