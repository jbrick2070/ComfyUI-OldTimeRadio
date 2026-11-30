"""OTR's private state is kept where ComfyUI never serves it (registry
review, 2026-11-29: drafts, worker logs and run reports sat under /view)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from nodes import _otr_paths as P


def _comfy(monkeypatch, tmp_path, with_system_users=True):
    module = types.ModuleType("folder_paths")
    module.get_output_directory = lambda: str(tmp_path / "output")
    if with_system_users:
        module.get_system_user_directory = (
            lambda name="system": str(tmp_path / "user" / ("__" + name)))
    monkeypatch.setitem(sys.modules, "folder_paths", module)
    monkeypatch.delenv("OTR_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("OTR_STATE_DIR", raising=False)


def test_state_lives_in_a_system_user_folder(monkeypatch, tmp_path):
    _comfy(monkeypatch, tmp_path)
    state = P.otr_state_dir()
    assert state == tmp_path / "user" / "__old_time_radio"
    assert P.otr_runtime_log_path().parent == state
    assert P.otr_sidecar_stderr_path("_otr_chatterbox_worker.err").parent == state


def test_an_older_comfyui_keeps_the_output_tier(monkeypatch, tmp_path):
    _comfy(monkeypatch, tmp_path, with_system_users=False)
    assert P.otr_state_dir() == P.otr_shared_root() / "state"


def test_a_pinned_output_folder_keeps_its_state_beside_it(monkeypatch, tmp_path):
    _comfy(monkeypatch, tmp_path)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path / "pinned"))
    assert P.otr_state_dir() == Path(tmp_path / "pinned" / "otr" / "episodes"
                                     / "_shared" / "state")
