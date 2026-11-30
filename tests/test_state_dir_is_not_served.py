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


def test_the_packs_own_output_pin_does_not_keep_state_in_output(monkeypatch, tmp_path):
    """The pack pins OTR_OUTPUT_DIR itself at every start."""
    _comfy(monkeypatch, tmp_path)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path / "output"))
    assert P.otr_state_dir() == tmp_path / "user" / "__old_time_radio"


def test_a_script_outside_comfyui_finds_the_private_folder(monkeypatch, tmp_path):
    """No folder_paths at all: the folder ComfyUI made beside output is used."""
    module = __import__("types").ModuleType("folder_paths")
    monkeypatch.setitem(sys.modules, "folder_paths", module)
    monkeypatch.delenv("OTR_STATE_DIR", raising=False)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path / "output"))
    assert P.otr_state_dir() == P.otr_shared_root() / "state"
    private = tmp_path / "user" / "__old_time_radio"
    private.mkdir(parents=True)
    assert P.otr_state_dir() == private


def test_old_state_is_moved_out_of_the_output_folder(monkeypatch, tmp_path):
    _comfy(monkeypatch, tmp_path)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path / "output"))
    old = tmp_path / "output" / "otr" / "episodes" / "_shared" / "state"
    old.mkdir(parents=True)
    (old / "news_history.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(P, "_STATE_MOVE_TRIED", set())
    state = P.otr_state_dir()
    assert (state / "news_history.json").read_text(encoding="utf-8") == "{}"
    assert not old.exists()


def test_the_move_never_overwrites_and_leaves_nothing_served(monkeypatch, tmp_path):
    """A private folder that already exists (a second server, an earlier
    partial move) still takes every old file; a clash keeps both copies."""
    _comfy(monkeypatch, tmp_path)
    old = tmp_path / "output" / "otr" / "episodes" / "_shared" / "state"
    (old / "story_drafts" / "abc").mkdir(parents=True)
    (old / "news_history.json").write_text("old", encoding="utf-8")
    (old / "story_drafts" / "abc" / "draft.json").write_text("d", encoding="utf-8")
    new = tmp_path / "user" / "__old_time_radio"
    new.mkdir(parents=True)
    (new / "news_history.json").write_text("new", encoding="utf-8")
    monkeypatch.setattr(P, "_STATE_MOVE_TRIED", set())
    assert P.otr_state_dir() == new
    assert (new / "news_history.json").read_text(encoding="utf-8") == "new"
    assert (new / P.STATE_MOVE_CONFLICTS / "news_history.json").read_text(
        encoding="utf-8") == "old"
    assert (new / "story_drafts" / "abc" / "draft.json").is_file()
    assert not old.exists()


def test_the_soak_server_shares_the_desktop_state_folder():
    launcher = (Path(__file__).resolve().parents[1] / "scripts"
                / "_otr_soak_server_launch.cmd").read_text(encoding="utf-8")
    assert "set OTR_STATE_DIR=" in launcher
    assert r"ComfyUI\user\__old_time_radio" in launcher
