"""What a node hands to the canvas or a saved record names files, not folders."""
from __future__ import annotations

import subprocess

import pytest

from nodes import _otr_error_text as TEXT
from nodes import _otr_ledger as OTRL
from nodes import _otr_producer_clips as CLIPS
from nodes import production_ledger as PL
from nodes.otr_caption_burn import OTRCaptionBurn
from nodes.otr_silent_composite import OTRSilentComposite


@pytest.fixture
def missing(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path))
    video = tmp_path / "otr" / "episodes" / "ep" / "nope.mp4"
    video.parent.mkdir(parents=True)
    return video


def test_a_failed_composite_reports_the_file_name_only(missing):
    _path, report = OTRSilentComposite().composite(base_video_path=str(missing))
    assert "nope.mp4" in report
    assert str(missing.parent) not in report and "episodes" not in report


def test_a_failed_caption_burn_reports_the_file_name_only(missing, monkeypatch):
    import nodes.otr_caption_burn as BURN

    def fail(*_args, **_kwargs):
        raise ValueError(f"no video at {missing}")
    monkeypatch.setattr(BURN, "burn_captions_on_video", fail)
    missing.write_bytes(b"x")
    _path, report = OTRCaptionBurn().burn(video_path=str(missing))
    assert str(missing.parent) not in report, report


def test_a_setting_enters_a_clip_record_as_its_hash(monkeypatch):
    monkeypatch.setenv("OTR_BLENDER_EXE", r"C:\Users\someone\blender.exe")
    first = CLIPS.causal_env()["OTR_BLENDER_EXE"]
    assert "someone" not in first
    monkeypatch.setenv("OTR_BLENDER_EXE", r"C:\Users\someone\other.exe")
    assert CLIPS.causal_env()["OTR_BLENDER_EXE"] != first


def test_a_setting_that_is_not_utf8_still_gets_a_hash(monkeypatch):
    """What Linux hands Python for a variable holding other bytes."""
    monkeypatch.setattr(CLIPS.otr_env, "snapshot", lambda: {"OTR_X": "a\udcff"})
    assert len(CLIPS.causal_env()["OTR_X"]) == 16


@pytest.mark.parametrize("install", ["/comfy/mnt/ComfyUI", "/basedir", "/ai/ComfyUI"])
def test_an_install_under_an_unusual_linux_folder_is_cut(monkeypatch, install):
    monkeypatch.setattr(TEXT, "_install_folders", lambda: (install,))
    monkeypatch.setattr(TEXT, "_INSTALL_CACHE", ((), ()))
    said = TEXT.redact_paths(f"base video missing: {install}/output/otr/episodes/ep/x.mp4")
    assert said == "base video missing: x.mp4"


def test_git_is_not_started_in_an_install_without_a_checkout(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(PL, "__file__", str(tmp_path / "nodes" / "production_ledger.py"))
    monkeypatch.setattr(PL, "_GIT_HEAD_CACHE", None)
    monkeypatch.setattr(PL.otr_proc, "run", lambda *a, **k: started.append(a) or subprocess.CompletedProcess(a, 0, b""))
    monkeypatch.setattr(OTRL, "_GIT_COMMIT_CACHE", None)
    monkeypatch.setattr(OTRL.otr_proc, "run", PL.otr_proc.run)
    assert PL._git_head_short() == "unknown"
    assert OTRL.lookup_git_commit(tmp_path) is None
    assert started == []
