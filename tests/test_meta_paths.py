"""
tests/test_meta_paths.py -- Phase E (BUG-LOCAL-018) regression suite

Covers _build_meta_paths and the meta.paths block stamping in both
write paths (Ledger.save and save_ledger_safe).

Acceptance gates from QA pass Phase E:
  * an old ledger from before the bump still loads cleanly
  * a new ledger has the new fields populated
  * no downstream node throws KeyError on either shape
  * paths block reflects ACTUAL on-disk location, not a reconstruction
    from episode_id
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from nodes import _otr_ledger as OTRL
from nodes import _otr_paths as OTRP
from nodes.production_ledger import Ledger


# ---------------------------------------------------------------------------
# _build_meta_paths: per-episode workspace layout
# ---------------------------------------------------------------------------

class TestBuildMetaPathsPerEpisode:
    """Layout: <root>/output/otr/episodes/<ep>/audio/<ep>_ledger.json"""

    @pytest.fixture
    def workspace(self, tmp_path):
        ep_id = "the_test_episode"
        otr_root = tmp_path / "output" / "otr"
        ep_dir = otr_root / "episodes" / ep_id
        audio_dir = ep_dir / "audio"
        audio_dir.mkdir(parents=True)
        # Pre-create obs dir to exercise the obs_final stamping
        (otr_root / "obs").mkdir(parents=True)
        ledger_path = audio_dir / f"{ep_id}_ledger.json"
        ledger_path.write_text("{}", encoding="utf-8")
        return {
            "ep_id": ep_id,
            "otr_root": otr_root,
            "ep_dir": ep_dir,
            "audio_dir": audio_dir,
            "ledger_path": ledger_path,
        }

    def test_layout_detected_as_per_episode_workspace(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        assert paths["layout"] == "per-episode-workspace"

    def test_all_six_per_episode_dirs_stamped(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        ep_id = workspace["ep_id"]
        assert paths["episode_root"] == f"otr/episodes/{ep_id}"
        assert paths["audio_dir"] == f"otr/episodes/{ep_id}/audio"
        assert paths["stills_dir"] == f"otr/episodes/{ep_id}/stills"
        assert paths["portraits_dir"] == f"otr/episodes/{ep_id}/portraits"
        assert paths["videos_dir"] == f"otr/episodes/{ep_id}/clips"
        for k in ("episode_root", "audio_dir", "stills_dir", "portraits_dir", "videos_dir"):
            assert not Path(paths[k]).is_absolute(), k

    def test_obs_final_stamped_when_obs_dir_exists(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        assert paths["obs_final"] == f"otr/obs/{workspace['ep_id']}.mp4"
        assert paths["obs_dir"] == "otr/obs"

    def test_published_obs_filename_replaces_planned_alias(self, workspace):
        published = (
            workspace["otr_root"] / "obs" /
            f"{workspace['ep_id']}_captioned_with_credits_final.mp4"
        )
        published.write_bytes(b"published")
        paths = OTRL._build_meta_paths(
            workspace["ledger_path"],
            workspace["ep_id"],
            published_obs_path=published,
        )
        assert paths["obs_final"] == f"otr/obs/{published.name}"
        assert paths["obs_dir"] == "otr/obs"

    @pytest.mark.parametrize("candidate_name", [
        "another_episode_final.mp4",
        "the_test_episode_final.mov",
        "the_test_episode_missing.mp4",
    ])
    def test_invalid_published_obs_path_cannot_redirect_owner(
            self, workspace, candidate_name):
        candidate = workspace["otr_root"] / "obs" / candidate_name
        if "missing" not in candidate_name:
            candidate.write_bytes(b"not accepted")
        paths = OTRL._build_meta_paths(
            workspace["ledger_path"],
            workspace["ep_id"],
            published_obs_path=candidate,
        )
        assert paths["obs_final"] == f"otr/obs/{workspace['ep_id']}.mp4"

    def test_ledger_path_stamped_as_output_relative(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        ep_id = workspace["ep_id"]
        assert paths["ledger_path"] == f"otr/episodes/{ep_id}/audio/{ep_id}_ledger.json"
        assert not Path(paths["ledger_path"]).is_absolute()


# ---------------------------------------------------------------------------
# _build_meta_paths: legacy flat layout
# ---------------------------------------------------------------------------

class TestBuildMetaPathsLegacyFlat:
    """Layout: <root>/output/audio/<ep>_ledger.json (no per-episode dir)"""

    @pytest.fixture
    def workspace(self, tmp_path):
        ep_id = "legacy_episode"
        audio_dir = tmp_path / "output" / "audio"
        audio_dir.mkdir(parents=True)
        ledger_path = audio_dir / f"{ep_id}_ledger.json"
        ledger_path.write_text("{}", encoding="utf-8")
        return {
            "ep_id": ep_id,
            "audio_dir": audio_dir,
            "ledger_path": ledger_path,
        }

    def test_layout_detected_as_legacy_flat(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        assert paths["layout"] == "legacy-flat"

    def test_no_fabricated_subdirs_in_legacy(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        for k in ("stills_dir", "portraits_dir", "videos_dir"):
            assert k not in paths, (
                f"legacy layout should NOT fabricate {k}"
            )

    def test_no_obs_final_in_legacy(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        assert "obs_final" not in paths
        assert "obs_dir" not in paths

    def test_minimal_paths_present(self, workspace):
        paths = OTRL._build_meta_paths(workspace["ledger_path"], workspace["ep_id"])
        assert paths["ledger_path"]
        assert paths["audio_dir"]
        assert paths["episode_root"]


@pytest.mark.parametrize("inside_output", [True, False])
def test_flat_layout_paths_resolve_back_to_the_real_files(
    tmp_path, monkeypatch, inside_output,
):
    """What the ledger records must be what a reader's resolver finds."""
    output = tmp_path / "output"
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(output))
    audio_dir = (output if inside_output else tmp_path / "elsewhere") / "audio"
    audio_dir.mkdir(parents=True)
    ledger_path = audio_dir / "ep_ledger.json"
    ledger_path.write_text("{}", encoding="utf-8")

    paths = OTRL._build_meta_paths(ledger_path, "ep")

    for key, real in (("ledger_path", ledger_path), ("audio_dir", audio_dir)):
        assert Path(OTRP.resolve_output_relative(paths[key])).samefile(real)
        assert os.path.isabs(paths[key]) is not inside_output


@pytest.mark.parametrize("obs_folder", ["watched", "watched/otr/obs"])
def test_a_separate_obs_folder_resolves_back_to_the_published_file(
    tmp_path, monkeypatch, obs_folder,
):
    """OBS may watch a folder outside the output tree, whatever it is called."""
    output, obs = tmp_path / "output", tmp_path / obs_folder
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(output))
    monkeypatch.setenv("OTR_OBS_DIR", str(obs))
    published = obs / "episode_final.mp4"

    stamped = OTRP.to_output_relative(published, output_root=output)

    assert not os.path.isabs(stamped)
    assert Path(OTRP.resolve_output_relative(stamped, output_root=output)) == published


# ---------------------------------------------------------------------------
# save_ledger_safe stamps meta.paths and bumps schema_version
# ---------------------------------------------------------------------------

def test_save_ledger_safe_stamps_meta_paths(tmp_path):
    ep_id = "stamp_test"
    audio_dir = tmp_path / "output" / "otr" / "episodes" / ep_id / "audio"
    audio_dir.mkdir(parents=True)
    (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)
    ledger_path = audio_dir / f"{ep_id}_ledger.json"

    led = {"episode_id": ep_id, "lines": []}
    ok = OTRL.save_ledger_safe(ledger_path, led)
    assert ok

    # Read back from disk
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == OTRL.CURRENT_SCHEMA_VERSION
    assert saved["meta"]["schema_version"] == OTRL.CURRENT_SCHEMA_VERSION
    assert "paths" in saved["meta"]
    assert saved["meta"]["paths"]["layout"] == "per-episode-workspace"
    assert ep_id in saved["meta"]["paths"]["obs_final"]


def test_save_ledger_safe_does_not_corrupt_existing_meta(tmp_path):
    ep_id = "preserve_test"
    audio_dir = tmp_path / "output" / "otr" / "episodes" / ep_id / "audio"
    audio_dir.mkdir(parents=True)
    ledger_path = audio_dir / f"{ep_id}_ledger.json"

    led = {
        "episode_id": ep_id,
        "lines": [],
        "meta": {
            "perfect_run_spacesaver": True,
            "news_seed": {"hash": "abcd"},
        },
    }
    OTRL.save_ledger_safe(ledger_path, led)
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    # Pre-existing meta keys must survive
    assert saved["meta"]["perfect_run_spacesaver"] is True
    assert saved["meta"]["news_seed"]["hash"] == "abcd"
    # New stamping happened too
    assert "paths" in saved["meta"]
    assert saved["meta"]["schema_version"] == OTRL.CURRENT_SCHEMA_VERSION


def test_save_ledger_safe_synchronizes_terminal_obs_surfaces(tmp_path):
    ep_id = "terminal_truth"
    otr_root = tmp_path / "output" / "otr"
    audio_dir = otr_root / "episodes" / ep_id / "audio"
    audio_dir.mkdir(parents=True)
    obs_path = otr_root / "obs" / f"{ep_id}_with_credits_final.mp4"
    obs_path.parent.mkdir(parents=True)
    obs_path.write_bytes(b"published")
    ledger_path = audio_dir / f"{ep_id}_ledger.json"
    led = {
        "episode_id": ep_id,
        "meta": {"obs_final_path": str(obs_path)},
    }

    assert OTRL.save_ledger_safe(ledger_path, led)
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    expected_rel = f"otr/obs/{obs_path.name}"
    assert saved["meta"]["obs_final_path"] == expected_rel
    assert saved["meta"]["paths"]["obs_final"] == expected_rel
    assert not Path(saved["meta"]["obs_final_path"]).is_absolute()


# ---------------------------------------------------------------------------
# Backward-compat: old ledgers without meta.paths still load cleanly
# ---------------------------------------------------------------------------

def test_old_ledger_without_meta_paths_loads_clean(tmp_path):
    ledger_path = tmp_path / "old_ledger.json"
    # Synthesize an l3-2026-04-28 shape (no meta.paths)
    old = {
        "schema_version": "l3-2026-04-28",
        "episode_id": "old_ep",
        "lines": [],
        "meta": {
            "schema_version": "l3-2026-04-28",
            "perfect_run_spacesaver": False,
        },
    }
    ledger_path.write_text(json.dumps(old), encoding="utf-8")
    loaded = OTRL.load_ledger_safe(ledger_path)
    assert loaded is not None
    # Reader contract: dict.get returns None for missing meta.paths.
    assert loaded.get("meta", {}).get("paths") is None
    # Specifically, no KeyError on the safe-read pattern.
    audio_dir = loaded.get("meta", {}).get("paths", {}).get("audio_dir")
    assert audio_dir is None


# ---------------------------------------------------------------------------
# Ledger.save also stamps meta.paths and self-corrects after rename
# ---------------------------------------------------------------------------

def test_ledger_class_save_stamps_meta_paths(tmp_path):
    ep_id = "pending_20260502_120000"
    new_id = "the_finalized_episode"
    audio_dir = tmp_path / "episodes" / ep_id / "audio"
    audio_dir.mkdir(parents=True)
    # Create the destination obs sibling for the per-episode-workspace
    # layout detection in _build_meta_paths -- requires "otr" parent
    # name. Build the realistic structure.
    workspace_audio = tmp_path / "output" / "otr" / "episodes" / ep_id / "audio"
    workspace_audio.mkdir(parents=True)
    (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)

    led = Ledger(ep_id, str(workspace_audio))
    led.save()

    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    assert saved["schema_version"] == OTRL.CURRENT_SCHEMA_VERSION
    assert saved["meta"]["paths"]["layout"] == "per-episode-workspace"
    assert ep_id in saved["meta"]["paths"]["audio_dir"]


def test_ledger_meta_paths_self_corrects_after_rename(tmp_path):
    """After Ledger.rename_episode moves the per-episode dir, the next
    save's meta.paths must point at the NEW location, not the pending."""
    ep_id = "pending_20260502_130000"
    new_id = "the_renamed_episode"
    workspace_audio = tmp_path / "output" / "otr" / "episodes" / ep_id / "audio"
    workspace_audio.mkdir(parents=True)
    (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)

    led = Ledger(ep_id, str(workspace_audio))
    led.save()
    led.rename_episode(new_id)
    led.save()

    new_audio_dir = tmp_path / "output" / "otr" / "episodes" / new_id / "audio"
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    paths = saved["meta"]["paths"]
    assert new_id in paths["audio_dir"]
    assert ep_id not in paths["audio_dir"], (
        "meta.paths.audio_dir still points at the pending dir after rename"
    )
    assert new_id in paths["obs_final"]


class TestPublishedNameBindsTheEpisode:
    """PBUG-20260904-06. The mux publishes `<title>_<ts>__<choices>_final.mp4`
    with the show prefix stripped; the ledger's validator demanded the prefix
    and silently kept the PLANNED pointer, so every `meta.paths.obs_final`
    since the rename named a file that did not exist. The name the publisher
    writes must be the name the ledger adopts, and a different episode's name
    must still be refused."""

    EP = "signal_lost_the_test_episode_20260904_094319"

    @pytest.fixture
    def workspace(self, tmp_path):
        otr_root = tmp_path / "output" / "otr"
        audio_dir = otr_root / "episodes" / self.EP / "audio"
        audio_dir.mkdir(parents=True)
        (otr_root / "obs").mkdir(parents=True)
        ledger_path = audio_dir / f"{self.EP}_ledger.json"
        ledger_path.write_text("{}", encoding="utf-8")
        return {"otr_root": otr_root, "ledger_path": ledger_path}

    def _obs_final(self, workspace, candidate):
        paths = OTRL._build_meta_paths(
            workspace["ledger_path"], self.EP, published_obs_path=candidate)
        return paths["obs_final"]

    def test_the_watching_name_is_adopted(self, workspace):
        candidate = (workspace["otr_root"] / "obs" /
                     "the_test_episode_20260904_094319__anime__still_motion"
                     "__lumina_image__bark__media_archive_final.mp4")
        candidate.write_bytes(b"published")
        assert self._obs_final(workspace, candidate) == f"otr/obs/{candidate.name}"

    def test_the_archival_name_is_still_adopted(self, workspace):
        candidate = workspace["otr_root"] / "obs" / f"{self.EP}_final.mp4"
        candidate.write_bytes(b"published")
        assert self._obs_final(workspace, candidate) == f"otr/obs/{candidate.name}"

    @pytest.mark.parametrize("other", [
        "the_other_episode_20260904_094319__anime__wan_final.mp4",  # another title
        "the_test_episode_20260904_101010__anime__wan_final.mp4",   # another render
        "the_test_episode_2026__anime__wan_final.mp4",              # a prefix of the id
    ])
    def test_another_episodes_name_cannot_redirect(self, workspace, other):
        candidate = workspace["otr_root"] / "obs" / other
        candidate.write_bytes(b"not this episode")
        assert self._obs_final(workspace, candidate) == f"otr/obs/{self.EP}.mp4"

    def test_the_mux_writes_the_name_the_ledger_accepts(self, workspace, monkeypatch):
        """The pairing contract end to end: whatever `_obs_basename` produces
        for this episode's archival final passes `_published_obs_path`. If the
        naming rule moves again, this is the test that goes red."""
        from nodes import otr_master_audio_mux as MUX
        monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: None)
        final = f"{self.EP}_silent_procgen_blended_captioned_with_credits_final.mp4"
        name = MUX._obs_basename(final)
        assert name.startswith("the_test_episode_20260904_094319__"), name
        candidate = workspace["otr_root"] / "obs" / name
        candidate.write_bytes(b"published")
        assert self._obs_final(workspace, candidate) == f"otr/obs/{candidate.name}"


def test_output_relative_roundtrip_for_ledger_voice_cache_and_clip_manifest(
        tmp_path, monkeypatch):
    """Finding 2 contract: meta.paths, clip_manifest_json, and voice-cache
    lookups operate cleanly on output-relative POSIX paths with zero OS
    absolute path leakage."""
    from nodes import _otr_paths as P
    from nodes import _otr_voice_node_common as VC
    from nodes._otr_video_engines import render_driver as RD

    out_root = tmp_path / "output"
    ep_id = "rel_roundtrip_ep"
    ep_dir = out_root / "otr" / "episodes" / ep_id
    audio_dir = ep_dir / "audio"
    clips_dir = ep_dir / "clips"
    audio_dir.mkdir(parents=True)
    clips_dir.mkdir(parents=True)
    (out_root / "otr" / "obs").mkdir(parents=True)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(out_root))
    monkeypatch.delenv("OTR_AUDIO_CACHE_DIR", raising=False)

    ledger_path = audio_dir / f"{ep_id}_ledger.json"
    clip_path = clips_dir / "s1.mp4"
    foley_path = audio_dir / "s1_foley.wav"
    clip_path.write_bytes(b"mp4")
    foley_path.write_bytes(b"wav")

    assert OTRL.save_ledger_safe(ledger_path, {"episode_id": ep_id, "lines": []})
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    for k, v in saved["meta"]["paths"].items():
        if k != "layout":
            assert not Path(v).is_absolute(), f"{k}={v!r} must be relative"

    # Voice cache resolves relative audio_dir against comfy_output_dir(), not CWD
    cache_dir = VC._audio_cache_dir_for(saved["meta"])
    assert Path(cache_dir).resolve() == (audio_dir / "audio_cache").resolve()

    # Clip manifest emits output-relative clip + foley paths
    manifest = RD.build_clip_manifest({
        "ledger": {
            "lines": [{"line_id": "b1", "start_s": 0.0}],
            "video": {
                "canonical_canvas": {"fps": 25},
                "shots": [{"shot_id": "s1", "beat_id": "b1", "target_frame_count": 25}],
            },
        },
        "clips": {
            "s1": {
                "path": str(clip_path),
                "type": "video",
                "frame_count": 25,
                "foley_path": str(foley_path),
            }
        },
        "trace": [],
    }, episode_id=ep_id)
    row = manifest["clips"][0]
    assert row["exists"] is True
    assert row["path"] == f"otr/episodes/{ep_id}/clips/s1.mp4"
    assert row["foley_path"] == f"otr/episodes/{ep_id}/audio/s1_foley.wav"
    assert Path(P.confine_to_read_roots(row["path"], "clip")).resolve() == clip_path.resolve()
    assert Path(P.confine_to_read_roots(row["foley_path"], "foley")).resolve() == foley_path.resolve()
