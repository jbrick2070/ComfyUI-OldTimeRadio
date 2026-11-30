"""Chunk E cleanbreak tests (2026-06-08).

Validates:
  1. Workflow JSON wire state after Chunk E:
       - Link 263 (assembler.output_path -> mux.master_audio_path) present
       - Link 264 (assembler.output_path -> render_batch.master_audio_path) present
       - Link 246 (procgen-mp4 -> silent_composite.base_video_path) kept
  2. OTR_EpisodeAssembler WAV save: saves a 16-bit PCM WAV and returns
     a real file path (not the old placeholder string).
  3. validate_workflow_contract passes on the rewired JSON.
  4. Tombstoned type names caught by WorkflowDeletedNodeError.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_JSON = REPO_ROOT / "workflows" / "otr_canonical.json"
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Workflow wire state
# ---------------------------------------------------------------------------

class TestChunkEWire:
    @pytest.fixture(autouse=True)
    def _wf(self):
        self.wf = json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))
        self.link_map = {L[0]: L for L in self.wf["links"]}

    def test_link_263_present(self):
        assert 263 in self.link_map, "Link 263 (assembler.output_path -> mux) missing"
        lnk = self.link_map[263]
        assert lnk[1] == 7,  f"Link 263 src must be node 7 (EpisodeAssembler), got {lnk[1]}"
        assert lnk[2] == 1,  f"Link 263 src slot must be 1 (output_path), got {lnk[2]}"
        assert lnk[3] == 85, f"Link 263 dst must be node 85 (MasterAudioMux), got {lnk[3]}"
        assert lnk[4] == 1,  f"Link 263 dst slot must be 1 (master_audio_path), got {lnk[4]}"
        assert lnk[5] == "STRING"

    def test_link_264_present(self):
        assert 264 in self.link_map, "Link 264 (assembler.output_path -> render_batch) missing"
        lnk = self.link_map[264]
        assert lnk[1] == 7,  f"Link 264 src must be node 7, got {lnk[1]}"
        assert lnk[2] == 1,  f"Link 264 src slot must be 1 (output_path), got {lnk[2]}"
        assert lnk[3] == 92, f"Link 264 dst must be node 92 (VideoRenderBatch), got {lnk[3]}"
        assert lnk[4] == 1,  f"Link 264 dst slot must be 1 (master_audio_path), got {lnk[4]}"
        assert lnk[5] == "STRING"

    def test_link_246_kept(self):
        assert 246 in self.link_map, "Link 246 (procgen-mp4 floor -> SilentComposite) must be kept"
        lnk = self.link_map[246]
        assert lnk[1] == 12 and lnk[2] == 0 and lnk[3] == 84 and lnk[4] == 0

    def test_node7_output1_wired_to_263_264(self):
        n7 = next(n for n in self.wf["nodes"] if n["id"] == 7)
        out1_links = n7["outputs"][1].get("links") or []
        assert 263 in out1_links, "Node 7 output[1] must list link 263"
        assert 264 in out1_links, "Node 7 output[1] must list link 264"

    def test_no_duplicate_link_ids(self):
        ids = [L[0] for L in self.wf["links"]]
        assert len(ids) == len(set(ids)), f"Duplicate link IDs: {[x for x in ids if ids.count(x)>1]}"

    def test_last_link_id_updated(self):
        # Chunk E intent: the counter advanced past the 263/264 wiring. Later
        # graph work appends links (2026-06-09: 265/266 procgen-blend stage),
        # so pin the floor, not equality.
        assert self.wf.get("last_link_id") >= 264
        assert self.wf.get("last_link_id") == max(
            L[0] for L in self.wf["links"])


# ---------------------------------------------------------------------------
# 2. EpisodeAssembler WAV save
# ---------------------------------------------------------------------------

class TestEpisodeAssemblerWavSave:
    """CPU-only test: patches in-flight ledger so the assembler picks a
    temp dir, then verifies a valid 16-bit PCM WAV is written and
    output_path is a real file path."""

    def test_wav_saved_and_path_returned(self, tmp_path):
        import torch

        # THE PACKAGE IMPORT, never a fresh FLAT one (2026-10-14). These tests
        # used to delete every *scene_sequencer* module and import it flat --
        # which always failed on the module's own relative imports, so both
        # tests skipped on every box since they were written, while the
        # deletion left `nodes.scene_sequencer` absent from sys.modules and
        # broke test_foley_speech's mux test whenever it ran later.
        from nodes import scene_sequencer as sc

        # Build a minimal audio input
        sr = 24000
        dur = 1.0
        samples = int(sr * dur)
        waveform = torch.zeros(1, 2, samples)
        audio_in = {"waveform": waveform, "sample_rate": sr}

        # Patch in_flight_ledger_path to return a synthetic ledger path
        # inside tmp_path so the WAV lands there.
        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        ep_id = "test_ep_wav"
        fake_ledger = audio_dir / f"{ep_id}_ledger.json"
        fake_ledger.write_text("{}", encoding="utf-8")

        import nodes._otr_ledger as oled
        original_fn = oled.in_flight_ledger_path
        oled.in_flight_ledger_path = lambda: fake_ledger

        try:
            node = sc.EpisodeAssembler()
            # Call assemble with a single silent scene_audio (matches
            # EpisodeAssembler.assemble signature)
            result = node.assemble(
                scene_audio=audio_in,
                opening_theme_audio=None,
                closing_theme_audio=None,
            )
        finally:
            oled.in_flight_ledger_path = original_fn

        _audio_out, output_path, _info, _audio_done = result

        # output_path must be a real file (not the old placeholder)
        assert os.path.isfile(output_path), (
            f"output_path must be a real WAV file, got: {output_path!r}"
        )
        assert output_path.endswith(".wav"), f"Expected .wav, got: {output_path}"

        # Validate it is a readable 16-bit PCM WAV
        with wave.open(output_path, "rb") as wf:
            assert wf.getsampwidth() == 2, "Expected 16-bit PCM"
            assert wf.getnchannels() == 2
            assert wf.getframerate() == sr
            assert wf.getnframes() == samples

    def test_wav_save_failure_stops_the_run(self, tmp_path):
        """If the WAV cannot be saved, the run stops here, not after the video
        render that the final mux would then refuse."""
        import torch

        from nodes import scene_sequencer as sc

        sr = 24000
        samples = int(sr * 0.5)
        waveform = torch.zeros(1, 1, samples)
        audio_in = {"waveform": waveform, "sample_rate": sr}

        import nodes._otr_ledger as oled
        original_fn = oled.in_flight_ledger_path
        # A folder that CANNOT be created on any platform: its "parent" is a
        # regular file. (The old "/nonexistent_otr_path" was creatable on
        # Windows -- the save succeeded, wrote a WAV to the drive root, and the
        # failure branch never ran. Sonnet QA on 1f169d40.)
        blocker = tmp_path / "not_a_folder"
        blocker.write_text("a file, so nothing can be created beneath it")
        oled.in_flight_ledger_path = lambda: blocker / "audio" / "ep_ledger.json"

        try:
            node = sc.EpisodeAssembler()
            with pytest.raises(RuntimeError, match="master WAV could not be saved"):
                node.assemble(
                    scene_audio=audio_in,
                    opening_theme_audio=None,
                    closing_theme_audio=None,
                )
        finally:
            oled.in_flight_ledger_path = original_fn
        assert not (blocker.parent / "audio").exists()


# ---------------------------------------------------------------------------
# 3. validate_workflow_contract on the rewired JSON
# ---------------------------------------------------------------------------

class TestWorkflowContractPostChunkE:
    def test_validate_passes(self):
        try:
            from nodes._workflow_validation import validate_workflow_contract
            import nodes as nodes_pkg
            mappings = getattr(nodes_pkg, "NODE_CLASS_MAPPINGS", {})
        except ImportError:
            pytest.skip("nodes package not importable in this env")

        wf = json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))
        # Should not raise
        validate_workflow_contract(wf, mappings, strict_unknown_types=False)


# ---------------------------------------------------------------------------
# 4. Tombstoned type names
# ---------------------------------------------------------------------------

class TestTombstonesRaiseValidationError:
    def _wf_with_node(self, node_type):
        wf = json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))
        wf["nodes"].append({
            "id": 9999, "type": node_type,
            "inputs": [], "outputs": [], "widgets_values": [],
        })
        return wf

    @pytest.mark.parametrize("node_type", [
        "OTR_VideoPlan",
        "OTR_ShotDurationCalculator",
        "OTR_FixedShotDurationStub",
        "OTR_RenderPlan",
        # Chunk E completion (2026-06-09): the legacy FLUX topology gate +
        # the gate-bound loader shells (V-5: no deferred-loader shell
        # nodes survive; loading is adapter-internal).
        "OTR_FluxBranchGate",
        "OTR_DeferredCheckpointLoader",
        "OTR_DeferredLtxTextEncoderLoader",
    ])
    def test_tombstoned_node_raises(self, node_type):
        try:
            from nodes._workflow_validation import (
                validate_workflow_contract, WorkflowDeletedNodeError,
            )
            import nodes as nodes_pkg
            mappings = getattr(nodes_pkg, "NODE_CLASS_MAPPINGS", {})
        except ImportError:
            pytest.skip("nodes package not importable in this env")

        wf = self._wf_with_node(node_type)
        with pytest.raises(WorkflowDeletedNodeError):
            validate_workflow_contract(wf, mappings, strict_unknown_types=False)


def test_an_unsaved_ledger_after_the_mix_stops_the_run(tmp_path, monkeypatch):
    """The shifted line timing must reach disk, or video and captions run
    early against the audio (review, 2026-11-29)."""
    import json as _json

    import torch

    import nodes._otr_ledger as oled
    from nodes import scene_sequencer as sc

    ledger = tmp_path / "audio" / "ep_ledger.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(_json.dumps({"episode_id": "ep", "meta": {}, "lines": []}),
                      encoding="utf-8")
    monkeypatch.setattr(oled, "in_flight_ledger_path", lambda: ledger)
    monkeypatch.setattr(oled, "save_ledger_safe", lambda path, led: False)
    sr = 24000
    audio_in = {"waveform": torch.zeros(1, 1, sr // 2), "sample_rate": sr}
    with pytest.raises(RuntimeError, match="could not be loaded or saved"):
        sc.EpisodeAssembler().assemble(
            scene_audio=audio_in, opening_theme_audio=None,
            closing_theme_audio=None)



def test_an_unrelated_write_back_fault_stays_a_warning(tmp_path, monkeypatch):
    """Only a ledger that cannot be read or written stops the run."""
    import json as _json

    import torch

    import nodes._otr_ledger as oled
    from nodes import scene_sequencer as sc

    ledger = tmp_path / "audio" / "ep_ledger.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(_json.dumps({"episode_id": "ep", "meta": {}, "lines": []}),
                      encoding="utf-8")
    monkeypatch.setattr(oled, "in_flight_ledger_path", lambda: ledger)

    def _broken(*_args, **_kwargs):
        raise ValueError("an unrelated fault")

    monkeypatch.setattr(oled, "record_phase_ms", _broken)
    sr = 24000
    audio_in = {"waveform": torch.zeros(1, 1, sr // 2), "sample_rate": sr}
    sc.EpisodeAssembler().assemble(
        scene_audio=audio_in, opening_theme_audio=None, closing_theme_audio=None)
