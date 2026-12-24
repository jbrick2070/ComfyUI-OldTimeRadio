"""A finished episode's record names its files relative to the output folder.

ComfyUI serves the output folder, so a full path in the record that stays there
shows the account name to anyone who can reach the server. The last save makes
every path in it relative; a replay of that episode turns them back into real
paths in its own folder. CPU only.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts"))

from nodes import _otr_ledger as OTRL  # noqa: E402
from nodes import otr_master_audio_mux as MUX  # noqa: E402
from nodes import production_ledger as PL  # noqa: E402
from nodes._otr_paths import (  # noqa: E402
    episode_paths_under, output_root_for_ledger, relative_output_paths,
    resolve_output_relative, to_output_relative)
from tests.test_canonical_replay import _freeze, _make_episode  # noqa: E402

EP = "signal_lost_frozen_20260902_000000"


@pytest.fixture
def output(tmp_path, monkeypatch):
    root = tmp_path / "output"
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(root))
    monkeypatch.setattr(PL, "_default_out_dir", lambda ep=None: str(
        root / "otr" / "episodes" / (ep or "pending") / "audio"))
    return root


def _strings(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def test_only_paths_inside_the_output_folder_change(tmp_path):
    root = tmp_path / "output"
    still = root / "otr" / "episodes" / EP / "stills" / "a.png"
    outside = str(tmp_path / "models" / "voice.pt")
    record = {"images": [{"path": str(still), "note": f"wrote {still}"}],
              "voice": outside, "root": str(root), "text": "and/or", "n": 3, "none": None}
    before = copy.deepcopy(record)
    assert relative_output_paths(record, root) == {
        "images": [{"path": f"otr/episodes/{EP}/stills/a.png", "note": f"wrote {still}"}],
        "voice": outside, "root": str(root), "text": "and/or", "n": 3, "none": None}
    assert record == before


def test_a_sibling_folder_with_the_same_start_is_not_inside(tmp_path):
    sibling = str(tmp_path / "output_old" / "a.png")
    assert relative_output_paths({"p": sibling}, tmp_path / "output") == {"p": sibling}


def test_the_last_save_leaves_no_full_path_in_the_record(output, monkeypatch):
    ep, ledger = _make_episode(output / "otr" / "episodes", EP)
    ledger_path = ep / "audio" / f"{EP}_ledger.json"
    ledger["music"] = [{"cue_id": "opening", "wav_path": str(ep / "audio" / "music_cue_opening.wav")}]
    ledger["meta"]["procgen_path"] = str(ep / "audio" / f"{EP}.mp4")
    ledger["receipts"] = {"some_new_renderer": [{"clip": str(ep / "video" / "b001.mp4")}]}
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    monkeypatch.setattr(MUX, "_episodes_root", lambda: output / "otr" / "episodes")
    monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: ledger_path)

    final = str(ep / f"{EP}_silent_final.mp4")
    line = MUX.OTRMasterAudioMux()._stamp_terminal_paths(
        final, None, str(ep / "audio" / f"{EP}_master.wav"),
        MUX._episode_stem(str(ep / f"{EP}_silent.mp4")))

    assert line.startswith("stamped ledger"), line
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert saved["music"][0]["wav_path"] == f"otr/episodes/{EP}/audio/music_cue_opening.wav"
    assert saved["images"]["images"][0]["pool_path"] == f"otr/episodes/{EP}/stills/scene_b001.png"
    assert [text for text in _strings(saved) if os.path.isabs(text)] == []


def _replayed(output, relative):
    ep, ledger = _make_episode(output / "otr" / "episodes", EP)
    shared = output / "otr" / "episodes" / "_shared" / "stills_cache" / "c.png"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"\x89PNG shared")
    ledger["images"]["images"][1]["pool_path"] = str(shared)
    if relative:
        ledger = relative_output_paths(ledger, output)
        assert not os.path.isabs(ledger["images"]["images"][0]["path"])
    (ep / "audio" / f"{EP}_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    bundle = _freeze(ep, output / "otr" / "episodes" / "_replay")
    led = PL.import_replay_bundle(str(bundle), "signal_lost_replayed_20260902_000001")
    return Path(led.path).parents[1], led.data["images"]["images"], shared


@pytest.mark.parametrize("relative", [False, True], ids=["older-record", "finished-record"])
def test_a_replay_opens_the_pictures_in_its_own_folder(output, relative):
    root, (still, portrait), shared = _replayed(output, relative)
    assert root.name == "signal_lost_replayed_20260902_000001"
    for value, name in ((still["path"], "stills/scene_b001.png"),
                        (still["pool_path"], "stills/scene_b001.png"),
                        (portrait["path"], "portraits/c02.png")):
        assert Path(value) == root / name
        assert Path(value).is_file()
    assert Path(portrait["pool_path"]) == shared


@pytest.mark.parametrize("episode_id, path", [
    (EP, f"otr/episodes/{EP}/../../../../evil.wav"),
    (EP, f"otr/episodes/{EP}/a\\..\\..\\evil.wav"),
    (EP, "otr/../../evil.wav"),
    ("..", "otr/episodes/../evil.wav"),
])
def test_a_replay_never_builds_a_path_that_climbs_out(output, episode_id, path):
    assert episode_paths_under({"p": path}, episode_id, output / "new") == {"p": path}


def test_a_failed_speech_detector_saves_no_full_path(tmp_path, monkeypatch):
    from nodes._otr_video_engines import foley_speech

    def fail(*_a, **_k):
        raise FileNotFoundError(2, "No such file or directory", str(tmp_path / "vad.onnx"))

    monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: None)
    row = {"beat_id": "b1", "engine_id": "x", "foley_path": str(tmp_path / "b1.wav")}
    monkeypatch.setattr(foley_speech, "detect_foley_speech", fail)
    outer, _ = MUX._analyse_foley_speech([dict(row)])
    assert "vad.onnx" in outer["b1"]["reason"]
    assert tmp_path.name not in outer["b1"]["reason"]


def _link(link, real):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(real), str(link))
    else:
        link.symlink_to(real, target_is_directory=True)


@pytest.mark.parametrize("linked, target", [
    ("output", "disk"), ("output/otr", "disk/otr"), ("output/otr", "disk/radio")])
def test_a_linked_folder_is_recognized_by_either_name(tmp_path, monkeypatch, linked, target):
    """Only what the output folder really holds is shortened, and every
    shortened path opens the file it named."""
    output, disk = tmp_path / "output", tmp_path / "disk"
    link, real = tmp_path / linked, tmp_path / target
    real.mkdir(parents=True)
    link.parent.mkdir(exist_ok=True)
    _link(link, real)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(output))
    picture = output / "otr" / "episodes" / "ep" / "a.png"
    ledger = picture.parent / "audio" / "ep_ledger.json"
    ledger.parent.mkdir(parents=True)
    for made in (picture, ledger, output / "loose.png", disk / "stream" / "b.png"):
        made.parent.mkdir(exist_ok=True)
        made.write_bytes(b"x")

    root = output_root_for_ledger(ledger)
    real_picture = os.path.realpath(picture)
    assert relative_output_paths([str(picture), real_picture], root) == [
        "otr/episodes/ep/a.png"] * 2
    assert to_output_relative(real_picture, output_root=root) == "otr/episodes/ep/a.png"
    assert os.path.samefile(resolve_output_relative("otr/episodes/ep/a.png"), picture)
    assert relative_output_paths(str(output / "loose.png"), root) == "loose.png"

    beside = str(disk / "stream" / "b.png")
    held = linked == "output"  # then the target folder is the output folder
    assert relative_output_paths(beside, root) == ("stream/b.png" if held else beside)
