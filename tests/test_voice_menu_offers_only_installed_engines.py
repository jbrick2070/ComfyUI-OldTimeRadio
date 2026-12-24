"""Cast Lock's voice menu lists only engines this copy of the pack has.

The registry download comes without IndexTTS2. Offering it there let a user pick
a voice engine that failed only after the script had been written.
"""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from nodes._otr_audio_engines import registry
from nodes.cast_lock import _CHAR_VOICE_ENGINES, CastLock

_REPO = Path(__file__).resolve().parents[1]


def _menu():
    return CastLock.INPUT_TYPES()["optional"]["char_voice_engine"][0]


def test_a_full_copy_offers_every_engine():
    importlib.import_module("nodes._otr_audio_engines")
    assert _menu() == list(_CHAR_VOICE_ENGINES)
    assert CastLock.VALIDATE_INPUTS(char_voice_engine="indextts2") is True


def test_an_absent_engine_is_not_offered_and_a_saved_pick_stops_at_the_start(monkeypatch):
    monkeypatch.delitem(registry._REGISTRY, "indextts2")
    assert "indextts2" not in _menu()
    assert "kokoro" in _menu()
    assert "indextts2" in CastLock.VALIDATE_INPUTS(char_voice_engine="indextts2")


@pytest.mark.parametrize("value", ["auto", "kokoro", "elevenlabs", None])
def test_every_other_saved_pick_is_admitted(monkeypatch, value):
    monkeypatch.delitem(registry._REGISTRY, "indextts2")
    assert CastLock.VALIDATE_INPUTS(char_voice_engine=value) is True


def test_loading_inside_the_pack_leaves_the_import_path_alone():
    code = ("import sys, os; import nodes._otr_vram_levers; "
            "here = os.path.normcase(os.path.join(os.getcwd(), 'nodes')); "
            "sys.exit(here in [os.path.normcase(p) for p in sys.path])")
    assert subprocess.run([sys.executable, "-c", code], cwd=_REPO, timeout=120).returncode == 0
