"""Audio that is empty or holds a broken sample must not stop a render.

A replay hands ``OTR_AudioEnhance`` an empty batch (its audio is already
mastered), and one NaN sample used to turn a whole volume curve into NaN, which
the drawing code cannot convert to a pixel position. CPU only.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from nodes import _otr_ledger
from nodes._otr_shared.scope_draw import analyze_audio_np
from nodes.audio_enhance import AudioEnhance
from nodes.video_engine import _analyze_audio

RATE, FPS = 24000, 25


@pytest.mark.parametrize("settings", [
    {}, {"lpf_cutoff_hz": 8000.0}, {"tape_emulation": "medium"}, {"haas_delay_ms": 0.5},
])
def test_an_empty_batch_passes_through_and_writes_no_record(monkeypatch, settings):
    def no_ledger():
        raise AssertionError("an empty batch must not touch the episode record")
    monkeypatch.setattr(_otr_ledger, "in_flight_ledger_path", no_ledger)
    audio = {"waveform": torch.zeros(1, 1, 0), "sample_rate": RATE}
    (out,) = AudioEnhance().enhance(audio, target_sample_rate=48000, **settings)
    assert tuple(out["waveform"].shape) == (1, 2, 0)
    assert out["sample_rate"] == 48000


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_broken_sample_leaves_every_other_frame_alone(bad):
    clean = (0.4 * np.sin(np.linspace(0, 400, RATE))).astype(np.float32)
    broken = clean.copy()
    broken[10] = bad
    volume, freqs, waves = analyze_audio_np(broken, RATE, FPS, FPS)
    assert np.isfinite(volume).all()
    assert all(np.isfinite(row).all() for row in (*freqs, *waves))
    assert np.isfinite(_analyze_audio(broken, RATE, FPS, FPS)).all()
    # The caller's own samples are not rewritten.
    assert not np.isfinite(broken[10])
