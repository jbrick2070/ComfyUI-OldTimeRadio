"""The scope pictures' scanline and vignette step works only on drawn pixels.

It must give the same bytes as working on the whole frame, which is what the
reference below does.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from nodes._otr_shared import scope_draw


def _whole_frame(img, scanlines, vignette):
    lined = Image.alpha_composite(img.convert("RGBA"), scanlines).convert("RGB")
    pixels = np.array(lined, dtype=np.float32) * vignette[:, :, np.newaxis]
    return np.clip(pixels, 0, 255).astype(np.uint8)


def _overlays(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    distance = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2))
    vignette = np.clip(1.0 - distance * 0.35, 0.45, 1.0).astype(np.float32)
    return scope_draw.build_scanlines(w, h), vignette


@pytest.mark.parametrize("size", [(320, 180), (180, 320), (97, 61)])
@pytest.mark.parametrize("bg", [scope_draw.CRT_BG, (10, 7, 5)])
def test_drawn_pixels_only_gives_the_same_bytes(size, bg):
    w, h = size
    scanlines, vignette = _overlays(w, h)
    rng = np.random.default_rng(7)
    empty = Image.new("RGB", size, bg)
    drawn = empty.copy()
    pen = ImageDraw.Draw(drawn)
    for _ in range(40):
        box = np.sort(rng.integers(0, [[w], [h]], size=(2, 2)))
        pen.rectangle([box[0][0], box[1][0], box[0][1], box[1][1]],
                      outline=tuple(int(c) for c in rng.integers(0, 256, 3)))
    full = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    for frame in (empty, drawn, full):
        got = scope_draw.crt_post(frame, bg, scanlines, vignette)
        assert np.array_equal(got, _whole_frame(frame, scanlines, vignette))


def test_a_second_clip_does_not_reuse_the_first_ones_background():
    for size in ((64, 48), (48, 64), (64, 48)):
        scanlines, vignette = _overlays(*size)
        for bg in (scope_draw.CRT_BG, (10, 7, 5)):
            frame = Image.new("RGB", size, bg)
            got = scope_draw.crt_post(frame, bg, scanlines, vignette)
            assert np.array_equal(got, _whole_frame(frame, scanlines, vignette))


def test_grain_is_clipped_at_both_ends():
    frame = np.array([[[0, 128, 255]]], dtype=np.uint8)
    assert scope_draw.add_grain(frame, np.array([[[-5, 3, 9]]], np.int16)).tolist() == [[[0, 131, 255]]]
