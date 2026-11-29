"""Draw complex-script credit text through the caption renderer.

PIL draws Devanagari one code point at a time unless it was built against a
shaping library, and the builds ComfyUI ships on Windows and macOS load none:
vowel signs land on the wrong side of their consonant and conjuncts never form.
The caption burn already draws the same script correctly, because ffmpeg's
libass shapes with HarfBuzz. This module borrows it: each WORD is drawn once,
white on black, packed onto a few pages, and the cut-out is used as the mask
PIL paints in the row's own colour. A line is its words, spaced as the face
spaces them, so measuring and drawing agree.

Only words that need shaping take this path; every other string is drawn by
PIL exactly as before. When the box cannot run it (no ffmpeg with libass), the
text is still drawn, unshaped, and the log says so.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import struct
import uuid

try:
    from ._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

log = logging.getLogger("OldTimeRadio")

#: Devanagari through Sinhala: the Indic blocks, every one of which reorders or
#: stacks glyphs. Chinese, Japanese and Latin need no shaping.
_SHAPED_RANGES = ((0x0900, 0x0DFF),)

#: One atlas page. A page is a single ffmpeg frame, so its size is bounded.
_PAGE_W = 2048
_PAGE_H = 2048
_MIN_PAD = 4


def _pad(size: int) -> int:
    """Room around a word's cell, so a neighbour's overhang stays out of it."""
    return max(_MIN_PAD, size // 4)


def needs_shaping(text: str) -> bool:
    return any(lo <= ord(ch) <= hi
               for ch in str(text or "") for lo, hi in _SHAPED_RANGES)


def _line_metrics(face_path: str) -> "tuple[float, float]":
    """(ascent, descent) in ems from the face's OS/2 table.

    libass sizes a font so that ``Fontsize`` spans ascent + descent, where PIL
    sizes it by the em; these two numbers convert one into the other."""
    with open(face_path, "rb") as fh:
        data = fh.read()
    base = 0
    if data[:4] == b"ttcf":
        base = struct.unpack(">I", data[12:16])[0]
    count = struct.unpack(">H", data[base + 4:base + 6])[0]
    tables = {}
    for i in range(count):
        at = base + 12 + 16 * i
        tag, _sum, offset, _length = struct.unpack(">4sIII", data[at:at + 16])
        tables[tag] = offset
    em = struct.unpack(">H", data[tables[b"head"] + 18:tables[b"head"] + 20])[0]
    ascent, descent = struct.unpack(
        ">HH", data[tables[b"OS/2"] + 74:tables[b"OS/2"] + 78])
    return ascent / em, descent / em


class ShapedWords:
    """Word masks for one credits render. ``work_dir`` is removed by
    :meth:`close`."""

    def __init__(self, work_dir: str, ffmpeg: str, corpus=(), headline=""):
        self._dir = work_dir
        self._ffmpeg = ffmpeg
        self._corpus = sorted({w for s in corpus for w in str(s).split()
                               if needs_shaping(w)})
        # The title is fitted by trying one size after another, so its words
        # are drawn on their own rather than with the whole text each time.
        self._headline = [w for w in str(headline).split() if needs_shaping(w)]
        self._tiles: dict = {}
        self._broken = False

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def tile(self, word: str, font):
        """``(mask, dx, dy, advance)`` for ``word`` in ``font``, or None when it
        cannot be shaped here. Paste the mask at ``(x + dx, y + dy)``."""
        face = getattr(font, "path", None)
        if self._broken or not isinstance(face, str) or not os.path.isfile(face):
            return None
        cache = self._tiles.setdefault((face, font.size), {})
        if word not in cache:
            group = self._headline if word in self._headline else self._corpus
            wanted = [w for w in dict.fromkeys([word] + group)
                      if w not in cache]
            try:
                self._render(wanted, font, cache)
            except Exception as exc:  # noqa: BLE001 -- the card still ships
                self._broken = True
                log.warning(
                    "[OTR_CreditsRoll] complex-script text could not be shaped "
                    "(%s); the credits draw it letter by letter. Shaping needs "
                    "an ffmpeg with libass and a short enough output path.",
                    type(exc).__name__)
                return None
        return cache.get(word)

    def _render(self, words, font, cache) -> None:
        ascent_em, descent_em = _line_metrics(font.path)
        size = font.size
        ass_size = size * (ascent_em + descent_em)
        pad = _pad(size)
        cell_h = int(math.ceil(ass_size)) + 2 * pad
        dy = int(round(font.getmetrics()[0] - size * ascent_em)) - pad
        pages, page, x, y = [], [], 0, 0
        for word in words:
            # Shaping usually narrows a word; the margin covers the rest.
            cell_w = min(_PAGE_W, int(font.getlength(word) * 1.5) + 2 * size)
            if x + cell_w > _PAGE_W:
                x, y = 0, y + cell_h
            if y + cell_h > _PAGE_H:
                pages.append(page)
                page, x, y = [], 0, 0
            page.append((word, x, y, cell_w))
            x += cell_w
        if page:
            pages.append(page)
        for cells in pages:
            image = self._draw_page(cells, font, ass_size, cell_h)
            for word, cx, cy, cw in cells:
                mask = image.crop((cx, cy, cx + cw, cy + cell_h))
                ink = mask.getbbox()
                if ink is None:
                    raise RuntimeError("shaped word drew nothing")
                advance = ink[2] - pad + max(1, size // 20)
                cache[word] = (mask.crop((0, 0, ink[2], cell_h)), -pad, dy,
                               advance)

    def _draw_page(self, cells, font, ass_size, cell_h):
        from PIL import Image
        try:
            from ._otr_captions import _ass_escape
            from ._otr_paths import confine_to_output_tree
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            from _otr_captions import _ass_escape  # type: ignore
            from _otr_paths import confine_to_output_tree  # type: ignore
        family = font.getname()[0].replace(",", " ")
        height = max(cy for _w, _x, cy, _cw in cells) + cell_h
        height += height % 2
        fonts = confine_to_output_tree(
            os.path.join(self._dir, "fonts"), "credits shaping fonts folder")
        os.makedirs(fonts, exist_ok=True)
        face_copy = confine_to_output_tree(
            os.path.join(fonts, os.path.basename(font.path)),
            "credits shaping font")
        if not os.path.isfile(face_copy):
            shutil.copyfile(font.path, face_copy)
        stem = uuid.uuid4().hex[:8]
        script = confine_to_output_tree(
            os.path.join(self._dir, stem + ".ass"), "credits shaping script")
        page = confine_to_output_tree(
            os.path.join(self._dir, stem + ".png"), "credits shaping page")
        head = (
            "[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\n"
            "WrapStyle: 2\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, BorderStyle, "
            "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: W,%s,%.2f,&H00FFFFFF,1,0,0,7,0,0,0,1\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Text\n"
        ) % (_PAGE_W, height, family, ass_size)
        body = "".join(
            "Dialogue: 0,0:00:00.00,0:00:10.00,W,{\\pos(%d,%d)}%s\n"
            % (cx + _pad(font.size), cy + _pad(font.size), _ass_escape(word))
            for word, cx, cy, _cw in cells)
        with open(script, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(head + body)
        # By basename from the work folder, so no drive letter reaches the
        # filtergraph parser.
        cmd = [
            self._ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
            "-i", "color=c=black:s=%dx%d:d=1" % (_PAGE_W, height),
            "-sws_flags", "accurate_rnd+full_chroma_int",
            "-vf", "format=rgb24,ass=%s.ass:fontsdir=fonts:shaping=complex" % stem,
            "-frames:v", "1", stem + ".png",
        ]
        result = otr_proc.run(cmd, capture_output=True, text=True,
                              errors="replace", cwd=self._dir, timeout=120)
        if result.returncode != 0 or not os.path.isfile(page):
            raise RuntimeError("ffmpeg could not draw the shaped text")
        with Image.open(page) as image:
            return image.convert("L")


class ShapedDraw:
    """A PIL ``ImageDraw`` that shapes the strings needing it.

    Answers ``text``, ``textlength`` and ``textbbox`` for those strings and
    hands everything else, and every other drawing call, to PIL untouched."""

    def __init__(self, draw, words: ShapedWords):
        self._draw = draw
        self._words = words

    def __getattr__(self, name):
        return getattr(self._draw, name)

    def _layout(self, text, font):
        """``([(x, tile_or_None, word), ...], width)``, or None when the string
        is PIL's to draw."""
        text = str(text)
        if "\n" in text or not needs_shaping(text):
            return None
        space = self._draw.textlength(" ", font=font)
        x, placed = 0.0, []
        for index, word in enumerate(text.split(" ")):
            if index:
                x += space
            if not word:
                continue
            if needs_shaping(word):
                tile = self._words.tile(word, font)
                if tile is None:
                    return None
                placed.append((x, tile, word))
                x += tile[3]
            else:
                placed.append((x, None, word))
                x += self._draw.textlength(word, font=font)
        return placed, x

    def textlength(self, text, font=None, **kwargs):
        plan = self._layout(text, font)
        if plan is None:
            return self._draw.textlength(text, font=font, **kwargs)
        return plan[1]

    def textbbox(self, xy, text, font=None, **kwargs):
        plan = self._layout(text, font)
        if plan is None:
            return self._draw.textbbox(xy, text, font=font, **kwargs)
        x0, y0 = xy
        tops, bottoms = [], []
        for x, tile, word in plan[0]:
            if tile is None:
                box = self._draw.textbbox((x0 + x, y0), word, font=font)
                tops.append(box[1])
                bottoms.append(box[3])
            else:
                mask, _dx, dy, _advance = tile
                ink = mask.getbbox()
                tops.append(y0 + dy + ink[1])
                bottoms.append(y0 + dy + ink[3])
        return (x0, min(tops, default=y0),
                x0 + int(math.ceil(plan[1])), max(bottoms, default=y0))

    def text(self, xy, text, fill=None, font=None, **kwargs):
        plan = self._layout(text, font)
        if plan is None:
            self._draw.text(xy, text, fill=fill, font=font, **kwargs)
            return
        x0, y0 = xy
        for x, tile, word in plan[0]:
            if tile is None:
                self._draw.text((x0 + x, y0), word, fill=fill, font=font)
            else:
                mask, dx, dy, _advance = tile
                self._draw.bitmap((int(round(x0 + x)) + dx, int(y0) + dy),
                                  mask, fill=fill)
