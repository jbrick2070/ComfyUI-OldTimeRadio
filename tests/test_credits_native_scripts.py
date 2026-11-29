"""The credits, cleanup and title faults seen in the 2026-11-28 Hindi,
Japanese and Mandarin episodes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from nodes import _otr_ledger_clean as LC
from nodes import _otr_shaped_text as ST
from nodes import _otr_writer_tail as WT
from nodes import otr_credits_roll as CR

FONTS = Path(__file__).resolve().parents[1] / "nodes" / "fonts"
DEVANAGARI = str(FONTS / "OTRNotoDevanagariLatin-Regular.ttf")
CJK = str(FONTS / "NotoSansSC-Regular.otf")


def _draw():
    return ImageDraw.Draw(Image.new("RGBA", (1920, 200), (0, 0, 0, 0)))


@pytest.mark.parametrize("text", [
    "我不曾见过一个和我同性的人，除了在镜子里见到自己的面孔以外，我不记得任何女子的相貌。",
    "夜中の鐘が鳴る前に、私はもう一度だけあの扉の前に立って、燃える薪の山を見つめていた。",
])
def test_chinese_and_japanese_lines_stay_inside_the_column(text):
    draw, font = _draw(), ImageFont.truetype(CJK, 20)
    lines = CR._wrap(draw, text, font, 300)
    assert len(lines) > 1
    assert max(draw.textlength(ln, font=font) for ln in lines) <= 300
    assert "".join(lines) == text
    assert not any(ln[0] in "，。、" for ln in lines)


def test_english_wraps_as_before():
    draw, font = _draw(), ImageFont.truetype(DEVANAGARI, 20)
    text = "the lamp in the keeper's window burned all night and nobody came"
    lines = CR._wrap(draw, text, font, 220)
    assert " ".join(lines) == text
    assert all(draw.textlength(ln, font=font) <= 220 for ln in lines)


def test_an_over_wide_word_breaks_unless_the_caller_ellipsizes_it():
    draw, font = _draw(), ImageFont.truetype(DEVANAGARI, 20)
    token = "RECIPE_LTX8_I2V_v2+prequalification[tiled_vae=off,t5_device=cpu]"
    assert "".join(CR._wrap(draw, token, font, 200)) == token
    assert len(CR._wrap(draw, token, font, 200)) > 1
    assert CR._wrap(draw, token, font, 200, split_words=False) == [token]


def test_the_cast_column_never_draws_past_its_width():
    h = 1080
    row = {"name": "पिंकी वोलकोव (PINKY VOLKOV)", "line": "kokoro · hf_beta",
           "sig": "short declarative sentences ending with periods, frequent "
                  "use of negative constructions to deflect, long pauses"}
    seen = []

    class Recorder:
        def __init__(self):
            self.draw = _draw()

        def __getattr__(self, name):
            return getattr(self.draw, name)

        def text(self, xy, text, font=None, fill=None):
            seen.append(self.draw.textlength(text, font=font))

    CR._draw_cast_rows(Recorder(), 742, 100, [row], h, CR._SIG_LINES_MAX)
    assert len(seen) >= 3
    assert max(seen) <= CR._COL2_W


@pytest.mark.parametrize("left", [", , ", "... —", "  ", "।"])
def test_a_repair_cannot_leave_a_line_with_nothing_to_say(left):
    assert not LC._has_speech(left)


def test_removing_every_word_from_a_line_is_refused():
    text = "फिर वही ध्वनि, क्लारा ने डिस्क रख दी, और"
    quotes = ["फिर वही ध्वनि", "क्लारा ने डिस्क रख दी", "और"]
    intervals = [(text.index(q), text.index(q) + len(q)) for q in quotes]
    spans = LC._merge_repair_spans(text, intervals)
    with pytest.raises(ValueError):
        LC._splice_replacements(
            text, spans,
            [{"span_id": s.span_id, "replacement": ""} for s in spans])
    assert LC._covers_spoken_row(text, intervals)


@pytest.mark.parametrize("title, meta, expected", [
    ("सिग्नल लॉस्ट", {"episode_language": "hi"}, True),
    ("“सिग्नल लॉस्ट”", {"episode_language": "hi"}, True),
    ("SIGNAL LOST", {}, True),
    ("Signal Lost Over Europa", {}, False),
    ("ठंडी ग्राफ़ोन की चमड़ी", {"episode_language": "hi"}, False),
    ("", {}, False),
])
def test_the_station_name_is_not_a_title(title, meta, expected):
    assert WT._is_station_name(title, meta) is expected


def _caption_ffmpeg():
    from nodes._otr_shared.ffmpeg import caption_support_gap, resolve_caption_ffmpeg
    ffmpeg = resolve_caption_ffmpeg()
    if not ffmpeg or caption_support_gap(ffmpeg):
        pytest.skip("no ffmpeg with libass on this machine")
    return ffmpeg


def test_hindi_is_shaped_and_measured_to_the_same_width(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path))
    ffmpeg = _caption_ffmpeg()
    font = ImageFont.truetype(DEVANAGARI, 40)
    work = tmp_path / "shape"
    work.mkdir()
    words = ST.ShapedWords(str(work), ffmpeg, corpus=["किताब क्लारा"])
    image = Image.new("RGBA", (900, 90), (0, 0, 0, 0))
    plain = ImageDraw.Draw(image)
    draw = ST.ShapedDraw(plain, words)
    text = "सिग्नल किताब Julian 42"
    width = draw.textlength(text, font=font)
    # Shaping joins the conjunct and reorders the vowel, so the line is
    # narrower than the letter-by-letter drawing.
    assert 0 < width < plain.textlength(text, font=font)
    draw.text((10, 10), text, font=font, fill=(255, 255, 255, 255))
    left, top, right, bottom = image.getbbox()
    assert 8 <= left <= 16
    assert abs((right - 10) - width) <= 6
    box = plain.textbbox((10, 10), "Julian", font=font)
    assert top < box[3] and bottom > box[1]
    words.close()
    assert not work.exists()


def test_without_a_shaper_the_text_is_still_drawn(tmp_path):
    font = ImageFont.truetype(DEVANAGARI, 24)
    words = ST.ShapedWords(str(tmp_path / "w"), str(tmp_path / "no-ffmpeg"))
    image = Image.new("RGBA", (400, 60), (0, 0, 0, 0))
    ST.ShapedDraw(ImageDraw.Draw(image), words).text(
        (5, 5), "किताब", font=font, fill=(255, 255, 255, 255))
    assert image.getbbox() is not None


def test_a_vowel_sign_stays_with_its_consonant():
    from nodes import _otr_captions as CAP
    assert CAP._grapheme_clusters("\u0915\u093f\u0924\u093e\u092c") == [
        "\u0915\u093f", "\u0924\u093e", "\u092c"]


@pytest.mark.parametrize("left", ["(pause), .", "[fade] ...", ", (\u0939\u0901\u0938\u0940) ,"])
def test_a_direction_plus_punctuation_says_nothing(left):
    assert not LC._says_something(left)


def test_a_station_name_everywhere_still_yields_another_title():
    from types import SimpleNamespace
    outline = SimpleNamespace(title="Signal Lost",
                              premise="A keeper hides the last record, and waits.")
    assert WT._fallback_title(outline, {}) == "A keeper hides the last record"


def test_a_large_cast_stays_above_the_footer():
    h = 720
    rows = [{"name": "C%d" % i, "line": "kokoro \u00b7 af_heart", "sig": ""}
            for i in range(12)]
    compact = CR._draw_cast_rows(CR._scratch_draw(1280, h), 495, 80, rows, h, -1)
    assert compact < h - 250


@pytest.mark.parametrize("premise, expected", [
    ("Dr. Vale finds a signal in the ice. Then silence.",
     "Dr. Vale finds a signal in"),
    ("The lighthouse. It waits.", "The lighthouse"),
    ("\u706f" * 60, "\u706f" * 40),
])
def test_the_fallback_title_is_not_a_fragment(premise, expected):
    from types import SimpleNamespace
    outline = SimpleNamespace(title="Signal Lost", premise=premise)
    assert WT._fallback_title(outline, {}) == expected


def test_the_title_backstop_never_leaves_the_credits_untitled():
    from nodes import _otr_ledger_cleanup as CLEANUP
    only = {"meta": {"news": {"headline": "Signal Lost"}}}
    assert CLEANUP._source_title_backstop(only) == "Signal Lost"
    only["meta"]["story_contract"] = {"logline": "A keeper waits"}
    assert CLEANUP._source_title_backstop(only) == "A keeper waits"


@pytest.mark.parametrize("w, h", [(1920, 1080), (1280, 720), (854, 480)])
@pytest.mark.parametrize("model", [
    "mistralai/Mistral-Nemo-Instruct-2407",
    "comfy_native:gemma4-e2b-it-int8-convrot",
])
def test_a_long_model_id_stays_whole_and_inside_its_column(w, h, model):
    drawn = []

    class Recorder:
        def __init__(self, draw):
            self._draw = draw

        def __getattr__(self, name):
            return getattr(self._draw, name)

        def text(self, xy, text, font=None, **kwargs):
            drawn.append((xy[0], text, font))

    x = int(CR._COL2_X * h / CR._REF_H)
    scratch = CR._scratch_draw(w, h)
    CR._draw_grid(Recorder(scratch), x, 80, "[ WRITER ]",
                  [("Technical (B):", model)], h,
                  label_w=CR._sc(150, h))
    [(left, _text, font)] = [row for row in drawn if row[1] == model]
    assert left + CR._fw(scratch, model, font) <= x + CR._COL_W_FOR(x, h) + 1


def test_title_words_are_shaped_apart_from_the_rest(tmp_path, monkeypatch):
    asked = []
    words = ST.ShapedWords(str(tmp_path / "w"), "ffmpeg",
                           corpus=["\u0915\u093f\u0924\u093e\u092c \u0918\u0930"],
                           headline="\u0930\u093e\u0924")
    monkeypatch.setattr(words, "_render",
                        lambda wanted, font, cache: asked.append(wanted))
    words.tile("\u0930\u093e\u0924", ImageFont.truetype(DEVANAGARI, 40))
    assert asked == [["\u0930\u093e\u0924"]]



@pytest.mark.parametrize("cast_size", [3, 5, 8])
def test_the_smallest_canvas_keeps_the_writer_block_above_the_footer(cast_size):
    from tests.test_credits_roll_spec import _led

    w, h = 512, 288
    layout = CR.build_credits_layout(_led(), w=w, h=h, manifest={"clips": []})
    model = "comfy_native:gemma4-e2b-it-int8-convrot"
    layout["col2"]["writer_grid"] = [
        (label, model if ("(A)" in label or "(B)" in label) else value)
        for label, value in layout["col2"]["writer_grid"]]
    rows = layout["col2"]["cast_rows"]
    layout["col2"]["cast_rows"] = [rows[i % len(rows)] for i in range(cast_size)]
    CR._use_credits_font_policy(layout)
    x, top = int(CR._COL2_X * h / CR._REF_H), int(CR._MARGIN_TOP * h / CR._REF_H)
    end = CR._draw_col2(CR._scratch_draw(w, h), x, top, layout, w, h)
    assert end <= h - CR._sc(72, h)


@pytest.mark.parametrize("iso", ["en", "es", "hi", "ja", "zh"])
def test_the_credits_name_the_announcer_as_the_captions_do(iso):
    from nodes import _otr_episode_languages as EL
    from tests.test_credits_roll_spec import _led

    led = _led()
    row = EL.row_by_iso(iso)
    led["meta"].update(EL.resolve_ledger(row.label))
    layout = CR.build_credits_layout(led, w=1920, h=1080, manifest={"clips": []})
    label = row.spoken["reserved_announcer_name"]
    assert label in [cast["name"] for cast in layout["col2"]["cast_rows"]]
    [transcript] = [block for kind, block in layout["col3_flow"] if kind == "transcript"]
    assert transcript["lines"][0]["speaker"] == label
