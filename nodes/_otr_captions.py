"""otr_captions.py -- build burned-in SDH open captions (.ass) from an OTR ledger.

Generates an ASS (libass) subtitle file from the per-episode ``*_ledger.json``
``lines[]`` timing (``start_s`` / ``dur_s`` / ``text`` / ``speaker_role`` /
``char_id``), cross-referencing ``cast[]`` for speaker display names.

Design (per Jeffrey's go-forward feedback 2026-05-30):
  * Default style ``sdh_standard``: Arial 36 ASS units, WHITE dialogue, ~65%-opaque
    black box, bottom-center, max 2 lines. Accessibility master.
  * Optional style ``otr_crt``: green-CRT themed, for A/B QA only -- NOT default.
  * Speaker label coloring ONLY: the ``NAME:`` prefix is colored per speaker;
    the dialogue text stays white. No rainbow captions.
  * There are NO sound-effect captions: a ledger line carrying an ``sfx``
    speaker_role is an invariant error (``_otr_ledger_freeze.py:97``); a line
    is music, announcer, or character. ``_SPEECH_ROLES`` captions the latter
    two.
  * PERFORMANCE DIRECTION IS SHOWN ON PURPOSE (operator ruling 2026-08-05).
    A caption burns the RAW ledger line, so a parenthetical like
    ``(forcefully winding the clock)`` appears on screen even though the voice
    never speaks it -- TTS independently strips it via ``clean_spoken_text``
    (``_otr_script_prep.py:21``). Caption and audio therefore diverge BY DESIGN;
    measured at 255 cues across 95 of 915 shipped episodes. The operator's call:
    "it's a nice easter egg as long as it's built and we know and it's
    documented." This is that documentation, and
    ``tests/test_otr_captions.py`` pins it so the divergence cannot be
    "corrected" by accident later.
    The same raw text is LOAD-BEARING on the visual side, which is the real
    reason the ledger keeps the line as written rather than stripping it
    upstream. It feeds (a) the still-image prompt
    (``otr_meta_brief_image_prompt.py:1313``) and (b) the HUD / full-script
    print (``video_engine.py:1311`` and ``:1962``). Stripping direction out of
    ``lines[].text`` would quietly degrade the stills, so it stays.
    NOT covered by this ruling: a SOURCE CITATION or URL leaking into line text
    is a writer defect, not an easter egg, and is tracked separately.
  * SDH line rules: <=2 lines, <=44 chars/line, target <=17 CPS (hard cap 20),
    min 1.0 s on screen, no overlap (later cue start clamps earlier cue end).

This module is import-safe (no side effects at import). It is NOT pure stdlib
and has not been since it started sharing title-card arithmetic: it imports
``_otr_title_card`` (numpy) and ``_otr_shared.env``. The
node burn step (P1+) calls :func:`build_ass_from_ledger`; the CLI builds an
``.ass`` next to a given ledger and prints the file plus a lint report for QA.

Audio is never touched -- the burn happens on the video stream only, downstream.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

# Shared hero-title-card arithmetic. RELATIVE with a bare-name fallback, never
# `from nodes...` -- an absolute package import resolves under pytest and RAISES
# on a live server (lesson L23).
try:
    from . import _otr_title_card as _OTRTC  # type: ignore
except ImportError:  # loaded with nodes/ on sys.path
    import _otr_title_card as _OTRTC  # type: ignore

# The ONE owner of the process environment under nodes/ (pinned by
# tests/test_env_single_owner.py -- a bare os.environ read here is a regression,
# not a shortcut).
try:
    from ._otr_shared import env as otr_env  # type: ignore
except ImportError:  # loaded with nodes/ on sys.path
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger("OTR")

# -- ASS coordinate space ---------------------------------------------------
# The header pins these, so every position and size in the file is expressed in
# them and libass scales the whole lot to whatever the video actually is. The
# title planner works in the PROCGEN frame's pixels, which need not match, so
# the emitter scales into this space rather than moving PlayRes -- moving it
# would silently rescale every SDH caption's font and margins too.
# -- monospace face --------------------------------------------------------
# Consolas is a WINDOWS font. It is not on macOS and not on most Linux boxes,
# and an ASS ``Style:`` line naming a face the renderer cannot find does not
# error -- libass asks fontconfig for a substitute and silently gets a
# PROPORTIONAL sans. So every Mac render of the CRT caption variant and of the
# hero title card has been quietly drawn in the wrong face, in the wrong
# metrics, with no warning anywhere. (Confirmed on an M4 2026-09-08.)
#
# The fix has to be a NAME chosen per platform, not a list: an ASS style line
# holds exactly one family. Windows keeps Consolas, so the CUDA machines render
# byte-identically to before this change.
#
#: Sentinel for a style's ``font`` slot: "whatever this platform calls its
#: monospace face". Resolved at EMIT time, not import time, so an operator can
#: change it on an already-booted server.
MONO = "<monospace>"

#: Faces that ship with the OS, so no download and no fontconfig guesswork.
#: Menlo has been in every macOS since 10.6; DejaVu Sans Mono is the near
#: universal Linux monospace and the one Pillow/matplotlib vendor.
_MONO_BY_PLATFORM = {"win32": "Consolas", "darwin": "Menlo"}
_MONO_FALLBACK = "DejaVu Sans Mono"


def mono_font() -> str:
    """The monospace family name to write into an ASS ``Style:`` line.

    ``OTR_CAPTION_MONO_FONT`` overrides it outright -- that is the escape hatch
    for a machine whose OS font is missing or whose operator wants a different
    teletype face, and it is also what makes this falsifiable: set it to a
    garbage name and the captions should visibly change face.
    """
    override = (otr_env.get("OTR_CAPTION_MONO_FONT") or "").strip()
    if override:
        return override
    return _MONO_BY_PLATFORM.get(sys.platform, _MONO_FALLBACK)


def _resolve_font(name: str) -> str:
    """Map the :data:`MONO` sentinel to a real family; pass anything else
    through untouched (``sdh_standard`` asks for Arial and means it)."""
    return mono_font() if name == MONO else name


PLAY_RES_X = 1920
PLAY_RES_Y = 1080

# -- SDH line rules ---------------------------------------------------------
MAX_CHARS_PER_LINE = 44
MAX_LINES_PER_CUE = 2
TARGET_CPS = 17.0
HARD_CPS_CAP = 20.0
MIN_CUE_DUR_S = 1.0
CAPTION_MARGIN_X = 40

_ANNOUNCER_COLOR_BBGGRR = "&H80C8FF&"  # soft amber (#FFC880) -- announcer distinct


def _reserved_announcer_label(ledger, fallback: str) -> str:
    """The announcer's on-screen name in the episode's language.

    English resolves to "ANNOUNCER", which is what this surface has always
    burned -- so an English episode's SDH is byte-identical.

    Degrades to the caller's value rather than failing: captions are a
    deliverable, and a missing label is never a reason to ship no subtitles.
    """
    meta = (ledger or {}).get("meta") if isinstance(ledger, dict) else None
    try:
        try:
            from . import _otr_episode_languages as _EPLANG  # type: ignore
        except ImportError:  # pragma: no cover - direct CLI execution
            import _otr_episode_languages as _EPLANG  # type: ignore
        return _EPLANG.spoken_text(meta, "reserved_announcer_name") or fallback
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "[OTR_Captions] episode-language announcer label unavailable (%s); "
            "burning %r", exc, fallback,
        )
        return fallback

# -- Style presets ----------------------------------------------------------
# ASS V4+ Style fields: Name, Fontname, Fontsize, PrimaryColour,
# SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline,
# StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow,
# Alignment, MarginL, MarginR, MarginV, Encoding.
# Colors here are &HAABBGGRR (alpha 00 = opaque, FF = transparent).
STYLES = {
    # Accessibility master. White text, ~55%-opaque black box (BorderStyle=3).
    "sdh_standard": {
        "font": "Arial",
        # 36 -> 42 (2026-08-22): an accessibility READABILITY bump, operator's
        # chosen value ("I'd like to get 42 px for captions"). It moves toward
        # his 1080p caption spec (which asks 48-60 px) without meeting it, which
        # was the explicit scope -- "we don't need to meet all requirements ...
        # I don't want to make it complex". SIZE ONLY: wrapping, timing,
        # placement, colour and the box are untouched.
        # Width is safe: PlayResX 1920 with MarginL/R 40 leaves 1840 px, and 44
        # chars of 42 px Arial is roughly 960 px.
        "size": 42,
        "primary": "&H00FFFFFF",   # opaque white
        "outline_col": "&H00000000",
        "back": "&H70000000",      # alpha 0x70 -> ~56% opaque black box (lighter)
        "bold": 0,
        "border_style": 3,         # opaque box (uses BackColour)
        "outline": 5,              # box padding -- MUST be >0 or libass draws no box
        "shadow": 0,
        "margin_v": 90,            # P2 QA: clears bottom overscan + procgen waveform HUD
        "announcer_color": _ANNOUNCER_COLOR_BBGGRR,
    },
    # Themed variant for QA comparison only. Green CRT, thin outline (no box).
    "otr_crt": {
        "font": MONO,
        "size": 50,
        "primary": "&H0066FF33",   # opaque OTR green (#33FF66 -> bbggrr 66FF33)
        "outline_col": "&H00000000",
        "back": "&H7F000000",      # ~50% box (mostly unused at border_style 1)
        "bold": 0,
        "border_style": 1,         # outline + shadow
        "outline": 2,
        "shadow": 0,
        "margin_v": 70,
        "announcer_color": "&H00BFFF&",
    },
}

# Roles that produce spoken dialogue captions.
_SPEECH_ROLES = {"announcer", "character"}


def ass_timecode(seconds: float) -> str:
    """Format seconds as ASS H:MM:SS.cs (centisecond precision)."""
    if seconds < 0:
        seconds = 0.0
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    """Escape characters special to ASS dialogue text."""
    return text.replace("\\", "⧵").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def wrap_words(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> list[str]:
    """Greedy word-wrap into physical lines of at most ``max_chars``."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
        # hard-break a single word longer than the line
        while len(cur) > max_chars:
            lines.append(cur[:max_chars])
            cur = cur[max_chars:]
    if cur:
        lines.append(cur)
    return lines or [""]


def _is_wide(ch: str) -> bool:
    """A character that may break the line on its own: CJK ideographs, kana,
    hangul and fullwidth forms (East Asian Width W or F)."""
    import unicodedata
    return unicodedata.east_asian_width(ch) in ("W", "F")


#: Characters a Chinese or Japanese line may not START with (kinsoku shori;
#: Chinese avoids the same marks): closing brackets and quotes, clause and
#: sentence punctuation, the prolonged-sound mark, iteration marks and small
#: kana. Live 2026-11-21, a Japanese Tempest episode: a caption's second line
#: opened with "。" -- the wrapper broke after any wide character.
_CJK_NO_LINE_START = frozenset(
    "、。，．・：；？！‼⁇⁈⁉）〕］｝〉》」』】〙〗〟’”｠»"
    "ゝゞヽヾーァィゥェォッャュョヮヵヶぁぃぅぇぉっゃゅょゎゕゖ々〻‐゠–〜～"
    # The ellipsis and the dash are East Asian Width "A", so a "……" or "——"
    # is one Latin-style run; gluing it keeps it off the start of a line.
    "…‥—"
    ",.!?:;)]}%")
#: Characters a Chinese or Japanese line may not END with: opening brackets
#: and quotes, which belong with the words they open.
_CJK_NO_LINE_END = frozenset("（〔［｛〈《「『【〘〖〝‘“｟«([{")


def cjk_break_units(compact: str) -> list[str]:
    """The pieces a Chinese or Japanese string may be broken between: single
    wide characters, whole Latin runs and spaces (" "), with the kinsoku marks
    glued to their neighbour. Shared with the credits wrap."""
    tokens: list[str] = []
    word = ""
    for ch in compact:
        # Whitespace first: the ideographic space U+3000 is East Asian Wide AND
        # whitespace, and as a "wide" token it was stripped late, leaving a
        # blank line in the output.
        if ch.isspace():
            if word:
                tokens.append(word)
                word = ""
            tokens.append(" ")
        elif _is_wide(ch):
            if word:
                tokens.append(word)
                word = ""
            tokens.append(ch)
        else:
            word += ch
    if word:
        tokens.append(word)
    # Kinsoku: glue each token that may not open a line onto the token before
    # it, and the token after an opening bracket onto the bracket. A space is
    # a legal break and is never glued across.
    units: list[str] = []
    for tok in tokens:
        if (tok != " " and units and units[-1] != " "
                and (tok[0] in _CJK_NO_LINE_START
                     or units[-1][-1] in _CJK_NO_LINE_END)):
            units[-1] += tok
        else:
            units.append(tok)
    return units


def wrap_cjk_chars(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> list[str]:
    """Wrap CJK by character count, but keep any Latin or digit run whole.

    A line may break after ANY wide character (Chinese and Japanese have no
    spaces), and at a space inside Latin text. A run of Latin letters or digits
    is one unbreakable word, so an English title, a quoted passage or a name
    inside a Mandarin or Japanese caption is never cut in half ("soul r /
    avished", seen on a live Mandarin episode, 2026-10-15). A run longer than
    the line is hard-broken.

    Breaks obey kinsoku: a mark in ``_CJK_NO_LINE_START`` stays on the line of
    the character before it, and an opening bracket in ``_CJK_NO_LINE_END``
    goes down with the character after it, so a line never opens with "。" or
    "」" and never ends on "「". Each line still fits ``max_chars``; a line
    simply breaks one character earlier when its last break was illegal."""
    compact = str(text or "").replace("\n", "")
    if not compact:
        return [""]
    width = max(1, int(max_chars))
    units = cjk_break_units(compact)
    lines: list[str] = []
    cur = ""
    for tok in units:
        if tok == " ":
            if cur:
                cur += " "
            continue
        while len(tok) > width:      # one Latin run longer than a whole line
            if cur.strip():
                lines.append(cur.rstrip())
                cur = ""
            lines.append(tok[:width])
            tok = tok[width:]
        if len(cur) + len(tok) <= width:
            cur += tok
        else:
            lines.append(cur.rstrip())
            cur = tok
    if cur.strip():
        lines.append(cur.rstrip())
    return lines or [""]


def _grapheme_clusters(text: str) -> list[str]:
    """Stdlib grapheme-ish clusters: combining marks + Devanagari virama."""
    import unicodedata
    virama = "\u094d"
    clusters: list[str] = []
    buf = ""
    for ch in text:
        if not buf:
            buf = ch
            continue
        # Category M, not combining(): most Devanagari vowel signs have a
        # combining class of 0 and must stay with their consonant.
        if unicodedata.category(ch).startswith("M") or ch in "\u200c\u200d":
            buf += ch
            continue
        if buf.endswith(virama) or buf.endswith("\u200d"):
            buf += ch
            continue
        clusters.append(buf)
        buf = ch
    if buf:
        clusters.append(buf)
    return clusters


def wrap_unicode_grapheme(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> list[str]:
    """Wrap Hindi / Devanagari at spaces, measured in grapheme clusters.

    Devanagari is a spaced script: lines break BETWEEN words, as the Latin
    policy does, and a word is measured in grapheme clusters, so a conjunct
    (a consonant plus virama plus consonant) is never split into two broken
    glyphs. Only a word longer than a whole line is broken, and then on a
    cluster boundary. It used to break on cluster boundaries everywhere, which
    cut ordinary words in half ("सिस्ट / म नहीं है", live Hindi episode,
    2026-10-15)."""
    words = str(text or "").replace("\n", " ").split()
    if not words:
        return [""]
    width = max(1, int(max_chars))
    lines: list[str] = []
    cur = ""
    cur_n = 0
    for word in words:
        clusters = _grapheme_clusters(word)
        while len(clusters) > width:     # one word longer than a whole line
            if cur_n:
                lines.append(cur)
                cur, cur_n = "", 0
            lines.append("".join(clusters[:width]))
            clusters = clusters[width:]
        n = len(clusters)
        piece = "".join(clusters)
        if not cur_n:
            cur, cur_n = piece, n
        elif cur_n + 1 + n <= width:
            cur += " " + piece
            cur_n += 1 + n
        else:
            lines.append(cur)
            cur, cur_n = piece, n
    if cur_n:
        lines.append(cur)
    return lines or [""]


def wrap_text(text: str, max_chars: int = MAX_CHARS_PER_LINE,
              wrap_policy: str = "word_split") -> list[str]:
    """Dispatch the row's wrap_policy. Latin keeps wrap_words."""
    policy = str(wrap_policy or "word_split").strip() or "word_split"
    if policy == "cjk_chars":
        return wrap_cjk_chars(text, max_chars)
    if policy == "unicode_grapheme":
        return wrap_unicode_grapheme(text, max_chars)
    return wrap_words(text, max_chars)


def _ends_stranded(lines: list[str], max_chars: int, max_lines: int,
                   wrap_policy: str) -> bool:
    """True when the last cue is one short line, a word or two left over from
    the cue before it."""
    if max_lines < 2 or len(lines) <= max_lines or len(lines) % max_lines != 1:
        return False
    last = lines[-1]
    if wrap_policy != "cjk_chars" and len(last.split()) == 1:
        return True
    return len(_grapheme_clusters(last)) <= max_chars // 3


def _rebalance(text: str, lines: list[str], max_chars: int,
               wrap_policy: str) -> list[str]:
    """The same number of lines at the narrowest width that gives it, so the
    leftover words are shared out. A width that would cut a word is not used."""
    if wrap_policy == "cjk_chars":
        # A Latin run (an address, a name) must still fit on one line.
        longest = max((len(unit) for unit in cjk_break_units(text)), default=0)
    else:
        longest = max((len(_grapheme_clusters(word)) for word in text.split()),
                      default=0)
    for width in range(max(longest, max_chars // 2), max_chars):
        narrower = wrap_text(text, width, wrap_policy)
        if len(narrower) == len(lines):
            return narrower
    return lines


def chunk_into_cues(text: str, max_chars: int = MAX_CHARS_PER_LINE,
                    max_lines: int = MAX_LINES_PER_CUE,
                    wrap_policy: str = "word_split") -> list[str]:
    """Wrap text and group physical lines into cues of <= ``max_lines`` lines.

    Returns a list of cue strings; multi-line cues join physical lines with the
    literal ASS line break ``\\N``.
    """
    phys = wrap_text(text, max_chars, wrap_policy)
    if _ends_stranded(phys, max_chars, max_lines, wrap_policy):
        phys = _rebalance(text, phys, max_chars, wrap_policy)
    cues: list[str] = []
    for i in range(0, len(phys), max_lines):
        cues.append("\\N".join(phys[i:i + max_lines]))
    return cues or [""]


def distribute_time(n: int, start: float, end: float,
                    min_dur: float = MIN_CUE_DUR_S) -> list[tuple[float, float]]:
    """Split [start, end] into ``n`` consecutive (s, e) spans.

    Even split; if the window is too short to give each cue ``min_dur`` the
    spans simply share the available time (a CPS lint warning is raised by the
    caller). Spans never overlap and never exceed ``end``.
    """
    if n <= 0:
        return []
    total = max(0.0, end - start)
    span = total / n
    out: list[tuple[float, float]] = []
    t = start
    for i in range(n):
        s = t
        e = end if i == n - 1 else min(end, t + span)
        out.append((s, e))
        t = e
    return out


# -- Hero title style -------------------------------------------------------
# A SECOND style line, deliberately additive: the SDH bytes above are unchanged.
#
# This is the whole point of moving the title out of the procgen layer. There
# the composite is `screen` + `green_only`, a LIGHTEN-ONLY blend where
# screen(A, 0) = A, so a black outline is the blend's identity and draws
# nothing -- measured 1.13:1 over a lit monitor (Bible 07.32). Here, downstream
# of that blend, BorderStyle=1 with a real Outline width is an actual dark edge
# against actual pixels.
#
# Alignment 7 (top-left) because the planner hands over PIL top-left origins,
# and every event carries an explicit \pos, so libass collision handling can
# never shift the hero off its planned mark.
TITLE_STYLE_NAME = "TITLE"
# 3 -> 6, and a real shadow, after the FIRST live leg (2026-08-13). Operator, on
# the published artifact: "a bit hard to see from a distance but much improved".
# The measurement said the same thing and says why. On that episode the glyph
# EDGE cleared 13.66:1 against its outline -- the gate passed -- while the glyph
# FILL was only 1.21:1 against the lit gold radio panel behind it, barely up
# from the 1.01:1 the pre-fix control measured. So the outline was carrying the
# whole result: legible close up, and at a distance the 3px border falls below
# what the eye resolves and the phosphor fill sinks back into a bright scene.
#
# Widening the border and adding a dropped shadow buys weight that survives
# downscaling, WITHOUT going to BorderStyle=3 -- an opaque box would be the
# strongest answer and is what the SDH captions use, but it would replace the
# CRT phosphor look with a caption slab, and the Matrix decode is explicitly
# kept. Re-measure `core vs scene` on the next leg: that is the number that has
# to move, not `core vs outline`, which was already passing.
TITLE_OUTLINE_W = 6
TITLE_SHADOW = 2
#: macOS's own Chinese faces, in the order ``_os_script_font_paths`` walks
#: them, with the family name libass must be given for each.
_MAC_CJK_FAMILIES = (
    ("/System/Library/Fonts/PingFang.ttc", "PingFang SC"),
    ("/System/Library/Fonts/STHeiti Light.ttc", "Heiti SC"),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", "Hiragino Sans GB"),
)


def _cjk_family_for_this_os() -> str:
    """The system Chinese family, named only when the pack's own Noto Sans SC
    is missing from the install (:func:`_script_family`).

    Windows: Microsoft YaHei, as always. macOS: the family of the first Mac
    face ``_os_script_font_paths`` finds, so the title is measured and burned
    in the same face. Naming Microsoft YaHei on a Mac only worked while
    fontconfig substituted a Mac face for it; the self-contained ffmpeg
    imageio-ffmpeg bundles, which a Mac now burns captions with, does no such
    substitution and drew every Chinese glyph as a box (M6, 2026-11-20; the
    same build draws "Heiti SC", "Hiragino Sans GB" and the pack's "Noto Sans
    SC").
    """
    if sys.platform == "darwin":
        for path, family in _MAC_CJK_FAMILIES:
            if os.path.isfile(path):
                return family
    return "Microsoft YaHei"


def _script_family(policy: str) -> str:
    """The family a Devanagari or CJK caption and title style names: the face
    the pack ships, on EVERY operating system, handed to libass by file.

    THE PERMANENT FIX FOR NON-LATIN BOXES (2026-11-20). Naming a system face
    left the glyphs to two things outside the pack: which fonts the machine
    has, and whether its ffmpeg's fontconfig substitutes one face for
    another. Both failed in one night -- Windows' "Microsoft YaHei" drew
    boxes on a Mac once captions burned with the bundled ffmpeg, and a
    static-ffmpeg Linux pod was set up the same way. A face passed by file
    (``otr_caption_burn._shipped_fonts_option``) needs neither, so every
    machine draws the same glyphs. The title is measured, and the credits
    drawn, with the same file (``otr_credits_roll._credits_script_font_paths``
    tries it first). A system face is named only when the shipped file is
    missing from a broken install.
    """
    try:
        from . import _otr_script_fonts as _SF
    except ImportError:  # pragma: no cover -- flat load
        import _otr_script_fonts as _SF  # type: ignore
    if _SF.bundled_path(policy):
        return _SF.bundled_family(policy)
    if policy == "devanagari":
        return "Nirmala UI"
    return _cjk_family_for_this_os()


def _shipped_family_if_no_os_face(policy: str) -> "str | None":
    """The family of the face the pack ships for ``policy`` when this machine
    has no face of its own for the script (a bare Linux image), else None --
    Windows and macOS keep naming their own face, byte-identical. The burn
    hands libass the shipped file (``otr_caption_burn``)."""
    try:
        from . import _otr_script_fonts as _SF
        from .otr_credits_roll import _os_script_font_paths
    except ImportError:  # pragma: no cover -- flat load
        import _otr_script_fonts as _SF  # type: ignore
        from otr_credits_roll import _os_script_font_paths  # type: ignore
    if _SF.bundled_family(policy) is None:
        return None
    if policy in _SF.LATIN:
        if _SF.os_latin_face(policy):
            return None
    else:
        fd = os.path.join(otr_env.get("WINDIR", r"C:\Windows"), "Fonts")
        if _SF.os_face(policy, _os_script_font_paths(fd, policy)):
            return None
    if _SF.bundled_path(policy) is None:
        return None
    log.info("[captions] no %s face on this machine; using the pack's %s",
             policy, _SF.bundled_family(policy))
    return _SF.bundled_family(policy)


def _title_style_line(font_name: str | None = None) -> str:
    """The hero title card's ASS style row. A FUNCTION rather than a module
    constant, because the face is resolved per platform (and per
    ``OTR_CAPTION_MONO_FONT``) and a constant would freeze whatever the
    server booted with.

    Hindi / CJK pass the row's script face so a native title does not tofu
    on Consolas. English keeps ``mono_font()`` -- today's card.
    """
    face = str(font_name or "").strip() or mono_font()
    return (
        f"Style: {TITLE_STYLE_NAME},{face},48,&H0041FF00,&H000000FF,"
        f"&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,{TITLE_OUTLINE_W},"
        f"{TITLE_SHADOW},7,0,0,0,1"
    )


def _ass_header(style: dict, margin_v: int, title_font: str | None = None) -> str:
    s = style
    style_line = (
        "Style: SDH,{font},{size},{primary},&H000000FF,{outline_col},{back},"
        "{bold},0,0,0,100,100,0,0,{bs},{outline},{shadow},2,{mx},{mx},{mv},1"
    ).format(
        font=_resolve_font(s["font"]), size=s["size"], primary=s["primary"],
        outline_col=s["outline_col"], back=s["back"], bold=s["bold"],
        bs=s["border_style"], outline=s["outline"], shadow=s["shadow"],
        mx=CAPTION_MARGIN_X, mv=margin_v,
    )
    style_line = style_line + "\n" + _title_style_line(title_font)
    return (
        "[Script Info]\n"
        "; OTR SDH open captions -- generated by ComfyUI-OldTimeRadio "
        "(nodes/_otr_captions.py)\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {PLAY_RES_X}\n"
        f"PlayResY: {PLAY_RES_Y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"{style_line}\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text\n"
    )


class TitlePlanError(ValueError):
    """A supplied hero-title plan could not be turned into ASS events.

    Its own exception type because the CALLER must be able to tell it apart from
    every other caption failure. Captions are best-effort and may pass through;
    a title that was asked for and cannot be drawn is a REFUSAL, because the
    alternative is publishing an episode with no title and a clean log.
    """


def title_events_from_plan(plan) -> list[str]:
    """Per-frame ASS Dialogue events for the hero title card.

    ONE event per visible line per frame, each bounded to ``[fi/fps,
    (fi+1)/fps)`` with fixed position, size, colour and text. That is not a
    workaround for missing tag interpolation -- it is the only shape that
    reproduces the frame-SEEDED scramble, the 1-2 frame POP and the framewise
    dock resize deterministically. Consecutive events share a boundary exactly
    (this frame's end is next frame's start, same rounding), so there is no
    1-centisecond gap to flicker through.

    Raises ``TitlePlanError`` on anything it cannot render faithfully.
    """
    if not isinstance(plan, dict):
        raise TitlePlanError(f"title plan is {type(plan).__name__}, expected a mapping")
    version = plan.get("version")
    if version != _OTRTC.PLAN_VERSION:
        raise TitlePlanError(
            f"title plan version {version!r} != supported {_OTRTC.PLAN_VERSION}; "
            f"refusing to guess at its shape"
        )
    fps = float(plan.get("fps") or 0)
    if fps <= 0:
        raise TitlePlanError(f"title plan fps is {plan.get('fps')!r}")
    res = plan.get("play_res") or []
    if len(res) != 2 or not all(float(v) > 0 for v in res):
        raise TitlePlanError(f"title plan play_res is {res!r}")

    # The plan's coordinates are in the PROCGEN frame's space; the ASS header
    # pins PlayResX/Y to 1920x1080 for the captions. Scale the title into that
    # space rather than moving PlayRes, which would silently rescale every SDH
    # caption's font size and margins along with it.
    sx = PLAY_RES_X / float(res[0])
    sy = PLAY_RES_Y / float(res[1])
    # Font size has ONE number, so it scales vertically; positions scale per
    # axis. When the procgen frame's aspect differs from the ASS coordinate
    # space those disagree, and the glyph ends up a different width than the
    # centring math assumed -- 832x480 into 1920x1080 is a real 2.5% skew, and
    # 832x480 is a shipped choice on this node. \fscx restores the horizontal
    # extent exactly; at matching aspects the ratio is 1.0 and this is a no-op.
    fscx = 100.0 * sx / sy

    events: list[str] = []
    for frame in plan.get("frames") or []:
        fi = int(frame.get("f"))
        start = ass_timecode(fi / fps)
        end = ass_timecode((fi + 1) / fps)
        for item in frame.get("items") or []:
            kind = item.get("kind")
            colour = str(item.get("colour") or "")
            x = int(round(float(item["x"]) * sx))
            y = int(round(float(item["y"]) * sy))
            if kind == "text":
                size = max(1, int(round(float(item["size"]) * sy)))
                # Escape BEFORE the override tags go on, never after: an
                # unescaped brace in a title would otherwise open an override
                # block and swallow the rest of the line.
                text = _ass_escape(str(item.get("text") or ""))
                if not text:
                    continue
                scale = "" if abs(fscx - 100.0) < 0.05 else f"\\fscx{fscx:.3f}"
                tags = f"{{\\pos({x},{y})\\fs{size}{scale}\\c{colour}}}"
                events.append(
                    f"Dialogue: 1,{start},{end},{TITLE_STYLE_NAME},,0,0,0,,{tags}{text}"
                )
            elif kind == "rect":
                w = max(1, int(round(float(item["w"]) * sx)))
                h = max(1, int(round(float(item["h"]) * sy)))
                # A filled block via an ASS drawing command. \bord0 so the
                # cursor does not inherit the TITLE style's outline.
                tags = (f"{{\\pos({x},{y})\\c{colour}\\bord0\\shad0\\p1}}")
                shape = f"m 0 0 l {w} 0 l {w} {h} l 0 {h}"
                events.append(
                    f"Dialogue: 1,{start},{end},{TITLE_STYLE_NAME},,0,0,0,,"
                    f"{tags}{shape}{{\\p0}}"
                )
            else:
                raise TitlePlanError(f"unknown title plan item kind {kind!r}")
    if not events:
        raise TitlePlanError(
            "title plan produced no events -- a plan was supplied, so an empty "
            "result is a defect, not an episode without a title card"
        )
    return events


def build_ass_from_ledger(ledger_path, style: str = "sdh_standard",
                          margin_v: Optional[int] = None,
                          out_path=None,
                          title_plan=None, *,
                          speech_captions: bool = True) -> tuple[Optional[str], str]:
    """Build an .ass caption file from a ledger. Returns (out_path, report).

    On any failure returns (None, reason). Best-effort: never raises -- EXCEPT
    for ``TitlePlanError``, which propagates on purpose. Captions may be absent
    from a deliverable; a hero title that was planned and then silently dropped
    may not, and the caller cannot fail closed on a failure it never sees.

    With ``title_plan`` supplied this may produce a TITLE-ONLY .ass: an episode
    whose ledger will not load, or that has no speech lines at all, still gets
    its title card.

    ``speech_captions=False`` builds NO speech events -- the node's
    ``burn_captions`` OFF while a title still burns (plan item 15, 2026-10-14;
    it used to burn the dialogue anyway). The ledger is still loaded: its
    language picks the title font (Devanagari, CJK).
    """
    title_events = title_events_from_plan(title_plan) if title_plan else []

    ledger = None
    ledger_err = ""
    try:
        lp = Path(ledger_path)
        ledger = json.loads(lp.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        ledger_err = (f"could not load ledger {ledger_path}: "
                      f"{type(exc).__name__}: {exc}")
        if not title_events:
            return (None, ledger_err)
        lp = Path(str(ledger_path) or "episode")

    st = STYLES.get(style)
    if st is None:
        # Reachable: this (None, reason) becomes a ValueError in
        # burn_captions_on_video. With a PLANNED title that ValueError
        # REFUSES (an unclassified failure) rather than becoming a clean-master
        # passthrough that drops the title with no error; only a probe-confirmed
        # host capability gap passes through.
        return (None, f"unknown style {style!r}; choices: {sorted(STYLES)}")
    st = dict(st)
    wrap_policy = "word_split"
    title_font = None
    if isinstance(ledger, dict):
        try:
            from . import _otr_episode_languages as _EPLANG
            cap = _EPLANG.row_from_meta(ledger.get("meta") or {}).captions
            wrap_policy = str(cap.get("wrap_policy") or "word_split")
            font_policy = str(cap.get("font_policy") or "")
            if font_policy in ("devanagari", "cjk"):
                st["font"] = title_font = _script_family(font_policy)
            shipped = _shipped_family_if_no_os_face(font_policy)
            if shipped:
                st["font"] = title_font = shipped
        except Exception:
            wrap_policy = "word_split"
            title_font = None
    if st["font"] == "Arial":
        # A FONT-LESS BOX (Comfy Cloud, 2026-10-31) has no Arial and nothing
        # for fontconfig to substitute, and libass then draws NO caption at
        # all. The pack's DejaVu Sans stands in only there; the monospace
        # styles already name DejaVu Sans Mono off Windows and macOS, which
        # the burn hands libass the same way (``_shipped_fonts_option``).
        try:
            st["font"] = _shipped_family_if_no_os_face("latin_sans") or "Arial"
        except Exception as exc:  # noqa: BLE001 -- a face lookup never costs the captions
            log.warning("[captions] Latin face lookup failed (%s); naming Arial", exc)
    mv = int(margin_v) if margin_v is not None else int(st["margin_v"])

    try:
        from . import _otr_ledger_consumers as _OTRLC  # type: ignore
        from . import _otr_cast_display_names as _OTRCDN  # type: ignore
    except ImportError:  # pragma: no cover - direct CLI execution
        import _otr_ledger_consumers as _OTRLC  # type: ignore
        import _otr_cast_display_names as _OTRCDN  # type: ignore
    events: list[str] = []
    lint: list[str] = []
    prev_char = None

    # The shared iterator owns the canonical mute contract. Filtering skipped
    # rows BEFORE sorting/clamping prevents a muted row from both leaking into
    # the ASS and shortening the preceding spoken cue.
    dlines = (list(_OTRLC.iter_lines(ledger, roles=_SPEECH_ROLES))
              if ledger is not None and speech_captions else [])
    dlines.sort(key=lambda ln: float(ln.get("start_s") or 0.0))

    for li, ln in enumerate(dlines):
        role = str(ln.get("speaker_role") or "")
        cid = str(ln.get("char_id") or "")
        start = float(ln.get("start_s") or 0.0)
        dur = float(ln.get("dur_s") or 0.0)
        end = start + max(0.0, dur)
        # Clamp end to the next speech line's start (no overlap).
        if li + 1 < len(dlines):
            nxt = float(dlines[li + 1].get("start_s") or end)
            if nxt < end:
                end = nxt
        # RAW line text, deliberately -- see the performance-direction note in
        # the module docstring. The caption is NOT the spoken surface here, and
        # that divergence is intended, reviewed and operator-approved.
        text = _ass_escape(str(ln.get("text") or ""))
        if not text:
            continue

        is_turn_start = cid != prev_char
        prev_char = cid
        # Resolve role-tag aliases (notably line char_id="announcer" against a
        # canonical ANNOUNCER cast row whose id is c01) through the shared cast
        # authority. Preserve the legacy display_name fallback on the resolved
        # row rather than rebuilding another raw-id map here.
        cast_row = _OTRLC.cast_lookup(ledger, cid)
        # The name in the episode's own script when one was accepted
        # (`_otr_cast_display_names`), else the identity name, else the legacy
        # display_name fallback. English rows never carry the native field.
        nm = _OTRCDN.display_name(cast_row)
        # THE RESERVED ANNOUNCER'S DISPLAY NAME (the multilingual one-switch,
        # 2026-09-18). Character names are whatever the writer produced -- a
        # Spanish episode gets Spanish names from the writer, and Python never
        # touches them. The ANNOUNCER is the exception: nobody named him, Python
        # did, and "ANNOUNCER:" burned into a Spanish episode's SDH is the one
        # English word a native viewer cannot miss.
        #
        # THE STRUCTURAL KEY IS NOT RENAMED, DELIBERATELY. `name ==
        # "ANNOUNCER"` is an identity check in roughly forty places -- cast
        # partition, speaker resolution, markup parsing, the voice-coverage
        # audit -- so it stays the id and this stays a DISPLAY substitution at
        # the one surface that paints it.
        if nm.upper() == "ANNOUNCER":
            nm = _reserved_announcer_label(ledger, nm)
        # A brace or backslash in a name is an ASS override, not a letter.
        nm = _ass_escape(nm)

        # Prepend speaker label to the text of the FIRST cue of a turn so
        # wrapping accounts for its width; color is injected after wrapping.
        body = text
        label = f"{nm}: " if (is_turn_start and nm) else ""
        cues = chunk_into_cues(label + body, wrap_policy=wrap_policy)
        spans = distribute_time(len(cues), start, end)

        # CPS lint on the whole line.
        visible = len(text)
        line_dur = max(0.001, end - start)
        cps = visible / line_dur
        if cps > HARD_CPS_CAP:
            lint.append(f"line[{li}] {nm or role}: {cps:.1f} CPS > hard cap {HARD_CPS_CAP} "
                        f"({visible} chars in {line_dur:.2f}s)")
        elif cps > TARGET_CPS:
            lint.append(f"line[{li}] {nm or role}: {cps:.1f} CPS > target {TARGET_CPS}")

        for ci, (cue, (s, e)) in enumerate(zip(cues, spans)):
            if (e - s) < MIN_CUE_DUR_S:
                lint.append(f"line[{li}] cue[{ci}] {nm or role}: on-screen {e - s:.2f}s < {MIN_CUE_DUR_S}s")
            disp = cue
            # Speaker label = BOLD WHITE (color-blind-safe primary cue). The
            # name shares the SINGLE caption box -- no separate box/border or
            # color around it (those drew the ugly highlighted block behind the
            # name). Distinguished by weight only; \r resets to the box style.
            if ci == 0 and label:
                lbl = label.strip()  # "NAME:"
                disp = disp.replace(
                    lbl, f"{{\\b1}}{lbl}{{\\r}}", 1)
            events.append(
                f"Dialogue: 0,{ass_timecode(s)},{ass_timecode(e)},SDH,,0,0,0,,{disp}"
            )

    # Title events are considered BEFORE bailing: an episode with no speech
    # lines would otherwise produce no .ass at all -- which, with the title
    # living ONLY in ASS, is an episode with no title. Title-only output is
    # valid ASS and is the correct answer here.
    if not events and not title_events:
        return (None, "no speech lines found in ledger (nothing to caption)")

    # Title events LAST so the hero draws over the captions on the rare frame
    # where a card and a caption overlap; layer 1 vs layer 0 already says so,
    # and the ordering makes it true independently of libass layer handling.
    ass_text = _ass_header(st, mv, title_font) + "\n".join(events + title_events) + "\n"

    if out_path is None:
        eid = str((ledger or {}).get("episode_id")
                  or lp.stem.replace("_ledger", ""))
        out_path = lp.with_name(f"{eid}_captions.ass")
    out_path = Path(out_path)
    try:
        out_path.write_text(ass_text, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return (None, f"could not write {out_path}: {type(exc).__name__}: {exc}")

    report = [
        (f"captions: {len(events)} events from {len(dlines)} speech lines "
         if speech_captions else "captions OFF: title only ")
        + f"-> {out_path.name} (style={style}, margin_v={mv})",
    ]
    if lint:
        report.append(f"  LINT ({len(lint)}):")
        report.extend("    - " + w for w in lint)
    else:
        report.append("  LINT: clean (all cues within CPS + duration rules)")
    return (str(out_path), "\n".join(report))

