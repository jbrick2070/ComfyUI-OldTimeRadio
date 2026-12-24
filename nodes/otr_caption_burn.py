"""OTR_CaptionBurn -- SDH open-caption burn for the NEW render path (CW-4 migration).

The dedicated home for the SDH caption burn. Sits BETWEEN
``OTR_SilentComposite`` and the terminal ``OTR_MasterAudioMux``:

    SignalLostVideo -> SilentComposite -> [OTR_CaptionBurn] -> MasterAudioMux

It burns the SDH ``.ass`` (built by the surviving ``nodes/_otr_captions.py``
``build_ass_from_ledger``) onto the SILENT video stream only -- it NEVER touches
audio (audio is added LAST by MasterAudioMux with ``-c:a copy``), so the
byte-identical audio spine is untouched. Default-OFF ("clean master" is the
default); enable via the ``burn_captions`` widget (set by the capability
profiles; there is no env-only enable path).
When OFF (or on any caption-build failure) it PASSES THE INPUT THROUGH
unchanged -- CAPTIONS never block the deliverable.

**THE HERO TITLE IS THE EXCEPTION, and it is deliberate (2026-08-12).** This
node also burns the episode's title card, because the procgen layer it used to
be drawn in composites lighten-only and cannot carry an outline (Bible 07.32).
So when ``title_card_plan_json`` is supplied this node is NO LONGER a
best-effort passthrough: it burns REGARDLESS of ``burn_captions``, and any
failure RAISES instead of passing through. ``burn_captions`` still decides
whether DIALOGUE is drawn: OFF burns the title alone (2026-10-14). That is the whole point -- there are
five no-error exits here, and once the title exists only in this .ass, each one
would publish an untitled episode with a clean log. With no plan supplied every
historical passthrough above is unchanged.

The burn re-encodes the video to the SAME canonical shape SilentComposite
produced (yuv420p / CFR / bt709 identity), so the downstream mux duration assert
still holds. Cold-import clean: ffmpeg/_otr_captions/_otr_paths are touched only
inside the burn path. NO ``-shortest``. UTF-8, no BOM, SFW.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
try:
    from ._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

try:
    from ._otr_error_text import redact_paths as _redact_paths
except ImportError:  # pragma: no cover -- flat (sys.path) load
    from _otr_error_text import redact_paths as _redact_paths  # type: ignore
try:
    from ._otr_shared.scope_draw import cfr_flags
except ImportError:  # non-package contexts (tests / CLI)
    from _otr_shared.scope_draw import cfr_flags  # type: ignore

log = logging.getLogger("OTR")

_CAPTION_STYLE_CHOICES = ["sdh_standard", "otr_crt"]
_DEFAULT_CAPTION_STYLE = "sdh_standard"


class CaptionCapabilityGapError(ValueError):
    """This BOX cannot burn captions -- proven by probe, not inferred.

    A ValueError SUBCLASS on purpose: every existing handler catches it exactly
    as before, so raising this changes no behaviour today. What it adds is a
    machine-readable answer to the one question the caller could not previously
    ask -- is this failure about the MACHINE, or about the episode?

    THE THREE CLASSES, and why telling them apart is the whole job:
      * CAPABILITY GAP (this class) -- no ffmpeg, or an ffmpeg built without
        libass / libx264. Nothing is wrong with the episode; the same render on
        another box succeeds. A container is the realistic case: the 5080's
        ffmpeg is a winget build with `--enable-libass`, and PBUG-20260909-04
        records the Mac publishing eight episodes with burned hero titles, so
        the "it's the Mac" story was a forecast rather than a finding.
      * MISCONFIGURATION -- an unknown caption style, a malformed title plan.
        Degrading these would ship untitled episodes forever in silence, which
        is strictly worse than refusing, so they must keep refusing.
      * PIPELINE DEFECT -- a missing input video, an unreadable ledger. The
        episode is broken; refusing is correct.

    NOTHING RESTS ON THIS DISTINCTION YET, deliberately. `OTRCaptionBurn.burn`
    still refuses a planned title on any ValueError. The classification ships
    first so a later policy can be built on something proven instead of on a
    guess about what an ffmpeg exit code meant.
    """


def _ffmpeg_bin(ffmpeg: str) -> str:
    """The ffmpeg this box should run, or ``""`` when it has none.

    HONOURS ``OTR_FFMPEG`` BEFORE PATH (2026-08-28), as the shared
    ``_otr_shared/ffprobe.py`` resolver does for ``OTR_FFPROBE``: a caller that
    trusts PATH alone is the hole that resolver exists to close. It applies to
    `otr_caption_burn`, `otr_master_audio_mux` and `otr_silent_composite` -- the
    caption burn, the terminal audio mux and the silent-video normalize, i.e.
    the LAST three stages of an episode.

    So on a box where ffmpeg is reachable only through ``OTR_FFMPEG`` -- the
    AMD/Mac/alternate-box case the variant workflows exist for -- every earlier
    stage would succeed (the video engines all honour the variable) and the
    episode would die at the end, having spent the whole render.

    A NODE WIDGET DOES NOT WIN -- it does not even arrive (2026-09-04).
    Each execute method discards its `ffmpeg` widget before anything calls this,
    so what reaches here is either nothing or a value a TRUSTED caller already
    resolved. `OTR_FFMPEG` is the operator's channel and PATH the last resort.
    Left as it was, the next reader would re-wire the widget to match this
    paragraph and quietly reopen the hole.

    ONE OWNER ANSWERS (``_otr_shared.ffmpeg.resolve_ffmpeg``, 2026-09-04),
    and the widget's own default literal ``"ffmpeg"`` is not a choice: with
    ffmpeg on PATH that literal would win here and the pin would never be read.

    THE CAPTION-CAPABLE PICK (2026-11-20). In this module the binary only ever
    runs the libass ``ass`` burn, so it asks ``resolve_caption_ffmpeg``: the
    same answer as ``resolve_ffmpeg`` whenever that build can burn captions,
    and the build imageio-ffmpeg bundles when it cannot. Homebrew's ffmpeg has
    no libass, and a Mac finds it first, so Mac episodes published uncaptioned.
    """
    try:
        from ._otr_shared.ffmpeg import resolve_caption_ffmpeg
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_shared.ffmpeg import resolve_caption_ffmpeg  # type: ignore
    return resolve_caption_ffmpeg(ffmpeg) or ""


#: Characters that are SYNTAX inside an ffmpeg filtergraph, so a filename
#: carrying one changes what the graph means rather than what it reads:
#: `,` ends a filter, `;` ends a chain, `[` `]` delimit pad labels, `:` and `=`
#: separate a filter's options, `'` and `\` are the escaping mechanism itself.
#: A SPACE is deliberately NOT here -- it is legal in a filename and harmless.
_FILTERGRAPH_SYNTAX = set(",;:=[]'\\")


def _reject_filtergraph_syntax(name: str) -> str:
    """``name`` unchanged, or ``ValueError`` if it would alter the graph.

    The pack's own episode stems cannot trip this -- every one goes through
    ``production_ledger._slugify``, which maps ``[^a-z0-9]+`` to ``_`` -- so
    this can never fire on a normal render. It exists because the stem is
    reachable from a workflow-supplied path, and `ass={name}` is interpolated
    into an UNQUOTED filtergraph.
    """
    bad = sorted(set(name) & _FILTERGRAPH_SYNTAX)
    if bad:
        raise ValueError(
            "caption filename %r contains ffmpeg filtergraph syntax (%s); "
            "refusing to build the graph. Rename the output so its stem is "
            "plain text." % (name, " ".join(repr(c) for c in bad)))
    return name


# The path-length RULE lives in `_otr_shared/pathbudget.py` and this node only
# calls it: spelling it twice is exactly how the caption node drifted from the
# credits node.
try:
    from ._otr_shared.pathbudget import compact_artifact, compact_scratch
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_shared.pathbudget import compact_artifact, compact_scratch  # type: ignore


def _ass_sidecar_path(out_path: str) -> str:
    """Where the generated ``.ass`` goes. Ordinary name unless it cannot fit.

    PBUG-20260907-01. The sidecar was unconditionally
    ``splitext(abspath(out_path))[0] + ".ass"``, which repeats the episode id a
    SECOND time inside a directory already named after it. On a ComfyUI Desktop
    install the tree above `output/` is 76 characters before the episode folder
    is even reached, so a 65-character episode id produced a 264-unit path and
    Python raised ``FileNotFoundError: [Errno 2]`` -- the errno for a missing
    parent, which is why the message names a directory that plainly exists.
    Measured on the 4060: the 254-unit `_silent_procgen_blended.mp4` beside it
    wrote fine and the 264-unit `.ass` did not. The whole 40-minute render then
    failed at the final stage.

    THE COMPACTION IS SAFE HERE AND WOULD NOT BE ON THE OUTPUT MP4. This file
    is consumed once, immediately, by the ffmpeg call below, and
    :func:`_ass_filter_arg` passes ffmpeg the BASENAME with cwd set to this
    folder -- so the name carries no contract with ffmpeg, with the ledger, or
    with any downstream node. The captioned mp4 is different: `otr_credits_roll`
    identifies its input by matching the stem against the episode id, so
    renaming THAT would silently drop the credits stage into its legacy branch.
    Compact the scratch file, never the episode identity -- the same rule
    `_credits_artifact_paths` already states.

    Non-Windows and already-short paths keep the ordinary name, so nothing that
    currently works changes name.
    """
    ordinary = os.path.splitext(os.path.abspath(out_path))[0]
    return compact_scratch(os.path.dirname(ordinary),
                           os.path.basename(ordinary), ".ass")




def _captioned_name(in_dir: str, stem: str) -> str:
    """``<stem>_captioned.mp4`` in ``in_dir``, compacted only if it cannot fit.

    PBUG-20260907-01, second half. The episode id already names the FOLDER, and
    the composite chain then repeats it in the filename and appends a stage
    suffix per hop: ``<id>_silent`` -> ``<id>_silent_procgen_blended`` ->
    ``<id>_silent_procgen_blended_captioned.mp4``. On a ComfyUI Desktop install
    that reached 264 UTF-16 units against Windows' 260-unit MAX_PATH. ffmpeg
    would still WRITE it, but `otr_master_audio_mux` opens with
    ``os.path.isfile(silent_video_path)`` and Python cannot stat a path that
    long, so the next stage would report the freshly written master as missing.

    WHAT IS DROPPED, AND WHY IT IS SAFE. Only the STAGE suffixes go -- never the
    episode id, which this repo's own `_credits_artifact_paths` docstring
    forbids shortening. `<id>_captioned.mp4` is 241 units on the box that
    failed, and it is a name the credits node ALREADY understands: it strips
    ``_captioned``, ``_procgen_blended`` and ``_silent`` from the stem and then
    requires what remains to equal the episode id. `<id>_captioned` reduces to
    `<id>` and matches, so the credits stage keeps its ordinary path instead of
    silently dropping into the legacy long-name branch that would fail anyway.
    The stage suffixes carry no information the folder does not already have.

    If even the compacted form will not fit, the ordinary name is returned so
    the failure is loud and in the same place as before, rather than quietly
    renamed into something still broken.
    """
    return compact_artifact(in_dir, stem, "_captioned", ".mp4")


#: Folder beside the .ass that holds copies of the pack's shipped faces, named
#: plainly so it reaches the filtergraph as a bare relative path.
SHIPPED_FONTS_DIRNAME = "otr_fonts"


def _shipped_fonts_option(ass_path: str) -> str:
    """``:fontsdir=otr_fonts`` when the .ass names a face the pack ships, after
    copying those files beside it; ``""`` otherwise (every Windows and macOS
    burn, byte-identical). A copy beside the subtitle file keeps the drive
    letter and backslashes of an absolute path out of the filtergraph, the same
    reason the .ass itself goes by basename (``_ass_filter_arg``)."""
    try:
        from . import _otr_script_fonts as _SF
        from ._otr_paths import confine_to_output_tree
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        import _otr_script_fonts as _SF  # type: ignore
        from _otr_paths import confine_to_output_tree  # type: ignore
    # EVERY PATH THIS TOUCHES IS PROVEN INSIDE THE OUTPUT TREE FIRST (registry
    # policy review, 2026-10-22): the .ass sits beside a workflow-named output,
    # so a junction at `otr_fonts` or a symlink at a `.part` name would
    # otherwise carry the copy, the rename and libass's fontsdir off the tree.
    # Each is checked resolved, immediately before its own operation.
    ass = confine_to_output_tree(ass_path, "caption .ass")
    with open(ass, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    policies = _SF.families_in(text)
    if not policies:
        return ""
    target = Path(confine_to_output_tree(
        str(Path(ass).parent / SHIPPED_FONTS_DIRNAME), "caption fonts folder"))
    target.mkdir(exist_ok=True)
    target = Path(confine_to_output_tree(str(target), "caption fonts folder"))
    for policy in policies:
        source = _SF.bundled_path(policy)
        if not source:
            continue
        final = Path(confine_to_output_tree(
            str(target / Path(source).name), "caption font"))
        if final.is_file() and final.stat().st_size == Path(source).stat().st_size:
            continue
        # Copy to a temporary name and rename, so an interrupted copy never
        # leaves a truncated face that a later burn would trust.
        partial = Path(confine_to_output_tree(
            str(final.with_name(final.name + ".part")), "caption font"))
        shutil.copyfile(source, partial)
        os.replace(partial, final)
    return f":fontsdir={SHIPPED_FONTS_DIRNAME}"


def _ass_filter_arg(ass_path: str) -> tuple[str, str]:
    """(basename, cwd) for the ffmpeg ``ass=`` filter -- reference the subtitle
    file by BASENAME with ffmpeg's cwd set to its folder, so a Windows
    drive-letter colon never reaches the filtergraph parser."""
    p = Path(ass_path)
    return (_reject_filtergraph_syntax(p.name), str(p.parent))


def _build_ass(ledger_path: str, style: str, margin_v: Optional[int],
               title_plan=None, ass_out: Optional[str] = None, *,
               speech_captions: bool = True):
    """Build the SDH .ass via the surviving _otr_captions builder (lazy import).
    Returns (ass_path|None, report).

    Best-effort for CAPTIONS -- never raises for them. A ``TitlePlanError``
    propagates, deliberately: a hero title that was planned and then cannot be
    drawn must reach the caller as a failure, not as a reason string that gets
    logged and passed through.
    """
    try:
        try:
            from ._otr_captions import build_ass_from_ledger, TitlePlanError  # type: ignore
        except ImportError:  # loaded with nodes/ on sys.path
            from _otr_captions import build_ass_from_ledger, TitlePlanError  # type: ignore
    except Exception as exc:  # noqa: BLE001
        if title_plan:
            raise RuntimeError(
                f"OTR_CaptionBurn: caption builder unavailable and a hero title "
                f"card was planned: {type(exc).__name__}: {exc}"
            ) from exc
        return (None, f"caption builder unavailable: {type(exc).__name__}: {exc}")
    try:
        return build_ass_from_ledger(ledger_path, style=style, margin_v=margin_v,
                                     title_plan=title_plan, out_path=ass_out,
                                     speech_captions=speech_captions)
    except TitlePlanError:
        raise
    except Exception as exc:  # noqa: BLE001
        if title_plan:
            raise RuntimeError(
                f"OTR_CaptionBurn: .ass build failed while a hero title card was "
                f"planned: {type(exc).__name__}: {exc}"
            ) from exc
        return (None, f"build_ass_from_ledger raised: {type(exc).__name__}: {exc}")


def _parse_title_plan(raw: str):
    """Parse the wire title plan. Returns ``(plan|None, report)``.

    An EMPTY string means "this graph does not send a title plan" -- the honest
    default, and the node keeps its historical best-effort caption behaviour.
    Anything else is a promise that a title exists, so a malformed or empty-of-
    frames plan RAISES rather than degrading to None: silently reading a broken
    plan as "no title wanted" is precisely the failure this whole change exists
    to remove.
    """
    import json

    text = (raw or "").strip()
    if not text:
        return (None, "no title plan supplied")
    try:
        plan = json.loads(text)
    except ValueError as exc:
        raise RuntimeError(
            f"OTR_CaptionBurn: title_card_plan_json is not valid JSON "
            f"({exc}); refusing to render a title-less master"
        ) from exc
    if not isinstance(plan, dict):
        raise RuntimeError(
            f"OTR_CaptionBurn: title_card_plan_json parsed as "
            f"{type(plan).__name__}, expected an object"
        )
    frames = plan.get("frames") or []
    if not frames:
        raise RuntimeError(
            "OTR_CaptionBurn: title_card_plan_json carries no frames. An "
            "episode with no title card sends an EMPTY string, not an empty plan."
        )
    return (plan, f"title plan v{plan.get('version')}: {len(frames)} planned "
                  f"frames across {len(plan.get('cards') or [])} card(s)")


def _resolve_ledger_path(video_path: str) -> Optional[str]:
    """Resolve this episode's TIMED ledger (start_s/dur_s) from disk by the video
    stem -- otr_audio_dir(stem)/<stem>_ledger.json, falling back to the in-flight
    ledger singleton (mirrors the legacy _resolve_captions_ass). Lazy imports."""
    stem = Path(video_path).stem
    # strip our pipeline suffixes so the stem matches the episode id.
    # "_procgen_blended" is the suffix an earlier chain gave the video this
    # node receives; episodes rendered by it still carry it, so it is stripped.
    for suf in ("_procgen_blended", "_silent", "_captioned", "_final", "_blend"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    try:
        try:
            from ._otr_paths import otr_audio_dir  # type: ignore
        except ImportError:
            from _otr_paths import otr_audio_dir  # type: ignore
        cand = Path(otr_audio_dir(stem)) / f"{stem}_ledger.json"
        if cand.is_file():
            return str(cand)
    except Exception:  # noqa: BLE001
        pass
    # Layout-relative fallback: the video lives INSIDE the per-episode folder
    # (otr/episodes/<slug>/...), so its sibling audio/ dir carries the ledger no
    # matter which output root the server pinned.
    try:
        sib = Path(video_path).resolve().parent / "audio"
        cands = sorted(sib.glob("*_ledger.json")) if sib.is_dir() else []
        if cands:
            return str(cands[0])
    except Exception:  # noqa: BLE001
        pass
    try:
        try:
            from . import _otr_ledger as _OTRL  # type: ignore
        except ImportError:
            import _otr_ledger as _OTRL  # type: ignore
        alt = _OTRL.in_flight_ledger_path()
        if alt and Path(alt).is_file():
            return str(alt)
    except Exception:  # noqa: BLE001
        pass
    return None


def burn_captions_on_video(video_path: str, ledger_path: str, out_path: str, *,
                           style: str = _DEFAULT_CAPTION_STYLE, fps: int = 25,
                           ffmpeg: str = "ffmpeg", margin_v: Optional[int] = None,
                           title_plan=None, speech_captions: bool = True):
    """Burn the SDH .ass onto the SILENT ``video_path`` -> ``out_path``.

    Pure function (node + tests). Builds the .ass from ``ledger_path`` then burns
    it with the libass ``ass`` filter, re-encoding video to canonical yuv420p /
    CFR / bt709 and keeping the clip SILENT (``-an``; audio is added downstream
    by MasterAudioMux). Returns ``(out_path, report)``; raises ``ValueError`` only
    on a hard ffmpeg/input error (the CALLER decides passthrough on failure)."""
    fb = _ffmpeg_bin(ffmpeg)
    if not fb:
        # A HOST WITH NO FFMPEG IS A CAPABILITY GAP, not a broken episode. Still
        # a ValueError by inheritance, so every caller behaves as it did.
        raise CaptionCapabilityGapError(
            f"OTR_CaptionBurn: ffmpeg not found ({ffmpeg!r})")
    # ASK BEFORE SPENDING, and only believe a positive answer. `caption_support_gap`
    # returns None both when captions will work AND when the probe could not run --
    # an unrunnable probe is not evidence of a missing feature, which is exactly the
    # guess that must not be made here. So this can only ever ADD a refusal that
    # would have happened seconds later at the ffmpeg exit anyway; it cannot invent
    # one. What it buys is the reason, before the .ass is built and before the
    # spawn, in a form a caller can act on instead of a non-zero exit code.
    try:
        from ._otr_shared.ffmpeg import caption_support_gap
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_shared.ffmpeg import caption_support_gap  # type: ignore
    _gap = caption_support_gap(fb)
    if _gap:
        raise CaptionCapabilityGapError("OTR_CaptionBurn: " + _gap)
    if not os.path.isfile(video_path):
        raise ValueError(f"OTR_CaptionBurn: input video missing: {video_path!r}")
    # Say WHERE the .ass goes rather than letting the builder derive it from the
    # ledger path. A title-only burn legitimately has NO ledger (that is the
    # point of the fail-closed work), and the derivation then falls back to a
    # bare relative name -- which writes a stray "episode_captions.ass" into the
    # SERVER'S working directory instead of the episode folder. The destination
    # mp4 is already resolved and already lives beside the episode, so it is the
    # honest source for this. Found in QA.
    try:
        from ._otr_paths import confine_to_output_tree as _confine_sidecar
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confine_to_output_tree as _confine_sidecar  # type: ignore
    # THE SIDECAR IS CONFINED BEFORE IT IS WRITTEN (registry review,
    # 2026-10-30): `out` was proven inside the output tree, but the .ass
    # beside it is a different leaf, and a link planted there redirected the
    # write; the fonts check in `_shipped_fonts_option` ran only after the
    # ASS was already on disk.
    ass_out = _confine_sidecar(_ass_sidecar_path(out_path), "caption .ass")
    ass_path, report = _build_ass(ledger_path, style, margin_v,
                                  title_plan=title_plan, ass_out=ass_out,
                                  speech_captions=speech_captions)
    if not ass_path:
        raise ValueError(f"OTR_CaptionBurn: no captions ({report})")
    ass_name, ass_cwd = _ass_filter_arg(ass_path)
    fonts_opt = _shipped_fonts_option(ass_path)
    cmd = [
        fb, "-y", "-loglevel", "error",
        "-i", os.path.abspath(video_path),
        "-an",                                   # silent in, silent out (V-1)
        "-vf", f"ass={ass_name}{fonts_opt},fps={max(1, int(fps))}",
        *cfr_flags(fb),
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        os.path.abspath(out_path),
    ]
    assert "-shortest" not in cmd, "V-2: -shortest must not appear in the caption burn"
    p = otr_proc.run(cmd, cwd=ass_cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise ValueError(f"OTR_CaptionBurn: ffmpeg ass-burn failed :: {p.stderr.strip()[:300]}")
    what = (f"captions burned (style={style})" if speech_captions
            else "title burned, captions OFF (no dialogue drawn)")
    return out_path, f"{what} :: {report.splitlines()[0] if report else ''}"


class OTRCaptionBurn:
    """Registered as ``OTR_CaptionBurn``. SDH open-caption burn on the silent
    video (default-OFF passthrough; audio never touched).

    ALSO the hero title card's burn site, and there it is NOT a passthrough: a
    supplied ``title_card_plan_json`` makes this node burn regardless of
    ``burn_captions`` and REFUSE on any failure. See the module docstring.
    """

    DESCRIPTION = (
        "Burns open SDH subtitles and the episode title card directly onto the silent "
        "composited video stream. Operates strictly on video frames so audio remains "
        "lossless and synchronized downstream. Toggle caption burning on or off, "
        "select caption styling between standard SDH and retro CRT, or adjust vertical "
        "margins and frame rate."
    )

    CATEGORY = "OldTimeRadio/video"
    FUNCTION = "burn"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "report")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Silent video from OTR_SilentComposite. Captions burn here; audio is added later by MasterAudioMux.",
                }),
            },
            "optional": {
                "burn_captions": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Burn open captions into the video. On by default, "
                               "matching the shipped graph. Needs an ffmpeg with the "
                               "ass filter and libx264 -- without them the episode "
                               "still finishes, just without captions.",
                }),
                "caption_style": (_CAPTION_STYLE_CHOICES, {
                    "default": _DEFAULT_CAPTION_STYLE,
                    "tooltip": "Visual style of the burned SDH captions. The "
                               "OTR_CAPTION_STYLE env var may override the "
                               "STYLE only -- no env var can turn burning on; "
                               "only the burn_captions widget (or a supplied "
                               "title-card plan, which forces the hero-title "
                               "burn alone) does that.",
                }),
                "fps": ("INT", {
                    "default": 25, "min": 1, "max": 120,
                    "tooltip": "Frame rate used for caption timing math. Must "
                               "match the incoming silent video's real rate or "
                               "captions drift against speech.",
                }),
                "ledger_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional explicit timed-ledger path. Empty -> resolved from the video stem (otr_audio_dir / in-flight ledger).",
                }),
                "output_path": ("STRING", {
                    "default": "",
                    "tooltip": "Captioned mp4 path. Empty (the shipped "
                               "default) -> <stem>_captioned.mp4 beside the "
                               "input video. With burn OFF and no title plan "
                               "the input passes through untouched.",
                }),
                "gate_in": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Optional ordering signal (opaque STRING).",
                }),
                # APPENDED at the END of `optional` on purpose: widgets_values is
                # POSITIONAL, so inserting mid-list shifts every saved value in
                # every workflow (BUG-LOCAL-097). New optional widgets only ever
                # go last.
                "title_card_plan_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Hero title-card plan from OTR_SignalLostVideo. When present the title burns REGARDLESS of burn_captions and any failure REFUSES instead of passing through -- the title is the only copy left once the procgen draw is suppressed.",
                }),
            },
        }

    def _default_out(self, video_path: str) -> str:
        # Write the captioned mp4 BESIDE the input video. The 86-owner input is
        # the composite's own mp4 inside otr/episodes/<ep>/, so the
        # captioned twin lands in that same per-episode folder -- never the flat
        # episodes root (2026-07-04 widget-audit). Fall back to otr/episodes only
        # when the input path carries no resolvable directory.
        stem = os.path.splitext(os.path.basename(video_path or "episode"))[0]
        in_dir = os.path.dirname(os.path.abspath(video_path)) if video_path else ""
        if in_dir and os.path.isdir(in_dir):
            return _captioned_name(in_dir, stem)
        # The pack's ONE output-root owner answers (2026-09-04); this read
        # `folder_paths` itself.
        try:
            from ._otr_paths import otr_episodes_root
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            from _otr_paths import otr_episodes_root  # type: ignore
        out_dir = str(otr_episodes_root())
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, f"{stem}_captioned.mp4")

    def burn(self, video_path, burn_captions=True, caption_style=_DEFAULT_CAPTION_STYLE,
             fps=25, ledger_path="", output_path="", gate_in="",
             title_card_plan_json=""):
        # B1 (2026-09-04): an `ffmpeg` widget value is UNTRUSTED /prompt input,
        # not operator intent (a widget value could reach argv[0] over an
        # unauthenticated /prompt request). The node declares no such widget, so
        # ComfyUI never passes the field and the channel is closed rather than
        # sanitised; everything below sees "" for this name. OTR_FFMPEG is the
        # one way to pin a build.
        ffmpeg = ""
        # These paths came from the workflow, so they are untrusted input.
        # A UNC value makes this machine authenticate to the host it names
        # on the first stat -- BEFORE any spawn -- so the refusal belongs
        # here, where provenance is known, not at the spawn (2026-09-04).
        try:
            from ._otr_paths import (
                confine_to_output_tree, confine_to_read_roots, reject_remote_paths)
        except ImportError:  # pragma: no cover -- flat (sys.path) load
            from _otr_paths import (  # type: ignore
                confine_to_output_tree, confine_to_read_roots, reject_remote_paths)
        reject_remote_paths(video_path=video_path, ledger_path=ledger_path, output_path=output_path)
        # THE HERO TITLE IS NOT A CAPTION, and this node has FIVE no-error
        # passthrough exits. That was harmless while the title was baked into
        # procgen pixels; it is not once the title lives ONLY in this .ass,
        # because every one of them would ship an episode with NO TITLE and a
        # cheerful log line. So a planned title makes this node FAIL CLOSED:
        #   1. burn_captions OFF        -> still burns (below)
        #   2. no timed ledger          -> still burns, title-only .ass
        #   3. unknown caption style    -> raises
        #   4. no speech lines          -> still burns, title-only .ass
        #   5. any ValueError from the burn (ffmpeg missing, input missing,
        #      ledger unreadable, ffmpeg failure) -> re-raised
        title_plan, plan_report = _parse_title_plan(title_card_plan_json)
        title_required = title_plan is not None

        # Default-OFF clean master: pass the input through untouched. Enablement is
        # the burn_captions widget (set by capability profiles) ONLY -- the
        # env-only path was CUT (2026-07-04 widget-audit: captions are a clean
        # widget + profile on/off feature; node 86 is the single owner).
        if not bool(burn_captions) and not title_required:
            return (video_path, "OTR_CaptionBurn: captions OFF (clean master) -- passthrough")
        style = str(otr_env.get("OTR_CAPTION_STYLE", "") or caption_style).strip() or _DEFAULT_CAPTION_STYLE
        # THE READS ARE CONFINED (2026-10-18) -- here, after the clean-master
        # passthrough above, which reads nothing (the same placement as the
        # write check below), and before the first stat, glob or open: registry
        # review flagged "arbitrary-file-read" -- ffmpeg and the caption loader
        # opened whatever path the workflow named. The discovered ledger too:
        # the sibling glob follows the video's folder.
        video_path = confine_to_read_roots(video_path, "video_path")
        ledger_path = confine_to_read_roots(ledger_path, "ledger_path")
        led = ledger_path.strip() or _resolve_ledger_path(video_path) or ""
        led = confine_to_read_roots(led, "ledger_path")
        if not led and not title_required:
            log.warning("[OTR_CaptionBurn] no timed ledger found; passthrough (no captions)")
            return (video_path, "OTR_CaptionBurn: no timed ledger; passthrough")
        out = output_path.strip() or self._default_out(video_path)
        # THE DESTINATION MUST LAND IN THE OUTPUT TREE (2026-09-05), and the
        # check belongs HERE -- on the computed `out`, after the passthrough
        # exits above -- not on the raw widgets at the top of the method. A
        # passthrough writes nothing, and refusing a path this call will never
        # touch is a false alarm. Confining `out` covers BOTH ways a caller
        # steers the write: the explicit `output_path`, and the empty case,
        # where `_default_out` puts `<stem>_captioned.mp4` and its .ass sidecar
        # into `dirname(video_path)` -- so the INPUT decides the directory and
        # confining `output_path` alone would leave the sink open.
        confine_to_output_tree(out, "output_path" if output_path.strip() else "video_path")
        try:
            # A title keeps the burn running with captions OFF; the switch
            # still decides whether DIALOGUE is drawn (plan item 15).
            final, report = burn_captions_on_video(
                video_path, led, out, style=style, fps=int(fps), ffmpeg=ffmpeg,
                title_plan=title_plan, speech_captions=bool(burn_captions),
            )
        except CaptionCapabilityGapError as exc:
            # A PROBE-CONFIRMED capability gap (no ffmpeg, or an ffmpeg with no
            # libass / drawtext) is the HOST'S shape, not this episode's fault,
            # and it cannot be repaired by refusing. Under the bar ("only an OOM
            # should fail"; never reduce what reaches otr/obs) the clean master
            # passes through even when a title card was planned -- LOUD, named,
            # and receipted in the return string so the lane can phone it home.
            # The generic ValueError branch below keeps refusing a title-less
            # master on an UNCLASSIFIED burn failure, exactly as before.
            log.error(
                "[OTR_CaptionBurn] CAPABILITY GAP on this host -- %s; passthrough "
                "of the clean master%s. Fix the host (ffmpeg with libass), not "
                "the episode.",
                exc, " WITHOUT the planned title card" if title_required else "",
            )
            return (
                video_path,
                _redact_paths(
                    f"OTR_CaptionBurn: capability gap ({exc}); passthrough (clean "
                    f"master{', title card NOT burned' if title_required else ''})"),
            )
        except ValueError as exc:
            if title_required:
                # REFUSE. The alternative is a published episode with no title
                # and nothing in the log that looks like a failure.
                raise RuntimeError(
                    f"OTR_CaptionBurn: a hero title card was planned "
                    f"({plan_report}) and the burn failed: {exc}. Refusing to "
                    f"pass through a title-less master."
                ) from exc
            # Best-effort: captions never block the deliverable -- pass through.
            log.warning("[OTR_CaptionBurn] %s; passthrough", exc)
            return (video_path, _redact_paths(
                f"OTR_CaptionBurn: {exc}; passthrough (clean master)"))
        log.info("[OTR_CaptionBurn] %s -> %s", report, final)
        head = "OTR_CaptionBurn OK -> " + final
        if title_required:
            head += f"\n{plan_report}"
        return (final, _redact_paths(head + "\n" + report))


__all__ = ["OTRCaptionBurn", "burn_captions_on_video", "CaptionCapabilityGapError",
           "_resolve_ledger_path", "_ass_filter_arg"]
