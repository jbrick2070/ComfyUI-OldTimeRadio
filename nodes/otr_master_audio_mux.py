"""OTR_MasterAudioMux -- the TERMINAL audio mux (A-S3 / CW-4).

THE ONLY node that may add audio to a video (invariant V-1). It muxes the FROZEN
master episode audio onto the always-silent composite with ``-c:a copy`` -- the
audio stream passes through with ZERO re-encode, so the output's audio is
byte-identical to the master. ``ffmpeg -shortest`` is FORBIDDEN here (it would
truncate the episode to the shorter stream and silently drop an audio tail); the
silent composite is already built to the audio-derived frame budget, so a
duration assertion (within 1/fps) runs BEFORE the mux to catch any drift.

Foley lanes optionally detect competing speech before mixing. Their VAD, Whisper
and technical-slot models load lazily and release sequentially; no model is
reserved across stages.

Audio-identity is asserted by decoding both the muxed output's audio and the
master to canonical PCM and comparing SHA-256 -- container-agnostic proof that
the audio was copied, not re-encoded or trimmed. Cold-import clean (stdlib only).

IT IS ALSO THE PUBLICATION BOUNDARY. Every finished episode is copied to the
OBS folder the operator watches (operator ruling 2026-10-15, which reverses the
2026-08-15 build contract D5a that withheld the copy when the ledger's
publication-eligibility receipt said the source was not cleared). The receipt is
still read and still reported -- an episode whose source did not clear says so
in the log and in its report line -- but it is advisory: it never withholds the
copy and never fails a delivery.
"""
from __future__ import annotations

import functools
import collections
import hashlib
import json
import math
import os
import uuid
import re
import shutil
import time
from pathlib import Path

import logging

try:
    from ._otr_error_text import redact_paths as _redact_paths
except ImportError:  # pragma: no cover -- flat (sys.path) load
    from _otr_error_text import redact_paths as _redact_paths  # type: ignore
try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
try:
    from ._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

try:  # ComfyUI loads these node modules flat as well as packaged
    from ._otr_shared import ffprobe as _ffp
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_shared import ffprobe as _ffp  # type: ignore

try:
    from ._otr_shared.pathbudget import compact_artifact, long_path, path_fits
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_shared.pathbudget import (  # type: ignore
        compact_artifact, long_path, path_fits)

# The show prefix the published (watching) filename drops. Spelled once, in the
# ledger, whose `_published_obs_path` must accept the name written here; bound
# at import so a test that stubs the ledger module cannot silently change the
# name (PBUG-20260904-06).
try:
    from ._otr_ledger import SHOW_PREFIX as _SHOW_PREFIX
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_ledger import SHOW_PREFIX as _SHOW_PREFIX  # type: ignore

log = logging.getLogger("OTR")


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
    """
    try:
        from ._otr_shared.ffmpeg import resolve_ffmpeg
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_shared.ffmpeg import resolve_ffmpeg  # type: ignore
    return resolve_ffmpeg(ffmpeg) or ""


# THE PROBE POLICY IS THIS MODULE'S AND IT DOES NOT MOVE: an unmeasurable
# duration yields -1 and a receipt that says UNPROVEN out loud, never a lost
# episode. Since 2026-09-11 the probe goes through the boundary's `probe_json`,
# which reads the file through PyAV when no ffprobe binary resolves, so a cold
# install (ffmpeg from the imageio wheel, no ffprobe) still MEASURES and the
# gate is proven rather than skipped.


def _run(cmd):
    return otr_proc.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


#: ``_probe_float``'s answer when the probe READ the file and the selected
#: stream is not in it. Distinct from ``-1.0`` ("nothing could measure"), and
#: negative like it, so every ``< 0`` "unmeasured" branch still reads it as no
#: duration -- only a caller that asks for the stream by name refuses on it.
STREAM_MISSING = -2.0


def _probe_float(path: str, stream: str) -> float:
    """Duration (s) of the first ``stream`` (``v:0`` / ``a:0``), the container
    duration when the stream carries none, ``-1.0`` when nothing can measure,
    and :data:`STREAM_MISSING` when the file was read and has no such stream.

    A MISSING STREAM IS NOT A STREAM WITHOUT A DURATION. Both the ffprobe
    binary and the PyAV fallback answer an absent ``-select_streams`` with an
    explicit EMPTY ``streams`` list (measured 2026-10-14: ffprobe 9.0 and PyAV
    on a video-only and an audio-only file). Falling back to the container
    duration there let a video-only file pass the audio check with a plausible
    number (codex QA, Muse finishing review item 4). A present stream with no
    duration of its own still takes the container fallback, and a document
    with no ``streams`` key at all is treated as unmeasured, never missing."""
    try:
        doc = _ffp.probe_json(path, "stream=duration", select_streams=stream)
        streams = doc.get("streams")
        if isinstance(streams, list) and not streams:
            return STREAM_MISSING
        streams = streams or []
        value = (streams[0] if streams else {}).get("duration")
        if value not in (None, ""):
            return float(value)
        # container duration fallback
        doc = _ffp.probe_json(path, "format=duration")
        return float((doc.get("format") or {}).get("duration"))
    except (_ffp.FFprobeError, TypeError, ValueError):
        return -1.0


def _served_output_ref(path) -> "dict | None":
    """`{filename, subfolder, type: "output"}` for a file ComfyUI's /view can
    serve, or None. /view serves only files under the output directory, so a
    file outside it (a custom OTR_OBS_DIR elsewhere) is not offered."""
    try:
        import folder_paths  # ComfyUI's own; absent under bare pytest
        root = os.path.realpath(folder_paths.get_output_directory())
    except Exception:  # noqa: BLE001 -- no ComfyUI, nothing to serve from
        return None
    full = os.path.realpath(str(path or ""))
    if not path or not os.path.isfile(full):
        return None
    try:
        rel = os.path.relpath(full, root)
    except ValueError:  # another drive on Windows
        return None
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    subfolder, filename = os.path.split(rel)
    return {"filename": filename, "subfolder": subfolder.replace(os.sep, "/"),
            "type": "output"}


def _shown_location(path) -> str:
    """Where a file is, as the canvas names it: relative to ComfyUI's output
    folder when it lives there (``output/otr/obs/ep.mp4``), else its file name.

    NEVER THE ABSOLUTE PATH. The ``ui`` text is stored in the prompt's history
    and sent on the websocket, which need no login, and an absolute path names
    the install folder and the account. "output/..." still answers the
    question the preview exists for -- where is my episode -- because ComfyUI's
    output folder is the one place every user already knows.
    """
    text = str(path or "")
    if not text:
        return ""
    try:
        import folder_paths  # ComfyUI's own; absent under bare pytest
        root = os.path.realpath(folder_paths.get_output_directory())
        rel = os.path.relpath(os.path.realpath(text), root)
        if (rel != os.pardir and not rel.startswith(os.pardir + os.sep)
                and not os.path.isabs(rel)):
            return "output/" + rel.replace(os.sep, "/")
    except Exception:  # noqa: BLE001 -- no ComfyUI, or another drive: name only
        pass
    return os.path.basename(text.rstrip("\\/")) or "episode"


def _canvas_preview(final_path: str, obs_copy) -> dict:
    """A poster frame and the location, for the ComfyUI canvas. Never raises.

    Written 2026-09-13 after the first outside user reported a green run with an
    empty canvas and went looking through the filesystem to find out whether it
    had worked. The graph mints no preview anywhere, so this node -- the last one
    to run -- is the only place that can answer "did it work, and where is it".

    Returns a `ui` dict for ComfyUI. Degrades in steps and never blocks the
    episode: no ComfyUI temp dir or no ffmpeg still yields the path as text; a
    frame that will not extract yields the path as text; only a truly broken
    call yields {}.
    """
    # Name the unpublished case instead of showing a bare path: a poster frame
    # beside an archival path reads as a normal publish, which is the exact
    # confusion this preview exists to remove. (The mux publishes every
    # finished episode since 2026-10-15, so this is a defensive branch.)
    where = (_shown_location(obs_copy) if obs_copy
             else ("not published -- archived at "
                   + _shown_location(final_path)) if final_path else "")
    ui: dict = {}
    try:
        if where:
            ui["text"] = [where]
        if not final_path or not os.path.isfile(final_path):
            return ui
        # THE EPISODE ITSELF, playable in ComfyUI's app view (plan 0e). The
        # app pane draws every list of {filename, subfolder, type} a node
        # returns and plays a .mp4 by its suffix, so the published copy (or,
        # when it was withheld, the archive) is offered under its own key;
        # the canvas keeps its poster frame below.
        playable = _served_output_ref(obs_copy or final_path)
        if playable:
            ui["video"] = [playable]
            # THE SAME FILE UNDER THE KEY THE API READS (2026-09-30). The
            # Comfy API v2 (comfy-api-proxy 0.1.6, the bridge the Comfy SDK
            # talks to) turns a history entry into a downloadable output only
            # for the keys "images", "gifs" and "audio"; "video" is invisible
            # to it, so an SDK caller's job.get_outputs("85") saw the poster
            # frame and not the episode. "gifs" is also what the frontend
            # plays. This is the only node that reports a video file: the
            # published copy survives the asset cleanup (PBUG-20261031-01).
            ui["gifs"] = [dict(playable)]
        try:
            import folder_paths  # ComfyUI's own; absent under bare pytest
            temp_dir = folder_paths.get_temp_directory()
        except Exception:  # noqa: BLE001 -- no ComfyUI, no canvas to draw on
            return ui
        try:
            from ._otr_shared.ffmpeg import resolve_ffmpeg
        except ImportError:  # pragma: no cover -- flat test import
            from _otr_shared.ffmpeg import resolve_ffmpeg  # type: ignore
        ffmpeg = resolve_ffmpeg()
        if not ffmpeg:
            return ui
        # A frame ~30% in: past the title card, still inside the shortest
        # one-act show. An UNMEASURABLE duration (-1.0) or a very short clip
        # falls back to frame 0, which always exists. The earlier fallback of
        # 2 s seeked past EOF on a sub-2-second file and yielded nothing.
        duration = _probe_float(final_path, "v:0")
        seek = (duration * 0.3) if duration > 1.0 else 0.0
        os.makedirs(temp_dir, exist_ok=True)
        # UNIQUE per run. A deterministic name served the previous render's
        # frame from the browser cache, because the /view URL was identical;
        # core PreviewImage appends a random suffix for the same reason.
        name = "otr_preview_%s_%s.png" % (_episode_stem(final_path)[:64],
                                          uuid.uuid4().hex[:8])
        out = os.path.join(temp_dir, name)
        # TIMEOUT AND -nostdin ARE NOT OPTIONAL. This runs on the ComfyUI server
        # thread: an ffmpeg that waits on stdin or deadlocks on a bad container
        # hangs the whole queue, and no try/except catches a process that never
        # returns. The bound is what makes "fail-soft" true rather than hopeful.
        # The scale does the yuv420p -> RGB conversion too, so it carries
        # accurate_rnd + full_chroma_int: with the default flags the poster came
        # back ~1.3 luma darker than the episode (2026-09-28, the same defect
        # wrapper_bridge.ffmpeg_terminal_frame_cmd fixed). bicubic is named
        # because a flags= value replaces the default resize algorithm.
        done = otr_proc.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
             "-ss", "%.3f" % max(0.0, seek), "-i", final_path,
             "-an", "-frames:v", "1", "-vf",
             "scale=640:-2:flags=bicubic+accurate_rnd+full_chroma_int", out],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=20)
        if getattr(done, "returncode", 1) == 0 and os.path.isfile(out):
            ui["images"] = [{"filename": name, "subfolder": "", "type": "temp"}]
    except Exception as exc:  # noqa: BLE001 -- TimeoutExpired included: a
        # thumbnail never fails a render and never blocks the next queue item.
        log.info("[OTR_MasterAudioMux] canvas preview skipped: %s", exc)
    return ui


def audio_pcm_sha(path: str, ffmpeg: str = "ffmpeg") -> str:
    """SHA-256 of decoded s16le mono @24k -- codec/container-agnostic audio
    identity (same method the A-S2 mux probe used). '' on failure.

    Resolves its binary through :func:`_ffmpeg_bin` -- explicit argument, then
    ``OTR_FFMPEG``, then PATH -- so the fail-closed identity proof honours the
    same resolution order the encode did (calling ``shutil.which`` directly
    would, on an env-only install -- ffmpeg reachable ONLY via ``OTR_FFMPEG`` --
    let the mux encode fine and then return '', failing a FINISHED episode at
    the last boundary).
    """
    fp = _ffmpeg_bin(ffmpeg)
    if not fp:
        return ""
    raw = otr_proc.run(
        [fp, "-v", "error", "-i", path, "-map", "0:a", "-f", "s16le",
         "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", "-"],
        capture_output=True)
    if raw.returncode != 0 or not raw.stdout:
        return ""
    return hashlib.sha256(raw.stdout).hexdigest()


#: The legacy credits-tail ceiling when no roll declares its own duration.
_MAX_CREDITS_TAIL_S_DEFAULT = 45.0


def duration_receipt_line(v_dur: float, a_dur: float, max_tail_s: float,
                          tail_src: str, tol: float) -> str:
    """The ``duration_check`` receipt line. Numbers in, one line out.

    Pure ON PURPOSE, so the decision can be CALLED: reaching the real branch
    (PBUG-20260830-01) needs ffprobe, two rendered media files and a full mux,
    and a source-shape assertion on the AST "proves the code is written
    correctly, not that it runs correctly" -- it cannot catch a behavioural
    regression that preserves the shape, and goes red on a refactor that
    preserves the behaviour. Both are the wrong failure mode for a receipt.
    Three verdicts, and they are three different claims that must never collapse
    into each other:

    ``UNPROVEN``
        ``_probe_float`` returns ``-1.0`` when nothing on the box can measure (no
        ffprobe and no PyAV, since 2026-09-11) or the duration
        is unparsable. The budget comparison is then meaningless, so the gate is
        SKIPPED -- and a skipped gate must not report as a passed one. Reported
        rather than made fatal because this is the final sanity ceiling, not the
        primary correctness guard (the CreditsRoll and composite frame budgets
        are), and refusing here would lose a finished episode on a box that
        merely lacks ffprobe.
    ``OVER_BUDGET``
        The video runs past the audio by more than the credits tail allows. This
        no longer raises -- the operator ruled on 2026-08-30 that a length
        disagreement must never discard a finished episode -- which is exactly
        why the receipt has to say so. With the raise gone this line is the ONLY
        compact signal a reader gets, and an always-OK receipt made every
        overshoot invisible in the summary this node exists to emit. The overage
        rides the line at full precision so a reader never has to go find the
        warning to get the number.
    ``OK``
        The fall-through, reachable only when the probe worked AND the budget
        held.

    The budget arithmetic mirrors the warning above it deliberately: both ask
    ``v_dur > a_dur + max_tail_s + tol``, so the receipt and the log can never
    disagree about whether this episode was over.
    """
    head = (f"duration_check v={v_dur:.3f}s a={a_dur:.3f}s "
            f"tail_budget={max_tail_s:.1f}s ({tail_src})")

    if v_dur < 0 or a_dur < 0:
        return head + " UNPROVEN (duration probe failed -- gate SKIPPED, not passed)"

    if v_dur > a_dur + max_tail_s + tol:
        over_by = (v_dur - a_dur) - max_tail_s - tol
        return head + f" OVER_BUDGET by {over_by:.4f}s (published anyway)"

    return head + " OK"


def _credits_tail_ceiling() -> float:
    """The ``OTR_MAX_CREDITS_TAIL_S`` ceiling -- NAMED and ignored when
    malformed, never fatal.

    This knob is read at the LAST node of the graph, after the whole episode has
    rendered. A bare ``float(otr_env.get(...))`` would let a single typo in a
    server's launch environment (``45s``, ``forty-five``) kill a finished
    episode at the finish line with an uncaught ValueError -- hours of render
    lost to a value that only widens a sanity ceiling.

    That is the ``PBUG-20260723-02`` shape this build has now closed three times
    over: a knob exported at launch cannot bind work submitted to an
    already-booted server, so a malformed one must be IGNORED, never FATAL. The
    house posture is `otr_silent_composite._unsharp_amount`; this adds the
    WARNING that one omits, because a ceiling silently reverting to the default
    is a ceiling the operator thinks they moved. (It is not the mux's only env
    read -- `_ffmpeg_bin` consults `OTR_FFMPEG` in the same call.)"""
    raw = otr_env.get("OTR_MAX_CREDITS_TAIL_S")
    if raw in (None, ""):
        return _MAX_CREDITS_TAIL_S_DEFAULT
    try:
        return float(raw)
    except (TypeError, ValueError):
        log.warning(
            "[OTR_MasterAudioMux] OTR_MAX_CREDITS_TAIL_S=%r is not a number; "
            "IGNORING it and using the %.1fs default. A malformed knob must "
            "not lose a finished episode at the mux (PBUG-20260723-02).",
            raw, _MAX_CREDITS_TAIL_S_DEFAULT)
        return _MAX_CREDITS_TAIL_S_DEFAULT


def _poll_interrupt():
    """Honour ComfyUI Cancel (BUG-073). No-op outside ComfyUI.

    ONLY THE IMPORT IS GUARDED. Comfy's own ``InterruptProcessingException``
    propagates exactly as Comfy raised it -- never translated, never caught.
    On the current runtime it derives from ``BaseException``; older ComfyUI
    builds derived it from ``Exception``, and the old shape (call inside the
    same ``try`` as the import, then ``except Exception: return``) silently
    swallowed a Cancel on those (Muse finishing review item 3)."""
    try:
        import comfy.model_management as mm  # type: ignore
    except Exception:  # noqa: BLE001 -- not running under ComfyUI
        return
    check = getattr(mm, "throw_exception_if_processing_interrupted", None)
    if callable(check):
        check()


# --------------------------------------------------------------------------- #
# Candidate-then-replace: a final file is only ever replaced by ACCEPTED bytes
# --------------------------------------------------------------------------- #
#: The OBS candidates' folder, INSIDE the OBS folder so acceptance is one
#: same-filesystem rename, and a SUBFOLDER so a candidate never appears in the
#: top-level MP4 listing the operator watches.
OBS_STAGING_DIRNAME = ".otr_staging"

#: A candidate's name, longest form first: no ``_final`` marker and no episode
#: words, so nothing that finds finals by name can mistake it for one. The
#: shorter forms exist for a DEEP folder: an operator's short ``output_path``
#: name (``ep_final.mp4``) can fit the Windows path budget where the long
#: candidate would not (codex QA on 733c2386), and refusing there would fail a
#: render that used to write. Each form still carries enough randomness that
#: the exclusive create, not luck, is what settles a collision.
_CANDIDATE_FORMS = (("otr_cand_", 12), ("oc_", 10), ("c", 8))


def _reserve_candidate(final_path: str, folder: "str | None" = None) -> str:
    """An exclusively reserved, invocation-unique path to write ``final_path``'s
    replacement to, in ``folder`` (default: beside the final).

    The final's own extension is kept, so ffmpeg chooses the same container
    and the PCM capability gate (keyed to the REQUESTED output) still means
    what it says. Reserved with ``O_CREAT | O_EXCL`` and closed again at once:
    Windows will not let ffmpeg open a file this process still holds, and the
    exclusive create is what makes two concurrent invocations unable to share
    one. The longest name form that fits the Windows path budget is used.
    Raises ``OSError`` -- before anything is written, and before the folder
    is created -- when no form fits.

    The folder is (re)created INSIDE the loop: a peer that has just emptied
    and removed a shared staging folder between our mkdir and our create is a
    retry, not a failure (sonnet QA on 2c901787)."""
    ext = os.path.splitext(str(final_path))[1]
    folder = folder or os.path.dirname(os.path.abspath(str(final_path)))
    form = next((f for f in _CANDIDATE_FORMS if path_fits(os.path.join(
        folder, "%s%s%s" % (f[0], "0" * f[1], ext)))), None)
    if form is None:
        raise OSError(
            "no candidate name fits the Windows path budget in %s; nothing "
            "was written" % folder)
    prefix, width = form
    last = None
    for _ in range(8):
        candidate = os.path.join(
            folder, "%s%s%s" % (prefix, uuid.uuid4().hex[:width], ext))
        try:
            # ONE guarded step: under a peer's concurrent rmdir, makedirs
            # itself can raise FileExistsError / PermissionError mid-race, and
            # the exclusive create can raise FileNotFoundError / PermissionError
            # (sonnet QA on 39508e1a, 4-thread stress on real files).
            os.makedirs(folder, exist_ok=True)
            fd = os.open(long_path(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, FileNotFoundError, PermissionError) as exc:
            last = exc
            continue
        os.close(fd)
        return candidate
    raise OSError("could not reserve a unique candidate in %s (%s)"
                  % (folder, last)) from last


def _candidate_folder(final_path: str) -> "str | None":
    """Where ``final_path``'s candidate goes: the OBS staging subfolder when
    the final itself is inside the watch folder (an operator ``output_path``
    may name one), else beside the final (``None``). A rejected candidate must
    never appear in the listing he watches (codex QA on 733c2386)."""
    if _is_inside_obs_dir(final_path):
        return os.path.join(str(_obs_dir()), OBS_STAGING_DIRNAME)
    return None


def _drop_if_empty(candidate: str) -> None:
    """Remove THIS invocation's reservation only when nothing was written to
    it. A candidate with bytes is evidence of what failed and is kept under
    its unpublished name. Never raises."""
    try:
        if os.path.isfile(candidate) and os.path.getsize(candidate) == 0:
            os.remove(long_path(candidate))
    except OSError:
        pass


def _reject_candidate(candidate: str, gate: str, why: str, exc_type=OSError):
    """Log the rejected candidate and its gate, keep its bytes, raise."""
    _drop_if_empty(candidate)
    kept = os.path.isfile(candidate)
    log.error("[OTR_MasterAudioMux] %s REJECTED its candidate (%s); %s",
              gate, str(why)[:300],
              ("kept for inspection at %s" % candidate) if kept
              else "nothing was written")
    raise exc_type("%s: %s (candidate %s)" % (
        gate, str(why)[:300], candidate if kept else "empty, removed"))


#: A file this process just wrote is often held for a moment by an antivirus
#: scan, the search indexer or a sync client, and a rename then fails with a
#: sharing violation. A short bounded retry rides that out; a final genuinely
#: held open (a player) still fails, after about a second (sonnet QA on
#: 733c2386 -- the old direct write had no such last-step exposure).
_REPLACE_ATTEMPTS = 6
_REPLACE_WAIT_S = 0.25

#: The Windows errors a momentary hold produces: ACCESS_DENIED (a delete-
#: pending or scanning handle, or a destination a player has open),
#: SHARING_VIOLATION, LOCK_VIOLATION. Anything else -- and every POSIX error,
#: where a rename does not hit sharing modes -- is not transient and fails at
#: once (sonnet QA on b4a1f00f).
_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32, 33})


def _is_transient_hold(exc: BaseException, final_path: str) -> bool:
    """Is this rename failure a hold that may clear? ACCESS_DENIED is also
    what a DIRECTORY or a READ-ONLY destination gives on Windows, and those
    never clear, so it counts as a hold only when the destination is absent
    or an existing writable file (sonnet QA on 2c901787 measured 1.26 s of
    pointless retries there)."""
    code = getattr(exc, "winerror", None)
    if not isinstance(exc, PermissionError) or code not in _TRANSIENT_REPLACE_WINERRORS:
        return False
    if code == 5:
        try:
            target = long_path(str(final_path))
            if os.path.isdir(target):
                return False
            if os.path.exists(target) and not os.access(target, os.W_OK):
                return False
        except (OSError, ValueError):
            return False
    return True


def _same_file_path(a, b) -> bool:
    """Do two path strings name one file? Never raises."""
    try:
        return (os.path.normcase(os.path.realpath(str(a)))
                == os.path.normcase(os.path.realpath(str(b))))
    except (OSError, ValueError):
        return False


def _accept_candidate(candidate: str, final_path: str, gate: str) -> None:
    """Replace ``final_path`` with the VALIDATED ``candidate`` -- one atomic
    same-filesystem rename, after a last Cancel check.

    If the rename fails (on Windows: the final is open in a player), the old
    final is left exactly as it was and the candidate is kept. The old file is
    NEVER deleted to make room: that would turn a busy file into a lost one.
    A Cancel noticed here leaves the old final untouched and removes this
    invocation's candidate, which is not failure evidence -- it would only be
    an orphaned full-size copy (sonnet QA on 733c2386)."""
    last = None
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            _poll_interrupt()           # before EVERY try, so a hold never delays a Cancel
        except BaseException:
            try:  # the cancel is logged first, so a failed removal still says so
                log.warning("[OTR_MasterAudioMux] %s cancelled before replacing "
                            "%s; the previous file is untouched; removing the "
                            "candidate %s", gate, final_path, candidate)
            except BaseException:          # noqa: BLE001 -- never mask the cancel
                pass
            try:
                os.remove(long_path(candidate))
            except BaseException as gone:  # noqa: BLE001 -- never mask the cancel
                try:
                    log.warning("[OTR_MasterAudioMux] could not remove the "
                                "cancelled candidate %s (%s); it is left in "
                                "place", candidate, gone)
                except BaseException:      # noqa: BLE001
                    pass
            raise
        try:
            os.replace(long_path(candidate), long_path(str(final_path)))
            return
        except OSError as exc:
            last = exc
            if _is_transient_hold(exc, final_path) and attempt + 1 < _REPLACE_ATTEMPTS:
                time.sleep(_REPLACE_WAIT_S)
                continue
        break
    log.error("[OTR_MasterAudioMux] %s could not replace %s (%s); the "
              "previous file is untouched and the accepted candidate is "
              "at %s", gate, final_path, last, candidate)
    raise OSError("%s: could not replace %s (%s); accepted candidate kept "
                  "at %s" % (gate, final_path, last, candidate)) from last


#: Slack on the duration gate, in FRAMES. Not a fudge factor -- a quantization
#: bound. The published video is a CONCAT of the body and the silent credits roll,
#: and ffmpeg lands each segment on a frame boundary, so the assembled duration can
#: exceed (body + declared_credits_tail) by a fraction of a frame per segment plus
#: container-timebase rounding. ONE frame does not cover that.
#:
#: Live 2026-07-14, 420w scifi_codex re-leg: video 294.1600s, audio 218.9307s, an
#: excess of 75.2293s against a declared credits tail of ~75.18s -- over budget by
#: ~0.05s, i.e. about ONE AND A QUARTER frames. The gate refused to publish a
#: finished episode over three hundredths of a second.
#:
#: THREE frames (0.12s at 25fps) covers a per-segment rounding plus timebase slop.
#: This is NOT the "blind widening" the guard's comment warns against: the gate
#: exists to catch GROSS drift -- a composite/credits frame-budget bug that runs
#: the video tens of seconds (or 2x) past the audio -- and 0.12s of quantization
#: slack leaves that protection completely intact.
DEFAULT_DURATION_TOL_FRAMES = 3.0


#: Containers whose PCM support arrived with FFmpeg 6.1 (ISOBMFF "ipcm"). The
#: shipped episode is one of these -- `.mp4` -- and Matroska and WAV are not,
#: so only these are gated on the capability probe.
PCM_STRICT_CONTAINERS = frozenset({".mp4", ".m4v", ".mov", ".m4a"})


def _release_cloud_prompt() -> None:
    """The running prompt's Comfy API key and cloud session go when the
    episode ends. Never raises."""
    try:
        from ._otr_shared.cloud_media_backend import release_live_prompt
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        try:
            from _otr_shared.cloud_media_backend import release_live_prompt  # type: ignore
        except ImportError:
            return
    release_live_prompt()


def _releases_cloud_prompt(method):
    """The episode ends at the mux, so the prompt's Comfy API key and cloud
    session are released whether it returns or raises (registry review,
    2026-11-29: the key used to wait out a six-hour sweep)."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        finally:
            _release_cloud_prompt()
    return wrapper


def mux_master_audio(silent_video_path: str, master_audio_path: str, out_path: str,
                     ffmpeg: str = "ffmpeg", fps: int = 25,
                     duration_tol_frames: float = DEFAULT_DURATION_TOL_FRAMES,
                     declared_credits_tail_s: float = 0.0):
    """Mux the frozen master audio onto the silent video; FAIL CLOSED.

    Pure function (used by the node + tests). Steps: validate inputs -> duration
    assert (video must NOT exceed audio by > the credits-tail budget) BEFORE the
    mux -> ffmpeg ``-map 0:v -map 1:a -c:v copy -c:a copy`` (NO ``-shortest``) ->
    assert the output audio decodes identically to the master. Returns
    ``(out_path, report_lines)``; raises ``ValueError`` on any gate failure
    (never produces a silently-wrong episode).

    The gate permits ``a_dur > v_dur``: the master audio includes
    opening/closing themes that play over black frames before/after the drama
    clips; those seconds are not represented in the silent composite.

    Credits-aware tail (credits enrichment 2026-07-03, silent-tail model):
    when ``OTR_CreditsRoll`` appends a silent credits roll to the video tail it
    DECLARES that roll's duration here via ``declared_credits_tail_s``. The
    guard then permits ``v_dur <= a_dur + declared_credits_tail_s + tol`` -- the
    intentional silent credits segment is expected, while anything BEYOND the
    declared tail is still caught (a real frame-budget bug). When no roll is
    declared (0), the legacy ``OTR_MAX_CREDITS_TAIL_S`` env ceiling applies.
    The guard is never blind-widened past what the roll declares.
    """
    report: list = []
    # AN OUTPUT THAT IS ONE OF ITS INPUTS IS REFUSED BY NAME, FIRST -- before
    # any capability gate, so the refusal does not depend on the ffmpeg build.
    # ffmpeg used to refuse it itself ("Output same as Input"); writing a
    # candidate and renaming it over the destination would now overwrite the
    # input instead (sonnet QA on 733c2386). Only an operator output_path can
    # alias one.
    for _label, _src in (("silent video", silent_video_path),
                         ("master audio", master_audio_path)):
        if _same_file_path(out_path, _src):
            raise ValueError(
                f"OTR_MasterAudioMux: the output path is the {_label} input "
                f"({out_path!r}); refusing to overwrite an input")
    fb = _ffmpeg_bin(ffmpeg)
    if not fb:
        raise ValueError(f"OTR_MasterAudioMux: ffmpeg not found ({ffmpeg!r})")
    # ASK BEFORE SPENDING, the same way caption burn does: the mux copies the
    # PCM master in losslessly, and PCM inside an ISOBMFF container is an
    # ffmpeg 6.1+ capability. A pod running Ubuntu's ffmpeg 4.4 rendered two
    # whole episodes and left 0-byte finals here (PBUG-20260913-03); the writer
    # now refuses at its own start, and this is the belt to that suspender.
    #
    # ONLY FOR THE CONTAINERS THAT CARE. `out_path` is the caller's, and
    # Matroska has carried PCM since long before 6.1 -- this module's own
    # byte-identity test muxes to .mkv, and refusing that on an older build
    # would be a fault invented by the guard rather than found by it.
    if os.path.splitext(str(out_path))[1].lower() in PCM_STRICT_CONTAINERS:
        try:
            from ._otr_shared.ffmpeg import master_mux_support_gap
        except ImportError:  # pragma: no cover -- flat load
            from _otr_shared.ffmpeg import master_mux_support_gap  # type: ignore
        _gap = master_mux_support_gap(fb)
    else:
        _gap = None
    if _gap:
        raise ValueError(f"OTR_MasterAudioMux: {_gap}")
    if not os.path.isfile(silent_video_path):
        raise ValueError(f"OTR_MasterAudioMux: silent video missing: {silent_video_path!r}")
    if not os.path.isfile(master_audio_path):
        raise ValueError(f"OTR_MasterAudioMux: master audio missing: {master_audio_path!r}")

    # Duration gate: the silent composite covers drama beats only; the master
    # audio also includes opening/closing themes (typically 10s + 8s).  It is
    # therefore EXPECTED that a_dur > v_dur -- the theme audio plays while a
    # black frame holds at start/end.  We only refuse to mux when the VIDEO is
    # LONGER than the audio, which would cause the tail of the video to play
    # silently (a genuine error).  Audio-longer-than-video is intentional and
    # safe: ffmpeg copies both streams with -c copy; the container duration
    # equals max(v_dur, a_dur) and the audio plays out in full.
    v_dur = _probe_float(silent_video_path, "v:0")
    a_dur = _probe_float(master_audio_path, "a:0")
    tol = float(duration_tol_frames) / float(fps or 25)
    # BUG-LOCAL-410 / credits enrichment 2026-07-03: the credits roll
    # legitimately runs the VIDEO past the master audio -- OTR_CreditsRoll
    # appends a SILENT scrolling-credits tail AFTER the body, and it plays in
    # silence. The guard is CREDITS-AWARE: when the roll declares its duration
    # (declared_credits_tail_s > 0) that IS the budget; otherwise the legacy
    # OTR_MAX_CREDITS_TAIL_S env ceiling applies. Either way we still FAIL LOUD
    # on gross drift BEYOND the declared/allowed tail (a real frame-budget bug
    # that doubles the length) -- never blind-widened. The audio stays
    # byte-identical (-c:a copy of the master: the output audio STREAM is
    # unchanged, only the container is longer; the SHA check below still proves
    # it). The CreditsRoll/composite frame budgets are the primary correctness
    # guards; this bound is the final sanity ceiling.
    declared = float(declared_credits_tail_s or 0.0)
    env_ceiling = _credits_tail_ceiling()      # NAMED-and-ignored if malformed
    max_tail_s = declared if declared > 0 else env_ceiling
    tail_src = "declared" if declared > 0 else "env_ceiling"
    if v_dur >= 0 and a_dur >= 0 and v_dur > a_dur + max_tail_s + tol:
        # Print the EXCESS and the OVERAGE at full precision: rendering the
        # budget as "%.1f" would print a declared tail of 75.1800s as "75.2s"
        # next to an excess of 75.2293s, and the failure would look like it
        # violated a budget it was under. Never round the number the reader is
        # being asked to compare against.
        _excess = v_dur - a_dur
        # OPERATOR DIRECTIVE 2026-08-30: "don't kill a duration mismatch, just
        # let it fly." THIS MUST NOT RAISE: raising here is the most expensive
        # refusal in the pipeline -- by the time this runs the writer, the
        # voices, the music, every video beat and the full audio master are
        # already rendered. Refusing to mux discards a finished episode over a
        # length disagreement -- a consistency judgement, not a resource limit,
        # which is exactly the class the operator has ruled must never kill a
        # render. An OOM is the only killer.
        #
        # The number is still WORTH KNOWING -- a gross overshoot usually IS a
        # frame-budget bug upstream (PBUG-20260829-16's music-beat duration is a
        # live example) -- so it is logged loudly, at full precision.
        log.warning(
            "[OTR_MasterAudioMux] DURATION MISMATCH (publishing anyway): silent "
            "video %.4fs exceeds master audio %.4fs by %.4fs, over the "
            "credits-tail budget (%.4fs [%s] + %.4fs tol = %.4fs) by %.4fs -- "
            "usually a composite/credits frame-budget bug upstream, not the "
            "intended silent credits tail. The muxed episode will carry %.4fs "
            "of video past the end of its audio.",
            v_dur, a_dur, _excess, max_tail_s, tail_src, tol,
            max_tail_s + tol, _excess - max_tail_s - tol, _excess,
        )
    if v_dur < 0 or a_dur < 0:
        log.warning(
            "[OTR_MasterAudioMux] duration gate SKIPPED: probe returned "
            "v=%.3f a=%.3f. The video-longer-than-audio ceiling was NOT "
            "checked for this episode.", v_dur, a_dur)
    report.append(
        duration_receipt_line(v_dur, a_dur, max_tail_s, tail_src, tol))

    _poll_interrupt()
    # UNCONDITIONAL master copy (2026-08-06): there is no SFX mix branch; every
    # episode takes the passthrough.
    report.append("audio_mode=master_copy")
    # WRITE A CANDIDATE, NEVER THE FINAL (Muse finishing review item 1). ffmpeg
    # with -y against `out_path` itself meant a failed encode, or a later
    # failed gate, left rejected bytes under the final name -- and a RETRY
    # replaced a good final before its own replacement was accepted. The
    # candidate keeps the final's extension, so the container (and the PCM
    # gate above, keyed to `out_path`) is the one the caller asked for.
    gate = "OTR_MasterAudioMux archival mux"
    staging_folder = _candidate_folder(out_path)   # None unless out is in obs
    candidate = None
    try:
        candidate = _reserve_candidate(out_path, staging_folder)
        # mux-LAST: copy both streams, NO -shortest.
        cmd = [
            fb, "-y", "-loglevel", "error",
            "-i", silent_video_path,
            "-i", master_audio_path,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "copy",
            candidate,
        ]
        assert "-shortest" not in cmd, "V-2: -shortest must never appear in the mux"
        # V-1: the audio stream is COPIED, never re-encoded. This assertion is
        # what notices if a later edit swaps it for a re-encode (no behavioural
        # test can tell the two apart).
        assert cmd[cmd.index("-c:a") + 1] == "copy", (
            "V-1: the terminal mux must pass the master audio through with "
            "-c:a copy, never re-encode")
        p = _run(cmd)
        if p.returncode != 0:
            _reject_candidate(candidate, gate, "ffmpeg mux failed :: %s"
                              % p.stderr.strip()[:300], ValueError)

        # byte-identity: the output audio must decode identically to the
        # master. Pass the ALREADY-RESOLVED binary so the proof cannot resolve
        # differently from the encode that just ran. A proof that RAISES is a
        # named rejection too, so the kept candidate is always logged.
        try:
            h_master = audio_pcm_sha(master_audio_path, fb)
            h_out = audio_pcm_sha(candidate, fb)
        except Exception as exc:  # noqa: BLE001 -- surfaced as a named rejection
            _reject_candidate(candidate, gate, "the PCM identity proof raised "
                              "%s: %s" % (type(exc).__name__, exc), ValueError)
        if not h_out or h_out != h_master:
            _reject_candidate(
                candidate, gate,
                f"output audio NOT byte-identical to master (master={h_master[:12]} "
                f"out={h_out[:12]}); the audio was re-encoded or trimmed -- C7/V-1 "
                f"violated", ValueError)
        # The audio stream is proven above; the video stream is proven HERE, by
        # name. Only a probe that READ the file and found no video refuses --
        # an unmeasurable file is not a missing stream, and a probe never fails
        # a render on its own say-so.
        if _probe_float(candidate, "v:0") == STREAM_MISSING:
            _reject_candidate(candidate, gate, "the muxed file has NO video stream",
                              ValueError)
        report.append(f"audio_byte_identical OK ({h_out[:12]})")
        _accept_candidate(candidate, out_path, gate)
    finally:
        # Every exit: an EMPTY reservation of ours goes (a launch that raised
        # wrote nothing), and an obs staging folder goes when it is empty.
        if candidate:
            _drop_if_empty(candidate)
        if staging_folder:
            try:
                os.rmdir(staging_folder)
            except OSError:
                pass
    return out_path, report


def _quiet_file_sha256(path: str) -> str:
    """SHA-256 of a file, or ``""`` if it cannot be read.

    For cache keys only, and the empty string is a SAFE answer there: an
    unreadable file makes the key differ from the next run's, which re-executes
    the node. Never used to prove an identity -- that is
    :func:`mux_master_audio`'s job and it raises."""
    # A REMOTE PATH IS NEVER OPENED HERE (2026-09-05). This runs from
    # IS_CHANGED, which ComfyUI calls during fingerprinting with the raw
    # workflow inputs -- before the execute-time reject_remote_paths guard. A
    # UNC value would make this open() authenticate to the host the workflow
    # named. "" is this function's own existing answer for "cannot read it".
    # AND NEVER ONE OUTSIDE THE APPROVED READ FOLDERS (2026-10-18): registry
    # review flagged "arbitrary-file-read"; hashing any path a workflow named
    # was a read primitive of its own. The predicate refuses remote paths too.
    try:
        from ._otr_paths import confined_or_empty
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confined_or_empty  # type: ignore
    # THE PATH THAT IS OPENED IS THE PATH THAT WAS PROVEN (registry review,
    # 2026-10-30): the Boolean predicate anchored a relative spelling at the
    # output root while open() anchored it at the process cwd.
    path = confined_or_empty(path)
    if not path:
        return ""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except (OSError, ValueError):
        return ""


def _quiet_sha256_text(text: str) -> str:
    """SHA-256 of a string, for a cache key. Empty in, empty out."""
    raw = str(text or "")
    if not raw:
        return ""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _foley_receipt_digest(receipts_json: str) -> str:
    """A cache digest over the foley stems a manifest names.

    Hashes each row's stem SHA **and the bytes on disk**, because those are two
    different facts: the manifest can carry a stale SHA for a file that has been
    rewritten, and it is the FILE the mix reads. Best-effort -- see
    :func:`_quiet_file_sha256` for why an unreadable input is safe here.
    """
    import json

    if not receipts_json:
        return ""
    try:
        rows = (json.loads(receipts_json) or {}).get("clips") or []
    except (TypeError, ValueError):
        return ""
    parts = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        path = str(row.get("foley_path") or "")
        if not path:
            continue
        parts.append("%s:%s:%s" % (path, row.get("foley_sha256") or "",
                                   _quiet_file_sha256(path)))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest() \
        if parts else ""


def _master_wav_owes_a_delivery_gain(master_audio_path: str) -> bool:
    """Has the master WAV still to receive its delivery loudness pass?

    Read off the ledger stamp ``OTR_EpisodeAssembler`` writes on every episode
    -- NOT inferred from the policy. The stamp is a fact about the bytes on
    disk; the policy is an inference about that fact, and this node runs long
    after the fact is settled. When the two disagree, the fact wins.

    Absent stamp -> False, which is the historical behaviour: every master
    written by a build older than the foley bed had its loudness applied
    upstream. Best-effort throughout -- a receipt read must never block a
    finished episode.
    """
    try:
        from . import _otr_ledger as _OTRL
        from .scene_sequencer import MASTER_WAV_PRE_LOUDNESS
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        try:
            import _otr_ledger as _OTRL  # type: ignore
            from scene_sequencer import MASTER_WAV_PRE_LOUDNESS  # type: ignore
        except ImportError:
            return False
    try:
        ledger_path = _OTRL.in_flight_ledger_path()
        if ledger_path is None:
            return False
        ledger = _OTRL.load_ledger_safe(ledger_path) or {}
        flavour = str((ledger.get("audio") or {}).get("master_wav_flavour")
                      or "")
    except Exception as exc:  # noqa: BLE001 -- a receipt read never blocks
        log.warning("[OTR_MasterAudioMux] could not read the master WAV "
                    "flavour stamp (%s); assuming it is already levelled", exc)
        return False
    return flavour == MASTER_WAV_PRE_LOUDNESS


def _foley_route(video_policy_json: str) -> bool:
    """Is any role on this episode rendering with the LTX 2.5 foley lane?

    Delegated to ``foley_stems.is_foley_route`` -- the SAME function
    ``OTR_EpisodeAssembler`` used to decide whether to write a provisional
    master -- so on a correctly wired graph the two nodes read one source and
    reach one answer.

    THIS ALONE IS NOT THE GUARANTEE, and it would be an over-claim to say it
    is: sharing a function makes the two nodes agree only while both are
    actually HANDED the policy. What closes the gap is the ledger stamp --
    see :func:`_master_wav_owes_a_delivery_gain`, whose answer is OR-ed with
    this one at the call site.

    Fail-soft to False: an unreadable policy means today's copy path, which is
    what every non-foley episode already does.
    """
    if not video_policy_json:
        return False
    try:
        from ._otr_video_engines import foley_stems as _fs
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        try:
            from _otr_video_engines import foley_stems as _fs  # type: ignore
        except ImportError:
            log.warning("[OTR_MasterAudioMux] foley_stems is unavailable; "
                        "this episode is muxed on the copy path")
            return False
    return bool(_fs.is_foley_route(video_policy_json))


def _analyse_foley_speech(rows):
    """Optional analysis, with a transaction boundary outside the detector too."""
    ledger_path = None
    receipt = {}
    try:
        try:
            from . import _otr_ledger as _OTRL
            from ._otr_video_engines.foley_speech import detect_foley_speech
        except ImportError:  # pragma: no cover -- flat ComfyUI import
            import _otr_ledger as _OTRL
            from _otr_video_engines.foley_speech import detect_foley_speech
        ledger_path = _OTRL.in_flight_ledger_path()
        ledger = _OTRL.load_ledger_safe(ledger_path) if ledger_path else None
        meta = (ledger or {}).get("meta", {})
        # A failing detector cannot partially mutate the rows destined for mix.
        receipt = detect_foley_speech([dict(row) for row in rows], meta)
        flags = [receipt.get(str(row.get("beat_id") or ""), {}).get("ducked") is True
                 for row in rows]
    except Exception as exc:  # noqa: BLE001 -- never blocks a finished episode
        reason = _redact_paths(f"detector unavailable: {type(exc).__name__}: {exc}")
        log.warning("[OTR foley speech] %s; no stems ducked", reason)
        receipt = {str(row.get("beat_id") or ""): {
            "vad": None, "transcript": "", "verdict": None,
            "reason": reason, "ducked": False,
        } for row in rows}
        flags = [False] * len(rows)
    for row, flag in zip(rows, flags):
        # Overwrites stale flags supplied on the manifest, including on failure.
        row["foley_speech_duck"] = flag
    return receipt, ledger_path


def _stamp_foley_speech(ledger_path, receipt):
    """Merge only our receipt into the latest durable ledger, best effort."""
    try:
        try:
            from . import _otr_ledger as _OTRL
        except ImportError:  # pragma: no cover -- flat ComfyUI import
            import _otr_ledger as _OTRL
        if ledger_path is None:
            raise ValueError("no in-flight ledger")
        ledger = _OTRL.load_ledger_safe(ledger_path)
        if ledger is None:
            raise ValueError("could not reload in-flight ledger")
        ledger.setdefault("meta", {})["foley_speech"] = receipt
        if not _OTRL.save_ledger_safe(ledger_path, ledger):
            raise ValueError("save_ledger_safe returned False")
        return ""
    except Exception as exc:  # noqa: BLE001 -- receipt cannot veto delivery
        note = f"foley speech receipt not saved: {type(exc).__name__}: {exc}"
        log.warning("[OTR_MasterAudioMux] %s", note)
        return note


def _compile_foley_master(master_audio_path: str, receipts_json: str,
                          fps: int, video_policy_json: str = ""):
    """Mix the foley bed under the provisional master and LEVEL the result.

    Returns ``(path_to_mixed_wav, report_lines)``.

    THIS IS THE ONLY DELIVERY LOUDNESS PASS ON A FOLEY EPISODE, and it runs
    even when the bed turns out to be entirely silent. ``OTR_EpisodeAssembler``
    deliberately wrote its WAV PRE-loudness on this route so the ratio could be
    set once here and one gain follow it; a route that declined to level would
    ship the un-levelled provisional master as the deliverable. So: mix, then
    ``_master_loudness`` exactly once, then freeze.

    ``_master_loudness`` is REUSED rather than reimplemented -- it is the only
    loudness algorithm in this repo, it is the one that produced the measured
    -14 LUFS target, and a second implementation here would be a second
    delivery level that drifts. Imported lazily: this module is stdlib-only at
    the top and must stay cold-import clean.

    A NEW FILE, NEVER AN OVERWRITE. ``<ep>_master.wav`` remains exactly what the
    assembler wrote, so a failed mix leaves a re-runnable episode behind rather
    than a half-mixed master with the original gone.
    """
    import json

    try:
        from ._otr_video_engines import foley_stems as _fs
        from .scene_sequencer import _master_loudness
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_video_engines import foley_stems as _fs  # type: ignore
        from scene_sequencer import _master_loudness  # type: ignore
    import torch

    rows = []
    if receipts_json:
        try:
            rows = [r for r in ((json.loads(receipts_json) or {}).get("clips")
                                or []) if isinstance(r, dict)]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "this episode is on a foley route but its foley receipts are "
                "not readable JSON (%s). NO SILENT COPY -- shipping the "
                "un-levelled provisional master would be a quiet 20%% "
                "loudness error nobody sees until playback" % exc)
    bearing = [r for r in rows if r.get("foley_path")]
    try:
        from ._otr_paths import confine_to_output_tree, confine_to_read_roots
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confine_to_output_tree, confine_to_read_roots  # type: ignore
    for row in bearing:
        row.pop("foley_speech_duck", None)
        # Each stem path rides in from a JSON input: confined like any other
        # read (2026-10-18), before the mix opens it.
        row["foley_path"] = confine_to_read_roots(row["foley_path"], "foley_path")
    speech_rows = [row for row in bearing
                   if _fs.is_speech_duck_lane(row.get("engine_id"))]
    speech_receipt, speech_ledger_path = (
        _analyse_foley_speech(speech_rows) if speech_rows else ({}, None))

    # RE-RAISED IN THIS NODE'S VOCABULARY. FoleyStemError is a RuntimeError,
    # and mux()'s terminal handler catches (ValueError, OSError) -- so an
    # unwrapped stem fault would skip the named "the render FAILED" path and
    # surface as a bare traceback with no episode context attached.
    try:
        master, master_rate = _fs.read_pcm16_wav(master_audio_path)
        mixed, stats = _fs.mix_foley_under_master(
            master, master_rate, bearing, fps=int(fps),
            lane_ids=_fs.route_lane_ids(video_policy_json))
    except _fs.FoleyStemError as exc:
        raise ValueError(
            "the foley bed could not be mixed under %s: %s"
            % (os.path.basename(master_audio_path), exc)) from exc

    # (1, channels, n) is the shape _master_loudness is written against, and
    # its legacy fallback path uses torch.tanh -- so hand it a real tensor
    # rather than an array that only works down the LUFS branch.
    levelled, loud = _master_loudness(
        torch.from_numpy(mixed).unsqueeze(0), ceiling_dbfs=-1.0,
        sample_rate=int(master_rate))
    levelled = levelled.squeeze(0).detach().cpu().numpy()

    root, _ext = os.path.splitext(master_audio_path)
    mixed_path = root + "_foley.wav"
    # Written BESIDE the master the input named, so it is a write the input
    # steers: confined to the output tree like every other (2026-10-18).
    confine_to_output_tree(mixed_path, "foley master")
    _fs.write_pcm16_wav(mixed_path, levelled, master_rate)

    # Report actual mixed ducks; an unpositioned/out-of-range stem is not one.
    ducked = set(stats["speech_ducked_beats"])
    for beat_id, item in speech_receipt.items():
        if item["ducked"] and beat_id not in ducked:
            item.update(ducked=False, reason=item["reason"] + "; stem not placed in master")
    speech_stamp_note = (_stamp_foley_speech(speech_ledger_path, speech_receipt)
                         if speech_rows else "")

    peak_dbfs = 20.0 * math.log10(max(float(abs(levelled).max()), 1e-9))
    lanes = stats["lanes"]
    report = [
        "foley_bed=mixed beats=%d/%d lanes=%s master_gain=%.2f out=%s"
        % (stats["placed"], len(bearing),
           ",".join("%s:%d" % kv for kv in lanes.items()) or "none",
           stats["global_master_gain"], os.path.basename(mixed_path)),
        "foley_loudness=%s measured=%s -> target=%s gain_db=%s peak_dbfs=%.2f "
        "limiter_max_db=%s delivered_lufs=%s"
        % (loud.get("mode"), loud.get("measured_lufs"),
           loud.get("target_lufs"), loud.get("gain_db"), peak_dbfs,
           loud.get("limiter_max_reduction_db"), loud.get("delivered_lufs")),
    ]
    if speech_rows:
        report.append("foley speech duck: %d of %d beats (vad %d, llm %d)"
                      % (len(ducked), len(speech_rows),
                         sum(item["vad"] is True for item in speech_receipt.values()),
                         sum(bool(item["transcript"]) and item["verdict"] is True
                             for item in speech_receipt.values())))
    if speech_stamp_note:
        report.append(speech_stamp_note)
    if stats["muted_samples"]:
        # MIME MUTES REAL AUDIO ON PURPOSE, and a receipt that did not say how
        # much would make an accidental mute indistinguishable from the
        # intended one. Seconds, because samples mean nothing to a reader.
        report.append("foley_muted_s=%.2f (mime windows; the TTS and cues "
                      "there were generated and discarded)"
                      % (stats["muted_samples"] / float(master_rate)))
    if stats["skipped"]:
        report.append("foley_skipped=%d (outside the master)"
                      % stats["skipped"])
    # BEATS THAT MADE A STEM BUT OWN NO WINDOW IN THE MASTER. An untimed
    # music_inter bridge is the one expected case: SceneSequencer gives every
    # bridge it sequences a slot, so only a bridge that reached the mux with
    # no position lands here. Reported because the same count is a FAULT for
    # any other role, and a bed quietly missing from half an episode must not
    # be invisible.
    #
    # UNCONDITIONAL, INCLUDING AT ZERO (2026-08-30). Gating this on a non-zero
    # count would make the number unreadable: an absent counter ("I did not see
    # it") is not the same claim as ZERO ("it was fine"), and a counter that
    # disappears at its most common value cannot be trusted at any value. The
    # neighbouring counters stay conditional on purpose: they are exceptions
    # worth noticing, while this one is a standing invariant somebody will come
    # to verify.
    report.append("foley_unpositioned=%d (no master-mix slot; expected only "
                  "for an untimed music_inter bridge)" % stats["unpositioned"])
    if stats["conform_notes"]:
        report.append("foley_conformed=" + "; ".join(stats["conform_notes"]))
    log.info("[OTR_MasterAudioMux] %s", " | ".join(report))
    return mixed_path, report


def _reresolve_master_audio(master_audio_path: str) -> str:
    """Rename-proof the master-audio path WITHOUT changing the audio source.

    Upstream nodes capture ``master_audio_path`` while the episode dir is still
    ``pending_<ts>``; the ledger then renames that dir to its final slug. The
    captured absolute path becomes stale (its ``pending_<ts>`` directory no
    longer exists) even though the FILE moved into the renamed dir keeping the
    SAME basename. Re-resolve to that same file via the active in-flight ledger
    (the same durable-ledger contract OTR_ShotLock uses for audio timing), never
    a newest-mtime sibling guess.

    Returns the original path unchanged when it already exists, when pytest
    has ``OTR_TEST_MODE=1`` (so unit tests do not consult a leftover
    singleton or walk the operator's live output tree), or when no
    exact-basename match is found -- in which case the caller fails closed.
    It NEVER points at a different audio source: only the same basename
    under the renamed episode ``audio`` dir is accepted, and
    ``mux_master_audio`` still asserts the output is PCM-byte-identical to it.

    A live Comfy boot that inherited ``OTR_TEST_MODE=1`` from a pytest/agent
    parent is NOT pytest: ``PYTEST_CURRENT_TEST`` is unset, so this still
    follows the in-flight ledger. That leak is what left
    ``pending_20260916_222011_master.wav`` invisible after the episode dir
    was renamed, while the file sat under the final slug.
    """
    if not master_audio_path or os.path.isfile(master_audio_path):
        return master_audio_path
    if (
        otr_env.get("OTR_TEST_MODE") == "1"
        and otr_env.get("PYTEST_CURRENT_TEST")
    ):
        return master_audio_path
    want = os.path.basename(master_audio_path)
    try:
        from pathlib import Path
        from . import _otr_ledger as _OL
        p = _OL.in_flight_ledger_path()
        if not p:
            return master_audio_path
        p = Path(p)
        disk = _OL.load_ledger_safe(p)
        episode_dir = p.parent.parent
        if (
            not isinstance(disk, dict)
            or str(disk.get("episode_id") or "").strip()
                != episode_dir.name
        ):
            log.warning(
                "[OTR_MasterAudioMux] master audio re-resolve REJECTED: "
                "active ledger identity does not match its episode directory"
            )
            return master_audio_path
        cand = Path(p).parent / want          # <episode>/audio/<same-basename>
        if cand.is_file():
            log.info(
                "[OTR_MasterAudioMux] PATH RECONCILED: master audio path stale "
                "(episode dir renamed after capture); %r -> %r "
                "(active episode, matching basename)",
                master_audio_path, str(cand),
            )
            return str(cand)
    except Exception as exc:  # noqa: BLE001 - never mask the fail-closed path
        log.warning("[OTR_MasterAudioMux] master audio re-resolve skipped: %s", exc)
    return master_audio_path


def _episodes_root() -> Path:
    """The episode workspace root -- the pack's ONE owner's answer
    (``_otr_paths.otr_episodes_root``). This read ``folder_paths`` itself, so
    on a server launched with ``--output-directory`` the mux looked under a
    tree the stills, audio and ledger had already left (kibitz
    runpod-found-fixes, 2026-09-04). Kept under this name because the
    publication tests monkeypatch it."""
    try:
        from ._otr_paths import otr_episodes_root
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_paths import otr_episodes_root  # type: ignore
    return otr_episodes_root()


def _episode_stem(silent_video_path: str) -> str:
    return os.path.splitext(os.path.basename(silent_video_path or "episode"))[0]


def _obs_dir() -> Path:
    """The operator-facing OBS folder -- the pack's ONE owner's answer
    (``_otr_paths.otr_obs_dir``): ``OTR_OBS_DIR`` when pinned (the headless
    launcher renders into one tree while the operator watches another --
    the two-tree split, 2026-06-09), else ``<output>/otr/obs``. Pure:
    resolves a path and creates nothing. Kept under this name because the
    publication tests monkeypatch it; until 2026-09-04 it was the second
    owner of this answer."""
    try:
        from ._otr_paths import otr_obs_dir
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_paths import otr_obs_dir  # type: ignore
    return otr_obs_dir()


def _is_inside_obs_dir(path: str) -> bool:
    """Would writing ``path`` put a file in the operator's watch folder?

    Used to keep a rejected candidate out of the watch folder's listing (the
    OBS staging subfolder). It once also refused an unpublishable episode a
    back door into obs via ``output_path``; every episode is published now
    (2026-10-15). Compares RESOLVED paths so ``..`` segments,
    case differences and short/long Windows forms cannot walk around it. Never
    raises -- an unresolvable path is not inside obs by any reading, and a
    crash here would take a finished episode down over a string comparison.
    """
    try:
        target = Path(path).resolve()
        obs = _obs_dir().resolve()
        return obs == target or obs in target.parents
    except Exception:  # noqa: BLE001
        return False


def _stem_belongs_to_episode(stem: str, episode_id: str) -> bool:
    """Does this video stem belong to THIS episode, on a name boundary?

    A BARE PREFIX TEST IS NOT AN IDENTITY TEST. `stem.startswith(episode_id)`
    says yes for episode `ep1` against episode `ep10`'s video, because `ep10`
    starts with `ep1`. This check came from `_default_out`, where the cost was a
    file in the wrong folder; it now decides which ledger answers for an
    episode, so the same slip would let one episode PUBLISH under another's
    rights receipt -- the exact stale-singleton confusion the check exists to
    prevent.

    The chain appends suffixes with a leading underscore (`_silent`,
    `_procgen_blended`, `_captioned`, `_with_credits`), so the episode id is
    either the whole stem or is followed by one. Anything else is a different
    episode that happens to share an opening.
    """
    if not stem or not episode_id:
        return False
    return stem == episode_id or stem.startswith(episode_id + "_")


def _inflight_episode_for_stem(stem: str) -> "tuple[Path | None, Path | None]":
    """The in-flight ledger and episode dir, but ONLY if they are THIS episode.

    ONE PIECE OF VALIDATION, THREE CONSUMERS. The output path, the publication
    decision and the cache key all need the same answer to the same question --
    "which episode is this node actually finishing?" -- and three copies of that
    check is three chances for one of them to drift and answer for a different
    episode.

    The in-flight ledger is the path authority: filename suffix peeling is
    necessarily incomplete whenever a new terminal enrichment lands (captions
    exposed this -- ``_captioned`` created a fake sibling episode directory).
    But the singleton is accepted only when it is a direct child of the
    configured episodes root AND the incoming video stem starts with that
    episode id. The prefix check is what rejects a STALE singleton left over
    from a prior episode -- the difference between reading this episode's
    receipt and gating this episode on somebody else's.

    Returns ``(ledger_path, episode_dir)``, or ``(None, None)`` when no
    singleton answers for this stem. Never raises.
    """
    try:
        try:
            from . import _otr_ledger as _OTRL
        except ImportError:  # pragma: no cover -- direct-script fallback
            import _otr_ledger as _OTRL  # type: ignore
        ledger_path = _OTRL.in_flight_ledger_path()
        if ledger_path is None:
            return None, None
        candidate = Path(ledger_path).resolve().parent.parent
        expected_root = _episodes_root().resolve()
        if (candidate.parent == expected_root
                and candidate.name
                and not candidate.name.startswith("_")
                and _stem_belongs_to_episode(stem, candidate.name)):
            return Path(ledger_path), candidate
    except Exception as exc:  # noqa: BLE001 -- callers all have a safe path
        log.info(
            "[OTR_MasterAudioMux] in-flight episode path unavailable: %s", exc,
        )
    return None, None


def _publication_decision(silent_video_path: str):
    """What does the rights receipt say about this episode? ADVISORY ONLY.

    Consumes the ONE durable receipt stamped at the freeze
    (``_otr_publication_eligibility``). This node decides nothing about rights
    itself -- it reads a verdict and reports it. Since 2026-10-15 (operator
    ruling: every finished episode is published to OBS regardless of rights)
    the verdict never withholds the copy; it only decides whether the summary
    line carries "rights receipt did not clear".

    FAILS CLOSED in what it REPORTS: no ledger, no receipt, a malformed receipt,
    an unreadable version, or a receipt stamped for a DIFFERENT episode all come
    back not-publishable, so the report says the record is missing rather than
    claiming a clearance nobody stamped.
    """
    try:
        try:
            from . import _otr_ledger as _OTRL
            from . import _otr_publication_eligibility as _PE
        except ImportError:  # pragma: no cover -- direct-script fallback
            import _otr_ledger as _OTRL  # type: ignore
            import _otr_publication_eligibility as _PE  # type: ignore
        ledger_path, _ = _inflight_episode_for_stem(
            _episode_stem(silent_video_path))
        if ledger_path is None:
            return _PE.PublicationDecision(
                publishable=False,
                reason=_PE.DECISION_NO_RECEIPT,
                detail="no in-flight ledger answers for this episode",
            )
        led = _OTRL.load_ledger_safe(ledger_path)
        if led is None:
            return _PE.PublicationDecision(
                publishable=False,
                reason=_PE.DECISION_NO_RECEIPT,
                detail="could not load %s" % ledger_path.name,
            )
        return _PE.decide_from_meta(
            led.get("meta"),
            expected_episode_id=str(led.get("episode_id") or ""),
        )
    except Exception as exc:  # noqa: BLE001 -- fail closed, never crash the mux
        try:
            from . import _otr_publication_eligibility as _PE  # type: ignore
        except ImportError:  # pragma: no cover
            import _otr_publication_eligibility as _PE  # type: ignore
        return _PE.PublicationDecision(
            publishable=False,
            reason=_PE.DECISION_MALFORMED,
            detail="%s: %s" % (type(exc).__name__, exc),
        )


#: The delivery-intent envelope version this node understands. A version it has
#: never seen is refused rather than guessed at -- an old node must not decide
#: a delivery contract written under rules it does not know.
DELIVERY_INTENT_VERSION = "otr_delivery_intent_v1"


class DeliveryContractError(ValueError):
    """The wired ledger does not satisfy the delivery contract it declares.

    A ValueError so it travels the same fail-closed path as every other gate
    in this node: the run FAILS, and there is no episode. A story that had to
    publish and did not is not a successful render with a caveat.
    """


def _delivery_intent(script_json):
    """Read the delivery intent off the wired ledger.

    Returns the intent mapping, or None when this wire carries no contract.
    The three "no contract" cases are deliberately distinguished:

      * ``None``          -- the input is ABSENT. A legacy direct call, or a
                             graph that predates the wire. Behaviour unchanged.
      * a legacy ledger   -- present, valid JSON, but carrying no
                             ``delivery_intent``. That is a replayed bundle or
                             an episode written before the stamp existed, and
                             it is not an error: it simply has nothing to
                             enforce.
      * anything else     -- present and unusable. RAISES. A wire that is
                             connected but unreadable is a wiring fault, and
                             treating it as "no requirement" is exactly how a
                             required publication would be silently skipped.
    """
    if script_json is None:
        return None
    raw = str(script_json)
    if not raw.strip():
        raise DeliveryContractError(
            "OTR_MasterAudioMux: script_json is wired but empty. Connect the "
            "writer's script_json output, or disconnect the input entirely.")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise DeliveryContractError(
            "OTR_MasterAudioMux: script_json is wired but is not JSON (%s). "
            "Connect the writer's script_json output." % exc) from exc
    if not isinstance(data, dict):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: script_json is wired but is a %s, not a "
            "ledger object." % type(data).__name__)
    meta = data.get("meta")
    if not isinstance(meta, dict):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: the wired script_json has no meta block; it "
            "is not a production ledger.")
    from . import _otr_story_routing as routing
    bank_id = meta.get("source_bank")
    user_fields = (routing.story_input_mode(routing.find_bank(bank_id))
                   == "user_fields_v1")
    intent = meta.get("delivery_intent")
    if "delivery_intent" not in meta:
        if user_fields:
            raise DeliveryContractError("My Story delivery failed: missing delivery intent")
        # A ledger written before the stamp, or a replayed bundle carrying its
        # source episode's meta. Nothing to enforce, and not a fault.
        log.info("[OTR_MasterAudioMux] legacy ledger has no delivery intent")
        return None
    if not isinstance(intent, dict):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: meta.delivery_intent has type %s; expected "
            "an object." % type(intent).__name__)
    version = str(intent.get("schema_version") or "")
    if version != DELIVERY_INTENT_VERSION:
        raise DeliveryContractError(
            "OTR_MasterAudioMux: meta.delivery_intent version %r; this node "
            "reads %r." % (version, DELIVERY_INTENT_VERSION))
    if not isinstance(intent.get("publication_required"), bool):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: meta.delivery_intent.publication_required "
            "must be true or false.")
    for key in ("source_bank", "delivery_token", "draft_digest"):
        if not isinstance(intent.get(key), str):
            raise DeliveryContractError("meta.delivery_intent.%s must be a string" % key)
    if not intent["source_bank"] or intent["source_bank"] != bank_id:
        raise DeliveryContractError("My Story delivery failed: contradictory source bank")
    if user_fields and not intent["publication_required"]:
        raise DeliveryContractError("My Story delivery failed: publication is required")
    if intent["publication_required"] and not re.fullmatch(r"[0-9a-f]{64}", intent["draft_digest"]):
        raise DeliveryContractError("My Story delivery failed: invalid draft digest")
    if not intent["delivery_token"].strip():
        raise DeliveryContractError(
            "OTR_MasterAudioMux: meta.delivery_intent carries no "
            "delivery_token, so it cannot be matched to a finished episode.")
    return intent


def _terminal_ledger(stem):
    """The in-flight ledger as it stands NOW, read fresh from disk.

    Deliberately a re-read rather than a value passed down: the ledger has
    been written by several nodes since the writer stamped it, and the
    question this answers -- did the publication actually land? -- can only
    be answered by what is on disk after the publish.
    """
    try:
        try:
            from . import _otr_ledger as _OTRL
        except ImportError:  # pragma: no cover -- direct-script fallback
            import _otr_ledger as _OTRL  # type: ignore
        path, _ = _inflight_episode_for_stem(stem)
        if path is None:
            return None
        return _OTRL.load_ledger_safe(path)
    except Exception as exc:  # noqa: BLE001 -- callers all handle None
        log.info("[OTR_MasterAudioMux] terminal ledger unavailable: %s", exc)
        return None


def _assert_delivery_binding(intent, stem):
    """The wired contract and the episode on disk must be the same run.

    A draft digest cannot do this: the same words submitted twice are the same
    draft and two different episodes. The per-run token can, and it survives
    the episode rename that happens partway through the video phase.
    """
    led = _terminal_ledger(stem)
    if led is None:
        raise DeliveryContractError(
            "OTR_MasterAudioMux: this episode declares a required delivery "
            "but no in-flight ledger answers for it, so the requirement "
            "cannot be verified.")
    meta = led.get("meta") if isinstance(led, dict) else None
    live = (meta or {}).get("delivery_intent")
    if not isinstance(live, dict):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: the episode on disk carries no delivery "
            "intent, but the wired ledger requires publication. The wire and "
            "the running episode are not the same run.")
    if str(live.get("delivery_token") or "") != str(intent.get("delivery_token") or ""):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: the wired delivery token does not match the "
            "episode being finished. An unrelated ledger cannot satisfy this "
            "episode's delivery requirement.")
    if str(live.get("source_bank") or "") != str(intent.get("source_bank") or ""):
        raise DeliveryContractError(
            "OTR_MasterAudioMux: the wired ledger is from source bank %r and "
            "the episode on disk is from %r."
            % (intent.get("source_bank"), live.get("source_bank")))
    return led


#: Pipeline-stage suffixes the archival stem accumulates on its way through the
#: graph. They are meaningful in `otr/episodes/` and pure noise in `otr/obs/`.
#:
#: ORDER IS LOAD-BEARING: the consumer breaks on the FIRST match, so every
#: compound tail must precede the shorter tails it contains. `_with_credits`
#: sits after `_captioned_with_credits` for exactly that reason -- placed any
#: earlier it would eat only the tail of `<id>_captioned_with_credits` and leave
#: a stray `_captioned` behind.
#:
#: `_with_credits` is a member because `otr_credits_roll` may emit a compacted
#: `<id>_with_credits.mp4` -- dropping the `_captioned` stage suffix so the path
#: fits MAX_PATH -- and without it this list could not recover the episode id
#: from that name, republishing the episode under a stem that is not its id
#: (PBUG-20260907-01). `test_credits_paths_stdlib` extracts THIS tuple from the
#: source and asserts the credits node's output suffix is a member.
#: (`_default_out` below carries `_with_credits` too.)
_PIPELINE_SUFFIXES = ("_silent_procgen_blended_captioned_with_credits",
                      "_procgen_blended_captioned_with_credits",
                      # Compacted AD/credits path (no procgen blend). If this
                      # sits after `_captioned_with_credits`, that shorter
                      # match wins and `_silent` leaks into the obs title.
                      "_silent_captioned_with_credits",
                      "_captioned_with_credits", "_procgen_blended",
                      "_with_credits", "_silent_captioned", "_captioned",
                      "_blend", "_silent")

#: Cap so a long title plus six fields cannot approach the Windows path limit.
#: Defined in `_otr_shared/obs_name.py` and imported below rather than spelled
#: here as well -- the whole point of that module is one definition, and a
#: duplicated 150 is the same drift in miniature.


def _obs_field(text, fallback="none"):
    """One filename-safe field: lowercase, no separators of our own.

    ASCII-only ON PURPOSE. Every value that reaches this is one of OUR short
    codes -- `scif`, `koko`, `sa3` -- drawn from a fixed table, so there is
    nothing here to preserve. The EPISODE TITLE does not come through here;
    see `_obs_title`.
    """
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text or "").strip()).strip("-.")
    return (s or fallback).lower()


# THE NAMING RULE LIVES IN ONE PLACE, and it is not here. `_otr_ledger`
# VALIDATES the name this module WRITES, and it cannot import the mux (the mux
# imports the ledger), so a rule spelled here is invisible to the validator
# that has to accept its output. That seam came apart in PBUG-20260904-06 and
# again, for a different reason, in PBUG-20260918-09. The two-word gloss splits
# it a third way -- sanitised here, bound there -- so the rule moved to
# `_otr_shared/obs_name.py` before that could happen again.
try:
    from ._otr_shared.obs_name import (
        FILENAME_FORBIDDEN as _FILENAME_FORBIDDEN,
        WINDOWS_RESERVED as _WINDOWS_RESERVED,
        identity_tail as _identity_tail,
        obs_stem as _obs_stem,
        episode_iso as _episode_iso,
        sanitise_name_part as _obs_title,
        trim_to_bytes as _trim_title,
        OBS_NAME_MAX as _OBS_NAME_MAX,
    )
except ImportError:  # pragma: no cover -- flat import harnesses
    from _otr_shared.obs_name import (  # type: ignore
        FILENAME_FORBIDDEN as _FILENAME_FORBIDDEN,
        WINDOWS_RESERVED as _WINDOWS_RESERVED,
        identity_tail as _identity_tail,
        obs_stem as _obs_stem,
        episode_iso as _episode_iso,
        sanitise_name_part as _obs_title,
        trim_to_bytes as _trim_title,
        OBS_NAME_MAX as _OBS_NAME_MAX,
    )


def _record_known_good(episode: str, obs_copy: str) -> str:
    """One report line; never raises -- the episode is already published.

    Only a publish into THE obs folder (``_otr_paths.otr_obs_dir``, not this
    module's patchable ``_obs_dir``) speaks for this machine; a publish into
    any other folder -- a test's own -- leaves the real snapshot alone."""
    try:
        try:
            from ._otr_shared import env_fingerprint
            from ._otr_paths import otr_obs_dir
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            from _otr_shared import env_fingerprint  # type: ignore
            from _otr_paths import otr_obs_dir  # type: ignore
        if not _same_file_path(os.path.dirname(obs_copy), str(otr_obs_dir())):
            return "known-good not recorded (this publish is not in the obs folder)"
        return env_fingerprint.record_known_good(episode)
    except Exception as exc:  # noqa: BLE001 -- reported, never raised
        return "known-good not recorded (%s)" % type(exc).__name__


def _obs_basename(final: str) -> str:
    """The OPERATOR-FACING filename for the published episode.

    THE ARCHIVAL NAME IS NOT THE WATCHING NAME (operator, 2026-09-03).
    Inheriting the archival stem verbatim would make every published episode
    read:

        signal_lost_<title>_<ts>_silent_procgen_blended_captioned_with_credits_final.mp4

    -- and in a file browser every row truncated at the identical point,
    `..._silent_procgen_blended_captioned_wit...`, telling the operator nothing
    about what actually made the episode. Worse, that tail is actively
    misleading: `procgen` is a COMPOSITING stage, and this session read it as
    the render engine and built a whole wrong diagnosis on it before the
    ledgers corrected it.

    So the obs copy is renamed to carry what a viewer is comparing -- the
    episode, then the five choices that produced it:

        <title>_<ts>__<style>__<video>__<image>__<tts>__<bank>_final.mp4
        arms_at_the_ready_20260903_092133__cartoon__wan_ti2v__z_image_turbo__
            indextts2__public_domain_final.mp4

    Episode first (operator's pick) so the folder still sorts by episode and
    keeps its identity; style and video next because those are the axes he
    actually compares, and they survive the truncation on ordinary titles.

    `_final` IS PRESERVED: readers key on that marker to recognise a published
    episode, and the archival copy in `otr/episodes/`
    is deliberately UNTOUCHED -- its suffixes carry pipeline provenance and
    `otr_caption_burn` strips those exact spellings.

    Fails soft to the archival basename: a publish must never die over a name.
    """
    base = os.path.basename(final)
    try:
        stem, ext = os.path.splitext(base)
        for suf in ("_final",):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
        for suf in _PIPELINE_SUFFIXES:
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break

        try:
            from . import _otr_ledger as _OL
        except ImportError:  # pragma: no cover -- flat test imports
            import _otr_ledger as _OL  # type: ignore
        path = _OL.in_flight_ledger_path()
        led = (_OL.load_ledger_safe(path) or {}) if path else {}
        meta = led.get("meta") or {}
        video = led.get("video") or {}

        vid = collections.Counter(
            s.get("engine_id") for s in (video.get("shots") or [])
            if s.get("engine_id"))
        img = collections.Counter()
        for _role, per in ((meta.get("image_engines") or {}).get("by_role")
                           or {}).items():
            for eng, n in (per or {}).items():
                img[eng] += int(n or 0)

        try:
            from ._otr_shared.shortcodes import code_for as _code_for
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            from _otr_shared.shortcodes import code_for as _code_for  # type: ignore

        def _code(dimension, value, fallback="none"):
            """One field: the short code for ``value``, sanitised.

            THERE IS NO `_trim_engine`, DELIBERATELY: stripping a trailing
            `_video`/`_image` (the field position already implies the role)
            would turn a real id into one the shortcode table has never heard
            of, because the table is keyed on the engine id EXACTLY as the
            registry spells it -- `google_omni_video`, `still_motion` -- and
            spell the lane `unk`.
            """
            if not value:
                return fallback
            return _obs_field(_code_for(dimension, str(value)), fallback)

        # The show prefix is constant across every episode, so it buys nothing
        # in a folder of them; the title and timestamp are the identity. The
        # prefix is spelled ONCE, in the ledger, because the ledger's
        # `_published_obs_path` must accept the name written here
        # (PBUG-20260904-06: it demanded the prefix this line strips).
        title = re.sub("^" + re.escape(_SHOW_PREFIX), "", stem)
        # SHORT CODES, four characters (five for the writer), operator ruling
        # 2026-09-07. Spelled in full these five fields put the name at 249 of
        # its 250-unit budget on a ComfyUI Desktop install -- one unit -- and
        # two more dimensions were wanted in it. Coded, all seven fit in 215.
        # The table lives in `_otr_shared/shortcodes.py`; a test reads the live
        # dropdowns and the engine registry so a new engine cannot ship unnamed.
        #
        # The UPSCALER is deliberately absent: it is the eighth dimension the
        # operator asked for, but nothing records it -- a grep of a real ledger
        # finds no `upscal`, `esrgan` or `spandrel` anywhere. Naming a field
        # `unk` on every episode would be noise, and defaulting it to `off`
        # would be a lie on any run that upscaled. Stamping it into the ledger
        # is a provenance fix owed separately.
        fields = [
            _code("visual_style", meta.get("visual_style"), "nostyle"),
            _code("video_lane", vid.most_common(1)[0][0] if vid else None),
            _code("image_gen", img.most_common(1)[0][0] if img else None),
            _code("tts", meta.get("char_voice_engine"), "novoice"),
            _code("source_bank", meta.get("source_bank"), "nobank"),
            _code("llm", meta.get("creative_writing_model"), "nollm"),
            _code("music_gen", meta.get("music_engine"), "nomus"),
        ]
        # MEASURE THE STRING THAT IS ACTUALLY IN THE NAME. The first cut
        # subtracted the RAW title's bytes to size the fixed part, but the name
        # is built from the PROCESSED title, and processing SHRINKS it whenever
        # a run of forbidden characters or whitespace collapses to one
        # separator. That made `fixed` an underestimate and `keep` an
        # overestimate. Measured against the pre-fix formula on the two cases
        # the test now pins: a CJK title with collapsing runs published at 212
        # bytes and a Devanagari one at 202, both against this 150-byte cap --
        # silently, because an oversized name is still a VALID one and the
        # fail-soft `except` below only catches crashes. Found by the Sonnet
        # post-QA, 2026-09-18; the same subtraction pattern pre-dated the byte
        # budget, so it was wrong before in units of codepoints and wrong after
        # in units of bytes.
        #
        # `max(16, ...)` is a FLOOR, not a ceiling guarantee: if the fixed tail
        # alone ever exceeded the cap the name would still overflow. Not
        # reachable through the real short-code table -- worst case with every
        # field on its fallback measures 78 bytes -- and that table has its own
        # length discipline, so the floor stays.
        # THE GLOSS, WHEN THE WRITER MINTED ONE. Two English words plus the
        # identity tail, so the published folder reads in a script the operator
        # can read whatever language the episode is in. `obs_stem` returns ""
        # rather than guessing -- no gloss on the ledger, or an episode id that
        # does not end in the tail the ledger expects -- and then the name below
        # is byte-for-byte the one this function has always written.
        #
        # The iso is passed from the LEDGER, never parsed off the id: a title
        # ending in two English letters is indistinguishable from a language
        # tag, and `..._the_fall_of_it_20260918_190917` would otherwise publish
        # as an ITALIAN episode.
        glossed = _obs_stem(meta.get("obs_title_gloss"), stem,
                            _episode_iso(meta))
        shown = glossed or _obs_title(title, "episode")
        name = "%s__%s_final%s" % (shown, "__".join(fields), ext or ".mp4")
        if len(name.encode("utf-8")) > _OBS_NAME_MAX:
            # ONLY THE TITLE GIVES WAY. The language and time stamp at the end
            # are what make one episode's name differ from the next: trimmed
            # off, a second run with the same title replaces the first one's
            # published file.
            tail = (_identity_tail(title, _episode_iso(meta))
                    or _identity_tail(title))
            head = title[:-len(tail)] if tail else title
            fixed = len(name.encode("utf-8")) - len(shown.encode("utf-8"))
            keep = max(16, _OBS_NAME_MAX - fixed - len(tail.encode("utf-8")))
            shown = _obs_title(_trim_title(head, keep), "episode")
            # `_obs_title` can ADD a byte after the trim -- the `_` it prefixes
            # to a Windows reserved word -- so re-trim the finished string. It
            # is already filesystem-safe, and `_trim_title` still refuses to
            # strand a combining mark.
            if len(shown.encode("utf-8")) > keep:
                shown = _trim_title(shown, keep)
            shown += tail
            name = "%s__%s_final%s" % (shown, "__".join(fields), ext or ".mp4")
        return name
    except Exception as exc:  # noqa: BLE001 -- a publish never dies over a name.
        # BUT IT SAYS SO: a silent fallback here would hide a broken helper (a
        # NameError from a missing import, say) behind a publish that "works"
        # while reverting to the confusing archival name, with no trace
        # anywhere. Every other fallback in this file already logs when it
        # degrades.
        log.warning("[OTR_MasterAudioMux] descriptive obs name failed (%s: %s); "
                    "published under the archival name %s",
                    type(exc).__name__, exc, base)
        return base


class OTRMasterAudioMux:
    """Registered as ``OTR_MasterAudioMux``. Terminal audio mux (V-1: the ONLY
    node that adds audio). ``-c:a copy``, NO ``-shortest``, byte-identical assert."""

    DESCRIPTION = (
        "The terminal publication node that muxes frozen master audio onto the silent video "
        "composite using lossless stream copying. Verifies audio-video duration agreement, "
        "asserts bit-for-bit audio integrity, and copies the completed episode to the OBS "
        "delivery directory when eligible. Connect the silent video and master audio paths, "
        "or adjust declared frame rate and output file paths."
    )

    CATEGORY = "OldTimeRadio/video"
    FUNCTION = "mux"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("final_video_path", "report")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "silent_video_path": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Always-silent composite (OTR_SilentComposite). Audio is added HERE only.",
                }),
                "master_audio_path": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Frozen master mix from OTR_EpisodeAssembler.output_path (the master WAV). Copied with -c:a copy.",
                }),
            },
            "optional": {
                "audio_done": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Audio-done gate (EpisodeAssembler out3). Orders the mux AFTER the audio freezes. Opaque.",
                }),
                "declared_credits_tail_s": ("FLOAT", {
                    "default": 0.0, "forceInput": True,
                    "tooltip": "OTR_CreditsRoll's declared silent-credits tail "
                               "duration. Makes the tail guard credits-aware "
                               "(v <= a + declared + tol); 0 -> the "
                               "OTR_MAX_CREDITS_TAIL_S env ceiling.",
                }),
                "clip_manifest_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Retired: no longer used. Kept so saved workflows still connect; it has no effect on the output.",
                }),
                "fps": ("INT", {
                    "default": 25, "min": 1, "max": 120,
                    "tooltip": "Frame rate declared to the mux for timing "
                               "math. Must match the silent video's real rate "
                               "(the composite's manifest fps); the mux never "
                               "resamples frames.",
                }),
                "output_path": ("STRING", {
                    "default": "",
                    "tooltip": "Final mp4 path. Empty -> <output>/otr/episodes/<stem>_final.mp4.",
                }),
                # THE FOLEY BED'S TWO CONNECTORS (2026-08-26), APPENDED at the
                # end and never inserted (BUG-LOCAL-097).
                #
                # WHY THESE ARE NEW INPUTS RATHER THAN A USE FOR
                # ``clip_manifest_json`` ABOVE -- the operator decided this, and
                # it is not a style preference. That connector is a deliberate
                # tripwire: `tests/test_rip_sfx_bed_guard.py` asserts it is
                # "accepted, hashed, unused" and its docstring says plainly
                # "never invent a use". Driving the mix off it would satisfy the
                # test's strings while making the test's own name and reasoning
                # false. A dedicated input leaves that tripwire meaning exactly
                # what it says, at the cost of one link on a graph that is being
                # edited anyway.
                #
                # BOTH ARE READ, AND BOTH ARE NEEDED. The policy answers "is
                # this a foley route?" -- the SAME question the assembler asked
                # of the SAME JSON, so the WAV's flavour and this node's
                # mix-or-copy decision cannot diverge. The receipts answer
                # "which beats have a bed, and where does it go?". Deciding the
                # route from the receipts alone would copy an un-levelled
                # provisional master whenever a foley role rendered no beats.
                "video_policy_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Video policy JSON from OTR_VideoDirector. Read "
                               "for ONE question: is any role on the LTX 2.5 "
                               "foley lane? If so this node mixes the foley "
                               "bed under the provisional master and performs "
                               "the single delivery loudness pass.",
                }),
                "foley_receipts_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Clip manifest carrying the per-beat foley "
                               "receipts (foley_path / foley_sha256 / start_s). "
                               "The bed the mix is built from. Ignored unless "
                               "video_policy_json names a foley route.",
                }),
                # THE DELIVERY WIRE (2026-09-10), APPENDED at the end and
                # never inserted (BUG-LOCAL-097). A forceInput socket, so it
                # occupies no widgets_values slot.
                #
                # It carries the writer's full ledger JSON, and this node
                # reads exactly ONE thing out of it: does this episode have to
                # PUBLISH to count as delivered? Everything else in the ledger
                # is opaque here. The wire expresses a REQUIREMENT; it is
                # never permission to publish -- the freeze receipt remains
                # the only thing that grants that.
                "script_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Writer ledger JSON (OTR_LedgerScriptWriter "
                               "script_json). Read for ONE question: must this "
                               "episode reach otr/obs to count as delivered? "
                               "A story the listener wrote must, and a miss "
                               "fails the run; every other bank is published "
                               "too, whatever its rights receipt says.",
                }),
            },
        }

    def _default_out(self, silent_video_path: str) -> str:
        episodes_root = _episodes_root()
        stem = _episode_stem(silent_video_path)
        _, out_dir = _inflight_episode_for_stem(stem)

        # OUTPUT HYGIENE (operator directive 2026-06-09): the final lands in
        # the episode's OWN folder under otr/episodes/<ep>/ (the obs copy is
        # the only file outside it). <ep> = the input stem minus the known
        # post-chain suffixes only when no live ledger authority exists. The
        # chain appends OUTERMOST-LAST, so peel in that order. `_captioned` is
        # between credits and the procgen blend on the canonical graph.
        if out_dir is None:
            ep = stem
            for suffix in (
                "_with_credits", "_captioned", "_procgen_blended", "_silent",
            ):
                if ep.endswith(suffix):
                    ep = ep[: -len(suffix)]
            out_dir = episodes_root / ep
        os.makedirs(out_dir, exist_ok=True)
        # PBUG-20260907-01. A plain `os.path.join(out_dir, f"{stem}_final.mp4")`
        # measures 260 units on a ComfyUI Desktop install with a 65-character
        # episode id -- Windows' MAX_PATH is 260 INCLUDING the NUL, so 260
        # already fails, and it fails as FileNotFoundError on a directory that
        # exists.
        #
        # compact_artifact drops only the STAGE suffixes when the ordinary name
        # will not fit, so the deliverable becomes `<id>_final.mp4` (237) and
        # still reduces to the episode id. That reduction is what every
        # name-bound reader downstream relies on: `_obs_basename` strips
        # `_final` and then `_PIPELINE_SUFFIXES`; `_episode_stem` and the strip
        # list just above do the same; and a published episode is recognised
        # by the `_final` marker, which is preserved. PBUG-20260904-06 was
        # exactly a name-bound reader refusing a renamed artifact, so the
        # marker and the id-reduction are both deliberately kept.
        return compact_artifact(str(out_dir), stem, "_final", ".mp4")

    def _publish_to_obs(self, final: str) -> str:
        """OUTPUT HYGIENE (operator directive 2026-06-09): the FINAL playable
        episode mp4 is the deliverable and must land in ``<output>/otr/obs``
        (the folder the OPERATOR watches), not only ``otr/episodes``. Publish a
        copy there LOUDLY; failure to publish is a real error (the deliverable
        gate), not a warning.

        ``OTR_OBS_DIR`` pins the operator-facing obs dir explicitly -- on this
        box the headless server renders into the ComfyUI-Installs tree while
        the operator watches ``Documents\\ComfyUI\\output\\otr\\obs``, so the
        launch recipe sets it (two-tree split, 2026-06-09 operator report)."""
        obs_dir = str(_obs_dir())
        os.makedirs(obs_dir, exist_ok=True)
        dst = os.path.join(obs_dir, _obs_basename(final))
        # PLAYABILITY (operator screenshot 2026-06-09): -c:a copy from the WAV
        # master leaves raw PCM ("ipcm") in the MP4 -- byte-identical but
        # unplayable in standard players (Windows Media Player refuses the
        # audio). The obs deliverable is the WATCHABLE copy: video stream
        # copied untouched, audio encoded AAC-320k. The ARCHIVAL byte-identical
        # PCM final stays in otr/episodes/<ep>/ (mux gate already asserted it
        # against the frozen master; the master itself is never touched).
        fb = _ffmpeg_bin("ffmpeg")
        if not fb:
            # The mux itself refused earlier on the same answer; keep the
            # empty-string contract here too instead of running a literal
            # that fails inside subprocess with a less useful name.
            raise OSError("obs publish: ffmpeg not found (OTR_FFMPEG / PATH)")
        # ENCODE A CANDIDATE, VALIDATE IT, THEN REPLACE (Muse finishing review
        # item 1). Writing `dst` directly left a rejected copy under the
        # published name on any failure below, and a retry over an existing
        # publication destroyed the good copy before its replacement passed.
        # The candidate lives in a SUBFOLDER of obs (same filesystem, so the
        # acceptance is one rename; not in the top-level listing he watches)
        # and carries no `_final` marker, so nothing reads it as published.
        if _same_file_path(dst, final):
            # An operator output_path that IS the published name: the AAC copy
            # would replace the archival PCM final it is made from.
            raise OSError("obs publish: the published name is the archival "
                          "final itself (%s); refusing to replace it" % dst)
        staging = os.path.join(obs_dir, OBS_STAGING_DIRNAME)
        gate = "obs publish"
        candidate = None
        try:
            candidate = _reserve_candidate(dst, staging)
            p = _run([fb, "-y", "-loglevel", "error", "-i", final,
                      "-map", "0:v", "-map", "0:a",
                      "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                      "-ar", "48000", candidate])
            if p.returncode != 0:
                _reject_candidate(candidate, gate, "aac viewing copy failed: %s"
                                  % p.stderr.strip()[:300])

            # THE FILE HE ACTUALLY WATCHES GETS CHECKED LIKE ONE (2026-09-12).
            # Until now this trusted `returncode == 0` alone, while the
            # ARCHIVAL copy proves itself byte-identical by SHA-256 before
            # calling its own write a success. So the weaker check guarded the
            # more important file: ffmpeg can exit 0 having written a truncated
            # or empty container, and the log would still say publish OK, the
            # ledger would record it published, and the operator would open a
            # black screen.
            #
            # obs IS the success signal in this project -- a leg that does not
            # land there did not happen -- so "the bytes exist" is not the same
            # claim as "it plays". Both streams are probed against the source
            # they were copied from, reusing the `_probe_float` already in this
            # file -- all of it against the CANDIDATE, before it may become the
            # published file.
            _size = os.path.getsize(candidate)
            if _size <= 0:
                _reject_candidate(candidate, gate, "the encode wrote a ZERO-BYTE file")
            for _stream, _label in (("v:0", "video"), ("a:0", "audio")):
                _src = _probe_float(final, _stream)
                _got = _probe_float(candidate, _stream)
                # A MISSING stream is refused by name: the container duration
                # of a video-only copy is a plausible number and used to pass.
                if _got == STREAM_MISSING:
                    _reject_candidate(candidate, gate, "the %s stream is MISSING"
                                      % _label)
                if _got < 0:
                    _reject_candidate(candidate, gate, "%s stream does not probe "
                                      "-- the file is not playable" % _label)
                # A tenth of a second of slack: the AAC encoder pads the final
                # frame, so an exact match is the wrong test. Anything beyond
                # that means the copy is short, which is the failure worth
                # catching.
                if _src > 0 and abs(_got - _src) > 0.1:
                    _reject_candidate(candidate, gate, "TRUNCATED: %s is %.2fs "
                                      "but the source is %.2fs"
                                      % (_label, _got, _src))

            _accept_candidate(candidate, dst, gate)
        finally:
            # On every exit -- a raising encode (a timeout) included -- an
            # EMPTY reservation of this invocation goes, and then the staging
            # folder goes whenever it is empty. A kept rejected candidate
            # keeps it. It is never an output.
            if candidate:
                _drop_if_empty(candidate)
            try:
                os.rmdir(staging)
            except OSError:
                pass
        log.warning("[OTR_MasterAudioMux] LOUD publish: final episode -> %s "
                    "(%d bytes; video copy + AAC-320k viewing audio; archival "
                    "PCM byte-identical final: %s)",
                    dst, os.path.getsize(dst), final)
        return dst

    def _stamp_terminal_paths(
        self,
        final_path: str,
        obs_path: "str | None",
        master_audio_path: str,
        episode_stem: str,
    ) -> str:
        """Truthfully stamp all terminal asset pointers in the live ledger.

        The tail chain ends in a credits roll (node 95) and this mux (node 85).
        An earlier tail stage stamped the ledger's final video path at its own
        intermediate output, which left the ledger pointing at a pre-credits /
        pre-mux file.
        This node is the terminal stage, so it owns the archival video, frozen
        master audio, and published OBS pointers together. ``save_ledger_safe``
        validates the published path and synchronizes ``meta.paths.obs_final``.
        Best-effort -- a stamp failure must NEVER block the deliverable, so it is
        caught and reported, never raised. Returns a single report line.

        ``obs_path`` is ``None`` only if no OBS copy was made (a publish that
        raised never reaches here; every finished episode is published since
        2026-10-15). It stamps no OBS pointer then and clears any stale one,
        because a path key on a ledger reads as "the deliverable is there" to
        everything downstream. The archival ``final_video_path`` /
        ``final_audio_path`` are stamped either way.

        ONLY THIS EPISODE'S LEDGER IS WRITTEN (Muse finishing review item 2).
        ``episode_stem`` is the incoming silent video's stem, and the ledger is
        resolved through ``_inflight_episode_for_stem`` -- the same name-
        boundary identity the publication decision uses. The raw in-flight
        path (singleton, or its most-recent-ledger fallback) could name a
        DIFFERENT episode on a legacy, replay or optional-publication run, and
        stamping it overwrote that episode's final pointers and cleared its
        valid OBS claim. A ledger that does not answer for this stem is never
        loaded or saved; the stamp is skipped and says so.
        """
        try:
            try:
                from . import _otr_ledger as _OTRL  # type: ignore
            except ImportError:  # pragma: no cover -- direct-script fallback
                import sys as _sys
                _here = os.path.dirname(os.path.abspath(__file__))
                if _here not in _sys.path:
                    _sys.path.insert(0, _here)
                import _otr_ledger as _OTRL  # type: ignore
            ledger_p, _ = _inflight_episode_for_stem(episode_stem)
            if ledger_p is None:
                return ("terminal path stamp skipped: no in-flight ledger answers "
                        "for this episode (%s); a foreign or absent ledger is "
                        "never written" % episode_stem)
            led = _OTRL.load_ledger_safe(ledger_p)
            if led is None:
                return f"terminal path stamp skipped: could not load {ledger_p.name}"
            try:
                from ._otr_paths import (output_root_for_ledger, relative_output_paths,
                                         to_output_relative)
            except ImportError:  # pragma: no cover -- direct-script fallback
                from _otr_paths import (output_root_for_ledger,  # type: ignore
                                        relative_output_paths, to_output_relative)
            _ep_out_root = output_root_for_ledger(ledger_p)
            _obs_root = _obs_dir()
            led["final_audio_path"] = to_output_relative(
                master_audio_path, output_root=_ep_out_root, obs_root=_obs_root
            )
            led["final_video_path"] = to_output_relative(
                final_path, output_root=_ep_out_root, obs_root=_obs_root
            )
            meta = led.setdefault("meta", {})
            if obs_path is None:
                meta.pop("obs_final_path", None)
                paths = meta.get("paths")
                if isinstance(paths, dict):
                    paths.pop("obs_final", None)
                    paths.pop("obs_dir", None)
            else:
                meta["obs_final_path"] = to_output_relative(
                    obs_path, output_root=_ep_out_root, obs_root=_obs_root
                )
            # Every node that opens a recorded path has run by now, so the record
            # that stays on disk can drop the machine's own folders.
            if _ep_out_root is not None:
                led = relative_output_paths(led, _ep_out_root)
            if not _OTRL.save_ledger_safe(ledger_p, led):
                return f"terminal path stamp failed: save returned False for {ledger_p.name}"
            obs_note = (
                "no obs_final_path (no OBS copy was made)" if obs_path is None
                else f"obs_final_path -> {os.path.basename(str(obs_path))}"
            )
            return (
                f"stamped ledger {ledger_p.name}: final_audio_path -> "
                f"{os.path.basename(str(master_audio_path))}; final_video_path -> "
                f"{os.path.basename(str(final_path))}; {obs_note}"
            )
        except Exception as exc:  # noqa: BLE001 -- best-effort, never blocks the mux
            return f"terminal path stamp failed: {type(exc).__name__}: {exc}"

    def _asset_cleanup(self, silent_video_path: str, final: str,
                       obs_copy: "str | None", intent) -> "tuple[str | None, bool]":
        """ASSET CLEANUP AFTER PUBLISH (row 0b, 2026-09-25).

        Carries out the writer's `asset_cleanup` choice on THIS run's episode
        folder. Returns ``(report_line, final_removed)``; the line is None for
        `off`, which says nothing. Refusals and skipped files are report lines,
        never raises -- the episode is already published. The caller re-raises
        a cancel before it catches anything else.

        Every fact the planner needs is gathered here and judged there
        (``_otr_asset_cleanup.plan_asset_cleanup``):

        * the folder comes ONLY from the in-flight singleton for this stem, the
          same identity check the output path and the publication decision use;
        * the ledger is RE-READ from disk, after the terminal stamp, for the
          mode, the run token and ``meta.obs_final_path``;
        * the wired delivery intent must bind to that ledger -- the comparison
          ``_assert_delivery_binding`` makes for a required delivery, reused
          here without the raise. That token is what makes the ledger
          singleton's mtime fallback harmless: a ledger it wandered to from
          another run cannot carry this run's token.
        """
        try:
            from . import _otr_asset_cleanup as _AC
            from . import _otr_ledger as _OTRL
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            import _otr_asset_cleanup as _AC  # type: ignore
            import _otr_ledger as _OTRL  # type: ignore
        stem = _episode_stem(silent_video_path)
        ledger_path, episode_dir = _inflight_episode_for_stem(stem)
        led = _terminal_ledger(stem)
        meta = (led.get("meta") if isinstance(led, dict) else None) or {}
        mode, note = _AC.mode_from_meta(meta)
        if note:
            log.warning("[OTR_MasterAudioMux] %s", note)
        if mode == "off":
            return None, False
        if not isinstance(intent, dict):
            return ("asset_cleanup %s: refused -- the script_json wire carries "
                    "no delivery intent, so this run cannot be bound to its "
                    "folder; nothing was deleted" % mode), False
        try:
            _assert_delivery_binding(intent, stem)
        except DeliveryContractError as exc:
            return ("asset_cleanup %s: refused -- %s; nothing was deleted"
                    % (mode, exc)), False
        live_intent = meta.get("delivery_intent")
        # AN EPISODE WHOSE RIGHTS RECEIPT DID NOT CLEAR KEEPS ITS LEDGER
        # (operator ruling 2026-10-15). It is published like every other
        # episode, but the ledger carries the stamped receipt -- the only
        # durable record of why -- so the cleanup deletes everything else and
        # leaves that one file. If the ledger cannot be named safely, nothing
        # is deleted: a cleanup must never lose the record it was told to keep.
        keep_paths: list = []
        if not _publication_decision(silent_video_path).publishable:
            if ledger_path is None or not os.path.isfile(ledger_path):
                return ("asset_cleanup %s: refused -- the rights receipt did not "
                        "clear and its ledger cannot be located, so nothing was "
                        "deleted" % mode), False
            keep_paths = [ledger_path]
        try:
            from ._otr_paths import (output_root_for_ledger, relative_output_paths,
                                     resolve_output_relative)
        except ImportError:  # pragma: no cover -- flat (sys.path) test import
            from _otr_paths import (output_root_for_ledger,  # type: ignore
                                    relative_output_paths, resolve_output_relative)
        _cleanup_obs_dir = _obs_dir()
        _cleanup_out_root = output_root_for_ledger(ledger_path) if ledger_path is not None else None
        _resolved_ledger_obs = resolve_output_relative(
            meta.get("obs_final_path"),
            output_root=_cleanup_out_root,
            obs_root=_cleanup_obs_dir,
        )
        delete, keep, refusal = _AC.plan_asset_cleanup(
            episode_dir, mode,
            episodes_root=_episodes_root(),
            obs_copy=obs_copy,
            video_paths=(silent_video_path, final),
            obs_dir=_cleanup_obs_dir,
            wire_token=intent.get("delivery_token"),
            ledger_token=(live_intent.get("delivery_token")
                          if isinstance(live_intent, dict) else None),
            ledger_obs_path=_resolved_ledger_obs,
            keep_paths=keep_paths,
        )
        if refusal:
            return ("asset_cleanup %s: refused -- %s; nothing was deleted"
                    % (mode, refusal)), False

        def _write_receipt(receipt: dict) -> bool:
            # Never creates a ledger: after `full` the file is gone and the
            # answer is simply False.
            if ledger_path is None or not os.path.isfile(ledger_path):
                return False
            current = _OTRL.load_ledger_safe(ledger_path)
            if not isinstance(current, dict):
                return False
            # Written after the last save made the record's paths relative.
            if _cleanup_out_root is not None:
                receipt = relative_output_paths(receipt, _cleanup_out_root)
            current.setdefault("meta", {})["asset_cleanup_receipt"] = receipt
            return bool(_OTRL.save_ledger_safe(ledger_path, current))

        line = _AC.execute_asset_cleanup(
            mode, episode_dir, delete, keep,
            write_receipt=_write_receipt, obs_copy=str(obs_copy or ""))
        return line, not os.path.exists(final)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Cache key: the manifest, the EPISODE, and its publication verdict.

        THE KEY MUST NOT BE THE MANIFEST ALONE, OR IT REUSES A PUBLISHED RESULT
        FOR A DIFFERENT EPISODE. ``clip_manifest_json`` is a RETIRED connector
        that feeds nothing, so two runs with the same manifest would look
        identical to ComfyUI's cache even when they are different episodes with
        different rights. A cached node does not execute, so a mux that does
        not execute cannot publish or report: the earlier run's output and
        report line would stand in for this episode's.

        Episode identity closes the cross-episode half; the eligibility digest
        closes the same-episode half, so re-freezing an episode after its rights
        record changes re-runs the mux rather than serving the old verdict.

        THE DIGEST IS READ FROM DISK, AND THAT IS SAFE IN THE ONE DIRECTION
        THAT MATTERS. If the ledger is not yet written when ComfyUI computes
        the key, the digest is empty and the key simply differs from the next
        run's -- which re-executes the node. The failure direction is "run
        again", never "serve a cached publish", so a missing receipt can cost a
        remux and can never leak an unpublishable episode.

        Returns a SHA-256 hex string, not ``hash()``. Python salts string
        hashing per interpreter, so ``hash()`` would change the key at every
        server boot -- harmless while nothing depended on it, wrong the moment
        it gates a deliverable.
        """
        manifest = str(kwargs.get("clip_manifest_json") or "")
        stem = _episode_stem(str(kwargs.get("silent_video_path") or ""))
        # THE FOLEY BED IS PART OF THE OUTPUT, SO IT IS PART OF THE KEY. Two
        # runs whose manifests match STRING-for-string can still owe different
        # masters: a re-render writes new bytes to the same stem paths, and the
        # provisional master WAV is rewritten at a fixed name every episode. A
        # key that hashed only the JSON would serve the first run's mix for the
        # second run's audio -- a cached node does not execute, and a mux that
        # does not execute cannot re-mix.
        #
        # Both digests are best-effort by design: a file not yet on disk hashes
        # to "", which makes the key DIFFER from the next run's and re-executes.
        # The failure direction is "mux again", never "serve a stale mix".
        foley_key = "\x1f".join([
            str(kwargs.get("video_policy_json") or ""),
            _foley_receipt_digest(str(kwargs.get("foley_receipts_json") or "")),
            _quiet_file_sha256(str(kwargs.get("master_audio_path") or "")),
        ])
        _, episode_dir = _inflight_episode_for_stem(stem)
        episode_id = episode_dir.name if episode_dir is not None else ""
        decision = _publication_decision(str(kwargs.get("silent_video_path") or ""))
        # The REASON rides in the key as well as the digest: a blocked decision
        # has no digest (there is no receipt to hash), and two different
        # blocking reasons must not collide into one cache entry.
        # THE DELIVERY CONTRACT IS PART OF THE OUTPUT, SO IT IS PART OF THE KEY.
        #
        # And so is the PUBLISHED FILE ITSELF, when one is required. A cached
        # node does not execute, and a mux that does not execute cannot
        # publish -- so an episode whose obs file was deleted or moved after a
        # successful run would otherwise serve that run's cached success
        # forever, with the deliverable gone. Fingerprinting the file the
        # ledger names makes its disappearance change the key and re-run the
        # node.
        #
        # Read-only and best-effort, in the safe direction: anything
        # unreadable hashes to "missing", which DIFFERS from a successful
        # run's key and re-executes. The failure mode is "mux again", never
        # "serve a vanished episode".
        delivery_key = _quiet_sha256_text(str(kwargs.get("script_json") or ""))
        published_key = "n/a"
        try:
            intent = _delivery_intent(kwargs.get("script_json"))
            if intent and intent["publication_required"]:
                led = _assert_delivery_binding(intent, stem)
                obs = str(((led.get("meta") or {}) if isinstance(led, dict)
                           else {}).get("obs_final_path") or "")
                # THE LEDGER IS DATA ON DISK, NOT A TRUSTED PATH (registry
                # review, 2026-11-29): an edited ledger -- a UNC value
                # included -- would otherwise make this fingerprint stat any
                # path it names. Confined first; the path that is statted is
                # the path that was proven, and "" reads as "missing", which
                # re-runs the node.
                try:
                    from ._otr_paths import (
                        confined_or_empty,
                        output_root_for_ledger,
                        resolve_output_relative,
                    )
                except ImportError:  # pragma: no cover -- flat (sys.path) load
                    from _otr_paths import (  # type: ignore
                        confined_or_empty,
                        output_root_for_ledger,
                        resolve_output_relative,
                    )
                _led_p, _ = _inflight_episode_for_stem(stem)
                _led_out = output_root_for_ledger(_led_p) if _led_p is not None else None
                obs = resolve_output_relative(
                    obs, output_root=_led_out, obs_root=_obs_dir()
                ) if obs else ""
                obs = confined_or_empty(obs) if obs else ""
                if obs and os.path.isfile(obs):
                    st = os.stat(obs)
                    published_key = "%s|%d|%d" % (obs, st.st_size, st.st_mtime_ns)
                else:
                    published_key = "missing"
        except Exception:  # noqa: BLE001 -- a cache key may never raise
            published_key = "missing"
        parts = (manifest, stem, episode_id, decision.reason,
                 "1" if decision.publishable else "0", decision.digest,
                 foley_key, delivery_key, published_key)
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    @_releases_cloud_prompt
    def mux(self, silent_video_path, master_audio_path, audio_done="",
            declared_credits_tail_s=0.0, clip_manifest_json="", fps=25,
            output_path="", video_policy_json="",
            foley_receipts_json="", script_json=None):
        # ``clip_manifest_json`` is a RETIRED connector: still wired on the
        # canonical graph and hashed by IS_CHANGED, but it feeds nothing.
        # B1 (2026-09-04): an `ffmpeg` widget value is UNTRUSTED /prompt input,
        # not operator intent (a widget value could reach argv[0] over an
        # unauthenticated /prompt request). The node declares no such widget, so
        # ComfyUI never passes the field and the channel is closed rather than
        # sanitised; everything below sees "" for this name. OTR_FFMPEG is the
        # one way to pin a build.
        ffmpeg = ""
        # READ THE DELIVERY CONTRACT FIRST, BEFORE ANY WORK. A wire that is
        # connected but unreadable is a wiring fault, and learning that after
        # a ten-minute mux helps nobody.
        _intent = _delivery_intent(script_json)
        _must_publish = bool(_intent and _intent.get("publication_required"))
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
        reject_remote_paths(silent_video_path=silent_video_path, master_audio_path=master_audio_path,
                             output_path=output_path)
        # THE READS ARE CONFINED TOO (2026-10-18), before any probe: registry
        # review flagged "arbitrary-file-read" -- ffprobe/ffmpeg and the WAV
        # reader opened whatever path the workflow named.
        silent_video_path = confine_to_read_roots(silent_video_path, "silent_video_path")
        master_audio_path = confine_to_read_roots(master_audio_path, "master_audio_path")
        if _must_publish:
            _assert_delivery_binding(_intent, _episode_stem(silent_video_path))
        master_audio_path = confine_to_read_roots(
            _reresolve_master_audio(master_audio_path), "master_audio_path")
        # THE RIGHTS RECEIPT IS ADVISORY, NEVER A GATE (operator ruling
        # 2026-10-15: "always have the episode in otr/obs regardless of
        # rights"). The verdict is still read and still reported, so an episode
        # whose source did not clear says so in the log, the report and the
        # ledger's own receipt -- but it no longer decides whether the episode
        # reaches the folder the operator watches. otr/obs is the success
        # signal; an episode that is not there did not finish.
        decision = _publication_decision(silent_video_path)
        out = output_path.strip() or self._default_out(silent_video_path)
        # AND THE SETTLED DESTINATION MUST LAND IN THE OUTPUT TREE
        # (2026-09-05). Checked HERE, on the final `out`, because the obs rule
        # above may REPLACE a caller's `output_path` -- confining the widget at
        # the top of the method would refuse a value this call never uses.
        # `_is_inside_obs_dir` is a DENY-list for one folder, a publication
        # rule; it was never containment, and every other local absolute path
        # reached `ffmpeg -y` verbatim. The permitted roots include the
        # operator's own `$OTR_OBS_DIR`, so the split above is unchanged.
        confine_to_output_tree(out, "output_path")
        # THE FOLEY BED, MIXED BEFORE THE COPY AND NEVER INSIDE IT
        # (2026-08-26). ``mux_master_audio`` below is UNCHANGED: it still
        # copies with ``-c:a copy`` and still asserts the muxed audio's PCM
        # SHA against the file it was handed. What changes on a foley route is
        # only WHICH file that is -- a new, durable, fully levelled
        # ``<ep>_master_foley.wav`` rather than the provisional master the
        # assembler wrote. The copy discipline is intact; the identity target
        # moved. ffmpeg never mixes anything.
        foley_report = []
        try:
            # INSIDE the try, so a foley failure takes the SAME terminal path
            # every other failure here takes. This node is the publication
            # boundary: an episode whose bed cannot be mixed is a failed
            # render, not an episode that quietly ships the un-levelled
            # provisional master with 20% of its loudness missing.
            # TWO SOURCES FOR ONE DECISION, AND EITHER ONE IS ENOUGH. The
            # POLICY says this episode's roles rendered foley; the STAMP says
            # the WAV on disk has not been levelled yet. They agree on every
            # graph that is wired correctly -- and when they do not, taking the
            # OR is what stops an un-levelled episode shipping silently.
            #
            # No separate "level only" branch is needed for the stamp-only
            # case: a foley master compiled from ZERO stems is
            # `master * <some constant> + silence`, and a pure scale followed
            # by normalise-to-target is exactly normalise-to-target -- so the
            # constant cannot reach the deliverable whatever it happens to be.
            #
            # THE CONSTANT IS DELIBERATELY NOT NAMED HERE. An earlier draft of
            # this comment asserted 0.80, which was true when the master gain
            # was one fixed number and became false the moment mime made it
            # depend on which lanes the episode carries: on the stamp-only path
            # there is no foley lane in the policy and no bearing row, so
            # `global_master_gain` is 1.0, not 0.80. The invariance is the
            # load-bearing part of this argument; the value never was.
            if (_foley_route(video_policy_json)
                    or _master_wav_owes_a_delivery_gain(master_audio_path)):
                master_audio_path, foley_report = _compile_foley_master(
                    master_audio_path, foley_receipts_json, int(fps),
                    video_policy_json)
            final, report = mux_master_audio(
                silent_video_path, master_audio_path, out, ffmpeg=ffmpeg, fps=int(fps),
                declared_credits_tail_s=float(declared_credits_tail_s or 0.0),
            )
            report.extend(foley_report)
            # EVERY FINISHED EPISODE IS PUBLISHED (operator ruling 2026-10-15).
            # The archival final above is finished work; the OBS copy is the
            # deliverable the operator reads success from. A rights receipt that
            # did not clear is REPORTED -- loudly, in the log and in the report
            # line -- and recorded on the ledger by the freeze, but it does not
            # withhold the copy.
            # A Cancel set during the mux or its PCM proof is honoured BEFORE
            # anything reaches the watch folder (Muse finishing review item 3).
            # Comfy's own exception propagates untouched.
            _poll_interrupt()
            obs_copy = self._publish_to_obs(final)
            if decision.publishable:
                report.append("obs_publish OK -> " + obs_copy)
            else:
                report.append(
                    "obs_publish OK -> %s (rights receipt did not clear: %s -- "
                    "published anyway, operator ruling 2026-10-15)"
                    % (obs_copy, decision.summary()))
                log.warning(
                    "[OTR_MasterAudioMux] rights receipt did not clear (%s); "
                    "published to OBS anyway -> %s",
                    decision.summary(), obs_copy,
                )
            # N2 (truthful ledger): this terminal node restamps
            # final_video_path over the pre-credits/pre-mux video it is handed.
            report.append(self._stamp_terminal_paths(
                final, obs_copy, master_audio_path,
                _episode_stem(silent_video_path)))
            # THE REQUIRED-DELIVERY GATE. Only after the stamp above, because
            # what it checks is the state the stamp leaves on disk.
            #
            # Checked STRUCTURALLY, not by reading the report line:
            # `_stamp_terminal_paths` is best-effort by contract -- it catches
            # everything and always returns prose -- so trusting its return
            # value would let a silent stamp failure pass as a delivery.
            if _must_publish:
                if not obs_copy or not os.path.isfile(obs_copy):
                    raise DeliveryContractError(
                        "OTR_MasterAudioMux: this story had to be published "
                        "and no file is at the published path (%r)."
                        % (obs_copy or ""))
                _led = _assert_delivery_binding(_intent, _episode_stem(silent_video_path))
                _stamped = str(((_led.get("meta") or {}) if isinstance(_led, dict)
                                else {}).get("obs_final_path") or "")
                try:
                    from ._otr_paths import output_root_for_ledger, resolve_output_relative
                except ImportError:  # pragma: no cover -- flat (sys.path) load
                    from _otr_paths import output_root_for_ledger, resolve_output_relative  # type: ignore
                _deliv_lp, _ = _inflight_episode_for_stem(_episode_stem(silent_video_path))
                _deliv_out = output_root_for_ledger(_deliv_lp) if _deliv_lp is not None else None
                _stamped_resolved = resolve_output_relative(
                    _stamped, output_root=_deliv_out, obs_root=_obs_dir()
                ) if _stamped else ""
                if not _same_file_path(_stamped_resolved, obs_copy):
                    raise DeliveryContractError(
                        "OTR_MasterAudioMux: the published file is at %s but "
                        "the episode records %r, so the delivery is not "
                        "recorded where every later reader looks."
                        % (obs_copy, _stamped))
                report.append("delivery OK -- required publication verified "
                              "on disk and on the ledger")
            # THE KNOWN-GOOD ENVIRONMENT (CreatorOS row 2.2): the episode is in
            # otr/obs and, where it had to be, the delivery gate above passed,
            # so what this process runs on is this machine's known-good, for
            # scripts/otr_env_drift.py. Recorded here, not by a runner
            # afterwards: the asset cleanup below can delete the episode's
            # ledger, and only this process knows its own environment.
            report.append(_record_known_good(_episode_stem(silent_video_path), obs_copy))
            # OH-3 (output-tree contract 2026-06-11): post-publish janitor
            # pass over episodes/_shared/tmp -- fully fail-soft (PD1, never
            # blocks the mux). One of the two sanctioned auto-deletes; the
            # other is the asset cleanup below. A pending Cancel is honoured
            # FIRST, outside the fail-soft block (the publication above stays
            # exactly as it landed).
            _poll_interrupt()
            try:
                from ._otr_janitor import sweep_shared_tmp
                _jrep = sweep_shared_tmp()
                if _jrep.deleted:
                    report.append("janitor: swept %d stale tmp entr%s"
                                  % (len(_jrep.deleted),
                                     "y" if len(_jrep.deleted) == 1
                                     else "ies"))
            except Exception as _jexc:  # noqa: BLE001 -- PD1
                log.info("[OTR_MasterAudioMux] janitor sweep skipped: %s",
                         _jexc)
            # THE PREVIEW BEFORE THE CLEANUP. Its poster frame is extracted
            # from the archival `final`, which `partial` and `full` delete.
            ui = _canvas_preview(final, obs_copy)
            # A Cancel set while the preview ran stops the deletions below.
            _poll_interrupt()
            # ASSET CLEANUP AFTER PUBLISH (row 0b) -- THE LAST STEP, after the
            # publish, the ledger stamp, the required-delivery gate and the
            # janitor. The episode is already delivered, so nothing here may
            # fail it: everything is a report line. On the current runtime
            # (ComfyUI 0.46) a Cancel is InterruptProcessingException, a
            # BaseException, so the `except Exception` below does not catch
            # it; older builds derived it from Exception (see _poll_interrupt).
            final_removed = False
            try:
                _cleanup_line, final_removed = self._asset_cleanup(
                    silent_video_path, final, obs_copy, _intent)
                if _cleanup_line:
                    report.append(_cleanup_line)
            except Exception as _cexc:  # noqa: BLE001 -- the episode is published
                report.append("asset_cleanup skipped: %s: %s"
                              % (type(_cexc).__name__, _cexc))
            if final_removed:
                # Never print a removed archival path as if it were there: the
                # published copy is the surviving deliverable.
                ui.setdefault("text", []).append(
                    "archival copy removed by asset_cleanup; the published "
                    "copy above is the deliverable")
        except (ValueError, OSError) as exc:
            # FAIL THE RUN. This node is TERMINAL -- it muxes the master audio
            # and PUBLISHES the episode to obs. If it cannot, there IS no
            # episode, and a render with no episode is a FAILED render.
            #
            # Swallowing the exception and RETURNING an empty path plus an
            # "error: ..." report string would silently neutralize EVERY
            # fail-closed gate in mux_master_audio() -- missing ffmpeg, missing
            # silent video, missing master audio, the duration drift guard, the
            # audio-SHA identity check. All of them raise ValueError BY DESIGN
            # (the docstring: "raises ValueError on any gate failure (never
            # produces a silently-wrong episode)"; one arm is even commented
            # "never mask the fail-closed path"). Catching them here would mask
            # all of them: the graph completes, ComfyUI logs "Prompt executed",
            # the harness records RESULT SUCCESS -- and no file exists (a
            # phantom episode). The operator's standing law: confirm the asset
            # on disk -- API success is not proof. A node that cannot fail
            # cannot be trusted, and a guard that cannot abort is not a guard.
            log.error("[OTR_MasterAudioMux] FAILED -- no episode published: %s", exc)
            raise
        for line in report:
            log.info("[OTR_MasterAudioMux] %s", line)
        # The canvas gets a frame and the path. `otr_video_render_batch` already
        # returns this shape; ComfyUI unwraps "result" and draws "ui". When the
        # asset cleanup removed the archival final, the output names the
        # published copy -- the file that still exists.
        delivered = obs_copy if (final_removed and obs_copy) else final
        return {"ui": ui,
                "result": (delivered,
                           _redact_paths("OTR_MasterAudioMux OK -> " + delivered + "\n"
                                         + "\n".join(report)))}


__all__ = ["OTRMasterAudioMux", "mux_master_audio", "audio_pcm_sha",
           "_reresolve_master_audio"]
