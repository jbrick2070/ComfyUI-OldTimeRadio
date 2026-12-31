r"""
Scene Sequencer + Episode Assembler - Assemble the Radio Show Audio
====================================================================

Two nodes:
  1. SceneSequencer - Sequences the supplied character and announcer
     clips against the ledger's dialogue lines: resamples each clip to
     the 48 kHz scene rate, levels the dialogue, lays the clips end to
     end, and writes each line's durable scene-audio position back to
     the ledger. It generates no speech and adds no room tone or other
     bed; music lines pass through untouched.

  2. EpisodeAssembler - Combines the supplied scene bus with the music
     cues (opening / closing / interstitial), sets the delivery level,
     and writes the master WAV.

These nodes consume the L3 ledger produced by LedgerScriptWriter and
emitted via the FreezeCascade.script_json fanout.

v1.0  2026-04-04  Jeffrey Brick
v2.0  2026-05-13  voice-path-cleanbreak S23.4 (docstring scrub)
v2.1  2026-09-10  clean audio: the automatic room-tone bed is retired
"""

import json
import hashlib
import logging
import math
import os
import re

import numpy as np
import torch

from .story_orchestrator import _runtime_log

try:
    from ._otr_shared import env as otr_env
    from ._otr_shared.node_progress import NodeProgress
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
    from _otr_shared.node_progress import NodeProgress  # type: ignore

log = logging.getLogger("OTR")


def _replay_master_audio(meta):
    """The frozen master, as an AUDIO batch, for a canonical replay.

    PBUG-20260903-02. The pass-through passes the REAL AUDIO through: the
    procgen visualizer renders ``len(audio) / sample_rate`` frames from THIS
    wire, so a one-second placeholder would make a 1.00-second overlay. That
    was the bug: an 85.7-second episode was cut to one second of picture
    downstream and still published green with `obs_publish OK`. Every
    downstream consumer -- the enhance
    chain, the visualizer, anything that measures duration -- then sees exactly
    what a normal run sees, because it IS what a normal run produced.

    Falls back, loudly and in this order: silence of the master's true LENGTH
    (read from the WAV header, which costs nothing and keeps every duration
    correct even if the samples cannot be read), then a one-second batch.
    A fallback is named in the returned note so the leg log says which ran.
    """
    import torch as _torch

    def _silence(seconds, rate=48000):
        n = max(int(round(float(seconds) * rate)), 1)
        return {"waveform": _torch.zeros(1, 2, n, dtype=_torch.float32),
                "sample_rate": rate}

    bundle = str((meta or {}).get("replay_from") or "").strip()
    rel = str((meta or {}).get("replay_master_audio") or "").strip()
    # THE BUNDLE COMES FROM THE WIRE, SO REFUSE A REMOTE ONE BEFORE THE STAT
    # (2026-09-05). `meta` is parsed from the `script_json` workflow STRING, so
    # statting the join below unguarded would let a UNC `replay_from` make this
    # machine authenticate to the host the workflow named. A refusal takes the
    # same loud fallback the missing-file case already takes.
    try:
        from ._otr_paths import is_remote_path as _is_remote_bundle
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import is_remote_path as _is_remote_bundle  # type: ignore
    if bundle and _is_remote_bundle(bundle):
        log.warning("[SceneSequencer] REPLAY: replay_from %r is a remote path; "
                    "refusing to read it, falling back to a one-second batch", bundle)
        return _silence(1.0), "remote replay_from refused; 1s fallback"
    if not bundle or not rel:
        log.warning("[SceneSequencer] REPLAY: the meta names no master audio "
                    "(replay_from=%r, replay_master_audio=%r); falling back to "
                    "a one-second batch, which will shorten anything that "
                    "measures this wire", bundle, rel)
        return _silence(1.0), "no master named; 1s fallback"

    path = os.path.join(bundle, *rel.split("/"))
    # AND NOTHING OUTSIDE THE APPROVED FOLDERS (2026-10-18): registry review
    # flagged "arbitrary-file-read, path-traversal" -- the master must lie in a
    # read root and inside its own bundle ("../" or a link out is refused).
    try:
        from ._otr_paths import is_readable_in_roots as _readable
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import is_readable_in_roots as _readable  # type: ignore
    if not (_readable(bundle) and _readable(path, roots=[bundle])):
        log.warning("[SceneSequencer] REPLAY: the frozen master %r is outside the "
                    "approved folders; refusing to read it, falling back to a "
                    "one-second batch", path)
        return _silence(1.0), "replay master outside the approved folders; 1s fallback"
    if not os.path.isfile(path):
        log.warning("[SceneSequencer] REPLAY: frozen master not found at %s; "
                    "falling back to a one-second batch", path)
        return _silence(1.0), "master missing; 1s fallback"

    try:
        audio, note = wav_file_as_audio(path)
    except Exception as exc:  # noqa: BLE001 -- an unreadable master is not fatal
        log.warning("[SceneSequencer] REPLAY: cannot read the frozen master "
                    "%s (%s); falling back to a one-second batch", path, exc)
        return _silence(1.0), "master unreadable; 1s fallback"
    log.info("[SceneSequencer] REPLAY: %s from %s", note, path)
    return audio, note


def wav_file_as_audio(path):
    """A 16-bit PCM WAV on disk as a ComfyUI AUDIO batch. Stdlib only.

    NOT torchaudio, and that is the point (PBUG-20260903-03). On this stack
    `torchaudio.load` raises `ImportError: TorchCodec is required for
    load_with_torchcodec` -- torchaudio 2.10 moved decoding to torchcodec, which
    is not installed -- so every caller that wrapped it in a bare
    ``except Exception`` fell through to a placeholder without saying so.

    Returns ``(audio_dict, note)``. Raises only on a genuinely unreadable file;
    an unsupported sample width returns silence of the file's TRUE LENGTH,
    because length is the property downstream consumers actually measure.
    """
    import wave as _wave
    import numpy as _np
    import torch as _torch

    with _wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        width = fh.getsampwidth()
        rate = fh.getframerate()
        frames = fh.getnframes()
        raw = fh.readframes(frames)

    seconds = (float(frames) / float(rate)) if rate else 0.0
    if width != 2:
        log.warning("[OTR] %s is %d-bit, not 16; using silence of its true "
                    "length (%.2fs) so nothing downstream is truncated",
                    path, width * 8, seconds)
        n = max(int(round(seconds * (rate or 48000))), 1)
        return ({"waveform": _torch.zeros(1, 2, n, dtype=_torch.float32),
                 "sample_rate": rate or 48000},
                "%.2fs silence (unsupported %d-bit)" % (seconds, width * 8))

    samples = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).T
    else:
        samples = _np.stack([samples, samples])
    if samples.shape[0] == 1:
        samples = _np.repeat(samples, 2, axis=0)
    elif samples.shape[0] > 2:
        samples = samples[:2]
    wave_t = _torch.from_numpy(_np.ascontiguousarray(samples)).unsqueeze(0)
    return ({"waveform": wave_t.to(_torch.float32), "sample_rate": rate},
            "frozen master %.2fs @ %dHz, %d ch" % (seconds, rate, channels))


def _sha256_file(path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 for an on-disk asset.

    Master WAVs can be hundreds of megabytes; byte identity must not require a
    second full-file allocation. The file is read only after ``wave.close`` has
    finalized its header, so this digest names the exact bytes video slicing
    and the terminal mux consume.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(max(1, int(chunk_bytes)))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _stamp_master_audio_identity(ledger: dict, master_sha256: str) -> None:
    """Stamp the frozen master-byte identity into its owned ledger section."""
    sha = str(master_sha256 or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", sha) is None:
        raise ValueError("master audio sha256 must be 64 lowercase hex chars")
    audio = ledger.setdefault("audio", {})
    if not isinstance(audio, dict):
        raise TypeError("ledger.audio must be a dict")
    audio["master_audio_sha256"] = sha
    audio["ledger_frozen"] = True


#: What the master WAV on disk actually IS. Stamped by the assembler on EVERY
#: episode, read by ``OTR_MasterAudioMux``. See :func:`_stamp_master_wav_flavour`.
MASTER_WAV_DELIVERY_LEVELLED = "delivery_levelled"
MASTER_WAV_PRE_LOUDNESS = "pre_loudness"


def _stamp_master_wav_flavour(ledger: dict, flavour: str) -> None:
    """Record whether the master WAV still owes its delivery loudness pass.

    THE STAMP IS A FACT ABOUT THE BYTES ON DISK; THE POLICY IS AN INFERENCE
    ABOUT THAT FACT. Both this node and ``OTR_MasterAudioMux`` read the same
    ``video_policy_json`` off the same OTR_VideoDirector output, so they
    normally agree -- but a hand-edited graph that wires the policy to one and
    not the other has two possible outcomes and only one is benign:

    * assembler LEVELLED, mux mixes and levels -> the fixed foley/master
      balance (0.50/0.50 since the 2026-08-29 ruling) is
      struck against an already-levelled master. The delivery level is still
      correct, because ``_master_loudness`` normalises TO a target rather than
      applying a relative boost.
    * assembler PRE-LOUDNESS, mux copies -> the episode ships roughly 4 dB
      off, which is the exact error the -14 LUFS target was measured to fix,
      and nothing anywhere says so.

    This stamp exists for the second one: the mux takes the delivery gain
    whenever it reads ``pre_loudness`` here, whatever it concluded from the
    policy.

    STAMPED ON EVERY ROUTE, not only the foley one. A stamp that appeared only
    sometimes could not be trusted when absent, because absence would mean both
    "already levelled" and "written by a build that predates the stamp".
    """
    audio = ledger.setdefault("audio", {})
    if not isinstance(audio, dict):
        raise TypeError("ledger.audio must be a dict")
    audio["master_wav_flavour"] = str(flavour)


def _scene_shift_samples(segments, opening_present: bool,
                         xfade_samples: int) -> int:
    """Where the scene audio starts in the master mix, in samples.

    ``segments`` is the assembler's ordered list -- opening theme (when
    present), scene, closing theme -- and each segment before the scene loses
    one crossfade to the overlap. The interstitial mix and the ledger's
    scene-to-master shift both read this ONE function, so a cue's stamped
    position and the samples it was mixed into cannot drift apart.
    """
    scene_idx = 1 if opening_present else 0
    shift = sum(int(seg.shape[-1]) for seg in segments[:scene_idx])
    if scene_idx > 0:
        shift = max(0, shift - int(xfade_samples) * scene_idx)
    return shift


def _reconcile_active_music_manifest(manifest: dict | None, *, source: str):
    """Persist manifest-backed ``music[]`` rows before timeline mutation.

    Legacy banks author music sentinels but no ``music[]`` array.  The rendered
    cue manifest is therefore the first complete cue authority.  Reconcile it
    into the active ledger before either audio consumer writes timing, while an
    authored-row identity mismatch remains a loud terminal error.
    """
    if manifest is None:
        return None
    from . import _otr_cue_manifest as _CM
    from . import _otr_ledger as _OTRL

    ledger_path = _OTRL.in_flight_ledger_path()
    if ledger_path is None:
        return None
    ledger = _OTRL.load_ledger_safe(ledger_path)
    if not isinstance(ledger, dict):
        return None
    receipt = _CM.reconcile_ledger_music(ledger, manifest, allow_create=True)
    _OTRL.save_ledger_safe(ledger_path, ledger)
    log.info(
        "[%s] cue-manifest ledger reconciliation: matched=%d created=%d "
        "paths=%d total=%d",
        source,
        receipt["matched"], receipt["created"],
        receipt["paths_updated"], receipt["total"],
    )
    return receipt


# -----------------------------------------------------------------------------
# LOG CLEANUP - suppress urllib3/httpx cache-check spam from HuggingFace
# -----------------------------------------------------------------------------
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub.file_download").setLevel(logging.WARNING)


def _floor_span_lengths(audio_input, n_rows, n_samples, sr) -> dict:
    """``{row: samples}`` for the floored voice lines a bus marks.

    A floored line is silence of its line's planned length, and the batch
    padding is silence too, so the trim below cannot tell them apart -- it cut
    every floor to 100 samples and the lines after it started early (plan
    item 6, 2026-10-14). The voice node marks each floor's exact span
    (``_otr_voice_node_common.FLOOR_SPANS_KEY``); this keeps it. A marker that
    does not fit this bus -- wrong rate, an index or length out of bounds, a
    duplicate row -- is ignored WHOLE with a warning, and every row falls back
    to the old trim: a bad marker must never fail the episode."""
    spans = (audio_input.get("floor_spans")
             if isinstance(audio_input, dict) else None)
    if not spans:
        return {}
    out = {}
    try:
        for span in spans:
            index = span["index"]
            samples = span["samples"]
            rate = span["sample_rate"]
            if (type(index) is not int or type(samples) is not int
                    or type(rate) is not int or int(rate) != int(sr)
                    or not 0 <= index < n_rows or not 0 < samples <= n_samples
                    or index in out):
                raise ValueError("span %r does not fit a %d-row bus of %d "
                                 "samples at %s Hz" % (span, n_rows, n_samples, sr))
            out[index] = samples
    except Exception as exc:  # noqa: BLE001 -- a bad marker never fails a run
        log.warning("[SceneSequencer] ignoring the voice-floor marker (%s); "
                    "floored lines fall back to the trailing-silence trim", exc)
        return {}
    log.info("[SceneSequencer] keeping %d floored line(s) at their planned "
             "length: %s", len(out),
             ", ".join(str(s.get("line_id") or s.get("index")) for s in spans))
    return out


def _match_cue_channels(cue_wf, channels):
    """Widen a ``[B, C, T]`` cue to ``channels`` by repeating its first
    channel, the rule the bookend themes already follow. A cue that already
    has enough channels is returned untouched (a stereo cue keeps its own
    left and right)."""
    while int(cue_wf.shape[1]) < int(channels):
        cue_wf = torch.cat([cue_wf, cue_wf[:, :1, :]], dim=1)
    return cue_wf


def _trim_trailing_silence(clip_np, threshold=1e-4, min_samples=100):
    """Strip trailing zero-padding from a 1-D float32 numpy array.

    ComfyUI batched AUDIO tensors are zero-padded to uniform length.
    This removes the silent tail so dialogue clips don't insert
    unnatural dead air in the assembled episode.

    Keeps at least `min_samples` to avoid returning an empty array
    for genuinely quiet clips.
    """
    abs_amp = np.abs(clip_np)
    # Find last sample above noise floor
    above = np.where(abs_amp > threshold)[0]
    if len(above) == 0:
        # Entire clip is below threshold - return a tiny slice
        return clip_np[:min_samples] if len(clip_np) > min_samples else clip_np
    last_idx = above[-1]
    # Keep a small tail (50ms at 48kHz - 2400 samples) for natural decay
    tail_pad = min(2400, len(clip_np) - last_idx - 1)
    end = min(last_idx + tail_pad + 1, len(clip_np))
    return clip_np[:end]


def _normalize_clip(clip_np, target_peak=0.85):
    """Normalize a 1-D float32 clip to a target peak amplitude.

    Bark outputs vary wildly in volume between characters and takes.
    This brings every dialogue clip to a consistent level so the Commander
    doesn't whisper while the Pilot screams.

    Uses sample-peak normalization (not RMS) to preserve dynamics within each clip
    while matching overall loudness across clips.
    """
    peak = np.abs(clip_np).max()
    if peak < 1e-6:
        return clip_np  # silence - don't amplify noise floor
    return (clip_np * (target_peak / peak)).astype(np.float32)


#: Delivery loudness target. YouTube normalises playback to about -14 LUFS and
#: the normalisation is DOWN-ONLY: content louder than target is attenuated,
#: content quieter is played as-is and never boosted. Mastering hot therefore
#: buys nothing (the loudness is removed at playback while the limiting used to
#: obtain it stays in the audio), and mastering quiet is a permanent handicap.
_MASTER_TARGET_LUFS = -14.0

#: pyloudnorm needs at least one 400 ms block for a valid integrated reading.
_LUFS_MIN_SECONDS = 0.4


#: The look-ahead peak limiter behind the delivery master (2026-09-11). ONE
#: transient must never set the level of the whole episode: moonlit_deception
#: shipped at -29.4 LUFS against the -14 target because a clipped music burst
#: at 9.6 s pushed the peak rail below, and the rail scaled the ENTIRE 113 s
#: master down by ~13 dB. Dialogue went with it (operator: "our volume is too
#: low ... may not be normalizing right"). The rail is now a limiter that
#: touches only the samples around a peak.
_LIMITER_BLOCK_S = 0.001            # gain-envelope resolution: 1 ms
_LIMITER_LOOKAHEAD_BLOCKS = 5       # the gain is down 5 ms before a peak arrives
_LIMITER_RELEASE_DB_PER_S = 60.0    # a 12 dB reduction recovers in 200 ms
_LIMITER_HEAVY_REDUCTION_DB = 12.0  # above this the MIX has a transient problem
_LIMITER_HEAVY_FRACTION = 0.05      # ...or if engaged this much of the time
_LIMITER_MAX_REDUCTION_DB = 120.0   # a finite bound: an inf sample asks for this


def _limit_peaks(waveform, ceiling: float, sample_rate: int):
    """A deterministic look-ahead peak limiter. Only the samples around a peak
    above ``ceiling`` are attenuated; everything else passes with gain exactly
    1.0, so the clip-to-clip balance the master promises survives wherever
    the limiter is idle. Returns ``(waveform, stats)``.

    Vectorised, numpy only, no RNG: the required reduction in dB is taken per
    1 ms block (a block's peak sets its whole block), pushed EARLIER by a
    5-block look-ahead (the max over the next blocks), released as a decaying
    max at 60 dB/s (a cumulative max in a tilted frame -- no Python loop over
    samples), and interpolated linearly between block starts so the attack is
    a 1 ms ramp and the release is smooth, with the block value HELD under the
    ramp so no sample in a block sees less than that block's full reduction. A
    final hard clip is the last rail for float residue; its count is receipted
    and is normally zero.
    """
    is_tensor = hasattr(waveform, "detach")
    arr = waveform.detach().cpu().numpy() if is_tensor else np.asarray(waveform)
    shape = arr.shape
    flat = arr.reshape(-1, shape[-1]) if arr.ndim > 1 else arr.reshape(1, -1)
    n = int(flat.shape[-1])
    ceiling = float(ceiling)
    idle = {"engaged": False, "max_reduction_db": 0.0,
            "engaged_fraction": 0.0, "rail_clipped_samples": 0}
    if n == 0 or ceiling <= 0.0:
        return waveform, idle
    # A non-finite sample must stay LOCAL: a NaN asks for no reduction and an
    # inf for a finite, bounded one, so the cumulative-max release below can
    # never carry NaN or inf to the end of the file.
    peak_track = np.nan_to_num(np.abs(flat).max(axis=0).astype(np.float64),
                               nan=0.0, posinf=1e6, neginf=1e6)
    if float(peak_track.max()) <= ceiling:
        return waveform, idle
    block = max(1, int(round(float(sample_rate) * _LIMITER_BLOCK_S)))
    n_blocks = -(-n // block)
    padded = np.zeros(n_blocks * block, dtype=np.float64)
    padded[:n] = peak_track
    block_peak = padded.reshape(n_blocks, block).max(axis=1)
    reduction = np.minimum(_LIMITER_MAX_REDUCTION_DB, np.maximum(
        0.0, 20.0 * np.log10(np.maximum(block_peak, 1e-12) / ceiling)))
    look = reduction.copy()
    for ahead in range(1, _LIMITER_LOOKAHEAD_BLOCKS + 1):
        if ahead < n_blocks:
            look[:-ahead] = np.maximum(look[:-ahead], reduction[ahead:])
    slope = _LIMITER_RELEASE_DB_PER_S * _LIMITER_BLOCK_S     # dB per block
    index = np.arange(n_blocks, dtype=np.float64)
    envelope = np.maximum.accumulate(look + slope * index) - slope * index
    envelope = np.maximum(envelope, look)
    # The ramp between block starts gives the 1 ms attack and the smooth
    # release; the block HOLD underneath it guarantees every sample of a
    # block gets at least that block's full reduction (codex r1: a release
    # inside the peak's own block would let a late maximum escape).
    ramp = np.interp(np.arange(n, dtype=np.float64), index * block, envelope)
    hold = np.repeat(envelope, block)[:n]
    per_sample = np.maximum(ramp, hold)
    gain = 10.0 ** (-per_sample / 20.0)
    limited = flat * gain[None, :]
    over = int(np.count_nonzero(np.abs(limited) > ceiling * (1.0 + 1e-9)))
    limited = np.clip(limited, -ceiling, ceiling)
    out = np.ascontiguousarray(limited.reshape(shape).astype(arr.dtype, copy=False))
    stats = {"engaged": True,
             "max_reduction_db": round(float(envelope.max()), 2),
             "engaged_fraction": round(float(np.mean(envelope > 0.1)), 4),
             "rail_clipped_samples": over}
    if is_tensor:
        out = torch.from_numpy(out).to(waveform.device)
    return out, stats


def _measure_lufs(waveform, sample_rate: int):
    """Integrated loudness of ``waveform`` ((1, ch, n) / (ch, n) / (n,)), or
    ``None`` when it cannot be measured. Never raises."""
    try:
        import pyloudnorm as _pln
        arr = (waveform.detach().cpu().numpy()
               if hasattr(waveform, "detach") else np.asarray(waveform))
        while arr.ndim > 2:
            arr = arr[0]
        if arr.ndim == 2:
            arr = arr.T
        if arr.shape[0] < int(_LUFS_MIN_SECONDS * sample_rate):
            return None
        value = float(_pln.Meter(sample_rate).integrated_loudness(
            np.ascontiguousarray(arr, dtype=np.float64)))
        return value if value > -70.0 else None
    except Exception:  # noqa: BLE001 -- a receipt never costs an episode
        return None


def _master_loudness(waveform, ceiling_dbfs: float = -1.0, makeup_db=None,
                     target_lufs=None, sample_rate: int = 48000):
    """Final episode loudness master: measure LUFS, gain to target, peak-safe.

    THIS STAGE SETS THE DELIVERY LEVEL. It does NOT balance the mix -- that
    already happened per clip, upstream, where every spoken line is levelled to
    ``OTR_SEGMENT_TARGET_RMS_DBFS`` (-16 dBFS active RMS) by
    ``_level_dialogue_clip`` on both the announcer and character buses. **The
    two do different jobs and must not be confused:** per-clip levelling makes
    one character sit correctly against another; this stage moves the finished
    mix as a whole. It applies a SINGLE LINEAR GAIN, so the clip-to-clip
    balance established upstream survives untouched everywhere the limiter
    below is idle -- which is everywhere but the few milliseconds around a
    peak that would otherwise cross the ceiling (2026-09-11).

    TWO CALL SITES, two branches, never twice on one signal: the assembler
    masters its own pre-mix snapshot (the non-foley route), and the master
    mux masters the foley-mixed stem (the foley route) -- see
    ``otr_master_audio_mux.mix_and_master`` for the hand-off.

    WHY LUFS, NOT PEAK NORMALISATION (PBUG-20260819-01, panelled by Fable +
    Sonnet on the operator's instruction to confirm best practice for
    YouTube). Peak is the wrong control for a platform that normalises by
    loudness: two files can share a -1.0 dBFS peak and differ by 10 dB in
    LUFS. Peak normalisation delivered a mean of **-9.87 LUFS (std 0.41)**
    across 8 real masters spanning two months, roughly 4 dB hotter than
    target -- so every episode was attenuated at playback while the limiting
    that bought the loudness stayed in the audio.

    THE CEILING IS NOT A LOUDNESS KNOB. In the peak-normalising stage this
    replaced, an 8 dB ceiling move produced a **10.3 dB** loudness move
    (-13.26 -> -23.58 LUFS), so a blind fader A/B on ``ceiling_dbfs`` could
    not predict the delivered level and it must never be "tuned by ear".
    Loudness is set by ``target_lufs``.

    THE PEAK STAGE IS A LIMITER, NOT A RAIL (2026-09-11). A whole-file scale
    (any peak over the ceiling scaling the ENTIRE master down until that one
    peak sat at the ceiling) lets one clipped music burst cost the whole
    episode ~13 dB, dialogue included (moonlit_deception shipped at -29.4
    LUFS that way). `_limit_peaks` takes the overshoot out of the samples
    around each peak (look-ahead, fast attack, 60 dB/s release) and leaves
    gain 1.0 everywhere else, so the delivered loudness stays at target and
    the clip-to-clip balance survives wherever the limiter is idle. The
    receipt says how hard it worked; a hard day is logged as a MIX problem,
    never a failure.

    Fully deterministic (no RNG). Returns ``(waveform, info)``; ``info`` carries
    the measurement for the caller's log and any receipt.

    ``makeup_db`` is used ONLY by the fallback path below; it is not the
    loudness engine.
    """
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    # NON-FINITE SAMPLES ARE SILENCED BEFORE ANYTHING IS MEASURED. One NaN
    # made the peak and the LUFS reading NaN, the fallback then multiplied
    # the whole episode by ceiling/NaN (every sample NaN); one +inf scaled
    # the whole episode to zero. A bad sample is a generator fault upstream
    # (PBUG-20260907-09), so it costs that sample, loudly -- never the master.
    nonfinite = int((~torch.isfinite(waveform)).sum())
    if nonfinite:
        log.warning(
            "[EpisodeAssembler] master had %d non-finite sample(s) of %d "
            "(%.4f%%); they are silenced before loudness. An upstream engine "
            "produced them -- find it.", nonfinite, int(waveform.numel()),
            100.0 * nonfinite / max(1, int(waveform.numel())))
        waveform = torch.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    peak = waveform.abs().max()
    if float(peak) < 1e-8:
        return waveform, {"mode": "silent", "makeup_db": 0.0,
                          "nonfinite_samples": nonfinite}

    if target_lufs is None:
        try:
            target_lufs = float(
                otr_env.get("OTR_MASTER_TARGET_LUFS", _MASTER_TARGET_LUFS))
        except (TypeError, ValueError):
            target_lufs = _MASTER_TARGET_LUFS

    # --- LUFS path: measure, then ONE linear gain, then a peak safety rail --
    measured = None
    if target_lufs is not None:
        try:
            import numpy as _np
            import pyloudnorm as _pln

            arr = (waveform.detach().cpu().numpy()
                   if hasattr(waveform, "detach") else _np.asarray(waveform))
            while arr.ndim > 2:          # (1, ch, n) -> (ch, n)
                arr = arr[0]
            if arr.ndim == 2:            # (ch, n) -> (n, ch): what the meter wants
                arr = arr.T
            if arr.shape[0] >= int(_LUFS_MIN_SECONDS * sample_rate):
                measured = float(
                    _pln.Meter(sample_rate).integrated_loudness(
                        _np.ascontiguousarray(arr, dtype=_np.float64)))
        except Exception as exc:  # noqa: BLE001 -- never fail an episode on this
            log.warning("[EpisodeAssembler] LUFS measurement unavailable (%s); "
                        "falling back to the legacy peak master", exc)
            measured = None

    # -70 rejects the -inf pyloudnorm returns for effectively silent input.
    if measured is not None and measured > -70.0:
        gain_db = float(target_lufs) - measured
        waveform = waveform * (10.0 ** (gain_db / 20.0))
        # The limiter, not a rail: only the samples around a peak above the
        # ceiling are attenuated, so one transient cannot set the level of
        # the whole episode. Idle on ordinary material (gain 1.0 everywhere).
        # The overshoot of the loudest sample above the ceiling after the FULL
        # gain is exactly the reduction the limiter applies there. Tracked
        # across the correction passes below so the receipt says the total,
        # not one pass.
        peak_gained = float(torch.nan_to_num(
            waveform, nan=0.0, posinf=1e6, neginf=-1e6).abs().max())
        waveform, limiter = _limit_peaks(waveform, ceiling, sample_rate)
        delivered = None
        corrections = 0
        if limiter["engaged"]:
            # The gain above was measured on the UN-limited signal, which the
            # burst inflated, and limiting then takes that energy out -- so
            # the first pass lands low (codex r1). Re-measure and correct with
            # a bounded linear gain, limited again, at most twice. Deterministic.
            delivered = _measure_lufs(waveform, sample_rate)
            while (delivered is not None and corrections < 2
                   and abs(delivered - float(target_lufs)) > 0.5):
                correction_db = max(-6.0, min(6.0, float(target_lufs) - delivered))
                waveform = waveform * (10.0 ** (correction_db / 20.0))
                waveform, again = _limit_peaks(waveform, ceiling, sample_rate)
                limiter = {
                    "engaged": True,
                    "max_reduction_db": max(limiter["max_reduction_db"],
                                            again["max_reduction_db"]),
                    "engaged_fraction": max(limiter["engaged_fraction"],
                                            again["engaged_fraction"]),
                    "rail_clipped_samples": (limiter["rail_clipped_samples"]
                                             + again["rail_clipped_samples"]),
                }
                gain_db += correction_db
                peak_gained *= 10.0 ** (correction_db / 20.0)
                corrections += 1
                delivered = _measure_lufs(waveform, sample_rate)
            limiter["max_reduction_db"] = round(max(
                0.0, 20.0 * float(np.log10(max(peak_gained, 1e-12) / ceiling))), 2)
            if (limiter["max_reduction_db"] > _LIMITER_HEAVY_REDUCTION_DB
                    or limiter["engaged_fraction"] > _LIMITER_HEAVY_FRACTION):
                log.warning(
                    "[EpisodeAssembler] the delivery limiter worked HARD: max "
                    "reduction %.1f dB, engaged %.1f%% of the time. The level is "
                    "held at the target (delivered %s LUFS) but the MIX has a "
                    "transient problem upstream -- find the burst, not the fader.",
                    limiter["max_reduction_db"],
                    100.0 * limiter["engaged_fraction"],
                    "?" if delivered is None else "%.2f" % delivered)
        return waveform, {
            "mode": "lufs",
            "measured_lufs": round(measured, 2),
            "target_lufs": float(target_lufs),
            "gain_db": round(gain_db, 2),
            "ceiling_dbfs": float(ceiling_dbfs),
            "peak_limited": bool(limiter["engaged"]),
            "limiter_max_reduction_db": limiter["max_reduction_db"],
            "limiter_engaged_fraction": limiter["engaged_fraction"],
            "rail_clipped_samples": limiter["rail_clipped_samples"],
            "limiter_corrections": corrections,
            "delivered_lufs": (None if delivered is None else round(delivered, 2)),
            "makeup_db": 0.0,
            "nonfinite_samples": nonfinite,
        }

    # --- Fallback: the legacy tanh master, unchanged ------------------------
    # Reached only when measurement is impossible (pyloudnorm missing, or audio
    # shorter than one 400 ms block). Kept so a render never fails for want of
    # a loudness reading.
    # Normalize to the ceiling first so the limiter sees a known full scale.
    waveform = waveform * (ceiling / peak)
    if makeup_db is None:
        try:
            makeup_db = float(otr_env.get("OTR_MASTER_MAKEUP_DB", "4.0"))
        except (TypeError, ValueError):
            makeup_db = 4.0
    makeup_db = max(0.0, min(12.0, float(makeup_db)))
    if makeup_db > 0.0:
        g = 10.0 ** (makeup_db / 20.0)
        denom = float(torch.tanh(torch.tensor(g)))
        if denom > 1e-8:
            # tanh soft-knee: slope > 1 near zero lifts quiet/mid speech;
            # smooth compression near full scale -> no hard clip. Unity at FS.
            waveform = torch.tanh(waveform * g) / denom
        peak2 = waveform.abs().max()
        if float(peak2) > 1e-8:
            waveform = waveform * (ceiling / peak2)
    return waveform, {
        "mode": "legacy_peak",
        "ceiling_dbfs": float(ceiling_dbfs),
        "makeup_db": makeup_db,
        "nonfinite_samples": nonfinite,
    }


# ---------------------------------------------------------------------------
# Per-segment loudness normalization. RMS leveling is the BAKED-IN DEFAULT
# (evens PERCEIVED dialogue loudness shot-to-shot); OTR_SEGMENT_LOUDNORM=peak
# is an escape hatch to the legacy sample-peak path. The episode master is
# left UNCHANGED (makeup 4.0), and the target sits at ~ the level peak-norm
# already produced, so overall loudness is preserved -- only the per-line
# balance evens out. CPU/numpy-only, deterministic. Roundtable-converged
# 2026-06-22 + operator "bake it in".
# ---------------------------------------------------------------------------

_LOUDNORM_PREFLIGHT_LOGGED = False


def _segment_loudnorm_mode():
    """Per-segment loudness mode. Default 'rms' (baked in); 'peak' = legacy escape hatch."""
    return otr_env.get("OTR_SEGMENT_LOUDNORM", "rms").strip().lower()


def _env_float(name, default, lo=None, hi=None):
    """Parse an env float; empty/junk/non-finite -> default; optional clamp.

    Read per call (no cache) so tests can monkeypatch and operators can set
    the value at server boot without a stale module-level snapshot.
    """
    raw = otr_env.get(name, "").strip()
    try:
        v = float(raw) if raw else float(default)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    if lo is not None:
        v = max(v, lo)
    if hi is not None:
        v = min(v, hi)
    return v


def _rms(x):
    """Root-mean-square of a signal in float64; empty/non-finite -> 0.0."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def _loudness_normalize_clip(clip_np, target_rms_dbfs, max_boost_db,
                             max_cut_db, gate_dbfs, peak_ceiling):
    """Level a dialogue clip toward a target RMS loudness, peak-safe.

    Applies a single gain (no compression -> intra-clip dynamics preserved):
    measure active-sample RMS, compute the dB gain toward ``target_rms_dbfs``
    clamped to [``max_cut_db``, ``max_boost_db``], convert to linear, then cap
    by ``peak_ceiling``. The peak-safety cap may attenuate BELOW max_cut to
    avoid clipping -- that is intentional. Deterministic, CPU/numpy-only.
    All non-finite / empty / silent / below-gate paths return float32 unchanged.
    """
    x = np.asarray(clip_np)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return np.asarray(clip_np, dtype=np.float32)
    peak = float(np.abs(x).max())
    if peak < 1e-6:
        return np.asarray(clip_np, dtype=np.float32)  # digital silence
    gate_amp = 10.0 ** (gate_dbfs / 20.0)
    active = x[np.abs(x) >= gate_amp]
    rms = _rms(active if active.size else x)
    if rms <= 0.0:
        return np.asarray(clip_np, dtype=np.float32)
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-10))
    if rms_dbfs <= gate_dbfs:
        return np.asarray(clip_np, dtype=np.float32)  # below the gate -> no gain
    gain_db = min(max(target_rms_dbfs - rms_dbfs, max_cut_db), max_boost_db)
    gain_lin = 10.0 ** (gain_db / 20.0)               # dB -> linear
    gain_lin = min(gain_lin, peak_ceiling / peak)     # peak-safety cap
    return (x * gain_lin).astype(np.float32)


def _loudnorm_params():
    """Resolve the rms-mode parameters from the environment (read per call)."""
    return dict(
        target_rms_dbfs=_env_float("OTR_SEGMENT_TARGET_RMS_DBFS", -16.0, -60.0, 0.0),
        max_boost_db=max(_env_float("OTR_SEGMENT_MAX_BOOST_DB", 9.0), 0.0),
        max_cut_db=min(_env_float("OTR_SEGMENT_MAX_CUT_DB", -12.0), 0.0),
        gate_dbfs=_env_float("OTR_SEGMENT_GATE_DBFS", -50.0),
        peak_ceiling=_env_float("OTR_SEGMENT_PEAK_CEILING", 0.95, 0.0, 1.0),
    )


def _log_loudnorm_preflight(params):
    """Log the effective loudness mode + params once per process."""
    global _LOUDNORM_PREFLIGHT_LOGGED
    if _LOUDNORM_PREFLIGHT_LOGGED:
        return
    _LOUDNORM_PREFLIGHT_LOGGED = True
    if params is not None:
        log.info(
            "[loudnorm] per-segment RMS leveling ON (default) -- target=%.1f dBFS "
            "boost<=%.1f cut>=%.1f gate=%.1f ceiling=%.2f",
            params["target_rms_dbfs"], params["max_boost_db"],
            params["max_cut_db"], params["gate_dbfs"], params["peak_ceiling"],
        )
    else:
        log.info("[loudnorm] OTR_SEGMENT_LOUDNORM=peak override -- legacy sample-peak leveling")


def _level_dialogue_clip(clip_np):
    """Route a DIALOGUE clip through the active loudness mode.

    Default 'rms' -> perceived-loudness leveling (baked in). 'peak' escape
    hatch -> legacy sample-peak. Only dialogue clips route through here.
    """
    if _segment_loudnorm_mode() != "peak":
        params = _loudnorm_params()
        _log_loudnorm_preflight(params)
        return _loudness_normalize_clip(clip_np, **params)
    _log_loudnorm_preflight(None)
    return _normalize_clip(clip_np)


def _resample_audio(clip_np, src_rate, dst_rate):
    """Resample a 1-D float32 numpy array (CPU-only).

    Post-engine audio DSP runs on CPU (invariant I-11): resampling must not
    touch CUDA, or the deterministic audio baseline varies under the
    non-strict determinism default. Path selection:
      - scipy.signal.resample_poly - high-quality, anti-aliased CPU path
      - No scipy - np.interp linear fallback
    """
    if src_rate == dst_rate:
        return clip_np.astype(np.float32)

    # I-11: post-engine resampling stays on CPU (no GPU torchaudio fast
    # path) so the audio baseline is determinism-stable.

    # CPU path: scipy polyphase (high quality, anti-aliased)
    g = math.gcd(int(dst_rate), int(src_rate))
    up = int(dst_rate) // g
    down = int(src_rate) // g

    try:
        from scipy.signal import resample_poly
        return resample_poly(clip_np, up, down).astype(np.float32)
    except ImportError:
        log.warning("[SceneSequencer] scipy not available - falling back to linear "
                    "interpolation for resampling. Install scipy for proper anti-aliasing.")
        new_len = int(len(clip_np) * dst_rate / src_rate)
        return np.interp(
            np.linspace(0, len(clip_np) - 1, new_len),
            np.arange(len(clip_np)),
            clip_np
        ).astype(np.float32)


# -----------------------------------------------------------------------------
# Voice preset resolution: cast.voice_preset is the only source.
# Empty / non-v2 cast.voice_preset is a writer contract violation -- the
# sequencer's clip-shortfall gate raises ValueError (Gate 3 mirror); there
# is no inline-Bark fallback to reach.


def _verify_bus_clip_counts(
    *,
    announcer_consumed: int,
    announcer_provided: int,
    character_consumed: int,
    character_provided: int,
    announcer_line_ids: "list | None" = None,
    character_line_ids: "list | None" = None,
) -> None:
    """C2 (S2 P1.3) two-bus terminal check. `consumed` MUST equal
    `provided` on BOTH the announcer bus (node 82) and the character bus
    (node 81). A SURPLUS (provided > consumed) means the voice nodes
    emitted more clips than there are dialogue lines for that bus, leaving
    orphan clips unused and the timeline mis-aligned; a SHORTFALL is
    already caught mid-loop, and is caught here too if reached. Either
    direction raises ValueError naming both buses + the routed line_ids.
    No silent tolerance."""
    if (announcer_consumed != announcer_provided
            or character_consumed != character_provided):
        raise ValueError(
            f"SceneSequencer: clip-count MISMATCH after assembly -- "
            f"announcer bus {announcer_consumed}/{announcer_provided} "
            f"consumed (lines {list(announcer_line_ids or [])}), character "
            f"bus {character_consumed}/{character_provided} consumed (lines "
            f"{list(character_line_ids or [])}). Consumed must equal "
            f"provided on BOTH buses -- a surplus leaves orphan clips and a "
            f"mis-aligned timeline; fix the upstream clip count."
        )


class SceneSequencer:
    """Render a script scene: TTS for each line, music passthrough, pauses."""

    DESCRIPTION = (
        "Sequences voiced dialogue clips from characters and the announcer end-to-end against "
        "the script ledger. Resamples clips to 48 kHz, manages inter-line pauses and pacing, "
        "and records exact line timing back into the ledger. Adjust start and end line ranges, "
        "or shift dialogue timing with dialogue offset."
    )

    CATEGORY = "OldTimeRadio/audio"
    FUNCTION = "sequence"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("scene_audio", "render_log")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script_json": ("STRING", {
                    "multiline": True,
                    "default": "[]",
                    "tooltip": "The script, as JSON, from the Script Writer."
                }),
            },
            "optional": {
                "tts_audio_clips": ("AUDIO", {
                    "tooltip": "Character dialogue, already voiced, matched to the "
                               "script in order. Without it those lines come out as "
                               "silence. Announcer lines do not belong here -- they "
                               "arrive on announcer_audio_clips."
                }),
                "announcer_audio_clips": ("AUDIO", {
                    "tooltip": "Announcer lines, already voiced, used in script order. "
                               "They ride their own bus so the bookends stay separate "
                               "from the cast."
                }),
                "start_line": ("INT", {
                    "default": 0, "min": 0, "max": 9999,
                    "tooltip": "First line to render (for chunked processing)"
                }),
                "end_line": ("INT", {
                    "default": 999, "min": 1, "max": 9999,
                    "tooltip": "Last line to render"
                }),
                # v1.5 Phase 3: Time-Alignment Offset Pin
                "dialogue_offset_ms": ("FLOAT", {
                    "default": 0.0, "min": -500.0, "max": 500.0, "step": 10.0,
                    "tooltip": "Shift all dialogue clips on the timeline (ms). "
                               "Positive = delay, negative = advance."
                }),
                # THE MUSIC BUS IS NOT WIRED HERE: `sequence()` accepts no
                # `music_cue_audio` / `music_cue_manifest_json`, so declaring
                # them would make wiring either in the UI raise TypeError on a
                # node that advertised the input. The live bus is
                # OTR_EpisodeAssembler (canonical node 7), fed by
                # OTR_StableAudioTheme (node 83) over links 282/283; it declares
                # both sockets and consumes them. The parity regression in
                # tests/test_input_types_signature_parity.py is what keeps a
                # declaration from outliving its parameter.
            },
        }

    def _extract_clips_from_audio(self, audio_input):
        """Extract individual clips from a batched AUDIO input.

        If the AUDIO has batch dim > 1, each batch element is a separate clip.
        If batch dim == 1, it's a single long clip that we return as-is.
        """
        if audio_input is None:
            return []

        if isinstance(audio_input, dict):
            waveform = audio_input.get("waveform")
            sr = audio_input.get("sample_rate", 48000)
        else:
            waveform = audio_input
            sr = 48000

        if waveform is None:
            return []

        # Ensure 3D: (B, C, T)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0).unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)

        # Return list of (waveform_np, sample_rate) per batch element.
        # Strip trailing zero-padding from batched tensors (ComfyUI pads
        # shorter clips to match the longest in the batch) -- except a
        # floored line's row, which keeps exactly its marked span.
        floors = _floor_span_lengths(audio_input, int(waveform.shape[0]),
                                     int(waveform.shape[-1]), sr)
        clips = []
        for b in range(waveform.shape[0]):
            clip_np = waveform[b].cpu().numpy().squeeze()
            keep = floors.get(b)
            if keep is not None:
                clip_np = clip_np[..., :keep]
            else:
                clip_np = _trim_trailing_silence(clip_np)
            if len(clip_np) > 0:
                clips.append((clip_np, sr))

        return clips

    def sequence(self, script_json,
                 tts_audio_clips=None,
                 announcer_audio_clips=None,
                 start_line=0, end_line=999,
                 dialogue_offset_ms=0.0,
                 ):

        # CANONICAL REPLAY (campaign item 0): no mix is built; node 7 copies the
        # frozen master, which is what the downstream consumers receive. The
        # placeholder is a DSP-SAFE CPU batch (node 4's resample and channel
        # handling run over it unbranched; the clean canonical settings leave
        # every optional effect off), not the empty batch.
        try:
            from .production_ledger import replay_descriptor as _replay_descriptor
            _parsed = json.loads(script_json or "{}")
            # a non-dict wire (the legacy parser LIST) is not a replay -- it
            # falls through to load_ledger, which raises the loud ValueError
            # this node has always raised for that shape.
            _rmeta = (_parsed.get("meta") or {}) if isinstance(_parsed, dict) else {}
        except (ValueError, TypeError, ImportError):
            _rmeta = {}
        if _rmeta and _replay_descriptor(_rmeta):
            wave_out, note = _replay_master_audio(_rmeta)
            _runtime_log("SceneSequencer: REPLAY pass-through -- %s" % note)
            return (wave_out, "replay: pass-through (%s)" % note)

        _runtime_log("SceneSequencer: Starting 1.0 audio assembly...")
        # Schema l3 (2026-04-28): track wall-clock for meta.phase_ms.scene_sequencer.
        import time as _time
        _phase_t0 = _time.time()

        # Read-side: parse the wire input as a v2 ledger dict.
        # load_ledger raises ValueError on the legacy parser-list shape;
        # Sequencer is in the loud-fail group (Pattern 1) -- bad wiring
        # halts the run early. Clips are laid end to end and only
        # `dialogue_offset_ms` adds silence.
        from . import _otr_ledger_consumers as _OTRLC
        led = _OTRLC.load_ledger(script_json)

        # Free LLM VRAM before TTS generation - Bark needs GPU headroom.
        # LLM is done by this point (script + plan already generated).
        # S30 B4b: route through the modern loader. Cloud-only LLM runs leave
        # no local cache entry, so skip the full torch/CUDA teardown there.
        try:
            from ._otr_model_loader import unload_llm_if_local_resident
            if unload_llm_if_local_resident():
                log.info("[SceneSequencer] Freed LLM VRAM for inline TTS")
            else:
                log.info("[SceneSequencer] No local LLM VRAM to free")
        except Exception:
            pass  # LLM may already be unloaded or not imported

        # Extract pre-rendered clips from batched AUDIO inputs
        tts_clips = self._extract_clips_from_audio(tts_audio_clips)
        announcer_clips = self._extract_clips_from_audio(announcer_audio_clips)
        tts_clip_idx = 0
        announcer_clip_idx = 0
        # C2 (S2 P1.3): per-bus expected line_id arrays. Node 82 = announcer
        # bus, node 81 = character bus. Recorded as each dialogue line is
        # routed so the post-loop terminal check can report exactly which
        # lines consumed which bus when a count mismatch is found.
        announcer_bus_line_ids: list = []
        character_bus_line_ids: list = []
        log.info(
            "[SceneSequencer] Pre-rendered clips: %d TTS, %d ANNOUNCER",
            len(tts_clips), len(announcer_clips),
        )


        # We accumulate silence/audio segments as numpy arrays
        sample_rate = 48000  # standardize output
        all_segments = []
        render_log = []

        # v1.5 Phase 3: Convert TA offset from ms to samples
        dialogue_offset_samples = int(dialogue_offset_ms * sample_rate / 1000.0)
        if dialogue_offset_ms != 0.0:
            _runtime_log(f"SceneSequencer: TA_Offset active: dialogue={dialogue_offset_ms:+.0f}ms")

        # Materialize the ledger lines list (no role filter -- Sequencer
        # processes character / announcer via the dispatch below;
        # music_* lines pass through with a forensic log line, no
        # segment / no stamp -- preserves the existing behavior where
        # Sequencer never handled music timing).
        _all_ledger_lines = list(_OTRLC.iter_lines(led))
        lines_to_render = _all_ledger_lines[start_line:end_line]
        log.info(f"[SceneSequencer] Rendering ledger lines {start_line}-{min(end_line, len(_all_ledger_lines))}")

        current_sample_pos = 0

        # BUG-LOCAL-106 (2026-04-29): track per-dialogue-line positions
        # in scene_audio space so we can write authoritative start_s /
        # dur_s back to ledger.lines[] at the end of this method.
        # We record positions in SCENE-AUDIO space (no opening theme).
        # EpisodeAssembler shifts these to MASTER-MIX space when it
        # prepends the opening_theme.
        #
        # v2 ledger rewrite (Pattern 4): each entry now carries
        # line_id from the wire ledger so the write-back uses
        # patch_line_fields(led, line_id, ...) instead of fragile
        # text-match.
        dialogue_positions: list[dict] = []

        # The node's own bar, one step per ledger line (plan 0f item 2).
        _line_progress = NodeProgress(len(lines_to_render), "sequencer lines")
        for i, item in enumerate(lines_to_render):
            _line_progress.at(i)
            # Ledger discriminator: speaker_role. Mapping:
            #   character / announcer  -> dialogue branch
            #   music_open / music_close / music_inter -> passthrough
            #     (no segment / no stamp -- Sequencer never handled
            #     music timing; EpisodeAssembler prepends opening_theme
            #     / closing_theme audio separately).
            #   anything else -> RAISE (NO FALLBACKS: an unknown role
            #     must not silently ride the dialogue bus; an old ledger
            #     carrying speaker_role="sfx" fails LOUD here).
            speaker_role = item.get("speaker_role") or ""
            if speaker_role in ("character", "announcer"):
                item_type = "dialogue"
            elif speaker_role in ("music_open", "music_close", "music_inter"):
                item_type = "music"
            else:
                raise ValueError(
                    f"SceneSequencer: line "
                    f"{str(item.get('line_id') or '?')!r} carries "
                    f"unknown speaker_role {speaker_role!r} (valid: "
                    f"character/announcer/music_open/music_close/"
                    f"music_inter). The 'sfx' role was removed "
                    f"2026-07-01 (rip-sfx-broll) -- regenerate the "
                    f"episode; NO FALLBACKS."
                )
            global_idx = start_line + i

            # S29: Interrupt check
            if i % 10 == 0:
                try:
                    import comfy.model_management
                    comfy.model_management.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass

            segment_np = None

            line_id_for_log = item.get("line_id") or "?"
            # dedicated music_inter sentinel (legacy/scifi_news_pro) OR an ordinary
            # dialogue row.  In the latter case the cue is
            # inserted first and the dialogue still consumes its own voice
            # clip and receives its normal timing stamp.


            # -- LEDGER ROLE DISPATCH --------------------------------------

            if item_type == "music":
                if speaker_role == "music_inter":
                    # Create a 4.0s gap for the bridge so start_s/dur_s are stamped on the line
                    from .otr_shot_lock import MUSIC_BRIDGE_FALLBACK_DUR_S
                    dur_s = MUSIC_BRIDGE_FALLBACK_DUR_S
                    segment_np = np.zeros(int(dur_s * sample_rate), dtype=np.float32)
                    dialogue_positions.append({
                        "line_id": item.get("line_id"),
                        "speaker": _OTRLC.speaker_name(led, item),
                        "speaker_role": speaker_role,
                        "start_s": float(current_sample_pos) / float(sample_rate),
                        "dur_s": float(dur_s),
                    })
                    render_log.append(
                        f"[{global_idx}] MUSIC gap: {dur_s}s for {speaker_role}"
                    )
                else:
                    # Passthrough -- music_open / music_close (EpisodeAssembler
                    # prepends/appends the theme audio)
                    log.info(
                        "[SceneSequencer] passthrough music line %s (role=%s)",
                        line_id_for_log, speaker_role,
                    )
                    render_log.append(
                        f"[{global_idx}] MUSIC passthrough: {speaker_role}"
                    )
                    continue

            elif item_type == "dialogue":
                character_name = _OTRLC.speaker_name(led, item)
                line = item.get("text") or ""
                is_announcer = (speaker_role == "announcer")

                if is_announcer and announcer_clip_idx < len(announcer_clips):
                    # Dedicated announcer bus - clean, no character-bus filler
                    # sounds. Kokoro by default; Bark since 2026-08-24 when
                    # announcer_voice_engine="bark" -- the log line below does
                    # not name an engine so it never has to know which.
                    clip_np, clip_sr = announcer_clips[announcer_clip_idx]
                    segment_np = _resample_audio(clip_np, clip_sr, sample_rate)
                    segment_np = _level_dialogue_clip(segment_np)
                    announcer_clip_idx += 1
                    announcer_bus_line_ids.append(item.get("line_id"))
                    render_log.append(f"[{global_idx}] ANNOUNCER: {line[:40]}...")
                elif not is_announcer and tts_clip_idx < len(tts_clips):
                    # The character bus serves character lines only. An
                    # announcer line with its own bus exhausted used to take
                    # the next character clip, so the shortfall surfaced
                    # lines later on the wrong line, or not at all when a
                    # surplus character clip covered it (audit B20).
                    clip_np, clip_sr = tts_clips[tts_clip_idx]
                    segment_np = _resample_audio(clip_np, clip_sr, sample_rate)
                    segment_np = _level_dialogue_clip(segment_np)
                    tts_clip_idx += 1
                    character_bus_line_ids.append(item.get("line_id"))
                    render_log.append(f"[{global_idx}] {character_name}: {line[:40]}...")
                else:
                    # NO-FALLBACK (operator 2026-07-03): a dialogue line with NO
                    # pre-rendered clip is a clip-count SHORTFALL (the voice nodes
                    # emitted fewer clips than there are dialogue lines) -- a
                    # pipeline defect. FAIL LOUD naming the line + the counts; never
                    # silently inline-generate Bark filler.
                    raise ValueError(
                        f"SceneSequencer: no pre-rendered voice clip for dialogue "
                        f"line {item.get('line_id')!r} (character {character_name!r}, "
                        f"char_id={item.get('char_id')!r}, announcer={is_announcer}). "
                        f"Clip-count shortfall: announcer {announcer_clip_idx}/"
                        f"{len(announcer_clips)}, character {tts_clip_idx}/"
                        f"{len(tts_clips)} consumed. NO inline-Bark fallback "
                        f"(no-fallback rip) -- the voice nodes must render one clip "
                        f"per dialogue line; fix the upstream clip count."
                    )

            # -- Accumulate Audio and Record Line Position ----------------
            if segment_np is not None:
                # v1.5: Apply dialogue TA_Offset for dialogue/announcer items
                if item_type == "dialogue" and dialogue_offset_samples != 0:
                    offset_silence = max(0, dialogue_offset_samples)
                    if offset_silence > 0:
                        segment_np = np.concatenate([
                            np.zeros(offset_silence, dtype=np.float32),
                            segment_np
                        ])
                seg_len = len(segment_np)
                all_segments.append(segment_np)
                # BUG-LOCAL-106: capture authoritative scene-audio
                # position for every dialogue line so the ledger
                # write-back below can give BatchHumoRender real
                # placements instead of the BUG-094 word-share
                # estimator's wrong-when-music-or-pauses-exist guess.
                if item_type == "dialogue":
                    # v2 ledger: speaker_role is already authoritative
                    # on the input row. line_id is carried for the
                    # line_id-keyed write-back below (Pattern 4), so
                    # no text-matching is needed.
                    dialogue_positions.append({
                        "line_id": item.get("line_id"),
                        "speaker": _OTRLC.speaker_name(led, item),
                        "speaker_role": speaker_role,
                        "start_s": float(current_sample_pos) / float(sample_rate),
                        "dur_s": float(seg_len) / float(sample_rate),
                    })
                current_sample_pos += seg_len
        _line_progress.finish()

        # C2 (S2 P1.3) TWO-BUS TERMINAL CHECK: consumed == provided on BOTH
        # buses. The mid-loop else-branch already fails loud on a SHORTFALL
        # (more dialogue lines than clips). This catches the mirror defect a
        # shortfall check misses -- a SURPLUS (the voice node emitted MORE
        # clips than there are dialogue lines for that bus), which otherwise
        # left orphan clips silently unused and a mis-aligned timeline.
        _verify_bus_clip_counts(
            announcer_consumed=announcer_clip_idx,
            announcer_provided=len(announcer_clips),
            character_consumed=tts_clip_idx,
            character_provided=len(tts_clips),
            announcer_line_ids=announcer_bus_line_ids,
            character_line_ids=character_bus_line_ids,
        )

        # Log clip usage stats
        render_log.append(f"--- Audio units assembled: {len(all_segments)}")

        # Concatenate all dialogue segments
        if all_segments:
            combined = np.concatenate(all_segments)
        else:
            combined = np.zeros(int(sample_rate * 1), dtype=np.float32)

        # No bed is added: the scene bus is the supplied dialogue only.
        total_len = len(combined)
        total_sec = total_len / sample_rate
        _runtime_log(f"SceneSequencer: 1.0 Mix complete ({total_sec:.1f}s)")

        waveform = torch.from_numpy(combined).float().unsqueeze(0).unsqueeze(0)
        audio_out = {"waveform": waveform, "sample_rate": sample_rate}
        log_text = "\n".join(render_log)

        # Schema l3 ledger write-back: phase_ms.scene_sequencer +
        # audio_gates "post_scene_sequencer" sha256-of-leading-1KB.
        # Best-effort: any failure logs WARNING but never aborts the
        # render. Audio integrity gate per CLAUDE.md C7 -- if two
        # consecutive runs disagree on this hash after a no-op change
        # we know audio drift slipped in.
        try:
            from . import _otr_ledger as _OTRL  # type: ignore
            _phase_ms = int((_time.time() - _phase_t0) * 1000)
            # BUG-LOCAL-021 (Phase G): use in-flight singleton, not mtime
            # walker. See _otr_ledger.in_flight_ledger_path docstring.
            _ledger_p = _OTRL.in_flight_ledger_path()
            if _ledger_p is not None:
                _led = _OTRL.load_ledger_safe(_ledger_p)
                if _led is not None:
                    _OTRL.record_phase_ms(_led, "scene_sequencer", _phase_ms)
                    _wb = _OTRL.leading_audio_bytes(
                        combined, _OTRL.GATE_HASH_BYTES)
                    _gate = _OTRL.audio_gate_record(
                        gate_name="post_scene_sequencer",
                        waveform_bytes=_wb,
                        dur_s=float(total_sec),
                        sample_count=int(total_len),
                        sample_rate=int(sample_rate),
                    )
                    _OTRL.append_audio_gate(_led, _gate)

                    # BUG-LOCAL-106: write authoritative scene-audio
                    # positions back to ledger.lines[]. v2 ledger
                    # rewrite (Pattern 4): patch by line_id from the
                    # wire ledger -- robust against duplicate text
                    # ("Okay." x 2) and skipping the rebuild of a
                    # text->idx map. Positions are in SCENE-AUDIO
                    # space; EpisodeAssembler shifts them to
                    # MASTER-MIX space when it prepends opening_theme.
                    _matched = 0
                    for _pos in dialogue_positions:
                        _line_id = _pos.get("line_id")
                        if not _line_id:
                            continue
                        _fields = {
                            "start_s":       float(_pos["start_s"]),
                            "dur_s":         float(_pos["dur_s"]),
                            "start_s_space": "scene_audio",
                            "speaker_role":  _pos.get("speaker_role") or "character",
                        }
                        if _OTRL.patch_line_fields(_led, _line_id, _fields):
                            _matched += 1


                    _gc = _OTRL.lookup_git_commit(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                    if _gc:
                        _OTRL.set_meta(_led, "git_commit", _gc)
                    _OTRL.save_ledger_safe(_ledger_p, _led)
                    log.info(
                        "[SceneSequencer] wrote ledger audio metadata. "
                        "phase_ms=%d total_sec=%.2f "
                        "lines_positioned=%d/%d",
                        _phase_ms, total_sec,
                        _matched, len(dialogue_positions),
                    )
        except Exception as _meta_exc:
            log.warning(
                "[SceneSequencer] schema-l3 ledger update failed: %s", _meta_exc
            )

        return (audio_out, log_text)


class EpisodeAssembler:
    """Assemble multiple scenes into a complete episode with intro/outro.

    Sprint H 3.7 Path G Option D follow-up (Jeffrey 2026-05-18,
    after retest #15 hung at Bark + FLUX co-residence): this is the
    canonical audio-branch sink. It emits a STRING output
    `audio_done` carrying the final episode metadata (length,
    sample rate, segment count). The IMAGE/AUDIO outputs are
    unchanged; the new STRING is a topological gate signal for
    downstream consumers that MUST wait for the audio branch to
    complete.

    Concrete use: OTR_DeferredCheckpointLoader (FLUX) sources its
    `gate_signal` from this output. ComfyUI's executor then
    topologically defers the FLUX 22-GiB GPU load until the audio
    branch (Bark dialogue + Kokoro announcer + MusicGen cues) has
    finished. Audio-is-king prime directive (CLAUDE.md) honored
    structurally: audio runs FIRST and FULLY at low VRAM (Bark
    ~4 GiB, MusicGen ~3 GiB, Kokoro ~1 GiB) before video phase
    starts. No more Bark-vs-FLUX VRAM contention.
    """

    DESCRIPTION = (
        "Assembles sequenced scene dialogue with opening and closing theme music into "
        "the final episode audio track. Normalizes broadcast delivery loudness, writes "
        "the master WAV file, and signals that the audio is done, which starts "
        "video generation. Adjust opening and closing theme durations, crossfade timing, "
        "or connect custom music cue audio and manifest inputs."
    )

    # ---- canonical replay (campaign item 0, 2026-09-02) ------------------- #
    @staticmethod
    def _replay_from_descriptor(replay_descriptor):
        """The replay descriptor off the freeze cascade's v2_ledger_json (or an
        explicit descriptor JSON); {} when this is not a replay."""
        raw = str(replay_descriptor or "").strip()
        if not raw:
            return {}
        try:
            from .production_ledger import replay_descriptor as _rd
            obj = json.loads(raw)
        except (ValueError, TypeError, ImportError):
            return {}
        if not isinstance(obj, dict):
            return {}
        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else obj
        return _rd(meta)

    @staticmethod
    def _title_from_ledger_wire(replay_descriptor):
        """The episode title for this node's log line and ``episode_info``.

        NOT authored here and never was: the title is written by
        ``OTR_LedgerScriptWriter`` and reaches this node inside the v2 ledger
        JSON that arrives on ``replay_descriptor`` -- canonical link 289, the
        freeze cascade's ``v2_ledger_json`` output, wired on all 17 shipped
        graphs despite that input's narrow name. There is no ``episode_title``
        widget for the same string: the ledger answers instead.

        Returns ``(title, source)`` from the one shared chain, so the log can
        say WHICH rung answered. An unwired or unparseable descriptor resolves
        to the chain's timestamp last resort rather than raising -- this is a
        label, and a label must never be the reason an episode fails to
        assemble.
        """
        from ._otr_shared.episode_title import resolve_episode_title
        raw = str(replay_descriptor or "").strip()
        led = None
        if raw:
            try:
                led = json.loads(raw)
            except Exception:  # noqa: BLE001
                # BLANKET, and deliberately wider than the identical-looking
                # catch in _replay_from_descriptor above. That one gates a real
                # DECISION -- whether this is a replay -- and a narrow catch is
                # right there because an unexpected failure should surface. This
                # one produces a LABEL, and the standing rule for the title is
                # that something readable always comes out: a `RecursionError`
                # from a pathologically nested descriptor must end as the
                # timestamp, not as the reason an assembled episode does not
                # reach otr/obs/.
                led = None
        return resolve_episode_title(led if isinstance(led, dict) else {})

    def _assemble_replay(self, replay, episode_title):
        import hashlib as _hashlib
        import shutil as _shutil

        from . import production_ledger as _PL
        led = _PL.peek_ledger()
        if led is None:
            raise RuntimeError("[OTR_EpisodeAssembler] REPLAY: no ledger singleton bound")
        meta = led.data.get("meta") or {}
        if str(meta.get("replay_workspace_id") or "") != str(replay.get("replay_workspace_id") or ""):
            raise RuntimeError(
                "[OTR_EpisodeAssembler] REPLAY: descriptor workspace %r is not the bound "
                "ledger's %r" % (replay.get("replay_workspace_id"), meta.get("replay_workspace_id")))
        bundle = str(meta.get("replay_from") or "")
        rel = str(meta.get("replay_master_audio") or "")
        want = str(meta.get("replay_master_sha256") or "")
        src = os.path.join(bundle, *rel.split("/")) if rel else ""
        # Confined before the stat and the copy (2026-10-18): in a read root and
        # inside its own bundle -- "../" or a link out of it is refused.
        try:
            from ._otr_paths import is_readable_in_roots as _readable
        except ImportError:  # pragma: no cover -- flat (sys.path) load
            from _otr_paths import is_readable_in_roots as _readable  # type: ignore
        if src and not (_readable(bundle) and _readable(src, roots=[bundle])):
            raise RuntimeError("[OTR_EpisodeAssembler] REPLAY: bundle master %r is outside "
                               "the approved folders" % (src,))
        if not (src and os.path.isfile(src) and want):
            raise RuntimeError("[OTR_EpisodeAssembler] REPLAY: bundle master missing: %r" % (src,))
        import pathlib as _pathlib
        _ep_id = str(led.data.get("episode_id") or "")
        _wav_dir = _pathlib.Path(led.out_dir)
        _wav_dir.mkdir(parents=True, exist_ok=True)
        _master_wav = str(_wav_dir / ("%s_master.wav" % _ep_id))
        _shutil.copyfile(src, _master_wav)
        h = _hashlib.sha256()
        with open(_master_wav, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != want:
            try:
                os.remove(_master_wav)
            except OSError:
                pass
            raise RuntimeError(
                "[OTR_EpisodeAssembler] REPLAY: master copy digest %s != manifest %s; "
                "audio_done withheld" % (got[:12], want[:12]))
        # the frozen audio section travels with the ledger; re-assert the sha
        audio = led.data.setdefault("audio", {})
        if isinstance(audio, dict):
            audio["master_audio_sha256"] = want
            audio["ledger_frozen"] = True
        led.data["final_audio_path"] = _master_wav
        saved = led.save()
        if saved is None:
            raise RuntimeError("[OTR_EpisodeAssembler] REPLAY: ledger did not save after the master copy")
        # PBUG-20260903-03. This read `torchaudio.load` inside a bare
        # `except Exception` that fell through to ONE SECOND of silence -- and
        # on this stack the load always raises (`TorchCodec is required for
        # load_with_torchcodec`; torchaudio 2.10 moved decoding to torchcodec,
        # which is not installed). So every replay handed the video node a
        # one-second wire, the procgen visualizer rendered one frame per audio
        # frame, and the blend truncated the published episode to one second of
        # picture. It said `obs_publish OK` on the way out.
        #
        # The tensor is NOT "a courtesy": the procgen measures it. So the WAV is
        # read with the stdlib, torchaudio is tried first only because it is
        # cheaper when it works, and a fallback is LOUD.
        episode_audio = None
        _substituted = False   # True ONLY when both readers failed (below)
        try:
            import torchaudio as _ta
            wave, sr = _ta.load(_master_wav)
            episode_audio = {"waveform": wave.unsqueeze(0), "sample_rate": int(sr)}
        except Exception as _ta_exc:  # noqa: BLE001
            try:
                episode_audio, _note = wav_file_as_audio(_master_wav)
                log.info("[OTR_EpisodeAssembler] REPLAY: master read with the "
                         "stdlib reader (%s); torchaudio said: %s",
                         _note, _ta_exc)
            except Exception as _wav_exc:  # noqa: BLE001
                import torch as _torch
                log.error("[OTR_EpisodeAssembler] REPLAY: the master could not "
                          "be read by torchaudio (%s) OR the stdlib reader "
                          "(%s). Emitting a one-second batch -- anything that "
                          "measures this wire, the procgen visualizer above "
                          "all, will truncate the episode.",
                          _ta_exc, _wav_exc)
                episode_audio = {"waveform": _torch.zeros(1, 2, 48000),
                                 "sample_rate": 48000}
                _substituted = True
        if not _substituted and int(episode_audio["waveform"].shape[-1]) == 0:
            # A reader that "succeeds" with NO samples (a 0-frame WAV) decoded
            # nothing: that is the unreadable degrade, not a verified episode,
            # and an empty wire would hand the video node zero frames.
            import torch as _torch
            log.error("[OTR_EpisodeAssembler] REPLAY: the master at %s decoded "
                      "to zero samples; emitting the one-second batch",
                      _master_wav)
            episode_audio = {"waveform": _torch.zeros(1, 2, 48000),
                             "sample_rate": 48000}
            _substituted = True
        # DO NOT SAY VERIFIED IF SILENCE WAS SUBSTITUTED. The error above
        # names both failed readers and the one-second batch; saying "copied
        # and verified" three lines later, and returning the ordinary
        # audio_done:replay receipt, told every downstream reader the opposite.
        # A wire carrying one second cannot be reported like a whole episode.
        # The flag is SET WHERE THE SILENCE IS MADE (GRK-001, 2026-10-14). It
        # used to be inferred from the length (<= 48,000 samples), which also
        # caught a real master that is simply short, labelled it unreadable and
        # skipped its pre-loudness level -- and 48,000 samples is one second
        # only at 48 kHz.
        info = json.dumps({"episode_id": _ep_id, "replay_of_episode": meta.get("replay_of_episode"),
                           "master_sha256": want, "title": str(episode_title or ""),
                           "master_readable": not _substituted})
        if _substituted:
            log.error("[OTR_EpisodeAssembler] REPLAY DEGRADED: the frozen master "
                      "at %s could not be read, so this wire carries ONE SECOND "
                      "of silence, not the episode. Anything measuring it will "
                      "truncate the render. The file itself is untouched -- fix "
                      "the reader (torchaudio/soundfile) rather than re-freezing.",
                      _master_wav)
            return (episode_audio, _master_wav, info,
                    "audio_done:replay_unreadable:%s" % want[:12])
        # WIRE PARITY WITH A LIVE RUN (plan item 18, 2026-10-14). A live run
        # hands episode_audio downstream LEVELLED, while the master WAV on a
        # foley route is written PRE-loudness for the mux. A replay copies that
        # pre-loudness master, so its wire was quieter than the live wire it
        # replays. Level an in-memory copy with the same routine; the disk
        # bytes, the digest and the pre_loudness flavour stay exactly as they
        # are, so the terminal mux still performs the one delivery stage.
        _flavour = str(((led.data.get("audio") or {}) if isinstance(
            led.data.get("audio"), dict) else {}).get("master_wav_flavour") or "")
        if _flavour == MASTER_WAV_PRE_LOUDNESS:
            try:
                _wave = episode_audio["waveform"]
                _levelled, _ = _master_loudness(
                    _wave.clone() if hasattr(_wave, "clone") else _wave,
                    ceiling_dbfs=-1.0, sample_rate=int(episode_audio["sample_rate"]))
                episode_audio = {"waveform": _levelled,
                                 "sample_rate": episode_audio["sample_rate"]}
                log.info("[OTR_EpisodeAssembler] REPLAY: pre-loudness master "
                         "levelled in memory for the wire (disk bytes untouched)")
            except Exception as _lvl_exc:  # noqa: BLE001 -- the wire still plays
                log.warning("[OTR_EpisodeAssembler] REPLAY: could not level the "
                            "pre-loudness wire (%s); passing it through as read",
                            _lvl_exc)
        log.warning("[OTR_EpisodeAssembler] REPLAY: frozen master copied and verified -> %s",
                    _master_wav)
        return (episode_audio, _master_wav, info, "audio_done:replay:%s" % want[:12])


    CATEGORY = "OldTimeRadio/audio"
    FUNCTION = "assemble"
    OUTPUT_NODE = True
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("episode_audio", "output_path", "episode_info", "audio_done")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene_audio": ("AUDIO", {
                    "tooltip": "Sequenced dialogue audio stream from SceneSequencer."
                }),
                # No `episode_title` widget: the published title comes from
                # the ledger, so a panel field would only change a log line.
                # The node reads the title out of the ledger JSON already
                # arriving on `replay_descriptor` (link 289), so the label and
                # the published title cannot disagree.
                # OTR_LedgerScriptWriter is the one workflow-facing owner.
            },
            "optional": {
                "opening_theme_audio": ("AUDIO", {
                    "tooltip": "Opening theme audio stream (used when no music cue manifest is wired)."
                }),
                "closing_theme_audio": ("AUDIO", {
                    "tooltip": "Closing theme audio stream (used when no music cue manifest is wired)."
                }),
                "opening_duration_sec": ("FLOAT", {
                    "default": 10.0, "min": 0.0, "max": 60.0, "step": 1.0,
                    "tooltip": "Max duration of opening theme"
                }),
                "closing_duration_sec": ("FLOAT", {
                    "default": 8.0, "min": 0.0, "max": 60.0, "step": 1.0,
                    "tooltip": "Max duration of closing theme"
                }),
                "crossfade_ms": ("INT", {
                    "default": 500, "min": 0, "max": 3000, "step": 100,
                    "tooltip": "Crossfade between theme and content"
                }),
                # 720-bakeoff C3: the music bus. When a manifest is wired, the
                # opening/closing themes are sliced out of this padded batch
                # (by sample_count) and fed through the SAME segment/crossfade
                # machinery as the legacy opening_theme_audio/closing_theme_audio
                # inputs -- which stay DECLARED but unlinked (BUG-LOCAL-097
                # widget-slot-drift guard). Legacy lanes (no manifest) fall back
                # to the theme inputs untouched.
                "music_cue_audio": ("AUDIO", {
                    "tooltip": "Padded AUDIO batch of every music cue from "
                               "OTR_StableAudioTheme."
                }),
                "music_cue_manifest_json": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "Cue manifest JSON from OTR_StableAudioTheme "
                               "(maps placement -> batch row)."
                }),
                # THE FOLEY ROUTE SIGNAL (the LTX 2.5 foley bed, 2026-08-26).
                # APPENDED AT THE END, never inserted -- widgets_values is
                # positional and inserting mid-list shifts every saved value
                # (BUG-LOCAL-097).
                #
                # WHY THIS NODE NEEDS IT AT ALL, which is not obvious: this
                # assembler runs at order 12 and the first writer of a per-shot
                # engine_id is ShotLock at order 14, so there is no other way
                # for it to know the episode is on a foley route. Without the
                # signal the "skip the delivery gain" branch below is a silent
                # no-op and the mux applies 0.80 to an already--14 LUFS master
                # -- a double gain, on every foley episode, with nothing in any
                # log to say so.
                #
                # ABSENT / EMPTY -> the historical path, byte for byte. Every
                # non-foley episode behaves exactly as it did before.
                "video_policy_json": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "Video policy JSON from OTR_VideoDirector. Read "
                               "for ONE question: is any role on the LTX 2.5 "
                               "foley lane? If so this node writes an "
                               "unleveled provisional master WAV and "
                               "OTR_MasterAudioMux does the single delivery "
                               "loudness pass after mixing the bed in. Empty "
                               "means no foley: the master is leveled here."
                }),
                # CANONICAL REPLAY (campaign item 0, 2026-09-02): the freeze
                # cascade's v2_ledger_json, wired on link 289. Read for ONE
                # question: does meta carry a replay descriptor? If so the
                # frozen master is byte-copied and SHA-verified instead of
                # mixed (see _assemble_replay). forceInput: consumes NO
                # widgets_values slot. ABSENT / EMPTY -> the historical path.
                "replay_descriptor": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "v2_ledger_json from OTR_LedgerFreezeCascade. "
                               "On a canonical replay the frozen master WAV "
                               "is copied and verified against the bundle's "
                               "SHA-256; otherwise ignored.",
                }),
            },
        }

    def assemble(self, scene_audio,
                 music_cue_audio=None, music_cue_manifest_json="",
                 opening_theme_audio=None, closing_theme_audio=None,
                 opening_duration_sec=10.0, closing_duration_sec=8.0,
                 crossfade_ms=500, video_policy_json="",
                 replay_descriptor="",
                 ):

        # The title is READ, never typed here -- see _title_from_ledger_wire.
        # Resolved before the replay branch below because the replay path
        # reports it too.
        episode_title, _title_source = self._title_from_ledger_wire(
            replay_descriptor)

        # CANONICAL REPLAY (campaign item 0): THE ONE SEAM FOR THE FROZEN
        # AUDIO, and it sits BEFORE the cue-pair check below (which would raise
        # on the pass-through music node's blank manifest). The bundle's master
        # WAV is byte-copied onto this episode's canonical master filename,
        # its SHA-256 verified against the manifest BEFORE audio_done is
        # emitted, and the copy is loaded only for the AUDIO return. Never
        # decoded and re-encoded. On a digest mismatch it raises: no audio_done,
        # so ShotLock never runs on a master that is not the frozen one.
        _replay = self._replay_from_descriptor(replay_descriptor)
        if _replay:
            return self._assemble_replay(_replay, episode_title)

        # Schema l3: phase wall-clock for meta.phase_ms.episode_assembler.
        import time as _time
        _phase_t0 = _time.time()

        # 720-bakeoff C3: prefer the manifest path. Slice the opening/closing
        # cues out of the padded batch and bind them to the SAME local vars the
        # legacy theme inputs use, so every downstream segment / crossfade /
        # BUG-106 shift / placement / mirror step below is unchanged. "" ->
        # None means no music bus is wired (legacy) -> theme inputs are used.
        from . import _otr_cue_manifest as _CM
        _cue_manifest = _CM.parse_manifest(music_cue_manifest_json)
        if (_cue_manifest is None) != (music_cue_audio is None):
            raise _CM.CueManifestError(
                "music cue AUDIO and manifest must be supplied together"
            )
        _reconcile_active_music_manifest(
            _cue_manifest, source="EpisodeAssembler",
        )
        if _cue_manifest is not None and music_cue_audio is not None:
            _cue_batch_wf = (
                music_cue_audio.get("waveform")
                if isinstance(music_cue_audio, dict)
                else music_cue_audio
            )
            if _cue_batch_wf is None:
                raise _CM.CueManifestError(
                    "music cue AUDIO has no waveform"
                )
            _CM.validate_manifest(
                _cue_manifest, batch_size=int(_cue_batch_wf.shape[0]),
            )
            _by_placement: dict = {}
            for _r in _cue_manifest.get("cues", []):
                _by_placement.setdefault(_r["placement"], _r)
            _op = self._cue_from_batch(
                music_cue_audio, _cue_manifest, _by_placement.get("opening"))
            _cl = self._cue_from_batch(
                music_cue_audio, _cue_manifest, _by_placement.get("closing"))
            if _op is not None:
                opening_theme_audio = _op
            if _cl is not None:
                closing_theme_audio = _cl

        # Extract main scene waveform
        if isinstance(scene_audio, dict):
            main_waveform = scene_audio["waveform"]
            sample_rate = scene_audio["sample_rate"]
        else:
            main_waveform = scene_audio
            sample_rate = 48000

        # Ensure 3D
        if main_waveform.dim() == 1:
            main_waveform = main_waveform.unsqueeze(0).unsqueeze(0)
        elif main_waveform.dim() == 2:
            main_waveform = main_waveform.unsqueeze(0)

        xfade_samples = int(sample_rate * crossfade_ms / 1000.0)

        segments = []

        # Opening theme
        if opening_theme_audio is not None:
            opening = self._extract_waveform(opening_theme_audio, target_sr=sample_rate)
            max_samples = int(opening_duration_sec * sample_rate)
            if opening.shape[-1] > max_samples:
                opening = opening[:, :, :max_samples]
            segments.append(opening)

        # Main content
        segments.append(main_waveform)

        # Closing theme
        if closing_theme_audio is not None:
            closing = self._extract_waveform(closing_theme_audio, target_sr=sample_rate)
            max_samples = int(closing_duration_sec * sample_rate)
            if closing.shape[-1] > max_samples:
                closing = closing[:, :, :max_samples]
            segments.append(closing)

        # Match channel counts across all segments
        max_channels = max(s.shape[1] for s in segments)
        matched = []
        for s in segments:
            while s.shape[1] < max_channels:
                s = torch.cat([s, s[:, :1, :]], dim=1)
            matched.append(s)

        # Assemble with real crossfade overlaps between adjacent segments
        # Instead of hard-cutting, we overlap the tail of segment A with the
        # head of segment B using equal-power (sqrt) fades for smooth transitions.
        episode_waveform = matched[0]
        for i in range(1, len(matched)):
            nxt = matched[i]
            xf = min(xfade_samples, episode_waveform.shape[-1], nxt.shape[-1])
            if xf > 0:
                # Equal-power crossfade curves (sqrt for constant energy)
                t = torch.linspace(0.0, 1.0, xf, device=episode_waveform.device)
                fade_out = torch.sqrt(1.0 - t)  # tail of current segment
                fade_in = torch.sqrt(t)          # head of next segment

                # Overlap region: blend tail of current with head of next
                tail = episode_waveform[:, :, -xf:] * fade_out
                head = nxt[:, :, :xf] * fade_in
                blended = tail + head

                # Stitch: everything before overlap + blended + remainder of next
                episode_waveform = torch.cat([
                    episode_waveform[:, :, :-xf],
                    blended,
                    nxt[:, :, xf:]
                ], dim=-1)
            else:
                # Fallback: straight concat if segments too short for crossfade
                episode_waveform = torch.cat([episode_waveform, nxt], dim=-1)

        log.info("[EpisodeAssembler] Assembled %d segments with %dms crossfades",
                 len(matched), crossfade_ms)

        # INTERSTITIAL CUES GO INTO THE MASTER HERE, before anything snapshots,
        # levels or writes it. SceneSequencer leaves a silent gap for every
        # music_inter line; the cue fills it. Mixed any later, the cue reaches
        # only the returned tensor while <ep>_master.wav -- the file the mux
        # publishes and the video lanes condition on -- keeps the silence.
        # Before the foley snapshot too, so the provisional master carries it.
        if _cue_manifest is not None and music_cue_audio is not None:
            episode_waveform = self._mix_interstitial_cues(
                episode_waveform,
                sample_rate=sample_rate,
                shift_samples=_scene_shift_samples(
                    segments, opening_theme_audio is not None, xfade_samples),
                music_cue_audio=music_cue_audio,
                cue_manifest=_cue_manifest,
                owns_waveform=len(matched) > 1,
            )

        # Final loudness master (post-crossfade): measure integrated LUFS, apply
        # ONE linear gain to the delivery target, then a true-peak safety rail.
        # `sample_rate` is passed because the meter needs it, and `ceiling_dbfs`
        # is passed EXPLICITLY rather than left to the silent default, so the
        # ceiling stays visible at the call site.
        # Deterministic. Override the target with OTR_MASTER_TARGET_LUFS.
        # ON A FOLEY ROUTE THE DELIVERY GAIN MOVES, IT DOES NOT DISAPPEAR --
        # and getting that distinction wrong in either direction is a defect.
        #
        # The foley bed is mixed under this master at OTR_MasterAudioMux, four
        # topological stages later. Levelling here AND mixing there would apply
        # 0.80 to an already--14 LUFS master and 0.20 to un-levelled VAE audio,
        # then a third gain over the result -- contradicting the operator's
        # ruling that the ratio is set once and ONE delivery gain follows.
        #
        # BUT SIMPLY SKIPPING THE PASS WOULD BREAK ANOTHER CONSUMER. This
        # node's episode_audio output fans out to OTR_SignalLostVideo (node 12),
        # which receives the POST-LUFS tensor today; skipping would make
        # procgen hotter on foley episodes only, for no reason connected to
        # the bed.
        #
        # So the pass still RUNS and the returned AUDIO stays byte-identical
        # for it. What changes is only which waveform is written to the
        # WAV the mux later reads: the PRE-loudness one, snapshotted here. The
        # mux mixes into that and performs the single delivery gain itself --
        # unconditionally, even when every splat turns out to be silence, so a
        # foley episode can never ship un-levelled.
        _foley_route = False
        try:
            from ._otr_video_engines import foley_stems as _foley
            _foley_route = _foley.is_foley_route(video_policy_json)
        except Exception as _froute_exc:  # noqa: BLE001 -- never blocks audio
            log.warning(
                "[EpisodeAssembler] could not read the video policy (%s); "
                "treating this as a non-foley episode", _froute_exc)
        _provisional_waveform = (
            episode_waveform.clone() if _foley_route
            and hasattr(episode_waveform, "clone") else None)
        episode_waveform, _loud = _master_loudness(
            episode_waveform, ceiling_dbfs=-1.0, sample_rate=sample_rate)
        if _provisional_waveform is not None:
            log.info(
                "[EpisodeAssembler] FOLEY ROUTE: the master WAV is written "
                "PRE-loudness as a provisional stem; OTR_MasterAudioMux mixes "
                "the foley bed under it and performs the single delivery "
                "loudness pass. episode_audio (SignalLostVideo) still "
                "carries the levelled tensor.")
        if _loud.get("mode") == "lufs":
            log.info(
                "[EpisodeAssembler] Final loudness master: measured %.2f LUFS "
                "-> target %.1f LUFS (gain %+.2f dB), true-peak ceiling "
                "%.1f dBFS%s (post-crossfade)",
                _loud["measured_lufs"], _loud["target_lufs"], _loud["gain_db"],
                _loud["ceiling_dbfs"],
                ((" [limiter: max %.1f dB, %.1f%% engaged, %d correction(s), "
                  "delivered %s LUFS]") % (
                     float(_loud.get("limiter_max_reduction_db") or 0.0),
                     100.0 * float(_loud.get("limiter_engaged_fraction") or 0.0),
                     int(_loud.get("limiter_corrections") or 0),
                     _loud.get("delivered_lufs"))
                 if _loud.get("peak_limited") else ""))
        else:
            log.info(
                "[EpisodeAssembler] Final loudness master: %s path, makeup %s, "
                "ceiling %s dBFS (post-crossfade)",
                _loud.get("mode"), _loud.get("makeup_db"),
                _loud.get("ceiling_dbfs"))

        # Chunk-E GATE 1: write the frozen master mix to a standalone WAV
        # so OTR_MasterAudioMux can source audio from the audio pipeline
        # directly (decoupled from the procgen MP4 / OTR_SignalLostVideo).
        # Uses Python stdlib `wave` (always available). A failed save stops the
        # run (below): the final mux refuses an episode without this file.
        _master_wav_sha256 = ""
        try:
            import wave as _wave_mod
            import pathlib as _pathlib

            # Derive audio dir from the in-flight ledger path.  The
            # ledger lives at <ep_root>/audio/<id>_ledger.json so its
            # parent IS the episode audio dir.
            _wav_dir = None
            _ep_id = ""
            try:
                from . import _otr_ledger as _OTRL_wav  # type: ignore
                _lp = _OTRL_wav.in_flight_ledger_path()
                if _lp is not None:
                    _wav_dir = _pathlib.Path(_lp).parent
                    # Ledger filename is <episode_id>_ledger.json
                    _ep_id = _pathlib.Path(_lp).stem.replace("_ledger", "")
            except Exception:  # noqa: BLE001
                pass

            if _wav_dir is None:
                # Headless / no ledger: the pack's own in-tree tmp tier, so the
                # mux and the render batch -- which read only inside the
                # approved folders (2026-10-18) -- can still open it. The
                # system temp dir is the last resort when even that is
                # unresolvable.
                try:
                    from ._otr_paths import otr_shared_tmp_dir as _tmp_tier
                    _wav_dir = _pathlib.Path(str(_tmp_tier()))
                except Exception:  # noqa: BLE001
                    import tempfile as _tempfile
                    _wav_dir = _pathlib.Path(_tempfile.gettempdir())
                _ep_id = "otr_episode"

            _wav_dir.mkdir(parents=True, exist_ok=True)
            _master_wav = str(_wav_dir / f"{_ep_id}_master.wav")

            # Save 16-bit PCM WAV (lossless; same format video_engine.py
            # uses for the tmp audio muxed into the procgen MP4).
            # THE ONE PLACE THE FOLEY ROUTE CHANGES WHAT LANDS ON DISK.
            # Non-foley episodes write the levelled master exactly as before.
            _wav_source = (_provisional_waveform
                           if _provisional_waveform is not None
                           else episode_waveform)
            _ew_np = _wav_source.detach().cpu() if hasattr(_wav_source, "detach") else _wav_source
            import numpy as _np_wav
            _pcm16 = (_ew_np.numpy() * 32767).clip(-32768, 32767).astype(_np_wav.int16)
            # episode_waveform is (1, channels, samples) or (channels, samples)
            if _pcm16.ndim == 3:
                _pcm16 = _pcm16[0]          # drop batch dim -> (channels, samples)
            _n_ch = int(_pcm16.shape[0])
            _n_samp = int(_pcm16.shape[1])
            # WAV wants interleaved (samples, channels) in C order
            _pcm16_interleaved = _pcm16.T.copy(order="C")

            with _wave_mod.open(_master_wav, "wb") as _wf:
                _wf.setnchannels(_n_ch)
                _wf.setsampwidth(2)          # 16-bit
                _wf.setframerate(int(sample_rate))
                _wf.writeframes(_pcm16_interleaved.tobytes())

            output_path = _master_wav
            try:
                _master_wav_sha256 = _sha256_file(_master_wav)
            except Exception as _hash_exc:  # noqa: BLE001 -- nonterminal receipt
                # The already-closed WAV remains a valid deliverable and the
                # existing render-driver path fallback stays available. A
                # receipt failure is LOUD, but must not relabel good audio as
                # "video-only" or erase the asset path.
                log.warning(
                    "[EpisodeAssembler] master WAV identity receipt failed "
                    "(audio remains usable): %s",
                    _hash_exc,
                )
            log.info(
                "[EpisodeAssembler] master WAV saved -> %s (sha256=%s)",
                _master_wav,
                _master_wav_sha256[:12],
            )
        except Exception as _wav_exc:  # noqa: BLE001
            # The final mux cannot run without this file, so going on would
            # only spend the whole video render first (review, 2026-11-29).
            raise RuntimeError(
                "[EpisodeAssembler] the master WAV could not be saved (%s: %s). "
                "The episode cannot be mixed without it, so the run stops here "
                "rather than after the video render."
                % (type(_wav_exc).__name__, _wav_exc)) from _wav_exc

        from datetime import datetime as _dt
        audio_out = {"waveform": episode_waveform, "sample_rate": sample_rate}

        total_sec = episode_waveform.shape[-1] / sample_rate
        info_dict = {
            "title": episode_title,
            # Which rung of the shared title chain answered. Cheap to carry and
            # it is the first thing worth knowing when a title reads wrong.
            "title_source": _title_source,
            "duration_sec": round(total_sec, 1),
            "duration_min": round(total_sec / 60, 1),
            "sample_rate": sample_rate,
            "channels": episode_waveform.shape[1],
            "output_path": output_path,
            "timestamp": _dt.now().isoformat(),
        }
        info = json.dumps(info_dict, indent=2)

        log.info("[EpisodeAssembler] '%s' (title from %s) - %.1f min",
                 episode_title, _title_source, total_sec / 60)

        # Schema l3 ledger write-back: phase_ms.episode_assembler +
        # audio_gates "post_episode_assembler" sha256 + BUG-LOCAL-106
        # opening-theme offset shift on lines[].start_s and
        # clips[].start_s. Best-effort; failures are warned not raised, except
        # that the shifted timing must reach disk: video, captions and credits all
        # read the ledger, and an unsaved shift leaves them early by the length
        # of the opening theme (review, 2026-11-29).
        _ledger_unsaved = None
        try:
            from . import _otr_ledger as _OTRL  # type: ignore
            _phase_ms = int((_time.time() - _phase_t0) * 1000)
            # BUG-LOCAL-021 (Phase G): use in-flight singleton, not mtime
            # walker. See _otr_ledger.in_flight_ledger_path docstring.
            _ledger_p = _OTRL.in_flight_ledger_path()
            if _ledger_p is not None:
                _led = _OTRL.load_ledger_safe(_ledger_p)
                if _led is None:
                    _ledger_unsaved = str(_ledger_p)
                if _led is not None:
                    if _cue_manifest is not None:
                        _CM.reconcile_ledger_music(
                            _led, _cue_manifest, allow_create=True,
                        )
                    if _master_wav_sha256:
                        _stamp_master_audio_identity(
                            _led, _master_wav_sha256)
                    _stamp_master_wav_flavour(
                        _led,
                        MASTER_WAV_PRE_LOUDNESS if _provisional_waveform
                        is not None else MASTER_WAV_DELIVERY_LEVELLED)
                    _OTRL.record_phase_ms(_led, "episode_assembler", _phase_ms)
                    # post_episode_assembler audio gate.
                    _ew_cpu = (
                        episode_waveform.detach().cpu().numpy()
                        if hasattr(episode_waveform, "detach")
                        else episode_waveform
                    )
                    _wb = bytes(_OTRL.leading_audio_bytes(
                        _ew_cpu, _OTRL.GATE_HASH_BYTES))
                    _sample_count = int(episode_waveform.shape[-1])
                    _gate = _OTRL.audio_gate_record(
                        gate_name="post_episode_assembler",
                        waveform_bytes=_wb,
                        dur_s=float(total_sec),
                        sample_count=_sample_count,
                        sample_rate=int(sample_rate),
                    )
                    _OTRL.append_audio_gate(_led, _gate)

                    # BUG-LOCAL-106: shift lines[].start_s and
                    # clips[].start_s by the actual master-timeline
                    # offset of the scene audio. Compute the offset
                    # from the segments that were prepended BEFORE
                    # the scene segment. With the equal-power
                    # crossfade in this method, scene audio starts
                    # at (sum of pre-scene segment lengths) -
                    # (number of crossfades crossed * xfade_samples).
                    # Most builds: opening_theme prepended -> scene
                    # starts at opening_theme_dur_samples - xfade.
                    # Compute generically: segments[] is built in
                    # order, scene_audio is at index `_scene_idx`.
                    # _shift_samples = sum of all segments before
                    # scene minus xfade_samples * num_crossfades.
                    try:
                        # The same arithmetic the interstitial mix used
                        # above, from the same function, so a cue's
                        # stamped position and the samples it was mixed
                        # into cannot disagree.
                        _shift_samples = _scene_shift_samples(
                            segments, opening_theme_audio is not None,
                            xfade_samples)
                        _shift_s = float(_shift_samples) / float(sample_rate)
                        _shift_known = True
                    except Exception:
                        _shift_s = 0.0
                        _shift_known = False

                    _shifted_lines = 0
                    _shifted_clips = 0
                    # A zero shift is promoted too: with no opening theme the
                    # scene IS the master timeline, and a row left in
                    # scene_audio space stopped the foley mix after every
                    # clip had rendered.
                    if _shift_known:
                        for _ln in (_led.get("lines") or []):
                            # Only shift entries that are in
                            # scene-audio space (set by SceneSequencer
                            # write-back). Avoids double-shifting on
                            # re-runs. One loop covers every positioned
                            # lines[] row.
                            if (
                                _ln.get("start_s_space") == "scene_audio"
                                and isinstance(_ln.get("start_s"), (int, float))
                            ):
                                _ln["start_s"] = float(_ln["start_s"]) + _shift_s
                                _ln["start_s_space"] = "master_mix"
                                _shifted_lines += 1
                        for _cl in (_led.get("clips") or []):
                            # clips[] start_s is currently written by
                            # BatchHumoRender BEFORE EpisodeAssembler
                            # in some workflow orderings. If clips
                            # already exist when this runs, shift
                            # them too. Use a flag to be idempotent.
                            if _cl.get("start_s_space") in (None, "scene_audio") and isinstance(_cl.get("start_s"), (int, float)):
                                _cl["start_s"] = float(_cl["start_s"]) + _shift_s
                                _cl["start_s_space"] = "master_mix"
                                _shifted_clips += 1

                    # 720-bakeoff C3 (MF-H): promote every positioned
                    # interstitial from scene-audio to master-mix space even
                    # when the numeric offset is exactly zero (no opening
                    # theme).  Gating this on ``_shift_s > 0`` left valid
                    # zero-offset cues unmirrorable.
                    _shifted_music = 0
                    for _mrow in (_led.get("music") or []):
                        if (
                            _mrow.get("start_s_space") == "scene_audio"
                            and isinstance(_mrow.get("start_s"), (int, float))
                        ):
                            _mrow["start_s"] = (
                                float(_mrow["start_s"]) + _shift_s
                            )
                            _mrow["start_s_space"] = "master_mix"
                            _shifted_music += 1
                    if _shifted_music:
                        log.info(
                            "[EpisodeAssembler] BUG-106/C3 music shift: "
                            "+%.3fs applied to/promoted %d interstitial cue(s)",
                            _shift_s, _shifted_music,
                        )

                    # BUG-LOCAL-107: stamp the music cue placements.
                    # Opening theme starts at master t=0 and ends at
                    # opening_theme_dur. Closing theme starts at
                    # (scene_end - xfade) + scene_dur - xfade
                    # = total_master - closing_dur. Write them by
                    # canonical placement match against ledger.music[].
                    
                    # The interstitial cues themselves were mixed into the
                    # master before it was levelled and written (see
                    # _mix_interstitial_cues); here only their rows are stamped.

                    _music_rows = _led.get("music") or []
                    log.info(
                        "[EpisodeAssembler] music_rows=%d segments=%d "
                        "(BUG-LOCAL-130 diagnostic)",
                        len(_music_rows),
                        len(segments) if segments else 0,
                    )
                    if _music_rows and segments:
                        _opening_dur_s = (
                            float(segments[0].shape[-1]) / float(sample_rate)
                            if opening_theme_audio is not None else 0.0
                        )
                        _closing_dur_s = (
                            float(segments[-1].shape[-1]) / float(sample_rate)
                            if closing_theme_audio is not None and len(segments) > 1
                            else 0.0
                        )
                        _master_total_s = (
                            float(episode_waveform.shape[-1]) / float(sample_rate)
                        )
                        for _mc in _music_rows:
                            _placement = _CM.canonical_placement(
                                _mc.get("placement"), _mc.get("cue_id"),
                            )
                            if (
                                _placement == "opening"
                                and opening_theme_audio is not None
                            ):
                                _mc["start_s"] = 0.0
                                _mc["dur_s"] = _opening_dur_s
                                _mc["start_s_space"] = "master_mix"
                            elif (
                                _placement == "closing"
                                and closing_theme_audio is not None
                            ):
                                _mc["start_s"] = max(
                                    0.0, _master_total_s - _closing_dur_s
                                )
                                _mc["dur_s"] = _closing_dur_s
                                _mc["start_s_space"] = "master_mix"
                            elif (
                                _placement == "interstitial" 
                                and _mc.get("anchor_line_id")
                            ):
                                _anchor_id = _mc.get("anchor_line_id")
                                _start_s_master = None
                                _dur_s = 4.0
                                for _ln in (_led.get("lines") or []):
                                    if _ln.get("line_id") != _anchor_id:
                                        continue
                                    _raw_start = _ln.get("start_s")
                                    if not isinstance(_raw_start, (int, float)):
                                        break
                                    if _ln.get("start_s_space") == "master_mix":
                                        _start_s_master = float(_raw_start)
                                    else:
                                        _start_s_master = (
                                            float(_raw_start) + _shift_s
                                        )
                                    _raw_dur = _ln.get("dur_s")
                                    if (
                                        isinstance(_raw_dur, (int, float))
                                        and float(_raw_dur) > 0.0
                                    ):
                                        _dur_s = float(_raw_dur)
                                    break
                                if _start_s_master is not None:
                                    _mc["start_s"] = _start_s_master
                                    _mc["dur_s"] = _dur_s
                                    _mc["start_s_space"] = "master_mix"

                    # BUG-LOCAL-130: the music-line mirror runs unconditionally
                    # on _music_rows (filters per-row for valid start_s_space +
                    # dur_s), NOT nested inside `if _music_rows and segments:`.
                    # Any workflow ordering that left `segments` empty (or any
                    # silent exception in the placement step above) would
                    # otherwise skip the mirror entirely: ledger.music had valid
                    # opening/closing entries but ledger.lines never got music_*
                    # mirror lines, so VideoComposite saw no music timeline and
                    # the audio bookend played without visual coverage.
                    if _music_rows:
                        # ROADMAP P0 step 4c (2026-04-30): mirror music
                        # cues into ledger.lines[] with speaker_role so
                        # downstream visual coverage (post-BUG-129b:
                        # VideoComposite static-radio fill, since
                        # music_* no longer dispatches to HuMo)
                        # has the per-cue ledger entries to walk.
                        #
                        # 2026-04-30 round-robin hardening:
                        #   (a) Chunk music tracks > _MUSIC_MAX_CHUNK_DUR_S
                        #       into multiple sequential entries so
                        #       BatchLTXRender's per-chunk cap doesn't
                        #       leave silent_combined.mp4 shorter than
                        #       the master mix audio (which would let
                        #       VideoComposite's -shortest truncate
                        #       audio at the end of the episode).
                        #   (b) Stamp ``mirrored_from = "music"`` so a
                        #       refresh on re-run can drop stale
                        #       entries before re-mirroring (Gemini's
                        #       append-only-leak catch).
                        #   (c) Sort ledger.lines[] by start_s after
                        #       mirroring so downstream consumers walk
                        #       the timeline in chronological order
                        #       regardless of mirror sequence.

                        # BUG-LOCAL-117e (2026-05-07 PM): 22.0s. An empirical
                        # mega-duration test rendered a 25s @ 832x480 LTX clip
                        # cleanly on RTX 5080 16 GB + 64 GB RAM with no temporal
                        # collapse and no identity drift (i2v anchor + radio
                        # mechanical-scene content). 22s leaves a 3s safety
                        # headroom under the 25s observed ceiling, while letting
                        # opening + closing themes flow as a single continuous
                        # radio scene instead of being chopped into 5s/7s
                        # chunklets that needed concat-stitching. Music cues
                        # route to LTX (not HuMo), so this cap is gated by LTX
                        # coherence, not HuMo's 177-frame ceiling. See the LTX
                        # hardware ceiling of 705 frames (28.16s) and the
                        # clip_length widget default (also 22.0s for parity).
                        _MUSIC_MAX_CHUNK_DUR_S = 22.0

                        _lines_for_music = _led.get("lines") or []

                        # (b) Refresh: drop any prior mirrored music
                        # rows so a re-run with different music config
                        # doesn't leave stale entries behind.  Detect
                        # by mirrored_from marker (set below).
                        _kept = []
                        _removed = 0
                        for _ln in _lines_for_music:
                            if (
                                isinstance(_ln, dict)
                                and _ln.get("mirrored_from") == "music"
                            ):
                                _removed += 1
                                continue
                            _kept.append(_ln)
                        if _removed:
                            log.info(
                                "[EpisodeAssembler] dropped %d stale "
                                "mirrored music line(s) before re-mirror",
                                _removed,
                            )
                        _lines_for_music = _kept

                        _existing_music_ids = {
                            ln.get("line_id") for ln in _lines_for_music
                            if isinstance(ln, dict) and ln.get("line_id")
                        }
                        _PLACEMENT_TO_ROLE = {
                            "opening":   "music_open",
                            "closing":   "music_close",
                        }
                        _appended_music = 0
                        _chunked_cues = 0
                        for _mc in _music_rows:
                            if (
                                _mc.get("start_s_space") != "master_mix"
                                or not isinstance(_mc.get("dur_s"), (int, float))
                                or float(_mc.get("dur_s", 0.0)) <= 0.0
                            ):
                                continue
                            _cue = (_mc.get("cue_id") or "").strip().lower()
                            _placement = _CM.canonical_placement(
                                _mc.get("placement"), _cue,
                            )
                            if _placement == "interstitial":
                                # Writer music_inter is the video beat.
                                # Minting music_<cue>_001 doubled
                                # extract_beats (timed writer + timed
                                # mirror). Open/close still mirror.
                                continue
                            _role = _PLACEMENT_TO_ROLE[_placement]
                            _full_start = float(_mc.get("start_s") or 0.0)
                            _full_dur = float(_mc.get("dur_s"))
                            _description = (
                                _mc.get("description")
                                or _mc.get("title")
                                or f"{_placement} music"
                            )

                            # (a) Chunk math: how many ≤_MUSIC_MAX_CHUNK_DUR_S
                            # chunks does this cue need?  ceil(full_dur / max).
                            # Chunk durations are equal so the boundaries
                            # land cleanly without remainder fragments.
                            _chunk_count = max(
                                1,
                                int(
                                    (_full_dur + _MUSIC_MAX_CHUNK_DUR_S - 1e-6)
                                    // _MUSIC_MAX_CHUNK_DUR_S
                                ),
                            )
                            _chunk_dur = _full_dur / float(_chunk_count)
                            if _chunk_count > 1:
                                _chunked_cues += 1

                            for _chunk_idx in range(_chunk_count):
                                _chunk_start = _full_start + _chunk_idx * _chunk_dur
                                # Namespaced ID per round-robin advice:
                                # "music_<cue>_NNN" never collides with
                                # dialogue line IDs ("l001", "l002").
                                _line_id = (
                                    f"music_{_cue or 'inter'}_"
                                    f"{_chunk_idx + 1:03d}"
                                )
                                if _line_id in _existing_music_ids:
                                    continue
                                _lines_for_music.append({
                                    "line_id":      _line_id,
                                    "speaker":      "RADIO",
                                    "speaker_role": _role,
                                    "text":         (
                                        _description
                                        if _chunk_idx == 0
                                        else f"{_description} (cont. "
                                             f"{_chunk_idx + 1}/"
                                             f"{_chunk_count})"
                                    ),
                                    "start_s":      _chunk_start,
                                    "dur_s":        _chunk_dur,
                                    "start_s_space": "master_mix",
                                    "shot_id":      _mc.get("shot_id"),
                                    # Markers for the refresh logic
                                    # above + future post-mortem.
                                    "mirrored_from":      "music",
                                    "music_cue_id":       _cue or "inter",
                                    "music_chunk_index":  _chunk_idx + 1,
                                    "music_chunk_count":  _chunk_count,
                                })
                                _appended_music += 1

                        # BUG-LOCAL-130 diagnostic: log mirror outcome
                        # ALWAYS, even when 0 lines appended, so silent
                        # zero-mirror runs are visible in the log.
                        log.info(
                            "[EpisodeAssembler] music mirror outcome: "
                            "music_rows=%d appended=%d chunked_cues=%d "
                            "stale_removed=%d existing_music_ids=%d",
                            len(_music_rows), _appended_music,
                            _chunked_cues, _removed,
                            len(_existing_music_ids),
                        )
                        if _appended_music or _removed:
                            # (c) Sort the entire lines[] by start_s
                            # so dialogue + announcer + music
                            # all walk in chronological order.  Lines
                            # without start_s sort to the end via a
                            # large fallback key (they shouldn't exist
                            # post Step 4b/4c but we don't crash on
                            # legacy rows).
                            _lines_for_music.sort(
                                key=lambda _l: (
                                    float(_l.get("start_s"))
                                    if isinstance(_l, dict)
                                    and isinstance(_l.get("start_s"), (int, float))
                                    else 1e18
                                )
                            )
                            _led["lines"] = _lines_for_music
                            log.info(
                                "[EpisodeAssembler] music mirror: "
                                "appended=%d, chunked_cues=%d, "
                                "stale_removed=%d, total_lines=%d "
                                # Music beats past the chunk ceiling are
                                # covered by chained forward segments; keep
                                # this log line describing only machinery
                                # that exists.
                                "(post-BUG-117e: music chunks <= %.1fs "
                                "to fit the LTX 22B 25s safe envelope)",
                                _appended_music, _chunked_cues,
                                _removed, len(_lines_for_music),
                                _MUSIC_MAX_CHUNK_DUR_S,
                            )

                    # BUG-LOCAL-107: append crossfade boundaries to
                    # ledger.transitions[] so post-mortem can audit
                    # the seam between opening->scene and scene->closing.
                    _xfade_ms = int(crossfade_ms)
                    if opening_theme_audio is not None and len(segments) >= 2:
                        _OTRL.append_transition(
                            _led,
                            from_line_id="opening_theme",
                            to_line_id="scene_audio",
                            crossfade_ms=_xfade_ms,
                            boundary_s=(
                                float(segments[0].shape[-1]) / float(sample_rate)
                            ),
                        )
                    if closing_theme_audio is not None and len(segments) >= 2:
                        _OTRL.append_transition(
                            _led,
                            from_line_id="scene_audio",
                            to_line_id="closing_theme",
                            crossfade_ms=_xfade_ms,
                            boundary_s=(
                                float(episode_waveform.shape[-1]) / float(sample_rate)
                                - float(segments[-1].shape[-1]) / float(sample_rate)
                            ),
                        )

                    if _shift_s > 0.0:
                        log.info(
                            "[EpisodeAssembler] BUG-106 master-mix shift: "
                            "+%.3fs applied to %d line(s) + %d clip(s)",
                            _shift_s, _shifted_lines, _shifted_clips,
                        )
                    _gc = _OTRL.lookup_git_commit(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                    if _gc:
                        _OTRL.set_meta(_led, "git_commit", _gc)
                    if not _OTRL.save_ledger_safe(_ledger_p, _led):
                        _ledger_unsaved = str(_ledger_p)
                    log.info(
                        "[EpisodeAssembler] schema-l3 ledger update: "
                        "phase_ms=%d gate=post_episode_assembler dur=%.1fs",
                        _phase_ms, total_sec,
                    )
        except Exception as _meta_exc:
            log.warning(
                "[EpisodeAssembler] schema-l3 ledger update failed: %s", _meta_exc
            )
        if _ledger_unsaved is not None:
            raise RuntimeError(
                "[EpisodeAssembler] the episode ledger %s could not be loaded or "
                "saved after the mix, so its line timing would run early against "
                "the audio. The run stops here rather than render out of sync."
                % os.path.basename(_ledger_unsaved))

        # Path G Option D (Jeffrey 2026-05-18 follow-up to retest
        # #15): emit audio_done signal. Content is informational --
        # the final episode's length + sample rate + segment count
        # so downstream consumers (FLUX deferred loader's
        # gate_signal, primarily) can log the audio-branch outcome
        # at gate fire. Presence is what gates dependency: ComfyUI's
        # executor cannot fire any node taking this STRING as
        # forceInput until EpisodeAssembler.assemble() has returned.
        try:
            _final_waveform = audio_out.get("waveform") if isinstance(audio_out, dict) else None
            if _final_waveform is not None:
                _final_length_samples = int(_final_waveform.shape[-1])
            else:
                _final_length_samples = 0
            _final_sr = (
                audio_out.get("sample_rate")
                if isinstance(audio_out, dict)
                else sample_rate
            )
            _final_length_sec = _final_length_samples / max(1, int(_final_sr or 1))
        except Exception:  # noqa: BLE001
            _final_length_samples = 0
            _final_sr = sample_rate
            _final_length_sec = 0.0

        audio_done = (
            f"audio_done:"
            f"length_sec={_final_length_sec:.2f};"
            f"sample_rate={int(_final_sr or 0)};"
            f"length_samples={_final_length_samples};"
            f"segments={len(segments)}"
        )
        log.info(
            "[EpisodeAssembler] emit audio_done signal: %s", audio_done,
        )
        return (audio_out, output_path, info, audio_done)

    def _mix_interstitial_cues(self, episode_waveform, *, sample_rate,
                               shift_samples, music_cue_audio, cue_manifest,
                               owns_waveform):
        """Mix each anchored interstitial cue into its bridge gap.

        The anchor is the cue's ``music_inter`` line in the in-flight ledger
        (read, never written here). Its ``start_s`` is in scene space as
        SceneSequencer stamped it, or in master space when a re-run already
        shifted it -- both are handled. A cue plays for at most the line's
        ``dur_s`` (MUSIC_BRIDGE_FALLBACK_DUR_S when unstamped), never past the
        end of the master.

        OUT OF PLACE. With no opening or closing theme the episode waveform IS
        the upstream scene tensor, so ``owns_waveform`` is False and the first
        cue mixes into a copy instead of AudioEnhance's cached output. Returns
        the waveform to use from here on; with nothing to mix that is the
        input itself, untouched.

        BEST-EFFORT, AS IT ALWAYS WAS. Every cue is placed before any sample
        is touched; a fault while placing logs a warning and returns the input
        untouched, so a bad cue costs the bridge, never the episode.
        """
        rows = [r for r in (cue_manifest or {}).get("cues", [])
                if r.get("placement") == "interstitial"
                and r.get("anchor_line_id")]
        if not rows:
            return episode_waveform
        try:
            placed = self._place_interstitial_cues(
                rows, total=int(episode_waveform.shape[-1]),
                sample_rate=sample_rate, shift_samples=shift_samples,
                music_cue_audio=music_cue_audio, cue_manifest=cue_manifest)
        except Exception as exc:  # noqa: BLE001 -- a bad cue costs the bridge only
            log.warning("[EpisodeAssembler] interstitial cues not mixed: %s",
                        exc)
            return episode_waveform
        for cue_id, start_s_scene, start_idx, mix_len, cue_wf in placed:
            if not owns_waveform:
                episode_waveform = episode_waveform.clone()
                owns_waveform = True
            # A MONO CUE GOES TO EVERY CHANNEL. The theme ships cues
            # mono_safe ([B, 1, T]) while AudioEnhance hands the assembler a
            # stereo episode, and slicing to the smaller channel count put the
            # act-break bridge in the left ear only (The Last Circuit, L/R RMS
            # 0.19/0.00). The bookend themes are widened the same way above.
            cue_wf = _match_cue_channels(cue_wf, int(episode_waveform.shape[1]))
            channels = min(episode_waveform.shape[1], cue_wf.shape[1])
            episode_waveform[:, :channels, start_idx:start_idx + mix_len] += (
                cue_wf[:, :channels, :mix_len])
            log.info(
                "[EpisodeAssembler] mixed interstitial cue %s at %.2fs (scene) "
                "/ %.2fs (master) window=%d/%d samples",
                cue_id, start_s_scene, start_idx / sample_rate,
                mix_len, int(cue_wf.shape[-1]))
        return episode_waveform

    def _place_interstitial_cues(self, rows, *, total, sample_rate,
                                 shift_samples, music_cue_audio, cue_manifest):
        """Where each interstitial cue goes, as
        ``(cue_id, start_s_scene, start_idx, mix_len, cue_waveform)``. Reads
        the in-flight ledger and slices the music batch; writes nothing."""
        from . import _otr_ledger as _OTRL_mix
        from .otr_shot_lock import MUSIC_BRIDGE_FALLBACK_DUR_S
        ledger_p = _OTRL_mix.in_flight_ledger_path()
        ledger = _OTRL_mix.load_ledger_safe(ledger_p) if ledger_p else None
        if not isinstance(ledger, dict):
            log.warning(
                "[EpisodeAssembler] %d interstitial cue(s) not mixed: no "
                "in-flight ledger to place them", len(rows))
            return []
        lines = {}
        for ln in ledger.get("lines") or []:
            if isinstance(ln, dict):
                lines.setdefault(ln.get("line_id"), ln)  # first wins, as before
        shift_s = float(shift_samples) / float(sample_rate)
        placed = []
        for r in rows:
            line = lines.get(r.get("anchor_line_id"))
            raw_start = (line or {}).get("start_s")
            if not isinstance(raw_start, (int, float)):
                log.warning(
                    "[EpisodeAssembler] interstitial cue %s not mixed: anchor "
                    "%s has no position", r.get("cue_id"),
                    r.get("anchor_line_id"))
                continue
            start_s_scene = float(raw_start)
            if line.get("start_s_space") == "master_mix":
                start_s_scene -= shift_s
            raw_dur = line.get("dur_s")
            gap_s = (float(raw_dur)
                     if isinstance(raw_dur, (int, float)) and float(raw_dur) > 0.0
                     else float(MUSIC_BRIDGE_FALLBACK_DUR_S))
            cue_audio = self._cue_from_batch(music_cue_audio, cue_manifest, r)
            if cue_audio is None:
                continue
            cue_wf = self._extract_waveform(cue_audio, target_sr=sample_rate)
            start_idx = int(shift_samples) + int(start_s_scene * sample_rate)
            if start_idx < 0 or start_idx >= total:
                continue
            mix_len = min(int(cue_wf.shape[-1]),
                          max(1, int(round(gap_s * float(sample_rate)))),
                          total - start_idx)
            if mix_len <= 0:
                continue
            placed.append((r.get("cue_id"), start_s_scene, start_idx, mix_len,
                           cue_wf))
        return placed

    @staticmethod
    def _cue_from_batch(music_cue_audio, manifest, row):
        """Slice one cue out of the padded music batch as a standalone AUDIO
        dict (by manifest sample_count -- never the padded tail, MF-G). Returns
        None when the row is absent or the batch index is out of range."""
        if row is None:
            return None
        wf = (
            music_cue_audio.get("waveform")
            if isinstance(music_cue_audio, dict) else music_cue_audio
        )
        if wf is None:
            return None
        try:
            batch_index = int(row["batch_index"])
            sample_count = int(row["sample_count"])
        except (KeyError, TypeError, ValueError):
            return None
        if batch_index < 0 or batch_index >= int(wf.shape[0]):
            return None
        sliced = wf[batch_index:batch_index + 1, :, :sample_count]  # [1, C, sc]
        sliced = sliced.clone() if hasattr(sliced, "clone") else sliced
        return {
            "waveform": sliced,
            "sample_rate": int(manifest.get("sample_rate")),
        }

    def _extract_waveform(self, audio, target_sr=None):
        """Extract waveform tensor from AUDIO input, resampling to target_sr if needed.

        MusicGen emits at 32 kHz, Bark at 24 kHz, Kokoro at 24 kHz, and the
        main scene bus runs at 48 kHz. Themes coming in on the opening /
        closing inputs must be rate-matched before they can be concatenated
        with the main content, otherwise they play at the wrong speed and
        pitch. Resampling happens here at the concatenation boundary - the
        same pattern SceneSequencer uses for TTS clips via _resample_audio.
        """
        if isinstance(audio, dict):
            wf = audio.get("waveform")
            src_sr = int(audio.get("sample_rate") or 0) or None
        else:
            wf = audio
            src_sr = None
        if wf.dim() == 1:
            wf = wf.unsqueeze(0).unsqueeze(0)
        elif wf.dim() == 2:
            wf = wf.unsqueeze(0)

        if target_sr and src_sr and src_sr != target_sr:
            # Use torchaudio if available for high-quality resampling, fall
            # back to numpy-based _resample_audio (already imported in this
            # module for the TTS bus) for correctness without an extra dep.
            try:
                import torchaudio.functional as AF
                wf = AF.resample(wf, src_sr, target_sr)
            except Exception:
                import numpy as _np
                chans = []
                for c in range(wf.shape[1]):
                    clip_np = wf[0, c].cpu().numpy().astype(_np.float32)
                    resampled = _resample_audio(clip_np, src_sr, target_sr)
                    chans.append(torch.from_numpy(resampled).float())
                wf = torch.stack(chans, dim=0).unsqueeze(0)
            log.info("[EpisodeAssembler] Resampled theme %d Hz -> %d Hz",
                     src_sr, target_sr)
        return wf
