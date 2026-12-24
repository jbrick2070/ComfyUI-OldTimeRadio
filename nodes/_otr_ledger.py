"""
_otr_ledger.py  --  shared ledger I/O helpers for OTR nodes
============================================================

Every OTR node that writes diagnostic fields back to the per-episode
``*_ledger.json`` re-implements roughly the same load-mutate-save
dance (BUG-090 director_raw, BUG-094 line timings, BUG-095 music
wav_paths, BUG-096 line dur_s, BUG-098 cast dedup, BUG-102 clips
warmup_pad_ms, ...). This module consolidates the boilerplate so:

  * Schema version bumps land in exactly one place.
  * sha256-of-first-1KB gate hashing is consistent across nodes.
  * git-commit lookup is identical regardless of caller.
  * Failures degrade silently with a warning rather than crashing
    a 4-hour render -- a missing ledger field is never worth
    aborting the run.

All helpers are best-effort: any I/O exception is caught and logged
at WARNING level. Callers should NEVER let a ledger write-back
failure abort their main work.

Schema version
--------------
Current canonical: see ``CURRENT_SCHEMA_VERSION`` below. The version
string is written to both ``ledger["schema_version"]`` and
``ledger["meta"]["schema_version"]`` -- mirrored locations on every
write. Readers may use either; the freeze validator pins the top-level
value.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

try:
    from ._otr_shared.pathbudget import long_path as _long_path
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared.pathbudget import long_path as _long_path  # type: ignore
from typing import Any, Iterable, Optional

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
try:
    from ._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

try:  # pragma: no cover - package and standalone import styles
    from ._otr_text_metrics import WORD_RE, canonical_char_count, canonical_word_count
except ImportError:  # pragma: no cover
    from _otr_text_metrics import (  # type: ignore
        WORD_RE,
        canonical_char_count,
        canonical_word_count,
    )

log = logging.getLogger("OTR")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CURRENT_SCHEMA_VERSION = "l4-2026-08-07"

"""Set on every ledger write performed via this module. Bump when
adding any field that downstream consumers must check for. Keep the
date suffix so the lineage is greppable.

A ledger already carrying a DIFFERENT version is not promoted on
write-back -- see ``save_ledger_safe``. Migration is a decision, never
a side effect of a post-hoc tool touching an old episode.

Lineage:
  l1-2026-04-24 -- baseline (cast, scenes, shots, lines, sfx, music, clips)
  l2-2026-04-25 -- adds beats[] hierarchy
  l3-2026-04-28 -- diagnostic expansion (meta.phase_ms, audio_gates,
                   text_for_tts, bark_render_ms, warmup_pad_ms,
                   transitions, radio_bookend_path)
  l3-2026-05-02 -- ADDITIVE: meta.paths block resolved at write time so
                   downstream nodes can look up canonical episode dirs
                   without reconstructing them from episode_id (Phase E,
                   BUG-LOCAL-018). Readers should still use
                   ``meta.get("paths")`` so missing-block cases degrade
                   to None rather than KeyError.
  l3-2026-05-08 -- ADDITIVE: BUG-126 telemetry + Cast Contract pre-wiring
                   per round-robin synthesis (ChatGPT gpt-5.5 +
                   Gemini gemini-3.1-pro-preview-customtools).
                   New fields:
                     lines[].oom_recovery_count       (int, default 0)
                     lines[].render_method            (str, default "unknown")
                                                       -- one of: humo_native,
                                                          ltx_native,
                                                          static_radio_fill,
                                                          kokoro_announcer_only,
                                                          unknown
                     lines[].cast_contract_version    (str | None)
                     clips[].humo_oom_recovered       (bool, default False)
                     clips[].humo_oom_recovered_at_chunk (int | None)
                     cast[].voice_spec                (str | None,
                                                       canonical "engine:preset")
                     cast_contract_version            (top-level, str | None)
                     cast_contract                    (top-level, dict | None,
                                                       mirrors CastContract.to_dict)
                     meta.cuda_hard_reset_count       (int, default 0)
                     meta.soak_cap                    (dict)
                     meta.process_runs[]              (append-only list of
                                                       {pid, started_at})
                     meta.audit_verdict               (dict, legacy; no
                                                       live writer)
                   Plus: save_ledger_safe is now ATOMIC via tempfile +
                   os.replace (BUG-LOCAL-127 catch from same round-robin).
                   Soft-deprecated (still written by older producers, do
                   not retire until l4): beats[], total_beats,
                   lines[].boundary, lines[].shot_id, lines[].beat_id,
                   shots[].png_path/start_s/dur_s, lines[].bark_wav_path
                   (use lines[].tts_wav_path going forward, both written
                   during the transition).

  l3-2026-05-14 -- ADDITIVE: meta.news, the news_interpreter brief block
                   wired between style-resolve and cast-lock (f518fb3c).
  l4-2026-08-07 -- REQUIRED, not additive: a provenance-owned ledger must
                   carry meta.spoken_coda_source, the receipt naming which
                   fact the episode actually SPOKE. l4 is what makes that
                   requirement enforceable: an audit can demand the receipt
                   on any ledger newer than the legacy set, and until this bump every live ledger sorted as
                   legacy so the requirement never fired. A dropped receipt
                   was indistinguishable from history, which is how a coda
                   with zero readers survived for months.
  l4-2026-08-07 + ADDITIVE (2026-10-24, no bump): meta.env and
                   meta.env_version, the environment a run rendered on
                   (ComfyUI, every pack, Python, torch, CUDA, GPU, driver,
                   OS; nodes/_otr_shared/env_fingerprint.py). Stamped by
                   Ledger.save on the first save; re-stamped by a replay
                   import. Optional: read with ``meta.get("env")``.

Reader pattern for all l3-2026-05-08 fields: ALWAYS use
``dict.get(field, default)`` with the documented default. Older
ledgers will return the default, newer ledgers return the stamped
value. No KeyError on either side.
"""

# The show prefix every archival episode id carries (`signal_lost_<title>_<ts>`).
# Spelled ONCE, here: `otr_master_audio_mux._obs_basename` strips it to build
# the published (watching) name, and `_published_obs_path` below must accept
# that name for this episode. The two disagreeing (PBUG-20260904-06) leaves
# `meta.paths.obs_final` pointing at a file that does not exist.
SHOW_PREFIX = "signal_lost_"

GATE_HASH_BYTES = 1024
"""How many leading bytes of a master audio waveform to feed into
sha256 for the per-gate integrity check. 1 KB is enough to detect
sample-rate / channel / encoding drift but cheap enough to compute
inside a render's hot path. The full audio is NOT hashed -- this is
a tripwire, not a verification suite."""


# ---------------------------------------------------------------------------
# Load / save (best-effort)
# ---------------------------------------------------------------------------

def load_ledger_safe(path: Path) -> Optional[dict]:
    """Read a ledger JSON file. Returns None on any error.

    Callers should treat None as "the ledger isn't usable; skip
    write-back". Errors are logged at WARNING.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        log.warning("[OTR_Ledger] ledger not found: %s", path)
        return None
    except json.JSONDecodeError as exc:
        log.warning("[OTR_Ledger] ledger JSON parse failed (%s): %s", path, exc)
        return None
    except Exception as exc:  # OSError, permissions, etc.
        log.warning("[OTR_Ledger] ledger load failed (%s): %s", path, exc)
        return None


def _published_obs_path(
    published_obs_path: Any,
    *,
    inferred_obs_root: Path,
    episode_id: str,
    obs_title_gloss: str = "",
    episode_iso: str = "",
) -> Optional[Path]:
    """Validate a terminal publisher's OBS path against authorized roots.

    The sibling ``otr/obs`` directory is the normal root. ``OTR_OBS_DIR`` is
    also authorized because the headless launcher may publish to the operator's
    watched Windows tree while ComfyUI writes episode intermediates elsewhere.
    A candidate must already exist, be an MP4, and belong to this episode; an
    arbitrary metadata string can never redirect ``meta.paths``.
    """
    raw = str(published_obs_path or "").strip()
    if not raw:
        return None
    try:
        roots = [inferred_obs_root.resolve()]
        explicit_root = otr_env.get("OTR_OBS_DIR", "").strip()
        if explicit_root:
            roots.append(Path(explicit_root).expanduser().resolve())
        if os.path.isabs(raw):
            candidates = [Path(raw).expanduser().resolve()]
        else:
            norm = raw.replace("\\", "/")
            if "\x00" in norm or ":" in norm or ".." in Path(norm).parts:
                return None
            candidates = []
            if norm.startswith("otr/obs/"):
                tail = norm[len("otr/obs/"):]
                if (
                    inferred_obs_root.name.lower() == "obs"
                    and inferred_obs_root.parent.name.lower() == "otr"
                ):
                    candidates.append((inferred_obs_root / tail).resolve())
                if explicit_root:
                    candidates.append((Path(explicit_root).expanduser() / tail).resolve())
            elif norm.startswith("obs/"):
                tail = norm[len("obs/"):]
                if explicit_root:
                    candidates.append((Path(explicit_root).expanduser() / tail).resolve())
                candidates.append((inferred_obs_root / tail).resolve())
            else:
                candidates.append((inferred_obs_root / norm).resolve())
        candidate = next(
            (c for c in candidates if any(c.parent == root for root in roots) and c.is_file()),
            None,
        )
        if candidate is None:
            return None
        ep = str(episode_id or "").strip().casefold()
        stem = candidate.stem.casefold()
        # The archival name carries the show prefix; the published (watching)
        # name the mux writes drops it. Either form binds the file to THIS
        # episode; a different title or timestamp binds to neither.
        forms = [ep]
        if ep.startswith(SHOW_PREFIX) and len(ep) > len(SHOW_PREFIX):
            forms.append(ep[len(SHOW_PREFIX):])
        # A THIRD ACCEPTED FORM: the two-word gloss plus this episode's
        # identity tail (operator 2026-09-18 -- the obs filename is an index,
        # not the title). The native forms above are KEPT, because they cost
        # nothing: they only ever match a file leading with this episode's own
        # id, which is exactly the name the mux writes when no gloss was
        # minted.
        #
        # NOT "exactly as strong as today" -- the accepted set is a superset,
        # so a second episode rendered in the SAME SECOND with the SAME gloss
        # would bind here. Every other refusal stands: a different gloss, a
        # different timestamp, or a prefix of the id are all still refused.
        # The sanitiser and the tail come from `_otr_shared/obs_name.py` so
        # this and the mux cannot spell the rule differently -- that seam is
        # what came apart in PBUG-20260904-06 and again in PBUG-20260918-09.
        if str(obs_title_gloss or "").strip():
            try:
                from ._otr_shared.obs_name import obs_stem as _obs_stem
            except ImportError:  # pragma: no cover -- flat import harnesses
                from _otr_shared.obs_name import obs_stem as _obs_stem  # type: ignore
            glossed = _obs_stem(obs_title_gloss, episode_id, episode_iso)
            if glossed:
                forms.append(glossed.casefold())
        if not ep or not any(stem == f or stem.startswith(f + "_") for f in forms):
            return None
        if candidate.suffix.casefold() != ".mp4" or not candidate.is_file():
            return None
        return candidate
    except (OSError, RuntimeError, ValueError):
        return None


def _build_meta_paths(
    ledger_path: Path,
    episode_id: str,
    *,
    published_obs_path: Any = "",
    obs_title_gloss: str = "",
    episode_iso: str = "",
) -> dict:
    """Resolve the canonical absolute paths for this episode's per-dir
    workspace, derived from the on-disk ledger location.

    Layout (post 2026-05-02 EVENING reorg):
        output/otr/
          obs/
            <episode_id>.mp4
          episodes/
            <episode_id>/
              audio/<episode_id>_ledger.json
              stills/
              portraits/
              videos/

    Detects layout by checking if the ledger sits two levels under a
    directory literally named "episodes". When detected, returns a fully
    populated paths block with absolute paths for every per-episode
    subdir + the OBS final mp4. When not detected (legacy flat layout
    or test fixtures with arbitrary parents), returns a minimal block
    with just episode_root and audio_dir resolved from the ledger
    location -- no fabricated subdirs.

    BUG-LOCAL-018 (Phase E, 2026-05-02): adding this block lets
    downstream nodes look up canonical paths via
    ``ledger["meta"]["paths"]["audio_dir"]`` instead of reconstructing
    them from episode_id (which would re-introduce the slug-mismatch
    risk Phase C closed). Readers should use ``.get(...)`` with
    default-None so a missing block degrades to None rather than
    KeyError.
    """
    ledger_path = Path(ledger_path).resolve()
    audio_dir = ledger_path.parent
    ep_dir = audio_dir.parent

    try:
        from ._otr_paths import output_root_for_ledger, to_output_relative as _to_rel
    except ImportError:  # pragma: no cover -- flat import harnesses
        from _otr_paths import output_root_for_ledger, to_output_relative as _to_rel  # type: ignore

    parent_of_ep = ep_dir.parent
    is_per_episode = parent_of_ep.name.lower() == "episodes"
    otr_root = parent_of_ep.parent
    is_otr_tree = is_per_episode and otr_root.name.lower() == "otr"

    # The same root the readers infer. It can be None for a flat ledger: the path is
    # then written relative to comfy_output_dir(), or kept whole when it lies
    # outside it. Relative to the episode folder, no reader could find the file.
    anchor = output_root_for_ledger(ledger_path)

    explicit_obs = otr_env.get("OTR_OBS_DIR", "").strip()
    obs_anchor = Path(explicit_obs).expanduser() if explicit_obs else None

    def _rel(p: Path) -> str:
        return _to_rel(p, output_root=anchor, obs_root=obs_anchor)

    paths: dict = {
        "ledger_path": _rel(ledger_path),
        "episode_root": _rel(ep_dir),
        "audio_dir": _rel(audio_dir),
    }

    # Per-episode workspace layout detection: ep_dir's parent must be
    # named "episodes" (case-insensitive on Windows but stored as-is).
    if is_per_episode:
        paths["stills_dir"] = _rel(ep_dir / "stills")
        paths["portraits_dir"] = _rel(ep_dir / "portraits")
        paths["videos_dir"] = _rel(ep_dir / "clips")
        # OBS final lives in the sibling output/otr/obs directory (or the
        # explicitly configured OTR_OBS_DIR split tree). Before publication,
        # keep the historical planned <episode_id>.mp4 pointer. Once the
        # terminal mux publishes, its validated exact filename wins so
        # meta.paths cannot regress to a shorter nonexistent alias on save.
        if is_otr_tree:
            obs_root = otr_root / "obs"
            published = _published_obs_path(
                published_obs_path,
                inferred_obs_root=obs_root,
                episode_id=episode_id,
                obs_title_gloss=obs_title_gloss,
                episode_iso=episode_iso,
            )
            chosen_obs = published or (obs_root / f"{episode_id}.mp4")
            paths["obs_final"] = _rel(chosen_obs)
            paths["obs_dir"] = _rel(chosen_obs.parent)
        paths["layout"] = "per-episode-workspace"
    else:
        paths["layout"] = "legacy-flat"

    return paths


def _where_unserializable(ledger, exc) -> str:
    """`" -- at meta.visual_card (VisualStyleCardModel)"`, or `""`.

    WHY. `json.dumps` names the offending TYPE and nothing else:

        Object of type VisualStyleCardModel is not JSON serializable

    The ledger carries 600+ keys, so that message starts a hunt rather than
    ending one. This has now cost real diagnosis time TWICE in one day --
    PBUG-20260812-02 (a bound method reaching the writer's prompt) and
    PBUG-20260812-04 (a live pydantic model left in `meta` by a `dict.update`).
    Both were one `dict.update` away from any future recurrence, so the class is
    worth naming rather than the instance.

    Runs ONLY on the failure path, so a healthy save pays nothing. Returns ""
    for any non-serialization failure (disk, permissions, rename) and can never
    itself raise -- a diagnostic that throws inside an error handler would
    replace a reported failure with a confusing one.
    """
    try:
        if not isinstance(exc, TypeError) or "not JSON serializable" not in str(exc):
            return ""

        # Container ids already entered. Without this a self-referencing ledger
        # recurses until RecursionError -- which the outer handler would catch,
        # so nothing hangs, but the diagnosis is LOST exactly when the structure
        # is at its most confusing. Cheaper to walk cycles correctly.
        seen = set()

        def walk(node, path):
            if isinstance(node, (str, int, float, bool)) or node is None:
                return None
            if isinstance(node, (dict, list, tuple)):
                if id(node) in seen:
                    return None
                seen.add(id(node))
            if isinstance(node, dict):
                for key, value in node.items():
                    if not isinstance(key, (str, int, float, bool)) and key is not None:
                        return "%s{key %r}" % (path, type(key).__name__)
                    hit = walk(value, "%s.%s" % (path, key) if path else str(key))
                    if hit:
                        return hit
                return None
            if isinstance(node, (list, tuple)):
                for index, value in enumerate(node):
                    hit = walk(value, "%s[%d]" % (path, index))
                    if hit:
                        return hit
                return None
            return "%s (%s)" % (path, type(node).__name__)

        found = walk(ledger, "")
        return " -- at %s" % found if found else ""
    except Exception:  # pragma: no cover -- never mask the real failure
        return ""


def save_ledger_safe(path: Path, ledger: dict) -> bool:
    """Write a ledger dict back to disk with schema_version + meta.paths
    stamped. ATOMIC via tempfile + ``os.replace`` (BUG-LOCAL-127).

    Always sets:
      - ``ledger["schema_version"]``       (see the version policy below)
      - ``ledger["meta"]["schema_version"]``
      - ``ledger["meta"]["paths"]``  (BUG-LOCAL-018, Phase E)

    Version policy: a ledger with NO version, or one already at
    ``CURRENT_SCHEMA_VERSION``, is stamped current. A ledger carrying any
    OTHER version keeps it, gets it mirrored into ``meta`` so the two
    surfaces cannot disagree, and logs a WARNING. Both fields are always
    written -- what changes is whether the value is current or preserved.

    The ``meta.paths`` block is resolved fresh on every save from the
    actual on-disk ``path`` argument. This makes it self-correcting --
    if the per-episode dir was renamed mid-pipeline (Phase B
    rename_episode), the next ledger save reflects the new location
    without any caller having to update it explicitly.

    Atomic write rationale (BUG-LOCAL-127, caught by 2026-05-08
    round-robin): the ledger is the single source of truth for
    every downstream node + the multi-batch resume path. A hard
    CUDA crash during an in-progress write would leave a 0-byte /
    truncated JSON, destroying the production state for that
    episode. Mitigates by writing to ``<path>.tmp.<random>`` in
    the same directory then ``os.replace`` -- atomic on Windows
    NTFS and POSIX.

    Returns True on success, False on failure (always logs WARNING).
    Cleanup: any partial temp file is unlinked on failure.
    """
    try:
        # STAMP THE CURRENT VERSION, OR PRESERVE A FOREIGN ONE. Restamping
        # unconditionally is only safe while nothing older is
        # ever written back -- and post-hoc tools do exactly that over
        # EXISTING episodes (audio_enhance, otr_master_audio_mux, scene_sequencer,
        # otr_video_render_batch). A read-only corpus measurement found
        # 43 of 48 provenance-carrying ledgers predating the spoken-coda
        # receipt: one routine write-back would have promoted each of them past
        # what it actually contains, after which the citation audit reports a
        # receipt they never could have carried as a REGRESSION ON HISTORY.
        # Migration is a decision; it is not a side effect of touching an old
        # episode. This function is the only guard needed because every one of
        # those writers reaches history through here.
        existing_version = ledger.get("schema_version")
        meta = ledger.setdefault("meta", {})
        if (
            isinstance(existing_version, str)
            and existing_version
            and existing_version != CURRENT_SCHEMA_VERSION
        ):
            # Say so out loud. A ledger that stays behind should be observable
            # here, not inferred later from a puzzling audit report.
            log.warning(
                "[OTR_Ledger] preserving schema_version %r on write-back "
                "(current is %r) -- this ledger is NOT migrated",
                existing_version, CURRENT_SCHEMA_VERSION,
            )
            meta["schema_version"] = existing_version
        else:
            ledger["schema_version"] = CURRENT_SCHEMA_VERSION
            meta["schema_version"] = CURRENT_SCHEMA_VERSION
        episode_id = ledger.get("episode_id") or ""
        _gloss = str(meta.get("obs_title_gloss") or "")
        try:
            from ._otr_shared.obs_name import episode_iso as _episode_iso
        except ImportError:  # pragma: no cover -- flat import harnesses
            from _otr_shared.obs_name import episode_iso as _episode_iso  # type: ignore
        _iso = _episode_iso(meta)
        meta["paths"] = _build_meta_paths(
            Path(path),
            str(episode_id),
            published_obs_path=meta.get("obs_final_path"),
            obs_title_gloss=_gloss,
            episode_iso=_iso,
        )
        # A validated terminal publication has one canonical relative spelling
        # at both metadata surfaces. Pre-publication ledgers intentionally have
        # no obs_final_path claim and retain only the historical planned path.
        if meta.get("obs_final_path"):
            _lp = Path(path).resolve()
            _inferred_obs_root = (
                _lp.parents[3] / "obs"
                if (
                    len(_lp.parents) >= 4
                    and _lp.parents[2].name.lower() == "episodes"
                    and _lp.parents[3].name.lower() == "otr"
                )
                else _lp.parent
            )
            candidate = _published_obs_path(
                meta.get("obs_final_path"),
                inferred_obs_root=_inferred_obs_root,
                episode_id=str(episode_id),
                obs_title_gloss=_gloss,
                episode_iso=_iso,
            )
            chosen_obs = str(meta["paths"].get("obs_final") or "")
            if candidate is not None and chosen_obs:
                meta["obs_final_path"] = chosen_obs
        # Every finished episode is published to OBS (operator ruling
        # 2026-10-15), so the ledger no longer strips its OBS pointers when the
        # rights receipt says the source did not clear: the receipt stays on the
        # ledger as a record, and the pointers tell the truth about where the
        # episode went.
        payload = json.dumps(ledger, indent=2, ensure_ascii=False)
        target = Path(path)
        # tempfile.mkstemp in the SAME dir as the target so os.replace
        # is a same-filesystem atomic rename (cross-fs replace can
        # fail with EXDEV on POSIX; on NTFS it's still atomic but
        # slower). Prefix is hidden + descriptive for forensic value.
        tmp_dir = str(target.parent) if target.parent.exists() else None
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".ledger.save.",
            suffix=".tmp.json",
            dir=tmp_dir,
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    # fsync can fail on some Windows file systems
                    # (network drives, filesystems without flush
                    # support). Non-fatal; the write itself flushed.
                    pass
            # `target` can be over MAX_PATH on a long install root; the
            # temp file never is, because it is named by mkstemp.
            os.replace(tmp_name, _long_path(str(target)))
        except Exception:
            # Clean up the partial temp so we don't leave debris.
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return True
    except Exception as exc:
        log.warning("[OTR_Ledger] ledger save failed (%s): %s%s",
                    path, exc, _where_unserializable(ledger, exc))
        return False


# ---------------------------------------------------------------------------
# Auto-discover most recent ledger in the canonical audio dir
# ---------------------------------------------------------------------------

def in_flight_ledger_path() -> Optional[Path]:
    """Return the in-flight Ledger singleton's on-disk path.

    BUG-LOCAL-021 (Phase G, 2026-05-03): in-flight write-back paths use this
    rather than ``find_most_recent_ledger``. The mtime walker can return a stale
    leftover ledger across queue boundaries (proven by the FLUX radio
    bookend stamping to a 6-day-old episode on the 2026-05-02 soak). The
    in-flight singleton's ``path`` property advances correctly through
    ``Ledger.rename_episode`` (Phase B), so it tracks the active episode
    by construction. The singleton lookup is non-creating; a metadata
    write-back helper must never create a placeholder ledger merely by
    asking what episode is in flight.

    ComfyUI sequential queue + ``LLMScriptWriter.IS_CHANGED = time.time()``
    prevent the singleton from going stale across queued runs. Falls back
    to ``find_most_recent_ledger`` for headless/standalone production
    scenarios where no LLMScriptWriter has run in this process.

    ``OTR_TEST_MODE=1`` is intentionally stricter: tests may inject a saved
    singleton path, but a missing singleton must not mtime-walk the operator's
    live ComfyUI output tree and mutate a real production ledger.

    Returns the path on success, None on miss. Never raises.
    """
    try:
        # Late import: production_ledger imports _otr_ledger at class-init
        # for the SCHEMA_VERSION; doing the reverse import at module load
        # would cycle. Late-binding inside the function is safe.
        try:
            from . import production_ledger as _PL  # type: ignore
        except ImportError:
            import production_ledger as _PL  # type: ignore
        led = _PL.peek_ledger() if hasattr(_PL, "peek_ledger") else None
        if led is not None:
            p = Path(led.path)
            if p.exists():
                return p
            # Singleton's path doesn't exist on disk (rare: rename failed
            # silently, or singleton initialized but never .save()'d). Fall
            # through to legacy walker.
            log.debug(
                "[OTR_Ledger] in_flight singleton path %s not on disk; "
                "checking fallback path", p,
            )
        else:
            log.debug("[OTR_Ledger] no in-flight singleton; checking fallback path")
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "[OTR_Ledger] in_flight singleton lookup failed (%s); "
            "checking fallback path", exc,
        )
    if otr_env.get("OTR_TEST_MODE") == "1":
        log.info(
            "[OTR_Ledger] test mode: no saved singleton ledger; "
            "skipping mtime walker fallback"
        )
        return None

    # Last-resort fallback: legacy mtime walker. Standalone/headless
    # production paths without an active singleton can still find a ledger
    # this way.
    try:
        try:
            from . import _otr_paths as _P
        except ImportError:
            import _otr_paths as _P  # type: ignore
        # The per-episode workspace is the only contract (no flat audio dir).
        return find_most_recent_ledger([_P.otr_episodes_root()])
    except Exception as exc:  # noqa: BLE001
        log.warning("[OTR_Ledger] fallback mtime walker failed: %s", exc)
        return None


def find_most_recent_ledger(audio_dirs: Iterable[Path]) -> Optional[Path]:
    """Search the supplied dirs for ``*_ledger.json`` and return the
    newest by mtime. Returns None if no candidates found.

    Walks each given dir at ONE level only:
      ``<dir>/<episode_id>/audio/*_ledger.json``  (per-episode workspace
      layout, post 2026-05-02 EVENING reorg -- see
      ``otr_episodes_root()`` in ``_otr_paths``)

    BUG-LOCAL-103 (2026-04-29 morning): ``pending_*_ledger.json`` files are
    INCLUDED in the glob. BatchBark / SceneSequencer / AudioEnhance /
    EpisodeAssembler all run while the ledger is still
    ``pending_<title>_ledger.json`` (LLMScriptWriter creates the pending
    file; SignalLostVideo renames it once the audio title is finalized), so
    filtering pending_* would make those four nodes' write-backs no-op
    because they could not find the in-flight ledger. mtime sort still
    prefers the newest, so a renamed canonical ledger naturally wins after
    rename.
    """
    candidates: list[Path] = []
    for d in audio_dirs:
        try:
            d = Path(d)
            if not d.exists():
                continue
            # Per-episode workspace layout (post 2026-05-02 EVENING):
            # ledgers under <dir>/<episode_id>/audio/*_ledger.json.
            # OH-1 (output-tree contract 2026-06-11): SKIP `_`-prefixed
            # reserved system entries (episodes/_shared is never an
            # episode) -- ledger auto-pick must not treat the system
            # tier as an episode dir.
            candidates.extend(
                p for p in d.glob("*/audio/*_ledger.json")
                if not p.parent.parent.name.startswith("_"))
        except Exception as exc:
            log.warning("[OTR_Ledger] ledger glob failed in %s: %s", d, exc)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


# ---------------------------------------------------------------------------
# Per-line / per-clip patching
# ---------------------------------------------------------------------------

def patch_line_fields(
    ledger: dict,
    line_id: str,
    fields: dict,
) -> bool:
    """Merge ``fields`` into ``ledger["lines"][i]`` for the line whose
    ``line_id`` matches. Returns True if a row was updated, False if
    no matching line was found.
    """
    lines = ledger.get("lines") or []
    for ln in lines:
        if ln.get("line_id") == line_id:
            ln.update(fields)
            return True
    return False



def patch_line_text(
    ledger: dict,
    line_id: str,
    text: str,
) -> bool:
    """Atomic update of ``line["text"]`` + the derived ``char_count``
    and ``word_count`` fields for the line whose ``line_id`` matches.

    Mandatory at every text-mutation site (e.g. the script-critic
    REVISE path). Recomputing the metrics in lockstep with text
    prevents drift from the writer's initial-stamp formula -- naive
    callers who set ``line["text"]`` without recomputing the counts
    will leave downstream budget consumers reading stale numbers.

    Returns True if a row was updated, False if no matching line was
    found. Pure mutator, never raises on shape errors.
    """
    if not isinstance(ledger, dict):
        return False
    safe_text = text or ""
    fields = {
        "text": safe_text,
        "char_count": canonical_char_count(safe_text),
        "word_count": canonical_word_count(safe_text),
    }
    return patch_line_fields(ledger, line_id, fields)




# ---------------------------------------------------------------------------
# Per-line audio render metadata (BUG-LOCAL-030 audit-completion, 2026-05-03 EVENING)
# ---------------------------------------------------------------------------
#
# Explicit forensic provenance for every per-line audio render
# (Bark / Kokoro / MusicGen / AudioGen) in the ledger, so an audit can see
# which engine, voice and render produced each line.
#
# Five per-line fields any audio node can stamp:
#   - tts_engine       : "bark" | "kokoro" | "musicgen" | "audiogen"
#   - voice_preset     : the voice/instrument slot used
#   - render_ms        : wall-clock generation time
#   - generated_dur_s  : actual generated audio duration (vs scheduled dur_s)
#   - audio_sample_hash: SHA8 of leading audio bytes — forensic byte-identity
#
# audio_sample_hash is the killer field: lets a future C7 audit confirm
# "same input → same audio bytes" without keeping the bytes themselves.

def leading_audio_bytes(waveform, n_bytes):
    """Return exactly ``waveform.tobytes()[:int(n_bytes)]``, without
    serializing the whole buffer when it is an ordinary numeric array.

    A master waveform is hundreds of MB and every caller wants only its first
    ``GATE_HASH_BYTES``, so ``tobytes()`` followed by a slice copies the entire
    episode to keep one kilobyte. For an exact ``numpy.ndarray`` of a plain
    numeric dtype (bool, int, uint, float or complex) and ``n_bytes >= 0`` this
    serializes only the first ``ceil(n_bytes / itemsize)`` elements, taken in C
    order through ``ndarray.flat``, so no flatten, ravel, contiguous or dtype
    copy of the whole array is made whatever its layout (Fortran order,
    transposed, sliced, negative strides, big-endian). Every other input -- a
    negative ``n_bytes``, another dtype, a numpy subclass, a duck type -- takes
    the original ``waveform.tobytes()[:int(n_bytes)]`` path, so its result and
    its exceptions are unchanged. ``int(n_bytes)`` is evaluated exactly once
    either way. The one deliberate difference: a fast-path array too large to
    serialize at all (a huge broadcast view, say) yields its leading bytes
    instead of raising MemoryError.

    numpy is looked up in ``sys.modules`` and never imported: an ``ndarray``
    cannot exist unless numpy is already loaded, and this module has to stay
    importable without it.
    """
    np = sys.modules.get("numpy")
    if (np is not None and type(waveform) is np.ndarray
            and waveform.dtype.kind in "biufc"):
        n = int(n_bytes)
        if n >= 0:
            count = min(waveform.size, -(-n // waveform.dtype.itemsize))
            return waveform.flat[:count].tobytes()[:n]
        return waveform.tobytes()[:n]
    return waveform.tobytes()[:int(n_bytes)]


def compute_audio_sample_hash(
    waveform_bytes_or_array,
    n_bytes: int = 1024,
) -> str:
    """Compute an 8-char SHA256 hex hash of the leading ``n_bytes`` of
    audio bytes. Tripwires any change to the audio payload, sample rate
    handling, or padding behavior.

    Accepts:
      - ``bytes`` directly (already-extracted leading slice)
      - numpy ndarray (the leading ``n_bytes`` of ``.tobytes()``, via
        ``leading_audio_bytes``, which does not serialize the whole buffer)
      - torch.Tensor (``.detach().cpu().numpy()``, then the same)

    Returns a lowercase 8-char hex string. Returns ``""`` on any
    extraction failure (best-effort; never raises).
    """
    import hashlib
    try:
        if isinstance(waveform_bytes_or_array, (bytes, bytearray)):
            head = bytes(waveform_bytes_or_array)[:int(n_bytes)]
        else:
            # numpy or torch — duck-type via .tobytes() / .detach().cpu().numpy()
            arr = waveform_bytes_or_array
            if hasattr(arr, "detach"):
                arr = arr.detach().cpu().numpy()
            if hasattr(arr, "tobytes"):
                head = leading_audio_bytes(arr, n_bytes)
            else:
                return ""
        return hashlib.sha256(head).hexdigest()[:8]
    except Exception:  # noqa: BLE001
        return ""


def stamp_per_line_audio_meta(
    ledger: dict,
    line_id: str,
    *,
    tts_engine: str,
    voice_preset: str = "",
    render_ms: Optional[int] = None,
    generated_dur_s: float = 0.0,
    audio_sample_hash: str = "",
    audio_cache_key: str = "",
    audio_sha256: str = "",
    provider_model_id: str = "",
    sample_rate: int = 0,
    voice_floor: str = "",
    voice_floor_words: int = 0,
) -> bool:
    """Stamp per-line audio render metadata. Wraps ``patch_line_fields``.

    Skips empty values so callers can pass a partial bundle without
    overwriting fields they didn't compute. ``render_ms`` uses ``None``
    (default) to mean "skip"; an explicit ``0`` is a valid persisted value
    -- the cache-hit path stamps ``render_ms=0`` to mean "no generation
    time consumed" and MUST land on disk.

    New optional kwargs (cloud-audio-cache chunk 2, 2026-08-08):
    ``audio_cache_key`` / ``audio_sha256`` / ``provider_model_id`` are the
    per-line provenance for the FileAudioCache hit/miss on this line.

    New optional kwargs (audio floor, 2026-09-16): ``voice_floor`` names the
    provider verdict behind a line the provider never delivered, and
    ``voice_floor_words`` is the word count the substituted silence was sized
    from. A floored row carries NO ``audio_sample_hash`` and NO
    ``audio_sha256`` on purpose -- nothing was produced, and a hash would let a
    reader believe a real take exists. ``generated_dur_s`` on such a row is an
    ESTIMATE, and ``voice_floor`` is the flag that says so.

    THESE ARE NAMED PARAMETERS BECAUSE THIS SIGNATURE IS KEYWORD-ONLY AND HAS
    NO ``**kwargs``. An earlier draft of the floor stamped them anyway; the
    resulting ``TypeError`` was swallowed by ``_persist_ledger_stamps``' broad
    except, which then marked EVERY line in the role as failed -- so one
    floored line destroyed the render evidence of every healthy line beside
    it. Caught in review before it ever ran. Add a field here first.

    ``sample_rate`` records the rate the clip actually came back at. It is
    per-line RENDER EVIDENCE: current, bounded, overwritten by a re-render.
    It arrived alongside a ``voice_route_id`` that named the qualified voice
    route a line rendered on; that one left with the routes on 2026-09-24,
    and old ledgers that carry the key simply keep it -- nothing reads it,
    and rewriting shipped episodes to drop a field is not worth a migration.

    Returns True if a row was updated, False if no matching line_id.
    Never raises.
    """
    fields: dict = {"tts_engine": str(tts_engine)}
    if voice_preset:
        fields["voice_preset"] = str(voice_preset)
    if render_ms is not None:
        fields["render_ms"] = int(render_ms)
    if float(generated_dur_s) > 0:
        fields["generated_dur_s"] = float(generated_dur_s)
    if audio_sample_hash:
        fields["audio_sample_hash"] = str(audio_sample_hash)
    if audio_cache_key:
        fields["audio_cache_key"] = str(audio_cache_key)
    if audio_sha256:
        fields["audio_sha256"] = str(audio_sha256)
    if provider_model_id:
        fields["provider_model_id"] = str(provider_model_id)
    # Per-line render evidence, skip-when-empty like every field above, so a
    # caller that did not compute it cannot blank one an earlier role stamped.
    if int(sample_rate or 0) > 0:
        fields["sample_rate"] = int(sample_rate)
    # Skip-when-empty like every field above: a healthy re-render of this line
    # passes no voice_floor and must not be able to blank one, nor stamp one.
    if voice_floor:
        fields["voice_floor"] = str(voice_floor)
    if int(voice_floor_words or 0) > 0:
        fields["voice_floor_words"] = int(voice_floor_words)
    try:
        return patch_line_fields(ledger, line_id, fields)
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Audio gate integrity hashing (CLAUDE.md C7)
# ---------------------------------------------------------------------------

def audio_gate_record(
    gate_name: str,
    waveform_bytes: bytes,
    dur_s: float,
    sample_count: int,
    sample_rate: int,
) -> dict:
    """Build a single ``audio_gates[]`` entry. Caller passes the
    already-extracted leading bytes (typically
    ``leading_audio_bytes(waveform.cpu().numpy(), GATE_HASH_BYTES)``) so this
    helper does no torch I/O.
    """
    h = hashlib.sha256(waveform_bytes).hexdigest()[:32]
    return {
        "gate": str(gate_name),
        "dur_s": float(dur_s),
        "sample_count": int(sample_count),
        "sample_rate": int(sample_rate),
        "sha256_first_kb": h,
    }


def append_audio_gate(
    ledger: dict,
    gate_record: dict,
) -> None:
    """Append a gate record to ``ledger["audio_gates"]``, creating
    the array if absent. No-op-safe (never raises).
    """
    try:
        gates = ledger.setdefault("audio_gates", [])
        gates.append(gate_record)
    except Exception as exc:
        log.warning("[OTR_Ledger] append_audio_gate failed: %s", exc)


# ---------------------------------------------------------------------------
# Meta block (git commit, phase timing, schema version)
# ---------------------------------------------------------------------------

_GIT_COMMIT_CACHE: Optional[str] = None
"""Resolve once per process. The OTR repo's HEAD doesn't change mid-run;
re-shelling out to git for every ledger save wastes a few ms."""


def lookup_git_commit(repo_root: Path) -> Optional[str]:
    """Return the short SHA of HEAD for the repo containing this
    module. Caches the result for the lifetime of the process. Returns
    None if git lookup fails (uninstalled, not a repo, etc.).
    """
    global _GIT_COMMIT_CACHE
    if _GIT_COMMIT_CACHE is not None:
        return _GIT_COMMIT_CACHE
    if not (Path(repo_root) / ".git").exists():
        return None  # a registry install; git would answer for a folder above it
    try:
        out = otr_proc.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(repo_root)),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            _GIT_COMMIT_CACHE = out.stdout.strip() or None
            return _GIT_COMMIT_CACHE
    except Exception as exc:
        log.warning("[OTR_Ledger] git rev-parse failed: %s", exc)
    return None


def set_meta(ledger: dict, key: str, value: Any) -> None:
    """Set ``ledger["meta"][key] = value``, creating ``meta`` if
    absent. No-op-safe.
    """
    try:
        meta = ledger.setdefault("meta", {})
        meta[key] = value
    except Exception as exc:
        log.warning("[OTR_Ledger] set_meta failed (%s): %s", key, exc)


def record_phase_ms(ledger: dict, phase_name: str, ms: int) -> None:
    """Record a node's wall-clock duration into
    ``ledger["meta"]["phase_ms"][phase_name]``. Multiple writes for
    the same phase overwrite (last write wins). Used to surface the
    bottleneck-phase per episode.
    """
    try:
        meta = ledger.setdefault("meta", {})
        phase_ms = meta.setdefault("phase_ms", {})
        phase_ms[str(phase_name)] = int(ms)
    except Exception as exc:
        log.warning("[OTR_Ledger] record_phase_ms failed (%s): %s", phase_name, exc)


# ---------------------------------------------------------------------------
# Transitions (consecutive line boundaries with crossfade)
# ---------------------------------------------------------------------------

def append_transition(
    ledger: dict,
    from_line_id: str,
    to_line_id: str,
    crossfade_ms: int,
    boundary_s: float,
) -> None:
    """Append a transition record to ``ledger["transitions"]``. Used
    by SceneSequencer / EpisodeAssembler to capture the exact
    crossfade overlap between consecutive lines so post-mortem can
    diagnose audio-tail-eating-next-clip-start regressions.
    """
    try:
        transitions = ledger.setdefault("transitions", [])
        transitions.append({
            "from_line_id": str(from_line_id) if from_line_id else None,
            "to_line_id": str(to_line_id) if to_line_id else None,
            "crossfade_ms": int(crossfade_ms),
            "boundary_s": float(boundary_s),
        })
    except Exception as exc:
        log.warning("[OTR_Ledger] append_transition failed: %s", exc)


# Content addressing: any cast-contract version sha must be computed from the
# canonical roster ONLY. It must never include the telemetry fields
# (process_runs, audit_verdict, cuda_hard_reset_count, soak_cap, ...), or
# content addressing breaks across otherwise-identical resumes. The live cast
# path is `nodes/_otr_casting.lock_cast` via `nodes/cast_lock.py`
# (meta.cast_contract, written by OTR_LedgerScriptWriter, read by cast_lock).


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "GATE_HASH_BYTES",
    "load_ledger_safe",
    "save_ledger_safe",
    "find_most_recent_ledger",
    "in_flight_ledger_path",
    "patch_line_fields",
    "patch_line_text",
    "audio_gate_record",
    "append_audio_gate",
    "lookup_git_commit",
    "set_meta",
    "record_phase_ms",
    "append_transition",
]
