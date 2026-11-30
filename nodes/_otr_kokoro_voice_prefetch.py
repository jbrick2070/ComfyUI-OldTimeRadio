"""Fetch Kokoro's voice files ONCE, at its first use, so a fresh install can
speak without the operator downloading anything by hand.

WHY THIS EXISTS (operator, 2026-08-24). Someone installs the pack from the
Comfy registry, clicks Run, and needs a voice. Only two local TTS engines
work with NO user-supplied audio: Bark, whose voices live inside its weights,
and Kokoro, whose voices are separate files. The other two local engines
(`indextts2`, `chatterbox`) both declare `requires_voice_ref = True` --
they CLONE, so they need a reference WAV the user has to supply, and a fresh
install has none.

That left Bark as the only zero-setup option, and Bark is 4.2 GB on disk
against Kokoro's 327 MB -- a 13x tax on exactly the 8 GB tier that can least
afford it. The whole gap was a handful of 523 KB files.

WHEN IT RUNS (registry review, 2026-11-29). It used to run from
`prestartup_script.py` on every boot that lacked the files -- up to ~354 MB
downloaded before the user had placed a node, on machines that might never
use Kokoro. It now runs from `KokoroEngine.begin_episode`, once per episode
until a pass finds nothing missing (`prefetch_before_first_use`), so only a
machine that actually renders with Kokoro downloads anything, and nothing
runs at startup.

WHAT IT DOES NOT DO, and this is the load-bearing part: it does NOT put a
fetch inside the per-line loop. `begin_episode` runs once, BEFORE the first
line; `generate_voice` still refuses to fetch a voice mid-render and raises a
named `EngineUnusable` instead -- a mid-render hub fetch once 404'd and aborted
an entire finished episode (the V-9 rule). A fetch that fails here leaves the
episode exactly where a missing file always left it: refused by name, with the
offline fetch command, before any audio is made.

NEVER FATAL. Every path here is wrapped, a network problem is a log line and
nothing more, and a machine with no internet behaves exactly as before -- the
engine uses whatever voices are already on disk.
"""

from __future__ import annotations

import logging
import os

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat / standalone load
    # STANDALONE LOAD, and the insert belongs HERE, not above the try.
    # `scripts/otr_provision.py` and `otr_make_portable_voice_bank.py` load this
    # file by PATH under a non-package name, deliberately -- "without importing
    # the ComfyUI node package". In that mode the relative rung has no parent
    # package and the flat one needs `nodes/` on sys.path, which those loaders
    # do not add.
    #
    # MUTATING sys.path ONLY IN THIS ARM IS THE POINT (cursor cross-check,
    # 2026-09-04). Doing it before the try would put `nodes/` at sys.path[0] on
    # the ORDINARY packaged import too, which makes the flat spelling
    # resolvable everywhere and invites a SECOND module instance of the owner.
    # Here it runs only when the relative rung has already failed,
    # i.e. only when there is no package instance to duplicate.
    import os as _os_boot
    import sys as _sys_boot
    _NODES_DIR = _os_boot.path.dirname(_os_boot.path.abspath(__file__))
    if _NODES_DIR not in _sys_boot.path:
        _sys_boot.path.insert(0, _NODES_DIR)
    from _otr_shared import env as otr_env  # type: ignore

try:
    from . import _otr_model_pins as _pins
except ImportError:  # pragma: no cover -- flat / standalone load (nodes/ is on sys.path)
    import _otr_model_pins as _pins  # type: ignore

log = logging.getLogger("OTR")

#: The upstream repo. Every file fetched from it is pinned to one commit and
#: checked against its SHA-256 (``_otr_model_pins``, 2026-11-27). This used to
#: say "pinned by name, never by revision", because the torch backend handed
#: KPipeline a bare voice id and KPipeline fetched `main` itself; the backend
#: now reads the voice file this module copies, so a pinned copy is the one
#: the render plays.
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"

#: The ONNX model for the kokoro-onnx backend (Python 3.13 boxes, where the torch
#: `kokoro` package cannot install -- PBUG-20260901-04). One file, fp32, 326 MB:
#: the export kokoro-onnx targets, size parity with the torch `.pth`. Fetched here
#: at the first Kokoro episode ONLY when that backend will be used (see
#: `onnx_backend_wanted`), before any line is spoken.
KOKORO_ONNX_REPO_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
KOKORO_ONNX_FILENAME = "onnx/model.onnx"
#: Where `eng_kokoro` looks for it, relative to the model dir. Duplicated from
#: that module ON PURPOSE (same reason as `_KOKORO_MODEL_SUBDIR` below); the
#: prefetch test pins the two equal.
_KOKORO_ONNX_REL_PATH = os.path.join("onnx", "model.onnx")

#: ENGLISH FIRST -- the 28 British+American ids the show has always fetched.
#: 2026-09-18: admitted non-English Kokoro rows add their .pt list beside
#: these. ``admitted_kokoro_voices()`` is the fetch set; ENGLISH_VOICES stays
#: the English constant tests and the announcer pool pin against.
#:
#: WHY NOT JUST THE FOUR ANNOUNCER VOICES: two characters never share a voice
#: (`_assert_unique_bark_voices` and the casting validator's `taken` set both
#: enforce it), and a cast runs to 6 on the legacy banks and 10 on
#: `scifi_news_pro`. Four voices cannot dress either, and a gender-balanced
#: cast halves the pool again. The British set alone is 4 male + 4 female,
#: which is tight at 6 and cannot serve 10.
#:
#: Both accents are kept on purpose: British for the announcer's house style
#: (the curated pool `eng_kokoro.ANNOUNCER_VOICE_POOL` draws from `b*`), and
#: American to widen character casting so episodes stop sounding like one
#: small repertory company.
ENGLISH_VOICES = (
    # British female / male -- the announcer's home accent.
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    # American female.
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
    "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    # American male.
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "am_santa",
)

#: Where `eng_kokoro` looks. Duplicated from that module ON PURPOSE rather
#: than imported: the provisioning scripts load this file standalone, outside
#: the node package, and the engine imports THIS module, so importing the
#: engine back would be a cycle. The constant is small and the mismatch is
#: guarded by `test_the_prefetch_targets_the_engine_s_own_voices_dir`.
_KOKORO_MODEL_SUBDIR = os.path.join("TTS", "KokoroTTS")


def _models_dir() -> "str | None":
    """ComfyUI's models/ directory, the way the ENGINE will resolve it.

    ComfyUI imports `folder_paths` at the top of main.py and applies
    `--base-directory` / custom paths BEFORE it runs prestartup scripts
    (main.py: apply_custom_paths() then execute_prestartup_script()), so
    `folder_paths.models_dir` is importable and already final here -- and it is
    exactly what `eng_kokoro._kokoro_model_dir()` reads. That keeps a Desktop
    install with a relocated models tree coherent: the file lands where the
    engine looks. Fallback: three levels up from this file (this file sits at
    <comfy>/custom_nodes/<pack>/nodes/), the same derivation
    `prestartup_script.py` uses for HF_HOME.
    """
    try:
        import folder_paths  # type: ignore

        models = getattr(folder_paths, "models_dir", None)
        if models and os.path.isdir(models):
            return models
    except Exception:  # noqa: BLE001 -- not a Comfy process (tests / CLI)
        pass
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        comfy_base = os.path.dirname(os.path.dirname(os.path.dirname(here)))
        models = os.path.join(comfy_base, "models")
        return models if os.path.isdir(models) else None
    except Exception:  # noqa: BLE001 -- boot must never die here
        return None


def _spec_exists(name: str) -> bool:
    """`importlib.util.find_spec` that never raises and never imports: a
    `sys.modules` fake without `__spec__` (the adapter tests do that) makes
    find_spec raise ValueError, and prestartup must not die for a test fixture."""
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


def onnx_backend_wanted() -> bool:
    """Will `eng_kokoro` select the ONNX backend on this interpreter? True when
    forced by OTR_KOKORO_BACKEND=onnx, or when the torch `kokoro` package is
    absent and `kokoro_onnx` is present. Nothing is imported to decide."""
    mode = otr_env.get("OTR_KOKORO_BACKEND", "auto").strip().lower()
    if mode == "onnx":
        return True
    if mode == "torch":
        return False
    return (not _spec_exists("kokoro")) and _spec_exists("kokoro_onnx")


def prefetch_kokoro_onnx_model(*, force: bool = False) -> "dict":
    """Fetch the ONNX model once, at the first Kokoro episode, when the ONNX
    backend will be used.

    Same contract as the voice prefetch: returns a receipt, never raises,
    honours HF_HUB_OFFLINE / OTR_SKIP_KOKORO_PREFETCH, and logs BEFORE the 326 MB
    download starts so a first episode never reads as a hang. `local_dir` is the
    engine's own KokoroTTS dir, so the file lands at
    <models>/TTS/KokoroTTS/onnx/model.onnx with no second copy in the hub cache.
    """
    receipt = {"attempted": 0, "fetched": 0, "skipped_offline": False,
               "present": False, "reason": "", "path": ""}
    models = _models_dir()
    if not models:
        receipt["reason"] = "could not locate ComfyUI models/ directory"
        return receipt
    kokoro_dir = os.path.join(models, _KOKORO_MODEL_SUBDIR)
    dest = os.path.join(kokoro_dir, _KOKORO_ONNX_REL_PATH)
    receipt["path"] = dest
    if os.path.exists(dest) and not force:
        receipt["present"] = True
        return receipt
    if not force and not onnx_backend_wanted():
        receipt["reason"] = "ONNX backend not selected on this interpreter"
        return receipt
    if not force and otr_env.get("HF_HUB_OFFLINE") == "1":
        receipt["skipped_offline"] = True
        receipt["reason"] = "HF_HUB_OFFLINE=1"
        return receipt
    if otr_env.get("OTR_SKIP_KOKORO_PREFETCH") == "1":
        receipt["skipped_offline"] = True
        receipt["reason"] = "OTR_SKIP_KOKORO_PREFETCH=1"
        return receipt
    try:
        import huggingface_hub  # noqa: F401 -- a missing library is a reason, not a crash
    except Exception as exc:  # noqa: BLE001
        receipt["reason"] = f"huggingface_hub unavailable: {exc}"
        return receipt
    receipt["attempted"] = 1
    log.info(
        "OldTimeRadio: fetching the Kokoro ONNX model (%s %s, ~326 MB, one-time) "
        "into %s -- this can take a few minutes on a slow link",
        KOKORO_ONNX_REPO_ID, KOKORO_ONNX_FILENAME, kokoro_dir)
    try:
        os.makedirs(kokoro_dir, exist_ok=True)
        # The pinned commit and SHA-256 (``_otr_model_pins``), with no token:
        # a public repo, and a fetch nobody asked to sign in for reads no
        # credential. A copy with the wrong digest is removed from the
        # engine's folder and reported, never used.
        got = _pins.fetch(_pins.KOKORO_ONNX, KOKORO_ONNX_FILENAME, local_dir=kokoro_dir)
        if not os.path.exists(dest):
            # A hub version that resolved elsewhere: copy, never symlink (the
            # engine checks this exact path with os.path.exists).
            import shutil

            shutil.copyfile(got, dest)
        receipt["fetched"] = 1
    except Exception as exc:  # noqa: BLE001 -- no internet, a 404, a full disk
        receipt["reason"] = f"{KOKORO_ONNX_FILENAME}: {exc}"
    return receipt


def admitted_kokoro_voices() -> "tuple[str, ...]":
    """English ids plus every admitted language row's kokoro.voices list."""
    wanted = list(ENGLISH_VOICES)
    try:
        try:
            from . import _otr_episode_languages as _EPLANG
        except ImportError:  # pragma: no cover -- flat prestartup load
            import _otr_episode_languages as _EPLANG  # type: ignore
        rows, _by_label, _by_iso = _EPLANG.load_registry()
        for row in rows:
            if not getattr(row, "admitted", False):
                continue
            voices = ((row.engines or {}).get("kokoro") or {}).get("voices") or []
            for voice in voices:
                name = str(voice or "").strip()
                if name and name not in wanted:
                    wanted.append(name)
    except Exception:  # noqa: BLE001 -- prefetch must never raise
        return tuple(wanted)
    return tuple(wanted)


def missing_voices(voices_dir: str, voices=None) -> "list[str]":
    """Which admitted voices are not on disk yet. Pure; no network."""
    wanted = tuple(voices) if voices is not None else admitted_kokoro_voices()
    return [v for v in wanted
            if not os.path.exists(os.path.join(voices_dir, f"{v}.pt"))]


def prefetch_kokoro_voices(*, force: bool = False) -> "dict":
    """Fetch any missing English voice file. Returns a small receipt.

    Returns rather than raises, always. The caller is the engine's
    `begin_episode` (through `prefetch_before_first_use`), where a fetch
    problem must cost no more than the missing voice itself: the engine then
    refuses by name, exactly as it does for a file that was never fetched.
    """
    receipt = {"attempted": 0, "fetched": 0, "skipped_offline": False,
               "reason": "", "voices_dir": ""}
    models = _models_dir()
    if not models:
        receipt["reason"] = "could not locate ComfyUI models/ directory"
        return receipt

    voices_dir = os.path.join(models, _KOKORO_MODEL_SUBDIR, "voices")
    receipt["voices_dir"] = voices_dir

    # An operator who has deliberately gone offline stays offline. The engine
    # still works for whatever is already on disk.
    if not force and otr_env.get("HF_HUB_OFFLINE") == "1":
        receipt["skipped_offline"] = True
        receipt["reason"] = "HF_HUB_OFFLINE=1"
        return receipt
    if otr_env.get("OTR_SKIP_KOKORO_PREFETCH") == "1":
        receipt["skipped_offline"] = True
        receipt["reason"] = "OTR_SKIP_KOKORO_PREFETCH=1"
        return receipt

    wanted = admitted_kokoro_voices() if force else missing_voices(voices_dir)
    receipt["attempted"] = len(wanted)
    if not wanted:
        return receipt          # the ordinary case after first boot

    try:
        import huggingface_hub  # noqa: F401 -- a missing library is a reason, not a crash
    except Exception as exc:  # noqa: BLE001
        receipt["reason"] = f"huggingface_hub unavailable: {exc}"
        return receipt

    try:
        os.makedirs(voices_dir, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        receipt["reason"] = f"cannot create {voices_dir}: {exc}"
        return receipt

    for voice in wanted:
        try:
            # Pinned commit and SHA-256, no token, as for the ONNX model above.
            src = _pins.fetch(_pins.KOKORO, f"voices/{voice}.pt")
            dest = os.path.join(voices_dir, f"{voice}.pt")
            if not os.path.exists(dest):
                # COPY, never symlink. The hub cache is a different tree with
                # its own eviction, and `eng_kokoro` checks this exact path
                # with `os.path.exists` before every episode; a dangling link
                # would read as "voice missing" and fail an episode closed.
                import shutil

                shutil.copyfile(src, dest)
            receipt["fetched"] += 1
        except Exception as exc:  # noqa: BLE001 -- one bad voice is not fatal
            # No internet, a 404, a read-only disk: all the same answer. Say
            # so once, keep whatever did land, and let the caller continue.
            receipt["reason"] = f"{voice}: {exc}"
            break
    return receipt


#: True once a pass found nothing left to fetch, so later episodes in the same
#: process skip even the disk checks. A pass that could not finish (offline, a
#: 404, a full disk) leaves it False, and the next Kokoro episode tries again.
_SETTLED = False

#: The one ONNX "reason" that is not a failure: this interpreter will not use
#: the ONNX backend, so there is nothing to fetch.
_ONNX_NOT_WANTED = "ONNX backend not selected on this interpreter"


def prefetch_before_first_use() -> None:
    """Fetch whatever Kokoro still lacks; the engine calls this at the start of
    an episode (``KokoroEngine.begin_episode``), before any line is spoken.

    Logs, never raises, never prints non-ASCII. Idempotent: every file already
    on disk is skipped, and once a pass finds nothing missing the rest of the
    process skips the check too. Every file is pinned to one commit, checked
    against its SHA-256 and fetched with no token (``_otr_model_pins``).
    """
    global _SETTLED
    if _SETTLED:
        return
    onnx_done = voices_done = False
    # The two fetches are independent: one failing must never skip the other.
    try:
        onnx_receipt = prefetch_kokoro_onnx_model()
        onnx_done = bool(onnx_receipt.get("present") or onnx_receipt.get("fetched")
                         or onnx_receipt.get("reason") == _ONNX_NOT_WANTED)
        if onnx_receipt.get("fetched"):
            log.info("OldTimeRadio: fetched the Kokoro ONNX model into %s (one-time)",
                     onnx_receipt.get("path"))
        elif onnx_receipt.get("attempted") and onnx_receipt.get("reason"):
            log.info(
                "OldTimeRadio: Kokoro ONNX model fetch incomplete (%s). The kokoro "
                "engine names the offline fetch command; Bark needs nothing.",
                onnx_receipt["reason"])
    except Exception as exc:  # noqa: BLE001 -- belt and braces
        log.info("OldTimeRadio kokoro ONNX model fetch skipped: %s", exc)
    try:
        receipt = prefetch_kokoro_voices()
    except Exception as exc:  # noqa: BLE001 -- belt and braces
        log.info("OldTimeRadio kokoro voice fetch skipped: %s", exc)
        return
    voices_done = (not receipt.get("reason")
                   and receipt.get("fetched", 0) >= receipt.get("attempted", 0))
    if receipt.get("fetched"):
        log.info(
            "OldTimeRadio: fetched %d Kokoro voice file(s) into %s "
            "(one-time, ~523 KB each)",
            receipt["fetched"], receipt.get("voices_dir"))
    elif receipt.get("reason") and receipt.get("attempted"):
        log.info(
            "OldTimeRadio: Kokoro voice fetch incomplete (%s). Kokoro will "
            "still use whatever voices are already on disk; Bark needs none.",
            receipt["reason"])
    _SETTLED = onnx_done and voices_done
