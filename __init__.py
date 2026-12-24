"""
ComfyUI-OldTimeRadio — AI-Powered Sci-Fi Radio Drama Generator
================================================================

Generates full-length sci-fi anthology radio dramas using:
  - LLM local inference (Gemma series, Nemo, etc.) for story writing + director
  - Bark (Suno) TTS with emotional bracket tags [sighs] [whispers] etc.
  - 48kHz stereo audio mastering; optional spatial effects (off by default)

Self-contained: drop into custom_nodes/ and go. No external node deps.

Audio:  LedgerScriptWriter -> FreezeCascade -> BatchBark -> SceneSequencer -> AudioEnhance -> EpisodeAssembler
Video:  EpisodeAssembler -> SignalLostVideo -> .mp4 + _treatment.txt (cast, voices, full script, stats)

BEST PRACTICE (per comfyui-custom-node-survival-guide Section 8):
  Uses isolated per-node loading so a broken dependency in one node
  doesn't prevent the rest from loading.

v1.0  2026-04-04  Jeffrey Brick — initial release
v1.4  2026-04-10  Jeffrey Brick — VRAM Hardening (v1.4 Flagship, 2GB Sovereignty)
"""

import logging
import sys
import os
import warnings

log = logging.getLogger("OTR")

# NO ABSOLUTE PATHS IN OTR'S LOG LINES. ComfyUI serves its log at
# /internal/logs with no login; nodes/_otr_error_text.py installs a logging
# record factory that cuts every path in a record from this pack down to its
# last component before any line is emitted.
try:
    from .nodes._otr_error_text import install_log_redaction as _otr_install_log_redaction
    from .nodes._otr_error_text import redact_paths as _otr_redact
    _otr_install_log_redaction()
except Exception as _otr_redact_err:  # noqa: BLE001 -- never block the pack load
    log.warning("[OldTimeRadio] log path redaction not installed: %s", type(_otr_redact_err).__name__)

    def _otr_redact(text):  # the boot must still print, unredacted
        return text

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL LOG / WARNING SUPPRESSION — runs once before any node module loads.
#
# Three separate systems produce noise that we don't want:
#   1. HuggingFace Hub telemetry and ETag network checks → env vars
#   2. transformers' own logging (INFO/WARNING level) → hf_logging verbosity
#   3. Python's warnings system (FutureWarning/UserWarning from transformers
#      internals and Bark's hardcoded max_length=20 kwarg) → filterwarnings
#
# The Bark library module (_otr_bark_lib.py) also has targeted
# filterwarnings calls as a belt-and-suspenders fallback.
# ─────────────────────────────────────────────────────────────────────────────

# THE ENV OWNER. Imported HERE -- above the first write below, and OUTSIDE the
# two swallowing try/excepts further down -- because it is stdlib-only and
# CANNOT fail. If it ever did, the boot must say so loudly rather than skip the
# OTR_OUTPUT_DIR pin behind a debug line.
try:
    from .nodes._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat load
    from nodes._otr_shared import env as otr_env  # type: ignore

# Clear leaked OTR_TEST_MODE=1 on a live ComfyUI boot (inside ComfyUI, outside
# pytest). A pytest/agent parent shell can leak OTR_TEST_MODE=1 into a live
# server process, disabling durable ledger stamps and pending_ wav re-resolve.
# Gated on folder_paths so standalone offline scripts outside ComfyUI keep
# their explicit test mode. pytest is recognized by its module, not by
# PYTEST_CURRENT_TEST: that variable is unset while tests are collected, and a
# server started from a test inherits it.
if otr_env.get("OTR_TEST_MODE") == "1" and "pytest" not in sys.modules:
    try:
        import folder_paths as _otr_boot_fp  # noqa: F401 -- live ComfyUI check
    except ImportError:
        _otr_boot_fp = None
    if _otr_boot_fp is not None:
        otr_env.unpin("OTR_TEST_MODE")
        print("[OldTimeRadio] cleared leaked OTR_TEST_MODE=1 "
              "(live Comfy must not inherit pytest test mode)")

# 1. Hub telemetry — disable before any transformers/huggingface_hub import
otr_env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# 2. transformers + huggingface_hub logging — errors only, no INFO/WARNING chatter
#    These are two separate logging systems — both need to be silenced.
#    The HF_TOKEN "unauthenticated requests" warning comes from huggingface_hub,
#    not transformers. No token needed — we run local_files_only=True throughout.
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass  # transformers not installed yet — will be caught at node load time
# huggingface_hub 1.x moved its logger to the public `huggingface_hub.utils.logging`
# (the private `_logging` path raised ModuleNotFoundError, swallowed here, so the
# Hub's chatter was never silenced). The env default covers a first import that
# happens later; the call covers a library ComfyUI core already loaded.
otr_env.setdefault("HF_HUB_VERBOSITY", "error")
try:
    from huggingface_hub.utils import logging as hfh_logging
    hfh_logging.set_verbosity_error()
except Exception:
    pass

# 3. Python warnings — broad module-scoped filter for transformers FutureWarnings
#    (deprecation notices for APIs we don't control, e.g. Bark's generate() kwargs)
warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\..*")
warnings.filterwarnings("ignore", category=UserWarning,   module=r"transformers\..*")

# 5. OTR output base pin -- pin ONE output root so every consumer of
#    _otr_paths.comfy_output_dir() (portraits, ledger, episode/obs dirs)
#    uses the SAME tree. The pin is ComfyUI's live output directory
#    (folder_paths.get_output_directory), which honors --output-directory
#    and Desktop remaps. A walk-up from this file is NOT used: Desktop
#    can load the pack through an Installs junction, and abspath keeps
#    that path, so the episode would miss <output>/otr/obs. Gated on
#    folder_paths being importable so it ONLY fires inside the ComfyUI
#    process; CLI/pytest get no pin (preserves test isolation). Skipped
#    when the operator already set OTR_OUTPUT_DIR.
if not otr_env.get("OTR_OUTPUT_DIR"):
    try:
        from .nodes._otr_paths import pin_output_dir_from_comfy
        _otr_out = pin_output_dir_from_comfy()
        if _otr_out:
            log.info("[OldTimeRadio] OTR_OUTPUT_DIR pinned (ComfyUI output): %s", _otr_out)
    except Exception as _out_err:
        log.debug("[OldTimeRadio] OTR_OUTPUT_DIR pin skipped: %s", _out_err)

# ─────────────────────────────────────────────────────────────────────────────
# ISOLATED PER-NODE LOADING
# If one node fails to import (e.g. missing transformers, parler_tts lib),
# the rest still load and work. This is critical for partial installs.
# ─────────────────────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# DUPLICATE PACK GUARD (2026-09-14). ComfyUI loads every folder under
# custom_nodes. A git clone plus a Manager install, or a leftover .bak
# folder, is two copies of this pack: both register the same node ids
# and the folder ComfyUI reads last silently wins, so a stale copy can
# shadow the one just updated. (Until 2026-11-10 the pack also registered an HTTP
# route, and the second copy crashed boot with aiohttp's "method HEAD is
# already registered"; no route ships now.)
#
# A registry zip is one folder. First install and later Manager update
# both hit this branch with _otr_dup is None and load exactly as before.
# Fail OPEN if the helper cannot import: a missing guard must not skip
# the nodes for a normal single-folder install.
_otr_dup = None
try:
    from .nodes._otr_pack_singleton import (
        PACK_GUARD as _OTR_PACK_GUARD,
        claim as _otr_claim_pack,
    )
    _otr_dup = _otr_claim_pack(
        _OTR_PACK_GUARD,
        os.path.abspath(os.path.dirname(__file__)),
    )
except Exception:  # pragma: no cover -- fail open for a single pack
    try:
        from nodes._otr_pack_singleton import (  # type: ignore
            PACK_GUARD as _OTR_PACK_GUARD,
            claim as _otr_claim_pack,
        )
        _otr_dup = _otr_claim_pack(
            _OTR_PACK_GUARD,
            os.path.abspath(os.path.dirname(__file__)),
        )
    except Exception:
        _otr_dup = None
if _otr_dup is not None:
    print(
        "[OldTimeRadio] DUPLICATE PACK skipped.\n"
        "  Already loaded from:\n"
        f"    {_otr_redact(str(_otr_dup))}\n"
        "  This extra copy is:\n"
        f"    {_otr_redact(os.path.abspath(os.path.dirname(__file__)))}\n"
        "  Keep ONE OldTimeRadio folder under custom_nodes (git clone "
        "OR Manager install, not both). Do not leave a .bak next to "
        "the live pack -- ComfyUI only skips names ending in "
        ".disabled. Two copies register the same nodes, and the "
        "folder ComfyUI reads last silently wins."
    )

_NODE_MODULES = {
    # key = NODE_CLASS_MAPPINGS key (permanent public ID — never rename)
    # value = (module_path, class_name, display_name)
    "OTR_LedgerScriptWriter": (".nodes.OTR_LedgerScriptWriter", "OTR_LedgerScriptWriter", " Script Writer"),
    # Ledger Freeze Cascade: wires AFTER OTR_LedgerScriptWriter, BEFORE
    # OTR_SceneSequencer. The 3-pass cast-gated reviewer (Phases 1, 2, 9) is
    # wrapped by Phase 0 (gap_audit_pre) at entry and Phase 10 (gap_audit_post +
    # freeze) at exit.
    "OTR_LedgerFreezeCascade": (".nodes.OTR_LedgerFreezeCascade", "OTR_LedgerFreezeCascade", " Script Review and Freeze"),
    "OTR_SceneSequencer":     (".nodes.scene_sequencer",     "SceneSequencer",       " Scene Sequencer"),
    "OTR_EpisodeAssembler":   (".nodes.scene_sequencer",     "EpisodeAssembler",     " Episode Assembler"),
    "OTR_AudioEnhance":       (".nodes.audio_enhance",       "AudioEnhance",         " Spatial Audio Enhance"),
    "OTR_SignalLostVideo":    (".nodes.video_engine",          "SignalLostVideoRenderer", " Signal Lost Video"),
    # S26 Sprint 3 (T1.2): opt-in execution-time workflow contract
    # validator. Reads the workflow JSON from disk and runs the same
    # validate_workflow_contract check the S16.6 CI test runs. Place
    # as the first node in a workflow to catch contract drift at queue
    # time.
    "OTR_WorkflowValidator":       (".nodes._otr_workflow_validator", "WorkflowValidator", " Workflow Validator"),
    # Plan 0k (2026-09-26): the ONE node that receives the queue's Comfy API
    # key. A V1 node declaring the hidden key writes it into /history when it
    # raises; this one cannot raise. Wired into the validator, the root.
    "OTR_ComfyCredential":         (".nodes.otr_comfy_credential", "OTR_ComfyCredential", "0 - Comfy Credential"),

    # =========================================================================
    # OTR Open Video Model Platform -- A-Seam core (CW-1, 2026-06-06).
    # Model-agnostic, per-role video model selection; NO model is "primary".
    # Additive shell: VideoDirector (per-role A/B/C model + image selectors,
    # Other-Beats clip mode) -> ShotLock (audio-derived clip budget +
    # DAG-validated execution_groups + M4 per-beat creative derivation). The
    # engine adapters and the render path live in nodes/_otr_video_engines/.
    # =========================================================================
    "OTR_VideoDirector":           (".nodes.otr_video_director", "OTRVideoDirector", " Video Director"),
    "OTR_ShotLock":                (".nodes.otr_shot_lock",      "OTRShotLock",      " Shot Lock"),

    # =========================================================================
    # v2.0 Image platform (Subproject C1) -- model-agnostic image-gen adapters,
    # one level UPSTREAM of video. Image policy (the video director's per-role picks,
    # seed, dtype receipt) ->
    # Meta-Brief prompts -> cache-checked dispatch + ledger write-back + image_done.
    # "Flux" is just gen 1 (nodes/_otr_image_engines/flux_gen1.py); swap it and
    # nothing downstream changes. Cold-import clean; the live render is GPU.
    # =========================================================================
    "OTR_ImageDirector":           (".nodes.otr_image_director",          "OTRImageDirector",           " Image Director"),
    "OTR_CharacterPhoto":          (".nodes.otr_character_photo",         "OTRCharacterPhoto",          " Character Photo"),
    "OTR_MetaBriefImagePromptGen": (".nodes.otr_meta_brief_image_prompt", "OTRMetaBriefImagePromptGen", " Image Prompt Writer"),
    "OTR_ImageGenDispatcher":      (".nodes.otr_image_gen_dispatcher",    "OTRImageGenDispatcher",      " Image Generator"),

    # =========================================================================
    # v2.0 Video render path (A-S3 / CW-4) -- M1 first watchable episode.
    # The render output is composited into ONE always-silent canonical video
    # (OTR_SilentComposite), then the FROZEN master audio is muxed on LAST
    # (OTR_MasterAudioMux: -c:a copy, NO -shortest, byte-identical assert). Only
    # MasterAudioMux may add audio (V-1). Cheap radio-floor families register in
    # nodes/_otr_video_engines/cheap_families.py. The live episode render is an
    # interactive ComfyUI smoke.
    # =========================================================================
    "OTR_SilentComposite":         (".nodes.otr_silent_composite",   "OTRSilentComposite",   " Video Composite"),
    "OTR_CaptionBurn":             (".nodes.otr_caption_burn",       "OTRCaptionBurn",       " Captions"),
    "OTR_MasterAudioMux":          (".nodes.otr_master_audio_mux",   "OTRMasterAudioMux",    " Final Audio Mux"),

    # =========================================================================
    # v2.0 in-process render driver (A-S7.5) -- the model-agnostic render entry
    # that walks the registry engines (prepare->render_clip->canonicalize->
    # teardown); any failure raises a RenderError labelled with its
    # FailureKind (no retry, no fallback).
    # "soak" mode is the A-ship full-episode gate; "single" validates one
    # engine's in-process forward. No model is "primary". See
    # nodes/_otr_video_engines/render_driver.py.
    # =========================================================================
    "OTR_VideoRenderBatch":        (".nodes.otr_video_render_batch", "OTRVideoRenderBatch", " Video Render"),

    # =========================================================================
    # v2.0 late viewer-credits surface (credits enrichment 2026-07-03). Renders
    # the ONE unified credits roll LATE (after nodes 91/92) from the durable
    # ledger stamps (S2) + the clip manifest, appends it as a SILENT tail to
    # node 86's output (the caption burn), and declares its tail duration to the
    # mux (credits-aware guard). Wired 86 -> OTR_CreditsRoll -> 85; no fallbacks
    # (a missing receipt RAISES). See nodes/otr_credits_roll.py + GO_FORWARD_CREDITS.md.
    # =========================================================================
    "OTR_CreditsRoll":             (".nodes.otr_credits_roll",       "OTRCreditsRoll",       " Credits Roll"),


}

# ---------------------------------------------------------------------------
# v2 audio/casting nodes (Wave 1a-c, 2a) -- registered from the single source
# of truth in nodes/_otr_class_registry.new_node_modules_table(), and ONLY for
# the nodes whose module file already exists on disk. Merging by table (not as
# literal "OTR_..." keys) keeps the class-registry collision guard meaningful;
# the file-existence check keeps a box-fresh load banner clean -- a node whose
# module has not landed yet (e.g. OTR_CastLock before Wave 2a) is simply
# skipped, so the loader never logs a phantom "Skipped" line (C-6).
try:
    from .nodes._otr_class_registry import (
        new_node_modules_table as _otr_new_audio_table,
    )

    _otr_pkg_dir = os.path.dirname(os.path.abspath(__file__))
    for _otr_key, _otr_value in _otr_new_audio_table().items():
        _otr_rel = _otr_value[0].lstrip(".").replace(".", os.sep) + ".py"
        if os.path.exists(os.path.join(_otr_pkg_dir, _otr_rel)):
            _NODE_MODULES[_otr_key] = _otr_value
except Exception as _otr_audio_reg_exc:  # noqa: BLE001
    log.warning(
        "[OldTimeRadio] v2 audio node table merge skipped: %s",
        _otr_audio_reg_exc,
    )

def _otr_log_node_skip(node_name, err):
    log.warning("[OldTimeRadio] Failed to load '%s': %s", node_name, err)
    print(f"[OldTimeRadio] Skipped '{node_name}': {_otr_redact(str(err))}")


# Explicit per-node static imports (no importlib.import_module / dynamic
# reflection). Each node stays isolated in its own try/except (ComfyUI
# Survival Guide Section 8) while exposing every canonical OTR_* key directly
# on NODE_CLASS_MAPPINGS for static AST extractors.
if _otr_dup is None:
    try:
        from .nodes.OTR_LedgerScriptWriter import OTR_LedgerScriptWriter
        NODE_CLASS_MAPPINGS["OTR_LedgerScriptWriter"] = OTR_LedgerScriptWriter
        NODE_DISPLAY_NAME_MAPPINGS["OTR_LedgerScriptWriter"] = _NODE_MODULES["OTR_LedgerScriptWriter"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_LedgerScriptWriter", _otr_err)

    try:
        from .nodes.OTR_LedgerFreezeCascade import OTR_LedgerFreezeCascade
        NODE_CLASS_MAPPINGS["OTR_LedgerFreezeCascade"] = OTR_LedgerFreezeCascade
        NODE_DISPLAY_NAME_MAPPINGS["OTR_LedgerFreezeCascade"] = _NODE_MODULES["OTR_LedgerFreezeCascade"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_LedgerFreezeCascade", _otr_err)

    try:
        from .nodes.scene_sequencer import SceneSequencer
        NODE_CLASS_MAPPINGS["OTR_SceneSequencer"] = SceneSequencer
        NODE_DISPLAY_NAME_MAPPINGS["OTR_SceneSequencer"] = _NODE_MODULES["OTR_SceneSequencer"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_SceneSequencer", _otr_err)

    try:
        from .nodes.scene_sequencer import EpisodeAssembler
        NODE_CLASS_MAPPINGS["OTR_EpisodeAssembler"] = EpisodeAssembler
        NODE_DISPLAY_NAME_MAPPINGS["OTR_EpisodeAssembler"] = _NODE_MODULES["OTR_EpisodeAssembler"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_EpisodeAssembler", _otr_err)

    try:
        from .nodes.audio_enhance import AudioEnhance
        NODE_CLASS_MAPPINGS["OTR_AudioEnhance"] = AudioEnhance
        NODE_DISPLAY_NAME_MAPPINGS["OTR_AudioEnhance"] = _NODE_MODULES["OTR_AudioEnhance"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_AudioEnhance", _otr_err)

    try:
        from .nodes.video_engine import SignalLostVideoRenderer
        NODE_CLASS_MAPPINGS["OTR_SignalLostVideo"] = SignalLostVideoRenderer
        NODE_DISPLAY_NAME_MAPPINGS["OTR_SignalLostVideo"] = _NODE_MODULES["OTR_SignalLostVideo"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_SignalLostVideo", _otr_err)

    try:
        from .nodes._otr_workflow_validator import WorkflowValidator
        NODE_CLASS_MAPPINGS["OTR_WorkflowValidator"] = WorkflowValidator
        NODE_DISPLAY_NAME_MAPPINGS["OTR_WorkflowValidator"] = _NODE_MODULES["OTR_WorkflowValidator"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_WorkflowValidator", _otr_err)

    try:
        from .nodes.otr_comfy_credential import OTR_ComfyCredential
        NODE_CLASS_MAPPINGS["OTR_ComfyCredential"] = OTR_ComfyCredential
        NODE_DISPLAY_NAME_MAPPINGS["OTR_ComfyCredential"] = _NODE_MODULES["OTR_ComfyCredential"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_ComfyCredential", _otr_err)

    try:
        from .nodes.otr_video_director import OTRVideoDirector
        NODE_CLASS_MAPPINGS["OTR_VideoDirector"] = OTRVideoDirector
        NODE_DISPLAY_NAME_MAPPINGS["OTR_VideoDirector"] = _NODE_MODULES["OTR_VideoDirector"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_VideoDirector", _otr_err)

    try:
        from .nodes.otr_shot_lock import OTRShotLock
        NODE_CLASS_MAPPINGS["OTR_ShotLock"] = OTRShotLock
        NODE_DISPLAY_NAME_MAPPINGS["OTR_ShotLock"] = _NODE_MODULES["OTR_ShotLock"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_ShotLock", _otr_err)

    try:
        from .nodes.otr_image_director import OTRImageDirector
        NODE_CLASS_MAPPINGS["OTR_ImageDirector"] = OTRImageDirector
        NODE_DISPLAY_NAME_MAPPINGS["OTR_ImageDirector"] = _NODE_MODULES["OTR_ImageDirector"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_ImageDirector", _otr_err)

    try:
        from .nodes.otr_character_photo import OTRCharacterPhoto
        NODE_CLASS_MAPPINGS["OTR_CharacterPhoto"] = OTRCharacterPhoto
        NODE_DISPLAY_NAME_MAPPINGS["OTR_CharacterPhoto"] = _NODE_MODULES["OTR_CharacterPhoto"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_CharacterPhoto", _otr_err)

    try:
        from .nodes.otr_meta_brief_image_prompt import OTRMetaBriefImagePromptGen
        NODE_CLASS_MAPPINGS["OTR_MetaBriefImagePromptGen"] = OTRMetaBriefImagePromptGen
        NODE_DISPLAY_NAME_MAPPINGS["OTR_MetaBriefImagePromptGen"] = _NODE_MODULES["OTR_MetaBriefImagePromptGen"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_MetaBriefImagePromptGen", _otr_err)

    try:
        from .nodes.otr_image_gen_dispatcher import OTRImageGenDispatcher
        NODE_CLASS_MAPPINGS["OTR_ImageGenDispatcher"] = OTRImageGenDispatcher
        NODE_DISPLAY_NAME_MAPPINGS["OTR_ImageGenDispatcher"] = _NODE_MODULES["OTR_ImageGenDispatcher"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_ImageGenDispatcher", _otr_err)

    try:
        from .nodes.otr_silent_composite import OTRSilentComposite
        NODE_CLASS_MAPPINGS["OTR_SilentComposite"] = OTRSilentComposite
        NODE_DISPLAY_NAME_MAPPINGS["OTR_SilentComposite"] = _NODE_MODULES["OTR_SilentComposite"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_SilentComposite", _otr_err)

    try:
        from .nodes.otr_caption_burn import OTRCaptionBurn
        NODE_CLASS_MAPPINGS["OTR_CaptionBurn"] = OTRCaptionBurn
        NODE_DISPLAY_NAME_MAPPINGS["OTR_CaptionBurn"] = _NODE_MODULES["OTR_CaptionBurn"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_CaptionBurn", _otr_err)

    try:
        from .nodes.otr_master_audio_mux import OTRMasterAudioMux
        NODE_CLASS_MAPPINGS["OTR_MasterAudioMux"] = OTRMasterAudioMux
        NODE_DISPLAY_NAME_MAPPINGS["OTR_MasterAudioMux"] = _NODE_MODULES["OTR_MasterAudioMux"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_MasterAudioMux", _otr_err)

    try:
        from .nodes.otr_video_render_batch import OTRVideoRenderBatch
        NODE_CLASS_MAPPINGS["OTR_VideoRenderBatch"] = OTRVideoRenderBatch
        NODE_DISPLAY_NAME_MAPPINGS["OTR_VideoRenderBatch"] = _NODE_MODULES["OTR_VideoRenderBatch"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_VideoRenderBatch", _otr_err)

    try:
        from .nodes.otr_credits_roll import OTRCreditsRoll
        NODE_CLASS_MAPPINGS["OTR_CreditsRoll"] = OTRCreditsRoll
        NODE_DISPLAY_NAME_MAPPINGS["OTR_CreditsRoll"] = _NODE_MODULES["OTR_CreditsRoll"][2]
    except Exception as _otr_err:
        _otr_log_node_skip("OTR_CreditsRoll", _otr_err)

    if "OTR_BatchCharacterVoices" in _NODE_MODULES:
        try:
            from .nodes.batch_character_voices import BatchCharacterVoices
            NODE_CLASS_MAPPINGS["OTR_BatchCharacterVoices"] = BatchCharacterVoices
            NODE_DISPLAY_NAME_MAPPINGS["OTR_BatchCharacterVoices"] = _NODE_MODULES["OTR_BatchCharacterVoices"][2]
        except Exception as _otr_err:
            _otr_log_node_skip("OTR_BatchCharacterVoices", _otr_err)

    if "OTR_AnnouncerVoice" in _NODE_MODULES:
        try:
            from .nodes.announcer_voice import AnnouncerVoice
            NODE_CLASS_MAPPINGS["OTR_AnnouncerVoice"] = AnnouncerVoice
            NODE_DISPLAY_NAME_MAPPINGS["OTR_AnnouncerVoice"] = _NODE_MODULES["OTR_AnnouncerVoice"][2]
        except Exception as _otr_err:
            _otr_log_node_skip("OTR_AnnouncerVoice", _otr_err)

    if "OTR_StableAudioTheme" in _NODE_MODULES:
        try:
            from .nodes.stable_audio_theme import StableAudioTheme
            NODE_CLASS_MAPPINGS["OTR_StableAudioTheme"] = StableAudioTheme
            NODE_DISPLAY_NAME_MAPPINGS["OTR_StableAudioTheme"] = _NODE_MODULES["OTR_StableAudioTheme"][2]
        except Exception as _otr_err:
            _otr_log_node_skip("OTR_StableAudioTheme", _otr_err)

    if "OTR_CastLock" in _NODE_MODULES:
        try:
            from .nodes.cast_lock import CastLock
            NODE_CLASS_MAPPINGS["OTR_CastLock"] = CastLock
            NODE_DISPLAY_NAME_MAPPINGS["OTR_CastLock"] = _NODE_MODULES["OTR_CastLock"][2]
        except Exception as _otr_err:
            _otr_log_node_skip("OTR_CastLock", _otr_err)

    # Error text a node hands back reaches /history, the websocket and the
    # served log, so absolute paths are cut to their last component at the
    # node boundary (nodes/_otr_error_text.py).
    try:
        from .nodes._otr_error_text import guard_node_classes

        guard_node_classes(NODE_CLASS_MAPPINGS.values())
    except Exception as _otr_guard_exc:  # noqa: BLE001
        log.warning("[OldTimeRadio] Error-text guard not installed: %s", _otr_guard_exc)

# ─────────────────────────────────────────────────────────────────────────────
# No rename-alias or back-compat surface: every workflow JSON references
# the current canonical class names directly, and a workflow that names a
# stale class fails loudly.
# ─────────────────────────────────────────────────────────────────────────────

_loaded = sum(1 for k in NODE_CLASS_MAPPINGS if k.startswith("OTR_"))
_total = len(_NODE_MODULES)
if _otr_dup is None:
    if _loaded == _total:
        print(f"[OldTimeRadio] OK - All {_total} nodes loaded successfully")
    else:
        print(f"[OldTimeRadio] Loaded {_loaded}/{_total} nodes ({_total - _loaded} failed)")
# A first-time user has a menu full of nodes and no idea the episode workflow
# exists. Registering
# nodes is not the deliverable -- the workflow is. Point at it from the one place
# they are already looking on first boot.
# ComfyUI's template gallery serves ONE folder per pack: it registers a static
# mount at the same URL for every folder named example_workflows / example /
# examples / workflow / workflows, and the first mount wins. This pack's
# templates therefore all live in workflows/; an example_workflows/ folder
# beside it made otr_canonical list in the gallery and 404 on click (2026-09-01
# ship audit).
#
# NAME ONLY WHAT SHIPS: a first-boot message that names a template that is
# not in the gallery is the exact failure the paragraph above exists to
# prevent. Verify against the PUBLISHED bundle rather than the repo, because
# .comfyignore decides what ships. The gallery lists only the directory level
# (`*/workflows/*.json`), so every per-machine workflow sits in workflows/
# beside the canonical, and the gallery lists every one.
# The banner names the canonical, which runs on any machine, and points at
# apple/MACHINES.md for the per-card pick. Every machine configuration is a
# row in config/workflow_matrix.json. If a template is added or dropped,
# this line changes in the same edit.
# Say what the README says, or say nothing: the canonical resolves the device
# at run time and every dropdown already holds a working value.
# The gallery keys its Extensions entry on this pack's FOLDER (ComfyUI's
# custom_node_manager keys on the directory that holds workflows/), and
# locales/en/main.json maps BOTH folder names -- comfyui-old-time-radio from the
# Manager, ComfyUI-OldTimeRadio from a git clone -- to "Old-Time Radio", which
# is what the frontend shows (seen live on 1.52.7, 2026-09-26).
if _otr_dup is None:
    print("[OldTimeRadio] Load the show:  Workflow > Browse Templates > "
          "Extensions > Old-Time Radio > otr_canonical  (runs on any "
          "machine -- pick it, then press Run; the other entries there are "
          "the same show preset for a specific card, listed in "
          "apple/MACHINES.md) -- or drag workflows/otr_canonical.json onto the "
          "canvas. Nothing needs changing: it resolves your device at run "
          "time. The finished episode lands in <output>/otr/obs/.")
    # AnimateDiff-Evolved's red "No motion models found" at every boot until
    # the first AnimateDiff run is expected; say so (2026-09-27). A note only:
    # any failure here is silent, and nothing is downloaded at boot.
    try:
        import folder_paths as _otr_fp  # type: ignore
        from .nodes._otr_boot_notes import ade_motion_module_note as _otr_ade_note
        _otr_note = _otr_ade_note(_otr_fp.get_folder_paths("custom_nodes"),
                                  _otr_fp.models_dir)
        if _otr_note:
            print(_otr_note)
    except Exception:  # noqa: BLE001 -- a boot note never affects loading
        pass

# =====================================================================
# NO HTTP ROUTE SHIPS. ComfyUI serves every route a pack registers to
# anything that can reach its port, with no login. Registry version
# 2.3.51 was Flagged `policy-v0.7: information-disclosure` while this
# file still registered `GET /otr/latest_ledger`, which handed the whole
# episode ledger -- story, cast, prompts, model ids, the run's settings
# and its environment fingerprint -- to any caller. Nothing shipped read
# it; its one reader was an internal live-tail page. It was removed on
# 2026-11-10 rather than gated: an env switch around a route
# registration is still the same construct to a reviewer.
#
# The real render path is the canonical workflow through ComfyUI's own
# `/prompt`. A development reader for a ledger opens the file on disk,
# from `scripts/` (excluded from the published zip).
# `tests/test_pack_registers_no_http_route.py` keeps the shipped set
# route-free.
# =====================================================================


# =====================================================================
# OH-3 janitor (output-tree contract 2026-06-11): server-boot sweep of
# stale episodes/_shared/tmp entries -- the ONE sanctioned auto-delete --
# plus the _shared README drop. Fully fail-soft: a janitor problem must
# never block node registration.
# =====================================================================
try:
    from .nodes._otr_janitor import run_boot_sweep as _otr_boot_sweep
    _otr_boot_sweep()
except Exception as _otr_janitor_err:  # noqa: BLE001 -- PD1
    print(f"[OldTimeRadio] janitor boot sweep skipped: {_otr_redact(str(_otr_janitor_err))}")

# =====================================================================
# THE WRITER'S MODEL FOLDER (2026-09-25): register ComfyUI's `LLM` model
# category, default `<models root>/LLM`. New writer downloads land there as
# real files (no hub symlinks, no Windows Developer Mode warning), and a
# user's extra_model_paths.yaml `LLM:` entry -- loaded by ComfyUI before any
# custom node -- keeps its place in front. Models already in the hub cache
# keep loading from there; nothing is moved. Fail-soft: a registration
# problem must never block node registration.
# =====================================================================
if _otr_dup is None:
    try:
        from .nodes._otr_llm_folder import register_llm_category as _otr_register_llm
        _otr_register_llm()
        from .nodes._otr_llm_folder import llm_roots as _otr_llm_roots
        _otr_llm_first = (_otr_llm_roots() or [None])[0]
        if _otr_llm_first is not None:
            # The FIRST registered path is where downloads go -- a user's
            # extra_model_paths.yaml entry when there is one, else ours.
            log.info("[OldTimeRadio] writer LLM folder: %s", _otr_llm_first)
    except Exception as _otr_llm_err:  # noqa: BLE001 -- PD1
        print(f"[OldTimeRadio] LLM folder registration skipped: {_otr_redact(str(_otr_llm_err))}")

# =====================================================================
# WEB_DIRECTORY -- the saved-workflow schema boundary (js/workflow_schema.js).
#
# LiteGraph restores widget values POSITIONALLY, so a node that drops a widget
# shifts every later value up by one on load: no error, no warning, a workflow that
# looks fine and renders something else. That extension reconciles an older
# saved workflow against the schema this build declares, BY NAME, before the loader
# sees it -- or refuses and leaves the open canvas untouched.
#
# It has to own the loader call rather than hook `beforeConfigureGraph`: the
# frontend runs those hooks through `invokeExtensionsAsync`, which catches and
# merely logs whatever they throw, so throwing there cannot stop a stale workflow.
#
# The same directory also serves `js/lane_node_packs.js` (2026-09-27): an
# ADVISORY `beforeConfigureGraph` hook that adds a lane's node pack (today
# AnimateDiff-Evolved) to the frontend's missing-node list when a workflow
# opens. A hint may live in a hook whose throws are swallowed; a refusal may not.
#
# ComfyUI serves this directory automatically when the module exports the name.
# =====================================================================
WEB_DIRECTORY = "./js"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
