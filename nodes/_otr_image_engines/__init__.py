"""OTR image-engine namespace (the model-agnostic image-gen adapter registry).

Subproject C, one level UP from the video platform: every image generator
(Flux gen-1, and later Z-Image / Klein / any "+ Add Custom Model") is a
pluggable adapter the user selects PER ROLE -- "Flux" is just gen 1, never a
hardcoded default. Swap the image-gen and nothing downstream changes (A's video
init-image / portrait + B's portrait->mesh resolve by ledger, not by engine).

A THIRD parallel namespace beside ``nodes/_otr_audio_engines`` (frozen) and
``nodes/_otr_video_engines`` -- same proven pattern (AS-4) via the dep-free
:mod:`nodes._otr_shared.engine_registry_base`, its OWN registry dict, zero
cross-pollution. The image protocol is a REDUCED ``prompt -> image`` set (no
``canonicalize``), mirroring the SHIPPED ``AudioEngine(Protocol)`` core.

Import-time is cold-import-clean (invariant V-12): importing this package +
:mod:`registry` + any adapter descriptor pulls in NO heavy lib
(torch / transformers / diffusers). Adapters lazy-import their frameworks inside
``load`` / ``render_image``, never at module scope. The Flux gen-1 adapter is
imported here (guarded) so it self-registers on package import while staying
cold-import clean.

---------------------------------------------------------------------------
HOW TO ADD YOUR OWN IMAGE ENGINE (same shape as the other three namespaces):
---------------------------------------------------------------------------

1. Copy an adapter close to your model's shape -- ``z_image_turbo.py`` for a
   local diffusion checkpoint, ``eng_cloud_image.py``'s ``_CloudImageBase``
   for a partner-API row -- to ``<yourname>.py``, rename the class and its
   ``name`` field, decorate with ``@register`` from :mod:`registry`. There is
   no validated-subset filter: registering IS joining the dropdown (C4).

2. DECLARE, never inherit-by-silence (apple/IMAGE_GEN_PREFLIGHT.md, Gate IG1):
     name              -- the dropdown id, permanent once shipped.
     engine_version    -- str. Part of the still cache key
                          (role, object_id, prompt_hash, seed, engine_id,
                          engine_version). The dispatcher falls back to "1"
                          for a silent engine, which means you could never
                          invalidate your own cached stills; declare it and
                          bump it whenever output should stop being reused.
     commercial_clean  -- a real bool. flux_gen1 is False (BFL
                          non-commercial); the Apache locals are True.
     roles             -- all three ("announcer_visual", "music_visual",
                          "character_video"): the dropdown offers every
                          engine in every slot, so serving fewer would fail
                          at render after the episode is written and voiced.
     required_inputs   -- ("text_prompt",), the reduced prompt->image
                          contract every still composer writes against.

3. Implement the lifecycle: ``assert_usable`` (raise a NAMED error when your
   weights/key are absent -- never let render discover it), ``prepare``,
   ``render_image`` (lazy-import torch/comfy INSIDE it), ``teardown``.

4. Add a CAPABILITIES row in :mod:`registry` (one row per engine and vice
   versa -- tests/test_workflow_rows.py holds the bijection).

5. Run the preflight: apple/IMAGE_GEN_PREFLIGHT.md, enforced by
   tests/test_image_gen_preflight_matrix.py, which sweeps the LIVE registry --
   your engine is covered the moment it registers, no test edits needed.
   If your provider can REFUSE a prompt, read Gate IG4 first: a refusal can
   arrive as a normal SUCCESS with a valid PNG (measured on Ideogram 4,
   2026-08-21), so classify it in the adapter rather than trusting status.
"""
from __future__ import annotations

# Register the gen-1 Flux adapter on package import so the image registry is
# non-empty (Flux selectable per role). The adapter is cold-import clean (it
# lazy-imports torch/comfy only inside load/render), so this import pulls in
# nothing heavy. Guarded so a future packaging quirk never breaks the namespace.
try:  # pragma: no cover - trivial guard
    from . import flux_gen1 as _flux_gen1  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# C2 (build-or-NO-GO, default-OFF): the Z-Image-Turbo adapter -- a 2nd image
# engine proving the model-agnostic layer holds >=2 engines. Cold-import clean.
# IN-PROCESS (see z_image_turbo.py header: "No sidecar") -- its registry
# row is requires_sidecar: False; do NOT "fix" it into a sidecar. Separate
# guard so a quirk in one adapter never blocks the other from registering.
try:  # pragma: no cover - trivial guard
    from . import z_image_turbo as _z_image_turbo  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# SD 1.5 (2026-09-07): the small local still engine -- one ungated 1.99 GB
# checkpoint through CheckpointLoaderSimple, no split files and no text-encoder
# download. It is the only local image engine that fits 16 GB of Apple Silicon
# unified memory; every Z-Image variant fails there (bf16 OOMs, int8_convrot
# hit an unimplemented aten::_int_mm on MPS that September, nvfp4 is NVIDIA-only). Its own
# guard, so a quirk in one adapter never blocks another from registering.
try:  # pragma: no cover - trivial guard
    from . import sd15 as _sd15  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Lumina-Image 2.0 (native lightweight/Apache-2.0), a model-agnostic image peer
# from the C2 dep/license matrix: registers identically, greyed until its weights
# exist. Its own guard so a quirk never blocks the others -- and proves the
# "+ Add Custom Model" open-set story: the registry grows by dropping in an
# adapter, no other edits.
# Policy: OTR ships no path to a de-restricted/uncensored FLUX finetune.
try:  # pragma: no cover - trivial guard
    from . import lumina_image as _lumina_image  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Ideogram 4 (LOCAL weights, 2026-08-22) -- the typography-first still engine for
# the still_word card. OPT-IN (default_roles=()); z_image_turbo stays the shipped
# default. commercial_clean=False (non-commercial model agreement -- the code
# ships, the weights never do; apple/IDEOGRAM4_LICENSE_ATTESTATION.md). Greyed by
# assert_usable until all four artifacts are installed. Cold-import clean: the
# module imports only the registry, the role vocabulary and stdlib. Own guard.
try:  # pragma: no cover - trivial guard
    from . import ideogram4_local as _ideogram4_local  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# FLUX 3 Image Klein (LOCAL weights, 2026-10-18) -- OPT-IN (default_roles=()).
# commercial_clean=False (FLUX Kommunity License: outputs only for Qualifying
# Users; apple/FLUX3_KLEIN_LICENSE_ATTESTATION.md). Needs ComfyUI >= v0.41.0.
# Greyed by assert_usable until the diffusion model is installed. Own guard.
try:  # pragma: no cover - trivial guard
    from . import flux3_klein as _flux3_klein  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# MOSS-Image SFT (LOCAL weights, 2026-10-19) -- OPT-IN (default_roles=()).
# commercial_clean=True (Apache-2.0; Comfy-Org/MOSS-Image and the 4-step LoRA's
# repo are ungated). Needs
# ComfyUI >= v0.42.0. Greyed by assert_usable until the diffusion model is
# installed. Own guard.
try:  # pragma: no cover - trivial guard
    from . import moss_image as _moss_image  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Qwen-Image 2.1 (LOCAL weights, 2026-11-22) -- OPT-IN (default_roles=()).
# commercial_clean=False (Qwen Research License: non-commercial only;
# apple/QWEN_IMAGE_21_LICENSE_ATTESTATION.md). Text-to-image only. Needs ComfyUI
# >= v0.37.0. Greyed by assert_usable until the diffusion model is installed. Own guard.
try:  # pragma: no cover - trivial guard
    from . import qwen_image_21 as _qwen_image_21  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Krea 2 Turbo (LOCAL weights, 2026-12-31) -- OPT-IN (default_roles=()).
# commercial_clean=False (Krea 2 Community License: commercial use only under US$1M
# a year; apple/KREA2_LICENSE_ATTESTATION.md). Text-to-image only. Needs ComfyUI
# >= v0.26.0. Greyed by assert_usable until the diffusion model is installed. Not
# the partner-API `cloud_krea_2_turbo` below. Own guard.
try:  # pragma: no cover - trivial guard
    from . import krea2_turbo as _krea2_turbo  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Cloud partner STILLS adapters (S1 stills lane, 2026-07-03): flux_pro
# / nano_banana_2 / seedream_2 -- the model-agnostic layer's first CLOUD image
# engines. Register unconditionally with EMPTY default_roles (selectable, never
# automatic; the dropdown pick is the enable). Cold-import clean (the bridge /
# canonicalizer / PIL import lazily inside render_image); own guard so a quirk
# never blocks the local adapters above.
try:  # pragma: no cover - trivial guard
    from . import eng_cloud_image as _eng_cloud_image  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Direct Google Gemini/Nano Banana BYO API stills adapter. Not a Partner node and
# not local GPU; registers as an external image engine with native=False.
try:  # pragma: no cover - trivial guard
    from . import eng_google_image as _eng_google_image  # noqa: F401
except Exception:  # noqa: BLE001
    pass
