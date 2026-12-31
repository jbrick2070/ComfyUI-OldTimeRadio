"""Pluggable image-engine registry -- the model-agnostic image superstructure (C1).

Each image *role* -- announcer image (A), music image (B), character
image (C) -- picks its engine from this shared registry instead of being
hardcoded to Flux. Adapters self-register on import; ``OTR_ImageDirector`` builds
its per-role dropdown from the FULL static registry (V-6) and filters by role
compatibility at execute time (``nodes/_otr_shared/role_compat.py``);
``OTR_ImageGenDispatcher`` calls :func:`assert_usable` to fail closed on an
incompatible / disabled pick (NO silent Flux fallback).

This mirrors the SHIPPED audio registry pattern (AS-4) via the dependency-free
:mod:`nodes._otr_shared.engine_registry_base`. The image protocol is a REDUCED
``prompt -> image`` contract -- it has NO ``canonicalize`` (that is a video clip
concept); a reduced-capability adapter is exactly what the base registry was
designed to hold. One pattern, three parallel namespaces (audio frozen; video;
image here).

Cold-import-clean: this module imports only ``typing`` + the dep-free shared
base. No torch / transformers / diffusers at module scope.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from .._otr_shared.engine_registry_base import (
    EngineCore,
    EngineRegistry,
    EngineUnusable,
    EngineUsabilityReason,
)

__all__ = [
    "ImageEngine",
    "EngineCore",
    "EngineUnusable",
    "EngineUsabilityReason",
    "register",
    "get_engine",
    "is_registered",
    "all_engine_names",
    "engines_for_role",
    "default_engine_for_role",
    "assert_usable",
]


@runtime_checkable
class ImageEngine(Protocol):
    """Contract every image-engine adapter implements.

    A structural SUPERSET of the shipped ``AudioEngine(Protocol)`` core (see
    :class:`~nodes._otr_shared.engine_registry_base.EngineCore`) -- anchored on
    that proven shape (AS-4), NOT a fresh divergent protocol. The registry only
    reads the CORE members (``name`` / ``roles`` / ``default_roles`` /
    ``commercial_clean`` / ``requires_flag`` / ``load`` / ``unload``); the
    ``prompt -> image`` lifecycle below is the per-image contract the dispatcher
    walks. Adapters duck-type -- inheritance is never required.

    ``required_inputs`` declares the request-level inputs the engine needs
    (tokens shared with ``role_compat``: an image engine is ``text_prompt`` and
    optionally ``init_image`` for an edit/img2img variant). There is
    deliberately NO ``canonicalize`` (a video-clip concern) -- the image adapter
    is the reduced ``prompt -> .png`` set the seam contract (AS-4) specifies.
    """

    # --- registry-facing core (mirrors AudioEngine(Protocol)) ---
    name: str
    roles: tuple
    default_roles: tuple
    commercial_clean: bool
    requires_flag: Optional[str]

    def load(self) -> None: ...
    def unload(self) -> None: ...

    # --- image-specific identity ---
    required_inputs: tuple

    # OPTIONAL class attribute, read everywhere as
    # ``getattr(eng, "accepts_reference_image", False)``: True means the adapter
    # knows how to condition a mint on a reference PNG (the character's canonical
    # portrait) rather than on text alone. An adapter that never declares it is a
    # hard no-op -- the dispatcher will not resolve a reference for it, so an
    # un-migrated engine cannot be handed a request shape it does not understand.
    # Deliberately NOT in the CAPABILITIES table: that table describes toolchain
    # and VRAM, not request shape.
    accepts_reference_image: bool

    # --- prompt -> image lifecycle (adapters implement; not called by registry) ---
    def assert_usable(self, host_caps, profile, request_template=None): ...
    def prepare(self, host_caps, profile, session_ctx): ...
    def render_image(self, request, prepared): ...
    def teardown(self, prepared) -> None: ...


# One registry instance for the image namespace (its own dict; no audio/video
# cross-pollution). Module-level functions bind to it so the public API matches
# the shipped audio + video registry function surface 1:1 (AS-4 "one pattern").
_IMAGE_REGISTRY = EngineRegistry("image")

register = _IMAGE_REGISTRY.register
get_engine = _IMAGE_REGISTRY.get_engine
is_registered = _IMAGE_REGISTRY.is_registered
all_engine_names = _IMAGE_REGISTRY.all_engine_names
engines_for_role = _IMAGE_REGISTRY.engines_for_role
default_engine_for_role = _IMAGE_REGISTRY.default_engine_for_role
assert_usable = _IMAGE_REGISTRY.assert_usable


# ---------------------------------------------------------------------------
# GATE B S1 -- per-engine capability DECLARATIONS (the registry TABLE, not the
# adapters). Consumed by nodes/_otr_shared/workflow_rows.py to DERIVE
# the per-profile enable-set -- never hand-listed per profile. A new engine
# ships its own row here; zero profile edits.
# ---------------------------------------------------------------------------
CAPABILITIES = {
    "flux_gen1": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["flux.1-dev"]},
    # The registry-consistency invariant forbids a CAPABILITIES row without a
    # registered engine.
    # MEASURED 2026-06-18 on the 5080: the lumina2 split-file recipe stages the
    # Gemma-2 TE (4986 MB) then the 2.6B diffusion (4977 MB) sequentially; the
    # steady diffusion+VAE residency is ~7 GB (TE offloads before sampling) and
    # the render-window resident peak read ~12.2 GB, well under the 14.5 GB
    # ceiling. The engine's render_image reclaims after decode (single-resident).
    "lumina_image": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["lumina-image-2"]},
    # MEASURED 2026-06-18 on the 5080 (nvfp4 + qwen3-4b fp8 TE): the nvfp4
    # diffusion steady residency is ~4.3-5 GB (TE offloaded before sampling); the
    # transient TE+diffusion LOAD peak hit ~10 GB but ComfyUI manages it down.
    # Ideogram 4 LOCAL (2026-08-22): dual-expert nvfp4 -- two 5.49 GB experts plus
    # a 6.31 GB qwen3-vl encoder, the HEAVIEST image engine here. 16 GB-class
    # only; it will never be the 8 GB box's still engine. needs_fp4_te True (the
    # encoder is the nvfp4 artifact).
    "ideogram4_local": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": "nvidia",
        "needs_fp8_te": False, "needs_fp4_te": True,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["ideogram-4-nvfp4", "ideogram-4-uncond-nvfp4",
                               "qwen3vl-8b-nvfp4", "flux2-vae"]},
    # FLUX 3 Image Klein (2026-10-18): int8 ConvRot 5.8 GB diffusion + 4.9 GB
    # Qwen3-VL-4B encoder (offloaded before sampling) + 0.3 GB VAE. Declared
    # cuda only: the ConvRot int8 build is unmeasured on mps/cpu here. Needs
    # ComfyUI core >= v0.41.0 (checked by the adapter's assert_usable).
    "flux3_klein": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["flux3-image-klein-int8-convrot",
                               "qwen3vl-4b-int8-convrot", "flux2-vae"]},
    # The same FLUX 3 Klein files with portrait references always on (2026-10-20).
    "flux3_klein_ref": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["flux3-image-klein-int8-convrot",
                               "qwen3vl-4b-int8-convrot", "flux2-vae"]},
    # MOSS-Image SFT (2026-10-19): int8 ConvRot 5.4 GB diffusion + 0.6 GB 4-step
    # LoRA (2026-12-31) + 7.3 GB Qwen3.5-9B w4a8 encoder (offloaded before
    # sampling) + 0.25 GB small Flux 2 VAE. mps since 2026-12-31: on a 24 GB M6
    # Mac mini (ComfyUI 0.50.0, torch 2.15.0) core unpacks the int8 model layer by
    # layer on the Metal GPU and keeps the encoder on the CPU: about 60 s a
    # 1472x832 still and 30 s an 832x480 one, loading included. Unmeasured on a
    # 16 GB Mac and on cpu. Needs ComfyUI core >= v0.42.0 (checked by the
    # adapter's assert_usable and core_problem).
    "moss_image": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["moss-image-sft-int8-convrot", "moss-sft-4step-lora",
                               "qwen3.5-9b-w4a8-gptq", "flux2-vae-small"]},
    # Qwen-Image 2.1 (2026-11-22): int8 ConvRot 7.3 GB diffusion + 9.4 GB
    # Qwen3-VL-8B int8 encoder (offloaded before sampling) + 0.7 GB VAE. Declared
    # cuda only: unmeasured on a Mac (core can unpack int8 there, as MOSS-Image
    # does) and on cpu. Measured on the RTX 5080 16 GB with no out-of-memory at
    # 1024 and 2048 (planning/qwen_image_21/probe_2026-11-22.md). Needs ComfyUI
    # core >= v0.37.0 (checked by the adapter's assert_usable and core_problem).
    "qwen_image_21": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["qwen-image-2.1-int8-convrot",
                               "qwen3vl-8b-int8-convrot", "qwen-image-2.1-vae"]},
    # Krea 2 Turbo (2026-12-31): int8 ConvRot 13.5 GB diffusion + 4.9 GB
    # Qwen3-VL-4B int8 encoder (offloaded before sampling) + 0.25 GB Qwen-Image
    # VAE. Declared cuda only: unmeasured on a Mac (core can unpack int8 there, as
    # MOSS-Image does) and on cpu. Measured on the RTX 5080 16 GB with no
    # out-of-memory at 1472x832. Needs ComfyUI core >= v0.30.0 (checked by the
    # adapter's assert_usable and core_problem).
    "krea2_turbo": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["krea2-turbo-int8-convrot",
                               "qwen3vl-4b-int8-convrot", "qwen-image-vae"]},
    # SD 1.5 (2026-09-07): the SMALL local image engine, and the only one that
    # fits a 16 GB Apple Silicon box. mps IS DECLARED EXPLICITLY AND ON PURPOSE
    # -- copying z_image_turbo's ["cuda"] row (directly below) would have made
    # this engine register fine and then never be offered on a Mac, silently,
    # which is the exact failure apple/ADDING_IMAGE_AND_VIDEO_LANES.md warns
    # about. cpu is listed because a 1.99 GB SD 1.5 genuinely does run there,
    # slowly; practical_without_gpu stays False because "runs" is not
    # "practical" for a 20-step sampler.
    "sd15": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["sd15-v1-5-pruned-emaonly-fp16"]},
    "z_image_turbo": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": False, "sidecar_conditional": False,
        "model_requirements": ["z-image-turbo"]},
    # Cloud partner STILLS (S1 stills lane 2026-07-03): no local weights, no
    # VRAM, CPU-side (the provider does the compute; canonicalize_image is a
    # pure PIL op). The registry-consistency invariant (test_workflow_rows
    # :217) requires ONE row per registered engine and vice versa.
    "cloud_flux_pro": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
    "cloud_nano_banana_2": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
    "cloud_seedream_2": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
    "cloud_krea_2_turbo": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
    # `ideo` -- plain cloud Ideogram scene-still (S1+1). node_key cloud_ideogram_v4.
    "ideo": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
    "google_image": {"required_toolchain": None, "requires_sidecar": False,
        "device_backends": ["cuda", "cpu", "mps"], "requires_vendor": None,
        "needs_fp8_te": False, "needs_fp4_te": False,
        "practical_without_gpu": True, "sidecar_conditional": False,
        "model_requirements": []},
}
__all__.append("CAPABILITIES")


# ---------------------------------------------------------------------------
# There is NO validated-subset dropdown filter (C4 -- "registry IS the menu"):
# every REGISTERED image engine is SELECTABLE; the per-role director COMBO is
# built from all_engine_names() (validation is the operator's MANUAL process,
# never a code gate). The "+ Add Custom Model" sentinel is the escape hatch.
# ---------------------------------------------------------------------------
