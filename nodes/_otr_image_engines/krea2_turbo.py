"""Krea 2 Turbo image adapter -- an OPT-IN local still engine (in-process).

Krea's distilled text-to-image model (released 2026-06-22). It runs on stock
ComfyUI CORE (>= v0.30.0), so it is an ordinary ``wrapper_bridge`` split-file
graph like ``moss_image``: UNETLoader -> KSampler -> VAEDecode, with the
Qwen3-VL-4B text encoder and the Qwen-Image VAE.

THREE core changes set that floor, and the last one decides it: the ``krea2``
CLIPLoader type (v0.26.0, commit 2a610155 "feat: Support Krea2 (#14589)"), int8
model files at all (v0.27.0, commit 1a510f04), and int8 ConvRot EMBEDDING tables,
which this text encoder file has (v0.30.0, commit 3d41e3ea "Support int8 convrot
embedding lookup (#15035)").

NOT the cloud engine of the same name: ``cloud_krea_2_turbo`` paints through a
paid partner API; this one runs the downloaded weights on the user's own card.

LICENCE: the Krea 2 Community License Agreement v.1 (2026-06-22). Commercial use is
allowed only while the user and their affiliates earn under US$1M a year, and
whoever deploys the model must put reasonable content filtering or human review in
place, so ``commercial_clean = False`` -- the same shelf as ``flux3_klein``. The pack
ships no weights: they are fetched on first use from Comfy-Org's public, ungated
repackage at an exact pinned revision. See ``_PINNED_SOURCES`` in
``nodes/_otr_visual_assets.py`` and apple/KREA2_LICENSE_ATTESTATION.md.

THE RECIPE is Comfy's own template (``image_krea2_turbo_t2i_int8.json``): the int8
ConvRot checkpoint, 8 steps, cfg 1.0 with the positive prompt zeroed out as the
negative, euler / simple, denoise 1, ``EmptyLatentImage``. The template's prompt
enhancer and its style LoRAs are NOT used: the pack composes its own full scene
caption, visual style included. One file differs: the template loads the fp8 text
encoder and this engine loads the int8 ConvRot one, the same bytes ``flux3_klein``
already fetches.

TEXT-TO-IMAGE ONLY (``accepts_reference_image = False``).

Cold-import clean: only the dep-free registry, role vocabulary and stdlib at
module scope. torch / comfy are lazy inside the functions that need them.
"""
from __future__ import annotations

import logging
import os
import re

from .registry import register, EngineUnusable, EngineUsabilityReason
from .._otr_shared.role_compat import ROLES

try:
    from .._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger("OTR.image.krea2_turbo")

MODEL_ENV = "OTR_KREA2_UNET"
CLIP_ENV = "OTR_KREA2_CLIP"
VAE_ENV = "OTR_KREA2_VAE"

#: The int8 ConvRot build (13.5 GB), Comfy's own pick in its int8 template. Another
#: installed Turbo precision is picked up (see ``_installed_unets``) but never fetched.
_DEFAULT_UNET = "krea2_turbo_int8_convrot.safetensors"
_DEFAULT_CLIP = "qwen3vl_4b_int8_convrot.safetensors"
_DEFAULT_VAE = "qwen_image_vae.safetensors"
_CLIP_TYPE = "krea2"

#: Stock ComfyUI node classes the graph needs. None of them is new, and nor is the
#: ``krea2`` CLIPLoader type enough on its own: v0.26.0 to v0.29.x list it and still
#: cannot read the int8 text encoder. The core's version number is the test.
_REQUIRED_CORE_NODES = ("CLIPLoader", "ConditioningZeroOut", "EmptyLatentImage")
_CORE_FLOOR = (0, 30, 0)
_CORE_UPDATE_MESSAGE = (
    "Update ComfyUI to v0.30.0 or newer: krea2_turbo's model and text encoder are "
    "int8 files that this version cannot read")

_CANVAS_MULTIPLE = 16           # the VAE's 8 times the model's 2-pixel patch
_CANVAS_FLOOR = 256


def _snap(value: int) -> int:
    """Nearest multiple of 16, floored at 256."""
    v = max(_CANVAS_FLOOR, int(value))
    return max(_CANVAS_FLOOR, int(round(v / _CANVAS_MULTIPLE)) * _CANVAS_MULTIPLE)


def _installed_unets():
    """Installed ``krea2_turbo*`` diffusion models, ranked int8 > fp8 > other.
    ``krea2_raw*`` never matches: it is the undistilled model and needs a many-step
    recipe. ``[]`` when none (or ``folder_paths`` absent).

    Each entry is the name exactly as ComfyUI lists it, subfolder included
    (``krea/krea2_turbo_int8_convrot.safetensors``): that is the only name
    ``UNETLoader`` and ``folder_paths.get_full_path`` accept for a file kept in a
    subfolder. Filtering and ranking read the file's own name."""
    try:
        import folder_paths  # ComfyUI runtime; stubbed in tests
        names = folder_paths.get_filename_list("diffusion_models") or []
    except Exception:  # noqa: BLE001
        return []
    cands = [str(n) for n in names
             if os.path.basename(str(n)).lower().startswith("krea2_turbo")
             and str(n).lower().endswith(".safetensors")]

    def _rank(n):
        low = os.path.basename(n).lower()
        return (0 if "int8" in low else 1 if "fp8" in low else 2, low, n.lower())

    return sorted(set(cands), key=_rank)


def _resolve_unet_name():
    """``(loader name, verified)`` -- ONE truth shared by the params and
    ``assert_usable``. Env override (verified iff it resolves) > best installed
    > the fetch default (unverified). An installed pick keeps its subfolder."""
    env = otr_env.get(MODEL_ENV, "").strip()
    installed = _installed_unets()
    if env:
        base = os.path.basename(env)
        # The name the user gave, when it IS a listed name (a relative name
        # picks its own subfolder even when another folder holds a file of
        # the same name); else the first listed file of that name.
        wanted = env.replace(chr(92), "/")
        listed = ([n for n in installed if n.replace(chr(92), "/") == wanted]
                  or [n for n in installed if os.path.basename(n) == base])
        if listed:
            return listed[0], True
        verified = os.path.isfile(env)
        if not verified:
            try:
                import folder_paths
                verified = bool(folder_paths.get_full_path("diffusion_models", base))
            except Exception:  # noqa: BLE001
                pass
        return base, bool(verified)
    if installed:
        return installed[0], True
    return _DEFAULT_UNET, False


def _role_of(profile) -> str:
    if isinstance(profile, dict):
        return str(profile.get("role") or "")
    return str(getattr(profile, "role", "") or "")


def _core_version():
    """The running ComfyUI's version as ``(major, minor, patch)``, or ``None`` when
    it does not say (``comfyui_version`` is ComfyUI's own top-level module)."""
    try:
        import comfyui_version
        found = re.match(r"(\d+)\.(\d+)\.(\d+)", str(comfyui_version.__version__))
    except Exception:  # noqa: BLE001
        return None
    return tuple(int(part) for part in found.groups()) if found else None


def _core_problem(mapping=None):
    """The reason this ComfyUI core cannot run Krea 2, or ``None``.

    ``mapping`` is ComfyUI's NODE_CLASS_MAPPINGS (the queue-time gate passes the
    one it already holds); ``None`` reads it from the running server. A probe
    that cannot run answers ``None`` -- probes never fail a workflow; the
    loader still raises at render if the core really is too old."""
    if mapping is None:
        try:
            import nodes as _comfy_nodes
            mapping = getattr(_comfy_nodes, "NODE_CLASS_MAPPINGS", None)
        except Exception:  # noqa: BLE001
            return None
    if not mapping:
        return None
    if not all(n in mapping for n in _REQUIRED_CORE_NODES):
        return _CORE_UPDATE_MESSAGE
    version = _core_version()
    if version is not None and version < _CORE_FLOOR:
        return _CORE_UPDATE_MESSAGE
    try:
        types = mapping["CLIPLoader"].INPUT_TYPES()["required"]["type"][0]
    except Exception:  # noqa: BLE001 -- an unreadable schema is not a refusal
        return None
    if isinstance(types, (list, tuple)) and _CLIP_TYPE not in types:
        return _CORE_UPDATE_MESSAGE
    return None


@register
class Krea2TurboEngine:
    """The local Krea 2 Turbo adapter (reduced ``prompt -> image`` protocol)."""

    name = "krea2_turbo"
    roles = ROLES
    default_roles = ()               # opt-in; never automatic
    commercial_clean = False         # Krea 2 Community License: under US$1M a year only
    requires_flag = None
    required_inputs = ("text_prompt",)
    engine_version = "1"
    accepts_reference_image = False  # text-to-image only

    _TERMINAL = "decode"

    def _params(self, request):
        """Pure: sampler params from the request + env. Seed, prompt and canvas
        come from the request (deterministic re-gen); the rest is Comfy's
        template recipe."""
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))

        def _eint(name, default):
            try:
                return int(otr_env.get(name, default))
            except (TypeError, ValueError):
                return int(default)

        def _efloat(name, default):
            try:
                return float(otr_env.get(name, default))
            except (TypeError, ValueError):
                return float(default)

        unet, _ok = _resolve_unet_name()
        width = _snap(get("width") or get("w") or _eint("OTR_KREA2_WIDTH", 1024))
        height = _snap(get("height") or get("h") or _eint("OTR_KREA2_HEIGHT", 1024))
        return {
            "unet_name": unet,
            "clip_name": os.path.basename(otr_env.get(CLIP_ENV, "") or _DEFAULT_CLIP),
            "vae_name": os.path.basename(otr_env.get(VAE_ENV, "") or _DEFAULT_VAE),
            "clip_type": _CLIP_TYPE,
            "unet_dtype": otr_env.get("OTR_KREA2_UNET_DTYPE", "default"),
            "prompt": str(get("prompt") or ""),
            "seed": int(get("seed") or 0),
            "steps": _eint("OTR_KREA2_STEPS", 8),
            "cfg": _efloat("OTR_KREA2_CFG", 1.0),
            "sampler_name": otr_env.get("OTR_KREA2_SAMPLER", "euler"),
            "scheduler": otr_env.get("OTR_KREA2_SCHEDULER", "simple"),
            "width": width,
            "height": height,
        }

    def _node_candidates(self, params=None):  # noqa: ARG002
        return {
            "unet": ("UNETLoader",),
            "clip": ("CLIPLoader",),
            "vae": ("VAELoader",),
            "encode": ("CLIPTextEncode",),
            "zero": ("ConditioningZeroOut",),
            "latent": ("EmptyLatentImage",),
            "ksampler": ("KSampler",),
            "decode": ("VAEDecode",),
        }

    def _build_graph(self, params, wire):
        """Pure: Comfy's Krea 2 Turbo t2i graph in ``wrapper_bridge.run_graph``
        form (no prompt enhancer, no style LoRA)."""
        W = wire
        return {
            "unet": {"class": "unet",
                     "inputs": {"unet_name": params["unet_name"],
                                "weight_dtype": params["unet_dtype"]}},
            "clip": {"class": "clip",
                     "inputs": {"clip_name": params["clip_name"],
                                "type": params["clip_type"]}},
            "vae": {"class": "vae", "inputs": {"vae_name": params["vae_name"]}},
            "encode": {"class": "encode",
                       "inputs": {"clip": W("clip", 0), "text": params["prompt"]}},
            # The template's negative: the positive conditioning, zeroed. It is
            # inert at cfg 1.0 and only fills the sampler's socket.
            "zero": {"class": "zero", "inputs": {"conditioning": W("encode", 0)}},
            "latent": {"class": "latent",
                       "inputs": {"width": int(params["width"]),
                                  "height": int(params["height"]),
                                  "batch_size": 1}},
            "ksampler": {"class": "ksampler",
                         "inputs": {"seed": int(params["seed"]),
                                    "steps": int(params["steps"]),
                                    "cfg": float(params["cfg"]),
                                    "sampler_name": params["sampler_name"],
                                    "scheduler": params["scheduler"],
                                    "denoise": 1.0,
                                    "model": W("unet", 0),
                                    "positive": W("encode", 0),
                                    "negative": W("zero", 0),
                                    "latent_image": W("latent", 0)}},
            "decode": {"class": "decode",
                       "inputs": {"samples": W("ksampler", 0),
                                  "vae": W("vae", 0)}},
        }

    def load(self):  # pragma: no cover -- resolved lazily in render_image
        from .._otr_video_engines import wrapper_bridge as _wb
        self._classes = _wb.resolve_graph_classes(self._node_candidates())
        self._loaded = True

    def unload(self) -> None:  # pragma: no cover
        self._classes = None
        self._loaded = False

    def core_problem(self, mapping=None):
        """Read by the queue-time gate (``_refuse_missing_node_packs``) so an
        old core is refused BEFORE the 19 GB fetch, not at the dispatcher."""
        return _core_problem(mapping)

    def assert_usable(self, host_caps, profile, request_template=None):  # noqa: ARG002
        """Fail closed until the diffusion model is INSTALLED and the running
        ComfyUI core can load Krea 2 (>= v0.30.0)."""
        problem = _core_problem()
        if problem:
            raise EngineUnusable(
                self.name, _role_of(profile),
                EngineUsabilityReason.MISSING_MODEL, problem, kind="image",
            )
        _name, verified = _resolve_unet_name()
        if not verified:
            raise EngineUnusable(
                self.name, _role_of(profile),
                EngineUsabilityReason.MISSING_MODEL,
                f"krea2_turbo diffusion model not found (resolved {_name!r}, not "
                f"installed): it is fetched on first use, or point {MODEL_ENV} at "
                f"a krea2_turbo*.safetensors (+ {CLIP_ENV} Qwen3-VL-4B "
                f"encoder / {VAE_ENV} qwen_image_vae)",
                kind="image",
            )
        return self.name

    def prepare(self, host_caps, profile, session_ctx):  # pragma: no cover - GPU
        return {"engine_id": self.name}

    def render_image(self, request, prepared=None):  # pragma: no cover - GPU
        """Mint ONE still and return a decoded uint8 (H,W,3) RGB array."""
        from .._otr_video_engines import wrapper_bridge as _wb
        params = self._params(request)
        classes = getattr(self, "_classes", None) \
            or _wb.resolve_graph_classes(self._node_candidates(params))
        self._classes = classes
        graph = self._build_graph(params, _wb.Wire)
        try:
            # Drop the 5 GB Qwen3-VL encoder the moment its consumers have run so
            # the 13.5 GB model starts sampling with it off the card.
            images = _wb.run_graph(graph, classes, terminal=self._TERMINAL,
                                   free_after_use=True, keep={"unet"},
                                   evict_after_use={"clip"})[0]
            frames = _wb.images_to_uint8(images)
        finally:
            _wb.reclaim_idle_models(reason="krea2_turbo post-decode")
        log.info("[OTR.image.krea2_turbo] minted still %dx%d seed=%d steps=%d "
                 "cfg=%.2f", params["width"], params["height"],
                 params["seed"], params["steps"], params["cfg"])
        return frames[0]

    def teardown(self, prepared) -> None:  # pragma: no cover
        return None


__all__ = ["Krea2TurboEngine", "MODEL_ENV", "CLIP_ENV", "VAE_ENV"]
