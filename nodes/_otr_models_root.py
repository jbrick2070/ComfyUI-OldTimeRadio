r"""Where this box keeps its model weights, and nothing else.

THE ONE OWNER of ``_models_root()``. Every part of the pack that needs to know
where weights live -- audio engines, video engines, the provisioner, the lane
weight fetcher, the asset index -- asks here.

WHY THIS MODULE EXISTS SEPARATELY. A question every subsystem asks must not
depend on one optional backend. Nothing here knows or cares which writer or
which loader is in use; it resolves a directory and raises when it honestly
cannot.

IT IS DELIBERATELY DEPENDENCY-LIGHT: stdlib plus the pack's own env shim and
its stdlib config scanner (``_otr_models_config``), no
torch, no transformers, no model library, and the one runtime-only import
(``folder_paths``) is made lazily inside the function and guarded. A caller must
be able to ask where the models are without loading a model, and a cold import
must stay cold.

IT SITS IN ``nodes/`` ON PURPOSE. Step 5 below walks up from ``__file__`` to
find ComfyUI's ``models/`` beside ``custom_nodes/``, so moving this file one
level in or out silently changes which directory that step returns.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
# ComfyUI's own model-paths config, read with a stdlib line scanner. Stdlib
# only, like this module.
try:
    from . import _otr_models_config as _MC
except ImportError:  # pragma: no cover -- flat test imports
    import _otr_models_config as _MC  # type: ignore

#: ``_models_root`` keeps its leading underscore: sixteen call sites already
#: import it under that name, and a second public spelling is exactly the kind
#: of drift this extraction exists to end.
__all__ = ["ModelsRootUnresolved", "_models_root", "model_type_dir"]


class ModelsRootUnresolved(RuntimeError):
    r"""No models root could be resolved, and guessing would create garbage.

    Raised only after the env vars, ComfyUI's configured tree, ComfyUI's
    model-paths config files, ``folder_paths.models_dir`` and the sibling
    ``models/`` directory have all been tried. Callers that can carry on
    without weights should catch it; a fetcher should let it out, because
    downloading gigabytes into a guessed path is worse than stopping.
    """


def _configured_tree() -> "Path | None":
    """The folder holding the first configured ``checkpoints`` path, or None
    outside a running ComfyUI (no ``folder_paths``, or one without
    ``get_folder_paths``, such as the test stub)."""
    try:
        import folder_paths  # ComfyUI runtime only
        first = folder_paths.get_folder_paths("checkpoints")[0]
    except Exception:  # noqa: BLE001 -- outside ComfyUI, fall through
        return None
    return Path(first).expanduser().parent


def _comfy_base() -> "str | None":
    """ComfyUI's base folder: ``folder_paths.base_path`` inside a running
    ComfyUI (it honours ``--base-directory``), else None so the config scanner
    walks up from its own file to the folder holding ``custom_nodes/``."""
    try:
        import folder_paths  # ComfyUI runtime only
        base = getattr(folder_paths, "base_path", None)
    except Exception:  # noqa: BLE001 -- outside ComfyUI, fall through
        return None
    return str(base) if isinstance(base, (str, os.PathLike)) and base else None


def _models_root() -> Path:
    r"""Where the weights live: env, then the user's ComfyUI configuration,
    then ComfyUI's own models folder.

    The order matters and each step is here for a reason.

    1. The env vars win outright. That is how anyone puts weights wherever
       they like, and how every pod run is pinned.
    2. Inside a running ComfyUI, the tree the USER configured: the folder
       holding the first ``checkpoints`` path, which is where
       extra_model_paths.yaml (and ComfyUI Desktop's own config) puts a
       relocated tree first. ADDED 2026-09-25 after the 4060 measured the
       defect: a leftover, EMPTY models folder won on bare existence and sent
       the writer's LLM folder out of Desktop's ``ComfyUI-Shared\models``
       while every other category resolved there. A directory existing is not
       a configuration. Inside ComfyUI, ask ComfyUI -- its live answer also
       covers a ``--extra-model-paths-config`` given on the command line,
       which no file scan can see.
    3. Outside a running ComfyUI (fetch scripts, the provisioner), the same
       configuration READ FROM DISK by ``_otr_models_config``:
       ``<comfy>/extra_model_paths.yaml``, then ComfyUI Desktop's
       ``extra_models_config.yaml``, taking ``download_model_base`` (else the
       parent of a ``checkpoints`` path) when that folder exists. REPLACED
       2026-11-29 (registry review, Finding 6): this step used to be one
       developer's Windows folder as a literal, existence-gated. That folder
       is exactly what the reference machine's Desktop config names as
       ``download_model_base``, so the machine resolves the same tree, now
       for a reason any other box shares.
    4. ComfyUI's own ``folder_paths.models_dir`` -- the friendly default a
       fresh install should get, on any OS.

    WHAT MUST NEVER HAPPEN: preferring <comfy>/models over a configured tree.
    The reference machine has BOTH, the second holds a plausible 34 entries,
    and an earlier version guessed it and returned the wrong root while
    looking verified.
    """
    raw = (
        otr_env.get("OTR_COMFYUI_MODELS_ROOT")
        or otr_env.get("COMFYUI_MODELS_ROOT")
    )
    if raw:
        return Path(raw).expanduser()
    configured = _configured_tree()
    if configured is not None:
        return configured
    from_config = _MC.config_file_root(otr_env.get, comfy_base=_comfy_base())
    if from_config:
        return Path(from_config)
    try:
        import folder_paths  # ComfyUI runtime only
        base = getattr(folder_paths, "models_dir", None)
        if base:
            return Path(base).expanduser()
    except Exception:  # noqa: BLE001 -- outside ComfyUI, fall through
        pass
    # 5. The ComfyUI checkout puts custom_nodes/ beside models/, so when this
    #    pack sits where it is installed the sibling directory IS the answer.
    #    This is the step that makes a Linux or Docker box work with no
    #    environment variable, because step 4 is unavailable outside a running
    #    ComfyUI -- which is exactly when a fetch script calls this.
    #    os.path rather than pathlib on purpose: Path() binds to the host
    #    flavour, so a test that simulates POSIX cannot construct one here.
    #
    #    FOUR dirname() CALLS, COUNTED FROM THIS FILE. It was THREE until
    #    2026-09-23, which landed on <comfy>/custom_nodes/models -- a directory
    #    INSIDE custom_nodes rather than the models/ dir beside it. Commit
    #    fa87d1c4 (2026-09-21) introduced this step with the wrong depth; it
    #    never resolved on a normal install until the fix.
    #
    #    THE DEPTH IS COUNTED FROM THIS FILE'S LOCATION, so moving this module
    #    changes the answer silently. tests/test_models_root_is_one_owner.py
    #    pins both the depth and the resolved path for that reason.
    sibling = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))), "models")
    if os.path.isdir(sibling):
        return Path(sibling)
    # 6. Nothing resolved: refuse, on every OS. Until 2026-11-29 Windows fell
    #    back to a hard-coded developer folder here. Returning a path nobody
    #    configured is what put 3.7 GB of AnimateDiff lane weights into a
    #    directory of that literal name INSIDE the repo on a Linux pod
    #    (2026-09-21), and on Windows it would create a top-level folder a
    #    stranger never asked for. scripts/otr_fetch_lane_weights.py has its
    #    own fallback for precisely this case and only reaches it when this
    #    function declines.
    raise ModelsRootUnresolved(
        "no models root: set OTR_COMFYUI_MODELS_ROOT (or COMFYUI_MODELS_ROOT), "
        "point ComfyUI's extra_model_paths.yaml at your models folder, or run "
        "inside ComfyUI so folder_paths is importable. Refusing to guess a "
        "folder, because a guessed path would be created and filled with "
        "downloads nobody asked for."
    )


#: ComfyUI's own legacy folder names (``folder_paths.map_legacy``), mirrored so
#: the answer off the runtime matches the answer on it.
_LEGACY_CATEGORY = {"unet": "diffusion_models", "clip": "text_encoders"}

_PIN_VARS = _MC.PIN_VARS


def _registered_dirs(category: str, folder_paths=None) -> list:
    """The folders ComfyUI scans for ``category``, first one first; empty
    outside a running ComfyUI, for an unknown category, or for a stub without
    ``get_folder_paths``."""
    try:
        if folder_paths is None:
            import folder_paths  # ComfyUI runtime only
        return [Path(p).expanduser()
                for p in folder_paths.get_folder_paths(category)]
    except Exception:  # noqa: BLE001 -- outside ComfyUI, or KeyError
        return []


def _is_under(folder: Path, root: Path) -> bool:
    here = os.path.normcase(os.path.abspath(os.fspath(folder)))
    top = os.path.normcase(os.path.abspath(os.fspath(root)))
    try:
        return os.path.commonpath([here, top]) == top
    except ValueError:  # different drives
        return False


def model_type_dir(category: str, *, folder_paths=None) -> Path:
    r"""The folder for one model TYPE: where ComfyUI looks for it first, which
    is where a new download of that type belongs.

    WHY PER TYPE (2026-09-25). ``_models_root()`` is one folder and callers
    joined a type name onto it. But extra_model_paths.yaml sets every type
    separately -- ``is_default`` applies per yaml block, to the keys that block
    declares -- so on the reference machine ``checkpoints`` resolves first to
    its relocated models tree while ``upscale_models`` resolves first to the
    Documents tree. "Root plus type" can name a folder ComfyUI does not
    read first for that type. Inside ComfyUI, ask ComfyUI.

    1. ``unet`` and ``clip`` become ``diffusion_models`` and ``text_encoders``.
    2. Inside a running ComfyUI, the registered folders for the type. With an
       env pin set, the first of them that sits UNDER the pin, else the first
       -- a pin naming a folder ComfyUI does not scan would fetch files the
       loader cannot load (the visual-assets rule: native order wins).
    3. Otherwise ``_models_root() / category``, where an env pin is exclusive.

    ``folder_paths`` may be passed in (the visual-assets gate is handed one);
    otherwise the runtime module is imported lazily, so this module stays
    cold-import clean. Never raises inside ComfyUI: ``checkpoints`` is always
    registered, so step 3 resolves there. Off Windows with nothing resolvable
    it raises ``ModelsRootUnresolved``, as ``_models_root()`` does.
    """
    category = _LEGACY_CATEGORY.get(category, category)
    registered = _registered_dirs(category, folder_paths)
    if registered:
        raw = next((otr_env.get(v) for v in _PIN_VARS if otr_env.get(v)), None)
        if raw:
            pin = Path(raw).expanduser()
            for folder in registered:
                if _is_under(folder, pin):
                    return folder
        return registered[0]
    return _models_root() / category
