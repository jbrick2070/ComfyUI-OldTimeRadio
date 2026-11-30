"""
_otr_hf_env.py  --  HF_HOME + canonical snapshot resolver
==========================================================

Reads HF_HOME from the Windows user environment (HKCU\\Environment) because
the running ComfyUI Desktop process often does not inherit the User-scope
env vars (Electron processes started from non-Explorer parents miss them).

Provides:

    ensure_hf_home() -> str
        Resolve HF_HOME (registry > os.environ > default), export it back
        into os.environ so transformers / huggingface_hub pick it up
        without explicit ``cache_dir=`` arguments. Returns the resolved
        path. Idempotent.

    resolve_snapshot_dir(model_id, hf_home=None) -> str | None
        Return the newest MATERIALIZED snapshot (one containing a real
        weight blob), or None if no complete snapshot is cached. Useful for
        passing directly to ``model_loader()`` as a path instead of a Hub ID.

    resolve_snapshot_file(model_id, filename, hf_home=None) -> str | None
        Return the newest materialized copy of one metadata file across all
        cached snapshots. This supports HF's split-snapshot layout where a
        newer metadata revision (for example ``chat_template.jinja``) sits
        beside an older, complete weight revision.

Why this exists (BUG-LOCAL-085):
    Last night's full re-render OOM'd at Mistral-Nemo prefill with 24 GiB
    allocated on a 16 GiB GPU. Diagnosis: NF4 quantization config WAS
    built and passed to model_loader, but transformers fell back to
    full bf16 because cache resolution failed on the Mistral-Nemo
    sharded-safetensors layout under local_files_only. Tested in
    isolation: passing the snapshot directory path directly to
    model_loader loads cleanly at 7.79 GiB with all 280 Linear
    modules quantized to 4-bit NF4 -- proves the bug is the cache
    resolution path, not the quantization config.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
# The writer's REAL-FILE folder (2026-09-25). Stdlib only, so this module still
# imports on its own before the catalog does.
try:
    from . import _otr_llm_folder as _LLM
except ImportError:  # pragma: no cover -- flat test imports
    import _otr_llm_folder as _LLM  # type: ignore
# ComfyUI's own model-paths config, read by a stdlib line scanner. Prestartup's
# ``otr_hf_home_pin`` loads the same file by path, so the two agree.
try:
    from . import _otr_models_config as _MC
except ImportError:  # pragma: no cover -- flat test imports
    import _otr_models_config as _MC  # type: ignore

log = logging.getLogger("OTR._otr_hf_env")

_REG_KEY = "Environment"
_REG_HF_HOME = "HF_HOME"
#: Same room as prestartup_script.py. A second copy, locked by
#: tests/test_hf_home_fits_max_path.py, so this resolver cannot re-pin a
#: path prestartup already refused.
_HF_WINDOWS_PATH_BUDGET = 259
_HF_LONGEST_TAIL = 162
_HF_ROOM = _HF_WINDOWS_PATH_BUDGET - _HF_LONGEST_TAIL - 1


def _within_hf_room(path: str) -> bool:
    """True when ``path`` can hold the longest cache tail on this platform.

    The budget is a Windows MAX_PATH limit. Off Windows every path qualifies.
    """
    if sys.platform != "win32":
        return True
    return len(path) <= _HF_ROOM


def _user_hf_cache() -> str:
    """huggingface_hub's own cache root: XDG_CACHE_HOME or ~/.cache."""
    base = (otr_env.get("XDG_CACHE_HOME") or "").strip() or str(
        Path.home() / ".cache")
    return str(Path(base) / "huggingface")


def _default_hf_home() -> str:
    r"""The HF cache root to fall back to when nothing else names one.

    WHY THIS IS A FUNCTION AND NOT A CONSTANT. A constant Windows drive path
    is an absolute path on Windows, but on macOS and Linux it is a perfectly
    LEGAL RELATIVE FILENAME, backslashes and colon included. So instead of
    failing, the process would quietly create a directory literally named
    after that drive path inside whatever the working directory happens to be -- the repo checkout,
    in the case that found this -- and download models into it.

    MEASURED 2026-09-08: 8.7 GB of duplicate cache, including a second copy of
    the Qwen3.5-4B writer, sitting untracked in the repo tree beside a perfectly
    good 66 GB cache in ``~/.cache/huggingface``. Nothing errored, nothing
    warned, and `git status` was the only symptom.

    Off Windows the answer is Hugging Face's OWN default, ``~/.cache/huggingface``
    (or ``$XDG_CACHE_HOME/huggingface``) -- the same root every other tool on
    the machine already uses, so a model fetched by any of them is a model this
    pack does not fetch again.

    ON WINDOWS it is ``<models root>\huggingface`` when the user has
    CONFIGURED a models root that exists: ``OTR_COMFYUI_MODELS_ROOT`` /
    ``COMFYUI_MODELS_ROOT``, or the folder ComfyUI's model-paths config names
    (``_otr_models_config``: ``download_model_base``, else the parent of
    ``checkpoints``). Otherwise the same user cache. Creating a folder for a
    stranger is not this function's job. Until 2026-11-29 the root was one
    developer's folder as a literal (registry review, Finding 6); that folder
    is what the reference machine's ComfyUI Desktop config names, so it
    resolves the same path now. Prestartup (``otr_hf_home_pin``) runs the same
    scanner, loaded by path because it must not import ``nodes/``.
    """
    if sys.platform == "win32":
        root = _MC.user_models_root(otr_env.get, platform="win32")
        if root and Path(root).is_dir():
            return str(Path(root) / "huggingface")
    return _user_hf_cache()
_WEIGHT_SUFFIXES = (".safetensors", ".bin")
# Twin of _otr_model_catalog._WEIGHT_INDEX_NAMES -- keep the two in step.
_WEIGHT_INDEX_NAMES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

_CACHE: dict[str, str | None] = {"hf_home": None, "resolved": False}


def _read_hf_home_from_winreg() -> str | None:
    """Look up HF_HOME in HKEY_CURRENT_USER\\Environment.

    Returns the string value or None when the key is absent, the
    platform is not Windows, or the lookup raises for any reason.
    """
    try:
        import winreg  # Windows-only stdlib module
    except ImportError:
        return None

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            _REG_KEY,
            0,
            winreg.KEY_READ,
        ) as key:
            value, _type = winreg.QueryValueEx(key, _REG_HF_HOME)
            if isinstance(value, str) and value.strip():
                return value.strip()
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001
        log.debug("_otr_hf_env: winreg HF_HOME lookup failed: %s", exc)
        return None
    return None


def ensure_hf_home() -> str:
    """Resolve HF_HOME and export it into os.environ.

    Order of precedence:
        1. os.environ['HF_HOME']  (already in process env)
        2. HKCU\\Environment\\HF_HOME  (Windows User-scope)
        3. :func:`_default_hf_home` -- '<configured models root>\\huggingface'
           on Windows when that root exists, otherwise the user cache
           ('~/.cache/huggingface', or '$XDG_CACHE_HOME/huggingface')

    A registry value or default longer than the Windows path room is
    refused and not exported. An empty return means HF_HOME stays unset.
    A value already in the process environment is kept.

    Result is cached for the lifetime of the process. Idempotent --
    safe to call from multiple module init paths.

    Returns the absolute HF_HOME path, or '' when nothing short enough
    remains. Also writes, when a path is chosen:
        os.environ['HF_HOME']      = resolved value
        os.environ['HF_HUB_CACHE'] = <resolved value> / 'hub'
    """
    if _CACHE["resolved"]:
        return _CACHE["hf_home"] or ""

    # 1. Already in process env? Prestartup owns that choice.
    env_val = (otr_env.get("HF_HOME") or "").strip()
    if env_val:
        resolved = env_val
        source = "os.environ"
    else:
        # 2. Windows registry, only when it fits the same room.
        reg_val = _read_hf_home_from_winreg()
        if reg_val and not _within_hf_room(reg_val):
            log.warning(
                "OldTimeRadio: refused HKCU HF_HOME %s (%d characters); "
                "longer than the %d-character room",
                reg_val, len(reg_val), _HF_ROOM,
            )
            reg_val = None
        if reg_val:
            resolved = reg_val
            source = "HKCU\\Environment"
        else:
            # 3. Default, same room. A miss leaves HF_HOME unset.
            resolved = _default_hf_home()
            source = "default"
            if not _within_hf_room(resolved):
                log.warning(
                    "OldTimeRadio: refused default HF_HOME %s "
                    "(%d characters); leaving HF_HOME unset",
                    resolved, len(resolved),
                )
                _CACHE["hf_home"] = ""
                _CACHE["resolved"] = True
                return ""

    # Export so downstream HF tooling picks it up automatically.
    otr_env.pin("HF_HOME", resolved)
    # HF_HOME is the cache *root*; HF_HUB_CACHE is the hub subdirectory.
    # Pointing both variables at the same path makes huggingface_hub scan
    # ``...\huggingface\models--*`` while OTR stores the weights under
    # ``...\huggingface\hub\models--*``. That mismatch can turn a complete
    # offline cache into a false miss and trigger an unwanted download.
    hub_cache = str(Path(resolved) / "hub")
    otr_env.pin("HF_HUB_CACHE", hub_cache)
    _CACHE["hf_home"] = resolved
    _CACHE["resolved"] = True
    log.info(
        "[OTR_HF_ENV] HF_HOME=%r HF_HUB_CACHE=%r (source=%s); "
        "exported to os.environ",
        resolved, hub_cache, source,
    )
    return resolved


def _model_id_to_cache_dirname(model_id: str) -> str:
    """Convert 'mistralai/Mistral-Nemo-Instruct-2407' to
    'models--mistralai--Mistral-Nemo-Instruct-2407'.
    """
    return "models--" + model_id.replace("/", "--")


def _shards_named_by_index(snapshot_path: Path) -> set[str] | None:
    """Shard filenames a sharded repo's index declares, or None if unsharded.

    Empty set means an index exists but is unreadable -- treated as incomplete.
    Deliberate twin of ``_otr_model_catalog._shards_named_by_index``; this
    module stays importable on its own (it resolves HF_HOME before the catalog
    is loaded), so the pair is duplicated rather than shared. Change both.
    """
    for index_name in _WEIGHT_INDEX_NAMES:
        index_path = snapshot_path / index_name
        try:
            if not index_path.is_file():
                continue
            weight_map = json.loads(
                index_path.read_text(encoding="utf-8")
            ).get("weight_map")
        except (OSError, ValueError, AttributeError):
            return set()
        if not isinstance(weight_map, dict) or not weight_map:
            return set()
        return {
            str(name) for name in weight_map.values() if isinstance(name, str)
        }
    return None


def _snapshot_has_weights(snapshot_path: Path) -> bool:
    """Return True only for a snapshot with a COMPLETE materialized weight set.

    Shard completeness is part of the answer: returning True on the first
    nonzero weight file reports a half-downloaded multi-shard repo as present,
    which short-circuits the very download that would repair it. See the fuller
    account in ``_otr_model_catalog._snapshot_has_weights``.
    """
    declared = _shards_named_by_index(snapshot_path)
    if declared is not None:
        if not declared:
            return False
        for shard_name in declared:
            try:
                if (snapshot_path / shard_name).stat().st_size <= 0:
                    return False
            except OSError:
                return False
        return True
    try:
        for child in snapshot_path.iterdir():
            if child.suffix.lower() not in _WEIGHT_SUFFIXES:
                continue
            try:
                if child.stat().st_size > 0:  # follows HF snapshot symlinks
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def _snapshot_candidates(model_id: str, hf_home: str) -> list[Path]:
    snapshots_dir = (
        Path(hf_home)
        / "hub"
        / _model_id_to_cache_dirname(model_id)
        / "snapshots"
    )
    if not snapshots_dir.is_dir():
        return []
    try:
        candidates = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    except OSError:
        return []
    candidates.sort(
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    return candidates


def resolve_snapshot_dir(model_id: str, hf_home: str | None = None) -> str | None:
    """Return the absolute path to the model's weights on disk, or None.

    A COMPLETE folder in ComfyUI's ``LLM`` category (``_otr_llm_folder``, real
    files, where new downloads go since 2026-09-25) wins. Otherwise the model's
    snapshot directory under the canonical HF cache -- every install that
    downloaded before then keeps loading from there, and nothing is moved.

    Layout expected:
        <hf_home>/hub/models--<org>--<name>/snapshots/<commit_sha>/

    Picks the most-recently-modified snapshot that contains at least one
    materialized ``.safetensors`` or ``.bin`` weight file. Metadata-only
    snapshots are intentionally skipped. Returns None when:
        - hf_home directory missing
        - models--<...> directory missing
        - snapshots/ directory missing or empty

    The returned path is suitable for passing directly to
    ``AutoModelForCausalLM.model_loader(snapshot_dir, ...)`` --
    bypasses transformers' Hub-resolution layer entirely.
    """
    plain = _LLM.find_plain_model(model_id)
    if plain is not None:
        log.info("[OTR_HF_ENV] model folder resolved %s -> %s", model_id, plain)
        return str(plain)
    home = hf_home or ensure_hf_home()
    if not home:
        return None
    candidates = _snapshot_candidates(model_id, home)
    if not candidates:
        log.debug(
            "[OTR_HF_ENV] no snapshot dir for %s under %s",
            model_id, Path(home) / "hub",
        )
        return None
    weighted = [p for p in candidates if _snapshot_has_weights(p)]
    if not weighted:
        log.warning(
            "[OTR_HF_ENV] cached snapshots for %s contain no materialized "
            "weight blob under %s",
            model_id, Path(home) / "hub",
        )
        return None
    chosen = weighted[0]
    log.info(
        "[OTR_HF_ENV] snapshot resolved %s -> %s",
        model_id, chosen,
    )
    return str(chosen)


def resolve_snapshot_file(
    model_id: str,
    filename: str,
    hf_home: str | None = None,
) -> str | None:
    """Return a local copy of ``filename`` for the model: any ``LLM`` folder for
    it first, then the newest hub snapshot that has it.

    Resolved INDEPENDENTLY of where the weights are (Bug Bible 02.16): optional
    metadata such as ``chat_template.jinja`` can live in another revision or
    another layout than the weighted one, and a folder holding only metadata is
    never treated as the model root.

    Only a simple basename is accepted; callers cannot escape the snapshot
    directory. Files must resolve to a materialized, non-empty target.
    """
    name = str(filename or "").strip()
    if not name or Path(name).name != name:
        raise ValueError("filename must be one non-empty basename")
    plain = _LLM.find_plain_file(model_id, name)
    if plain is not None:
        log.info("[OTR_HF_ENV] model folder metadata resolved %s:%s -> %s",
                 model_id, name, plain)
        return str(plain)
    home = hf_home or ensure_hf_home()
    if not home:
        return None
    for snapshot in _snapshot_candidates(model_id, home):
        candidate = snapshot / name
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                log.info(
                    "[OTR_HF_ENV] snapshot metadata resolved %s:%s -> %s",
                    model_id, name, candidate,
                )
                return str(candidate)
        except OSError:
            continue
    return None


__all__ = [
    "ensure_hf_home",
    "resolve_snapshot_dir",
    "resolve_snapshot_file",
]
