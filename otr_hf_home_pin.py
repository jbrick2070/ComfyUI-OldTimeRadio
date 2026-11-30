"""Choose the HF_HOME prestartup may assign. Stdlib only.

Prestartup must not import the node package to make this choice. The
configured models root (an env pin, or the folder ComfyUI's model-paths
config names) comes from ``nodes/_otr_models_config.py``, a stdlib-only
leaf this module LOADS BY FILE PATH -- the way prestartup loads this file --
so the ``nodes`` package and its ``__init__`` are never imported. The pack's
own HF env default asks the same scanner, so the two agree.
This module has no import-time side effects: registry, long-path, config and
write checks run only when asked.
"""
import importlib.util
import logging
import os
import sys
import uuid
from os import environ, getenv

_UNSET = object()
_SCANNER_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "nodes", "_otr_models_config.py")


def _user_models_root():
    """The configured models root (env pin, else ComfyUI's model-paths
    config), or None. Loads the stdlib scanner by path. Never raises: a
    prestartup that dies takes the whole boot with it."""
    try:
        spec = importlib.util.spec_from_file_location(
            "otr_models_config_prestartup", _SCANNER_FILE)
        scanner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scanner)
        return scanner.user_models_root(environ.get)
    except Exception:  # noqa: BLE001 -- no config is "not configured"
        return None


def _registry_hf_home():
    """HKCU\\Environment\\HF_HOME, or None. Never raises."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ,
        ) as key:
            value, _typ = winreg.QueryValueEx(key, "HF_HOME")
    except Exception:  # noqa: BLE001 -- a missing key is "not set"
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _long_paths_enabled():
    """True when Windows' 260-char limit is lifted registry-wide.

    python.exe already ships longPathAware, so this key is the deciding
    half. Never raises: a prestartup that dies takes the whole boot with it.
    """
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            return int(winreg.QueryValueEx(key, "LongPathsEnabled")[0]) == 1
    except Exception:  # noqa: BLE001 -- absent key = off
        return False


def _user_hf_cache():
    """The huggingface_hub-shaped user cache, via os.path only.

    ``getenv`` is imported by name and bound once, the shape the pack's env
    owner uses; this file runs too early in the boot to ask that owner.
    """
    return os.path.join(
        getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface",
    )


def _write_probe(path):
    """True when ``path`` can be created and a file written there. Never raises.

    The probe file is created EXCLUSIVELY (``"x"``) under a name unique to this
    process and call, so it can never truncate or delete a file it did not
    create -- not a user's file, and not a probe another process is writing.
    Only the file this call created is removed.
    """
    probe = os.path.join(path, ".otr_hf_write_probe_%d_%s"
                         % (os.getpid(), uuid.uuid4().hex))
    try:
        os.makedirs(path, exist_ok=True)
        handle = open(probe, "x", encoding="ascii")
    except OSError:
        return False  # nothing was created, so nothing is removed
    try:
        with handle:
            handle.write("ok")
        written = True
    except OSError:
        written = False
    try:
        os.remove(probe)  # the file THIS call created, and only that one
    except OSError:
        pass
    return written


def _default_log(message):
    logging.getLogger("OTR").warning("%s", message)


def _choose_hf_home(
    models_adjacent,
    room,
    *,
    platform=_UNSET,
    registry_value=_UNSET,
    hub_cache=_UNSET,
    legacy_hub_cache=_UNSET,
    long_paths_enabled=_UNSET,
    models_root=_UNSET,
    models_root_exists=_UNSET,
    user_cache=_UNSET,
    write_probe=_UNSET,
    log=_UNSET,
):
    """Return the HF_HOME to assign, or None to leave it unset.

    Candidate order, first qualifier wins:

    1. Windows ``HKCU\\Environment\\HF_HOME`` when ``len(value) <= room``.
    2. Process ``HF_HUB_CACHE``, then ``HUGGINGFACE_HUB_CACHE``, same rule.
    3. ``models_adjacent`` when not Windows, or it fits ``room``, or
       ``LongPathsEnabled=1``.
    4. ``<configured models root>\\huggingface`` when that root exists, the
       candidate fits, and the write probe succeeds. The root is an env pin
       (``OTR_COMFYUI_MODELS_ROOT``, ``COMFYUI_MODELS_ROOT``) or the folder
       ComfyUI's model-paths config names (``download_model_base``, else the
       parent of ``checkpoints``); see ``nodes/_otr_models_config.py``.
    5. The user cache, when it fits and the write probe succeeds.
    6. None. Every refused candidate has already been logged with its length.

    A too-long value is never returned. Keyword arguments default to the
    live machine; tests pass them so this stays callable without booting.
    """
    if platform is _UNSET:
        platform = sys.platform
    if registry_value is _UNSET:
        registry_value = _registry_hf_home() if platform == "win32" else None
    if hub_cache is _UNSET:
        hub_cache = environ.get("HF_HUB_CACHE")
    if legacy_hub_cache is _UNSET:
        legacy_hub_cache = environ.get("HUGGINGFACE_HUB_CACHE")
    if long_paths_enabled is _UNSET:
        long_paths_enabled = _long_paths_enabled()
    if user_cache is _UNSET:
        user_cache = _user_hf_cache()
    if write_probe is _UNSET:
        write_probe = _write_probe
    if log is _UNSET:
        log = _default_log

    def fits(path):
        return len(path) <= room

    def refuse(path, why):
        log(
            "OldTimeRadio prestartup: refused HF_HOME candidate %s "
            "(%d characters): %s" % (path, len(path), why)
        )

    if platform == "win32" and registry_value:
        if fits(registry_value):
            return registry_value
        refuse(registry_value, "longer than the %d-character room" % room)

    for label, value in (
        ("HF_HUB_CACHE", hub_cache),
        ("HUGGINGFACE_HUB_CACHE", legacy_hub_cache),
    ):
        if not value:
            continue
        if fits(value):
            return value
        refuse(value, "%s is longer than the %d-character room" % (label, room))

    if platform != "win32" or fits(models_adjacent) or long_paths_enabled:
        return models_adjacent
    refuse(
        models_adjacent,
        "longer than the %d-character room and LongPathsEnabled is off" % room,
    )

    if platform == "win32":
        # Resolved only here: the config scan is file I/O no other branch needs.
        if models_root is _UNSET:
            configured = _user_models_root()
            models_root = (os.path.join(configured, "huggingface")
                           if configured else None)
        if models_root_exists is _UNSET:
            models_root_exists = bool(models_root) and os.path.isdir(
                os.path.dirname(models_root))
    if platform == "win32" and not models_root:
        log(
            "OldTimeRadio prestartup: no configured models root "
            "(OTR_COMFYUI_MODELS_ROOT, COMFYUI_MODELS_ROOT, or a "
            "download_model_base / checkpoints folder in ComfyUI's model-paths "
            "config); skipping that HF_HOME candidate"
        )
    elif platform == "win32":
        if not models_root_exists:
            refuse(models_root, "the configured models root does not exist")
        elif not fits(models_root):
            refuse(models_root, "longer than the %d-character room" % room)
        elif write_probe(models_root):
            return models_root
        else:
            refuse(models_root, "write probe failed")

    if not fits(user_cache):
        refuse(user_cache, "longer than the %d-character room" % room)
    elif write_probe(user_cache):
        return user_cache
    else:
        refuse(user_cache, "write probe failed")

    log(
        "OldTimeRadio prestartup: leaving HF_HOME unset; no candidate fit "
        "in %d characters" % room
    )
    return None
