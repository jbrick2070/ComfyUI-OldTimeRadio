r"""Where the user TOLD ComfyUI the models live, read from ComfyUI's own config.

WHY THIS EXISTS (registry review, Finding 6, 2026-11-29). The pack used to
carry one developer's models folder as a literal in shipped code: a Windows
drive path that existed on the reference machine and nowhere else. On that
machine it was right for a reason the code never stated -- ComfyUI Desktop's
own ``extra_models_config.yaml`` names that folder as ``download_model_base``.
This module reads that statement instead of hard-coding its answer, so every
box gets the folder ITS config names, and the reference machine gets the same
folder it always did.

THE ORDER, first match wins:

1. ``OTR_COMFYUI_MODELS_ROOT``, then ``COMFYUI_MODELS_ROOT`` -- returned as
   given (user-expanded), whether or not the folder exists yet. A pin is an
   instruction, not a guess.
2. ComfyUI's config files, in this order:
   * ``<comfy_base>/extra_model_paths.yaml`` (the documented relocation file);
   * ComfyUI Desktop's ``extra_models_config.yaml`` --
     ``%APPDATA%\ComfyUI\`` on Windows,
     ``~/Library/Application Support/ComfyUI/`` on macOS,
     ``${XDG_CONFIG_HOME:-~/.config}/ComfyUI/`` elsewhere.
   In each file ``download_model_base`` is preferred, then the PARENT of a
   ``checkpoints`` path; blocks marked ``is_default: true`` are read first. A
   candidate counts only when that directory EXISTS -- a folder named in a
   stale config is not a models tree.
3. Nothing: ``None``. The caller decides what its own fallback is.

STDLIB ONLY, NO PACK IMPORTS, NO ENVIRONMENT ACCESS OF ITS OWN. Two callers
with different rules share it: ``nodes/_otr_models_root.py`` and
``nodes/_otr_hf_env.py`` pass the pack's env owner, and the repo-root
``otr_hf_home_pin.py`` -- which runs in prestartup and must not import the
``nodes`` package -- loads THIS FILE by path and passes ``os.environ.get``.
That path load is why this module may never grow a relative import or a
third-party dependency; ``tests/test_models_root_is_one_owner.py`` holds it to
that.

NO YAML LIBRARY. ComfyUI's model-path files are a flat two-level shape --
top-level blocks of ``key: value`` lines, with ``|`` block scalars for
multi-path keys -- and that is all this reads. Comments, quotes, CRLF and a
BOM are handled; anything fancier is skipped rather than guessed at, which
costs nothing because a skipped file simply falls through to the next step.
"""
from __future__ import annotations

import os
import re
import sys

__all__ = [
    "PIN_VARS",
    "user_models_root",
    "config_file_root",
    "default_config_paths",
    "scan_config_file",
]

#: The two env pins, in precedence order. Shared with ``_otr_models_root``.
PIN_VARS = ("OTR_COMFYUI_MODELS_ROOT", "COMFYUI_MODELS_ROOT")

#: A config file larger than this is not a model-paths file; do not read it.
_MAX_CONFIG_BYTES = 1 << 20

_KEY_LINE = re.compile(r"^(?P<key>[A-Za-z0-9_.\-]+)\s*:(?:\s+(?P<value>.*))?$")
_BLOCK_SCALAR = re.compile(r"^[|>][+-]?\d*$")


def _strip_comment(text: str) -> str:
    """``text`` without a trailing YAML comment: a ``#`` at the start or after
    whitespace, outside quotes. A ``#`` inside a path (``C:/a#b``) is kept."""
    quote = ""
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or text[index - 1] in " \t"):
            return text[:index].rstrip()
    return text.rstrip()


def _unquote(value: str) -> str:
    """A scalar without its surrounding quotes, with YAML's quote escapes."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace("\\\\", "\\").replace('\\"', '"')
    return value


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _parse_blocks(text: str) -> list:
    """Top-level blocks as ``[{key: [value, ...]}, ...]``, in file order.

    A value list has one entry for a plain scalar and one per non-empty line
    for a ``|`` block scalar. Keys at the top level (indent 0) open a block;
    deeper keys belong to the open block.
    """
    blocks: list = []
    current = None
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    index = 0
    while index < len(lines):
        raw = lines[index]
        index += 1
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = _indent_of(line)
        match = _KEY_LINE.match(line.strip())
        if match is None:
            continue
        key = match.group("key")
        value = (match.group("value") or "").strip()
        if indent == 0:
            current = {}
            blocks.append(current)
            continue
        if current is None:
            continue
        if _BLOCK_SCALAR.match(value):
            # Literal block: every following line indented deeper than the
            # key is one path. A '#' inside a block scalar is content in YAML.
            values = []
            while index < len(lines):
                body = lines[index]
                if body.strip() and _indent_of(body) <= indent:
                    break
                index += 1
                if body.strip():
                    values.append(body.strip())
            current[key] = values
            continue
        current[key] = [_unquote(value)] if value else []
    return blocks


def _absolute(path: str, base_path: "str | None", yaml_dir: str) -> str:
    """Resolve one config path the way ComfyUI's ``load_extra_path_config``
    does: expand ``~`` and variables, then join a relative path onto the
    block's ``base_path`` or, failing that, the yaml file's own folder."""
    path = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isabs(path):
        path = os.path.join(base_path or yaml_dir, path)
    return os.path.normpath(path)


def scan_config_file(path: str) -> list:
    """Candidate models roots named by one ComfyUI model-paths file, best
    first: every ``download_model_base``, then the parent of every first
    ``checkpoints`` path. Blocks with ``is_default: true`` come first. Existence
    is NOT checked here. Never raises; an unreadable file yields ``[]``."""
    try:
        if os.path.getsize(path) > _MAX_CONFIG_BYTES:
            return []
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            text = handle.read()
    except (OSError, ValueError):
        return []
    yaml_dir = os.path.dirname(os.path.abspath(path))
    blocks = _parse_blocks(text)
    blocks.sort(key=lambda block: (block.get("is_default") or [""])[0]
                .strip().lower() != "true")
    downloads, parents = [], []
    for block in blocks:
        base_values = block.get("base_path") or []
        base_path = (_absolute(base_values[0], None, yaml_dir)
                     if base_values and base_values[0] else None)
        for value in block.get("download_model_base") or []:
            if value:
                downloads.append(_absolute(value, base_path, yaml_dir))
                break
        for value in block.get("checkpoints") or []:
            if value:
                folder = _absolute(value, base_path, yaml_dir)
                parents.append(os.path.dirname(folder))
                break
    return downloads + parents


def _default_comfy_base() -> str:
    """The ComfyUI folder holding ``custom_nodes/``, four levels above this
    file (``<comfy>/custom_nodes/<pack>/nodes/<this file>``)."""
    here = os.path.abspath(__file__)
    for _ in range(4):
        here = os.path.dirname(here)
    return here


def default_config_paths(getenv, platform: "str | None" = None,
                         comfy_base: "str | None" = None) -> list:
    """The ComfyUI config files to read, in precedence order.

    ``getenv`` is a ``name -> value or None`` callable, so the caller keeps
    ownership of the environment."""
    platform = sys.platform if platform is None else platform
    comfy_base = _default_comfy_base() if comfy_base is None else comfy_base
    paths = []
    if comfy_base:
        paths.append(os.path.join(comfy_base, "extra_model_paths.yaml"))
    if platform == "win32":
        appdata = (getenv("APPDATA") or "").strip()
        if appdata:
            paths.append(os.path.join(appdata, "ComfyUI",
                                      "extra_models_config.yaml"))
    elif platform == "darwin":
        paths.append(os.path.join(
            os.path.expanduser("~"), "Library", "Application Support",
            "ComfyUI", "extra_models_config.yaml"))
    else:
        config_home = ((getenv("XDG_CONFIG_HOME") or "").strip()
                       or os.path.join(os.path.expanduser("~"), ".config"))
        paths.append(os.path.join(config_home, "ComfyUI",
                                  "extra_models_config.yaml"))
    return paths


def config_file_root(getenv, *, platform: "str | None" = None,
                     comfy_base: "str | None" = None,
                     config_paths=None) -> "str | None":
    """Step 2 alone: the first EXISTING directory a ComfyUI config names, or
    None. ``config_paths`` overrides the file list (tests pass tmp files)."""
    if config_paths is None:
        config_paths = default_config_paths(getenv, platform, comfy_base)
    for config in config_paths:
        for candidate in scan_config_file(config):
            if os.path.isdir(candidate):
                return candidate
    return None


def user_models_root(getenv, *, platform: "str | None" = None,
                           comfy_base: "str | None" = None,
                           config_paths=None) -> "str | None":
    """Steps 1 and 2: an env pin as given, else :func:`config_file_root`."""
    for name in PIN_VARS:
        raw = (getenv(name) or "").strip()
        if raw:
            return os.path.expanduser(raw)
    return config_file_root(getenv, platform=platform, comfy_base=comfy_base,
                            config_paths=config_paths)
