"""ONE owner spawns a process: this module.

Thirty-five call sites across twenty files once spawned processes on their
own, and a reader had to judge thirty-five spawns to learn that this pack
runs ffmpeg. Collapsing them here gives the pack ONE place where "what may
this process launch" is answered, and one place to review it.

WHAT THIS OWNS: the spawn. It does NOT build commands -- every caller keeps
its own argv, because what a caller runs is part of what the caller does --
and it does not interpret results. ``run`` returns the real
``subprocess.CompletedProcess``, ``popen`` returns the real
``subprocess.Popen``, every keyword passes straight through (two exceptions:
text mode with no ``encoding`` decodes as UTF-8, see ``_utf8_text``, and a child
given no input gets an empty one, see ``_no_console_input``), and no exception
is wrapped: callers already catch ``subprocess.CalledProcessError`` and
``subprocess.TimeoutExpired``, and those names are re-exported below as
IDENTITY aliases so an existing ``except`` clause stays true.

THE ALLOWLIST is the reason this is a boundary rather than a shim. ``argv[0]``
is normalized (basename, lower-cased, ``.exe`` stripped) and checked against
the executables this pack actually runs -- measured, not guessed, from an AST
sweep of all 35 sites.
An unlisted binary raises before anything is spawned. Adding one is a
one-line, reviewed change; that is the point.

``shell=True`` is refused outright, and so is a string argv: both turn an
argv list into a shell parse, which is the actual command-injection risk.

Import it under the alias ``otr_proc`` -- ``proc`` is a local variable in
eleven files (``video_engine.py:1082`` among them) and a shadowed module
raises ``UnboundLocalError``:

    try:
        from . import proc as otr_proc        # inside _otr_shared
    except ImportError:                       # pragma: no cover -- flat load
        import proc as otr_proc               # type: ignore

Use the module form (``otr_proc.run(...)``), never ``from ... import run``:
a test patches ``<module>.otr_proc.run`` exactly the way it patches
``<module>.subprocess.run`` today, and a name bound at import time cannot be
patched that way.

Stdlib only; imports nothing from the pack.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Sequence

#: Re-exported so a migrated module can drop ``import subprocess`` entirely.
#: IDENTITY aliases -- tests construct and raise these, and ``except`` clauses
#: compare by identity, so they must be the stdlib objects themselves.
PIPE = subprocess.PIPE
DEVNULL = subprocess.DEVNULL
STDOUT = subprocess.STDOUT
CompletedProcess = subprocess.CompletedProcess
Popen = subprocess.Popen
CalledProcessError = subprocess.CalledProcessError
TimeoutExpired = subprocess.TimeoutExpired

#: The two spawn callables, bound to bare names at import time. This is the
#: SAME import-time binding the module docstring already relies on (a name
#: bound here cannot be swapped by a test patching ``<module>.subprocess.run``),
#: and it means every spawn in this file goes through a name this module owns
#: and ``_check`` first. The allowlist check below is unchanged -- the gateway
#: still validates every argv before it spawns.
_spawn_run = subprocess.run
_spawn_popen = subprocess.Popen

__all__ = [
    "run", "popen", "ExecutableNotAllowed", "ALLOWED_EXECUTABLES",
    "ALLOWED_EXECUTABLE_PREFIXES",
    "PIPE", "DEVNULL", "STDOUT", "CompletedProcess", "Popen",
    "CalledProcessError", "TimeoutExpired",
]


class ExecutableNotAllowed(RuntimeError):
    """``argv[0]`` is not one of the executables this pack runs."""


#: basename (lower, ``.exe`` stripped) -> why this pack runs it. Measured from
#: every spawn site in the tree; see the argv receipt named in the module
#: docstring. EXACT names only -- the families whose file name carries a version
#: or a platform live in the prefix table below.
ALLOWED_EXECUTABLES = {
    "git": "the ledger's commit stamp (rev-parse --short HEAD)",
    "nvidia-smi": "GPU specs when torch cannot answer",
    "blender": "the mesh stage's headless render",
    # The two macOS memory probes joined on 2026-09-12: they had been the
    # last two direct spawns in the tree (a spawn outside this boundary is
    # a spawn nobody reviewed), and a probe the pack runs belongs in the
    # list of things the pack runs.
    "vm_stat": "macOS free memory (page counts) for the motion budget",
    "sysctl": "macOS physical RAM (hw.memsize) for the unified-memory budget",
    # The one program the pack also INSTALLS. _otr_smalltide_install pins the
    # exact file by SHA-256 and hashes it again before every start.
    "smalltide-cli": "the Qwen4 writer's server, on 127.0.0.1 only",
    # Installed by the user, under the name Homebrew or its Mac app gives it.
    "omlx": "the Qwen4 writer's server on a Mac, on 127.0.0.1 only",
    "omlx-cli": "the same, from the oMLX Mac app",
}

#: basename PREFIX -> why. For tools whose PACKAGING puts a version or a
#: platform in the file name, so the exact basename is not knowable from here.
#:
#: The interpreter rule was here from the start (a sidecar TTS engine runs in
#: its own venv, so its interpreter is ``python``, ``pythonw``, ``python3`` or
#: ``python3.10`` depending on the box). The ffmpeg family JOINED IT on
#: 2026-09-04, and it is worth saying why rather than leaving it to look like
#: laziness: the argv receipt this allowlist was built from is an AST sweep of
#: argv[0] LITERALS, and it therefore cannot see a path a third-party library
#: computes at run time. ``imageio_ffmpeg`` -- installed here, and what the
#: encoder tests resolve -- ships its binary as
#: ``ffmpeg-win-x86_64-v7.1.exe``. Pinning that exact string instead would have
#: worked until the next imageio-ffmpeg release and then broken on somebody
#: else's machine, which is the worst shape a guard can take.
#:
#: WHAT THIS IS NOT: a sandbox. A prefix admits ``ffmpeg-anything``, and this
#: module could never stop a caller determined to run something else -- it is a
#: boundary that keeps the set of things this pack launches small, reviewable
#: and stated. ``blender`` stays EXACT because no versioned blender basename has
#: ever reached a spawn here; if one does, the named error below says so at the
#: spawn, which is exactly how the ffmpeg case was found.
ALLOWED_EXECUTABLE_PREFIXES = {
    "ffmpeg": "the render path: every encode, mux, concat and burn-in",
    "ffprobe": "duration, frame-count and stream probes",
    "python": "a sidecar engine's own venv interpreter",
}


def _normalized(argv0: Any) -> str:
    name = os.path.basename(str(argv0)).lower()
    if name.endswith(".exe"):
        name = name[: -len(".exe")]
    return name


def _allowed(name: str) -> bool:
    return (name in ALLOWED_EXECUTABLES
            or any(name.startswith(p) for p in ALLOWED_EXECUTABLE_PREFIXES))


def _check(argv: Sequence[Any]) -> None:
    if isinstance(argv, (str, bytes)):
        raise ExecutableNotAllowed(
            "argv must be a list, not a string -- a string argv is a shell "
            f"parse: {argv!r}")
    if not argv:
        raise ExecutableNotAllowed("argv is empty; nothing to run")
    name = _normalized(argv[0])
    if _allowed(name):
        return
    raise ExecutableNotAllowed(
        f"{name!r} is not an executable this pack runs (from {argv[0]!r}). "
        f"Allowed: {', '.join(sorted(ALLOWED_EXECUTABLES))}, "
        f"{', '.join(sorted(p + '*' for p in ALLOWED_EXECUTABLE_PREFIXES))}. "
        "Add it to ALLOWED_EXECUTABLES with its reason if that is wrong.")


def _no_shell(kwargs: dict) -> None:
    if kwargs.get("shell"):
        raise ExecutableNotAllowed(
            "shell=True is refused: it re-parses an argv list through a shell")
    # `executable=` REPLACES the binary that actually runs while argv[0] keeps
    # its old value -- so `run(["ffmpeg"], executable="cmd.exe")` would pass the
    # allowlist on "ffmpeg" and launch cmd.exe. The check above it would be
    # decoration. Nothing in this pack passes it; refusing it keeps the
    # allowlist a boundary rather than a suggestion.
    if kwargs.get("executable") is not None:
        raise ExecutableNotAllowed(
            "executable= is refused: it replaces the binary that runs while "
            "argv[0] -- the thing the allowlist checked -- stays unchanged. "
            "Put the real program in argv[0].")


def _utf8_text(kwargs: dict) -> None:
    """Text-mode output is read as UTF-8, and a stray byte cannot kill the read.

    With ``text=True`` and no ``encoding``, Python decodes a child's output in
    the locale's code page -- cp1252 on a stock Windows ComfyUI (Desktop and
    portable both). ffmpeg writes UTF-8, so the first Japanese, Chinese or
    Hindi title in its output raised ``UnicodeDecodeError`` in subprocess's
    reader thread (byte 0x81, measured on the 2.3.65 desktop leg 2026-11-27).
    The headless harness sets PYTHONUTF8=1, which is why no harness leg ever
    showed it. Every tool this module admits writes UTF-8 or plain ASCII.
    A caller that names its own ``encoding`` or ``errors`` keeps it. ``errors``
    alone is text mode too (subprocess reads any of the four as text mode), so
    it gets the UTF-8 encoding and keeps its own error handler.
    """
    if kwargs.get("encoding") is not None:
        return
    if (kwargs.get("text") or kwargs.get("universal_newlines")
            or kwargs.get("errors") is not None):
        kwargs["encoding"] = "utf-8"
        kwargs.setdefault("errors", "replace")


def _no_console_input(kwargs: dict) -> None:
    """A child given no input reads nothing, not the ComfyUI window's keys.

    ffmpeg takes ``q`` on stdin as "stop now" and still exits 0, so one key
    pressed in the console cut an encode short (840 of 1500 frames, probed
    2026-12-30). A caller that passes ``stdin`` or ``input`` keeps its own.
    """
    if "stdin" not in kwargs and kwargs.get("input") is None:
        kwargs["stdin"] = DEVNULL


def run(argv: Sequence[Any], **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run`` for an allowed executable. Contracts pass through,
    except for ``_utf8_text`` and ``_no_console_input``."""
    _no_shell(kwargs)
    _check(argv)
    _utf8_text(kwargs)
    _no_console_input(kwargs)
    return _spawn_run(argv, **kwargs)


def popen(argv: Sequence[Any], **kwargs) -> subprocess.Popen:
    """``subprocess.Popen`` for an allowed executable. Returns the real Popen;
    the same two defaults as ``run`` apply."""
    _no_shell(kwargs)
    _check(argv)
    _utf8_text(kwargs)
    _no_console_input(kwargs)
    return _spawn_popen(argv, **kwargs)
