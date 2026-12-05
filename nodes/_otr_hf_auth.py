"""HuggingFace token resolution -- cross-platform safe.

Used by the gated-model pre-flight checks and by the token forwarding of a
model download the user asked for.

Resolution order:
    1. ``HF_TOKEN`` in the environment that launched ComfyUI
    2. (run time only) the Hub's own login -- ``hf auth login`` -- see
       :func:`resolve_hf_token_runtime`
    3. None

NO REGISTRY READ. Until 2.3.64 this also read ``HF_TOKEN`` out of the Windows
user registry, and the pack's ``__init__`` exported what it found into the
whole ComfyUI process at every start, for gated models the pack no longer
ships. A credential is now read only from where the user put it for this
process, only when a download needs it, and it is handed to that one download.

Every token-presence check in the codebase goes through this helper.
"""

from __future__ import annotations

import os
import threading

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore

def resolve_hf_token() -> str | None:
    """Return ``HF_TOKEN`` from the process environment, else None.

    Pure stdlib, and what import time uses. The login file is read by
    :func:`resolve_hf_token_runtime`, on the execution path.
    """
    return otr_env.get("HF_TOKEN") or None


def resolve_hf_token_runtime() -> str | None:
    """Token resolution for the EXECUTION path -- env, then token FILES.

    ``resolve_hf_token`` above stays pure stdlib and is what import time uses:
    node registration must not import the Hub client or touch credential files.
    This one runs only when a gated download or generate is actually about to
    happen, so it may do the fuller job.

    WHY IT EXISTS. `hf auth login` -- the documented, recommended way to
    authenticate -- writes a plain text file containing the token and nothing
    else. OTR could not see it: the resolver did not read the login file, so
    the standard login was invisible and the README could not honestly
    recommend it (PBUG-20260829-10).

    AND THE FILE MOVES, which is the subtle half. `_otr_hf_env` relocates
    ``HF_HOME`` to the canonical models root, and the Hub derives its token
    path FROM ``HF_HOME``. So a login performed in an ordinary shell lands in
    the user's default cache while OTR-inside-ComfyUI looks somewhere else --
    same machine, same user, same token, two paths. Both are checked here, in
    that order, so a login works whether it was done before or after OTR moved
    the cache.

    Order, and each step is a superset of the last:
      1. ``resolve_hf_token()`` -- the process environment.
      2. ``huggingface_hub.get_token()`` -- honours ``HF_TOKEN_PATH``, the
         cached login, and the Hub's own alias/precedence rules.
      3. ``get_token()`` again, pointed at the DEFAULT login location
         (``$XDG_CACHE_HOME/huggingface`` or ``~/.cache/huggingface``), which
         step 2 stops seeing once ``HF_HOME`` is relocated. Skipped when the
         user pinned ``HF_TOKEN_PATH`` themselves: step 2 already read the
         file they named.

    THE PACK NEVER OPENS THE TOKEN FILE ITSELF (registry review, 2026-11-29).
    Until then step 3 was an ``open()`` of the login file in OTR's own code.
    The Hub owns that file's format (an OAuth login also keeps a refresh
    record beside it), so step 3 now asks the Hub to read it: the Hub's path
    constants are pointed at the default location for one call, under a lock,
    and put back in ``finally``. No environment variable is written, so
    nothing is exported for other packs or child processes to find.

    Never raises, and never logs the value. Absence is a valid answer: every
    ungated model must keep working with no token at all.
    """
    token = resolve_hf_token()
    if token:
        return token

    try:  # imported HERE, never at module scope -- import time stays pure
        from huggingface_hub import get_token  # type: ignore
    except Exception:  # noqa: BLE001 -- an absent hub must not break a public load
        return None

    token = _call_hub_get_token(get_token)
    if token:
        return token

    if otr_env.get("HF_TOKEN_PATH"):
        return None
    return _token_from_the_default_login(get_token)


# One OTR caller at a time may point the Hub at the default login location.
_DEFAULT_LOGIN_LOCK = threading.Lock()


def _clean_token(value: object) -> str | None:
    """Strip whitespace and a stray byte-order mark; empty becomes None.

    The Hub strips whitespace but not a BOM, which a Windows editor may stamp
    on the token file (2026-09-01 ship audit, encoding-os-03).
    """
    if not value:
        return None
    cleaned = str(value)
    # huggingface_hub 1.32 reads the token file in the Windows code page, so a
    # BOM arrives as the three characters below rather than as U+FEFF
    # (2026-12-04).
    if cleaned.startswith(_BOM_READ_AS_CP1252):
        cleaned = cleaned[len(_BOM_READ_AS_CP1252):]
    cleaned = cleaned.replace("\ufeff", "").strip()
    return cleaned or None


#: A UTF-8 byte-order mark decoded as cp1252.
_BOM_READ_AS_CP1252 = "\u00ef\u00bb\u00bf"


def _call_hub_get_token(get_token) -> str | None:
    """``get_token()``, with any failure read as "no token"."""
    try:
        return _clean_token(get_token())
    except Exception:  # noqa: BLE001 -- an old or broken hub must not break a public load
        return None


def _default_login_dir() -> str:
    """Where ``hf auth login`` writes when ``HF_HOME`` is not relocated.

    Mirrors the Hub's own default: ``$XDG_CACHE_HOME/huggingface``, else
    ``~/.cache/huggingface``.
    """
    cache_root = otr_env.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return os.path.join(cache_root, "huggingface")


def _same_path(left: str, right: str) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(
        os.path.abspath(right))


def _token_from_the_default_login(get_token) -> str | None:
    """Ask the Hub for the login stored at the DEFAULT location.

    The Hub reads ``constants.HF_TOKEN_PATH`` (and, for an OAuth login,
    ``constants.HF_STORED_TOKENS_PATH``) at call time, so pointing those two
    names at the default location for one call is enough. Both are restored
    in ``finally``, whatever ``get_token`` does.
    """
    try:
        from huggingface_hub import constants as hub_constants  # type: ignore
    except Exception:  # noqa: BLE001 -- a hub without constants has no fallback
        return None

    login_dir = _default_login_dir()
    default_token_path = os.path.join(login_dir, "token")
    default_stored_tokens_path = os.path.join(login_dir, "stored_tokens")

    with _DEFAULT_LOGIN_LOCK:
        current_token_path = getattr(hub_constants, "HF_TOKEN_PATH", None)
        if not isinstance(current_token_path, str):
            return None
        if _same_path(current_token_path, default_token_path):
            return None  # step 2 already read this exact file
        current_stored_tokens_path = getattr(
            hub_constants, "HF_STORED_TOKENS_PATH", None)
        try:
            hub_constants.HF_TOKEN_PATH = default_token_path
            hub_constants.HF_STORED_TOKENS_PATH = default_stored_tokens_path
            return _call_hub_get_token(get_token)
        finally:
            hub_constants.HF_TOKEN_PATH = current_token_path
            if current_stored_tokens_path is None:
                try:
                    del hub_constants.HF_STORED_TOKENS_PATH
                except AttributeError:
                    pass
            else:
                hub_constants.HF_STORED_TOKENS_PATH = current_stored_tokens_path


__all__ = ["resolve_hf_token", "resolve_hf_token_runtime"]
