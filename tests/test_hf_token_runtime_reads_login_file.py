"""`hf auth login` must actually work with OTR.

PBUG-20260829-10. `resolve_hf_token()` read the process environment and HKCU
and nothing else, so the documented, recommended way to authenticate -- a
cached `hf auth login`, which writes a plain file containing the token -- was
invisible. The README could not honestly recommend it.

The subtle half: OTR relocates HF_HOME to the canonical models root, and the
Hub derives its token path FROM HF_HOME. A login done in an ordinary shell
lands in the user's default cache while OTR-inside-ComfyUI looks elsewhere --
same machine, same user, same token, two paths. Both are checked.
"""
from __future__ import annotations

import os

from nodes import _otr_hf_auth as auth


def _blind_the_env(monkeypatch):
    """Remove every non-file source so only the file paths can answer."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(auth, "resolve_hf_token", lambda: None)


def test_runtime_resolver_finds_a_cached_login(monkeypatch):
    _blind_the_env(monkeypatch)
    monkeypatch.setitem(
        __import__("sys").modules, "huggingface_hub",
        type("M", (), {"get_token": staticmethod(lambda: "hf_from_cached_login")}))
    assert auth.resolve_hf_token_runtime() == "hf_from_cached_login"


def _real_hub_with_a_relocated_home(monkeypatch, tmp_path):
    """The real huggingface_hub, its token path relocated the way OTR's
    HF_HOME move relocates it, and a tmp user home. Returns (constants, home).
    """
    import huggingface_hub
    from huggingface_hub import constants

    _blind_the_env(monkeypatch)
    for name in ("HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_RESOURCE",
                 "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", huggingface_hub)
    relocated = tmp_path / "models_root" / "hf_home"
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(relocated / "token"))
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH",
                        str(relocated / "stored_tokens"))
    home = tmp_path / "home"
    (home / ".cache" / "huggingface").mkdir(parents=True)
    monkeypatch.setattr(os.path, "expanduser",
                        lambda p: str(home) if p == "~" else p)
    return constants, home


def test_runtime_resolver_falls_back_to_the_default_token_file(monkeypatch, tmp_path):
    """The path the Hub STOPS seeing once OTR relocates HF_HOME."""
    constants, home = _real_hub_with_a_relocated_home(monkeypatch, tmp_path)
    # A real token file is the raw token and nothing else -- no quotes, no key=.
    (home / ".cache" / "huggingface" / "token").write_text(
        "hf_from_default_file\n", encoding="utf-8")
    relocated_token_path = constants.HF_TOKEN_PATH
    relocated_stored_path = constants.HF_STORED_TOKENS_PATH
    before = dict(os.environ)

    assert auth.resolve_hf_token_runtime() == "hf_from_default_file"

    # The Hub's paths are put back, and nothing was exported.
    assert constants.HF_TOKEN_PATH == relocated_token_path
    assert constants.HF_STORED_TOKENS_PATH == relocated_stored_path
    assert dict(os.environ) == before


def test_the_default_login_honours_xdg_cache_home(monkeypatch, tmp_path):
    _real_hub_with_a_relocated_home(monkeypatch, tmp_path)
    xdg = tmp_path / "xdg"
    (xdg / "huggingface").mkdir(parents=True)
    (xdg / "huggingface" / "token").write_text("hf_from_xdg\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert auth.resolve_hf_token_runtime() == "hf_from_xdg"


def test_a_bom_on_the_default_token_file_is_not_part_of_the_token(monkeypatch, tmp_path):
    _, home = _real_hub_with_a_relocated_home(monkeypatch, tmp_path)
    (home / ".cache" / "huggingface" / "token").write_bytes(
        b"\xef\xbb\xbfhf_after_a_bom\r\n")
    assert auth.resolve_hf_token_runtime() == "hf_after_a_bom"


def test_a_pinned_token_path_is_the_only_file_read(monkeypatch, tmp_path):
    """HF_TOKEN_PATH is the user naming their login file; the Hub read it in
    step 2, and the default location is not consulted behind their back."""
    _, home = _real_hub_with_a_relocated_home(monkeypatch, tmp_path)
    (home / ".cache" / "huggingface" / "token").write_text(
        "hf_from_default_file\n", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "pinned" / "token"))
    assert auth.resolve_hf_token_runtime() is None


def test_the_hub_paths_are_restored_when_the_hub_raises(monkeypatch, tmp_path):
    import huggingface_hub

    constants, home = _real_hub_with_a_relocated_home(monkeypatch, tmp_path)
    relocated_token_path = constants.HF_TOKEN_PATH
    relocated_stored_path = constants.HF_STORED_TOKENS_PATH
    seen = []

    def get_token():
        seen.append(constants.HF_TOKEN_PATH)
        if len(seen) > 1:
            raise RuntimeError("hub exploded on the second read")
        return None

    monkeypatch.setattr(huggingface_hub, "get_token", get_token)
    assert auth.resolve_hf_token_runtime() is None
    assert seen == [relocated_token_path,
                    str(home / ".cache" / "huggingface" / "token")]
    assert constants.HF_TOKEN_PATH == relocated_token_path
    assert constants.HF_STORED_TOKENS_PATH == relocated_stored_path


def test_the_pack_never_opens_the_token_file_itself():
    """The Hub owns the login file's format; the pack asks the Hub."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(auth))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called.add(func.id if isinstance(func, ast.Name)
                       else getattr(func, "attr", ""))
    assert not called & {"open", "read_text", "read_bytes"}, called


def test_env_still_wins_over_any_file(monkeypatch):
    monkeypatch.setattr(auth, "resolve_hf_token", lambda: "hf_from_env")
    monkeypatch.setitem(
        __import__("sys").modules, "huggingface_hub",
        type("M", (), {"get_token": staticmethod(lambda: "hf_from_file")}))
    assert auth.resolve_hf_token_runtime() == "hf_from_env"


def test_no_token_anywhere_is_a_valid_answer(monkeypatch, tmp_path):
    """Every ungated model must keep working with no credential at all."""
    _blind_the_env(monkeypatch)
    monkeypatch.setitem(
        __import__("sys").modules, "huggingface_hub",
        type("M", (), {"get_token": staticmethod(lambda: None)}))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda p: str(tmp_path / "empty") if p == "~" else p)
    assert auth.resolve_hf_token_runtime() is None


def test_a_broken_hub_does_not_break_a_public_load(monkeypatch, tmp_path):
    _blind_the_env(monkeypatch)
    def boom():
        raise RuntimeError("hub exploded")
    monkeypatch.setitem(
        __import__("sys").modules, "huggingface_hub",
        type("M", (), {"get_token": staticmethod(boom)}))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda p: str(tmp_path / "empty") if p == "~" else p)
    assert auth.resolve_hf_token_runtime() is None


def test_import_time_resolver_stays_pure_stdlib():
    """Node registration must not import the Hub client."""
    import inspect
    src = inspect.getsource(auth.resolve_hf_token)
    assert "huggingface_hub" not in src, (
        "the import-time resolver reaches for the Hub client; registration "
        "must stay pure stdlib")
