"""Two-file API keys -- Google, OpenRouter, Comfy Cloud.

The README heading is the user copy. These tests prove the reader matches
that copy: environment wins, then ``<lane>.secret``, then a path named in
``<lane>_api_key.location``. Test mode skips the pack files unless a test
opts in, so a leftover secret on the box cannot satisfy a missing-key case.
"""
from __future__ import annotations

import pytest

from nodes._otr_google_api.client import GoogleAPIKeyMissingError, resolve_api_key
from nodes._otr_openrouter_backend import openrouter_enabled, refresh_catalog_cache
from nodes._otr_shared import api_key_files as keys
from nodes._otr_shared import cloud_media_backend as cmb


def _clear_google(monkeypatch):
    for name in ("OTR_GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _enable_files(monkeypatch, root):
    monkeypatch.setenv("OTR_ALLOW_KEY_FILES", "1")
    monkeypatch.setenv("OTR_API_KEY_PACK_ROOT", str(root))


def test_env_wins_over_secret_file(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "google.secret").write_text("file-key\n", encoding="utf-8")
    monkeypatch.setenv("OTR_GOOGLE_API_KEY", "env-key")
    assert resolve_api_key() == "env-key"


def test_secret_file_is_way_one(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "google.secret").write_text(
        "# comment\n  file-key-one  \n", encoding="utf-8"
    )
    assert resolve_api_key() == "file-key-one"


def test_location_file_is_way_two(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    _enable_files(monkeypatch, tmp_path)
    held = tmp_path / "elsewhere" / "my-google.txt"
    held.parent.mkdir()
    held.write_text("pointed-key\n", encoding="utf-8")
    (tmp_path / "google_api_key.location").write_text(
        "# pointer\n%s\n" % held, encoding="utf-8"
    )
    assert resolve_api_key() == "pointed-key"


def test_broken_pointer_fails_closed(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "google_api_key.location").write_text(
        str(tmp_path / "missing.txt") + "\n", encoding="utf-8"
    )
    with pytest.raises(GoogleAPIKeyMissingError, match="not a file") as raised:
        resolve_api_key()
    # The text reaches ComfyUI's /history (no login): the secret is named by
    # file name, never by the folder it sits in (2026-11-10, registry
    # information-disclosure on 2.3.51).
    assert "missing.txt" in str(raised.value)
    assert str(tmp_path) not in str(raised.value)


def test_key_file_errors_name_the_file_not_its_folder(monkeypatch, tmp_path):
    _enable_files(monkeypatch, tmp_path)
    for name in ("OPENROUTER_API_KEY", "OTR_OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    held = tmp_path / "private-folder" / "or-key.txt"
    held.parent.mkdir()
    held.write_text("\n", encoding="utf-8")
    (tmp_path / "openrouter_api_key.location").write_text("%s\n" % held, encoding="utf-8")
    with pytest.raises(keys.KeyFileError, match="is empty") as raised:
        keys.file_key("openrouter")
    assert "or-key.txt" in str(raised.value)
    assert "private-folder" not in str(raised.value)
    held.write_bytes("sk-or-key\r\n".encode("utf-16"))
    with pytest.raises(keys.KeyFileError, match="not UTF-8") as raised:
        keys.file_key("openrouter")
    assert "or-key.txt" in str(raised.value)
    assert "private-folder" not in str(raised.value)


def test_missing_key_names_both_files(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    _enable_files(monkeypatch, tmp_path)
    with pytest.raises(GoogleAPIKeyMissingError, match="google.secret"):
        resolve_api_key()
    with pytest.raises(GoogleAPIKeyMissingError, match="google_api_key.location"):
        resolve_api_key()


def test_test_mode_ignores_pack_files_unless_opted_in(monkeypatch, tmp_path):
    _clear_google(monkeypatch)
    monkeypatch.delenv("OTR_ALLOW_KEY_FILES", raising=False)
    monkeypatch.setenv("OTR_TEST_MODE", "1")
    monkeypatch.setenv("OTR_API_KEY_PACK_ROOT", str(tmp_path))
    (tmp_path / "google.secret").write_text("should-not-count\n", encoding="utf-8")
    with pytest.raises(GoogleAPIKeyMissingError):
        resolve_api_key()


def test_openrouter_broken_pointer_is_disabled(monkeypatch, tmp_path):
    from nodes import _otr_openrouter_backend as orb

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OTR_OPENROUTER_CACHE_DIR", str(tmp_path / "or-cache"))
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "openrouter_api_key.location").write_text(
        str(tmp_path / "missing.txt") + "\n", encoding="utf-8"
    )
    assert openrouter_enabled() is False

    def _boom(**_kw):
        raise AssertionError("broken pointer must not hit the network")

    monkeypatch.setattr(orb, "_fetch_models_json", _boom)
    catalog = refresh_catalog_cache()
    assert isinstance(catalog, dict)


def test_openrouter_file_recipe_still_works(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "openrouter.secret").write_text("or-key\n", encoding="utf-8")
    assert keys.resolve_lane_key("openrouter") == "or-key"


def test_comfy_has_no_key_file_lane(monkeypatch, tmp_path):
    """Rip 2026-09-19: a leftover comfy.secret is NOT a credential. The
    Comfy lane reads only the api_key_comfy_org hidden input."""
    assert "comfy" not in keys.LANES
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "comfy.secret").write_text("comfy-key\n", encoding="utf-8")
    with pytest.raises(cmb.CloudMediaError):
        cmb.resolve_auth(None)
    logged_in = cmb.resolve_auth("hidden-from-app")
    assert logged_in.kind == "api_key_hidden" and logged_in.value == "hidden-from-app"


def test_injected_key_lands_on_api_key_hidden_input_only():
    from nodes._otr_shared.cloud_media_backend import CloudAuth
    from nodes._otr_shared.cloud_media_invoke import _inject_hidden_inputs

    class _Sess:
        auth = CloudAuth("api_key_hidden", "queue-key")

    row = {"inputs": {"hidden": {
        "api_key_comfy_org": "APIKEY",
        "auth_token_comfy_org": "TOKEN",
    }}}
    out = _inject_hidden_inputs(row, {}, _Sess())
    assert out["api_key_comfy_org"] == "queue-key"
    assert "auth_token_comfy_org" not in out


def test_a_utf16_key_file_is_a_key_file_error(monkeypatch, tmp_path):
    """PowerShell 5.1's `>` writes UTF-16. That file is a broken key file --
    a KeyFileError every caller handles -- never a raw UnicodeDecodeError
    escaping into openrouter_enabled() and the dropdown builder."""
    for name in ("OPENROUTER_API_KEY", "OTR_OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "openrouter.secret").write_bytes("sk-or-key\r\n".encode("utf-16"))
    with pytest.raises(keys.KeyFileError, match="not UTF-8"):
        keys.file_key("openrouter")
    assert openrouter_enabled() is False


def test_a_utf8_bom_does_not_ride_along_into_the_key(monkeypatch, tmp_path):
    for name in ("OPENROUTER_API_KEY", "OTR_OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / "openrouter.secret").write_bytes(b"\xef\xbb\xbfsk-or-key\r\n")
    assert keys.file_key("openrouter") == "sk-or-key"


@pytest.mark.parametrize("lane", ["openrouter", "google"])
@pytest.mark.parametrize("pointer", [
    "\\\\attacker.invalid\\share\\key.txt",
    "//attacker.invalid/share/key.txt",
    "file://attacker.invalid/share/key.txt",
])
def test_a_network_pointer_is_refused_before_any_filesystem_call(
        monkeypatch, tmp_path, lane, pointer):
    """A UNC pointer must never be statted: on Windows that alone opens an SMB
    session and authenticates to the host the pointer names."""
    import os
    import pathlib

    for name in keys.LANES[lane]["env"]:
        monkeypatch.delenv(name, raising=False)
    _enable_files(monkeypatch, tmp_path)
    (tmp_path / keys.LANES[lane]["location"]).write_text(
        pointer + "\n", encoding="utf-8")

    touched = []

    def _remote(value):
        text = os.fspath(value).replace("\\", "/")
        return text.startswith("//") or "://" in text

    def _recording(original):
        def wrapper(self_or_path, *args, **kwargs):
            if isinstance(self_or_path, (str, os.PathLike)) and _remote(self_or_path):
                # Never delegate: the real call is the SMB session under test.
                touched.append((original.__name__, os.fspath(self_or_path)))
                raise AssertionError("filesystem call on a network path")
            return original(self_or_path, *args, **kwargs)
        return wrapper

    for name in ("is_file", "stat", "exists", "read_text", "open", "resolve"):
        monkeypatch.setattr(pathlib.Path, name,
                            _recording(getattr(pathlib.Path, name)))
    monkeypatch.setattr(os, "stat", _recording(os.stat))
    monkeypatch.setattr(os.path, "isfile", _recording(os.path.isfile))

    with pytest.raises(keys.KeyFileError, match="network or URL path") as raised:
        keys.file_key(lane)
    assert touched == []
    message = str(raised.value)
    assert "attacker.invalid" not in message
    assert "No request was sent" in message
    assert raised.value.__cause__ is None
