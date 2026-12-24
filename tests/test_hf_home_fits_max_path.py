# -*- coding: utf-8 -*-
r"""HF_HOME must never be pinned somewhere the weights cannot be written.

THE BUG THIS LOCKS DOWN, measured across two machines 2026-09-23.

Windows' usable MAX_PATH budget is 259, and the longest Hugging Face cache tail
this pack asks for is 162::

    hub\models--Comfy-Org--Lumina_Image_2.0_Repackaged\snapshots\<40-char sha>
        \split_files\diffusion_models\lumina_2_model_bf16.safetensors

So the root may occupy at most 96 characters (259 - 162 - 1). On a stock
ComfyUI Desktop install ``<install>/models/huggingface`` is ``89 + len(username)``
characters -- 7 characters fit and 8 fail when ``huggingface_hub`` materialises
the 261-character pointer without the ``\\?\`` prefix.

``prestartup_script.py`` and ``otr_hf_home_pin.py`` are now retired (no
boot-time ``HF_HOME`` mutation, no ``winreg`` calls). ``nodes/_otr_hf_env.py``
is the single owner of lazy ``HF_HOME`` selection and enforces the same 259 /
162 budget, falling back from a too-long configured models root to the short
user cache (``~/.cache/huggingface``), or leaving ``HF_HOME`` unset when
nothing fits.
"""
import importlib.util
import os
import pathlib
import re
import sys

import pytest

from nodes import _otr_hf_env as hf_env

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent

#: Windows MAX_PATH is 260 counting the terminating NUL, so 259 is usable.
_BUDGET = 259
#: A hub pointer path is ``hub\models--<org>--<repo>\snapshots\<sha>\<file>``.
_SHA_LEN = 40
#: A short configured-models-root HF cache, as a test value. Any short root
#: will do; the pack names no particular folder (registry review, Finding 6).
_SHORT_ROOT = r"D:\models\huggingface"
_PIN_VARS = ("OTR_COMFYUI_MODELS_ROOT", "COMFYUI_MODELS_ROOT")


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _visual_assets():
    return _load("_otr_visual_assets_maxpath", "nodes/_otr_visual_assets.py")


def _tail_for(repo_id, filename):
    """The characters the HF cache adds after the root, for one spec."""
    org, name = repo_id.split("/", 1)
    return len("hub\\models--%s--%s\\snapshots\\%s\\%s"
               % (org, name, "0" * _SHA_LEN, filename.replace("/", "\\")))


def _source_int(relative, name):
    text = (_ROOT / relative).read_text(encoding="utf-8")
    match = re.search(r"^%s\s*=\s*(\d+)\s*$" % re.escape(name), text, re.M)
    assert match, "%s is not a plain int literal in %s" % (name, relative)
    return int(match.group(1))


def _room():
    return (_source_int("nodes/_otr_hf_env.py", "_HF_WINDOWS_PATH_BUDGET")
            - _source_int("nodes/_otr_hf_env.py", "_HF_LONGEST_TAIL") - 1)


def _desktop_root(username):
    return (r"C:\Users\%s\AppData\Local\Comfy-Desktop\ComfyUI-Installs"
            r"\ComfyUI\ComfyUI\models\huggingface" % username)


def test_prestartup_and_pin_helper_are_retired():
    assert not (_ROOT / "prestartup_script.py").exists()
    assert not (_ROOT / "otr_hf_home_pin.py").exists()


def test_the_declared_longest_tail_still_covers_every_real_spec():
    """The constant in nodes/_otr_hf_env.py must cover the actual catalogue."""
    sources = _visual_assets()._SOURCES
    measured = [(_tail_for(repo, filename), repo, filename)
                for _category, repo, filename in sources]
    assert measured, "_SOURCES is empty; this test would prove nothing"
    worst, repo, filename = max(measured)
    declared = _source_int("nodes/_otr_hf_env.py", "_HF_LONGEST_TAIL")
    assert declared >= worst, (
        "nodes/_otr_hf_env.py declares _HF_LONGEST_TAIL = %d but the longest "
        "real tail is %d, from %s/%s. Raise the constant to %d (root budget %d)."
        % (declared, worst, repo, filename, worst, _BUDGET - worst - 1))


def test_the_budget_constant_is_259_in_both_places_that_use_it():
    """259, not 260. MAX_PATH counts the terminating NUL."""
    assert _source_int("nodes/_otr_hf_env.py", "_HF_WINDOWS_PATH_BUDGET") == _BUDGET
    assert _visual_assets()._WINDOWS_PATH_BUDGET == _BUDGET


def test_a_comfy_desktop_install_is_what_made_this_bite():
    """Seven characters passed and eight failed on a stock Desktop install."""
    room = _room()
    assert len(_desktop_root("a" * 7)) <= room, (
        "a 7-character username should fit: root=%d, room=%d"
        % (len(_desktop_root("a" * 7)), room))
    assert len(_desktop_root("a" * 8)) > room, (
        "an 8-character username should NOT fit: root=%d, room=%d"
        % (len(_desktop_root("a" * 8)), room))


def test_the_short_roots_all_fit_so_the_fallback_is_worth_taking():
    """A fallback root is only a fix if it fits in the same room."""
    room = _room()
    for root in (r"C:\Users\christopher\.cache\huggingface",
                 _SHORT_ROOT,
                 r"C:\ComfyUI_windows_portable\ComfyUI\models\huggingface"):
        assert len(root) <= room, "%s is %d chars, room is %d" % (
            root, len(root), room)


class TestTheErrorNowNamesItsCause:
    """``_hf_fetch`` reported only the exception TYPE, which hid this bug."""

    def test_it_reports_the_real_length_not_the_escaped_one(self):
        scrub = _visual_assets()._scrub_transfer_error
        path = (r"C:\Users\christopher\AppData\Local\Comfy-Desktop"
                r"\ComfyUI-Installs\ComfyUI\ComfyUI\models\huggingface\hub"
                r"\models--Comfy-Org--Lumina_Image_2.0_Repackaged\snapshots"
                "\\" + "0" * _SHA_LEN +
                r"\split_files\diffusion_models\lumina_2_model_bf16.safetensors")
        out = scrub(FileNotFoundError(
            2, "The system cannot find the path specified", path))
        assert "%d chars" % len(path) in out, out
        assert "OVER the %d-char" % _BUDGET in out, out

    def test_a_path_within_budget_does_not_cry_wolf(self):
        scrub = _visual_assets()._scrub_transfer_error
        out = scrub(FileNotFoundError(
            2, "no such file", _SHORT_ROOT + r"\hub\f.safetensors"))
        assert "OVER the" not in out, out

    LEAK_CASES = (
        ("no scheme, bare host and query",
         "cdn-lfs.hf.co/repos/ab/m.safetensors?X-Amz-Signature=%s failed"),
        ("an Authorization header echoed into the message",
         "request failed: Authorization: Bearer %s"),
        ("a percent-encoded url",
         "GET https%%3A%%2F%%2Fcdn-lfs.hf.co%%2Ff%%3FX-Amz-Signature%%3D%s"),
        ("a url split across a newline",
         "https://cdn-lfs.hf.co/file?\nX-Amz-Signature=%s"),
        ("a token in no url at all",
         "hf_token=%s was rejected"),
        ("a plain scheme url, which the first version did catch",
         "GET https://cdn-lfs.hf.co/f?X-Amz-Signature=%s"),
    )

    @pytest.mark.parametrize("label,template", LEAK_CASES,
                             ids=[c[0] for c in LEAK_CASES])
    def test_a_credential_never_survives(self, label, template):
        secret = "TEST_SECRET_DO_NOT_LEAK"
        out = _visual_assets()._scrub_transfer_error(OSError(template % secret))
        assert secret not in out, "%s leaked: %r" % (label, out)
        assert "redacted" in out, (
            "%s: the redaction must be VISIBLE: %r" % (label, out))

    def test_an_exception_that_cannot_be_stringified_still_returns(self):
        scrub = _visual_assets()._scrub_transfer_error

        class Hostile(Exception):
            def __str__(self):
                raise RuntimeError("no str for you")

        assert scrub(Hostile()) == "Hostile"

    def test_a_formatter_that_raises_degrades_to_the_type_name(self):
        scrub = _visual_assets()._scrub_transfer_error

        class Unprintable(Exception):
            def __str__(self):
                raise RuntimeError("cannot render")

        assert scrub(Unprintable()) == "Unprintable"


@pytest.mark.parametrize("header", [
    "Authorization: Bearer Q7m9Z2x4",
    "authorization: basic dXNlcjpwYXNz",
    "Proxy-Authorization: Token abc123XYZ",
    "Authorization:Q7m9Z2x4",
    'Authorization: "Bearer Q7m9Z2x4"',
    'Authorization: Digest username="a", response="Q7m9Z2x4"',
    "Authorization: Bearer abc, Q7m9Z2x4",
    "Authorization = Bearer Q7m9Z2x4",
])
def test_an_opaque_authorization_value_is_redacted(header):
    opaque = "Q7m9Z2x4" if "Q7m9Z2x4" in header else header.split()[-1].split(":")[-1]
    out = _visual_assets()._redact_credentials("pip said: %s (403)" % header)
    assert opaque not in out and "redacted" in out, out


def test_the_header_redaction_stops_at_the_end_of_its_line():
    out = _visual_assets()._redact_credentials(
        "Authorization: Bearer Q7m9Z2x4\nERROR: No matching distribution")
    assert "Q7m9Z2x4" not in out and "No matching distribution" in out


@pytest.fixture
def isolated_hf_env(monkeypatch, tmp_path):
    prev = dict(hf_env._CACHE)
    hf_env._CACHE.update({"hf_home": None, "resolved": False})
    for key in _PIN_VARS + ("HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(hf_env._MC, "_default_comfy_base",
                        lambda: str(tmp_path / "comfy-base"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    try:
        yield tmp_path
    finally:
        hf_env._CACHE.clear()
        hf_env._CACHE.update(prev)


@pytest.fixture
def short_dir():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="otr") as folder:
        assert len(os.path.join(folder, "huggingface")) <= _room(), folder
        yield pathlib.Path(folder)


def test_default_hf_home_uses_env_pinned_models_root(monkeypatch, isolated_hf_env, short_dir):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("OTR_COMFYUI_MODELS_ROOT", str(short_dir))
    assert hf_env.ensure_hf_home() == str(short_dir / "huggingface")


def test_default_hf_home_uses_comfyui_desktop_config(monkeypatch, isolated_hf_env, short_dir):
    monkeypatch.setattr(sys, "platform", "win32")
    config = isolated_hf_env / "appdata" / "ComfyUI" / "extra_models_config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "comfyui_desktop:\n"
        "  is_default: true\n"
        "  download_model_base: '%s'\n"
        "  checkpoints: %s/checkpoints/\n"
        % (short_dir.as_posix(), (isolated_hf_env / "elsewhere").as_posix()),
        encoding="utf-8")
    assert hf_env.ensure_hf_home() == str(short_dir / "huggingface")


def test_too_long_configured_root_falls_back_to_user_cache(monkeypatch, isolated_hf_env):
    monkeypatch.setattr(sys, "platform", "win32")
    long_root = isolated_hf_env / ("x" * 100)
    long_root.mkdir(parents=True)
    assert len(str(long_root / "huggingface")) > _room()
    user = r"C:\Users\chris\.cache\huggingface"
    monkeypatch.setenv("OTR_COMFYUI_MODELS_ROOT", str(long_root))
    monkeypatch.setattr(hf_env, "_user_hf_cache", lambda: user)
    assert hf_env.ensure_hf_home() == user


def test_missing_configured_root_uses_user_cache(monkeypatch, isolated_hf_env):
    monkeypatch.setattr(sys, "platform", "win32")
    config = isolated_hf_env / "appdata" / "ComfyUI" / "extra_models_config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("d:\n  download_model_base: %s\n"
                      % (isolated_hf_env / "gone").as_posix(), encoding="utf-8")
    user = r"C:\Users\chris\.cache\huggingface"
    monkeypatch.setattr(hf_env, "_user_hf_cache", lambda: user)
    assert hf_env.ensure_hf_home() == user


@pytest.mark.parametrize("platform", ["win32", "darwin", "linux"])
@pytest.mark.parametrize("named_by", ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", None])
def test_a_cache_an_earlier_version_filled_stays_in_use(
    monkeypatch, isolated_hf_env, short_dir, platform, named_by,
):
    """Before 2.3.74 weights went under HF_HUB_CACHE's value or
    <comfy>/models/huggingface. An update must find them, not fetch them again."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(hf_env, "_user_hf_cache", lambda: "/user/cache")
    monkeypatch.setattr(hf_env._MC, "_default_comfy_base", lambda: str(short_dir))
    home = short_dir / ("c" if named_by else "models/huggingface")
    if named_by:
        monkeypatch.setenv(named_by, str(home))

    (home / "hub").mkdir(parents=True)
    assert hf_env._default_hf_home() == "/user/cache", "an empty cache is not a reason"

    (home / "hub" / "models--org--name").mkdir()
    assert hf_env.ensure_hf_home() == str(home)


def _cache_model(root, repo, weights="model.safetensors"):
    snapshot = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    if weights:
        (snapshot / weights).write_bytes(b"w")


@pytest.mark.parametrize("earlier, fresh, kept", [
    # 2.3.74 filled the user cache; an unrelated model sits in ComfyUI's folder
    (["org/other"], ["Qwen/Qwen3.5-4B"], "fresh"),
    (["suno/bark", "facebook/musicgen-small", "hexgrad/Kokoro-82M"],
     ["hexgrad/Kokoro-82M", "Qwen/Qwen3.5-4B"], "earlier"),
    (["suno/bark"], ["suno/bark"], "earlier"),
    (["org/other"], [], "earlier"),
])
def test_the_cache_holding_more_of_this_packs_models_is_kept(
    monkeypatch, isolated_hf_env, short_dir, earlier, fresh, kept,
):
    monkeypatch.setattr(sys, "platform", "linux")
    user = short_dir / "user"
    monkeypatch.setattr(hf_env, "_user_hf_cache", lambda: str(user))
    monkeypatch.setattr(hf_env._MC, "_default_comfy_base", lambda: str(short_dir))
    adjacent = short_dir / "models" / "huggingface"
    for repo in earlier:
        _cache_model(adjacent, repo)
    for repo in fresh:
        _cache_model(user, repo)
    assert hf_env.ensure_hf_home() == str({"earlier": adjacent, "fresh": user}[kept])


def test_a_model_without_its_weights_does_not_count(short_dir):
    _cache_model(short_dir, "suno/bark", weights=None)
    assert hf_env._pack_models_in(str(short_dir)) == 0


def test_a_folder_that_cannot_be_read_counts_nothing(monkeypatch, short_dir):
    def denied(*_a, **_k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pathlib.Path, "glob", denied)
    assert hf_env._pack_models_in(str(short_dir)) == 0


def test_the_counted_audio_models_are_the_ones_the_engines_load():
    import inspect

    from nodes import _otr_bark_lib
    from nodes._otr_audio_engines import eng_musicgen

    bark = inspect.signature(_otr_bark_lib._load_bark).parameters["model_id"].default
    assert hf_env._HUB_ONLY_REPOS == (bark, eng_musicgen._MUSICGEN_MODEL_ID)


def test_off_windows_long_user_cache_is_allowed(monkeypatch, isolated_hf_env):
    monkeypatch.setattr(sys, "platform", "linux")
    long_cache = "/home/" + ("u" * 90) + "/.cache/huggingface"
    monkeypatch.setattr(hf_env, "_user_hf_cache", lambda: long_cache)
    assert hf_env.ensure_hf_home() == long_cache


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
