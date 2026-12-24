"""Edges of the path redaction that a second reader found by trying to break it.

Each case here was reproduced against the first version of the fix it tests
(Sonnet QA of e919d17a4..d53469267, 2026-11-27):

* an install folder with a space UNDER the home folder still leaked its
  layout, because the shorter home prefix was cut first;
* a home of ``/root`` was matched inside URLs and inside longer paths;
* a path inside JSON text lost the backslash that escapes its closing quote,
  so the text no longer parsed;
* members of an ``ExceptionGroup`` and a namedtuple in ``args`` were skipped;
* two new filesystem roots also matched bare HTTP routes.

Backslashes are built with ``chr(92)`` so no line here depends on how an
escape is read. CPU only. UTF-8 no BOM.
"""
from __future__ import annotations

import collections
import json
import sys
import types

import pytest

import nodes._otr_error_text as mod
from nodes._otr_error_text import redact_exception, redact_paths

SEP = chr(92)


def _win(*parts: str) -> str:
    return SEP.join(parts)


def _pairs(*folders: str) -> tuple:
    found = set()
    for folder in folders:
        bare = folder.replace(SEP, "/").rstrip("/").split("/")[-1]
        for spelling in mod._spellings(folder):
            found.add((spelling, bare))
    return tuple(sorted(found, key=lambda pair: len(pair[0]), reverse=True))


def test_an_install_with_a_space_under_the_home_folder_is_cut_whole(monkeypatch):
    home = _win("C:", "Users", "someone")
    install = _win(home, "AI Tools", "ComfyUI")
    monkeypatch.setattr(mod, "_HOME_PREFIXES", tuple(sorted(mod._spellings(home), key=len,
                                                            reverse=True)))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", _pairs(install, _win(install, "output")))
    shown = redact_paths("wrote " + _win(install, "output", "otr", "obs", "ep.mp4") + " ok")
    assert shown == "wrote ep.mp4 ok"
    assert redact_paths("docs " + _win(home, "Documents", "x.wav")) == "docs x.wav"


@pytest.mark.parametrize("text, expected", [
    ("fetch https://example.com/root/x failed", "fetch https://example.com/root/x failed"),
    ("see https://huggingface.co/root/model/resolve/main/a.bin",
     "see https://huggingface.co/root/model/resolve/main/a.bin"),
    ("read /var/root/x.txt", "read x.txt"),
    ("HF_HOME=/root/.cache/huggingface", "HF_HOME=huggingface"),
    ("opened file:///root/out/ep.mp4", "opened file://ep.mp4"),
    ("home is /root", "home is ~"),
    ("cd /root/ComfyUI/output", "cd output"),
])
def test_a_short_home_is_not_matched_inside_other_text(monkeypatch, text, expected):
    """A container or a pod runs as root: the home folder is ``/root``."""
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ("/root",))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == expected


def test_a_home_segment_inside_a_url_is_left_alone(monkeypatch):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ("/home/jab",))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    text = "GET https://huggingface.co/home/jab/x returned 404"
    assert redact_paths(text) == text
    assert redact_paths("saved /home/jab/out/ep.mp4") == "saved ep.mp4"


@pytest.mark.parametrize("inner_path, expected", [
    ("/home/someone/episodes/x.wav", "x.wav"),
    (_win("C:", "Users", "someone", "episodes", "a.wav"), "a.wav"),
    (_win("D:", "out", "folder") + SEP, "folder"),
])
def test_json_text_still_parses_after_redaction(monkeypatch, inner_path, expected):
    """A report shown on the canvas is JSON, sometimes JSON inside JSON. The
    backslash before a closing quote escapes the quote; it is not the path's."""
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    once = json.dumps({"path": inner_path, "n": 3})
    twice = json.dumps({"report": once, "ok": True})
    for text in (once, twice):
        shown = redact_paths(text)
        assert "someone" not in shown
        parsed = json.loads(shown)
        if "report" in parsed:
            parsed = json.loads(parsed["report"])
        assert parsed == {"path": expected, "n": 3}


def test_an_escaped_newline_after_a_path_is_kept(monkeypatch):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    text = "wrote /tmp/work/a.wav" + SEP + "nERR: next line"
    assert redact_paths(text) == "wrote a.wav" + SEP + "nERR: next line"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="ExceptionGroup is 3.11+")
def test_the_members_of_an_exception_group_are_redacted():
    group = ExceptionGroup("two failed", [  # noqa: F821 -- builtin on 3.11+
        ValueError("missing /home/someone/a.wav"),
        OSError("cannot read /home/someone/b.wav"),
    ])
    redact_exception(group)
    assert [str(member) for member in group.exceptions] == [
        "missing a.wav", "cannot read b.wav"]


def test_a_namedtuple_in_args_does_not_stop_the_redaction():
    Where = collections.namedtuple("Where", "path label")
    err = ValueError("failed at /home/someone/a.wav", Where("/home/someone/a.wav", "voice"))
    redact_exception(err)
    assert err.args[0] == "failed at a.wav"
    assert err.args[1] == Where("a.wav", "voice")


@pytest.mark.parametrize("text", [
    "GET /storage/v1/object/public/x failed",
    "route /storage/v1/object/public/x failed",
    "POST /shared/upload returned 201",
    "GET /Library/catalog returned 404",
    "POST /api/prompt returned 400",
])
def test_bare_routes_are_left_alone(monkeypatch, text):
    """``/storage``, ``/shared`` and ``/Library`` are filesystem tops AND
    route prefixes: after an HTTP verb, or before a versioned API segment,
    they are a route."""
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == text


@pytest.mark.parametrize("text, expected", [
    # The registry review (2026-11-29) asked for these tops. The system
    # /Library holds installs too, and cutting a font path to its file name
    # loses nothing a reader needs.
    ("font from /Library/Fonts/Arial.ttf", "font from Arial.ttf"),
    ("app at /Library/ComfyUI/models/x.safetensors", "app at x.safetensors"),
    ("model at /storage/models/x.safetensors", "model at x.safetensors"),
    ("cache /scratch/u123/hf/x.bin", "cache x.bin"),
    ("python /nix/store/abc-python/bin/python3", "python python3"),
    ("clip /shared/team/a.wav", "clip a.wav"),
])
def test_more_filesystem_tops_are_paths(monkeypatch, text, expected):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("open " + _win("D:", "My Studio", "Secret Folder", "x.mp4") + " failed",
     "open x.mp4 failed"),
    (_win("C:", "Program Files (x86)", "Thing App", "bin", "x.dll") + " missing",
     "x.dll missing"),
    ("share " + SEP + _win("", "nas", "My Media", "clips", "a.wav") + " gone",
     "share a.wav gone"),
    ("repr '" + (SEP * 2).join(["D:", "My Studio", "Secret Folder", "x.mp4"]) + "' end",
     "repr 'x.mp4' end"),
])
def test_a_windows_folder_with_a_space_is_cut_whole(monkeypatch, text, expected):
    """The path rule used to stop at the first space: ``D:\\My Studio\\...``
    kept "Studio\\Secret Folder\\x.mp4" outside the home and install folders."""
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    out = redact_paths(text)
    assert out == expected
    assert "Studio" not in out and "Secret" not in out and "Thing App" not in out


@pytest.mark.parametrize("text, expected", [
    ("copy " + _win("C:", "a", "x.wav") + " to " + _win("D:", "b", "y.wav") + " now",
     "copy x.wav to y.wav now"),
    ("failed on " + _win("C:", "temp", "a.wav") + " because " + _win("models", "tts")
     + " was empty",
     "failed on a.wav because " + _win("models", "tts") + " was empty"),
    ("see " + _win("C:", "x", "out.wav") + " and then retry", "see out.wav and then retry"),
    (_win("C:", "temp") + " is full and so is " + _win("D:", "b"), "temp is full and so is b"),
    ("C:/a/b.txt and/or something", "b.txt and/or something"),
])
def test_the_space_rule_never_eats_the_sentence(monkeypatch, text, expected):
    """A file name is never a folder with a space, a second drive starts its
    own path, and a forward slash in prose is not a folder separator."""
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ())
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == expected


def test_a_spaced_folder_under_the_home_is_cut_whole(monkeypatch):
    home = _win("C:", "Users", "someone")
    monkeypatch.setattr(mod, "_HOME_PREFIXES", tuple(sorted(mod._spellings(home), key=len,
                                                            reverse=True)))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    text = "open " + _win(home, "My Studio", "Secret Folder", "x.mp4") + " failed"
    assert redact_paths(text) == "open x.mp4 failed"


def test_captured_process_output_is_redacted_as_text_or_bytes():
    import subprocess
    err = subprocess.CalledProcessError(
        1, ["ffmpeg"], output=b"wrote /home/someone/out/a.wav \xff",
        stderr="read " + _win("C:", "Users", "someone", "x", "y.txt") + " failed")
    redact_exception(err)
    assert err.output == b"wrote a.wav \xff"      # undecodable bytes survive
    assert err.stdout == err.output
    assert err.stderr == "read y.txt failed"

    timeout = subprocess.TimeoutExpired(["blender"], 5, output="at /home/someone/b.blend")
    redact_exception(timeout)
    assert timeout.output == "at b.blend"


def test_a_pydantic_validation_error_renders_redacted():
    """pydantic v2 renders ``str()`` in Rust from its errors, not ``args``."""
    pydantic = pytest.importorskip("pydantic")
    secret = _win("C:", "Users", "someone", "secret", "a.wav")

    class Model(pydantic.BaseModel):
        value: int

        @pydantic.field_validator("value", mode="before")
        @classmethod
        def _check(cls, raw):
            raise ValueError(f"no file at {raw}")

    with pytest.raises(pydantic.ValidationError) as caught:
        Model(value=secret)
    err = caught.value
    original_type = type(err)
    assert "someone" in str(err)
    assert redact_exception(err) is err
    for shown in (str(err), repr(err), err.json(), repr(err.errors())):
        assert "someone" not in shown and "secret" not in shown
    assert "a.wav" in str(err)
    assert isinstance(err, original_type) and isinstance(err, ValueError)
    assert type(err).__name__ == original_type.__name__
    assert type(err).__module__ == original_type.__module__
    redact_exception(err)                      # a second pass stacks no subclass
    assert type(err).__mro__[1] is original_type


def test_the_install_folders_are_never_frozen(monkeypatch):
    """Not the partial answer of a call before ComfyUI is loaded, and not a
    stubbed ``folder_paths`` an earlier caller left behind."""
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", None)
    monkeypatch.setattr(mod, "_INSTALL_CACHE", ((), ()))
    monkeypatch.setitem(sys.modules, "folder_paths", None)
    before = {prefix for prefix, _bare in mod._install_prefixes()}
    assert "/opt/First Install/output" not in before

    comfy = types.ModuleType("folder_paths")
    comfy.get_output_directory = lambda: "/opt/First Install/output"
    monkeypatch.setitem(sys.modules, "folder_paths", comfy)
    first = {prefix for prefix, _bare in mod._install_prefixes()}
    assert "/opt/First Install/output" in first

    comfy.get_output_directory = lambda: "/opt/Second Install/output"
    second = {prefix for prefix, _bare in mod._install_prefixes()}
    assert "/opt/Second Install/output" in second
    assert "/opt/First Install/output" not in second


@pytest.mark.parametrize("shown, expected", [
    (["saved /home/someone/out/ep.mp4"], ["saved ep.mp4"]),
    (("one /home/someone/a.wav", "two"), ["one a.wav", "two"]),
    ("only /home/someone/b.wav", ["only b.wav"]),
])
def test_canvas_text_is_redacted_whatever_container_holds_it(shown, expected):
    """ComfyUI's contract is a list of strings; a node that hands back a bare
    string or a tuple is normalized to that list rather than skipped."""
    result = {"ui": {"text": shown}, "result": ("/home/someone/out/ep.mp4",)}
    out = mod._redact_ui_text(result)
    assert out["ui"]["text"] == expected
    assert out["result"] == ("/home/someone/out/ep.mp4",)
    if isinstance(shown, list):
        assert out["ui"]["text"] is shown          # redacted in place


@pytest.mark.parametrize("text, expected", [
    # Folder names the operating system fixes, with a space in them.
    ("open /Users/someone/Library/Application Support/ComfyUI/private/a.json now", "open a.json now"),
    ("open C:/Program Files (x86)/ComfyUI/private/a.json now", "open a.json now"),
    # A closed bracket pair inside a folder name.
    ("open " + _win("D:", "ComfyUI(1)", "private", "a.json") + " now", "open a.json now"),
    ("open " + _win("D:", "Comfy [old]", "private", "a.json") + " now", "open a.json now"),
    ("open /home/someone/ComfyUI(1)/private/a.json now", "open a.json now"),
    # An unclosed one is the sentence's, not the path's.
    ("open(" + _win("D:", "a", "b.wav") + ") (see " + _win("D:", "c", "d.wav") + ")",
     "open(b.wav) (see d.wav)"),
])
def test_a_folder_with_a_space_or_brackets_does_not_end_the_path(monkeypatch, text, expected):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ("/Users/someone",))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == expected


@pytest.mark.parametrize("path", [
    "/Volumes/My Drive/ComfyUI/private/a.json",
    "D:/My Secret/ComfyUI/a.json",
    _win("D:", "My Secret", "v1.0 beta", "a.json"),
    "/Users/someone/My Secret/ComfyUI/a.json",
])
def test_the_path_in_a_python_file_error_is_cut_whole(monkeypatch, path):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ("/Users/someone",))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(str(FileNotFoundError(2, "No such file", path))) == (
        "[Errno 2] No such file: 'a.json'")
    assert json.loads(redact_paths(json.dumps({"error": path}))) == {"error": "a.json"}


@pytest.mark.parametrize("text, expected", [
    # A quoted sentence is not one long path.
    ("'/home/someone/x.wav and/or y'", "'x.wav and/or y'"),
    ("'/home/someone/x to /home/other/y'", "'x to y'"),
    ("'" + _win("D:", "a", "b.wav") + " to " + _win("E:", "c", "d.wav") + "'", "'b.wav to d.wav'"),
    # The home folder itself still shows as a tilde, never the account name.
    ("'/Users/someone'", "'~'"),
])
def test_quotes_do_not_turn_a_sentence_into_a_path(monkeypatch, text, expected):
    monkeypatch.setattr(mod, "_HOME_PREFIXES", ("/Users/someone",))
    monkeypatch.setattr(mod, "_INSTALL_PREFIXES", ())
    assert redact_paths(text) == expected


@pytest.mark.parametrize("text", [
    "C:" + SEP + "(" * 20000, "C:" + SEP + "(a)" * 20000, "C:" + SEP + "a b " * 20000,
    "/home/" + "(a)" * 20000 + " x", "'/home/" + "a " * 20000, "'/home/" + "a.b" * 20000,
    "'/home/" + "a b/" * 20000,
], ids=["open", "pairs", "spaces", "posix-pairs", "quoted-spaces", "quoted-dots", "quoted-folders"])
def test_a_hostile_string_is_still_cut_quickly(text):
    import time
    started = time.monotonic()
    redact_paths(text)
    assert time.monotonic() - started < 30.0  # a runaway pattern takes minutes
