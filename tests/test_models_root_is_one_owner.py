# -*- coding: utf-8 -*-
r"""``_models_root()`` has ONE owner, and moving it changed nothing.

WHY THIS FILE EXISTS. The models root -- the answer to "where are the weights"
that audio engines, video engines, the provisioner, the lane weight fetcher and
the asset index all need -- used to live inside one optional writer backend. That
made a pack-wide question depend on a component that is being retired, so the
backend could not be removed without taking the shared answer with it.

It now lives in ``nodes/_otr_models_root.py``. These tests pin the two things
that make that move safe rather than merely tidy: the PRECEDENCE is unchanged
under every branch, and the file sits at the DEPTH its ``__file__`` arithmetic
assumes.

THE DEPTH IS THE SUBTLE ONE. Step 4 walks four ``dirname()`` calls up from
``__file__`` to find ComfyUI's ``models/`` beside ``custom_nodes/``. Move the
module one directory in or out and that walk silently returns a different
directory -- no error, no failed import, just a wrong root, which on a fresh
Linux pod is how 3.7 GB of weights once landed in a directory literally named
``C:\ComfyUI-Models`` inside the repo.
"""
import os
import pathlib
import sys

import pytest

from nodes import _otr_models_root as mr

_ENV = ("OTR_COMFYUI_MODELS_ROOT", "COMFYUI_MODELS_ROOT")


def _isolate_config(monkeypatch, tmp_path):
    """Point every ComfyUI config file the scanner reads at an empty tmp tree,
    so this box's real Desktop config cannot answer for a test."""
    monkeypatch.setattr(mr._MC, "_default_comfy_base",
                        lambda: str(tmp_path / "comfy-base"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return tmp_path


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    _isolate_config(monkeypatch, tmp_path / "_config")
    return monkeypatch


class TestThePrecedenceSurvivedTheMove:
    """Each step in order, because the order is the whole contract."""

    def test_1_the_first_env_var_wins_outright(self, clean_env, tmp_path):
        clean_env.setenv("OTR_COMFYUI_MODELS_ROOT", str(tmp_path / "pinned"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "pinned"))

    def test_1b_the_second_env_var_is_the_fallback(self, clean_env, tmp_path):
        clean_env.setenv("COMFYUI_MODELS_ROOT", str(tmp_path / "second"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "second"))

    def test_1c_the_first_env_var_beats_the_second(self, clean_env, tmp_path):
        clean_env.setenv("OTR_COMFYUI_MODELS_ROOT", str(tmp_path / "first"))
        clean_env.setenv("COMFYUI_MODELS_ROOT", str(tmp_path / "second"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "first"))

    def test_1d_an_env_pin_is_user_expanded(self, clean_env):
        clean_env.setenv("OTR_COMFYUI_MODELS_ROOT", "~/otr-weights")
        got = mr._models_root()
        assert "~" not in str(got), got

    def test_2_an_env_pin_beats_a_configured_tree(self, clean_env, tmp_path):
        """The reference machine HAS a configured tree; a pin must still win.

        This is the step that makes a pod run reproducible: every pod pins the
        env var, and if a config file could win on a box that happens to have
        one, the pin would be advisory rather than authoritative.
        """
        configured = tmp_path / "configured"
        configured.mkdir()
        _desktop_config(tmp_path / "_config",
                        "comfyui_desktop:\n  download_model_base: %s\n"
                        % configured.as_posix())
        clean_env.setenv("OTR_COMFYUI_MODELS_ROOT", str(tmp_path / "pinned"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "pinned"))

    def test_6_on_windows_too_nothing_resolvable_REFUSES(self, clean_env):
        """No developer folder is left to fall back to on any OS (registry
        review, Finding 6): with nothing configured and no ComfyUI, it raises
        rather than inventing a folder."""
        clean_env.setattr(os, "name", "nt")
        clean_env.setattr(pathlib.Path, "is_dir", lambda self: False)
        clean_env.setattr(os.path, "isdir", lambda p: False)
        clean_env.setitem(sys.modules, "folder_paths", None)
        with pytest.raises(mr.ModelsRootUnresolved):
            mr._models_root()

    def test_5_off_windows_with_nothing_resolvable_it_REFUSES(self, clean_env):
        r"""It must raise rather than return a relative garbage path.

        ``C:\ComfyUI-Models`` is not an absolute path on POSIX -- it is a legal
        relative FILENAME, colon and backslashes included -- so returning it
        creates a directory of that name wherever the process happens to be
        standing. That is exactly what happened on a Linux pod.
        """
        clean_env.setattr(os, "name", "posix")
        clean_env.setattr(pathlib.Path, "is_dir", lambda self: False)
        clean_env.setattr(os.path, "isdir", lambda p: False)
        clean_env.setitem(sys.modules, "folder_paths", None)
        with pytest.raises(mr.ModelsRootUnresolved) as exc:
            mr._models_root()
        assert "OTR_COMFYUI_MODELS_ROOT" in str(exc.value)


def _live_comfy(checkpoints_dir):
    """A folder_paths that answers like a running ComfyUI whose config lists
    ``checkpoints_dir`` first."""
    import types
    fake = types.ModuleType("folder_paths")
    fake.get_folder_paths = lambda name: [str(checkpoints_dir)]
    fake.models_dir = r"C:\somewhere\ComfyUI\models"
    return fake


class TestAConfiguredTreeBeatsAFolderThatMerelyExists:
    r"""The 4060 measured it on 2026-09-25: a leftover, EMPTY
    ``C:\ComfyUI-Models`` won on bare existence and sent the writer's LLM
    folder out of ComfyUI Desktop's ``ComfyUI-Shared\models``, while every
    other category resolved there. A directory existing is not a
    configuration."""

    def test_inside_comfy_the_configured_tree_wins_over_the_legacy_dir(
            self, clean_env, tmp_path):
        shared = tmp_path / "ComfyUI-Shared" / "models"
        clean_env.setitem(sys.modules, "folder_paths",
                          _live_comfy(shared / "checkpoints"))
        clean_env.setattr(pathlib.Path, "is_dir", lambda self: True)
        assert mr._models_root() == shared

    def test_an_env_pin_still_beats_the_configured_tree(self, clean_env, tmp_path):
        clean_env.setenv("OTR_COMFYUI_MODELS_ROOT", str(tmp_path / "pinned"))
        clean_env.setitem(sys.modules, "folder_paths",
                          _live_comfy(tmp_path / "shared" / "checkpoints"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "pinned"))

    def test_inside_comfy_the_live_tree_beats_a_config_file(
            self, clean_env, tmp_path):
        """Inside ComfyUI, ask ComfyUI: its live answer also covers a
        ``--extra-model-paths-config`` given on the command line, which the
        file scan cannot see."""
        live = tmp_path / "live" / "models"
        from_file = tmp_path / "from-file"
        from_file.mkdir()
        _desktop_config(tmp_path / "_config",
                        "a:\n  download_model_base: %s\n" % from_file.as_posix())
        clean_env.setitem(sys.modules, "folder_paths",
                          _live_comfy(live / "checkpoints"))
        assert mr._models_root() == live


# ---------------------------------------------------------------------------
# Config-driven discovery (registry review, Finding 6, 2026-11-29). The models
# root used to fall back to one developer's folder as a literal. It now reads
# what the user told ComfyUI: <comfy>/extra_model_paths.yaml, then ComfyUI
# Desktop's extra_models_config.yaml.
# ---------------------------------------------------------------------------
def _desktop_config(config_root, text, platform="win32"):
    """Write a ComfyUI Desktop config where the isolated scanner looks for it."""
    if platform == "win32":
        folder = config_root / "appdata" / "ComfyUI"
    else:
        folder = config_root / "xdg" / "ComfyUI"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "extra_models_config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _base_config(config_root, text):
    folder = config_root / "comfy-base"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "extra_model_paths.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def outside_comfy(monkeypatch, tmp_path):
    """No env pin, no running ComfyUI, config files isolated under tmp."""
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(sys.modules, "folder_paths", None)
    config_root = _isolate_config(monkeypatch, tmp_path / "_config")
    return config_root


def _comfy_without_live_tree(models_dir):
    """A folder_paths with ``models_dir`` but no ``get_folder_paths``: step 2
    cannot answer, so the config scan and then ``models_dir`` decide."""
    import types
    fake = types.ModuleType("folder_paths")
    fake.models_dir = str(models_dir)
    return fake


class TestConfigDrivenDiscovery:

    def test_an_env_pin_wins_over_a_config_file(self, outside_comfy, tmp_path,
                                                monkeypatch):
        tree = tmp_path / "tree"
        tree.mkdir()
        _desktop_config(outside_comfy,
                        "d:\n  download_model_base: %s\n" % tree.as_posix())
        monkeypatch.setenv("COMFYUI_MODELS_ROOT", str(tmp_path / "pin"))
        assert mr._models_root() == pathlib.Path(str(tmp_path / "pin"))

    def test_download_model_base_wins_over_comfys_default(
            self, outside_comfy, tmp_path, monkeypatch):
        tree = tmp_path / "shared-models"
        tree.mkdir()
        default = tmp_path / "comfy" / "models"
        default.mkdir(parents=True)
        _desktop_config(outside_comfy,
                        "comfyui_desktop:\n  is_default: true\n"
                        "  download_model_base: %s\n"
                        "  checkpoints: %s/checkpoints/\n"
                        % (tree.as_posix(), default.as_posix()))
        monkeypatch.setitem(sys.modules, "folder_paths",
                            _comfy_without_live_tree(default))
        assert mr._models_root() == tree

    def test_the_parent_of_checkpoints_is_the_fallback(self, outside_comfy,
                                                       tmp_path):
        tree = tmp_path / "tree"
        (tree / "checkpoints").mkdir(parents=True)
        _desktop_config(outside_comfy,
                        "x:\n  checkpoints: %s/checkpoints/\n" % tree.as_posix())
        assert mr._models_root() == tree

    def test_a_relative_checkpoints_path_joins_base_path(self, outside_comfy,
                                                        tmp_path):
        base = tmp_path / "webui"
        (base / "models" / "Stable-diffusion").mkdir(parents=True)
        _base_config(outside_comfy,
                     "a111:\n  base_path: %s/\n"
                     "  checkpoints: models/Stable-diffusion\n" % base.as_posix())
        assert mr._models_root() == base / "models"

    def test_a_block_scalar_checkpoints_list_uses_its_first_path(
            self, outside_comfy, tmp_path):
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        _desktop_config(outside_comfy,
                        "x:\n  checkpoints: |\n"
                        "       %s/checkpoints/\n"
                        "       %s/checkpoints/\n"
                        "  vae: %s/vae/\n"
                        % (first.as_posix(), second.as_posix(),
                           second.as_posix()))
        assert mr._models_root() == first

    def test_a_missing_directory_is_ignored(self, outside_comfy, tmp_path,
                                           monkeypatch):
        default = tmp_path / "comfy" / "models"
        default.mkdir(parents=True)
        _desktop_config(outside_comfy,
                        "x:\n  download_model_base: %s\n"
                        "  checkpoints: %s/checkpoints/\n"
                        % ((tmp_path / "gone").as_posix(),
                           (tmp_path / "also-gone").as_posix()))
        monkeypatch.setitem(sys.modules, "folder_paths",
                            _comfy_without_live_tree(default))
        assert mr._models_root() == default

    def test_comments_quotes_crlf_and_a_bom_are_handled(self, outside_comfy,
                                                       tmp_path):
        tree = tmp_path / "with#hash"
        tree.mkdir()
        text = ("# a leading comment\r\n"
                "comfyui_desktop:   # trailing comment on a block\r\n"
                "  # download_model_base: %s\r\n"
                "  download_model_base: \"%s\"   # the real one\r\n"
                % ((tmp_path / "commented-out").as_posix(), tree.as_posix()))
        path = _desktop_config(outside_comfy, "")
        path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
        assert mr._models_root() == tree

    def test_single_quotes_are_stripped(self, outside_comfy, tmp_path):
        tree = tmp_path / "single"
        tree.mkdir()
        _desktop_config(outside_comfy,
                        "x:\n  download_model_base: '%s'\n" % tree.as_posix())
        assert mr._models_root() == tree

    def test_an_is_default_block_is_read_first(self, outside_comfy, tmp_path):
        other = tmp_path / "other"
        default = tmp_path / "default"
        other.mkdir()
        default.mkdir()
        _desktop_config(outside_comfy,
                        "first:\n  download_model_base: %s\n"
                        "second:\n  is_default: true\n"
                        "  download_model_base: %s\n"
                        % (other.as_posix(), default.as_posix()))
        assert mr._models_root() == default

    def test_the_comfy_base_yaml_is_read_before_desktops(self, outside_comfy,
                                                        tmp_path):
        from_base = tmp_path / "from-base"
        from_desktop = tmp_path / "from-desktop"
        from_base.mkdir()
        from_desktop.mkdir()
        _base_config(outside_comfy,
                     "b:\n  download_model_base: %s\n" % from_base.as_posix())
        _desktop_config(outside_comfy,
                        "d:\n  download_model_base: %s\n"
                        % from_desktop.as_posix())
        assert mr._models_root() == from_base

    def test_the_reference_machine_shape_resolves_download_model_base(
            self, outside_comfy, tmp_path):
        """The shape ComfyUI Desktop writes on the reference machine, with tmp
        paths: download_model_base is its relocated tree, and multi-path keys
        are block scalars."""
        tree = tmp_path / "relocated"
        (tree / "checkpoints").mkdir(parents=True)
        base = tmp_path / "Documents" / "ComfyUI"
        base.mkdir(parents=True)
        t, b = tree.as_posix(), base.as_posix()
        _desktop_config(outside_comfy, (
            "# ComfyUI extra_model_paths.yaml for win32\n"
            "comfyui_desktop:\n"
            "  is_default: true\n"
            "  base_path: %s\n"
            "  download_model_base: %s\n"
            "  custom_nodes: custom_nodes/\n"
            "  checkpoints: %s/checkpoints/\n"
            "  text_encoders: |\n"
            "       %s/text_encoders/\n"
            "       %s/clip/\n"
            "desktop_extensions:\n"
            "  custom_nodes: %s/custom_nodes\n") % (b, t, t, t, t, b))
        assert mr._models_root() == tree

    @pytest.mark.parametrize("platform,parts", [
        ("darwin", ("Library", "Application Support", "ComfyUI")),
        ("linux", (".config", "ComfyUI")),
    ])
    def test_the_desktop_config_location_per_platform(self, monkeypatch,
                                                      tmp_path, platform, parts):
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        paths = mr._MC.default_config_paths(lambda name: None, platform,
                                            str(tmp_path))
        home = os.path.expanduser("~")
        assert paths == [
            os.path.join(str(tmp_path), "extra_model_paths.yaml"),
            os.path.join(home, *parts, "extra_models_config.yaml")]

    def test_xdg_config_home_and_appdata_are_honoured(self, tmp_path):
        env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
               "APPDATA": str(tmp_path / "roaming")}
        linux = mr._MC.default_config_paths(env.get, "linux", "")
        windows = mr._MC.default_config_paths(env.get, "win32", "")
        assert linux == [os.path.join(str(tmp_path / "xdg"), "ComfyUI",
                                      "extra_models_config.yaml")]
        assert windows == [os.path.join(str(tmp_path / "roaming"), "ComfyUI",
                                        "extra_models_config.yaml")]

    def test_an_unreadable_or_garbage_file_yields_nothing(self, tmp_path):
        garbage = tmp_path / "garbage.yaml"
        garbage.write_bytes(b"\x00\xff{[}]: : :\n\tnot: [yaml\n")
        assert mr._MC.scan_config_file(str(garbage)) == []
        assert mr._MC.scan_config_file(str(tmp_path / "absent.yaml")) == []


def test_this_box_resolves_what_its_own_comfyui_config_names(monkeypatch):
    """Zero regression, measured on whatever box runs the suite: with no env
    pin and no running ComfyUI, the root is the folder this box's ComfyUI
    config names, when it names one that exists. On the reference machine
    that is its relocated models tree, exactly as before Finding 6."""
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(sys.modules, "folder_paths", None)
    named = mr._MC.config_file_root(mr.otr_env.get)
    if not named:
        pytest.skip("this box's ComfyUI config names no existing models folder")
    assert mr._models_root() == pathlib.Path(named)


def test_the_config_scanner_is_a_stdlib_leaf():
    """``otr_hf_home_pin`` LOADS THE SCANNER BY FILE PATH in prestartup, with
    no package around it, so a relative import, a pack import or a
    third-party import there would break the HF_HOME choice at boot."""
    import ast

    path = pathlib.Path(mr._MC.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in %s" % path.name
            assert node.module.split(".")[0] in stdlib, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib, alias.name
    assert "def _models_root" not in path.read_text(encoding="utf-8")


def test_the_module_sits_where_its_file_arithmetic_assumes():
    """This module must live in nodes/, where step 4's walk is counted from.

    Asserted structurally rather than behaviourally: on a developer box an
    earlier step usually wins, so a behavioural test would pass with the module
    at the wrong depth and prove nothing.
    """
    here = os.path.abspath(mr.__file__)
    assert os.path.basename(os.path.dirname(here)) == "nodes", (
        "_otr_models_root.py must live in nodes/. Step 4 walks four dirname() "
        "calls up from __file__ to reach ComfyUI's models/ beside "
        "custom_nodes/; moving this file changes that answer silently. Got %r"
        % here)
    # THREE HERE IS NOT STEP 4'S FOUR, and the collision of those two numbers
    # is how the off-by-one survived. Three levels up from the module reaches
    # the directory HOLDING this pack -- custom_nodes/ -- which is the only
    # thing this test is about. Step 4 walks one further, to the ComfyUI root;
    # that level is pinned by
    # test_step_4_resolves_the_comfy_models_dir_not_one_inside_custom_nodes.
    holding = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert holding == os.path.dirname(repo), (
        "this module should sit two levels below the directory holding the "
        "pack; got %r for a repo at %r" % (holding, repo))


def test_step_4_resolves_the_comfy_models_dir_not_one_inside_custom_nodes(
        monkeypatch):
    r"""The off-by-one, pinned BY BEHAVIOUR rather than by source text.

    Step 4 walked THREE dirname() calls until 2026-09-23, landing on
    ``<comfy>/custom_nodes/models`` -- a directory inside custom_nodes that a
    normal install does not have -- instead of the ``models/`` beside it. So the
    step that exists to make a Linux or Docker box work with no environment
    variable never resolved on one.

    TWO EARLIER TESTS COULD NOT CATCH IT, each for its own reason, and both are
    worth remembering:
      * the sibling test in the neighbouring file monkeypatches ``isdir`` to
        accept ANY path ending in "models", so it passes with three dirname()
        calls and would pass with five -- it pins the ORDERING, not the path;
      * the first version of THIS test matched the literal source text for four
        nested ``os.path.dirname(`` calls. That killed the revert-to-three
        mutation, but a review proved it also fails a loop, a small helper, and
        ``pathlib.Path(__file__).resolve().parents[3]`` -- three refactors that
        compute the identical directory. A test that forbids correct code is a
        defect of its own kind.

    So this drives the real function and asks which directory it returns, with
    only one of the two candidates made to exist at a time.
    """
    here = os.path.abspath(mr.__file__)
    up = here
    for _ in range(4):
        up = os.path.dirname(up)
    right = os.path.join(up, "models")            # <comfy>/models
    wrong = os.path.join(os.path.dirname(here), "..", "..", "models")
    wrong = os.path.normpath(wrong)               # <comfy>/custom_nodes/models

    # A CHECKOUT SHALLOW ENOUGH THAT dirname() HITS A DRIVE ROOT collapses the
    # two candidates into one path, and this test would then FAIL on correct
    # code -- a false CI failure, reproduced by a QA pass in a worktree two
    # levels below a drive root. No real deployment is that shallow: the 5080,
    # the 4060 and the pod layouts are all far deeper. Skipping is the honest
    # answer, because the test genuinely cannot discriminate there and should
    # say so rather than report a defect that is not present.
    if os.path.normpath(right) == os.path.normpath(wrong):
        pytest.skip(
            "checkout too shallow to tell the two candidates apart (%r); this "
            "test cannot discriminate at a drive root" % right)

    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(mr._MC, "config_file_root", lambda *a, **kw: None)
    monkeypatch.setattr(pathlib.Path, "is_dir", lambda self: False)
    monkeypatch.setitem(sys.modules, "folder_paths", None)

    # Only the CORRECT directory exists -> it must be found.
    monkeypatch.setattr(os.path, "isdir", lambda p: os.path.normpath(p) == right)
    assert str(mr._models_root()) == right, (
        "step 4 did not resolve the models dir beside custom_nodes")

    # Only the WRONG directory exists -> it must NOT be returned. The function
    # refuses on every OS now; returning `wrong` is the defect.
    monkeypatch.setattr(os.path, "isdir", lambda p: os.path.normpath(p) == wrong)
    try:
        got = str(mr._models_root())
    except mr.ModelsRootUnresolved:
        got = None
    assert got != wrong, (
        "step 4 returned the directory INSIDE custom_nodes (%r); that is the "
        "off-by-one this test exists for" % wrong)


def test_no_other_module_defines_a_second_models_root():
    """One owner, not two that agree today and drift tomorrow.

    The pack carried two models-root implementations once before. Their
    docstrings both claimed "the same override chain" for weeks while one
    existence-gated the legacy literal and the other returned it
    unconditionally. A second definition is the defect, not the disagreement.
    The module that held the duplicate has since been deleted outright, so
    this now watches the whole package rather than that one file -- which is
    the check that should have existed first.
    """
    import pathlib as _pl

    owner = _pl.Path(mr.__file__).resolve()
    offenders = []
    for path in sorted((owner.parent).rglob("*.py")):
        if path.resolve() == owner:
            continue
        if "def _models_root" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == [], (
        "a second _models_root implementation is back, in %r; every consumer "
        "must import the one owner instead" % (offenders,))


def test_every_caller_imports_the_owner_at_its_real_site():
    """The consumers import LAZILY, so this reads their source.

    Each deliberately imports inside a function to keep its own cold import
    clean, so there is no module attribute to compare. Source inspection is the
    right tool for "is the import at its real site naming the right function",
    which is the one question here. Per-type readers and writers ask
    ``model_type_dir``; the audio base wants the tree itself and asks
    ``_models_root``. The HF cache default asks the CONFIG scanner directly
    (only a configured root, never ComfyUI's generic models folder), and so
    does prestartup's ``otr_hf_home_pin``, which loads it by path because it
    must not import this package.
    """
    import importlib
    import inspect

    expected = {
        "nodes._otr_audio_engines.base": "_otr_models_root import _models_root",
        "nodes._otr_video_engines.wan_shared": "_otr_models_root import model_type_dir",
        "nodes._otr_video_engines.eng_humo": "_otr_models_root import model_type_dir",
        "nodes._otr_video_engines.eng_mesh_stage": "_otr_models_root import model_type_dir",
        "nodes._otr_visual_assets": "_otr_models_root import model_type_dir",
        "nodes._otr_hf_env": "import _otr_models_config as _MC",
        "nodes._otr_models_root": "import _otr_models_config as _MC",
    }
    for name, needle in expected.items():
        src = inspect.getsource(importlib.import_module(name))
        assert needle in src, "%s should import %r" % (name, needle)
    pin = pathlib.Path(mr.__file__).resolve().parents[1] / "otr_hf_home_pin.py"
    pin_src = pin.read_text(encoding="utf-8")
    assert '"_otr_models_config.py"' in pin_src
    assert "user_models_root(environ.get)" in pin_src


def test_the_owner_stays_cold_import_clean():
    """No torch, no transformers, no model library at module scope.

    A caller must be able to ask where the weights are without loading one, and
    the provisioner asks this before anything heavy exists. ``folder_paths`` is
    the single runtime-only import and it is made lazily inside the function.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(mr))

    # WALK EVERYTHING OUTSIDE A FUNCTION, not just tree.body. The first version
    # of this test inspected only top-level Import nodes, so a heavy import
    # hidden inside a module-level `try:` or `if:` was invisible -- and this
    # module's own env-shim import uses exactly that try/except shape, so the
    # blind spot covered its most likely future edit rather than a hypothetical
    # one. A QA pass proved it by hiding `import torch` in a try block and
    # watching this test pass.
    def module_scope_imports(node, inside_function=False):
        found = []
        for child in ast.iter_child_nodes(node):
            entering = isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef))
            if not (inside_function or entering):
                if isinstance(child, ast.Import):
                    found += [a.name.split(".")[0] for a in child.names]
                elif isinstance(child, ast.ImportFrom) and child.module:
                    found.append(child.module.split(".")[0])
            found += module_scope_imports(
                child, inside_function or entering)
        return found

    heavy = {"torch", "transformers", "llama_cpp", "numpy", "folder_paths"}
    got = set(module_scope_imports(tree)) & heavy
    assert not got, "module-scope heavy import(s): %r" % (sorted(got),)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
