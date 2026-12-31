"""Krea 2 Turbo: an opt-in local still engine that fetches its own weights.

The pack ships no weights. The model and VAE come from Comfy-Org's ungated repackage
``Comfy-Org/Krea-2`` at an exact pinned revision; the text encoder is the FLUX 3 Klein
row, the same bytes. These tests pin the registry shape, the licence flags, Comfy's
template recipe, the nothing-installed download set, and the fail-closed gate. No GPU,
no network.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest

from nodes import _otr_visual_assets as VA
from nodes._otr_image_engines import krea2_turbo as K2
from nodes._otr_image_engines import registry as ireg
from nodes._otr_image_engines.registry import EngineUnusable
from nodes._otr_shared import shortcodes
from nodes._otr_shared.role_compat import ROLES

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KREA = ("Comfy-Org/Krea-2", "588feaf955b08b9ac4723eeb751752ab045dba71")
_KLEIN = ("ml-resources/flux-3-image-klein-comfy",
          "3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0")

#: (category, basename) -> (repo and revision, size, sha256), recomputed from the
#: bytes downloaded from Comfy-Org/Krea-2 on the 5080, 2026-12-31.
_PINS = {
    ("diffusion_models", "krea2_turbo_int8_convrot.safetensors"): (
        _KREA, 13_492_686_496,
        "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1"),
    ("text_encoders", "qwen3vl_4b_int8_convrot.safetensors"): (
        _KLEIN, 4_858_559_240,
        "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c"),
    ("vae", "qwen_image_vae.safetensors"): (
        _KREA, 253_806_246,
        "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
}


@pytest.fixture
def no_krea_env(monkeypatch):
    for var in (K2.MODEL_ENV, K2.CLIP_ENV, K2.VAE_ENV, "OTR_KREA2_STEPS",
                "OTR_KREA2_CFG", "OTR_KREA2_SAMPLER", "OTR_KREA2_SCHEDULER",
                "OTR_KREA2_WIDTH", "OTR_KREA2_HEIGHT", "OTR_KREA2_UNET_DTYPE"):
        monkeypatch.delenv(var, raising=False)


def _engine():
    return ireg.get_engine("krea2_turbo")


def test_registered_opt_in_and_serves_every_slot():
    eng = _engine()
    assert "krea2_turbo" in ireg.all_engine_names()
    assert tuple(eng.default_roles) == ()          # never automatic
    assert tuple(eng.roles) == tuple(ROLES)        # announcer, character and music slots
    assert eng.commercial_clean is False           # revenue limit in the licence
    assert eng.requires_flag is None
    assert eng.required_inputs == ("text_prompt",)
    assert getattr(eng, "accepts_reference_image", False) is False


def test_it_is_not_the_cloud_engine_of_the_same_name():
    assert "cloud_krea_2_turbo" in ireg.all_engine_names()
    assert ireg.get_engine("cloud_krea_2_turbo") is not _engine()
    assert shortcodes.IMAGE_GEN["krea2_turbo"] != shortcodes.IMAGE_GEN["cloud_krea_2_turbo"]


def test_it_is_declared_cuda_only_because_nothing_else_is_measured():
    row = ireg.CAPABILITIES["krea2_turbo"]
    assert row["device_backends"] == ["cuda"]
    assert row["requires_sidecar"] is False


def test_the_shortcode_is_registered_and_unique():
    code = shortcodes.IMAGE_GEN["krea2_turbo"]
    assert code == "kr2t"
    assert list(shortcodes.IMAGE_GEN.values()).count(code) == 1


def test_a_fresh_install_fetches_exactly_these_three_files(no_krea_env):
    assert VA.planned_downloads({"krea2_turbo"}) == set(_PINS)


def test_a_graph_with_klein_too_fetches_the_shared_encoder_once(no_krea_env):
    engines = {"krea2_turbo", "flux3_klein"}
    # The request LIST, not planned_downloads' set: a set would hide a second fetch.
    rows = [(r["category"], r["token"]) for r in VA.native_requests(
        engines, folder_paths=VA._NothingInstalled, env={}, **VA._load_adapters(engines))]
    assert rows.count(("text_encoders", "qwen3vl_4b_int8_convrot.safetensors")) == 1
    assert len(rows) == len(set(rows))
    assert set(rows) == set(_PINS) | VA.planned_downloads({"flux3_klein"})


def test_every_fetched_file_is_pinned():
    for key, ((repo, revision), size, sha256) in _PINS.items():
        spec = VA.MANIFEST[key]
        assert spec["repo_id"] == repo, key
        assert spec["revision"] == revision, key
        assert spec["size"] == size, key
        assert spec["sha256"] == sha256, key
        assert spec["filename"] == "%s/%s" % key, key


def test_the_recipe_is_comfys_template(no_krea_env):
    eng = _engine()
    p = eng._params({"prompt": "a fox", "seed": 7, "width": 1010, "height": 700})
    assert (p["steps"], p["cfg"], p["sampler_name"], p["scheduler"]) == (
        8, 1.0, "euler", "simple")
    assert (p["width"], p["height"]) == (1008, 704)           # nearest 16
    g = eng._build_graph(p, lambda node, slot: ("wire", node, slot))
    assert g["clip"]["inputs"] == {
        "clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "krea2"}
    assert g["vae"]["inputs"]["vae_name"] == "qwen_image_vae.safetensors"
    assert g["encode"]["inputs"]["text"] == "a fox"
    # The negative is the positive prompt zeroed out, as in Comfy's template.
    assert g["zero"]["inputs"]["conditioning"] == ("wire", "encode", 0)
    sampler = g["ksampler"]["inputs"]
    assert sampler["positive"] == ("wire", "encode", 0)
    assert sampler["negative"] == ("wire", "zero", 0)
    assert sampler["model"] == ("wire", "unet", 0)
    assert (sampler["seed"], sampler["denoise"]) == (7, 1.0)
    assert g["decode"]["inputs"]["samples"] == ("wire", "ksampler", 0)
    assert set(eng._node_candidates()) == set(g)


def test_every_wire_in_the_graph_points_at_a_node_in_the_graph(no_krea_env):
    refs = []

    def wire(node, slot):
        refs.append(node)
        return ("wire", node, slot)

    eng = _engine()
    g = eng._build_graph(eng._params({"prompt": "a fox"}), wire)
    assert refs and set(refs) <= set(g)


def test_env_overrides_reach_the_params(monkeypatch, no_krea_env):
    monkeypatch.setenv("OTR_KREA2_STEPS", "12")
    monkeypatch.setenv("OTR_KREA2_CFG", "2")
    monkeypatch.setenv("OTR_KREA2_SAMPLER", "heun")
    p = _engine()._params({"prompt": "a fox"})
    assert (p["steps"], p["cfg"], p["sampler_name"]) == (12, 2.0, "heun")
    assert (p["width"], p["height"]) == (1024, 1024)


def test_one_still_drops_the_encoder_and_keeps_the_model(monkeypatch, no_krea_env):
    import numpy as np
    from nodes._otr_video_engines import wrapper_bridge as WB
    seen = {}

    def run_graph(graph, classes, terminal=None, **kw):
        seen.update(kw, graph=graph, terminal=terminal)
        return ("latent images",)

    monkeypatch.setattr(WB, "resolve_graph_classes", lambda table: dict(table))
    monkeypatch.setattr(WB, "run_graph", run_graph)
    monkeypatch.setattr(WB, "images_to_uint8",
                        lambda images: np.zeros((1, 832, 1472, 3), dtype=np.uint8))
    monkeypatch.setattr(WB, "reclaim_idle_models", lambda **kw: seen.update(kw))
    still = K2.Krea2TurboEngine().render_image({"prompt": "a fox", "width": 1472, "height": 832})
    assert still.shape == (832, 1472, 3)
    assert seen["terminal"] == "decode"
    assert seen["evict_after_use"] == {"clip"} and seen["keep"] == {"unet"}
    assert {"clip", "unet"} <= set(seen["graph"])            # real node ids, not typos
    assert seen["reason"] == "krea2_turbo post-decode"


def test_snap_floors_and_rounds_to_16():
    assert [K2._snap(v) for v in (1, 832, 1472, 1015, 1017)] == [256, 832, 1472, 1008, 1024]


def test_only_turbo_builds_are_picked_and_int8_comes_first(monkeypatch):
    names = ["krea2_raw_int8_convrot.safetensors",            # needs a many-step recipe
             "krea2_turbo_bf16.safetensors",
             "krea2_turbo_fp8_scaled.safetensors",
             "krea" + os.sep + "krea2_turbo_int8_convrot.safetensors",
             "flux1-krea-dev_fp8_scaled.safetensors"]         # a different model
    monkeypatch.setattr("folder_paths.get_filename_list", lambda c: names, raising=False)
    assert K2._installed_unets() == [names[3], names[2], names[1]]
    assert K2._resolve_unet_name() == (names[3], True)        # keeps its subfolder


def test_unusable_until_the_model_is_installed(monkeypatch, no_krea_env):
    monkeypatch.setattr(K2, "_installed_unets", lambda: [])
    monkeypatch.setattr(K2, "_core_problem", lambda mapping=None: None)
    with pytest.raises(EngineUnusable, match="not found"):
        _engine().assert_usable({}, {"role": "character_image"})
    monkeypatch.setattr(K2, "_installed_unets",
                        lambda: ["krea2_turbo_int8_convrot.safetensors"])
    assert _engine().assert_usable({}, {"role": "character_image"}) == "krea2_turbo"


def _core(clip_types=("flux2", "krea2"), missing=()):
    class Loader:
        @staticmethod
        def INPUT_TYPES():
            return {"required": {"type": (list(clip_types),)}}
    names = ("CLIPLoader", "UNETLoader", "VAELoader", "CLIPTextEncode",
             "ConditioningZeroOut", "EmptyLatentImage", "KSampler", "VAEDecode")
    return {n: Loader if n == "CLIPLoader" else object for n in names if n not in missing}


@pytest.mark.parametrize("version, refused", [
    ((0, 26, 0), True),          # lists the krea2 type, cannot read int8 models at all
    ((0, 29, 0), True),          # reads int8 models, not the encoder's int8 word table
    ((0, 30, 0), False), ((0, 50, 0), False), ((1, 0, 0), False),
    (None, False),               # a core that does not say is never refused for it
])
def test_the_core_version_decides(monkeypatch, version, refused):
    monkeypatch.setattr(K2, "_core_version", lambda: version)
    assert K2._core_problem(_core()) == (K2._CORE_UPDATE_MESSAGE if refused else None)


@pytest.mark.parametrize("text, parsed", [
    ("0.30.0", (0, 30, 0)), ("0.9.12", (0, 9, 12)), ("0.50.1rc1", (0, 50, 1)),
    ("unknown", None)])
def test_the_core_version_is_read_from_comfyui(monkeypatch, text, parsed):
    module = types.ModuleType("comfyui_version")
    module.__version__ = text
    monkeypatch.setitem(sys.modules, "comfyui_version", module)
    assert K2._core_version() == parsed


def test_a_core_without_the_krea2_type_or_the_nodes_is_refused(monkeypatch):
    monkeypatch.setattr(K2, "_core_version", lambda: None)
    assert K2._core_problem(_core()) is None
    assert K2._core_problem(_core(clip_types=("flux2",))) == K2._CORE_UPDATE_MESSAGE
    assert K2._core_problem(_core(missing=("ConditioningZeroOut",))) == K2._CORE_UPDATE_MESSAGE
    assert K2._core_problem({}) is None                       # no registry: never fail
    assert "v0.30.0" in K2._CORE_UPDATE_MESSAGE


def test_an_old_core_is_refused_at_the_engine_too(monkeypatch, no_krea_env):
    monkeypatch.setattr(K2, "_installed_unets",
                        lambda: ["krea2_turbo_int8_convrot.safetensors"])
    monkeypatch.setattr(K2, "_core_problem", lambda mapping=None: K2._CORE_UPDATE_MESSAGE)
    with pytest.raises(EngineUnusable, match="v0.30.0"):
        _engine().assert_usable({}, {"role": "character_image"})


@pytest.mark.parametrize("version, refused", [((0, 29, 0), True), ((0, 30, 0), False)])
def test_the_queue_time_gate_speaks_before_any_download(monkeypatch, version, refused):
    from nodes._otr_video_engines import wrapper_bridge as WB
    mapping = _core()
    monkeypatch.setattr(K2, "_core_version", lambda: version)
    monkeypatch.setattr(WB, "node_class_mappings",
                        lambda m=None: m if m is not None else mapping)
    if not refused:
        VA._refuse_missing_node_packs({"krea2_turbo"})
        return
    with pytest.raises(VA.VisualAssetError, match="v0.30.0") as err:
        VA._refuse_missing_node_packs({"krea2_turbo"})
    assert "image engine 'krea2_turbo'" in str(err.value)
    assert "Nothing was downloaded" in str(err.value)


def test_the_fetch_script_names_the_same_files():
    spec = importlib.util.spec_from_file_location(
        "otr_fetch_lane_weights_for_krea2",
        os.path.join(_ROOT, "scripts", "otr_fetch_lane_weights.py"))
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    assert {os.path.basename(row[1]) for row in fetch.LANES["krea2_turbo"]} == {
        basename for _category, basename in _PINS}
    gib = sum(size for _src, size, _sha in _PINS.values()) / 2 ** 30
    assert abs(fetch.LANE_INFO["krea2_turbo"][0] - gib) < 0.01
