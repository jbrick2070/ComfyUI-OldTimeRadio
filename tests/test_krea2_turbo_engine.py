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
    both = VA.planned_downloads({"krea2_turbo", "flux3_klein"})
    assert both == set(_PINS) | VA.planned_downloads({"flux3_klein"})
    assert ("text_encoders", "qwen3vl_4b_int8_convrot.safetensors") in (
        VA.planned_downloads({"flux3_klein"}))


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


def _core(types=("flux2", "krea2"), missing=()):
    class Loader:
        @staticmethod
        def INPUT_TYPES():
            return {"required": {"type": (list(types),)}}
    names = ("CLIPLoader", "UNETLoader", "VAELoader", "CLIPTextEncode",
             "ConditioningZeroOut", "EmptyLatentImage", "KSampler", "VAEDecode")
    return {n: Loader if n == "CLIPLoader" else object for n in names if n not in missing}


def test_the_core_probe_is_the_krea2_text_encoder_type():
    assert K2._core_problem(_core()) is None
    assert K2._core_problem(_core(types=("flux2",))) == K2._CORE_UPDATE_MESSAGE
    assert K2._core_problem(_core(missing=("ConditioningZeroOut",))) == K2._CORE_UPDATE_MESSAGE
    assert K2._core_problem({}) is None                       # no registry: never fail
    assert "v0.26.0" in K2._CORE_UPDATE_MESSAGE


def test_an_old_core_is_refused_at_the_engine_too(monkeypatch, no_krea_env):
    monkeypatch.setattr(K2, "_installed_unets",
                        lambda: ["krea2_turbo_int8_convrot.safetensors"])
    monkeypatch.setattr(K2, "_core_problem", lambda mapping=None: K2._CORE_UPDATE_MESSAGE)
    with pytest.raises(EngineUnusable, match="v0.26.0"):
        _engine().assert_usable({}, {"role": "character_image"})


@pytest.mark.parametrize("types, refused", [(("flux2",), True), (("flux2", "krea2"), False)])
def test_the_queue_time_gate_speaks_before_any_download(monkeypatch, types, refused):
    from nodes._otr_video_engines import wrapper_bridge as WB
    mapping = _core(types=types)
    monkeypatch.setattr(WB, "node_class_mappings",
                        lambda m=None: m if m is not None else mapping)
    if not refused:
        VA._refuse_missing_node_packs({"krea2_turbo"})
        return
    with pytest.raises(VA.VisualAssetError, match="v0.26.0") as err:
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
