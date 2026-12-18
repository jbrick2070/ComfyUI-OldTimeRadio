"""Mac Stable Audio 3 PyTorch SDPA attention is scoped, not global at boot.

Through 2.3.73 ``prestartup_script.py`` mutated global
``comfy.cli_args.args.use_pytorch_cross_attention = True`` on macOS at boot
(PBUG-20260907-09b), which also slowed MPS video diffusion ~14x
(PBUG-20260908-05) and modified ComfyUI process-wide state for other packs.

Now ``prestartup_script.py`` is retired completely, and PyTorch SDPA is
applied strictly inside ``StableAudio3Engine`` (cloned ModelPatcher
``transformer_options['optimized_attention_override']`` + thread-locked
context manager around ``VAEDecodeAudio``) on macOS only. CPU only.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

from nodes._otr_audio_engines import eng_stable_audio_3 as sa3

REPO = Path(__file__).resolve().parents[1]


def _install_fake_comfy(monkeypatch, *, split=False, quad=False):
    args = types.SimpleNamespace(
        use_pytorch_cross_attention=False,
        use_split_cross_attention=split,
        use_quad_cross_attention=quad,
    )
    calls = []

    def fake_pytorch_attn(*a, **kw):
        calls.append(("pytorch", a, kw))
        return "pytorch_out"

    def fake_subquad_attn(*a, **kw):
        calls.append(("subquad", a, kw))
        return "subquad_out"

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    cli = types.ModuleType("comfy.cli_args")
    cli.args = args
    ldm = types.ModuleType("comfy.ldm")
    ldm.__path__ = []
    modules = types.ModuleType("comfy.ldm.modules")
    modules.__path__ = []
    attn = types.ModuleType("comfy.ldm.modules.attention")
    attn.attention_pytorch = fake_pytorch_attn
    audio = types.ModuleType("comfy.ldm.audio")
    audio.__path__ = []
    vae_sa3 = types.ModuleType("comfy.ldm.audio.vae_sa3")
    vae_sa3.optimized_attention = fake_subquad_attn

    comfy.cli_args = cli
    comfy.ldm = ldm
    ldm.modules = modules
    ldm.audio = audio
    modules.attention = attn
    audio.vae_sa3 = vae_sa3

    for name, mod in (
        ("comfy", comfy),
        ("comfy.cli_args", cli),
        ("comfy.ldm", ldm),
        ("comfy.ldm.modules", modules),
        ("comfy.ldm.modules.attention", attn),
        ("comfy.ldm.audio", audio),
        ("comfy.ldm.audio.vae_sa3", vae_sa3),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return args, vae_sa3, fake_pytorch_attn, fake_subquad_attn, calls


class _StubModel:
    def __init__(self, opts=None):
        self.model_options = dict(opts or {})

    def clone(self):
        return _StubModel(dict(self.model_options))


def test_prestartup_is_retired():
    assert not (REPO / "prestartup_script.py").exists()


def test_macos_scopes_pytorch_attention_without_mutating_cli_args(monkeypatch):
    args, vae_sa3, pt_attn, sq_attn, calls = _install_fake_comfy(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("OTR_MPS_PYTORCH_ATTENTION", raising=False)

    orig_model = _StubModel({"transformer_options": {"existing": 1}})
    patched = sa3._with_mps_pytorch_attention(orig_model)

    assert patched is not orig_model
    assert "optimized_attention_override" not in orig_model.model_options["transformer_options"]
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert patched.model_options["transformer_options"]["existing"] == 1
    assert override(sq_attn, "q", "k", "v", 8) == "pytorch_out"
    assert calls[-1][0] == "pytorch"
    assert args.use_pytorch_cross_attention is False

    assert vae_sa3.optimized_attention is sq_attn
    with sa3._mps_sa3_vae_pytorch_attention():
        assert vae_sa3.optimized_attention is pt_attn
    assert vae_sa3.optimized_attention is sq_attn


def test_macos_vae_attention_restores_on_exception(monkeypatch):
    _args, vae_sa3, pt_attn, sq_attn, _calls = _install_fake_comfy(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("OTR_MPS_PYTORCH_ATTENTION", raising=False)

    try:
        with sa3._mps_sa3_vae_pytorch_attention():
            assert vae_sa3.optimized_attention is pt_attn
            raise RuntimeError("decode boom")
    except RuntimeError:
        pass
    assert vae_sa3.optimized_attention is sq_attn


def test_macos_opt_out_and_cli_flags_are_respected(monkeypatch):
    _args, vae_sa3, _pt_attn, sq_attn, _calls = _install_fake_comfy(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("OTR_MPS_PYTORCH_ATTENTION", "0")

    model = _StubModel()
    assert sa3._with_mps_pytorch_attention(model) is model
    with sa3._mps_sa3_vae_pytorch_attention():
        assert vae_sa3.optimized_attention is sq_attn

    monkeypatch.delenv("OTR_MPS_PYTORCH_ATTENTION", raising=False)
    _args2, vae_sa3_2, _pt2, sq2, _c2 = _install_fake_comfy(monkeypatch, split=True)
    assert sa3._with_mps_pytorch_attention(model) is model
    with sa3._mps_sa3_vae_pytorch_attention():
        assert vae_sa3_2.optimized_attention is sq2


def test_non_macos_is_completely_inert(monkeypatch):
    _args, vae_sa3, _pt_attn, sq_attn, _calls = _install_fake_comfy(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("OTR_MPS_PYTORCH_ATTENTION", raising=False)

    model = _StubModel()
    assert sa3._with_mps_pytorch_attention(model) is model
    with sa3._mps_sa3_vae_pytorch_attention():
        assert vae_sa3.optimized_attention is sq_attn
