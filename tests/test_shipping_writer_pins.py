"""Shipping writer pins: the Comfy-native Gemma 4 E2B on every NVIDIA workflow
and the canonical, the one Qwen on Mac and AMD, cloud on CPU (Comfy Credits on
the Comfy Cloud workflows, Gemini on the Google one).

Stops a stale Qwen2.5 id from returning, and keeps the
shipping CPU graph on Sonnet 5 + Luna instead of a local 4B.
"""
from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

from nodes._otr_model_catalog import (  # noqa: E402
    CURATED_LLM_MODELS,
    DEFAULT_LLM,
    default_llm_option,
)
from nodes._otr_shared import workflow_rows as cp  # noqa: E402
import build_variants as bv  # noqa: E402

SMALL = "Qwen/Qwen3.5-4B"
BIG = "google/gemma-4-12b-it"
#: Every NVIDIA workflow's writer since 2026-09-26 (operator: "12x speed up is
#: too hard to ignore"). Mac and AMD keep SMALL until the native path is proven
#: on that hardware.
NATIVE = "comfy_native:gemma4-e2b-it-int8-convrot"
#: The 24 GB NVIDIA writer since 2026-09-26 (operator: "I want 12b fast where it
#: fits because I think it tells better stories"), and the 16 GB one until QWEN4.
NATIVE_12B = "comfy_native:gemma4-12b-int8-convrot"
#: The 16 GB NVIDIA writer since 2026-12-30 (operator: "Make Qwen4-35B-A3B the
#: default writer for ALL NVIDIA 16 GB paths"). Other tiers keep theirs.
QWEN4 = "smalltide:qwen4-35b-a3b-nvfp4"
#: The 24 GB Mac writer: the same Qwen4, run by oMLX. The 16 GB Mac keeps SMALL.
QWEN4_MAC = "omlx:qwen4-35b-a3b-mlx-24gb"
STALE = (
    "Qwen/Qwen2.5-14B",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
)


def _profile(name: str) -> dict:
    return cp.load_workflow_row(name)


def test_dropdown_default_is_the_native_writer_and_qwen_stays_curated():
    assert DEFAULT_LLM == NATIVE
    assert default_llm_option().startswith(NATIVE)


def test_a_fresh_or_empty_writer_on_a_16gb_nvidia_card_is_qwen4(monkeypatch):
    """The same writer the 16 GB workflows name, and only on such a card."""
    import types
    import torch
    from nodes import _otr_model_catalog as catalog
    from nodes import _otr_smalltide_install as install

    def card(gib):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(install, "cuda_index", lambda device="": 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda _i: types.SimpleNamespace(total_memory=int(gib * 1024 ** 3)))

    monkeypatch.setattr(install, "host_problem", lambda device="": None)
    for gib, writer in ((7.996, NATIVE), (12.0, NATIVE), (15.92, QWEN4), (23.99, NATIVE),
                        (31.8, NATIVE)):
        card(gib)
        assert catalog.default_writer_for_host("nvidia") == writer, gib
        assert catalog.default_writer_for_host("amd") == SMALL, gib
        assert catalog.default_writer_for_host("unknown") == NATIVE, gib
    # A 16 GB card this writer cannot run on keeps the old default.
    card(15.92)
    monkeypatch.setattr(install, "host_problem", lambda device="": "no build for it")
    assert catalog.default_writer_for_host("nvidia") == NATIVE


def test_a_fresh_or_empty_writer_on_apple_and_amd_is_qwen():
    """The shipped Mac and AMD workflows pin Qwen; a fresh node or an emptied
    widget on those machines must not fall back to the unproven native writer."""
    from nodes import _otr_model_catalog as catalog
    assert catalog.default_writer_for_host("apple") == SMALL
    assert catalog.default_writer_for_host("amd") == SMALL
    for vendor in ("nvidia", "cpu", "unknown"):
        assert catalog.default_writer_for_host(vendor) == NATIVE, vendor
    curated = {m.repo_id for m in CURATED_LLM_MODELS}
    assert SMALL in curated and NATIVE in curated and BIG in curated
    for dead in STALE:
        assert dead not in curated, dead


#: The 24/32 GB native tiers pin a BIGGER writer than the 16 GB one, on purpose:
#: a3cf5441 (2026-09-22) shipped them "with the beefier writer baked in". This
#: test encoded a two-way 4B-or-12B policy and had been RED since that commit,
#: unnoticed -- the profile declared an intent the policy test did not know about,
#: which is the drift the profile layer keeps producing. Named here so the next
#: tier that wants its own writer adds a row instead of going quietly red.
BIGGEST = "Qwen/Qwen3.8-27B"


def _shipped_writer_models(pid):
    """The writer models the RENDERED graph carries, in bare-id form.

    Reads the graph rather than the profile, because a matrix row does not carry a
    key it inherits from the canonical -- and because what ships is the question.
    `_strip_label_suffix` turns the stored COMBO label
    ('Qwen/Qwen3.5-4B (8.7 GB download, ...)') back into the bare id; it is
    idempotent, so an already-bare value passes through unchanged.
    """
    from nodes import _otr_workflow_apply as wa
    from nodes._otr_model_catalog import _strip_label_suffix
    import logging

    canonical = json.load(open(
        os.path.join(_REPO, "workflows", "otr_canonical.json"), encoding="utf-8"))
    schemas = wa.build_offline_schemas()
    logging.disable(logging.CRITICAL)
    try:
        graph = wa.apply_profile(canonical, cp.load_workflow_row(pid))
    finally:
        logging.disable(logging.NOTSET)
    names = wa.serialized_slot_names("OTR_LedgerScriptWriter", schemas)
    node = next(n for n in graph["nodes"]
                if n.get("type") == "OTR_LedgerScriptWriter")
    values = node.get("widgets_values") or []
    out = {}
    for widget in ("creative_writing_model", "technical_model"):
        out[widget] = _strip_label_suffix(values[names.index(widget)])
    return out


def test_shipping_writer_split_is_one_writer_for_each_tier():
    for pid in bv.SHIPPING_SET:
        shipped = _shipped_writer_models(pid)
        creative = shipped["creative_writing_model"]
        technical = shipped["technical_model"]
        if pid.startswith("otr_16gb_"):
            assert creative == QWEN4, pid
            assert technical == QWEN4, pid
        elif pid.startswith(("otr_24gb_", "otr_32gb_")):
            assert creative == NATIVE_12B, pid
            assert technical == NATIVE_12B, pid
        elif pid.startswith("otr_8gb_"):
            assert creative == NATIVE, pid
            assert technical == NATIVE, pid
        elif pid.startswith("otr_mac24_"):
            assert creative == QWEN4_MAC, pid
            assert technical == QWEN4_MAC, pid
        elif pid.startswith(("otr_mac16_", "otr_amd_")):
            assert creative == SMALL, pid
            assert technical == SMALL, pid
        elif pid.startswith("otr_cloud_"):
            assert creative == "comfy:slot-a", pid
            assert technical == "comfy:slot-b", pid
        elif pid.startswith("otr_google_"):
            assert creative == "google_api:slot-a", pid
            assert technical == "google_api:slot-b", pid
        else:
            raise AssertionError("%s: no writer policy for this workflow" % pid)


def test_shipping_variant_widgets_carry_the_live_label():
    """Saved graphs must store the live COMBO label -- the bare id since
    2026-10-14 -- and never a retired size badge."""
    native_label = default_llm_option()
    qwen_label = SMALL
    assert native_label == DEFAULT_LLM
    for pid in bv.SHIPPING_SET:
        path = os.path.join(_REPO, "workflows", f"{pid}.json")
        with open(path, encoding="utf-8") as fh:
            blob = json.load(fh)
        text = json.dumps(blob)
        if pid.startswith("otr_cloud_") or pid == "otr_cpu_low":
            assert "comfy:slot-a" in text, pid
            assert "anthropic/claude-sonnet-5" in text, pid
            assert "openai/gpt-5.6-luna" in text, pid
            assert SMALL not in text, pid
        elif pid.startswith("otr_google_"):
            assert "google_api:slot-a" in text, pid
            assert "gemini-flash-latest" in text, pid
            assert "gemini-flash-lite-latest" in text, pid
            assert SMALL not in text, pid
        assert "GB download" not in text, pid
        if pid.startswith(("otr_cloud_", "otr_google_")) or pid == "otr_cpu_low":
            pass
        elif pid.startswith("otr_16gb_"):
            assert QWEN4 in text, pid
            assert NATIVE_12B not in text, pid
            assert SMALL not in text, pid
        elif pid.startswith(("otr_24gb_", "otr_32gb_")):
            assert NATIVE_12B in text, pid
            assert SMALL not in text, pid
        elif pid.startswith("otr_8gb_"):
            assert native_label in text, pid
            assert SMALL not in text, pid
        elif pid.startswith("otr_mac24_"):
            assert QWEN4_MAC in text, pid
            assert SMALL not in text, pid
        else:
            assert qwen_label in text, pid
            assert "Qwen2.5-14B" not in text, pid
            assert "Qwen3-4B-Instruct-2507" not in text, pid
