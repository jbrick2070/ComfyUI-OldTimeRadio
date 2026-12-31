"""LLM model catalog: curated set + local HF cache scan + dropdown builder + validator.

S30 B1a (offline). Pure dataclass + filesystem scan + structural
validator. No HuggingFace API calls fire from this module. B1a2 adds
the network surface (auto_download_if_missing, estimate_model_size_gb,
resolve_hf_token). B1b adds resolve_context_cap + HARD_VRAM_CONTEXT_LIMIT.
B1c adds check_vram_fit.

Catalog discipline:
  * CURATED_LLM_MODELS is the canonical curated set. Annotations
    (requires_auth, vram_fit_tier, loader_backend, approx_safetensors_gb)
    drive the writer tooltip's size and fit lines, error messages, and
    backend dispatch. Dropdown labels are the bare ids (since 2026-10-14).
  * Only entries with vram_fit_tier == "PASS" can earn a PASS verdict from
    check_vram_fit; every other tier reads WARN or worse there.
  * Module-level constants (DEFAULT_LLM, TEST_TECHNICAL_LLM,
    TEST_OVERSIZED_LLM) are the single source of truth for tests + wiring.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat / standalone load
    # STANDALONE LOAD, and the insert belongs HERE, not above the try.
    # `scripts/otr_provision.py` and `otr_make_portable_voice_bank.py` load this
    # file by PATH under a non-package name, deliberately -- "without importing
    # the ComfyUI node package". In that mode the relative rung has no parent
    # package and the flat one needs `nodes/` on sys.path, which those loaders
    # do not add.
    #
    # MUTATING sys.path ONLY IN THIS ARM IS THE POINT (cursor cross-check,
    # 2026-09-04). Doing it before the try would put `nodes/` at sys.path[0] on
    # the ORDINARY packaged import too, which makes the flat spelling
    # resolvable everywhere and invites a SECOND module instance of the owner.
    # Here it runs only when the relative rung has already failed,
    # i.e. only when there is no package instance to duplicate.
    import os as _os_boot
    import sys as _sys_boot
    _NODES_DIR = _os_boot.path.dirname(_os_boot.path.abspath(__file__))
    if _NODES_DIR not in _sys_boot.path:
        _sys_boot.path.insert(0, _NODES_DIR)
    from _otr_shared import env as otr_env  # type: ignore

# The writer's REAL-FILE folder, ComfyUI's `LLM` category (2026-09-25). New
# downloads go there; the hub cache below is still read, so nothing re-downloads.
try:
    from . import _otr_llm_folder as _LLM
except ImportError:  # pragma: no cover -- flat / standalone load (nodes/ on sys.path above)
    import _otr_llm_folder as _LLM  # type: ignore
try:
    from ._otr_error_text import redact_paths as _redact_paths
except ImportError:  # pragma: no cover -- flat / standalone load
    from _otr_error_text import redact_paths as _redact_paths  # type: ignore

# ---------------------------------------------------------------------------
# Canonical constants -- single source of truth for tests + wiring code.
# Any future rename / casing fix happens here, not in scattered string literals.
# ---------------------------------------------------------------------------

QWEN_LLM = "Qwen/Qwen3.5-4B"
"""The one Qwen 3.5 4B identity: the Hugging Face repo id, the row the retired
``:nf4`` spelling (:data:`DEFAULT_LLM_NF4`) validates onto, and the Mac and AMD
workflows' writer. It was also :data:`DEFAULT_LLM` until 2026-09-26; the two
meanings were split then so moving the default could not move the alias."""

QWEN4_LLM = "smalltide:qwen4-35b-a3b-nvfp4"
"""Qwen4-35B-A3B run by SmallTide, ``_otr_smalltide_backend.MODEL_ID``."""

QWEN4_MAC_LLM = "omlx:qwen4-35b-a3b-mlx-24gb"
"""The same model on a 24 GB Mac, run by oMLX, ``_otr_omlx_backend.MODEL_ID``."""

DEFAULT_LLM = "comfy_native:gemma4-e2b-it-int8-convrot"
"""The writer a freshly dropped node picks and an empty widget falls back to.

2026-09-26 (operator: "12x speed up is too hard to ignore"): Gemma 4 E2B run by
ComfyUI itself. Measured that day in canonical episodes: ~63 tok/s steady on the
8 GB RTX 4060 against 13 for Qwen3.5-4B NF4, ~124 on the RTX 5080 against 10 for
Gemma 4 12B NF4, a 5.1 GB peak on the 8 GB card, and one pinned 5.2 GB file that
fetches itself with no token. Every NVIDIA workflow selects it. The Mac and AMD
workflows keep :data:`QWEN_LLM` until it is proven on that hardware.

WHAT IT REPLACED, AND WHY THOSE HELD UNTIL NOW:

WAS ``mistralai/Mistral-Nemo-Instruct-2407`` until 2026-09-06. That row is the
single highest-friction writer in the catalog and it was the value a
freshly-dropped node fell back to: a **24 GB** download that then does NOT fit
an 8 GB card at all (12.0 GB resident badge). A default should be the row most
likely to work on the machine of someone who has changed nothing.

Qwen3.5-4B is that row, measured on a physical 8 GB RTX 4060 on 2026-09-06:
8.68 GB to download, **2.99 GiB resident** under NF4, **14.47 tok/s** -- the
fastest and smallest of every row tested -- ungated, Apache-2.0, and it carried
a complete one-act episode end to end (obs_publish OK, 32m34s) on that card.
Mistral-Nemo remains in the catalog and remains selectable; it is simply no
longer what you get by accident.

ONE QWEN IDENTITY (2026-09-17). NVIDIA loads NF4; Mac / CPU load full.
Quant is baked from the machine -- there is no second Qwen dropdown and
the Quant widget is not a setting people have to flip. :data:`DEFAULT_LLM_NF4`
is a retired spelling that still validates onto this row.

THE DROPDOWN SHOWS THIS BARE ID (operator, 2026-10-14). Labels used to be
``repo_id`` plus a size/fit badge (``'... (8.7 GB download, ...)'``), so this
bare constant was not a member of its own option list and ComfyUI fell through
to index 0 -- undefined behaviour dressed as a default. Every label is now the
bare id; the size and fit moved to the widget's tooltip
(:func:`writer_tooltip_table`). A badge saved by an older unstamped graph still
loads: ``_strip_label_suffix`` normalizes it, the writer's ``VALIDATE_INPUTS``
admits it, and ``js/workflow_schema_core.js`` rewrites it to the bare id on
load. A saved copy of a stamped per-machine preset is stopped by its
MASTER-HASH check instead ("re-open from Browse Templates") -- by operator
decision, 2026-10-14: no compatibility path for older preset copies.
"""

DEFAULT_LLM_NF4 = "Qwen/Qwen3.5-4B:nf4"
"""Retired spelling of :data:`QWEN_LLM`. Saved 8 GB graphs still carry
this string; validate remaps it onto the one Qwen row. It is not in the
COMBO.
"""

TEST_TECHNICAL_LLM = "google/gemma-4-E2B-it"
"""Used by B6 routing tests + the manual VRAM-profile script to drive
Slot 1 != Slot 2. Compact multimodal-text-only technical option."""

TEST_OVERSIZED_LLM = "meta-llama/Llama-3.1-70B-Instruct"
"""Used by B1c VRAM-fit tests as a known-fails-on-16GB target. Not
added to the dropdown."""

# LEGACY dropdown state suffixes. As of 2026-07-16 the dropdown no longer
# appends any download-state badge (a per-user HF cache layout makes the
# "downloaded" state impossible to show correctly for everyone). These are
# RETAINED only so validate_model_id / _strip_label_suffix still normalize a
# value saved by an OLDER workflow (e.g. "mistralai/... [NOT DOWNLOADED]")
# back to the bare repo id. Do NOT append them to new labels.
NOT_DOWNLOADED_SUFFIX = " [NOT DOWNLOADED]"
LOCAL_HF_SUFFIX = " [LOCAL HF]"

# ---------------------------------------------------------------------------
# CuratedModel dataclass + curated set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CuratedModel:
    """A curated LLM the OTR catalog ships with explicit honesty fields.

    Sprint D D1a (2026-05-16): extended with 6 fields to support the
    period-LLM CATEGORY. `prompt_profile` routes the writer's creative
    slot to the period system prompt when set to `otr_1940s_v1`.
    `license` + `license_audit_status` mirror the per-repo audit at
    `docs/model-license-<sanitized>.md`. `chat_template_kind` +
    `stop_tokens` record each row's template and stop strings; no loader
    reads them yet (the writer encodes through the tokenizer's own chat
    template). `context_window` is read. All curated rows currently
    carry `prompt_profile="modern"`; the `otr_1940s_v1` profile is
    reserved for a period model and is not bound to any curated row
    at present.
    """

    repo_id: str
    requires_auth: bool  # gated repo -> True
    loader_backend: Literal[
        "transformers_safetensors",
        "transformers_multimodal_text_only",
        "transformers_gptq_int4",
        "openrouter_http",
        "comfy_credits_http",
        "google_api_http",
        "comfy_textgen",
        "smalltide_http",
        "omlx_http",
    ]
    vram_fit_tier: Literal["PASS", "WARN", "UNKNOWN", "FAIL"]
    # The basis the fit tags and resident estimates are computed from, written
    # as a download size. NOT what the download actually is on every row: the
    # two multimodal Gemma 4 rows carry 6.0 / 9.0 against measured downloads of
    # 10.2 / 16.0 GB, and the units are mixed (some rows bytes/2**30, some
    # bytes/1e9). Left as is on purpose (2026-10-14): fit and VRAM admission
    # read it, and they were proven at these values, not re-measured. What a
    # person sees and what the disk check reserves come from
    # `download_bytes_for` (measured bytes) instead.
    approx_safetensors_gb: float
    notes: str = ""
    # Sprint D D1a fields with safe defaults so any future row written
    # against the pre-D1a schema (or any test fixture that omits these)
    # still constructs cleanly. Production rows below set them explicitly.
    prompt_profile: Literal["modern", "otr_1940s_v1"] = "modern"
    chat_template_kind: Literal[
        "transformers_default", "manual", "raw_completion",
    ] = "transformers_default"
    stop_tokens: tuple[str, ...] = ()
    context_window: int = 8192
    license: Literal[
        "mit", "apache_2_0", "non_commercial", "community", "gated_terms",
    ] = "mit"
    license_audit_status: Literal[
        "mit_equivalent", "research_lane", "pending",
    ] = "pending"
    # Remote-LLM provider tag. "local" = the transformers/HF weight path
    # every existing row uses; "openrouter" = a virtual row behind the
    # own-key OpenRouter API (S2); "comfy_credits" = a virtual row behind
    # ComfyUI's credit-billed partner-node proxy (2026-06-01);
    # "google_api" = a virtual row behind the user's Gemini API key;
    # "comfy_native" = a LOCAL model ComfyUI itself loads and runs (its own
    # CLIP and generate loop, not transformers) -- local, but not remote, so a
    # test for "not local" is not a test for "remote"; "smalltide" = a LOCAL
    # model run by SmallTide, a program this pack installs, starts and stops on
    # this machine (_otr_smalltide_backend) -- the same caution applies; "omlx" =
    # the same on a Mac, run by an oMLX the user installed (_otr_omlx_backend).
    # Default "local" so every pre-existing row and any older fixture that
    # omits the field still constructs unchanged.
    provider: Literal[
        "local", "openrouter", "comfy_credits", "google_api", "comfy_native",
        "smalltide", "omlx",
    ] = "local"
    # How a MULTIMODAL checkpoint driven text-only is actually loaded.
    #
    # "composite"           -- load the whole checkpoint, towers included.
    # "native_text_decoder" -- load ONLY the text decoder; the vision/audio
    #                          towers are never materialized.
    #
    # THIS IS A SEPARATE FIELD FROM loader_backend ON PURPOSE, and the reason
    # is a live near-miss (PBUG-20260906-07). `loader_backend ==
    # "transformers_multimodal_text_only"` looks like the natural dispatch key
    # and is NOT sufficient: `google/gemma-4-12b-it` carries that exact value,
    # so dispatching on it would silently change the 16 GB box's qualified
    # canonical writer while fixing an 8 GB one. Opting a row in is a
    # deliberate, per-row, reviewable decision -- never inferred.
    #
    # Default "composite" keeps every pre-existing row, and any fixture that
    # omits the field, loading exactly as before.
    text_only_load: Literal["composite", "native_text_decoder"] = "composite"
    # Same Hugging Face snapshot as ``repo_id`` when empty. A dropdown twin
    # (Qwen NF4 vs full) keeps a distinct ``repo_id`` that survives
    # ``_strip_label_suffix``, and names the real HF id here so download
    # and from_pretrained still hit one cache folder.
    hf_repo_id: str = ""
    # When non-empty, this pick OWNS Quant. The Quant widget must match
    # or request_slot fails loud. Empty means the widget still decides
    # (Gemma, Llama, cache-discovered ids -- anything a user picks).
    implied_quant_policy: Literal[
        "", "none", "bnb_nf4", "bnb_8bit", "platform"
    ] = ""


CURATED_LLM_MODELS: tuple[CuratedModel, ...] = (
    CuratedModel(
        repo_id="Qwen/Qwen3.5-4B",
        requires_auth=False,
        loader_backend="transformers_multimodal_text_only",
        vram_fit_tier="WARN",
        # Official shards: 9,319,828,096 bytes / 2**30. Disk, not VRAM.
        approx_safetensors_gb=8.68,
        notes="The one Qwen 3.5 4B writer. NVIDIA loads NF4 (fits 8 GB); "
        "Mac / CPU load full (no Metal NF4). Quant is baked from the "
        "device -- not a second dropdown. THINKING template, suppressed -- "
        "read from the published chat_template.jinja 2026-09-06: with "
        "add_generation_prompt it emits a closed '<think>\\n\\n</think>' "
        "envelope when enable_thinking is false and an OPEN '<think>' "
        "otherwise, so chat_template_kwargs must reach every generate call "
        "or the model is forced to reason (see test_chat_template_kwargs_wired). "
        "Two shards, 9,319,828,096 bytes. Finished episodes exist on 8 GB "
        "NVIDIA, 16 GB NVIDIA, and 16 GB Mac.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        # Vision tower is dead weight for the writer. Transformers' own
        # conversion registry already strips this family's prefix
        # (conversion_mapping.py: "qwen3_5_text" -> language_model/model), so
        # OTR supplies no key_mapping of its own here.
        text_only_load="native_text_decoder",
        implied_quant_policy="platform",
    ),
    CuratedModel(
        repo_id="Qwen/Qwen3.8-27B",
        requires_auth=False,
        loader_backend="transformers_multimodal_text_only",
        # WARN, not PASS: it loads and writes, but no episode has shipped on
        # it yet. PASS is reserved for a lane with a published receipt.
        vram_fit_tier="WARN",
        # 18 shards, 55,563,006,776 bytes / 2**30. Disk, not VRAM -- the NF4
        # load is a third of this.
        approx_safetensors_gb=51.75,
        notes="THE BIG-CARD WRITER. Same qwen3_5 architecture as the 4B "
        "row, six times the parameters, and it is here because prose "
        "quality is the only thing it buys. MEASURED on an RTX 5090 "
        "2026-09-21, all three gates: loads under NF4 in 84s at 17.7 GiB "
        "resident (17.8 GiB peak) on a 33.7 GiB card; free-form prose at "
        "22.5 tok/s; LMFE-constrained JSON parsed clean at 27.6 tok/s -- "
        "that last one is the gate that actually fails for most models, so "
        "it is the one worth quoting. About 25 percent slower than "
        "gemma-4-12b-it, which measured 30.7 tok/s median on the same box. "
        "NF4 IS BAKED INTO THE PICK, not a second Quant knob: unquantized "
        "this is 51.75 GiB and no consumer card holds it, so the row owns "
        "the policy rather than letting a widget produce an OOM. Vendor "
        "apple is the one exception and loads full precision, because this "
        "pack does not install bitsandbytes on darwin; the VRAM gate is "
        "what names that miss. "
        "THINKING TEMPLATE, SUPPRESSED -- it emits an OPEN '<think>' by "
        "default, exactly like the 4B, so chat_template_kwargs must reach "
        "every generate call or the writer is forced to reason. "
        "NOT A DEFAULT ANYWHERE. It is selectable in every graph and "
        "selected by none of them; a 51.75 GiB download is a deliberate "
        "choice, never something a first Queue press inherits.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        # The config declares 262144. That is the artifact's ceiling, not a
        # working window: KV cache at that length dwarfs the weights. 8192
        # matches every other production row and is what the prompts use.
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        # Vision tower is dead weight for a writer, and this checkpoint CAN
        # be split -- measured, not assumed: config.text_config.model_type
        # is "qwen3_5_text", the same key the 4B row relies on, so the
        # Transformers conversion registry already strips the prefix and OTR
        # supplies no key_mapping of its own. Checking this was the cheap
        # step skipped on an earlier candidate that then wasted a 22 GB
        # download.
        text_only_load="native_text_decoder",
        implied_quant_policy="bnb_nf4",
    ),
    CuratedModel(
        repo_id="unsloth/Llama-3.2-3B-Instruct",
        requires_auth=False,
        loader_backend="transformers_safetensors",
        vram_fit_tier="WARN",
        # 6,425,499,648 bytes of safetensors = 5.98 GiB. Disk, not VRAM.
        approx_safetensors_gb=6.43,
        notes="THE NO-QUANTIZATION ROW. Exists for hosts where bitsandbytes "
        "is unavailable -- AMD/ROCm above all -- because every other curated "
        "row needs 4-bit to fit 8 GB and NF4 is a compiled-CUDA path. At "
        "3,212,749,824 params it is 5.98 GiB in bf16, so it fits a 7.99 GiB "
        "card UNQUANTIZED with roughly 2 GiB spare, and needs no bitsandbytes "
        "at all. Plain llama architecture, AutoModelForCausalLM, safetensors, "
        "no trust_remote_code. "
        "MIND THE ESTIMATE: _estimate_resident_gb halves approx_safetensors_gb, "
        "which assumes a 4-bit load, so it projects ~3.2 GB while an "
        "unquantized load really costs 5.98 GiB. The projection understates "
        "this row on exactly the hosts it is for. "
        "LICENCE IS NOT PERMISSIVE -- Llama 3.2 Community Licence, see "
        "apple/model-license-unsloth--llama-3.2-3b-instruct.md. Ungated on this "
        "mirror (meta-llama's own repo is gated), verified 2026-09-06. "
        "8 GB speed, memory and episode qualification all pending; no AMD "
        "hardware has run it.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="community",
        license_audit_status="research_lane",
    ),
    CuratedModel(
        repo_id="mistralai/Mistral-Nemo-Instruct-2407",
        # 2026-08-25: was True. The Hugging Face API reports `"gated": false`
        # for this repo -- the flag was demanding an HF_TOKEN for a model that
        # downloads freely, so a fresh install with no token hit
        # GatedModelError on the DEFAULT row and never reached the writer.
        # No curated row is gated (operator, 2026-11-20).
        requires_auth=False,
        loader_backend="transformers_safetensors",
        vram_fit_tier="PASS",
        approx_safetensors_gb=24.0,
        notes="Audio C7 regression baseline -- soak-tested. Default for both "
        "slots. Effective context window raised to 16384 (2026-07-19) so the "
        "the local sci-fi 420/720w script pass fits; short legs are unaffected "
        "(they never reached the 8192 output-budget clamp) so C7 audio "
        "byte-identity holds.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=16384,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
    ),
    CuratedModel(
        repo_id="google/gemma-4-E2B-it",
        # 2026-08-25: was True. Gemma 4 is Apache-2.0 and UNGATED, unlike
        # Gemma 2/3 -- the HF API reports `"gated": false`. This flag was the
        # likeliest silent failure on a fresh 8 GB install, because the small
        # writer rows an 8 GB card must use were all refusing without a token.
        requires_auth=False,
        loader_backend="transformers_multimodal_text_only",
        vram_fit_tier="PASS",
        approx_safetensors_gb=6.0,
        notes="Multimodal architecture (matformer / Gemma-3n family) used "
        "in text-only mode. Compact technical-slot option. Of its 2011 "
        "checkpoint tensors only 600 are the text decoder; 1410 are audio and "
        "vision towers the writer never executes, which is why this row loads "
        "the native text decoder (PBUG-20260906-07).",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        text_only_load="native_text_decoder",
    ),
    CuratedModel(
        repo_id="google/gemma-4-E4B-it",
        # 2026-08-25: was True. Gemma 4 is Apache-2.0 and UNGATED
        # (HF API: `"gated": false`). See the E2B row above.
        requires_auth=False,
        loader_backend="transformers_multimodal_text_only",
        vram_fit_tier="PASS",
        approx_safetensors_gb=9.0,
        notes="Slightly larger technical option, same backend.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
    ),
    CuratedModel(
        repo_id="google/gemma-4-12b-it",
        requires_auth=False,
        loader_backend="transformers_multimodal_text_only",
        vram_fit_tier="PASS",
        approx_safetensors_gb=23.9,
        notes="Official Gemma4Unified in-process Transformers text lane "
        "(transformers>=5.10.4). Fully offline from the canonical HF cache; "
        "NF4 measured at 7.15 GiB allocated / 7.29 GiB peak on the 16 GB "
        "RTX 5080, including coherent prose and LMFE-constrained JSON. The "
        "only Gemma 4 12B: NF4 is baked into the pick, not a second Quant "
        "knob. Vendor apple loads full precision, because this pack does "
        "not install bitsandbytes on darwin. AMD keeps NF4. No full / "
        "NVFP4 twin. No LoRA, Ollama, sidecar, or port.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        implied_quant_policy="bnb_nf4",
    ),
    CuratedModel(
        # Plan row 0n (2026-09-26): Gemma 4 E2B as ComfyUI's own text model --
        # Comfy-Org's int8_convrot file, loaded by the stock CLIP loader and run
        # by ComfyUI's generate loop. A virtual id: there is no transformers
        # snapshot, the weight is one text-encoder file pinned in
        # _otr_visual_assets._PINNED_SOURCES, and the HF E2B row above stays a
        # separate, unchanged choice. DEFAULT_LLM since 2026-09-26: every NVIDIA
        # workflow and the canonical select it.
        repo_id="comfy_native:gemma4-e2b-it-int8-convrot",
        requires_auth=False,
        loader_backend="comfy_textgen",
        # PASS on proof: canonical episodes in obs on the 8 GB RTX 4060
        # (clink_bone_20260926_175812, 5.1 GB peak) and the RTX 5080
        # (knot_midnight_20260926_180140).
        vram_fit_tier="PASS",
        # 5,199,997,904 bytes / 2**30. Disk, not VRAM.
        approx_safetensors_gb=4.84,
        notes="Gemma 4 E2B run by ComfyUI itself: Comfy-Org's "
        "gemma4_e2b_it_int8_convrot text encoder in the stock CLIP loader, "
        "generating through ComfyUI's own loop, so ComfyUI loads and unloads "
        "it like any other model. Measured 2026-09-26: 82-125 tok/s on the "
        "RTX 5080 and a 5.1 GB peak on the 8 GB RTX 4060. The weight is "
        "already int8, so there is no Quant choice. Works inside ComfyUI "
        "only; a standalone script that loads through transformers cannot "
        "use it.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        # The working cap. ComfyUI allocates the KV cache up front for
        # prompt + budget, so this bounds memory, not just length.
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        provider="comfy_native",
        implied_quant_policy="none",
        # The Hugging Face repo that holds the one file this row loads (its
        # licence audit is apple/model-license-comfy-org--gemma-4.md). Not a
        # transformers snapshot: nothing snapshot-downloads it.
        hf_repo_id="Comfy-Org/gemma-4",
    ),
    # The two larger Comfy-native Gemma 4 writers, from the same Comfy-Org repo
    # and revision, run by the same adapter. Added 2026-09-26 so the 16 GB and
    # 24 GB writer choice can be measured; WARN until an episode is proven on
    # each, and no workflow selects either.
    CuratedModel(
        repo_id="comfy_native:gemma4-e4b-it-int8-convrot",
        requires_auth=False,
        loader_backend="comfy_textgen",
        vram_fit_tier="WARN",
        # 8,090,965,702 bytes / 2**30. Disk, not VRAM.
        approx_safetensors_gb=7.54,
        notes="Gemma 4 E4B run by ComfyUI itself: Comfy-Org's "
        "gemma4_e4b_it_int8_convrot text encoder in the stock CLIP loader, "
        "generating through ComfyUI's own loop. Already int8, no Quant choice. "
        "Works inside ComfyUI only.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        provider="comfy_native",
        implied_quant_policy="none",
        hf_repo_id="Comfy-Org/gemma-4",
    ),
    CuratedModel(
        repo_id="comfy_native:gemma4-12b-int8-convrot",
        requires_auth=False,
        loader_backend="comfy_textgen",
        # PASS on proof: dead_wire_20260926_184325 (otr_16gb_low, RTX 5080),
        # ~41 tok/s steady, ~13.5 GB machine-wide peak. The 16 and 24 GB NVIDIA
        # workflows' writer since 2026-09-26.
        vram_fit_tier="PASS",
        # 12,055,234,634 bytes / 2**30. Disk, not VRAM.
        approx_safetensors_gb=11.23,
        notes="Gemma 4 12B run by ComfyUI itself: Comfy-Org's "
        "gemma4_12b_int8_convrot text encoder (ComfyUI's Gemma4 Unified "
        "class) in the stock CLIP loader, generating through ComfyUI's own "
        "loop. Already int8, no Quant choice. Works inside ComfyUI only.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=8192,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        provider="comfy_native",
        implied_quant_policy="none",
        hf_repo_id="Comfy-Org/gemma-4",
    ),
    CuratedModel(
        # Qwen4-35B-A3B run by SmallTide (2026-12-30): a virtual id, because the
        # weights are files another program reads, not a transformers snapshot.
        # What is downloaded, and from which commit, is pinned in
        # _otr_smalltide_install.
        repo_id=QWEN4_LLM,
        requires_auth=False,
        loader_backend="smalltide_http",
        # PASS on proof: impunity_claim_20261230_185044 (otr_16gb_low, three acts,
        # RTX 5080, 64 GB of system memory). On its own it measured 10.9 GiB of
        # video memory, 11.6 GiB of system memory, 118 tok/s and a 15 s start.
        vram_fit_tier="PASS",
        # The two model repositories, 47,710,773,520 bytes / 2**30. Disk, not
        # VRAM: most of the experts stay in system memory and on disk.
        approx_safetensors_gb=44.43,
        notes="Qwen4-35B-A3B, a 35B mixture of experts at 4 bits (NVFP4) with "
        "its DFlash 2 draft model, run by SmallTide -- a separate MIT program "
        "this pack downloads once, starts on 127.0.0.1 for the script and stops "
        "before the voices and pictures. Thinking off. Needs Windows x64, an "
        "NVIDIA RTX 30 series or newer card and about 66 GB of disk. SmallTide "
        "sizes its own memory, so there is no Quant choice, and it has no min_p.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        # _otr_smalltide_backend.WORKING_CONTEXT_CAP: the server's 32,768 less a
        # margin for the two sides counting tokens differently.
        context_window=32512,
        license="apache_2_0",
        license_audit_status="mit_equivalent",
        provider="smalltide",
        implied_quant_policy="none",
        hf_repo_id="RadixArk/Qwen4-35B-A3B-NVFP4",
    ),
    CuratedModel(
        # The same model on a 24 GB Mac (2026-12-30), run by oMLX. A virtual id for
        # the same reason; its files are pinned in _otr_omlx_backend.
        repo_id=QWEN4_MAC_LLM,
        requires_auth=False,
        loader_backend="omlx_http",
        # PASS: a three-act episode was published on a 24 GB M6 Mac mini
        # (2026-12-31). It measured 15 GB of memory and 40 to 45 tok/s there.
        vram_fit_tier="PASS",
        # The weights, 23,680,867,223 bytes / 2**30. The 8.7 GB of n-gram tables in
        # them are read from the disk, never held in memory.
        approx_safetensors_gb=22.05,
        notes="Qwen4-35B-A3B, a 35B mixture of experts, in Omko's MLX build for Macs "
        "with 24 GB of memory. Run by oMLX, a free program you install once "
        "(brew install omlx); this pack downloads the model, starts its own oMLX on "
        "127.0.0.1 for the script and stops it before the voices and pictures. "
        "Thinking off. Apple Silicon only. No Quant choice.",
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        # _otr_omlx_backend.WORKING_CONTEXT_CAP.
        context_window=20224,
        # The Omko Open Model License 1.0: free, commercial use included, below 10
        # million US dollars of yearly revenue.
        license="community",
        license_audit_status="research_lane",
        provider="omlx",
        implied_quant_policy="none",
        hf_repo_id="omko-ai/Qwen4-35B-A3B-AppleSilicon-24GB-MLX",
    ),
    # A dropdown row is a promise the model will load. See
    # apple/LLM_PREFLIGHT.md for the seven gates a new row must clear. WARN is
    # information, not an automatic rip (operator 2026-09-06); ripping a row
    # is an explicit decision.
    # NO GATED ROWS (operator, 2026-11-20: "no gated models"). Every local row
    # must download with no Hugging Face account; google/gemma-2-2b-it, the one
    # gated row, was removed for that. tests/test_no_gated_writers.py holds it.
    # No otr_1940s_v1 period row is curated at present. The period-routing
    # surface (otr_1940s_v1 profile, GPTQ-int4 backend, _otr_period_prompts)
    # stays parked for a future period model; see the ROADMAP period-model
    # strategy section.
)


def _openrouter_virtual_rows() -> tuple[CuratedModel, ...]:
    """The two virtual OpenRouter rows -- always in the writer dropdown.

    Shipping Comfy Cloud graphs pin ``comfy:slot-a|b``. OpenRouter handles
    stay in the writer dropdown on those graphs too -- the picker is not
    stripped -- so a canvas that stores ``openrouter:slot-a|b`` must still
    load without OPENROUTER_API_KEY. The pick is the enable, same as Comfy
    Credits: generate() / backend.load() still fail closed without a key.
    These carry loader_backend='openrouter_http',
    vram_fit_tier='PASS', approx_safetensors_gb=0.0, context_window=8192,
    provider='openrouter'. The real model slug lives in the slot picker /
    env; only the named handle appears here, never the slug. The rows join
    the curated set so validate_model_id Path 1 admits 'openrouter:slot-a|b'
    with NO validator surgery."""
    try:
        from . import _otr_openrouter_backend as _orb
    except Exception:  # noqa: BLE001 -- a backend import hiccup must never break the catalog
        return ()
    common = dict(
        requires_auth=False,
        loader_backend="openrouter_http",
        vram_fit_tier="PASS",
        approx_safetensors_gb=0.0,
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=_orb.DEFAULT_CONTEXT_WINDOW,
        license="gated_terms",
        license_audit_status="research_lane",
        provider="openrouter",
    )
    return (
        CuratedModel(
            repo_id=_orb.SLOT_A_ID,
            notes="OpenRouter remote model A (opt-in, default-off). Binds "
            "to OPENROUTER_MODEL_A; zero local VRAM. See "
            "https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
            "main/apple/openrouter-setup.md.",
            **common,
        ),
        CuratedModel(
            repo_id=_orb.SLOT_B_ID,
            notes="OpenRouter remote model B (opt-in, default-off). Binds "
            "to OPENROUTER_MODEL_B; zero local VRAM. See "
            "https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
            "main/apple/openrouter-setup.md.",
            **common,
        ),
    )


def _comfy_virtual_rows() -> tuple[CuratedModel, ...]:
    """The two virtual Comfy Credits rows -- always in the writer dropdown.

    Cloud shipping graphs pin ``comfy:slot-a|b`` plus catalog slugs
    (cheap cloud: Sonnet 5 creative / Luna technical; deluxe: Sol
    creative / Luna technical). Sonnet 5, Luna, GPT-5.5 and Sol stay on
    the Comfy slot combo of every graph, including canonical, whose
    saved default remains the enable-sentinel. A saved graph that stores
    those values must load on Comfy Cloud, which does not set
    OTR_ENABLE_COMFY_CREDITS. The pick is the enable, same as partner video
    engines: generate() still fails closed without a Comfy API key. These carry
    loader_backend='comfy_credits_http', provider='comfy_credits',
    approx_safetensors_gb=0.0; the real catalog slug resolves behind the
    scenes (the comfy slot pickers / recommended default). The rows join the
    curated set so validate_model_id Path 1 admits 'comfy:slot-a|b' with NO
    validator surgery."""
    try:
        from . import _otr_comfy_backend as _occ
    except Exception:  # noqa: BLE001 -- a backend import hiccup must never break the catalog
        return ()
    common = dict(
        requires_auth=False,
        loader_backend="comfy_credits_http",
        vram_fit_tier="PASS",
        approx_safetensors_gb=0.0,
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=_occ.DEFAULT_CONTEXT_WINDOW,
        license="gated_terms",
        license_audit_status="research_lane",
        provider="comfy_credits",
    )
    return (
        CuratedModel(
            repo_id=_occ.SLOT_A_ID,
            notes="Comfy Credits remote model A (opt-in, default-off). "
            "Credit-billed via ComfyUI's partner-node proxy; zero local "
            "VRAM. See https://github.com/jbrick2070/ComfyUI-OldTimeRadio/"
            "blob/main/apple/comfy-credits-setup.md.",
            **common,
        ),
        CuratedModel(
            repo_id=_occ.SLOT_B_ID,
            notes="Comfy Credits remote model B (opt-in, default-off). "
            "Credit-billed via ComfyUI's partner-node proxy; zero local "
            "VRAM. See https://github.com/jbrick2070/ComfyUI-OldTimeRadio/"
            "blob/main/apple/comfy-credits-setup.md.",
            **common,
        ),
    )


def _google_api_virtual_rows() -> tuple[CuratedModel, ...]:
    """The two virtual Google API rows -- always in the writer dropdown.

    They were listed only when a key was configured until 2026-09-25, when
    the Google lane began shipping as a workflow (`otr_google_still`): a
    saved graph that stores ``google_api:slot-a|b`` must load on a machine
    with no key, exactly as the OpenRouter and Comfy Credits handles do.
    The pick is the enable; the call still fails closed without a key
    (`client.resolve_api_key` raises GoogleAPIKeyMissingError naming where
    a key goes). They target the Gemini API / Interactions surface; the key
    is read at call time, never at import time."""
    try:
        from ._otr_google_api import models as _gai
    except Exception:  # noqa: BLE001 -- catalog import must stay robust
        return ()
    common = dict(
        requires_auth=False,
        loader_backend=_gai.GOOGLE_API_BACKEND_KEY,
        vram_fit_tier="PASS",
        approx_safetensors_gb=0.0,
        prompt_profile="modern",
        chat_template_kind="transformers_default",
        stop_tokens=(),
        context_window=_gai.DEFAULT_CONTEXT_WINDOW,
        license="gated_terms",
        license_audit_status="research_lane",
        provider=_gai.GOOGLE_API_PROVIDER,
    )
    return (
        CuratedModel(
            repo_id=_gai.GOOGLE_API_SLOT_A_ID,
            notes="Google Gemini API remote model A (own-key, zero local VRAM). "
            "Concrete model comes from google_api_slot_a_model.",
            **common,
        ),
        CuratedModel(
            repo_id=_gai.GOOGLE_API_SLOT_B_ID,
            notes="Google Gemini API remote model B (own-key, zero local VRAM). "
            "Concrete model comes from google_api_slot_b_model.",
            **common,
        ),
    )


def _active_curated_models() -> tuple[CuratedModel, ...]:
    """CURATED_LLM_MODELS plus HTTP virtual rows that the writer dropdown
    should list. Comfy Credits, OpenRouter and Google API handles are
    always present so a saved cloud graph loads without its key.

    Consumers that should surface HTTP lanes when enabled (the dropdown
    builder + validate_model_id Path 1 via _by_repo_id) read THIS.
    Static license/audit tests iterate CURATED_LLM_MODELS directly, so
    the virtual rows never reach them, and GATED_CURATED_MODELS stays
    keyed off the real gated set."""
    return (
        CURATED_LLM_MODELS
        + _openrouter_virtual_rows()
        + _comfy_virtual_rows()
        + _google_api_virtual_rows()
    )


def _by_repo_id() -> dict[str, CuratedModel]:
    mapping = {m.repo_id: m for m in _active_curated_models()}
    qwen = mapping.get(QWEN_LLM)
    if qwen is not None:
        mapping[DEFAULT_LLM_NF4] = qwen
    return mapping


def _canonical_qwen_id(model_id: str) -> str:
    """Retired ``:nf4`` spelling maps onto the one Qwen row."""
    bare = _strip_label_suffix(model_id) if isinstance(model_id, str) else ""
    if bare == DEFAULT_LLM_NF4:
        return QWEN_LLM
    return bare


#: EACH LOCAL WRITER MODEL SAMPLES AT ITS MAKER'S OWN BASELINE (operator
#: 2026-09-25: "find the canonical temp baseline for each model and that's
#: it"). ONE preset map for every model (a creativity dial) ran Qwen3 hotter
#: and Gemma 4 cooler than their makers intend, and Mistral-Nemo at more than
#: double its card's value (measured 2026-09-25).
#: (temperature, top_p, top_k); None means "the maker publishes none, do not
#: send the key". Keyed by the CANONICAL id, so a quant twin row resolves to
#: its base model through `_canonical_qwen_id` / `hf_weights_id` instead of
#: carrying a copy that could drift. presence_penalty (Qwen's card) is not a
#: transformers generate() argument and is recorded here in the comment only.
SAMPLING_BASELINES = {
    # model card, instruct (non-thinking) general; the repo has no
    # generation_config.json. Card also lists presence_penalty 1.5.
    "Qwen/Qwen3.5-4B": (0.7, 0.8, 20),
    "Qwen/Qwen3.8-27B": (1.0, 0.95, 20),             # generation_config.json
    "google/gemma-4-E2B-it": (1.0, 0.95, 64),        # generation_config.json
    "google/gemma-4-E4B-it": (1.0, 0.95, 64),        # generation_config.json
    "google/gemma-4-12b-it": (1.0, 0.95, 64),        # generation_config.json
    "unsloth/Llama-3.2-3B-Instruct": (0.6, 0.9, None),  # generation_config.json
    # generation_config.json has no sampling keys; the card's own examples use
    # temperature 0.35.
    "mistralai/Mistral-Nemo-Instruct-2407": (0.35, None, None),
    # The same weights families as the google/gemma-4-* rows, run by ComfyUI.
    "comfy_native:gemma4-e2b-it-int8-convrot": (1.0, 0.95, 64),
    "comfy_native:gemma4-e4b-it-int8-convrot": (1.0, 0.95, 64),
    "comfy_native:gemma4-12b-int8-convrot": (1.0, 0.95, 64),
    # generation_config.json says temperature 1.0, top_p 0.95, top_k 20, and the
    # maker publishes nothing separate for thinking off, which is how it runs
    # here. 0.7 is what it was measured at (2026-12-30: a blind reading of three
    # stories, all three preferred over Mistral 5 Nano).
    QWEN4_LLM: (0.7, 0.95, 20),
    QWEN4_MAC_LLM: (0.7, 0.95, 20),
}

#: Providers that run on this machine. Everything else is a cloud slot.
LOCAL_PROVIDERS = frozenset({"local", "comfy_native", "smalltide", "omlx"})

#: A local model with no published baseline (a model found in the cache that
#: the catalog does not curate). The "balanced"
#: preset, so it still SAMPLES: a model left greedy flattens dialogue.
SAMPLING_FALLBACK = (0.85, 0.95, None)


def sampling_baseline(model_id: str):
    """``(temperature, top_p, top_k)`` for a LOCAL writer model, or ``None``
    for a cloud slot, whose provider applies the model's own default when no
    sampling key is sent."""
    bare = _canonical_qwen_id(model_id) if isinstance(model_id, str) else ""
    row = _by_repo_id().get(bare)
    if row is not None and getattr(row, "provider", "local") not in LOCAL_PROVIDERS:
        return None
    return (SAMPLING_BASELINES.get(bare)
            or SAMPLING_BASELINES.get(hf_weights_id(bare))
            or SAMPLING_FALLBACK)


def hf_weights_id(model_id: str) -> str:
    """The Hugging Face repo that actually holds this pick's snapshot."""
    if not isinstance(model_id, str) or not model_id.strip():
        return ""
    bare = _canonical_qwen_id(model_id)
    row = _by_repo_id().get(bare)
    if row is None:
        return bare
    named = (getattr(row, "hf_repo_id", "") or "").strip()
    return named or row.repo_id


def _implied_quant_twins(model_id: str) -> tuple:
    """Curated local rows that share weights and each own a Quant."""
    bare = _strip_label_suffix(model_id) if isinstance(model_id, str) else ""
    if not bare:
        return ()
    weights = hf_weights_id(bare)
    return tuple(
        m for m in _active_curated_models()
        if getattr(m, "provider", "local") == "local"
        and hf_weights_id(m.repo_id) == weights
        and (getattr(m, "implied_quant_policy", "") or "")
    )


def resolve_pick_for_quant(model_id: str, quant_policy: str) -> str:
    """When a family has implied-quant twins, return the twin matching Quant.

    Profiles still store the family id ``Qwen/Qwen3.5-4B`` plus a separate
    ``quant_policy``. The applier composes those two fields into one pick.
    A Gemma, Llama, cache-discovered CausalLM, or cloud slot that is not
    part of a twin family is returned unchanged.
    """
    bare = _strip_label_suffix(model_id) if isinstance(model_id, str) else ""
    if not bare or not quant_policy:
        return bare
    twins = _implied_quant_twins(bare)
    if not twins:
        return bare
    for m in twins:
        if m.implied_quant_policy == quant_policy:
            return m.repo_id
    return bare


def effective_quant_policy(
    model_id: str, quant_policy: str, *, device: str = "", vendor: str = "",
) -> str:
    """Quant the pick actually loads.

    Qwen 4B is one COMBO identity: NVIDIA -> NF4, Mac/CPU/AMD -> full.
    A row whose implied policy is ``bnb_nf4`` or ``bnb_8bit`` (Gemma 4 12B,
    Qwen 27B) bakes that policy. Vendor ``apple`` is the exception and
    loads full precision: ``requirements.txt`` excludes bitsandbytes on
    darwin, so a baked NF4 policy hard-fails at import on a stock Mac.
    AMD keeps the baked NF4 policy. bitsandbytes 0.49.2 and 0.50.2 both
    mark QLoRA 4-bit supported on ROCm for gfx1201, the outside tester's
    R9700. The pack floor is ``bitsandbytes>=0.42.0`` off darwin.
    A leftover Quant widget is ignored.

    ``vendor`` (``device_options.vendor()``: "nvidia"/"amd"/"apple"/"cpu"/
    "unknown") is the correct signal -- ROCm reports ``device="cuda"`` to
    torch too, so the ``device``-string heuristic below baked NF4 onto an
    AMD box for platform rows. A caller that cannot supply ``vendor``, or
    whose host reports "unknown" (no GPU detected at all, e.g. this test
    suite's ``CUDA_VISIBLE_DEVICES=''``), keeps a ``bnb_*`` implied policy
    and degrades to that heuristic for a platform row. "unknown" is never
    treated as confirmed not-NVIDIA.
    """
    widget = str(quant_policy or "")
    if not isinstance(model_id, str) or not model_id:
        return widget
    row = _by_repo_id().get(_canonical_qwen_id(model_id))
    implied = getattr(row, "implied_quant_policy", "") or ""
    if implied == "platform":
        if vendor and vendor != "unknown":
            return "bnb_nf4" if vendor == "nvidia" else "none"
        return (
            "bnb_nf4"
            if str(device or "").lower().startswith("cuda")
            else "none"
        )
    # Apple only. AMD and CPU stay on the implied bnb policy: current
    # bitsandbytes documents QLoRA 4-bit for both. Empty and "unknown"
    # stay too -- the suite reports "unknown".
    if implied.startswith("bnb_") and vendor == "apple":
        return "none"
    if implied:
        return implied
    return widget


def quant_pick_mismatch(model_id: str, quant_policy: str) -> str | None:
    """Always None: implied-quant picks bake Quant instead of crashing.

    Kept as the request_slot / load_llm seam so a future family can fail
    loud again without rewiring callers.
    """
    return None


def text_only_load_mode(model_id: str) -> str:
    """``"native_text_decoder"`` or ``"composite"`` for a selected model id.

    Accepts a label badged by an older version as well as a bare repo id -- a
    graph saved before 2026-10-14 stores ``'google/gemma-4-E2B-it (3.0 GB)'``,
    so an exact-match lookup on the raw widget value would quietly miss and
    fall back to the composite path.

    An id with NO curated row returns ``"composite"``: an uncurated local
    cache hit keeps loading exactly as it does today. This is the loader's
    single source of truth for the question, so the decision lives with the
    row's other honesty fields rather than in an id ladder inside the loader.
    """
    row = _by_repo_id().get(_strip_label_suffix(model_id))
    return getattr(row, "text_only_load", "composite") or "composite"


GATED_CURATED_MODELS: frozenset[str] = frozenset(
    m.repo_id for m in CURATED_LLM_MODELS if m.requires_auth
)


# ---------------------------------------------------------------------------
# Local HF cache scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScanResult:
    """One entry from a local HF cache walk."""

    repo_id: str
    on_disk: bool
    snapshot_path: str | None
    advertised_context: int | None  # max_position_embeddings (or fallback)


def _hf_hub_root() -> Path | None:
    """Resolve the HuggingFace hub cache root the SAME way huggingface_hub
    (and therefore the transformers model loader) does, so the dropdown's
    "downloaded" state can never disagree with where weights actually
    resolve at load time.

    Precedence mirrors huggingface_hub.constants (HF_HUB_CACHE wins, then
    the legacy alias, then HF_HOME/hub, then the library default):
        1. HF_HUB_CACHE env            -- modern canonical override (full path)
        2. HUGGINGFACE_HUB_CACHE env   -- legacy alias (full path)
        3. HF_HOME env + "/hub"        -- OTR's shared-root convention
        4. ~/.cache/huggingface/hub    -- library default

    Read live from os.environ (no import-time cached constant) so the
    resolver reflects the process env at call time and stays monkeypatch-
    testable. HF_HUB_CACHE must be honored: the box sets it (the var
    huggingface_hub honors), and a resolver that read only HF_HOME + the
    legacy HUGGINGFACE_HUB_CACHE would silently fall through to the stale
    ~/.cache default and mislabel on-disk models NOT DOWNLOADED.
    """
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = otr_env.get(var)
        if val:
            root = Path(val)
            if root.is_dir():
                return root
    hf_home = otr_env.get("HF_HOME")
    if hf_home:
        root = Path(hf_home) / "hub"
        if root.is_dir():
            return root
    default = Path.home() / ".cache" / "huggingface" / "hub"
    if default.is_dir():
        return default
    return None


def _parse_repo_dir_name(name: str) -> str | None:
    """Convert "models--mistralai--Mistral-Nemo-Instruct-2407" to
    "mistralai/Mistral-Nemo-Instruct-2407". Returns None on non-match."""
    if not name.startswith("models--"):
        return None
    rest = name[len("models--") :]
    if "--" not in rest:
        return None
    org, _, repo = rest.partition("--")
    if not org or not repo:
        return None
    return f"{org}/{repo}"


def read_native_context(config: Any) -> int | None:
    """Read the decoder's actual capacity without changing its configuration."""
    def field(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    nested = field(config, "text_config")
    for owner in (nested, config):
        if owner is None:
            continue
        for key in ("max_position_embeddings", "n_positions", "n_ctx"):
            value = field(owner, key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def _read_advertised_context(snapshot_path: Path) -> int | None:
    """Read native decoder capacity from this exact snapshot, if available."""
    try:
        import json
        with (snapshot_path / "config.json").open("r", encoding="utf-8") as handle:
            return read_native_context(json.load(handle))
    except (OSError, ValueError, TypeError):
        return None


def _snapshot_is_causal_lm(snapshot_path: str | None) -> bool:
    """True only if the snapshot's config.json declares a decoder-only
    causal-LM architecture (an `architectures` entry ending in
    `ForCausalLM`).

    The HF hub cache is shared by every model type OTR pulls -- writer
    LLMs, FLUX, LTX-Video, Depth-Anything all resolve into the same
    HF_HOME/hub. A bare directory walk cannot tell a story-writer LLM
    from a diffusion or vision checkpoint, so the non-curated dropdown
    discovery path uses this gate to admit only text-generation models.

    Diffusion pipelines (FLUX, LTX-Video) ship a model_index.json and
    carry no root config.json, so they fail the `is_file` check.
    Vision / depth transformers models carry a root config.json whose
    `architectures` is not `*ForCausalLM`. Both are excluded. Returns
    False on a missing path or any read failure -- fail closed, since
    the curated set is added to the dropdown unconditionally and never
    depends on this gate.
    """
    if not snapshot_path:
        return False
    cfg = Path(snapshot_path) / "config.json"
    if not cfg.is_file():
        return False
    try:
        import json

        with cfg.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    archs = data.get("architectures")
    if not isinstance(archs, list):
        return False
    return any(isinstance(a, str) and a.endswith("ForCausalLM") for a in archs)


# Weight-file suffixes that mark a materialized (loadable) transformers
# snapshot. A config-only snapshot -- config.json present but no weight
# blob -- is on the HF layout but NOT usable: the loader would re-download
# or fail. Detection must distinguish "config present" from "fully
# materialized + usable" (HF snapshots are symlink farms into ../../blobs;
# a metadata-only pull lands config.json with no weight symlink at all).
_WEIGHT_SUFFIXES = (".safetensors", ".bin")

# A SHARDED repo publishes one of these alongside its shards; its ``weight_map``
# names every shard the load needs. See _snapshot_has_weights.
_WEIGHT_INDEX_NAMES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def _safe_snapshot_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _shards_named_by_index(snapshot_path: Path) -> set[str] | None:
    """Shard filenames a sharded repo's index declares, or None if unsharded.

    Returns an EMPTY set for an index that exists but cannot be read or names
    nothing -- the caller treats that as incomplete (fail closed), because a
    corrupt index is itself evidence of a half-finished pull.
    """
    for index_name in _WEIGHT_INDEX_NAMES:
        index_path = snapshot_path / index_name
        try:
            if not index_path.is_file():
                continue
            import json as _json
            weight_map = _json.loads(
                index_path.read_text(encoding="utf-8")
            ).get("weight_map")
        except (OSError, ValueError, AttributeError):
            return set()  # present but unreadable -> incomplete, fail closed
        if not isinstance(weight_map, dict) or not weight_map:
            return set()
        return {
            str(name) for name in weight_map.values() if isinstance(name, str)
        }
    return None


def _snapshot_has_weights(snapshot_path: Path) -> bool:
    """True iff `snapshot_path` holds a COMPLETE materialized weight set.

    Follows HF symlinks: a snapshot weight entry is a symlink into
    ``../../blobs/<sha>``; ``stat().st_size`` resolves through the link to
    the real blob size, so a present-but-unmaterialized (broken/absent)
    link never counts. Returns False on any read error -- fail closed.

    SHARD COMPLETENESS IS PART OF "HAS WEIGHTS" (2026-09-06). Returning True
    on the FIRST nonzero weight file would be wrong for every multi-shard repo
    -- and the rows an 8 GB card must consider are multi-shard
    (Qwen/Qwen3.5-4B is 9,319,828,096 bytes over two shards, well past HF's
    5 GB default shard size). A first download interrupted after shard 1
    lands -- an operator cancel, a dropped connection, a ComfyUI restart, all
    of which happened during this campaign -- leaves one shard materialized.
    That would make ``on_disk`` True, which makes ``auto_download_if_missing``
    short-circuit the download, and ``load_llm`` has no network fallback: the
    repo would then fail to load on every subsequent attempt with no way back
    except manually clearing the cache. A partially downloaded model is NOT
    on disk, and saying so costs nothing but a re-download.
    """
    declared = _shards_named_by_index(snapshot_path)
    if declared is not None:
        if not declared:
            return False  # index present but unusable -> incomplete
        for shard_name in declared:
            shard = snapshot_path / shard_name
            try:
                if shard.stat().st_size <= 0:  # follows symlink to the blob
                    return False
            except OSError:
                return False  # missing / broken symlink -> shard not present
        return True
    try:
        for child in snapshot_path.iterdir():
            if child.suffix.lower() not in _WEIGHT_SUFFIXES:
                continue
            try:
                if child.stat().st_size > 0:  # follows symlink to the blob
                    return True
            except OSError:
                continue  # broken symlink / unresolved blob -> not materialized
    except OSError:
        return False
    return False


def scan_local_llm_cache(
    hub_root: Path | None = None,
    llm_roots: list[Path] | None = None,
) -> list[ScanResult]:
    """Every writer model on disk, one ScanResult per repo. Offline-only.

    TWO LAYOUTS, ONE ANSWER (2026-09-25). A COMPLETE folder in ComfyUI's `LLM`
    category (`_otr_llm_folder`, real files, where new downloads go) wins. For
    any other repo the hub cache answers exactly as before -- including a repo
    whose `LLM` folder is still half-downloaded while a complete hub copy
    exists, so an interrupted new download never hides a working old one.
    Nothing is migrated or deleted.

    `hub_root` / `llm_roots` overrides let tests point at fixture directories.
    """
    plain_complete: dict[str, ScanResult] = {}
    plain_partial: dict[str, ScanResult] = {}
    for repo_id, folder, complete in _LLM.scan_plain_models(llm_roots):
        if complete:
            plain_complete[repo_id] = ScanResult(
                repo_id, True, str(folder), _read_advertised_context(folder))
        else:
            plain_partial[repo_id] = ScanResult(repo_id, False, str(folder), None)
    hub = _scan_hub_cache(hub_root)
    out: list[ScanResult] = list(plain_complete.values())
    for result in hub:
        if result.repo_id in plain_complete:
            continue
        if result.on_disk or result.repo_id not in plain_partial:
            plain_partial.pop(result.repo_id, None)
            out.append(result)
    out.extend(plain_partial.values())
    return sorted(out, key=lambda r: r.repo_id)


def _scan_hub_cache(hub_root: Path | None = None) -> list[ScanResult]:
    """Walk HF_HOME/hub/models--*/snapshots/* and return one ScanResult
    per resolved snapshot. Offline-only -- no HF API calls."""
    root = hub_root if hub_root is not None else _hf_hub_root()
    if root is None or not root.is_dir():
        return []
    out: list[ScanResult] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        repo_id = _parse_repo_dir_name(child.name)
        if repo_id is None:
            continue
        snapshots_dir = child / "snapshots"
        if not snapshots_dir.is_dir():
            out.append(ScanResult(repo_id, False, None, None))
            continue
        snapshot_paths = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
        if not snapshot_paths:
            out.append(ScanResult(repo_id, False, None, None))
            continue
        # Prefer the newest snapshot that actually carries weight blobs, so
        # a config-only (metadata) pull is reported NOT usable even though
        # its snapshot dir exists. Fall back to the newest snapshot overall
        # (on_disk stays False) so callers still get a snapshot_path for
        # diagnostics. HF stores multiple snapshots per repo by commit hash.
        weighted = [p for p in snapshot_paths if _snapshot_has_weights(p)]
        if weighted:
            snapshot = max(weighted, key=_safe_snapshot_mtime)
            on_disk = True
        else:
            snapshot = max(snapshot_paths, key=_safe_snapshot_mtime)
            on_disk = False
        ctx = _read_advertised_context(snapshot)
        out.append(ScanResult(repo_id, on_disk, str(snapshot), ctx))
    return out


# ---------------------------------------------------------------------------
# Dropdown builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DropdownEntry:
    label: str  # what the user sees in the ComfyUI dropdown
    repo_id: str  # canonical id (no suffix)
    on_disk: bool
    curated: bool


def build_dropdown_choices(
    hub_root: Path | None = None,
) -> list[DropdownEntry]:
    """List the curated writer models + remote handles + any
    locally-discovered causal-LM repos.

    Labels are the bare repo id / remote handle -- NO download-state badge.
    The "downloaded" state of an HF-cache model depends on each machine's
    HF cache layout (HF_HOME / HF_HUB_CACHE vary per user and even per
    launch, and can be split across roots), so a "[NOT DOWNLOADED]" /
    "[LOCAL HF]" label can never be reliably correct for every user -- a
    wrong badge is worse than none. A model that is not already cached is
    simply fetched by auto_download_if_missing on first Queue; selection is
    never gated on the badge. `on_disk` is still tracked (it drives the
    recovery hint + the auto-download short-circuit), it just does not
    decorate the visible label.
    """
    scan = {r.repo_id: r for r in scan_local_llm_cache(hub_root=hub_root)}
    entries: list[DropdownEntry] = []
    active = _active_curated_models()
    for m in active:
        provider = getattr(m, "provider", "local")
        if m.repo_id == DEFAULT_LLM_NF4:
            continue
        if provider == "comfy_native":
            # A ComfyUI model file, not an HF snapshot: present when ComfyUI's
            # own folder lookup finds it. Missing is fine -- the queue-time
            # preflight fetches it -- and the row is never hidden.
            on_disk = _native_writer_on_disk(m.repo_id)
        elif provider == "smalltide":
            # Two model folders and a program, installed by the same preflight.
            on_disk = _smalltide_writer_on_disk()
        elif provider == "omlx":
            on_disk = _omlx_writer_on_disk()
        elif provider != "local":
            # Remote lane (OpenRouter / Comfy Credits / Google API): listed
            # so a saved graph's handle stays a live combo choice. generate()
            # still fails closed without the matching key.
            on_disk = True
        else:
            weights = hf_weights_id(m.repo_id)
            on_disk = weights in scan and scan[weights].on_disk
        # The bare id, like ComfyUI's own loaders (operator 2026-10-14): size
        # and fit live in the widget tooltip, so a measurement that moves can
        # never again change the saved value and orphan every saved graph.
        entries.append(DropdownEntry(m.repo_id, m.repo_id, on_disk, curated=True))
    curated_ids = {m.repo_id for m in active}
    for repo_id, result in scan.items():
        if repo_id in curated_ids:
            continue
        if not result.on_disk:
            continue
        # The HF cache mixes every model type OTR downloads, so a non-curated
        # cache hit is not necessarily a text-generation LLM. Admit it only if
        # its config.json declares a `*ForCausalLM` architecture -- keeps
        # diffusion (FLUX, LTX-Video) and vision (Depth-Anything) checkpoints
        # out of the writer picker. Curated rows above are exempt (the
        # explicit writer set). See BUG-LOCAL-257.
        if not _snapshot_is_causal_lm(result.snapshot_path):
            continue
        entries.append(DropdownEntry(repo_id, repo_id, True, curated=False))
    return entries


def _native_writer_on_disk(model_id: str) -> bool:
    """True when ComfyUI's folder lookup finds every weight a Comfy-native
    writer needs. Lazy and guarded: the dropdown is built while INPUT_TYPES
    runs, and outside ComfyUI (tests, scripts) there is no folder table."""
    try:
        try:
            from ._otr_comfy_textgen_backend import native_writer_weights
        except ImportError:  # pragma: no cover -- flat import
            from _otr_comfy_textgen_backend import native_writer_weights  # type: ignore
        import folder_paths
    except Exception:  # noqa: BLE001 -- no ComfyUI here: say not on disk
        return False
    weights = native_writer_weights(model_id)
    try:
        return bool(weights) and all(
            folder_paths.get_full_path(category, token) for category, token in weights)
    except Exception:  # noqa: BLE001 -- an unregistered folder is "not on disk"
        return False


def _smalltide_writer_on_disk() -> bool:
    """True when the Qwen4 writer has nothing left to download. Guarded like
    :func:`_native_writer_on_disk`: the dropdown is built in INPUT_TYPES."""
    try:
        try:
            from ._otr_smalltide_install import on_disk
        except ImportError:  # pragma: no cover -- flat import
            from _otr_smalltide_install import on_disk  # type: ignore
        return on_disk()
    except Exception:  # noqa: BLE001 -- say not on disk; the preflight decides
        return False


def _omlx_writer_on_disk() -> bool:
    """:func:`_smalltide_writer_on_disk` for the Mac's Qwen4 writer."""
    try:
        try:
            from ._otr_omlx_backend import on_disk
        except ImportError:  # pragma: no cover -- flat import
            from _otr_omlx_backend import on_disk  # type: ignore
        return on_disk()
    except Exception:  # noqa: BLE001 -- say not on disk; the preflight decides
        return False


def dropdown_choices(hub_root: Path | None = None) -> list[str]:
    """The bare label list ComfyUI INPUT_TYPES wants for a COMBO widget."""
    return [e.label for e in build_dropdown_choices(hub_root=hub_root)]


def default_llm_option() -> str:
    """The exact COMBO label for :data:`DEFAULT_LLM` -- since 2026-10-14 the
    bare id itself (labels carry no size badge; see :func:`writer_tooltip_table`).

    A saved graph must carry the label the dropdown offers: an unmatched COMBO
    can resolve to index 0, so a graph that SAYS one model silently runs
    another (2026-08-04, both writer widgets rendering red). Callers ask here
    rather than hand-building a label.

    WHY THIS EXISTS (PBUG-20260906-09). A hard-coded label in a test does not
    move when DEFAULT_LLM does, so the test asserts the OLD default is shipped
    -- it pins the drift in place instead of catching it. Deriving the label
    here means one edit to DEFAULT_LLM moves the constant, the shipped graphs'
    checker, and every test at once. Cache-independent: it never scans the HF
    cache, so it answers identically on a cold box and a warm one.
    """
    return DEFAULT_LLM


def default_writer_for_host(vendor: str | None = None) -> str:
    """The writer a fresh node or an empty widget falls back to ON THIS MACHINE.

    :data:`QWEN4_LLM` on a 16 GB NVIDIA card that can run it, like every 16 GB
    workflow (operator 2026-12-30); :data:`DEFAULT_LLM` everywhere else it is
    proven; :data:`QWEN_LLM` on Apple and AMD, where the ComfyUI-native writer has not run yet (operator 2026-09-26:
    the Mac does not change until it is confirmed). Composer QA on c1d071c4
    found a fresh node and an emptied widget on those machines falling back to
    the native writer while their shipped workflows pin Qwen. ``vendor`` is the
    pack's device_options.vendor(); "unknown" and "cpu" keep DEFAULT_LLM."""
    if vendor is None:
        try:
            from ._otr_shared.device_options import vendor as _vendor
        except ImportError:  # pragma: no cover -- flat import
            from _otr_shared.device_options import vendor as _vendor  # type: ignore
        try:
            vendor = _vendor()
        except Exception:  # noqa: BLE001 -- no ComfyUI core: not Apple/AMD as far as we know
            vendor = "unknown"
    if vendor in ("apple", "amd"):
        return QWEN_LLM
    if vendor == "nvidia" and _is_16gb_nvidia_host():
        return QWEN4_LLM
    return DEFAULT_LLM


def _is_16gb_nvidia_host() -> bool:
    """Does the 16 GB NVIDIA default apply here? Never raises: INPUT_TYPES asks."""
    try:
        try:
            from ._otr_smalltide_install import is_16gb_nvidia_host
        except ImportError:  # pragma: no cover -- flat import
            from _otr_smalltide_install import is_16gb_nvidia_host  # type: ignore
        return is_16gb_nvidia_host()
    except Exception:  # noqa: BLE001 -- unreadable: not known to be one
        return False


def fresh_llm_option() -> str:
    """The exact COMBO label a newly dropped writer node should save on this
    machine: the canonical's writer, Qwen4 on a 16 GB NVIDIA card, or Qwen 3.5
    on Apple and AMD -- see :func:`default_writer_for_host`. The bare id, like every
    label since 2026-10-14."""
    return default_writer_for_host()


# ---------------------------------------------------------------------------
# OpenRouter slot-slug picker dropdowns (S1)
# ---------------------------------------------------------------------------
#
# The 2026-06-01 four-dropdown router: creative_writing_model and
# technical_model stay LOCAL + slot-a/b selectors (build_dropdown_choices
# above -- the OpenRouter catalog NEVER appears there). The two pickers
# openrouter_slot_a_model / openrouter_slot_b_model choose the real OpenRouter
# slug from the S0 disk cache (nodes/_otr_openrouter_backend.cached_models()).
# INPUT_TYPES-safe: every tier reads the on-disk cache only, never the network.

OPENROUTER_ENABLE_SENTINEL = "(enable OpenRouter)"
"""Sole choice in a slot picker when remote is disabled. UI-only -- S3
rejects it before backend resolution; it can never resolve as a slug."""

OPENROUTER_EMPTY_CACHE_SENTINEL = "(no OpenRouter models cached -- run refresh_catalog_cache)"
"""Shown when remote is enabled but the catalog cache is missing/empty. The
recommended default is offered alongside so the slot still has a valid pick."""

# There is no "recent" tier: a block drawn from whatever the disk cache
# happened to hold is the opposite of curation -- an uncurated,
# silently-changing block. Discovery lives in OTR_OPENROUTER_FAVORITES, the
# allowlist/provider filters, and the explicit OTR_OPENROUTER_FULL_CATALOG=1
# opt-in.


def _lead_with_sentinel(sentinel: str, choices: list[str]) -> list[str]:
    """Return ``choices`` with ``sentinel`` guaranteed as the FIRST entry,
    de-duplicated. The enable-sentinel is each slot's 'off / use-local' value
    AND its INPUT_TYPES default; it MUST remain a valid choice in EVERY lane
    state. Otherwise a saved workflow that stores the sentinel fails ComfyUI's
    COMBO validation the instant the lane is enabled and the catalog replaces it
    (BUG-LOCAL-400). Leading with it also keeps 'off' the default for a fresh
    node, so enabling a lane never silently defaults a slot to a billable model.
    """
    out = [sentinel]
    for c in choices:
        if c != sentinel:
            out.append(c)
    return out


def _csv_env(name: str) -> list[str]:
    """Parse a comma-separated env var into a stripped, non-empty list.
    Unset / empty -> []."""
    raw = otr_env.get(name)
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _slot_requires_json(slot: str) -> bool:
    """Per-slot structured-output filter. NEVER global: defaults off, so a
    creative model is never hidden from slot A just because slot B needs
    JSON. Reads OTR_OPENROUTER_SLOT_<A|B>_REQUIRE_JSON."""
    var = f"OTR_OPENROUTER_SLOT_{slot.strip().upper()}_REQUIRE_JSON"
    return otr_env.get(var, "0") == "1"


def _is_text_writer_model(m: dict) -> bool:
    """True if a catalog row can serve a WRITER slot: it outputs text and is not
    an image/audio/video generator. The A/B slots drive the LLM writer, so an
    image model like ``google/gemini-3-pro-image`` (which emits a picture or a
    planning monologue, never a usable line) must never appear there.

    TOLERANT of an old cache: a row with no ``output_modalities`` (cached before
    the modality field was captured) is KEPT, so an un-refreshed catalog still
    shows every model rather than going empty. A row is hidden ONLY when we
    positively know its output is non-text (text absent, or image present)."""
    out = m.get("output_modalities")
    if not isinstance(out, list) or not out:
        return True  # unknown -> don't hide (re-run refresh_catalog_cache to populate)
    mods = [str(x).lower() for x in out]
    return ("text" in mods) and ("image" not in mods)


def _filter_catalog_models(models: list[dict], *, slot: str) -> list[dict]:
    """Apply the slot-A/B catalog filters (filters, never a cage). Each is
    independent and unset == no-op:
      * text-output only               -- writer slots hide image/audio/video
                                          generators (OTR_OPENROUTER_ALLOW_NONTEXT=1
                                          to disable); tolerant of an old cache
      * OTR_OPENROUTER_PROVIDER_FILTER -- provider-prefix allowlist (id before '/')
      * OTR_OPENROUTER_MODEL_ALLOWLIST -- exact-id allowlist
      * OTR_OPENROUTER_MODEL_DENYLIST  -- exact-id removal
      * per-slot REQUIRE_JSON          -- keep only supports_json models
    """
    providers = set(_csv_env("OTR_OPENROUTER_PROVIDER_FILTER"))
    allow = set(_csv_env("OTR_OPENROUTER_MODEL_ALLOWLIST"))
    deny = set(_csv_env("OTR_OPENROUTER_MODEL_DENYLIST"))
    require_json = _slot_requires_json(slot)
    text_only = otr_env.get("OTR_OPENROUTER_ALLOW_NONTEXT", "0") != "1"
    out: list[dict] = []
    for m in models:
        mid = m.get("id")
        if not isinstance(mid, str) or not mid:
            continue
        if text_only and not _is_text_writer_model(m):
            continue
        provider = m.get("provider") or (mid.split("/", 1)[0] if "/" in mid else "")
        if providers and provider not in providers:
            continue
        if allow and mid not in allow:
            continue
        if mid in deny:
            continue
        if require_json and not m.get("supports_json"):
            continue
        out.append(m)
    return out


# The CURATED alias set (2026-08-07 curation).
#
# POLICY, in priority order:
#   (a) PREFER `~author/family-latest` routing aliases. They resolve upstream at
#       request time, so a new model in that family is picked up with no edit
#       here and an operator never sees a slug that has gone stale.
#   (b) Carry a CONCRETE id only where a specific version genuinely matters, and
#       record beside it the date it was last verified against live
#       /api/v1/models.
#   (c) NEVER carry a `:free` or promo-priced slug. A `:free` id is a PRICE
#       PROMISE baked into an IDENTIFIER, and price promises expire while
#       identifiers do not -- `tencent/hy3:free` was carried here until its promo
#       ended and the slug stopped resolving. test_openrouter_slug_curation.py
#       enforces this; a comment cannot.
#   (d) Auto-routers are offered as SELECTABLE ENTRIES ONLY -- never as a
#       default (operator, 2026-08-10). Any of them picks a model by criteria
#       we do not control, so one config resolves differently week to week;
#       that is why no router may be a default, and it is not a reason to
#       withhold the choice. See OPENROUTER_CURATED_ROUTERS below for which
#       two, and why only two.
#
#       The operator's budget objection -- "you can't budget against a -latest
#       either." -- is half right, and the
#       measured half matters. A `~latest` alias carries a REAL published price
#       (`~anthropic/claude-opus-latest` = $5/$25 per M on 2026-08-10), so it is
#       discoverable at any moment and merely moves when the vendor ships. A
#       router is priced `-1` -- not published, not discoverable, ever. Both
#       change; only one can be looked up. That is a narrower difference than
#       "unbudgetable" claimed, and it is not zero.
#
# Verified against OpenRouter Latest pages on 2026-09-16. Keep the leading
# `~` -- that is the moving-alias marker. They are offered even when the disk
# cache is cold, because a cold cache must not hide the curated set -- see
# openrouter_catalog_dropdown_choices for the two states where the block is
# skipped. APPEND only: a mid-list insert would reorder COMBO choices.
OPENROUTER_CURATED_ALIASES = (
    "~anthropic/claude-opus-latest",
    "~openai/gpt-latest",
    "~google/gemini-pro-latest",
    "~anthropic/claude-sonnet-latest",
    "~anthropic/claude-haiku-latest",
    "~anthropic/claude-fable-latest",
    "~openai/gpt-mini-latest",
    "~google/gemini-flash-latest",
    "~moonshotai/kimi-latest",
    # x-ai publishes a `~latest` resolver (2026-08-07), so no bespoke "pick
    # the author's newest concrete slug" synthesis is needed.
    "~x-ai/grok-latest",
    # 2026-08-09 (chunk B): THE CHEAP SLOT, and it is an alias on purpose.
    # ~$0.08/$0.25 per M -- the cheapest option that is a POINTER rather than a
    # pin. The two cheaper candidates were rejected for the same reason:
    # `qwen/qwen3.7-flash` ($0.03/$0.13) and `inclusionai/ling-2.6-flash`
    # ($0.01/$0.03) are both CONCRETE ids with no `~latest` resolver published
    # by their authors, so shipping either re-creates the hy3 defect at a
    # rounding-error saving. `inclusionai` is additionally a five-model author
    # in the whole catalog -- its cheapest SKU is the likeliest on the board to
    # be retired. Paying 2.6x of almost nothing buys out an entire failure class.
    "~deepseek/deepseek-v4-flash-latest",
    # 2026-09-16: OpenAI family Latest aliases + GLM/DeepSeek Pro/Flash.
    "~openai/gpt-astra-latest",
    "~openai/gpt-sol-latest",
    "~openai/gpt-terra-latest",
    "~openai/gpt-luna-latest",
    "~z-ai/glm-latest",
    "~z-ai/glm-flash-latest",
    "~deepseek/deepseek-pro-latest",
    "~deepseek/deepseek-flash-latest",
)

# OpenAI's own moving ChatGPT Instant alias. No leading `~` -- that is the
# published OpenRouter id. Verified against live /api/v1/models on 2026-09-16.
# Offered in the curated dropdown block; never a recommended default.
OPENROUTER_CURATED_UNTILDED_LATEST: tuple[str, ...] = (
    "openai/gpt-chat-latest",
)

#: The auto-routers offered in the A/B slug dropdowns (operator, 2026-08-10:
#: "pick the 1-2 best autos for my workflow and add them").
#:
#: TWO, BECAUSE ONLY TWO ARE ELIGIBLE -- this was measured against live
#: /api/v1/models on 2026-08-10, not chosen by taste. The writer's passes are
#: SCHEMA-CONSTRAINED, so a model that cannot be told to return JSON cannot serve
#: a writer slot:
#:
#:     openrouter/auto          response_format  YES   ctx 2,000,000
#:     openrouter/auto-beta     response_format  YES   ctx 2,000,000
#:     openrouter/bodybuilder   supported_parameters EMPTY   ctx 128,000
#:     openrouter/fusion        supported_parameters EMPTY   ctx 1,000,000
#:     openrouter/pareto-code   supported_parameters EMPTY   ctx 2,000,000
#:
#: The last three declare NO parameters at all, so REQUIRE_JSON would drop them
#: from a writer slot anyway. Listing them would put three dead entries in a
#: dropdown -- the exact shape this pack's slug guards exist to prevent.
#:
#: WHY THE CHECK HAD TO BE MANUAL. The curated block deliberately BYPASSES
#: `_filter_catalog_models` in the default warm view (see
#: `openrouter_catalog_dropdown_choices`), so REQUIRE_JSON does not narrow it.
#: Curated entries are policy, not discovery -- which means the JSON-capability
#: judgement is made HERE, once, by a person, instead of being enforced later.
#:
#: THEY ARE SELECTABLE, NEVER DEFAULT. Neither is a recommended default and
#: neither may become one: a router picks by criteria this pack does not control,
#: so a router default is a config that resolves differently week to week. It is
#: also the one case where `meta["resolved_models"]` earns its keep -- a router
#: run is fully auditable AFTER the fact even though it is not predictable
#: before it, so a trial tells you exactly which model wrote the episode.
#:
#: `response_format` on the ROUTER row is not a promise about the model it lands
#: on. It says the router accepts the parameter, not that today's route honours
#: it. Treat an unparseable writer pass on a router as expected variance, not a
#: new bug.
OPENROUTER_CURATED_ROUTERS: tuple[str, ...] = (
    "openrouter/auto",        # the stable one -- start here
    "openrouter/auto-beta",   # the experimental twin, same capabilities today
)


def openrouter_catalog_dropdown_choices(slot: str) -> list[str]:
    """Slug-picker choices for openrouter_slot_<slot>_model (slot 'a' / 'b').

    Sentinel-led in EVERY state (BUG-LOCAL-400): OPENROUTER_ENABLE_SENTINEL is
    always choices[0] -- the 'off / use-local' default -- so a saved workflow
    that stores it validates whether or not the lane is enabled.
    Remote disabled -> sentinel, recommended lead, curated aliases, routers.
    A saved deluxe graph stores ``~openai/gpt-latest``; that alias must stay
    a live combo choice before the key is set. generate() still fails closed
    without OPENROUTER_API_KEY.
    Remote enabled  -> the sentinel, then an ordered, de-duplicated list:
        1. recommended default for the slot -- the per-slot
           OTR_OPENROUTER_SLOT_x_DEFAULT override when set AND present in the
           filtered cache, else the OPENROUTER_RECOMMENDED_*_DEFAULT constant.
           Always offered first so the slot's default value is selectable even
           if a cold cache or a filter would otherwise hide it.
        2. favorites -- OTR_OPENROUTER_FAVORITES, in operator order, cache-gated
        3. OPENROUTER_CURATED_ALIASES -- the `~family-latest` routing aliases
        4. OPENROUTER_CURATED_UNTILDED_LATEST -- OpenAI Chat Latest (no `~`)
        5. the full filtered catalog, alphabetically, ONLY under explicit
           narrowing or OTR_OPENROUTER_FULL_CATALOG=1
    Enabled but empty/cold cache -> the same curated block as the default
    warm view, plus EMPTY_CACHE_SENTINEL so the operator is pointed at a
    refresh. The aliases stay listed: discarding them made a saved
    ``~openai/gpt-latest`` pin invalid on a cold canvas.

    WHERE THE ALIASES ARE *NOT* OFFERED -- one state, deliberate:
        * explicit narrowing (allowlist / provider filter) -- the operator asked
          for an exact set, so it is honoured verbatim.
    Consequence worth knowing: in the default view the aliases BYPASS
    _filter_catalog_models, so REQUIRE_JSON and the denylist do not narrow them.
    They are curated policy, not catalog discovery.

    INPUT_TYPES-safe: reads the disk cache only, never the network.
    """
    s = slot.strip().lower()
    if s not in ("a", "b"):
        raise ValueError(f"slot must be 'a' or 'b', got {slot!r}")
    try:
        from . import _otr_openrouter_backend as _orb
    except Exception:  # noqa: BLE001 -- a backend import hiccup must never break INPUT_TYPES
        return [OPENROUTER_ENABLE_SENTINEL]
    enabled = _orb.openrouter_enabled()
    models = (
        _filter_catalog_models(_orb.cached_models(), slot=s) if enabled else []
    )
    by_id = {m["id"]: m for m in models}

    # Tier 1 lead: the per-slot env override iff present in the filtered cache,
    # else the recommended constant ("if set + present, else recommended").
    configured = (otr_env.get(f"OTR_OPENROUTER_SLOT_{s.upper()}_DEFAULT") or "").strip()
    constant = (
        _orb.OPENROUTER_RECOMMENDED_CREATIVE_DEFAULT if s == "a"
        else _orb.OPENROUTER_RECOMMENDED_TECHNICAL_DEFAULT
    )
    lead = configured if (configured and configured in by_id) else constant

    ordered: list[str] = []
    seen: set[str] = set()

    def _add(mid: str) -> None:
        if mid and mid not in seen:
            seen.add(mid)
            ordered.append(mid)

    _add(lead)  # always offered -> default value stays selectable

    for fav in _csv_env("OTR_OPENROUTER_FAVORITES"):
        if fav in by_id:
            _add(fav)

    # The CURATED alias block (default view only). SKIPPED when the operator set
    # an EXPLICIT allowlist / provider-filter -- there they asked for an exact
    # narrowed set, so we honour it verbatim. Keyless / disabled canvases still
    # get the aliases: a saved deluxe graph stores ~openai/gpt-latest.
    allowlist = (otr_env.get("OTR_OPENROUTER_MODEL_ALLOWLIST") or "").strip()
    provider_filter = (otr_env.get("OTR_OPENROUTER_PROVIDER_FILTER") or "").strip()
    explicit_narrowing = bool(enabled and (allowlist or provider_filter))

    if not explicit_narrowing:
        for mid in OPENROUTER_CURATED_ALIASES:
            _add(mid)
        for mid in OPENROUTER_CURATED_UNTILDED_LATEST:
            _add(mid)
        # The auto-routers, LAST in the curated block so a router is never what
        # the eye lands on first. Same default-view-only rule as the aliases:
        # under explicit narrowing the operator asked for an exact set and gets
        # it verbatim. Offered but never led with -- `lead` above is always a
        # recommended default, and no router is one.
        for mid in OPENROUTER_CURATED_ROUTERS:
            _add(mid)

    # The FULL alphabetical catalog (300+ slugs) is a long scroll that dates
    # fast; in the default view it is OPT-IN (OTR_OPENROUTER_FULL_CATALOG=1) so
    # the dropdown stays short. When the operator is explicitly narrowing
    # (allowlist / provider-filter), show the full filtered set as before.
    if enabled and (explicit_narrowing or otr_env.get(
            "OTR_OPENROUTER_FULL_CATALOG", "0").strip() == "1"):
        for m in sorted(models, key=lambda m: m["id"]):
            _add(m["id"])

    if enabled and not models:
        # Cold / fully-filtered cache: keep the curated block selectable
        # (saved deluxe graphs pin ~openai/gpt-latest) and flag that
        # discovery is empty so the operator runs a refresh.
        rest = list(ordered)
        if OPENROUTER_EMPTY_CACHE_SENTINEL not in rest:
            rest.append(OPENROUTER_EMPTY_CACHE_SENTINEL)
        return _lead_with_sentinel(OPENROUTER_ENABLE_SENTINEL, rest)
    return _lead_with_sentinel(OPENROUTER_ENABLE_SENTINEL, ordered)


# ---------------------------------------------------------------------------
# Comfy Credits slot-slug picker dropdowns (2026-06-01, four-dropdown router)
# ---------------------------------------------------------------------------
#
# comfy_slot_a_model / comfy_slot_b_model choose the real credit-billed slug
# from the PINNED partner-node catalog (nodes/_otr_comfy_backend.COMFY_LLM_MODELS)
# -- no disk cache / refresh script (the catalog is a constant, not fetched).
# INPUT_TYPES-safe: reads the constant only, never the network.

COMFY_ENABLE_SENTINEL = "(enable Comfy Credits)"
"""Sole choice in a Comfy slot picker when the lane is disabled. UI-only --
rejected before backend resolution; it can never resolve as a slug."""


def comfy_catalog_dropdown_choices(slot: str) -> list[str]:
    """Slug-picker choices for comfy_slot_<slot>_model (slot 'a' / 'b').

    Sentinel-led in EVERY state (BUG-LOCAL-400): COMFY_ENABLE_SENTINEL is always
    choices[0] -- the 'off / use-local' default -- so a saved workflow that
    stores it validates whether or not the lane is enabled.
    The pinned catalog is always listed after the sentinel so a shipping
    cloud graph that stores anthropic/claude-sonnet-5, openai/gpt-5.6-luna
    or openai/gpt-5.6-sol
    loads on Comfy Cloud (no OTR_ENABLE_COMFY_CREDITS in that environment).
    generate() still fails closed without a Comfy API key. Then: recommended
    default, favorites, full catalog alphabetically. Deduped.
    INPUT_TYPES-safe: reads the pinned constant only, never the network.
    """
    s = slot.strip().lower()
    if s not in ("a", "b"):
        raise ValueError(f"slot must be 'a' or 'b', got {slot!r}")
    try:
        from . import _otr_comfy_backend as _occ
    except Exception:  # noqa: BLE001 -- a backend import hiccup must never break INPUT_TYPES
        return [COMFY_ENABLE_SENTINEL]

    catalog = list(_occ.COMFY_LLM_MODELS)
    lead = _occ.recommended_slug_for_slot(s)
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(mid: str) -> None:
        if mid and mid not in seen:
            seen.add(mid)
            ordered.append(mid)

    _add(lead)  # always offered -> default value stays selectable
    for fav in _csv_env("OTR_COMFY_FAVORITES"):
        if fav in catalog:
            _add(fav)
    for mid in sorted(catalog):
        _add(mid)
    return _lead_with_sentinel(COMFY_ENABLE_SENTINEL, ordered)


# ---------------------------------------------------------------------------
# Google API slot model picker dropdowns (2026-07-08, direct BYO lane)
# ---------------------------------------------------------------------------


def google_api_catalog_dropdown_choices(slot: str) -> list[str]:
    """Concrete Gemini model choices for google_api_slot_<slot>_model.

    Network-free at INPUT_TYPES time: the list is the sentinel, then the
    static official text seeds, plus any valid on-disk cache entries. The
    actual key is read only by the backend at call time.
    """
    try:
        from ._otr_google_api import models as _gai
    except Exception:  # noqa: BLE001 -- INPUT_TYPES must stay robust
        return ["(select Google API model)"]
    return _gai.google_api_model_choices(slot)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*/[A-Za-z0-9][A-Za-z0-9._\-]*$")
"""Conservative HF repo-id regex: <org>/<name>, alnum + . _ - only,
no leading punctuation. Does not allow slashes inside name."""


def _structural_reject(model_id: str) -> str | None:
    """Return a reject-reason string if the id is structurally unsafe,
    else None. Caught BEFORE any admit-path matching."""
    if not model_id or not isinstance(model_id, str):
        return "empty or non-string model_id"
    if "\\" in model_id:
        return "model_id contains backslash (path-like)"
    if model_id.startswith("/"):
        return "model_id starts with '/' (absolute path)"
    if ".." in model_id:
        return "model_id contains '..' (path traversal)"
    if re.match(r"^[A-Za-z]:", model_id):
        return "model_id starts with a drive letter (Windows absolute path)"
    if model_id.endswith(".bin"):
        return (
            "model_id ends in .bin, a pickle weight format; "
            "OTR loads safetensors through transformers only"
        )
    return None


def _strip_label_suffix(model_id: str) -> str:
    """Strip UI-only dropdown suffixes from a selected model id.

    Also removes a trailing PARENTHETICAL badge -- the size figure the picker
    showed until 2026-10-14 and older saved graphs still hold
    (``'Qwen/Qwen3.5-4B (8.7 GB download, ...)'`` -> the bare repo id).
    Safe because a Hugging Face repo id cannot contain ``' ('``; this mirrors
    ``public_engines.resolve_engine_id``, which does the same for the video
    picker's ``'ltx098_low_video (16:9)'``. js/workflow_schema_core.js
    ``writerName`` mirrors these steps for the load-time respelling.

    IDEMPOTENT AND BACKWARD-COMPATIBLE, which is the whole point: a bare id
    from a saved graph, a profile, a CLI flag or an older workflow passes
    through untouched, and a badged one reads as the id it names."""
    s = model_id.strip()
    for suffix in (
        NOT_DOWNLOADED_SUFFIX,
        LOCAL_HF_SUFFIX,
    ):
        if s.endswith(suffix):
            s = s[: -len(suffix)].rstrip()
    if s.endswith(LOCAL_HF_SUFFIX):
        s = s[: -len(LOCAL_HF_SUFFIX)].rstrip()
    if s.endswith(")") and " (" in s:
        s = s.rsplit(" (", 1)[0].rstrip()
    return s


#: Resident memory as a multiple of the bf16 download size on APPLE SILICON,
#: where nothing is quantized. MEASURED: PBUG-20260907-06 recorded
#: `Qwen/Qwen3.5-4B` (8.68 GB of safetensors) reaching a 14 GB phys_footprint
#: while generating -- 14 / 8.68 = 1.61. One data point, not a curve, and it is
#: deliberately NOT the /2.0 that `_estimate_resident_gb` applies: that divisor
#: assumes 8-bit/NF4, and `bitsandbytes>=0.42.0; sys_platform != 'darwin'` in
#: requirements.txt means bitsandbytes is never installed on macOS, so
#: `llm_quant_policy` can only be `none` there and nothing is halved.
_METAL_BF16_RESIDENT_FACTOR = 14.0 / 8.68

#: The whole machine. Between the comfortable budget and this figure a row is
#: MARGINAL -- proven to run with nothing else resident, and proven to take the
#: host down when something else is. Above it, it cannot fit at all.
_MAC16_PHYSICAL_GB = 16.0

#: What each card size can actually give a writer, in GB. The NVIDIA rows
#: are the card minus what the rest of the pipeline needs; 14.5 for the 16 GB
#: class is this repo's own DEFAULT_VRAM_CEILING_GB. The Mac row is a
#: JUDGEMENT, not a measurement: 16 GB shared with macOS, and the measured
#: 14.0 GB writer took the machine down twice, so 12.0 is the last figure with
#: any margin left for the video stack that loads after it.
def _fit_budgets():
    """Resolved at CALL time -- ``DEFAULT_VRAM_CEILING_GB`` is defined further
    down this module, and importing it eagerly here is a NameError at import,
    which would break the writer schema rather than one tooltip line."""
    return (
        ("mac16", 12.0),
        ("nv8", 7.0),
        ("nv16", DEFAULT_VRAM_CEILING_GB),
        ("nv24", 22.0),
    )


#: MEASURED NF4 resident on an NVIDIA card, GB, as torch reports it. A real
#: number here OVERRIDES the halving projection below, and it has to, for the
#: same reason MEASURED_METAL_BF16_GB overrides the Metal one: the projection
#: is a single rule of thumb and it is wrong in a direction that costs a user
#: a writer their card can actually run.
#:
#: WHY HALVING IS THE WRONG FACTOR FOR NF4. The download is bf16, two bytes a
#: parameter. Halving it models ONE byte a parameter, which is 8-bit -- NF4 is
#: four bits, so the true weight cost is nearer a quarter, and the projection
#: overstates a large row by close to 2x. That is harmless while every row is
#: small enough to fit anyway, and it is not harmless at 27B:
#: `Qwen/Qwen3.8-27B` projects to 25.9 GB against the 22.0 GB nv24 budget and
#: earns NO tag, while the card measured 17.7 GiB with room to spare.
#:
#: This is the defect shape of PBUG-20260829-17 (commit 4478c81f; the
#: writer_fit_line docstring cites it for its no-context-term rule) -- a number
#: that reads as "your card cannot do this" when the card can. The cost there,
#: in the words of the vram_badge_for docstring that carried the record until
#: 2026-09-24 (e5ff488b), "was a user walking away".
#:
#: Add a row here whenever someone measures one; never infer one. The figure
#: is peak resident during a real load, not weights alone.
MEASURED_NVIDIA_NF4_GB = {
    # RTX 5090, 2026-09-21: 17.7 GiB resident, 17.8 GiB peak during load, on
    # a 33.7 GiB card, then prose and constrained JSON generated from it.
    "Qwen/Qwen3.8-27B": 17.8,
    # RTX 4060 Laptop 8 GB, 2026-10-14, through load_llm (NF4, native text
    # decoder): 6.04 GiB resident, 6.06 GiB peak during load, 6.05 GiB peak
    # over a 300-token generation at 6.8 tok/s; 6.9 GiB of device memory over
    # a 1.06 GiB desktop baseline, i.e. the 8 GiB card FULL -- tight is the
    # honest word. Matches the 6.01 GiB this repo already recorded from
    # the checkpoint header (tests/test_plan_max_memory_size_tags.py): 5.12
    # GiB of it is NON-quantizable embeddings, which is why the old
    # download/2 projection (3 GB) was half the truth.
    "google/gemma-4-E2B-it": 6.1,
    # Same card and day: the all-on-GPU NF4 load ran OUT OF MEMORY with 7.19
    # GiB already allocated (its per-layer embeddings alone are ~5 GiB and do
    # not quantize). So 7.2 is a FLOOR, not a reading -- enough to say it does
    # not fit the 7.0 GB nv8 budget. It has RUN on that card through the
    # loader's CPU-offload retry -- 0.5 tok/s at its first 64-token heartbeat on
    # 2026-09-06 (PBUG-20260906-06), a crawl, not a fit. That retry refused here:
    # the loader's own planner, probed on this row's config, needs a CPU lane of
    # about 12 GiB (free RAM minus 2), and the lane was shorter at the time.
    "google/gemma-4-E4B-it": 7.2,
}


#: MEASURED bf16 resident on Apple Silicon, GB, standalone. A real number here
#: OVERRIDES the linear projection below, and it has to, because the projection
#: is wrong for at least one shipped row.
#:
#: `gemma-4-E2B-it` measures ~10 GB at bf16 -- LARGER than Qwen3.5-4B's ~9 GB --
#: while its download is 6.0 GB against Qwen's 8.68 (apple/MAC_LESSONS_LEARNED.md
#: "Levers that do NOT work"). Scaling by download size therefore gets the two
#: rows in the WRONG ORDER, and briefly had this table recommending E2B to Mac
#: users as the safer pick. The catalog's small figure for E2B is its NF4
#: number, and there is no Metal NF4 kernel, so nothing on this platform ever
#: gets it. The lesson's own conclusion: "Qwen3.5-4B at quant `none` is the
#: smallest viable Mac config, which is why the canonical ships exactly that."
#:
#: Add a row here whenever someone measures one with `footprint -p <pid>`;
#: never infer one.
MEASURED_METAL_BF16_GB = {
    # IN COMFYUI, not standalone, and the difference is the whole number:
    # apple/MAC_LESSONS_LEARNED.md records Qwen3.5-4B at "~9 GB standalone /
    # ~14 GB in ComfyUI". This table feeds a dropdown inside ComfyUI, so the
    # standalone figure would understate every row by ~5 GB.
    "Qwen/Qwen3.5-4B": 14.0,          # PBUG-20260907-06, footprint -p
    # E2B has no in-ComfyUI measurement. What IS measured is the comparison,
    # like for like: ~10 GB standalone against Qwen's ~9. So it is at least as
    # large as Qwen in ComfyUI, and 14.0 is the FLOOR rather than a reading --
    # recorded as such rather than left to a projection that puts it 4 GB
    # BELOW Qwen and calls it the safer pick.
    "google/gemma-4-E2B-it": 14.0,
}


def metal_resident_gb(repo_id: str, download_gb: float) -> tuple:
    """``(gb, "measured"|"projected")`` -- what this row costs at bf16 on Metal.

    Measurement first, always. The projection is a single-point linear model
    and is known to invert at least one pair of shipped rows.
    """
    known = MEASURED_METAL_BF16_GB.get(repo_id)
    if known:
        return (float(known), "measured")
    return (download_gb * _METAL_BF16_RESIDENT_FACTOR, "projected")


def fit_tags_for(repo_id: str) -> tuple:
    """Card sizes this writer FITS, smallest first. Derived, never typed.

    WHY THE PICKER NEEDS THIS AND A SIZE IS NOT ENOUGH. The operator's rule
    (2026-08-01) is that the picker states "how much VRAM it needs so users
    select only the one they can use" -- on the dropdown label until
    2026-10-14, in the writer tooltip since. One number cannot do that across these
    machines, because the same row costs DIFFERENT amounts depending on whether
    bitsandbytes exists: `Qwen/Qwen3.5-4B` is ~4.3 GB resident quantized on an
    NVIDIA card and a measured 14 GB unquantized on Apple Silicon. A single
    figure has to be wrong on one of them, and it was wrong on the platform
    where being wrong REBOOTS THE MACHINE.

    So the size shown (in the writer tooltip since 2026-10-14; in the dropdown
    label before) is the download -- a platform-independent fact -- and these
    tags carry the fit. A missing `mac16` means "do not pick this on a
    16 GB Mac"; it gates nothing, and the row stays selectable everywhere.
    """
    curated = _by_repo_id().get(repo_id)
    if curated is None or getattr(curated, "provider", "local") != "local":
        return ()
    download_gb = float(getattr(curated, "approx_safetensors_gb", 0.0) or 0.0)
    if download_gb <= 0.0:
        return ()
    implied = getattr(curated, "implied_quant_policy", "") or ""
    tags = []
    for name, budget_gb in _fit_budgets():
        # Apple Silicon pays the unquantized price; NVIDIA can NF4. The
        # plain machine tag means FULL download fits that budget. If only
        # the halved NF4 resident fits, the tag says so (`nv8-nf4`) instead
        # of advertising an 8.7 GB row as an 8 GB card pick.
        if name == "mac16":
            if implied == "bnb_nf4":
                continue
            resident = metal_resident_gb(hf_weights_id(repo_id), download_gb)[0]
            if resident <= budget_gb:
                tags.append(name)
            elif resident <= _MAC16_PHYSICAL_GB:
                # MARGINAL: published on a 16 GB M4 and also hard-rebooted
                # one at the writer-to-video handover. The tag says tight
                # rather than picking one of those facts.
                tags.append(name + "-tight")
            continue
        if implied == "none":
            if download_gb <= budget_gb:
                tags.append(name)
            continue
        # A MEASURED ROW IS RATED ON MEASURED FACTS (2026-10-14). The basis
        # below is not always the download (the multimodal Gemma 4 rows load
        # only their text decoder, so their basis is a small number), and the
        # plain tag it earned -- E2B "nv8" off a 6.0 basis -- promised an
        # unquantized fit on a card where even the NF4 load fills it. So for a
        # measured row the plain tag needs the REAL download to fit the budget,
        # and the -nf4 tag needs the measured NF4 resident to.
        measured_nf4 = MEASURED_NVIDIA_NF4_GB.get(hf_weights_id(repo_id))
        if measured_nf4:
            real_gb = download_bytes_for(repo_id) / float(2 ** 30)
            if 0.0 < real_gb <= budget_gb:
                tags.append(name)
            elif measured_nf4 <= budget_gb:
                tags.append(name + "-nf4")
            continue
        if download_gb <= budget_gb:
            tags.append(name)
            continue
        # Unmeasured: the rule of thumb. The halving models an 8-bit load, not
        # a 4-bit one, so it overstates a big row by ~2x (measure it and the
        # branch above answers instead).
        nf4_gb = download_gb / 2.0
        if nf4_gb <= budget_gb:
            tags.append(name + "-nf4")
    return tuple(tags)


def writer_fit_line(repo_id: str) -> str:
    """One writer's size and fit, as its widget tooltip states it:
    ``'about 9.3 GB; fits mac16-tight nv8-nf4 nv16 nv24'``.

    WHERE THE NUMBER LIVES (operator, 2026-10-14). Until then every dropdown
    label carried it (operator, 2026-08-01: "all dropdowns should state the name
    of the model and how much VRAM it needs so users select only the one they
    can use"), which made a size correction change the SAVED value and orphan
    every saved graph. The dropdown now shows the bare id, like ComfyUI's own
    loaders, and the same facts sit in the tooltip.

    STATE THE DOWNLOAD, THEN WHERE IT FITS. The size is the measured download
    (:func:`download_size_text`), true everywhere. The tags carry what changes
    by machine, from :func:`fit_tags_for` -- the same projection the gate uses,
    so the two cannot drift. A resident-memory figure is not shown: it is
    platform-blind (it halves every row on the assumption of an 8-bit/NF4 load,
    which does not exist on Apple Silicon; the Mac default once read "(4.3 GB)"
    for a model that measured 14 GB there).

    PBUG-20260829-17 is why nothing here carries a context term: a figure priced
    as weights + KV scales with the context the caller asks for, so a single
    number means nothing without naming the context it assumed.

    FRICTION IS PART OF "CAN I USE THIS": a row that needs a licence click and
    an HF_TOKEN says so right after its size, derived from the row's own flag,
    never typed. The ComfyUI-native rows carry no fit tags (the projection does
    not rate them) and say so rather than claim a fit; a hosted row has nothing
    to download or fit; a row the catalog does not know says that. "Fits none"
    is said only when the projection actually ran and rated nothing: a row with
    no fit basis reads "fit unknown (no fit basis in the catalog)", and one the
    projection cannot price (it raised) reads "fit unknown (could not be
    estimated)". No catalog figure makes it raise (and INPUT_TYPES wraps the
    table call regardless)."""
    curated = _by_repo_id().get(repo_id)
    if curated is None:
        return "not in the writer catalog; size and fit unknown"
    provider = getattr(curated, "provider", "local")
    if provider not in LOCAL_PROVIDERS:
        return "hosted; nothing downloads and no machine fit applies"
    parts = []
    try:
        size = download_size_text(repo_id)
    except Exception:  # noqa: BLE001 -- a malformed catalog figure; same rule
        size = ""
    if size:
        parts.append(size)
    if repo_id in GATED_CURATED_MODELS or getattr(curated, "requires_auth", False):
        parts.append("gated (needs a Hugging Face licence and HF_TOKEN)")
    if provider == "comfy_native":
        parts.append("run by ComfyUI itself; fit not rated by these tags")
    elif provider == "smalltide":
        # Its limits are not a size, so they are said in words.
        parts.append("plus 18.2 GB written on first start; run by SmallTide, a "
                     "separate program the pack downloads and runs; needs Windows x64, "
                     "an NVIDIA RTX 30 series or newer card with 16 GB, and about 16 GB "
                     "of free system memory; min_p and repetition_penalty do not apply")
    elif provider == "omlx":
        parts.append("run by oMLX, a separate free program you install once (brew "
                     "install omlx); needs a Mac with Apple Silicon and 24 GB of memory; "
                     "min_p and repetition_penalty do not apply")
    else:
        try:
            basis = float(getattr(curated, "approx_safetensors_gb", 0.0) or 0.0)
            # fit_tags_for rates nothing without a fit basis and answers ().
            tags = fit_tags_for(repo_id) if basis > 0.0 else None
        except Exception:  # noqa: BLE001 -- a tooltip must never break INPUT_TYPES
            parts.append("fit unknown (could not be estimated)")
        else:
            if tags is None:
                parts.append("fit unknown (no fit basis in the catalog)")
            else:
                parts.append("fits " + " ".join(tags) if tags
                             else "fits none of the rated machines")
    return "; ".join(parts)


#: The legend under the per-writer lines -- the same words as apple/WRITERS.md.
WRITER_FIT_LEGEND = (
    "nv8 / nv16 / nv24: fits an NVIDIA card of that many GB at full precision; "
    "-nf4: only as a 4-bit load; mac16: a 16 GB Apple Silicon Mac; -tight: fits "
    "with nothing to spare. Sizes are the one-time download, not the memory it "
    "uses while running."
)


def writer_tooltip_table() -> str:
    """Every local and Comfy-native writer with :func:`writer_fit_line`, then
    the tag legend -- appended to both writer widgets' tooltips. Network-free
    and cache-independent, so INPUT_TYPES can call it."""
    lines = ["Writers -- download size and where each fits:"]
    for m in _active_curated_models():
        if getattr(m, "provider", "local") not in LOCAL_PROVIDERS:
            continue
        if m.repo_id == DEFAULT_LLM_NF4:
            continue
        lines.append("- %s: %s" % (m.repo_id, writer_fit_line(m.repo_id)))
    lines.append(WRITER_FIT_LEGEND)
    return "\n".join(lines)


def _top_installed_alternatives(hub_root: Path | None = None) -> list[str]:
    """Up to 5 locally-scanned curated entries. Used in recovery hints."""
    on_disk = [e.repo_id for e in build_dropdown_choices(hub_root=hub_root) if e.on_disk]
    return on_disk[:5]


def _unknown_recovery_hint(model_id: str, reason: str, hub_root: Path | None = None) -> str:
    alts = _top_installed_alternatives(hub_root=hub_root)
    alts_str = ", ".join(alts) if alts else "<none installed>"
    return (
        f"model_id {model_id!r} could not be resolved or downloaded. "
        f"Reason: {reason}. Install via 'huggingface-cli download {model_id}' "
        f"once, or pick from your installed set: {alts_str}"
    )


def validate_model_id(
    model_id: str,
    *,
    auto_download_enabled: bool | None = None,
    allow_remote: bool | None = None,
    hub_root: Path | None = None,
) -> str:
    """Strip the [NOT DOWNLOADED] label suffix, structurally reject
    unsafe ids, then admit on one of:
        1. curated     -- in CURATED_LLM_MODELS
        2. locally-scanned -- matches a folder in HF_HOME/hub
        3. arbitrary org/name -- valid HF shape AND the user opted in
           with OTR_MODEL_CATALOG_ALLOW_REMOTE=1 AND auto-download is on
           (a repo that is not on disk can only be used by fetching it)

    Returns the normalized (stripped) repo id. Raises UnknownModelError
    with an actionable recovery hint otherwise. Never silently
    substitutes a different model.

    Both auto_download_enabled / allow_remote default to reading the
    env vars OTR_MODEL_CATALOG_AUTO_DOWNLOAD (default 1) and
    OTR_MODEL_CATALOG_ALLOW_REMOTE (default 0) when None.

    PATH 3 IS OPT-IN (registry review, 2026-11-29). It used to admit any
    well-formed ``<org>/<repo>`` whenever auto-download was on -- the default
    -- so a saved graph could name any repo on the Hub and the pack would
    fetch it. Curated and on-disk ids are unaffected; an uncurated repo now
    needs ``OTR_MODEL_CATALOG_ALLOW_REMOTE=1``, and when it is fetched it is
    fetched anonymously (``auto_download_if_missing`` passes ``token=False``
    for every repo outside the curated list).
    """
    try:
        from ._otr_model_inputs import UnknownModelError
    except ImportError:  # pragma: no cover -- flat / standalone load
        from _otr_model_inputs import UnknownModelError  # type: ignore

    if auto_download_enabled is None:
        auto_download_enabled = otr_env.get(
            "OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1"
        ) != "0"
    if allow_remote is None:
        allow_remote = otr_env.get("OTR_MODEL_CATALOG_ALLOW_REMOTE", "0") == "1"

    if not isinstance(model_id, str):
        raise UnknownModelError(
            _unknown_recovery_hint(repr(model_id), "model_id is not a string", hub_root=hub_root)
        )
    normalized = _canonical_qwen_id(_strip_label_suffix(model_id))
    reason = _structural_reject(normalized)
    if reason is not None:
        raise UnknownModelError(_unknown_recovery_hint(normalized, reason, hub_root=hub_root))

    # Path 1: curated
    if normalized in _by_repo_id():
        return normalized

    # Path 2: locally-scanned (any repo on disk, even if not curated)
    scan = {r.repo_id: r for r in scan_local_llm_cache(hub_root=hub_root)}
    if normalized in scan and scan[normalized].on_disk:
        return normalized

    # Path 3: an uncurated org/name only when the user opted in. Opting in
    # does not override a disabled auto-download: a repo that is not on disk
    # (Path 2 missed) is usable only by fetching it.
    if _HF_REPO_ID_RE.match(normalized) and allow_remote and auto_download_enabled:
        return normalized

    # [OpenRouter S6] In-app hint: an OpenRouter handle that reached here
    # means remote is not enabled (the virtual rows are absent from the
    # curated set, so Path 1 missed). Give a clear, actionable error that
    # names the env vars + the setup guide, instead of the generic hint.
    if normalized.startswith("openrouter:"):
        raise UnknownModelError(
            f"{normalized!r} is an OpenRouter remote model, but remote is "
            f"not enabled. Set OPENROUTER_API_KEY "
            f"(plus OPENROUTER_MODEL_A / OPENROUTER_MODEL_B), then restart "
            f"ComfyUI in a fresh terminal. See "
            f"https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
            f"main/apple/openrouter-setup.md."
        )

    # In-app hint: a Comfy Credits handle that reached here means the lane
    # is not enabled (the virtual rows are absent from the curated set, so
    # Path 1 missed). Name the env var + setup guide.
    if normalized.startswith("comfy:"):
        raise UnknownModelError(
            f"{normalized!r} is a Comfy Credits remote model that this "
            f"catalog does not carry. Sign into Comfy in the app with a "
            f"Comfy API key (or submit headless: `comfy run --workflow <file>` "
            f"with COMFY_API_KEY set and no `comfy cloud login` session, or, "
            f"from a git clone, scripts/otr_api.py "
            f"with OTR_COMFY_API_KEY in the submitter's environment), pick "
            f"a comfy:slot-* handle the writer lists, and re-queue. See "
            f"https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
            f"main/apple/comfy-credits-setup.md."
        )

    if normalized.startswith("google_api:"):
        raise UnknownModelError(
            f"{normalized!r} is a Google API remote model, but no Gemini API "
            f"key is configured. Set OTR_GOOGLE_API_KEY, GEMINI_API_KEY, or "
            f"GOOGLE_API_KEY, then restart ComfyUI. No local fallback is used."
        )

    if _HF_REPO_ID_RE.match(normalized):
        if not allow_remote:
            reason = (
                "it is not in the curated writer list and is not on disk, and "
                "uncurated Hugging Face repos are off by default. To allow one, "
                "set OTR_MODEL_CATALOG_ALLOW_REMOTE=1 in the environment that "
                "starts ComfyUI (it is then downloaded without your Hugging "
                "Face token)"
            )
        else:
            reason = (
                "it is not on disk and auto-download is disabled via "
                "OTR_MODEL_CATALOG_AUTO_DOWNLOAD=0"
            )
        raise UnknownModelError(
            _unknown_recovery_hint(normalized, reason, hub_root=hub_root))

    raise UnknownModelError(
        _unknown_recovery_hint(
            normalized,
            "it is not curated, not on disk, and not a valid Hugging Face "
            "<org>/<repo> id",
            hub_root=hub_root,
        )
    )


# ---------------------------------------------------------------------------
# B1b: dynamic context-cap resolution.
# ---------------------------------------------------------------------------


# Legacy estimates remain available when native metadata is unknown. They do
# not constrain a known model window or reserve KV memory on native HF routes.
DEFAULT_CONTEXT_ESTIMATE = 8192
_CONTEXT_PIN_UNSET = object()


def normalized_context_pin(raw: Any) -> int | None:
    """Normalize an explicit positive integer; absence never invents a pin."""
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _hard_vram_context_limit() -> int | None:
    return normalized_context_pin(otr_env.get("OTR_HARD_VRAM_CONTEXT_LIMIT"))


# Compatibility export for old informational consumers. Runtime resolution
# reads the explicit setting once per request instead of this import-time value.
HARD_VRAM_CONTEXT_LIMIT = _hard_vram_context_limit() or DEFAULT_CONTEXT_ESTIMATE


# Historical curated working-window estimates, used only without native config.
CURATED_CONTEXT_OVERRIDES: dict[str, int] = {
    "Qwen/Qwen3.5-4B": 8192,
    # These historical working windows are estimates until config is available.
    "unsloth/Llama-3.2-3B-Instruct": 8192,
    "mistralai/Mistral-Nemo-Instruct-2407": 16384,
    "google/gemma-4-E2B-it": 8192,
    "google/gemma-4-E4B-it": 8192,
    "google/gemma-4-12b-it": 8192,
    # Keep entries only for repo_ids a curated row can name: an override for
    # any other repo_id is unreachable (resolve_context_cap only ever reaches
    # this dict via .get(model_id) for a real selection) and reads like a
    # supported model.
}


@dataclass(frozen=True)
class ContextCapVerdict:
    """Tiered verdict from resolve_context_cap. Mirrors VRAMFitVerdict
    shape (B1c). Never raises -- the request_slot escalation logic in
    B1c makes a single combined decision."""

    tier: Literal["PASS", "WARN", "UNKNOWN"]
    value: int
    source: str
    native_capacity: int | None = None
    explicit_pin: int | None = None


def _read_config_context(model_id: str, hub_root: Path | None = None) -> int | None:
    """Best-effort read of advertised context window from a locally-
    scanned snapshot's config.json. Returns None if no snapshot is on
    disk or config.json is unreadable."""
    for r in scan_local_llm_cache(hub_root=hub_root):
        if r.repo_id == model_id and r.on_disk and r.advertised_context:
            return r.advertised_context
    return None


def resolve_context_cap(
    model_id: str, *, hub_root: Path | None = None,
    context_pin: Any = _CONTEXT_PIN_UNSET, config: Any = None,
) -> ContextCapVerdict:
    """Prefer actual native capacity; label historical fallbacks as estimates.

    Explicit pins constrain a known window, never expand it. Passing None
    explicitly preserves an unpinned request across download/load/reuse.
    """
    pin = (_hard_vram_context_limit() if context_pin is _CONTEXT_PIN_UNSET
           else normalized_context_pin(context_pin))
    row = _by_repo_id().get(model_id) if isinstance(model_id, str) else None
    if getattr(row, "provider", "local") in ("comfy_native", "smalltide", "omlx"):
        # No config.json to scan: the row carries the working cap, because
        # ComfyUI sizes the KV cache for prompt + budget up front. The loader
        # clamps it to the decoder's native window once the model is loaded.
        # SmallTide sizes its cache once, at the start, for the cap in its row.
        working = int(row.context_window)
        value = min(working, pin) if pin is not None else working
        source = f"{row.provider.replace('_', '-')} working cap {working}"
        if pin is not None:
            source += f", explicit context pin {pin}"
        return ContextCapVerdict("PASS", value, source, None, pin)
    weights = hf_weights_id(model_id) if isinstance(model_id, str) else model_id
    native = (read_native_context(config) if config is not None
              else _read_config_context(weights, hub_root=hub_root))
    if native is not None:
        value = min(native, pin) if pin is not None else native
        source = ("loaded decoder config" if config is not None else "snapshot config.json")
        source += f" (native {native})"
        if pin is not None:
            source += f", explicit context pin {pin}"
        return ContextCapVerdict("PASS", value, source, native, pin)
    estimate = CURATED_CONTEXT_OVERRIDES.get(
        model_id, CURATED_CONTEXT_OVERRIDES.get(weights, DEFAULT_CONTEXT_ESTIMATE)
        if isinstance(weights, str) else DEFAULT_CONTEXT_ESTIMATE)
    value = min(estimate, pin) if pin is not None else estimate
    in_overrides = (
        model_id in CURATED_CONTEXT_OVERRIDES
        or (isinstance(weights, str) and weights in CURATED_CONTEXT_OVERRIDES)
    )
    source = ("curated context estimate" if in_overrides
              else "unknown native capacity; default context estimate")
    source += f" {estimate}"
    if pin is not None:
        source += f", explicit context pin {pin}"
    return ContextCapVerdict("UNKNOWN", value, source, None, pin)


# ---------------------------------------------------------------------------
# B1c: check_vram_fit -- tiered VRAMFitVerdict (PASS / WARN / UNKNOWN / FAIL)
# ---------------------------------------------------------------------------


# 16 GB rig usable ceiling. 14.5 GB target -- DWM + background apps eat
# the rest. live LibreHardwareMonitor polling is the real-time signal;
# this constant is the conservative ceiling the fit-checker uses for
# the obvious-oversize case (70B-on-16GB).
DEFAULT_VRAM_CEILING_GB = 14.5

# An estimate_gb / ceiling_gb ratio above this triggers FAIL. Below it
# (even with WARN-tier ambiguity) the load proceeds with a logged caution.
_FAIL_RATIO = 1.5


@dataclass(frozen=True)
class VRAMFitVerdict:
    """Tiered verdict from check_vram_fit. Mirrors ContextCapVerdict.
    `soak_tested` only True for curated PASS entries."""

    tier: Literal["PASS", "WARN", "UNKNOWN", "FAIL"]
    estimated_gb: float
    ceiling_gb: float
    reason: str
    soak_tested: bool


# B1d: special-case resident estimates for uncurated ids we KNOW are
# oversize regardless of dtype / quantization. Used so the 70B-on-16GB
# guardrail fires without requiring the model to be added to the
# curated set (we never want to advertise 70B in the dropdown).
# Values are RESIDENT GB estimates -- _estimate_resident_gb returns
# them as-is (curated entries go through the BF16-download/2 path).
SPECIAL_VRAM_ESTIMATES_GB: dict[str, float] = {
    TEST_OVERSIZED_LLM: 42.0,
    # 70B-class roughly 35 GB at NF4, 70 GB at 8-bit, 140 GB BF16; 42
    # sits between NF4 and 8-bit and still trips the 1.5x FAIL ratio on
    # the 14.5 GB ceiling.
}


def _estimate_resident_gb(
    model_id: str,
    *,
    safetensors_gb_hint: float | None = None,
    context_cap: int | None = None,
) -> float | None:
    # `context_cap` IS DELIBERATELY NOT READ, and that is the contract rather
    # than an oversight. Every row is a safetensors download whose resident
    # size does not move with context, so pricing one against a context would
    # be the defect family of judging a request by a number the loader will
    # not honour. PBUG-20260829-08 (priced the row's max QUANT) and -17
    # (priced its max CONTEXT in the dropdown badge) are the two LOGGED
    # instances.
    #
    # The parameter stays because it is the handle the tripwire needs --
    # tests/test_gate_prices_the_policy_context.py calls this at 8192 and at
    # 262144 and asserts the estimate does not move. That assertion is
    # tautological today BY CONSTRUCTION, which is the point: it fails the
    # moment someone reintroduces context sensitivity here.
    """Rough heuristic for VRAM resident size on the OTR pipeline.

    OTR's loader (story_orchestrator._load_llm) uses 8-bit / NF4-style
    quantization by default for the Standard / Obsidian profiles, so
    peak resident is roughly half the catalog's approx_safetensors_gb (the
    fit basis -- NOT always the download; see CuratedModel). Documented
    numbers per plan section 6, in that basis:
        Mistral-Nemo:  24 -> ~12 GB resident.
        Gemma-4-E2B:    6 -> ~3 GB by this rule -- WRONG by half: measured
                        6.1 GiB on an 8 GB card (2026-10-14), so its row in
                        MEASURED_NVIDIA_NF4_GB answers instead.

    A factor-of-2 divisor matches both anchor points for curated entries.
    SPECIAL_VRAM_ESTIMATES_GB (B1d) lets us pin an explicit resident
    estimate for an uncurated id we KNOW is oversize -- entries there
    are returned as-is (no halving). `safetensors_gb_hint` lets a caller
    forward an HfApi size estimate for an uncurated remote id; the hint
    is halved like a curated download size.

    The estimate is intentionally coarse -- VRAMFitVerdict tiers
    (PASS/WARN/UNKNOWN/FAIL) are the policy surface; precise math isn't.
    """
    # SPECIAL table wins -- uncurated-but-known-oversize stays in policy
    # surface without polluting the curated dropdown.
    special = SPECIAL_VRAM_ESTIMATES_GB.get(model_id)
    if special is None and isinstance(model_id, str):
        special = SPECIAL_VRAM_ESTIMATES_GB.get(_strip_label_suffix(model_id))
    if special is not None:
        return float(special)
    lookup = _strip_label_suffix(model_id) if isinstance(model_id, str) else model_id
    curated = _by_repo_id().get(lookup)
    if curated is not None:
        download = float(curated.approx_safetensors_gb)
        implied = getattr(curated, "implied_quant_policy", "") or ""
        if implied == "none":
            return download
        # MEASUREMENT BEATS THE PROJECTION, and the writer tooltip's fit tags
        # read this same table -- that is the point of consulting it here.
        #
        # FOUND ON A LIVE LEG, 2026-09-21. The Selector printed
        # "vram_fit=FAIL@25.9 GB" for Qwen3.8-27B while that model was
        # resident on the card at 17.1 GB, having loaded without complaint.
        # 25.9 is this function's own download/2, and the dropdown badge of
        # the time (retired 2026-10-14) promised it "reports the same figure
        # _estimate_resident_gb computes, so the badge and the gate cannot
        # drift apart". Teaching fit_tags_for the measured number without
        # teaching this one is exactly that drift: the picker said the card
        # fits and the gate said it does not.
        #
        # The divisor models an 8-bit load (bf16 download halved); NF4 is
        # four bits. It is a safe overestimate for every small row and a
        # 1.5x overestimate at 27B, which is the difference between a
        # clean PASS and a FAIL nobody can act on.
        measured_nf4 = MEASURED_NVIDIA_NF4_GB.get(hf_weights_id(lookup))
        if measured_nf4:
            return float(measured_nf4)
        return download / 2.0
    if safetensors_gb_hint is not None and safetensors_gb_hint > 0:
        return float(safetensors_gb_hint) / 2.0
    return None


def check_vram_fit(
    model_id: str,
    context_cap: int,
    *,
    ceiling_gb: float | None = None,
    safetensors_gb_hint: float | None = None,
) -> VRAMFitVerdict:
    """Coarse guardrail against the obvious oversize case (70B-on-16GB).
    Returns a tiered verdict (never raises):

      PASS    -- curated entry with soak-tested vram_fit_tier == "PASS"
                 and estimated resident <= ceiling.
      WARN    -- curated WARN entry (ungated 12B/14B at the edge), OR
                 uncurated with parseable size and estimate <= ceiling.
                 Load proceeds with a logged caution.
      UNKNOWN -- uncurated and we can't reliably parse param count /
                 dtype. Load proceeds; rely on the runtime OOM safety net.
      FAIL    -- estimated >= 1.5x ceiling. Qualification / recommendation
                 only (e.g. Llama-3-70B at ~42 GB resident). The loader
                 still attempts the runtime load; it does not raise.

    Honest note: HF config.json has no standardized num_parameters
    field. UNKNOWN is the expected verdict for most uncurated arbitrary
    org/name models. This is a coarse guardrail, not a precise oracle.
    """
    ceiling = ceiling_gb if ceiling_gb is not None else DEFAULT_VRAM_CEILING_GB
    curated = _by_repo_id().get(model_id)
    estimate = _estimate_resident_gb(
        model_id, safetensors_gb_hint=safetensors_gb_hint,
        context_cap=context_cap,
    )

    # FAIL case first: clearly oversized regardless of curation.
    if estimate is not None and estimate >= ceiling * _FAIL_RATIO:
        return VRAMFitVerdict(
            tier="FAIL",
            estimated_gb=estimate,
            ceiling_gb=ceiling,
            reason=(
                f"estimated {estimate:.1f} GB peak resident vs "
                f"{ceiling:.1f} GB ceiling -- pick a smaller model"
            ),
            soak_tested=False,
        )

    if curated is not None and curated.vram_fit_tier == "PASS" and estimate is not None and estimate <= ceiling:
        return VRAMFitVerdict(
            tier="PASS",
            estimated_gb=estimate,
            ceiling_gb=ceiling,
            reason=f"curated soak-tested PASS @ {estimate:.1f} GB",
            soak_tested=True,
        )

    if curated is not None and estimate is not None:
        return VRAMFitVerdict(
            tier="WARN",
            estimated_gb=estimate,
            ceiling_gb=ceiling,
            reason=(
                f"curated WARN-tier ({curated.vram_fit_tier}) @ "
                f"{estimate:.1f} GB on {ceiling:.1f} GB ceiling -- "
                "may need quantization / offload"
            ),
            soak_tested=False,
        )

    # Hard-to-estimate case: uncurated, no curated rough size.
    return VRAMFitVerdict(
        tier="UNKNOWN",
        estimated_gb=0.0,
        ceiling_gb=ceiling,
        reason=(
            "uncurated model -- HF config.json has no standardized "
            "num_parameters field; rely on runtime OOM safety net + "
            "LibreHardwareMonitor"
        ),
        soak_tested=False,
    )


# ---------------------------------------------------------------------------
# B1a2: HF network surface -- auto-download + size estimate + pre-flight checks
# ---------------------------------------------------------------------------


#: What each curated writer's weights really are on disk, in bytes: the
#: safetensors the download fetches, read from the Hugging Face file listing on
#: 2026-10-14 (configs and tokenizers add a few MB more). The three Comfy-native
#: rows are the single Comfy-Org file each loads (the byte counts their rows
#: already record). Used for what a person is told and for the disk check --
#: never for fit; see `CuratedModel.approx_safetensors_gb`.
_MEASURED_DOWNLOAD_BYTES: "dict[str, int]" = {
    "Qwen/Qwen3.5-4B": 9_319_828_096,
    "Qwen/Qwen3.8-27B": 55_563_006_776,
    "unsloth/Llama-3.2-3B-Instruct": 6_425_529_048,
    # The five transformers shards. The repo ALSO holds consolidated.safetensors,
    # a second full copy in Mistral's own format that transformers never reads;
    # IGNORE_PATTERNS keeps it out of the download (it was fetched too: ~49 GB).
    "mistralai/Mistral-Nemo-Instruct-2407": 24_495_607_104,
    "google/gemma-4-E2B-it": 10_246_621_918,
    "google/gemma-4-E4B-it": 15_992_595_884,
    "google/gemma-4-12b-it": 23_919_549_408,
    "comfy_native:gemma4-e2b-it-int8-convrot": 5_199_997_904,
    "comfy_native:gemma4-e4b-it-int8-convrot": 8_090_965_702,
    "comfy_native:gemma4-12b-int8-convrot": 12_055_234_634,
    # The model, its draft model and the SmallTide zip:
    # _otr_smalltide_install.DOWNLOAD_BYTES, which a test holds this to.
    QWEN4_LLM: 47_730_913_935,
    # The weights, their license and the tokenizer: _otr_omlx_backend.DOWNLOAD_BYTES.
    QWEN4_MAC_LLM: 23_704_799_071,
}


def download_bytes_for(repo_id: str) -> int:
    """The measured download for a curated writer, else its catalog figure read
    as GiB, else 0 (a remote handle, or nothing known). A label or the retired
    ``:nf4`` Qwen spelling is read as the id it names."""
    repo_id = _canonical_qwen_id(repo_id) if isinstance(repo_id, str) else repo_id
    if repo_id in _MEASURED_DOWNLOAD_BYTES:
        return _MEASURED_DOWNLOAD_BYTES[repo_id]
    curated = _by_repo_id().get(repo_id)
    gb = float(getattr(curated, "approx_safetensors_gb", 0.0) or 0.0)
    return int(gb * 1024**3) if gb > 0 else 0


def download_size_text(repo_id: str) -> str:
    """``'about 10.2 GB'`` -- decimal gigabytes, the unit a disk or a browser
    shows -- or ``''`` when nothing is known."""
    size = download_bytes_for(repo_id)
    return "about %.1f GB" % (size / 1e9) if size > 0 else ""


# Conservative weight-file allow-list. Transformers loader path only.
ALLOW_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
    # EXACT tokenizer names, never a prefix (registry review, 2026-10-30):
    # `tokenizer*` admitted `tokenizer_payload.py`, and a deny list beneath
    # it was case-sensitive and could never be complete. `*.json` and
    # `*.model` above already carry tokenizer.json, tokenizer_config.json
    # and tokenizer.model; these are the other spellings the curated rows use.
    "tokenizer.model.v3",
    "tokenizer.model.v7",
    "tokenizer.tiktoken",
    "special_tokens_map.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "added_tokens.json",
    "chat_template*.jinja",
    "*.md",
)

#: Matched by ALLOW_PATTERNS and still never fetched: Mistral's own
#: consolidated format, a second full copy of the weights beside the
#: transformers shards that the writer loads (Mistral-Nemo: 24.5 GB twice) --
#: and anything that is CODE OR A BINARY (registry review, 2026-10-30).
#: `tokenizer*` has to stay a prefix (tokenizer.model.v3, tokenizer.tiktoken),
#: so without this list a repository a ledger named could hand the downloader
#: `tokenizer_payload.py` or `tokenizer.pyd`. Nothing here runs a downloaded
#: file (`trust_remote_code` is False at every loader), but a node pack must
#: not fetch code at run time at all, and the ignore list is the one place
#: both the size estimate and the download read.
IGNORE_PATTERNS = (
    "consolidated*.safetensors",
    # The pack's own completion receipt is written by the pack after a
    # verified download; a repository's copy would be read as one.
    ".otr_download_complete*", "*/.otr_download_complete*",
    "*.py", "*.pyc", "*.pyd", "*.pyw", "*.so", "*.dll", "*.dylib", "*.exe",
    "*.bat", "*.cmd", "*.ps1", "*.sh", "*.pkl", "*.pickle", "*.pt", "*.pth",
    "*.bin", "*.zip", "*.tar", "*.gz",
)


def _fetched_paths(paths: "list[str]") -> "set[str]":
    """The repo paths a snapshot download with ALLOW_PATTERNS / IGNORE_PATTERNS
    fetches, decided by huggingface_hub's own filter, so a size estimate counts
    exactly what lands (its matching is case-sensitive, on the full path). Only
    if that helper is missing, the same rule by hand."""
    try:
        from huggingface_hub.utils import filter_repo_objects
        return set(filter_repo_objects(paths, allow_patterns=list(ALLOW_PATTERNS),
                                       ignore_patterns=list(IGNORE_PATTERNS)))
    except Exception:  # noqa: BLE001 -- no hub helper: mirror it
        return {p for p in paths
                if any(fnmatch.fnmatchcase(p, a) for a in ALLOW_PATTERNS)
                and not any(fnmatch.fnmatchcase(p, i) for i in IGNORE_PATTERNS)}


# Pre-flight disk-space margin: leave at least 5 GB free after the
# download lands. Prevents partial-download cleanup brittleness on a
# near-full disk.
_DISK_SPACE_MARGIN_BYTES = 5 * 1024**3


def _format_gated_message(repo_id: str) -> str:
    return (
        f"GatedModelError: {repo_id!r} requires HuggingFace authentication.\n"
        f"To run OTR end-to-end as designed, free one-time setup (~5 min):\n"
        f"  1. Create HF account at https://huggingface.co/join.\n"
        f"  2. Accept the license at https://huggingface.co/{repo_id}.\n"
        f"  3. Log in once with `hf auth login`, or set HF_TOKEN in the "
        f"environment that starts ComfyUI.\n"
        f"Once configured, this download fires automatically on first Queue."
    )


def estimate_model_size_gb(repo_id: str, *, _hf_api: object | None = None) -> float:
    """Estimate the weight download in GiB (bytes / 2**30). Used by the
    pre-fetch disk-space check + queue-UI announcement.

    For curated entries, returns the MEASURED download
    (:func:`download_bytes_for`) immediately (no network call). For uncurated
    remote ids, calls HfApi().model_info(...) and sums exactly the weight files
    the download would fetch -- ALLOW_PATTERNS minus IGNORE_PATTERNS, matched by
    huggingface_hub's own filter -- this is the only path that fires a
    network request; callers MUST be on a user-action code path.

    `_hf_api` is a test seam: pass a mock object with a model_info()
    method to avoid the network call.
    """
    curated = _by_repo_id().get(repo_id)
    if curated is not None:
        # The measured download, in the GiB this function has always returned
        # (the disk check multiplies by 1024**3) -- not the fit basis, which
        # under-states the two multimodal Gemma 4 rows by about 40%.
        return download_bytes_for(repo_id) / float(1024**3)
    if _hf_api is None:
        from huggingface_hub import HfApi  # local import: defer network deps

        # Only uncurated ids reach this line (curated rows returned above),
        # and an uncurated repo is never sent the user's login: token=False
        # stops the client from reading the cached token on its own.
        _hf_api = HfApi(token=False)
    # B1d: wrap the network call. RepositoryNotFoundError, HfHubHTTPError,
    # ConnectionError, etc. all collapse to UnknownModelError carrying the
    # actionable recovery hint -- callers (e.g. auto_download_if_missing,
    # check_vram_fit) get a stable exception type to surface in the UI.
    try:
        info = _hf_api.model_info(repo_id, files_metadata=True)  # type: ignore[union-attr]
    except Exception as exc:  # noqa: BLE001 -- broad to also catch network errors
        # Guarded: the provisioner loads this module by path (see the note in
        # auto_download_if_missing); this branch is the one it takes when the
        # Hub cannot be reached, and it must raise UnknownModelError there too.
        try:
            from ._otr_model_inputs import UnknownModelError
        except ImportError:  # pragma: no cover -- flat / standalone load
            from _otr_model_inputs import UnknownModelError  # type: ignore

        raise UnknownModelError(
            _unknown_recovery_hint(
                repo_id,
                f"HfApi.model_info failed ({type(exc).__name__}: {exc})",
            )
        ) from exc
    siblings = list(getattr(info, "siblings", []) or [])
    fetched = _fetched_paths([getattr(s, "rfilename", "") or "" for s in siblings])
    total = 0
    for sibling in siblings:
        path = getattr(sibling, "rfilename", "") or ""
        if path in fetched and path.lower().endswith((".safetensors", ".bin")):
            total += getattr(sibling, "size", None) or 0
    if total <= 0:
        return 0.0
    return float(total) / float(1024**3)


def _free_disk_bytes_for(path: Path) -> int:
    """shutil.disk_usage on the deepest existing parent of `path`."""
    import shutil

    p = path
    while not p.exists():
        if p.parent == p:
            break
        p = p.parent
    return shutil.disk_usage(str(p)).free


def auto_download_if_missing(
    repo_id: str,
    *,
    hub_root: Path | None = None,
    progress_pbar: object | None = None,
    _snapshot_download: object | None = None,
    _hf_api: object | None = None,
) -> str:
    """Resolve `repo_id` to a local snapshot path, downloading on first
    use. Four pre-flight checks fire BEFORE snapshot_download:

        1. OTR_MODEL_CATALOG_AUTO_DOWNLOAD=0 -> UnknownModelError.
        2. Gated curated repo + no HF_TOKEN     -> GatedModelError.
        3. Uncurated repo with no weight files the loader can open
           (``estimate_model_size_gb`` finds none)  -> UnknownModelError.
        4. Free disk - estimated size - margin <= 0 -> InsufficientDiskSpaceError.

    Test seams: pass `_snapshot_download` (callable replacing
    huggingface_hub.snapshot_download) and `_hf_api` (object with
    model_info() method) to drive tests without network calls.
    """
    # GUARDED, like every other cross-module import in this file: the
    # provisioner loads this module BY PATH under a non-package name
    # (scripts/otr_provision.py::_load_writer_catalog, deliberately), and its
    # writer warmer now calls this function. A bare relative import raised
    # ImportError on entry there and the warmer's broad except turned it into
    # a silent "FAILED" -- a provisioned box downloaded nothing (Sonnet QA on
    # 02758478). The standalone header put nodes/ on sys.path for exactly the
    # flat spelling below.
    try:
        from ._otr_hf_auth import resolve_hf_token_runtime as resolve_hf_token
        from ._otr_model_inputs import (
            GatedModelError,
            InsufficientDiskSpaceError,
            UnknownModelError,
        )
    except ImportError:  # pragma: no cover -- flat / standalone load
        from _otr_hf_auth import resolve_hf_token_runtime as resolve_hf_token  # type: ignore
        from _otr_model_inputs import (  # type: ignore
            GatedModelError,
            InsufficientDiskSpaceError,
            UnknownModelError,
        )

    # EXECUTION path -- use the Hub-aware resolver so a cached
    # `hf auth login` is honoured, not just the environment (PBUG-20260829-10).
    # B1d: local-cache short-circuit FIRST. If the snapshot is already on
    # disk, return the path immediately. This also makes a cached gated
    # repo (e.g. Mistral-Nemo) usable when HF_TOKEN is unset -- the user
    # downloaded it once; we don't punish them for losing their token.
    weights_id = hf_weights_id(repo_id) if isinstance(repo_id, str) else repo_id
    scan = {r.repo_id: r for r in scan_local_llm_cache(hub_root=hub_root)}
    cached = scan.get(weights_id)
    if cached is not None and cached.on_disk and cached.snapshot_path:
        return cached.snapshot_path

    if otr_env.get("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1") == "0":
        raise UnknownModelError(
            _unknown_recovery_hint(
                repo_id,
                "auto-download disabled via OTR_MODEL_CATALOG_AUTO_DOWNLOAD=0",
                hub_root=hub_root,
            )
        )

    # Pre-flight gated check: must run BEFORE any HF API call (otherwise
    # the user gets a generic 401 from snapshot_download).
    if weights_id in GATED_CURATED_MODELS and resolve_hf_token() is None:
        raise GatedModelError(_format_gated_message(weights_id))

    # Pre-flight size estimate + disk-space check.
    size_gb = estimate_model_size_gb(weights_id, _hf_api=_hf_api)
    # A REPO WITH NOTHING THE LOADER CAN OPEN IS REFUSED HERE, NOT FETCHED.
    # Auto-download admits any well-formed uncurated repo id, so without this a
    # stale id in an old saved graph -- a repo carrying some other weight
    # format -- would pull its configs and tokenizers under ALLOW_PATTERNS and
    # then fail at load with no weights, after a download that could never
    # have worked. The estimate already sums exactly the files the loader
    # reads, so an empty sum is the refusal. Curated rows carry their own
    # size and never reach this branch.
    if size_gb <= 0 and weights_id not in _by_repo_id():
        raise UnknownModelError(
            _unknown_recovery_hint(
                repo_id,
                "the repo has no safetensors weights, and the writer loads "
                "safetensors through transformers only",
                hub_root=hub_root,
            )
        )
    size_bytes = int(size_gb * 1024**3)
    hub_root_path = hub_root if hub_root is not None else _hf_hub_root()
    if hub_root_path is None:
        # Fall back to default location for the disk-usage check; the
        # actual download will create the dir.
        hub_root_path = Path.home() / ".cache" / "huggingface" / "hub"
    # WHERE THE BYTES LAND (2026-09-25): a real folder in ComfyUI's `LLM`
    # category, through `local_dir` -- ordinary files, no hub symlinks, so no
    # Windows Developer Mode warning and no duplicated blobs. A box with no
    # models root at all keeps the hub cache, exactly as before.
    local_dir = _LLM.download_destination(weights_id)
    dest_path = local_dir if local_dir is not None else hub_root_path
    # Partials a hard-killed download left behind go BEFORE the disk check: on
    # a disk an interrupted pull filled, they are what is using the space, and
    # nothing would ever resume them (huggingface_hub writes a fresh
    # process-unique partial per attempt). Only partials NO transfer is writing
    # are touched -- see _otr_llm_folder.dead_partials.
    if local_dir is not None and Path(local_dir).is_dir():
        for stale in _LLM.drop_dead_partials(Path(local_dir)):
            print(f"[OTR] Removed a partial download a killed transfer left behind: "
                  f"{_redact_paths(str(stale))}")
    # The disk check measures the drive the bytes actually land on.
    free_bytes = _free_disk_bytes_for(dest_path)
    margin = size_bytes + _DISK_SPACE_MARGIN_BYTES
    # Printed in decimal GB, the unit a disk or a browser shows and the one the
    # writer tooltip states (download_size_text); the arithmetic stays in bytes.
    if size_bytes > 0 and (free_bytes - margin) < 0:
        raise InsufficientDiskSpaceError(
            f"InsufficientDiskSpaceError: downloading {repo_id} requires "
            f"{size_bytes / 1e9:.1f} GB + {_DISK_SPACE_MARGIN_BYTES / 1e9:.1f} GB "
            f"margin = {margin / 1e9:.1f} GB, but only {free_bytes / 1e9:.1f} GB "
            f"free at {dest_path}. Free up disk space and retry."
        )

    # Announce download intent to the console (cheap; queue UI gets the
    # ProgressBar separately).
    print(
        f"[OTR] Downloading {weights_id} -- {size_bytes / 1e9:.1f} GB -> "
        f"{_redact_paths(str(dest_path))} (first run only)"
    )

    if _snapshot_download is None:
        from huggingface_hub import snapshot_download as _snapshot_download  # type: ignore

    # Forward the token + allow_patterns; let the caller wire a
    # ProgressBar via tqdm_class if they're on the worker-thread.
    #
    # THE DESTINATION IS AN ARGUMENT, NEVER AN ENV VAR (fixed 2026-08-25, kept
    # through the 2026-09-25 move to `local_dir`). Before 08-25 the console
    # announced one destination and the bytes landed in another, and every
    # later reader (scan_local_llm_cache, load_llm) looked where the message
    # said rather than where the file went: the model read as MISSING forever
    # and re-downloaded on every run. huggingface_hub freezes
    # `constants.HF_HUB_CACHE` at IMPORT time, so an os.environ write can lose
    # the race with ComfyUI Desktop's inherited HF_HUB_CACHE
    # (_otr_model_loader.py:1150-1152); an explicit argument always wins.
    # `local_dir` is the same discipline: the folder printed above is the
    # folder passed below.
    # THE TOKEN GOES ONLY TO A CURATED REPO (registry review, 2026-11-29).
    # An uncurated id came from a saved graph or an opt-in env var, not from
    # this pack's own list, so it is fetched anonymously: ``token=False``
    # stops huggingface_hub from falling back to the cached login on its own.
    is_curated = weights_id in _by_repo_id() or (
        isinstance(repo_id, str) and _canonical_qwen_id(repo_id) in _by_repo_id())
    kwargs: dict[str, object] = {
        "repo_id": weights_id,
        "allow_patterns": list(ALLOW_PATTERNS),
        "ignore_patterns": list(IGNORE_PATTERNS),
        "token": resolve_hf_token() if is_curated else False,
    }
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    else:
        kwargs["cache_dir"] = str(hub_root_path)
    if progress_pbar is not None:
        kwargs["tqdm_class"] = _make_pbar_tqdm_adapter(progress_pbar)
    result = str(_snapshot_download(**kwargs))  # type: ignore[operator]
    if local_dir is not None:
        # THE RECEIPT FOLLOWS A STRUCTURAL CHECK, NEVER THE RETURN (cursor QA
        # on 8f8ccebb). huggingface_hub 1.32 returns an existing non-empty
        # local_dir with only a warning when the Hub is unreachable, so a
        # return proves nothing; the folder is complete when config.json and
        # every declared shard (or the unsharded model.safetensors) are
        # there. A folder that is not is left receipt-less -- the next run
        # resumes it -- and this call FAILS, because a caller that got a path
        # back would load it.
        if not _LLM.structurally_complete(local_dir):
            raise UnknownModelError(
                _unknown_recovery_hint(
                    repo_id,
                    "the download of %s to %s did not finish (the Hub may be "
                    "unreachable); press Queue again to resume it"
                    % (weights_id, local_dir),
                    hub_root=hub_root,
                )
            )
        _LLM.write_receipt(local_dir, weights_id)
        result = str(local_dir)
    # Drive the node's bar to complete explicitly. The mirrored bars only ever
    # see bytes that actually TRANSFER: a file already in the blob cache
    # returns from hf_hub_download before any progress object exists, so on a
    # resumed download (the likely next run after any failure) the aggregate
    # total counts only the remaining shards, and if EVERY file is cached the
    # total stays 0 and the adapter never publishes at all. The bar would then
    # sit wherever it was left while the download had in fact finished.
    # ComfyUI's ProgressBar also throttles updates below its 0.5%/100ms floor
    # unless value >= total, so the last mirrored write can be dropped even in
    # the ordinary case. One unconditional write on the way out fixes both, and
    # mirrors what the visual asset planner already does on its own way out.
    if progress_pbar is not None:
        try:
            progress_pbar.update_absolute(1000, 1000)  # type: ignore[attr-defined]
        except BaseException:  # noqa: BLE001 -- a bar must not fail a download
            pass
    return result


def _make_pbar_tqdm_adapter(pbar: object) -> type:
    """Build a REAL tqdm subclass that mirrors progress into a ComfyUI ProgressBar.

    WHY THIS SUBCLASSES tqdm INSTEAD OF IMITATING IT (PBUG-20260906-08, found by
    the alpha.25 clean-install drill on the 4060). The previous version was a
    hand-rolled stand-in that kept its counters PRIVATE (`self._total`) and
    implemented only update / close / __enter__ / __exit__ / __iter__. That is not
    the contract huggingface_hub actually uses. `snapshot_download` builds two
    parent bars from this class and then, for every file, runs
    `_snapshot_download._AggregatedTqdm.__init__`:

        reconstruct_progress.total = (reconstruct_progress.total or 0) + total
        transfer_progress.total = (transfer_progress.total or 0) + total
        reconstruct_progress.refresh()

    which READS `.total`, WRITES `.total` back, and calls `.refresh()`. The
    stand-in had none of the three, so every LLM download died with
    `AttributeError: '_PBarTqdm' object has no attribute 'total'` the moment a
    cold cache needed one. The five visual assets survived the same run only
    because the asset planner uses `hf_hub_download` directly and never passes a
    `tqdm_class`.

    Adding `total` and `refresh` by hand would have fixed that traceback and left
    the next attribute to be discovered by the next user, because the surface is
    whatever huggingface_hub decides to touch. Subclassing the real tqdm makes the
    whole surface exist and stay WRITABLE, and it costs no new dependency: tqdm is
    a hard requirement of huggingface_hub itself.

    Two details that are load-bearing, both read off the installed
    `huggingface_hub/utils/tqdm.py::_create_progress_bar`:
      * `name=` is injected ONLY for huggingface_hub's own tqdm subclass. We are a
        vanilla-tqdm subclass, so we normally never see it, but it is popped
        defensively because a future version passing it would raise TqdmKeyError.
      * we must NOT pass `disable=True` to silence the console. tqdm short-circuits
        `update()` when disabled and `display()` is then never called, which
        silently forwards nothing. Writing to a throwaway buffer keeps the console
        clean while leaving the update path live.
    """
    import io

    from tqdm.std import tqdm as _tqdm_base

    class _PBarTqdm(_tqdm_base):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            # Not `disable=True`: see the docstring. A private buffer keeps the
            # bar off the console without turning the update path off.
            kwargs.setdefault("file", io.StringIO())
            super().__init__(*args, **kwargs)

        def display(self, *args, **kwargs):
            """Mirror the bar into ComfyUI instead of drawing it.

            tqdm calls this from refresh(), from update() once the interval has
            elapsed, and from close(). Returning True without calling super()
            means nothing is ever rendered to the buffer either.

            This MUST NOT raise. A progress indicator that kills a 24 GB download
            is worse than no progress indicator, so every failure is swallowed:
            a ProgressBar whose update_absolute throws, a None or zero total mid
            aggregation, and a bar touched after close all have to be survivable.

            WHY BaseException AND NOT Exception. tqdm's own ``refresh()`` is::

                self._lock.acquire()
                self.display()
                self._lock.release()

            with NO try/finally (verified in the installed tqdm 4.70.0,
            std.py). Anything this method raises therefore strands
            ``_lock``, and because TqdmDefaultWriteLock keeps its th_lock as a
            CLASS attribute the next ``refresh()`` on ANY tqdm anywhere in the
            process blocks forever. A KeyboardInterrupt arriving inside
            update_absolute would deadlock the whole ComfyUI server, not just
            this download. Losing one Ctrl-C during a progress paint is the far
            cheaper failure, so the guard is total.
            """
            try:
                total = self.total
                if total:
                    pbar.update_absolute(int(self.n), int(total))  # type: ignore[attr-defined]
            except BaseException:  # noqa: BLE001 -- see docstring: tqdm's
                pass              # refresh() leaks its lock on ANY raise
            return True

    return _PBarTqdm


__all__ = [
    "CuratedModel",
    "CURATED_LLM_MODELS",
    "text_only_load_mode",
    "GATED_CURATED_MODELS",
    "DEFAULT_LLM",
    "QWEN_LLM",
    "DEFAULT_LLM_NF4",
    "TEST_TECHNICAL_LLM",
    "TEST_OVERSIZED_LLM",
    "NOT_DOWNLOADED_SUFFIX",
    "LOCAL_HF_SUFFIX",
    "ALLOW_PATTERNS",
    "IGNORE_PATTERNS",
    "download_bytes_for",
    "download_size_text",
    "writer_fit_line",
    "writer_tooltip_table",
    "WRITER_FIT_LEGEND",
    "HARD_VRAM_CONTEXT_LIMIT",
    "CURATED_CONTEXT_OVERRIDES",
    "DEFAULT_VRAM_CEILING_GB",
    "SPECIAL_VRAM_ESTIMATES_GB",
    "ScanResult",
    "DropdownEntry",
    "ContextCapVerdict",
    "VRAMFitVerdict",
    "scan_local_llm_cache",
    "build_dropdown_choices",
    "dropdown_choices",
    "default_llm_option",
    "fresh_llm_option",
    "default_writer_for_host",
    "hf_weights_id",
    "resolve_pick_for_quant",
    "effective_quant_policy",
    "quant_pick_mismatch",
    "openrouter_catalog_dropdown_choices",
    "OPENROUTER_ENABLE_SENTINEL",
    "OPENROUTER_EMPTY_CACHE_SENTINEL",
    "comfy_catalog_dropdown_choices",
    "COMFY_ENABLE_SENTINEL",
    "google_api_catalog_dropdown_choices",
    "validate_model_id",
    "estimate_model_size_gb",
    "auto_download_if_missing",
    "resolve_context_cap",
    "check_vram_fit",
]
