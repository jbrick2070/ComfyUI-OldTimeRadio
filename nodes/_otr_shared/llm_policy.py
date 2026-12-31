"""LLMRuntimePolicy -- the S1 explicit LLM runtime policy (platform matrix).

Per the 2026-07-09 platform-portability final spec, section 3: a FROZEN policy
object built from the writer's widgets in ``_resolve_inputs`` and threaded
``_SlotScheduler -> request_slot(slot, id, policy) -> backend.load(...,
policy)``. NO legacy/auto sentinel anywhere: every field default EQUALS
today's resolved 16 GB (nv50) baseline, so an explicit BASELINE policy
reproduces current behavior exactly.

Stdlib-only by contract (this package is imported by the workflow
validator, which must stay light).

Field classes (one per field -- spec section 2):
  W (widget-mapped) : device, attn_impl, quant_policy, vram_ceiling_gb
  E (emit/validate) : lane_allowlist (profile-derived; runtime backstop in
                      request_slot + a per-backend assert in every remote
                      lane)
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

# Lane vocabulary. Local lanes are named for what runs in-process; remote
# lanes match their catalog ``loader_backend`` families 1:1 via
# LANE_BY_LOADER_BACKEND. A profile's lane_allowlist carries THESE tokens.
LANE_TRANSFORMERS = "transformers"
LANE_OPENROUTER = "openrouter"
LANE_COMFY_CREDITS = "comfy_credits"
LANE_GOOGLE_API = "google_api"

ALL_LANES: tuple[str, ...] = (
    LANE_TRANSFORMERS,
    LANE_OPENROUTER,
    LANE_COMFY_CREDITS,
    LANE_GOOGLE_API,
)

# Catalog row ``loader_backend`` -> lane token. Rows with no loader_backend
# (plain HF curated rows) are the transformers lane.
LANE_BY_LOADER_BACKEND: dict[str, str] = {
    "transformers_safetensors": LANE_TRANSFORMERS,
    "transformers_multimodal_text_only": LANE_TRANSFORMERS,
    "transformers_gptq_int4": LANE_TRANSFORMERS,
    "openrouter_http": LANE_OPENROUTER,
    "comfy_credits_http": LANE_COMFY_CREDITS,
    "google_api_http": LANE_GOOGLE_API,
    # The Comfy-native writer (plan row 0n) is admitted through the existing
    # LOCAL in-process lane token. The token is named for transformers for
    # history's sake; what it means to a profile's allowlist is "a model this
    # machine runs itself". Generation does not go through transformers.
    "comfy_textgen": LANE_TRANSFORMERS,
    # The same meaning for the SmallTide writer: this machine runs it.
    "smalltide_http": LANE_TRANSFORMERS,
    "omlx_http": LANE_TRANSFORMERS,
}

_DEVICES = ("cuda", "cpu", "mps")
#: A concrete CUDA device: bare "cuda" (GPU 0) or "cuda:N" with a real
#: ordinal. Not "cuda:" or "cuda:foo" -- those are malformed widget values,
#: and the loader parses the ordinal as an int.
_CUDA_DEVICE = re.compile(r"cuda(:\d+)?")
_ATTN_IMPLS = ("sdpa", "flash_attention_2", "eager")
_QUANT_POLICIES = ("bnb_nf4", "bnb_8bit", "none")


class LLMPolicyError(ValueError):
    """A policy field is outside its enum / range. Fail loud at build."""


@dataclasses.dataclass(frozen=True)
class LLMRuntimePolicy:
    """Frozen, validated LLM runtime policy.

    Defaults are the nv50 16 GB baseline (spec section 4): the identity
    policy. ``vram_ceiling_gb == 0`` means the pre-download VRAM-fit gate
    is DISABLED (cpu tier only -- there is no VRAM to fit).
    """

    device: str = "cuda"
    attn_impl: str = "sdpa"
    quant_policy: str = "bnb_nf4"
    vram_ceiling_gb: float = 14.5
    lane_allowlist: tuple[str, ...] = ALL_LANES

    def __post_init__(self) -> None:
        if not (_CUDA_DEVICE.fullmatch(self.device)
                or self.device in ("cpu", "mps")):
            raise LLMPolicyError(
                f"llm.device {self.device!r} is not one of {_DEVICES} "
                "or 'cuda:N'")
        if self.attn_impl not in _ATTN_IMPLS:
            raise LLMPolicyError(
                f"llm.attn_impl {self.attn_impl!r} not in {_ATTN_IMPLS}")
        if self.quant_policy not in _QUANT_POLICIES:
            raise LLMPolicyError(
                f"llm.quant_policy {self.quant_policy!r} not in "
                f"{_QUANT_POLICIES}")
        if not isinstance(self.vram_ceiling_gb, (int, float)) or (
                self.vram_ceiling_gb < 0):
            raise LLMPolicyError(
                f"llm.vram_ceiling_gb must be >= 0 (0 = disabled, cpu tier "
                f"only); got {self.vram_ceiling_gb!r}")
        lanes = tuple(self.lane_allowlist)
        unknown = [l for l in lanes if l not in ALL_LANES]
        if unknown or not lanes:
            raise LLMPolicyError(
                f"llm.lane_allowlist must be a non-empty subset of "
                f"{ALL_LANES}; got {self.lane_allowlist!r}")
        object.__setattr__(self, "lane_allowlist", lanes)

    # ------------------------------------------------------------------
    def admits_lane(self, lane: str) -> bool:
        return lane in self.lane_allowlist

    def cache_key(self) -> tuple:
        """The fields that shape a LOADED artifact. A resident model whose
        cache_key differs from the requested policy's must be torn down and
        reloaded -- silent stale-policy reuse is exactly the bug class this
        campaign kills. vram_ceiling_gb (pre-load gate) and lane_allowlist
        (admission) do not shape the artifact and are excluded."""
        return (self.device, self.attn_impl, self.quant_policy)


#: The nv50 16 GB identity policy -- today's resolved baseline values.
BASELINE_POLICY = LLMRuntimePolicy()


def effective_attn_impl(attn_impl: str, *, device: str) -> str:
    """The attention implementation that actually runs on ``device``.

    The ``llm_attn_impl`` widget's counterpart to
    ``_otr_model_catalog.effective_quant_policy``: the widget states a
    preference, and the resolved device decides what can honour it. Both
    policy builds (``_preflight_llm_selection`` and ``_resolve_inputs``) call
    this with the RESOLVED device, so the frozen policy, its cache key and the
    ledger stamp all name what really ran.

    On Apple silicon ``sdpa`` becomes ``eager`` (PBUG-20261120-03, measured on
    an M6 with torch 2.12.1). Under sdpa every new prompt length leaves Metal
    memory behind outside the PyTorch allocator -- +0.22 GiB at 1,056 tokens,
    +1.15 GiB at 2,896, nothing on a repeated length -- and only process exit
    frees it, so one episode parked 24.5 GiB and the next could not load its
    writer. Eager held flat over new lengths at the same speed. The canonical
    workflow ships ``sdpa`` and is the "any machine" path, which is why this
    lives here and not only in the Mac rows.

    Every other device, and every other value on ``mps``, passes through.
    """
    if device == "mps" and attn_impl == "sdpa":
        return "eager"
    return attn_impl


def policy_from_meta(meta: Any) -> "LLMRuntimePolicy | None":
    """Rebuild the writer-stamped policy from ledger ``meta['llm_policy']``
    (post-ship audit fix, 2026-07-10): downstream LLM consumers that only
    hold the LEDGER (freeze cascade, shot-lock derivation) read the SAME
    policy the writer ran under instead of silently falling back to the
    nv50 baseline. Returns None when the stamp is absent (pre-stamp
    ledgers -- callers keep the documented BASELINE backstop); a PRESENT
    but malformed stamp fails loud."""
    raw = (meta or {}).get("llm_policy") if isinstance(meta, dict) else None
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise LLMPolicyError(f"ledger meta.llm_policy is malformed: {raw!r}")
    try:
        return LLMRuntimePolicy(
            device=raw["device"], attn_impl=raw["attn_impl"],
            quant_policy=raw["quant_policy"],
            vram_ceiling_gb=raw["vram_ceiling_gb"],
            # AN OLD LEDGER'S EXTRA KEYS ARE IGNORED, NOT REJECTED. Every
            # episode finished before this removal carries the two retired
            # fields in its stamp, and those files are not rewritten -- reading
            # one must still yield the policy it ran under for the fields that
            # still exist. Only a MALFORMED surviving field fails loud.
            lane_allowlist=tuple(
                l for l in (raw.get("lane_allowlist") or ALL_LANES)
                if l in ALL_LANES) or ALL_LANES,
        )
    except (KeyError, TypeError) as e:
        raise LLMPolicyError(
            f"ledger meta.llm_policy is malformed ({e!r}): {raw!r}") from e


def lane_for_row(row: Any) -> str:
    """Lane token for a catalog row (None row = transformers lane)."""
    lb = getattr(row, "loader_backend", None) if row is not None else None
    if lb is None:
        return LANE_TRANSFORMERS
    try:
        return LANE_BY_LOADER_BACKEND[str(lb)]
    except KeyError:
        raise LLMPolicyError(
            f"catalog row loader_backend {lb!r} has no lane mapping -- add "
            f"it to LANE_BY_LOADER_BACKEND (no silent default)") from None


__all__ = [
    "ALL_LANES",
    "BASELINE_POLICY",
    "LANE_BY_LOADER_BACKEND",
    "LANE_COMFY_CREDITS",
    "LANE_GOOGLE_API",
    "LANE_OPENROUTER",
    "LANE_TRANSFORMERS",
    "LLMPolicyError",
    "LLMRuntimePolicy",
    "lane_for_row",
    "policy_from_meta",
]
