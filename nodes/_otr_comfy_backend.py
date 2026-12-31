"""Comfy Credits remote-LLM backend (2026-06-01, four-dropdown router).

The Comfy Credits lane is the sibling of the OpenRouter own-key lane in
`_otr_openrouter_backend`. ComfyUI's credit-billed text path is the
OpenRouter **partner node**: ComfyUI proxies the chat-completion to its
API service and bills the logged-in account's prepaid credits, exposing
the same frontier catalog (Claude / GPT / Gemini / Grok / DeepSeek /
Qwen / Mistral / GLM / Kimi / Perplexity). So this backend is, in shape,
"OpenRouter over Comfy's proxy + Comfy's auth":

  * Catalog: a PINNED constant (`COMFY_LLM_MODELS`) -- the partner node's
    curated model list. No disk cache / refresh script (unlike the
    own-key OpenRouter lane, whose catalog is fetched).
  * Auth: ComfyUI injects the configured Comfy API key into
    OTR_ComfyCredential's hidden input `api_key_comfy_org` -- from the
    signed-in app session, or from `extra_data.api_key_comfy_org` on a
    headless POST /prompt (scripts/otr_api.py sends it). That node binds it
    here once per queue via `set_auth(...)`, tied to the prompt id;
    `_bearer()` reads ONLY that. There is no env var, no pack key file and no
    second resolver, so the lane flag alone cannot satisfy the gate. The
    logged-in account's session bearer is never requested: the Comfy Registry
    scan treats a third-party pack declaring that hidden input as credential
    access and flags the version (PBUG-20260902-04).
  * Gate: the credential IS the gate. `load()` refuses a Comfy slot the
    moment `_bearer()` is empty; no env flag can stand in for the key.
    `OTR_ENABLE_COMFY_CREDITS` is read NOWHERE in production: the slot
    pickers list the pinned catalog unconditionally; the pick plus the key
    is the whole switch.
  * Endpoint: the Comfy API base + chat path are env-overridable
    (`OTR_COMFY_API_BASE` / `OTR_COMFY_CHAT_PATH`) so the operator
    confirms the exact proxy surface at the first credit-billed run
    (operator live-smoke), exactly as the OpenRouter lane shipped. A
    mismatch fails closed with a clear, named error -- it never crashes
    Node 1 and never splices a half-written episode.

Isolation: every entry point swallows import/attr hiccups so a Comfy
break degrades (Auto falls back to OpenRouter / local) rather than
taking down the writer (PD1).
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from ._otr_generation_budget import (
    GenerationContextOverflowError,
    estimate_prompt_tokens,
    fit_output_tokens,
)

try:
    from ._otr_shared import credential_origin, provider_http
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import credential_origin, provider_http  # type: ignore
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Identity + constants
# ---------------------------------------------------------------------------

COMFY_BACKEND_KEY = "comfy_credits_http"
"""The `row.loader_backend` literal the dispatch table keys on."""

PROVIDER = "comfy_credits"
"""The `cache_entry["provider"]` tag the generate-fn factory branches on."""

SLOT_A_ID = "comfy:slot-a"
SLOT_B_ID = "comfy:slot-b"
COMFY_ROW_IDS = frozenset({SLOT_A_ID, SLOT_B_ID})

# Placeholder on the static `comfy:slot-a|b` catalog rows. Those two
# handles stand in for every Credits slug, so this number cannot describe
# the model actually bound. `load()` reads the OpenRouter catalog cache
# (Credits is that same catalog through Comfy's proxy) and never uses
# this as the live clamp. Kept at 8192 so the virtual-row shape stays
# identical to the OpenRouter slots.
DEFAULT_CONTEXT_WINDOW = 8192
# Credits-only boxes often have no OPENROUTER_API_KEY, so the OpenRouter
# cold-cache heal never fires. Falling back to 8192 then is the defect
# that starved gpt-5.6-sol on a 1-act script (2026-09-15): requested 8192
# output, context_cap 8192, prompt ate the rest, finish_reason=length.
# A remote default leaves the output cap alone; the provider still
# enforces the real window.
DEFAULT_REMOTE_CONTEXT_WINDOW = 131072

# The Comfy API proxy surface. Verified 2026-06-01 against the bundled
# partner-node source: path from `comfy_api_nodes/nodes_openrouter.py`
# (OPENROUTER_CHAT_ENDPOINT) and base from `comfy_api_nodes/util/_helpers.py`
# (default_base_url -> args.comfy_api_base or https://api.comfy.org). The
# proxy path carries an `/api/` segment that the pre-verification best-guess
# omitted (BUG-LOCAL-297). Still env-overridable (OTR_COMFY_API_BASE /
# OTR_COMFY_CHAT_PATH) so a future proxy move needs no code change; a
# mismatch fails closed with a named error (never crashes Node 1). The base
# override is pinned to https on comfy.org hosts -- see _chat_url.
DEFAULT_BASE_URL = "https://api.comfy.org"
DEFAULT_CHAT_PATH = "/proxy/openrouter/api/v1/chat/completions"

# Credits OpenRouterLLMNode ids (operator 2026-09-15). Native OpenAIChatNode /
# ClaudeNode labels (bare gpt-5.6-terra, "Sonnet 5") are a different node
# family -- this backend posts to the OpenRouter proxy, so it uses the
# provider/model slugs. Do not add ~*-latest aliases; Credits rejects them.
COMFY_GPT_TERRA = "openai/gpt-5.6-terra"
COMFY_GPT_TERRA_PRO = "openai/gpt-5.6-terra-pro"
COMFY_GPT_LUNA = "openai/gpt-5.6-luna"
COMFY_GPT_LUNA_PRO = "openai/gpt-5.6-luna-pro"
COMFY_GPT_SOL = "openai/gpt-5.6-sol"
COMFY_GPT_SOL_PRO = "openai/gpt-5.6-sol-pro"
COMFY_CLAUDE_SONNET_5 = "anthropic/claude-sonnet-5"
# Added 2026-12-30 from the live OpenRouterLLMNode menu; optional picks, no
# workflow default moved. All six answered through Comfy that day, both freely
# and held to a JSON schema; none has written a whole episode yet.
COMFY_CLAUDE_OPUS_5 = "anthropic/claude-opus-5"
COMFY_CLAUDE_FABLE_5 = "anthropic/claude-fable-5"
COMFY_CLAUDE_HAIKU = "anthropic/claude-haiku-4.5"
COMFY_GROK_4_5 = "x-ai/grok-4.5"
COMFY_DEEPSEEK_V4_FLASH = "deepseek/deepseek-v4-flash"
COMFY_MISTRAL_MEDIUM = "mistralai/mistral-medium-3-5"

# Recommended slugs (the dropdown lead + the resolution fallback). Cheap
# Comfy Cloud graphs pin Sonnet 5 creative / Luna technical. Deluxe pins
# GPT 5.6 Sol on creative (profile override) and the same Luna technical.
# Luna is sent with reasoning_effort=none on the OpenRouter proxy (Credits
# widget label is off). Sonnet 5 cannot turn thinking fully off, so
# creative sends reasoning_effort=low. Sol omits the field (catalog
# default) and still gets the reasoning output floor.
COMFY_RECOMMENDED_CREATIVE_DEFAULT = COMFY_CLAUDE_SONNET_5
COMFY_RECOMMENDED_TECHNICAL_DEFAULT = COMFY_GPT_LUNA

# CURATED (operator directive 2026-07-04): ONE recognizable, NON-REASONING model
# per major brand, ordered cheapest -> premium. Reasoning models (deepseek-*-pro,
# perplexity sonar-reasoning/deep-research, *-thinking, gpt-5.5-pro, qwen *-max)
# are DELIBERATELY EXCLUDED -- they return empty / no-choices / time out on the
# writer's STRUCTURED-JSON slot calls (proven 2026-07-04: perplexity/sonar-
# reasoning-pro upstream-502'd the news_interpreter; the technical DEFAULT was
# also on a reasoning deepseek-v4-pro). Keep the writer's JSON path on
# text-completion models. gemini-3.5-flash is LIVE-PROVEN (Desktop, 2026-07-04).
#
# RE-CONFIRMED LIVE 2026-08-09, and read this before "modernising" the rule.
# GO_FORWARD had recorded this block as STALE -- the reasoning being that
# essentially every frontier SKU now advertises reasoning, so an exclusion of
# "reasoning models" supposedly no longer describes what the list does. That
# reading conflates two different things. The rule excludes reasoning-BRANDED
# SKUs (the -pro / -thinking / sonar-reasoning tiers) because they EMPIRICALLY
# BREAK STRUCTURED JSON; it never claimed the survivors cannot reason. The list
# still performs exactly that, which is why deepseek-v3.2 sits here labelled
# NON-reasoning while deepseek-*-pro does not.
# The re-confirmation was accidental and therefore worth trusting: an
# unrelated OpenRouter roundtable run on 2026-08-09 put `deepseek/deepseek-v4-pro`
# on a 3-model panel and it returned EMPTY CONTENT with finish_reason=length,
# having spent its entire token budget on hidden reasoning -- the exact failure
# this block was written about, on the exact SKU pattern it names, thirteen
# months of model churn later. The rule is load-bearing. Do not delete it; if
# the slugs need re-dating, that is a separate mechanical pass.
# 2026-09-15 operator pin: Sonnet 5 creative / Luna technical on cheap
# cloud SKUs; GPT 5.6 Sol creative / Luna technical on deluxe. That does
# NOT reopen reasoning-branded SKUs (deepseek-*-pro, sonar-reasoning,
# gpt-5.5-pro). Luna/Terra send effort=none so JSON passes do not buy
# thinking tokens; Sonnet 5 cannot turn reasoning off, so creative uses
# low. Sol stays on the combo as the deluxe creative pin.
COMFY_LLM_MODELS: tuple[str, ...] = (
    "google/gemini-3.5-flash",        # Gemini   -- LOW/cheap, fast, PROVEN 2026-07-04
    "deepseek/deepseek-v3.2",         # DeepSeek -- cheap general chat (NON-reasoning)
    "mistralai/mistral-large-2512",   # Mistral  -- mid, capable general model
    "x-ai/grok-4.20",                 # Grok     -- mid (kept so older saved graphs load)
    "openai/gpt-5.5",                 # ChatGPT  -- upper-mid (kept for older deluxe graphs)
    COMFY_GPT_TERRA,                  # ChatGPT  -- optional twin (effort=none)
    COMFY_GPT_TERRA_PRO,              # ChatGPT  -- optional pro twin (effort=none)
    COMFY_GPT_LUNA,                   # ChatGPT  -- shipping technical default (effort=none)
    COMFY_GPT_LUNA_PRO,               # ChatGPT  -- optional pro twin (effort=none)
    COMFY_GPT_SOL,                    # ChatGPT  -- deluxe creative pin (catalog default effort)
    COMFY_GPT_SOL_PRO,                # ChatGPT  -- optional pro twin
    COMFY_CLAUDE_SONNET_5,            # Claude   -- shipping cheap-cloud creative (effort=low)
    "anthropic/claude-opus-4.7",      # Claude   -- UPPER, kept on the combo
    COMFY_DEEPSEEK_V4_FLASH,          # DeepSeek -- cheapest, long context (effort=none)
    COMFY_CLAUDE_HAIKU,               # Claude   -- cheap, fast
    COMFY_MISTRAL_MEDIUM,             # Mistral  -- mid (effort=none)
    COMFY_GROK_4_5,                   # Grok     -- mid (always thinks; effort=low)
    COMFY_CLAUDE_OPUS_5,              # Claude   -- UPPER (effort=low)
    COMFY_CLAUDE_FABLE_5,             # Claude   -- premium (always thinks; effort=low)
)

# OpenRouterLLMNode widgets spell disable as ``off``. This backend posts the
# OpenRouter chat-completions proxy, whose vocabulary is ``none`` (Terra's
# catalog default_effort is medium -- omitting the field would buy thinking
# tokens). Sonnet 5 has no off/none; low is the cheapest legal setting.
_COMFY_REASONING_OFF = frozenset({
    COMFY_GPT_TERRA,
    COMFY_GPT_TERRA_PRO,
    COMFY_GPT_LUNA,
    COMFY_GPT_LUNA_PRO,
    # Both think at high effort unless told not to (OpenRouter's model list,
    # 2026-12-30).
    COMFY_DEEPSEEK_V4_FLASH,
    COMFY_MISTRAL_MEDIUM,
})
# Grok 4.5 and Fable 5 cannot stop thinking; Opus 5 is kept like Sonnet 5.
_COMFY_REASONING_LOW_REQUIRED = frozenset({
    COMFY_CLAUDE_SONNET_5,
    COMFY_CLAUDE_OPUS_5,
    COMFY_CLAUDE_FABLE_5,
    COMFY_GROK_4_5,
})
# These take no temperature.
_COMFY_NO_TEMPERATURE = frozenset({
    COMFY_CLAUDE_SONNET_5,
    COMFY_CLAUDE_OPUS_5,
    COMFY_CLAUDE_FABLE_5,
})

# NO TOKEN CAPS (operator, 2026-09-28: "no caps ... remove that whole
# feature"; PBUG-20260928-02), the same as the OpenRouter lane: a per-run
# ceiling that counts each call's output allowance as spend kills live runs.
# A request carries no max_tokens -- ComfyUI's own OpenRouter node posts to
# this same proxy without one -- so the model writes until it stops or
# reaches its own limit, and prepaid credits plus the queue-time wallet check
# are the money guard.
#
# The least room a reply needs after the prompt: the model's context window is
# a real limit, so a prompt that leaves less is refused before it is sent.
DEFAULT_MIN_OUTPUT_TOKENS = 1024
# 600 s, not 120: with no output cap a long reply can take minutes (a 37533-token
# reply took 160 s on 2026-09-28), and a proxy that must read the whole reply to
# bill it sends no bytes until it is done. A read timeout below that fails a call
# the provider has already charged for, and the retry charges it again.
DEFAULT_TIMEOUT_S = 600
DEFAULT_MAX_RETRIES = 2
# Live 2026-09-16: deluxe Foley/audio-in died on a single HTTP 401
# "Invalid Comfy API key" after many billed Sol/Luna calls. The same
# OTR_COMFY_API_KEY then returned 200 on a probe. The OpenRouter proxy
# flaps auth under a ledger_clean burst; 2 s of 5xx backoff is not
# enough. These are extra retries for 401/429 only.
DEFAULT_AUTH_FLAKE_RETRIES = 4
DEFAULT_AUTH_BACKOFF_CAP_S = 30.0

_RETRYABLE_STATUS = frozenset({401, 408, 409, 429, 500, 502, 503, 504})
_AUTH_FLAKE_STATUS = frozenset({401, 429})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ComfyCreditsError(RuntimeError):
    """Base for every Comfy Credits backend failure."""


class ComfyCreditsConfigError(ComfyCreditsError):
    """Comfy Credits was requested but the environment is not configured
    (disabled gate / missing auth token / unresolved slug / unset
    endpoint)."""


class ComfyCreditsCallFailedError(ComfyCreditsError):
    """The remote call failed after bounded retries. The run aborts; there
    is no mid-episode fall-back to a local model (the writer-level fallback
    only applies before the first validated call)."""


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------


def _env(name: str) -> str | None:
    v = otr_env.get(name)
    return v if v else None


def _int_env(name: str, default: int) -> int:
    raw = otr_env.get(name)
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return default


def _float_env(name: str) -> float | None:
    raw = otr_env.get(name)
    if not raw:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _slot_letter(repo_id: str) -> str:
    if repo_id == SLOT_A_ID:
        return "A"
    if repo_id == SLOT_B_ID:
        return "B"
    raise ComfyCreditsConfigError(
        f"not a Comfy Credits virtual row id: {repo_id!r} "
        f"(expected one of {sorted(COMFY_ROW_IDS)})"
    )


def resolve_context_window(slug: str, *, row_default: int | None = None) -> int:
    """The bound slug's advertised window, not the virtual row's 8192.

    Credits posts through Comfy's OpenRouter proxy. The two `comfy:slot-*`
    rows are static, so `row.context_window` is a local VRAM-shaped
    placeholder -- the same fiction the own-key OpenRouter lane already
    stopped clamping against. Read the OpenRouter catalog cache for the
    resolved slug. If that cache is cold and no OpenRouter key is present
    to heal it, use ``DEFAULT_REMOTE_CONTEXT_WINDOW`` rather than 8192.
    ``row_default`` is ignored when it is the local placeholder; a larger
    explicit default still wins.
    """
    from . import _otr_openrouter_backend as orb

    advertised = orb._advertised_context_window(slug)
    if advertised > 0:
        return advertised
    if orb.openrouter_enabled():
        healed = orb.resolve_context_window(
            slug, row_default=DEFAULT_REMOTE_CONTEXT_WINDOW)
        if healed > 0:
            return healed
    explicit = int(row_default or 0)
    if explicit > DEFAULT_CONTEXT_WINDOW:
        return explicit
    log.warning(
        "[ComfyCredits] %s has no context_length in the OpenRouter catalog "
        "cache; using remote default %d. Credits is the OpenRouter proxy "
        "-- never clamp against the virtual row's %d.",
        slug, DEFAULT_REMOTE_CONTEXT_WINDOW, DEFAULT_CONTEXT_WINDOW,
    )
    return DEFAULT_REMOTE_CONTEXT_WINDOW


def reasoning_effort_for_slug(slug: str) -> str | None:
    """Credits reasoning_effort for one catalog slug, or None to omit.

    Terra/Luna family: ``none`` on the OpenRouter proxy (Credits widget
    label is ``off`` -- same meaning, no thinking tokens). Sonnet 5:
    ``low`` (cheapest legal; the model cannot turn reasoning fully off).
    Sol/Sol-pro omit the field so Credits keeps the catalog default;
    generate() still lifts the reasoning output floor for those slugs.
    Other catalog rows omit the field so they keep the pre-2026-09-15
    payload.
    """
    s = str(slug or "").strip()
    if s in _COMFY_REASONING_OFF:
        return "none"
    if s in _COMFY_REASONING_LOW_REQUIRED:
        return "low"
    return None


def recommended_slug_for_slot(letter: str) -> str:
    """The recommended catalog slug for slot A (creative) / B (technical).
    Honours a per-slot env override, else the recommended constant."""
    up = letter.strip().upper()
    if up == "A":
        return (
            _env("OTR_COMFY_SLOT_A_DEFAULT")
            or COMFY_RECOMMENDED_CREATIVE_DEFAULT
        )
    if up == "B":
        return (
            _env("OTR_COMFY_SLOT_B_DEFAULT")
            or COMFY_RECOMMENDED_TECHNICAL_DEFAULT
            or COMFY_RECOMMENDED_CREATIVE_DEFAULT
        )
    return COMFY_RECOMMENDED_CREATIVE_DEFAULT


# ---------------------------------------------------------------------------
# Slot bindings (module-global, fed from the writer's widget values)
# ---------------------------------------------------------------------------

_slot_bindings: dict[str, str | None] = {"A": None, "B": None}


def _clean_slot_value(v: Any) -> str | None:
    """Normalize a slot-picker widget value to a real slug or None.

    Empty, whitespace, or a parenthesized UI sentinel such as
    ``(enable Comfy Credits)`` means "unset" for this run. This mirrors the
    OpenRouter lane and prevents a long-lived ComfyUI process from reusing a
    previous run's bound slug after the operator turns a slot back to the
    sentinel.
    """
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s or (s.startswith("(") and s.endswith(")")):
        return None
    return s


def set_slot_bindings(*, slot_a: Any = None, slot_b: Any = None) -> None:
    """Record this run's slot-picker slug bindings.

    The writer calls this once at the start of every run. Sentinel / empty
    values explicitly clear the per-run binding so resolution falls through to
    the env / recommended chain instead of leaking a previous run's slug.
    """
    _slot_bindings["A"] = _clean_slot_value(slot_a)
    _slot_bindings["B"] = _clean_slot_value(slot_b)


def clear_slot_bindings() -> None:
    _slot_bindings["A"] = None
    _slot_bindings["B"] = None


def resolve_slug(repo_id: str) -> str:
    """Resolve a `comfy:slot-a|b` handle to a real catalog slug.

    Chain: the operator's bound slot pick (verbatim, preserved even if a
    future catalog drops it) -> per-slot env override -> recommended
    constant. A bound slug not in the current catalog is kept with a warn
    (never silently swapped)."""
    letter = _slot_letter(repo_id)
    bound = _slot_bindings.get(letter)
    if bound:
        if bound not in COMFY_LLM_MODELS:
            log.warning(
                "[ComfyCredits] slot %s bound slug %r is not in the pinned "
                "catalog; using it verbatim (catalog may be stale).",
                letter, bound,
            )
        return bound
    return recommended_slug_for_slot(letter)


# ---------------------------------------------------------------------------
# Auth (module-global, fed by OTR_ComfyCredential, bound to its prompt)
# ---------------------------------------------------------------------------

_auth: dict[str, str] = {}


def set_auth(*, api_key: Any = None, prompt_id: Any = None) -> None:
    """Record the queue's Comfy API key for the credit-billed call.

    ComfyUI fills OTR_ComfyCredential's hidden input `api_key_comfy_org` at
    execution time and that node hands it here, once per queue. This is THE
    queue's credential, so an empty / non-string value CLEARS the previous
    queue's key rather than keeping it -- a credential-free queue must never
    spend a stale one (codex finding, 2026-09-19).

    ``prompt_id`` BINDS the key to the queue that supplied it (plan 0k, M1).
    Only the credential node sets auth now, so a later graph that lacks the
    node would otherwise find the previous queue's key still here;
    `_bearer()` refuses a key bound to a prompt that is no longer the one
    executing. The key is never logged or stamped into run meta."""
    _auth.clear()
    if isinstance(api_key, str) and api_key.strip():
        _auth["api_key"] = api_key.strip()
        if prompt_id:
            _auth["prompt_id"] = str(prompt_id)


def clear_auth() -> None:
    _auth.clear()


def _bearer() -> str | None:
    """The credential to send: the Comfy API key OTR_ComfyCredential bound
    for the prompt now executing. Nothing else -- and not a key bound to an
    earlier prompt, which is a stale key even though it is still held.

    A BOUND key is spent only while its own prompt is the one executing: if
    the executing prompt cannot be read, the key is refused rather than
    trusted (inside ComfyUI it is always readable during a queue; the case
    exists so the rule has no exception). A key set without a prompt id --
    a direct call outside any queue -- is returned as before."""
    key = _auth.get("api_key") or None
    bound = _auth.get("prompt_id")
    if key and bound:
        from ._otr_shared.cloud_media_backend import live_prompt_id
        if live_prompt_id() != bound:
            return None
    return key


# ---------------------------------------------------------------------------
# Usage tally (per run; reset by the writer each episode). A tally for the
# log, never a limit -- only a response's own usage block adds to it.
# ---------------------------------------------------------------------------

_run_token_total = 0


def reset_run_budget() -> None:
    global _run_token_total
    _run_token_total = 0


def _usage_tokens(body: dict) -> int:
    """Provider-reported tokens for one response; 0 when it reported none.
    Never an estimate: counting the output allowance instead of the bill
    would charge a run for tokens the provider had barely billed."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return 0
    try:
        total = int(usage.get("total_tokens") or 0)
    except (TypeError, ValueError):
        total = 0
    if total > 0:
        return total
    try:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, prompt + completion)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _post_comfy_chat_completion(
    *, url: str, bearer: str, payload: dict, timeout_s: int,
) -> dict:
    """POST one chat-completion to the Comfy proxy and return parsed JSON.

    Isolated so tests patch it with a fake (no network in CI)."""
    return provider_http.request_json(
        "POST", url, payload=payload, timeout_s=timeout_s,
        headers={"Authorization": f"Bearer {bearer}", "X-Title": "OldTimeRadio"})


#: Where the Comfy API key may be sent: api.comfy.org, or another https host
#: under comfy.org (registry review, 2026-11-29 -- the override used to send
#: the key as a Bearer header to any host it named).
COMFY_API_HOSTS = ("api.comfy.org",)
COMFY_API_DOMAINS = ("comfy.org",)


def _chat_url() -> str:
    # OTR_COMFY_API_BASE is honoured only on https to a comfy.org host (or a
    # loopback fake while OTR_TEST_MODE=1); any other value is ignored with a
    # warning and the default base is used.
    base = credential_origin.pinned_base_url(
        _env("OTR_COMFY_API_BASE"), default=DEFAULT_BASE_URL,
        setting="OTR_COMFY_API_BASE",
        allowed_hosts=COMFY_API_HOSTS, allowed_domains=COMFY_API_DOMAINS)
    path = _env("OTR_COMFY_CHAT_PATH") or DEFAULT_CHAT_PATH
    if not path.startswith("/"):
        path = "/" + path
    return base + path


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class ComfyCreditsBackend:
    """LoaderBackend adapter for credit-billed Comfy partner-node models.

    `load()` builds a provider-tagged cache_entry carrying the resolved
    slug -- no weights, no tokenizer, zero local VRAM. `generate()` posts
    the chat request behind bounded retries and logs the provider's
    reported usage. `unload()`
    is a no-op (nothing is resident; the resident local model is never
    touched -- C2 no-evict)."""

    def load(self, repo_id: str, row: Any, policy: Any = None) -> dict[str, Any]:
        # S1 policy contract: remote lane -- asserts the lane_allowlist
        # admits it (defense in depth behind request_slot's backstop) and
        # deliberately IGNORES every hardware field; zero local compute.
        # Auth stays the hidden comfy-org API-key input captured by set_auth()
        # from the writer's run() -- the policy carries NO credentials.
        if policy is not None and not policy.admits_lane("comfy_credits"):
            raise ComfyCreditsConfigError(
                f"{repo_id}: 'comfy_credits' lane is not admitted by the "
                f"profile lane_allowlist {list(policy.lane_allowlist)}."
            )
        if not _bearer():
            # The same static text the cloud media lanes raise, so the user
            # gets one set of steps whichever lane stops first. It never
            # carries a credential.
            from ._otr_shared.cloud_media_backend import NO_CREDENTIAL_HINT
            raise ComfyCreditsConfigError(
                f"{repo_id} selected, but {NO_CREDENTIAL_HINT}")
        letter = _slot_letter(repo_id)
        slug = resolve_slug(repo_id)
        # The window belongs to the SLUG, not the static virtual row.
        # Reading it from the row capped every Credits model at 8192 and
        # `fit_output_tokens` then strangled the OpenRouter-proxy call.
        context_window = resolve_context_window(
            slug,
            row_default=getattr(row, "context_window", DEFAULT_CONTEXT_WINDOW),
        )
        cache_entry: dict[str, Any] = {
            "provider": PROVIDER,
            "model_id": repo_id,          # the virtual handle
            "slot_letter": letter,        # "A" / "B"
            "slug": slug,                 # the resolved real model id
            "context_cap": context_window,
            "context_window": context_window,
            "temperature_override": _float_env(f"OTR_COMFY_{letter}_TEMP"),
            # no "model" / "tokenizer" keys: the generate-fn factory
            # branches on provider BEFORE requiring them.
        }
        log.info(
            "[ComfyCredits] load slot=%s handle=%s slug=%s ctx=%d "
            "(credit-billed, 0 local VRAM)",
            letter, repo_id, slug, context_window,
        )
        return cache_entry

    def generate(
        self,
        model: Any,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        stop: Any = None,
        response_format: dict | None = None,
        **_ignored: Any,
    ) -> str:
        """Run one credit-billed chat completion and return the decoded
        string. `model` is the cache_entry from load(). Sends no max_tokens
        (no caps), retries transient failures a bounded number of times,
        then aborts cleanly."""
        require_full_output = bool(getattr(
            messages, "_otr_require_full_output_budget", False,
        ))
        reserve_remaining = bool(getattr(
            messages, "_otr_reserve_remaining_output_capacity", False,
        ))
        bounded_capacity = reserve_remaining and max_new_tokens is not None
        fail_on_output_limit = bool(getattr(
            messages, "_otr_fail_on_output_limit", False,
        ))
        cache_entry = model
        bearer = _bearer()
        if not bearer:
            raise ComfyCreditsConfigError(
                "No Comfy credential available. Log in to a Comfy account "
                "(or set a Comfy API key) so ComfyUI injects the hidden "
                "auth into the writer node. See "
                "https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
                "main/apple/comfy-credits-setup.md."
            )
        slug = cache_entry.get("slug") or resolve_slug(cache_entry["model_id"])
        effort = reasoning_effort_for_slug(slug)

        # NO OUTPUT CAP: no max_tokens on the wire. The model's context window
        # is the one limit left, and it is the model's: a prompt that leaves no
        # room to answer, or too little for an artifact that must arrive whole,
        # is refused here before any credit moves.
        min_room = _int_env("OTR_COMFY_MIN_OUTPUT_TOKENS", DEFAULT_MIN_OUTPUT_TOKENS)
        must_fit_whole = require_full_output or bounded_capacity
        # A piece that must arrive whole needs room for itself -- even when it
        # is smaller than the usual minimum.
        needed = max(1, int(max_new_tokens or 0)) if must_fit_whole else min_room
        try:
            fit_output_tokens(
                needed,
                context_cap=int(cache_entry.get("context_cap") or DEFAULT_CONTEXT_WINDOW),
                prompt_tokens=estimate_prompt_tokens(messages),
                min_output_tokens=min(min_room, needed),
                label=f"Comfy Credits {slug}",
                require_full=must_fit_whole,
            )
        except GenerationContextOverflowError as exc:
            raise ComfyCreditsConfigError(str(exc)) from exc
        temp = (
            cache_entry.get("temperature_override")
            if cache_entry.get("temperature_override") is not None
            else temperature
        )

        payload: dict[str, Any] = {
            "model": slug,
            "messages": messages,
        }
        if temp is not None and slug not in _COMFY_NO_TEMPERATURE:
            payload["temperature"] = float(temp)
        if effort:
            payload["reasoning_effort"] = effort
        if stop:
            payload["stop"] = [s for s in stop if s]
        if response_format is not None:
            payload["response_format"] = response_format

        return self._post_with_retries(
            bearer=bearer, payload=payload, slug=slug,
            fail_on_output_limit=fail_on_output_limit,
        )

    def unload(self, model: Any) -> None:  # noqa: ARG002
        """No-op: a credit-billed entry holds no VRAM and no resident
        weights, and must never touch the resident local model (C2)."""
        return None

    # --- internals ------------------------------------------------------

    @staticmethod
    def _account_usage(slug: str, body: dict) -> None:
        """Add one billed response to the run tally and log the provider's
        own number. Called before the text is validated, so a response that
        then fails is still counted -- it was still billed."""
        global _run_token_total
        used = _usage_tokens(body)
        _run_token_total += used
        if used:
            log.info(
                "[ComfyCredits] %s used %d tokens | run so far: %d tokens",
                slug, used, _run_token_total,
            )
        else:
            log.info(
                "[ComfyCredits] %s reported no usage | run so far: %d tokens",
                slug, _run_token_total,
            )

    def _post_with_retries(
        self, *, bearer: str, payload: dict, slug: str,
        fail_on_output_limit: bool = False,
    ) -> str:
        url = _chat_url()
        timeout_s = _int_env("OTR_COMFY_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        max_retries = _int_env("OTR_COMFY_MAX_RETRIES", DEFAULT_MAX_RETRIES)
        auth_retries = min(
            8,
            _int_env("OTR_COMFY_AUTH_RETRIES", DEFAULT_AUTH_FLAKE_RETRIES),
        )
        last_err = ""
        tries = 0
        for attempt in range(max(max_retries, auth_retries) + 1):
            tries = attempt + 1
            token = _bearer() or bearer
            try:
                result = _post_comfy_chat_completion(
                    url=url, bearer=token, payload=payload, timeout_s=timeout_s,
                )
            except Exception as exc:  # noqa: BLE001 -- network/transport error
                last_err = f"transport error: {type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    log.warning(
                        "[ComfyCredits] attempt %d failed (%s) -- retry",
                        tries, last_err,
                    )
                    self._sleep_backoff(attempt)
                    continue
                break

            status = int(result.get("status_code") or 0)
            if status == 200:
                self._account_usage(slug, result.get("json") or {})
                return self._extract_text(
                    result, slug=slug,
                    structured=payload.get("response_format") is not None,
                    fail_on_output_limit=fail_on_output_limit,
                )

            last_err = f"HTTP {status}: {self._error_snippet(result)}"
            if status == 402:
                raise ComfyCreditsCallFailedError(
                    f"Comfy Credits call to {slug} failed after {tries} "
                    f"attempt(s): {last_err}. The Comfy account has no "
                    f"credits left (HTTP 402 Payment Required). Top up at "
                    f"cloud.comfy.org. This is not an endpoint-config error. "
                    f"Aborting the run (no mid-episode fall-back to local)."
                )
            cap = auth_retries if status in _AUTH_FLAKE_STATUS else max_retries
            if status in _RETRYABLE_STATUS and attempt < cap:
                log.warning(
                    "[ComfyCredits] attempt %d retryable (%s)",
                    tries, last_err,
                )
                self._sleep_backoff(attempt, status=status)
                continue
            break

        raise ComfyCreditsCallFailedError(
            f"Comfy Credits call to {slug} failed after {tries} "
            f"attempt(s): {last_err}. Endpoint was {url!r} -- if this is the "
            f"first credit-billed run, confirm OTR_COMFY_API_BASE / "
            f"OTR_COMFY_CHAT_PATH against the live Comfy proxy. Aborting the "
            f"run (no mid-episode fall-back to local)."
        )

    @staticmethod
    def _sleep_backoff(attempt: int, *, status: int | None = None) -> None:
        if status in _AUTH_FLAKE_STATUS:
            delay = min(DEFAULT_AUTH_BACKOFF_CAP_S, 2.0 * (2 ** attempt))
        else:
            delay = min(2.0, 0.25 * (2 ** attempt))
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _extract_text(
        result: dict, *, slug: str, structured: bool = False,
        fail_on_output_limit: bool = False,
    ) -> str:
        body = result.get("json") or {}
        if otr_env.get("OTR_COMFY_DEBUG_RAW") == "1":
            log.info("[ComfyCredits] raw %s response: %s", slug, json.dumps(body)[:1500])
        choices = body.get("choices") or []
        if not choices:
            raise ComfyCreditsCallFailedError(
                f"Comfy Credits {slug} returned no choices: {str(body)[:300]}"
            )
        if choices[0].get("finish_reason") == "length":
            if fail_on_output_limit:
                raise ComfyCreditsCallFailedError(
                    f"Comfy Credits {slug} exhausted the provider output "
                    "capacity; the partial artifact is not eligible for reroll"
                )
            log.warning(
                "[ComfyCredits] %s hit finish_reason=length -- the reply "
                "reached the model's own output limit (no cap is sent); a "
                "downstream JSON parse may fail.",
                slug,
            )
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") for p in content
                if isinstance(p, dict) and p.get("type") in (None, "text")
            )
        # Only where the reply is parsed as JSON: anywhere else the model's
        # private reasoning would be spoken as a character's line.
        if (structured and (not isinstance(content, str) or not content)
                and message.get("reasoning")):
            content = str(message.get("reasoning"))
        if not isinstance(content, str) or not content:
            raise ComfyCreditsCallFailedError(
                f"Comfy Credits {slug} returned empty message content "
                f"(finish_reason={choices[0].get('finish_reason')!r})."
            )
        return content

    @staticmethod
    def _error_snippet(result: dict) -> str:
        body = result.get("json")
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:200]
            msg = body.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:200]
        text = result.get("text") or ""
        return str(text)[:200]


def make_comfy_credits_generate_fn(cache_entry: dict, *, response_format: dict | None = None):
    """Return a generate_fn closure for a provider-tagged Comfy cache_entry.

    Matches the signature every OTR generate_fn uses --
    ``(messages, *, temperature, max_new_tokens, stop=None) -> str`` -- so
    the loader factory (`make_generate_fn`) and the writer's
    `_build_truncating_generate_fn` return it unchanged when ``cache_entry["provider"] == "comfy_credits"``.
    """
    backend = ComfyCreditsBackend()
    bound_rf = response_format

    def generate_fn(messages, *, temperature=None, max_new_tokens=None,
                    stop=None, response_format=None):
        rf = response_format if response_format is not None else bound_rf
        _reply = backend.generate(
            cache_entry,
            messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            stop=stop,
            response_format=rf,
        )
        # CLOUD RUNAWAY GUARD (2026-08-13) -- see _otr_decode_guard.
        # Post-hoc, because an HTTP call has no token loop to watch. It cannot
        # save the spend; it stops a degenerate reply reaching the ledger and
        # raises the same rerollable phase the local guard raises.
        try:
            from ._otr_decode_guard import assert_no_verbatim_cycle
        except ImportError:  # pragma: no cover - flat/standalone import path
            from _otr_decode_guard import (  # type: ignore
                assert_no_verbatim_cycle,
            )
        assert_no_verbatim_cycle(_reply, label="comfy_credits")
        return _reply

    generate_fn._otr_comfy_credits = True  # type: ignore[attr-defined]
    generate_fn._otr_response_format = bound_rf  # type: ignore[attr-defined]
    return generate_fn


__all__ = [
    "COMFY_BACKEND_KEY",
    "PROVIDER",
    "SLOT_A_ID",
    "SLOT_B_ID",
    "COMFY_ROW_IDS",
    "COMFY_LLM_MODELS",
    "COMFY_GPT_TERRA",
    "COMFY_GPT_TERRA_PRO",
    "COMFY_GPT_LUNA",
    "COMFY_GPT_LUNA_PRO",
    "COMFY_GPT_SOL",
    "COMFY_GPT_SOL_PRO",
    "COMFY_CLAUDE_SONNET_5",
    "COMFY_RECOMMENDED_CREATIVE_DEFAULT",
    "COMFY_RECOMMENDED_TECHNICAL_DEFAULT",
    "reasoning_effort_for_slug",
    "resolve_context_window",
    "DEFAULT_CONTEXT_WINDOW",
    "DEFAULT_REMOTE_CONTEXT_WINDOW",
    "DEFAULT_MIN_OUTPUT_TOKENS",
    "ComfyCreditsError",
    "ComfyCreditsConfigError",
    "ComfyCreditsCallFailedError",
    "recommended_slug_for_slot",
    "resolve_slug",
    "set_slot_bindings",
    "clear_slot_bindings",
    "set_auth",
    "clear_auth",
    "reset_run_budget",
    "ComfyCreditsBackend",
    "make_comfy_credits_generate_fn",
]
