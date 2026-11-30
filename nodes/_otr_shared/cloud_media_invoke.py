"""Cloud partner-node invocation bridge -- S0 (pass04 sec 3).

    invoke_partner_node(node_key, inputs, *, timeout_s) -> PartnerResult

- ONE backend-owned asyncio event-loop thread; partner-node coroutines
  run there while the CALLING (ComfyUI executor) thread blocks in a
  watchdog loop.
- The session is resolved INTERNALLY from the current prompt context
  (comfy_execution.utils.get_executing_context) -- never a parameter.
  Headless smokes/tests bind one explicitly via bind_prompt_id().
- Watchdog (S0 promotion requirement): while blocked, every tick the
  caller checks the ComfyUI interrupt flag (-> cancel + INTERRUPTED)
  and emits a ProgressBar heartbeat at least every 30s so the queue
  shows life during long provider polls.
- Provider outputs are normalized to a streamed temp file under the
  session cache root (whole media is never held in memory here); the
  per-modality canonicalizers (S1-S3) take it from there.
- Every failure maps onto the canonical CloudErrorCode taxonomy and
  settles the budget reservation honestly: provider-said-no releases,
  ambiguous outcomes (timeout / interrupt / corrupt download) bill the
  estimate.

Cold-import-clean: stdlib only at module scope. comfy / torch / yaml /
provider imports are all lazy, inside the code paths that need them.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import importlib
import inspect
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .cloud_media_backend import (
    CloudErrorCode,
    CloudMediaError,
    get_or_create_session,
    is_auth_failure_message,
    is_content_policy_message,
    is_wallet_empty_message,
)
from .cloud_media_canonical import PartnerResult, validate_partner_result
from .._otr_error_text import redact_paths as _redact_paths
from .google_image_model_ids import resolve_selector_to_model_id

__all__ = [
    "invoke_partner_node",
    "bind_prompt_id",
    "current_prompt_id",
    "stash_comfy_api_key",
    "partner_rows",
    "PARTNER_NODES_YAML",
    "WATCHDOG_TICK_S",
    "HEARTBEAT_EVERY_S",
]

PARTNER_NODES_YAML = Path(__file__).resolve().parent / "partner_nodes.yaml"

#: how often the blocked caller wakes to check interrupt/timeout.
WATCHDOG_TICK_S = 5.0
#: heartbeat cadence; the S0 requirement is "every tick (<=30s)".
HEARTBEAT_EVERY_S = 20.0
#: grace wait for the coroutine to unwind after a cancel.
_CANCEL_UNWIND_S = 5.0

_USAGE_SOURCE = "ComfyUI-OldTimeRadio"

_CONTENT_TYPE_BY_RETURN = {
    "VIDEO": ("video/mp4", ".mp4"),
    "AUDIO": ("audio/wav", ".wav"),
    "IMAGE": ("image/png", ".png"),
    "STRING": ("text/plain", ".txt"),
}
_CONTENT_TYPE_BY_EXT = {
    ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
    ".ogg": "audio/ogg", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".webp": "image/webp",
}

# ---------------------------------------------------------------------------
# Prompt context (pass04: "session resolved internally, never a parameter")
# ---------------------------------------------------------------------------

_PROMPT_ID_OVERRIDE: contextvars.ContextVar = contextvars.ContextVar(
    "otr_cloud_prompt_id", default=None)


@contextlib.contextmanager
def bind_prompt_id(prompt_id: str):
    """Explicit prompt binding for headless smokes and tests. Inside a
    real ComfyUI execution the executing context supplies it instead."""
    token = _PROMPT_ID_OVERRIDE.set(prompt_id)
    try:
        yield
    finally:
        _PROMPT_ID_OVERRIDE.reset(token)


def stash_comfy_api_key(api_key) -> bool:
    """Called once per queue by OTR_ComfyCredential -- the one node that
    receives the `api_key_comfy_org` hidden input (plan 0k: a V1 node that
    declares it leaks it into /history when it raises). Binds the key to
    THIS prompt so every partner call under it (including fan-out workers,
    which re-attach the prompt id) opens its session with it.
    Best-effort: no key or no Comfy context stores nothing, and the lane
    then fails closed at resolve_auth -- never here, never for a graph
    that runs no partner engine."""
    if not isinstance(api_key, str) or not api_key.strip():
        return False
    try:
        prompt_id = current_prompt_id()
    except Exception:  # noqa: BLE001 -- unit tests / bare calls have no context
        return False
    from .cloud_media_backend import stash_prompt_api_key
    return stash_prompt_api_key(prompt_id, api_key)


def current_prompt_id() -> str:
    bound = _PROMPT_ID_OVERRIDE.get()
    if bound:
        return bound
    try:
        from comfy_execution.utils import get_executing_context
        ctx = get_executing_context()
    except Exception:
        ctx = None
    if ctx is not None and getattr(ctx, "prompt_id", None):
        return ctx.prompt_id
    raise CloudMediaError(
        CloudErrorCode.MALFORMED_CONFIG,
        "no prompt context: invoke_partner_node must run inside a ComfyUI "
        "execution, or under bind_prompt_id(...) for headless smokes",
    )


# ---------------------------------------------------------------------------
# Partner-node pin table (partner_nodes.yaml, chunk 2 of S0)
# ---------------------------------------------------------------------------

_ROWS_LOCK = threading.Lock()
_ROWS_CACHE: Optional[dict] = None


def partner_rows() -> dict:
    """Rows keyed by node_key; schema pin-2026-07-02 (class_name,
    function, import_path, inputs.{hidden,required,optional},
    provider_id, return_types, selected_output, status)."""
    global _ROWS_CACHE
    with _ROWS_LOCK:
        if _ROWS_CACHE is None:
            try:
                import yaml  # lazy: module stays stdlib-clean at import
                with open(PARTNER_NODES_YAML, "r", encoding="utf-8") as fh:
                    doc = yaml.safe_load(fh)
                rows = doc["rows"]
            except CloudMediaError:
                raise
            except Exception as exc:
                raise CloudMediaError(
                    CloudErrorCode.MALFORMED_CONFIG,
                    f"cannot load partner pin table {PARTNER_NODES_YAML}: "
                    f"{exc}",
                )
            if not isinstance(rows, dict) or not rows:
                raise CloudMediaError(
                    CloudErrorCode.MALFORMED_CONFIG,
                    f"partner pin table has no rows: {PARTNER_NODES_YAML}",
                )
            _ROWS_CACHE = rows
        return _ROWS_CACHE


def _set_rows_for_tests(rows: Optional[dict]) -> None:
    global _ROWS_CACHE
    with _ROWS_LOCK:
        _ROWS_CACHE = rows


def _row_for(node_key: str) -> dict:
    rows = partner_rows()
    row = rows.get(node_key)
    if row is None:
        raise CloudMediaError(
            CloudErrorCode.MALFORMED_CONFIG,
            f"unknown partner node_key {node_key!r} (pin table has "
            f"{len(rows)} rows; if the partner menu moved, update the pack -- "
            f"in a git clone, regenerate the table with "
            f"scripts/otr_pin_partner_nodes.py)",
        )
    status = str(row.get("status", "")).upper()
    if status != "OK":
        raise CloudMediaError(
            CloudErrorCode.UNSUPPORTED_SCHEMA,
            f"partner row {node_key!r} pinned status={status!r} (not OK); "
            f"update the pack (in a git clone, re-pin against the live "
            f"comfy_api_nodes with scripts/otr_pin_partner_nodes.py)",
        )
    return row


def _declared_input_names(row: dict) -> tuple[set, set, set]:
    inputs = row.get("inputs") or {}
    required = set((inputs.get("required") or {}).keys())
    optional = set((inputs.get("optional") or {}).keys())
    hidden = set((inputs.get("hidden") or {}).keys())
    return required, optional, hidden


def _validate_declared_inputs(row: dict, node_key: str, inputs: dict) -> dict:
    """Fail before provider/session work when adapter kwargs drift from the
    pinned Partner schema.

    The adapter owns required/optional real inputs. Hidden auth/usage inputs are
    allowed only when declared because the bridge may add or preserve them, but
    hidden inputs do not satisfy the adapter's required real-input contract.
    """
    if not isinstance(inputs, dict):
        raise CloudMediaError(
            CloudErrorCode.MALFORMED_CONFIG,
            f"{node_key}: partner inputs must be a dict, got "
            f"{type(inputs).__name__}",
        )
    required, optional, hidden = _declared_input_names(row)
    declared = required | optional | hidden
    supplied = set(inputs)
    missing = sorted(required - supplied)
    if missing:
        raise CloudMediaError(
            CloudErrorCode.MALFORMED_CONFIG,
            f"{node_key}: adapter omitted required Partner input(s) "
            f"{missing}; declared required inputs are {sorted(required)}",
        )
    extra = sorted(supplied - declared)
    if extra:
        raise CloudMediaError(
            CloudErrorCode.MALFORMED_CONFIG,
            f"{node_key}: adapter emitted undeclared Partner input(s) "
            f"{extra}; declared inputs are {sorted(declared)}",
        )
    return dict(inputs)


def _resolve_node_class(row: dict):
    """Import the pinned partner class directly via its import_path --
    no dependency on the full NODE_CLASS_MAPPINGS registry, so headless
    smokes work with just the ComfyUI repo on sys.path."""
    import_path = row.get("import_path", "")
    class_name = row.get("class_name", "")
    try:
        mod = importlib.import_module(import_path)
        return getattr(mod, class_name)
    except Exception as exc:
        raise CloudMediaError(
            CloudErrorCode.UNSUPPORTED_SCHEMA,
            f"cannot resolve pinned partner class {import_path}."
            f"{class_name}: {exc}",
        )


# ---------------------------------------------------------------------------
# Backend-owned event loop (ONE daemon thread for all partner calls)
# ---------------------------------------------------------------------------

_LOOP_LOCK = threading.Lock()
_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _ensure_loop() -> asyncio.AbstractEventLoop:
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None or _LOOP.is_closed():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="otr-cloud-media-loop",
                daemon=True,
            )
            thread.start()
            _LOOP = loop
        return _LOOP


# ---------------------------------------------------------------------------
# Watchdog seams (monkeypatchable offline; lazy comfy imports live here)
# ---------------------------------------------------------------------------


def _interrupt_requested() -> bool:
    try:
        from comfy import model_management
        return bool(model_management.processing_interrupted())
    except Exception:
        return False


_HEARTBEAT_WARNED = False


def _emit_heartbeat(node_key: str, elapsed_s: float, timeout_s: float) -> None:
    """Progress keep-alive via the executor progress API. Telemetry
    only -- a broken heartbeat logs LOUDLY once and never kills the
    provider call."""
    global _HEARTBEAT_WARNED
    try:
        from comfy.utils import ProgressBar
        total = max(int(timeout_s), 1)
        bar = ProgressBar(total)
        bar.update_absolute(min(int(elapsed_s), total - 1), total)
    except Exception as exc:
        if not _HEARTBEAT_WARNED:
            _HEARTBEAT_WARNED = True
            print(f"[cloud_media] WARNING heartbeat unavailable for "
                  f"{node_key}: {_redact_paths(str(exc))} (provider call continues)")


def _cancel_and_unwind(fut: concurrent.futures.Future) -> None:
    fut.cancel()
    with contextlib.suppress(Exception):
        fut.result(timeout=_CANCEL_UNWIND_S)


def _run_with_watchdog(coro, *, timeout_s: float, node_key: str) -> Any:
    loop = _ensure_loop()
    fut = asyncio.run_coroutine_threadsafe(coro, loop)
    start = time.monotonic()
    last_beat = start
    while True:
        remaining = timeout_s - (time.monotonic() - start)
        if remaining <= 0:
            _cancel_and_unwind(fut)
            raise CloudMediaError(
                CloudErrorCode.TIMEOUT,
                f"{node_key} exceeded timeout_s={timeout_s:.0f}",
            )
        try:
            return fut.result(timeout=min(WATCHDOG_TICK_S, remaining))
        except concurrent.futures.TimeoutError:
            pass
        except concurrent.futures.CancelledError:
            raise CloudMediaError(
                CloudErrorCode.INTERRUPTED,
                f"{node_key} coroutine cancelled",
            )
        if _interrupt_requested():
            _cancel_and_unwind(fut)
            raise CloudMediaError(
                CloudErrorCode.INTERRUPTED,
                f"{node_key} cancelled by user interrupt",
            )
        now = time.monotonic()
        if now - last_beat >= HEARTBEAT_EVERY_S:
            _emit_heartbeat(node_key, now - start, timeout_s)
            last_beat = now


@contextlib.contextmanager
def _headless_prompt_server_progress_sink():
    """Comfy API nodes send progress through PromptServer.instance. Direct
    headless smokes have no server, so provide a no-op sink only in that case."""
    try:
        from server import PromptServer
    except Exception:
        yield
        return
    current = getattr(PromptServer, "instance", None)
    if current is not None and callable(getattr(current, "send_progress_text", None)):
        yield
        return

    class _NoopPromptServer:
        def send_progress_text(self, *_args, **_kwargs):
            return None

    stub = _NoopPromptServer()
    try:
        PromptServer.instance = stub
        yield
    finally:
        if getattr(PromptServer, "instance", None) is stub:
            PromptServer.instance = current


# ---------------------------------------------------------------------------
# The partner call itself (runs on the loop thread)
# ---------------------------------------------------------------------------


async def _call_partner(row: dict, kwargs: dict) -> Any:
    node_cls = _resolve_node_class(row)
    fn_name = row.get("function", "")
    # V3 IO.ComfyNode contract (comfy_api.latest._io): hidden inputs
    # (api_key_comfy_org / unique_id / comfy_usage_source)
    # are NOT execute() kwargs -- the framework delivers them via
    # PREPARE_CLASS_CLONE(v3_data) -> cls.hidden (a HiddenHolder). Passing them as
    # kwargs makes execute() raise "unexpected keyword argument 'api_key_comfy_org'"
    # (every comfy_api_nodes partner is a V3 node: Ideogram/Flux/
    # Seedream/Pixverse ...). Route hidden through the clone; only the real inputs
    # go to EXECUTE_NORMALIZED_ASYNC. Legacy V1 nodes keep the kwargs path.
    if hasattr(node_cls, "PREPARE_CLASS_CLONE"):
        return await _call_partner_v3(node_cls, row, fn_name, kwargs)
    target = getattr(node_cls, fn_name, None)
    if target is None:
        raise CloudMediaError(
            CloudErrorCode.UNSUPPORTED_SCHEMA,
            f"pinned function {fn_name!r} missing on "
            f"{row.get('class_name')!r}; this ComfyUI and the pack's partner "
            f"pin table disagree -- update both (in a git clone, re-pin with "
            f"scripts/otr_pin_partner_nodes.py)",
        )
    bound = None
    try:
        bound = getattr(node_cls(), fn_name)
    except Exception:
        bound = target  # classmethod/static or non-instantiable V3 class
    result = bound(**kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


async def _call_partner_v3(node_cls, row: dict, fn_name: str,
                           kwargs: dict) -> Any:
    """Invoke a V3 ``IO.ComfyNode`` partner: split the hidden inputs out of
    kwargs (they must not reach ``execute()``), build a class clone whose
    ``cls.hidden`` HiddenHolder carries them, and call the normalized entry with
    only the real inputs. ``hidden_inputs`` is keyed by the Hidden ENUM VALUE
    (the uppercase TYPE, e.g. ``API_KEY_COMFY_ORG``) per HiddenHolder.from_dict --
    the pin's ``inputs.hidden`` maps each lowercase name -> that TYPE."""
    # name -> TYPE. The pin stores the KEY only: every hidden TYPE is the key
    # uppercased (verified across all 56 entries), and writing the uppercase
    # form down put a credential-bearing literal in a shipped file
    # (PBUG-20260902-04). Derive, never store.
    hidden_map = {
        name: (typ if typ else str(name).upper())
        for name, typ in ((row.get("inputs") or {}).get("hidden") or {}).items()
    }
    hidden_inputs: dict = {}
    real_inputs: dict = {}
    for key, val in kwargs.items():
        type_name = hidden_map.get(key)
        if type_name is not None:
            hidden_inputs[str(type_name)] = val
        else:
            real_inputs[key] = val
    clone = node_cls.PREPARE_CLASS_CLONE({"hidden_inputs": hidden_inputs})
    with _headless_prompt_server_progress_sink():
        if row.get("class_name") == "GeminiNanoBanana2V2":
            return await _call_gemini_nano_banana2_v2(clone, real_inputs)
        entry = fn_name or getattr(clone, "FUNCTION", "EXECUTE_NORMALIZED_ASYNC")
        fn = getattr(clone, entry, None)
        if fn is None:
            raise CloudMediaError(
                CloudErrorCode.UNSUPPORTED_SCHEMA,
                f"pinned function {entry!r} missing on V3 node "
                f"{row.get('class_name')!r}; this ComfyUI and the pack's "
                f"partner pin table disagree -- update both (in a git clone, "
                f"re-pin with scripts/otr_pin_partner_nodes.py)",
            )
        result = fn(**real_inputs)
        if inspect.isawaitable(result):
            result = await result
        return result


async def _call_gemini_nano_banana2_v2(cls, inputs: dict) -> Any:
    """Invoke Gemini Nano Banana 2 without the partner node's invalid
    thinkingConfig.

    The live V2 partner node requires model["thinking_level"] and always sends
    generationConfig.thinkingConfig. Vertex rejects that field for the currently
    pinned Nano Banana image models, after accepting the same request shape with
    model/resolution/aspect_ratio. Keep the pinned auth/session/sync_op path,
    but omit thinkingConfig from the request body.
    """
    from comfy_api.latest import IO
    from comfy_api_nodes.apis.gemini import (
        GeminiContent,
        GeminiGenerateContentResponse,
        GeminiImageConfig,
        GeminiImageGenerateContentRequest,
        GeminiImageGenerationConfig,
        GeminiPart,
        GeminiRole,
        GeminiSystemInstructionContent,
        GeminiTextPart,
    )
    from comfy_api_nodes.nodes_gemini import (
        calculate_tokens_price,
        create_image_parts,
        get_image_from_response,
        get_text_from_response,
    )
    from comfy_api_nodes.util import (
        ApiEndpoint,
        get_number_of_images,
        sync_op,
        validate_string,
    )

    prompt = str(inputs.get("prompt") or "")
    model = inputs.get("model") or {}
    response_modalities = str(inputs.get("response_modalities") or "IMAGE")
    system_prompt = str(inputs.get("system_prompt") or "")
    temperature = float(inputs.get("temperature", 1.0))
    top_p = float(inputs.get("top_p", 0.95))

    validate_string(prompt, strip_whitespace=True, min_length=1)
    model_choice = model["model"]
    # Resolution lives in _otr_shared/google_image_model_ids.py (identity
    # fallthrough included) so the provenance collector reads the SAME table
    # this call does; a second copy of the mapping is exactly the drift that
    # hid two shipped model ids from the guard.
    model_id = resolve_selector_to_model_id(model_choice)

    images = model.get("images") or {}
    parts = [GeminiPart(text=prompt)]
    if images:
        image_tensors = [t for t in images.values() if t is not None]
        if image_tensors:
            if sum(get_number_of_images(t) for t in image_tensors) > 14:
                raise ValueError(
                    "The current maximum number of supported images is 14.")
            parts.extend(await create_image_parts(cls, image_tensors))
    files = model.get("files")
    if files is not None:
        parts.extend(files)

    image_config = GeminiImageConfig(imageSize=model["resolution"])
    if model["aspect_ratio"] != "auto":
        image_config.aspectRatio = model["aspect_ratio"]

    gemini_system_prompt = None
    if system_prompt:
        gemini_system_prompt = GeminiSystemInstructionContent(
            parts=[GeminiTextPart(text=system_prompt)], role=None)

    response = await sync_op(
        cls,
        ApiEndpoint(path=f"/proxy/vertexai/gemini/{model_id}", method="POST"),
        data=GeminiImageGenerateContentRequest(
            contents=[GeminiContent(role=GeminiRole.user, parts=parts)],
            generationConfig=GeminiImageGenerationConfig(
                responseModalities=(["IMAGE"] if response_modalities == "IMAGE"
                                    else ["TEXT", "IMAGE"]),
                imageConfig=image_config,
                temperature=temperature,
                topP=top_p,
            ),
            systemInstruction=gemini_system_prompt,
        ),
        response_model=GeminiGenerateContentResponse,
        price_extractor=calculate_tokens_price,
    )
    return IO.NodeOutput(
        await get_image_from_response(response),
        get_text_from_response(response),
        None,
    )


def _inject_hidden_inputs(row: dict, inputs: dict, session) -> dict:
    """Merge caller inputs with the hidden auth/usage inputs the row
    declares. Caller-provided keys are never overridden."""
    kwargs = dict(inputs)
    hidden = (row.get("inputs") or {}).get("hidden") or {}
    # The API key is the only credential kind, so
    # the partner row must declare the api_key_comfy_org hidden input.
    auth_name = "api_key_comfy_org"
    if auth_name not in hidden:
        raise CloudMediaError(
            CloudErrorCode.AUTH,
            f"row declares no hidden input {auth_name!r} "
            f"(hidden inputs: {sorted(hidden)})",
        )
    kwargs.setdefault(auth_name, session.auth.value)
    if "unique_id" in hidden:
        kwargs.setdefault("unique_id", f"otr-cloud-{uuid.uuid4().hex[:8]}")
    if "comfy_usage_source" in hidden:
        kwargs.setdefault("comfy_usage_source", _USAGE_SOURCE)
    return kwargs


# ---------------------------------------------------------------------------
# Output normalization -> PartnerResult (streamed temp file)
# ---------------------------------------------------------------------------


def _temp_dest(session, node_key: str, ext: str) -> Path:
    root = Path(session.cache_root) / "partner_tmp"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{node_key}-{uuid.uuid4().hex[:8]}{ext}"


#: Tries at fetching a FINISHED result (2026-10-01). This is the one cloud
#: retry that cannot pay twice: the provider has already delivered, the URL
#: is in hand, and a second GET resubmits nothing. Re-running the partner job
#: on a TIMEOUT is deliberately NOT done anywhere -- ``session.submit(rid,
#: None)`` never learns the provider job id, so there is no recovery or
#: idempotency key, the watchdog cancels only the local poll, and a timed-out
#: job that completes provider-side is billed alongside any resubmission.
_DOWNLOAD_ATTEMPTS = 2
#: A result body larger than this is refused mid-stream (registry review,
#: 2026-10-30): the GET to a partner's return URL had no ceiling at all.
#: Generous for a 4K clip; a stream that passes it is not a clip.
_DOWNLOAD_MAX_BYTES = 2 * 1024 ** 3


def _refuse_off_https(url: str, *, redirected: bool = False) -> None:
    """A result URL that is not https is refused before any request -- the
    first URL and every redirect target alike. urllib's stock redirect
    handler follows a 30x to http or ftp, so a check on the first URL alone
    read nothing about where the body came from (Sonnet review of 636b18227)."""
    if not str(url).startswith("https://"):
        raise CloudMediaError(
            CloudErrorCode.PROVIDER_REJECTED,
            "result URL %s%r is not https; the pack fetches no other scheme"
            % ("redirected to " if redirected else "", _shown_url(url)))


def _shown_url(url) -> str:
    """A result URL as error text may carry it: scheme, host and path only.

    A provider's result URL is usually SIGNED -- its query string is the
    secret that lets anyone holding it download the clip -- and a node's
    exception text is stored in the prompt's history, which needs no login.
    """
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(url))
        host = parts.hostname or ""
        if parts.port:
            host += ":%d" % parts.port
    except ValueError:
        return "<unparsable url>"
    if not parts.scheme or not host:
        return "<not a url>"
    return "%s://%s%s" % (parts.scheme, host, parts.path)


def _host_addresses(host: str) -> list:
    """Every address ``host`` resolves to. A seam: tests answer it without DNS."""
    import socket
    return [info[4][0] for info in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)]


def _refuse_non_public_host(url: str, *, redirected: bool = False) -> None:
    """A result URL must name a PUBLIC host -- the first URL and every
    redirect target alike.

    The URL is a provider's return value, never a workflow field, but it is
    still content from the network: a provider fault or a tampered job result
    naming ``https://localhost/...``, a LAN address or a cloud metadata
    address would have made this machine fetch from inside its own network and
    hand the body on as media. The rule is the feed reader's
    (``_otr_feed_fetch._reject_reason``): every address the name resolves to
    must be publicly routable. A provider's CDN host cannot be listed ahead of
    time, so the policy is on the address, not the name.

    A name that does not resolve, or a URL that does not parse, is not
    refused here: the GET then fails as the ordinary transport error it always
    was, inside the retry loop, and is settled as a charged job.

    THE OPERATOR'S WAY OUT. Some networks map every host to a private or
    shared address on purpose (a proxy in fake-IP mode, a corporate resolver),
    and there this rule would refuse every result of a job that was already
    paid for. ``OTR_CLOUD_RESULT_ANY_HOST=1`` in the environment turns the
    address rule off; the https rule stays. The environment is the operator's,
    never a workflow's.
    """
    import ipaddress
    from urllib.parse import urlsplit
    try:
        from .._otr_feed_fetch import _reject_reason
        from . import env as otr_env
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_feed_fetch import _reject_reason  # type: ignore
        from _otr_shared import env as otr_env  # type: ignore
    if str(otr_env.get("OTR_CLOUD_RESULT_ANY_HOST", "") or "").strip() == "1":
        return
    where = "redirected to " if redirected else ""
    try:
        host = urlsplit(str(url)).hostname or ""
    except ValueError:
        return
    if not host:
        raise CloudMediaError(
            CloudErrorCode.PROVIDER_REJECTED,
            "result URL %s%r names no host" % (where, _shown_url(url)))
    try:
        addresses = _host_addresses(host)
    except (OSError, UnicodeError, ValueError):
        # UnicodeError is what the resolver raises for a label it cannot
        # encode ("a..b", a label over 63 characters); it is not an OSError.
        return
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(str(raw).split("%", 1)[0])
        except ValueError:
            continue
        reason = _reject_reason(ip)
        if reason:
            raise CloudMediaError(
                CloudErrorCode.PROVIDER_REJECTED,
                "result URL %s%r resolves to an address that is %s; results are "
                "downloaded from public hosts only (on a network that maps "
                "hosts to private addresses, set OTR_CLOUD_RESULT_ANY_HOST=1)"
                % (where, _shown_url(url), reason))


def _open_https_only(req, timeout=None):
    """The one transport for a result GET: an opener whose redirect handler
    asks `_refuse_off_https` and `_refuse_non_public_host` of every target
    before following it. Tests fake this name to answer HTTP; the stock
    `urlopen` is no longer on the path."""
    import urllib.request

    class _HttpsOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            _refuse_off_https(newurl, redirected=True)
            _refuse_non_public_host(newurl, redirected=True)
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    return urllib.request.build_opener(_HttpsOnly()).open(req, timeout=timeout)


def _stream_to_temp(url: str, dest: Path) -> None:
    """Chunked download; never buffers the whole body. Retried once.

    A download that still fails is RETRYABLE_TRANSPORT marked
    ``provider_charged``: the job finished (and was charged) before the GET
    began, so :func:`_settle_failure` bills the estimate instead of releasing
    it as an unsent request -- the budget ceiling stays honest.
    """
    import urllib.request
    # HTTPS ONLY, AND BOUNDED (registry review, 2026-10-30): the URL is the
    # partner node's own return value, never a workflow field, but this GET
    # followed any scheme to any size. A partner returns https; a plain
    # http return is refused as a provider fault, not fetched -- and so is
    # a redirect off https, which the stock handler would have followed
    # (`_open_https_only`).
    #
    # A REFUSED RESULT IS STILL A CHARGED JOB. The provider finished and
    # charged before this function was called, so every refusal that leaves
    # it carries ``provider_charged``: without the mark `_settle_failure`
    # reads PROVIDER_REJECTED as "never sent" and releases the reservation,
    # and the budget ceiling under-counts a job that was paid for.
    try:
        _refuse_off_https(url)
        # AND FROM A PUBLIC HOST ONLY (2026-11-27): https to a loopback, LAN
        # or metadata address is still a fetch from inside this machine's
        # network.
        _refuse_non_public_host(url)
    except CloudMediaError as refused:
        refused.provider_charged = True
        raise
    req = urllib.request.Request(url, headers={"User-Agent": _USAGE_SOURCE})
    last_exc: Exception | None = None
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        try:
            total = 0
            with _open_https_only(req, timeout=120) as resp, \
                    open(dest, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > _DOWNLOAD_MAX_BYTES:
                        raise CloudMediaError(
                            CloudErrorCode.CORRUPT_OUTPUT,
                            f"result from {_shown_url(url)!r} exceeds {_DOWNLOAD_MAX_BYTES} bytes; "
                            "refused mid-stream")
                    out.write(chunk)
            return
        except CloudMediaError as refused:
            with contextlib.suppress(OSError):
                dest.unlink()          # a refused body leaves no partial file
            refused.provider_charged = True   # a redirect or size refusal: still charged
            raise
        except Exception as exc:
            last_exc = exc
            with contextlib.suppress(OSError):
                dest.unlink()
            if attempt < _DOWNLOAD_ATTEMPTS:
                print(f"[cloud_media] result download failed ({_redact_paths(str(exc))}); "
                      f"retrying once -- the job is already delivered, so "
                      f"this fetch resubmits nothing")
    err = CloudMediaError(
        CloudErrorCode.RETRYABLE_TRANSPORT,
        # The URL without its query string (a signed URL's secret), and the
        # transport error without any local path.
        f"download failed from {_shown_url(url)!r} after {_DOWNLOAD_ATTEMPTS} "
        f"attempt(s): {_redact_paths(str(last_exc))}",
    )
    err.provider_charged = True
    raise err


def _unwrap_outputs(raw: Any) -> tuple:
    args = getattr(raw, "args", None)  # comfy_api V3 NodeOutput
    if args is not None:
        return tuple(args)
    if isinstance(raw, (tuple, list)):
        return tuple(raw)
    return (raw,)


def _materialize(value: Any, row: dict, session, node_key: str,
                 declared_ext: str) -> Path:
    """Turn ONE provider output into a real file on disk."""
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        if value.startswith(("http://", "https://")):
            dest = _temp_dest(session, node_key, declared_ext)
            _stream_to_temp(value, dest)
            return dest
        p = Path(value)
        if p.is_file():
            return p
        raise CloudMediaError(
            CloudErrorCode.CORRUPT_OUTPUT,
            f"{node_key} returned a string that is neither a URL nor an "
            f"existing file: {value[:200]!r}",
        )
    save_to = getattr(value, "save_to", None)
    if callable(save_to):  # comfy_api VideoInput and friends
        dest = _temp_dest(session, node_key, declared_ext or ".mp4")
        save_to(str(dest))
        return dest
    if isinstance(value, dict) and "waveform" in value and "sample_rate" in value:
        dest = _temp_dest(session, node_key, ".wav")
        try:
            import soundfile as sf  # torchaudio save is torchcodec-broken
            wave = value["waveform"]
            if hasattr(wave, "detach"):
                wave = wave.detach().cpu().numpy()
            while getattr(wave, "ndim", 0) > 2:
                wave = wave[0]
            sf.write(str(dest), wave.T, int(value["sample_rate"]))
        except CloudMediaError:
            raise
        except Exception as exc:
            raise CloudMediaError(
                CloudErrorCode.CORRUPT_OUTPUT,
                f"{node_key} audio dict could not be written: {exc}",
            )
        return dest
    if hasattr(value, "ndim") and getattr(value, "ndim", 0) == 4:
        dest = _temp_dest(session, node_key, ".png")
        try:
            import numpy as np
            from PIL import Image
            frame = value[0]
            if hasattr(frame, "detach"):
                frame = frame.detach().cpu().numpy()
            arr = np.clip(np.asarray(frame) * 255.0, 0, 255).astype("uint8")
            Image.fromarray(arr).save(str(dest))
        except CloudMediaError:
            raise
        except Exception as exc:
            raise CloudMediaError(
                CloudErrorCode.CORRUPT_OUTPUT,
                f"{node_key} image tensor could not be written: {exc}",
            )
        return dest
    raise CloudMediaError(
        CloudErrorCode.CORRUPT_OUTPUT,
        f"{node_key} returned an unrecognized output type "
        f"{type(value).__name__}",
    )


def _normalize_result(raw: Any, row: dict, session,
                      node_key: str) -> PartnerResult:
    outputs = _unwrap_outputs(raw)
    sel = int(row.get("selected_output", 0) or 0)
    if sel >= len(outputs):
        raise CloudMediaError(
            CloudErrorCode.CORRUPT_OUTPUT,
            f"{node_key} returned {len(outputs)} outputs but the pin "
            f"selects index {sel}",
        )
    return_types = list(row.get("return_types") or [])
    declared = return_types[sel] if sel < len(return_types) else ""
    content_type, ext = _CONTENT_TYPE_BY_RETURN.get(declared, ("", ""))
    path = _materialize(outputs[sel], row, session, node_key, ext)
    if not content_type:
        content_type = _CONTENT_TYPE_BY_EXT.get(
            path.suffix.lower(), "application/octet-stream")
    elif path.suffix.lower() in _CONTENT_TYPE_BY_EXT:
        content_type = _CONTENT_TYPE_BY_EXT[path.suffix.lower()]
    # Side-channel string outputs (e.g. a provider video_id) -> meta/job id.
    provider_job_id = None
    extra: dict = {}
    for idx, val in enumerate(outputs):
        if idx == sel or not isinstance(val, str) or not val.strip():
            continue
        if len(val) <= 200:
            extra[f"output_{idx}"] = val
            if provider_job_id is None:
                provider_job_id = val
    return validate_partner_result({
        "path": str(path),
        "content_type": content_type,
        "duration_s": None,  # canonicalizers (S1-S3) measure for real
        "provider_job_id": provider_job_id,
        "raw_meta": {
            "node_key": node_key,
            "class_name": row.get("class_name"),
            "provider_id": row.get("provider_id"),
            "return_types": return_types,
            "selected_output": sel,
            "extra_outputs": extra,
        },
    })


# ---------------------------------------------------------------------------
# Error taxonomy mapping + honest budget settlement
# ---------------------------------------------------------------------------

#: provider said no / never charged -> the reservation releases.
#: CONTENT_REFUSED belongs here on the same evidence as the rest: the live
#: 2026-09-16 LTX refusal failed 5.2 s after submit with no media produced,
#: so billing the estimate would charge the operator for a verdict.
_RELEASE_CODES = frozenset({
    CloudErrorCode.AUTH,
    CloudErrorCode.BUDGET,
    CloudErrorCode.CONTENT_REFUSED,
    CloudErrorCode.PROVIDER_REJECTED,
    CloudErrorCode.RETRYABLE_TRANSPORT,
    CloudErrorCode.UNSUPPORTED_SCHEMA,
    CloudErrorCode.MALFORMED_CONFIG,
    CloudErrorCode.INCOMPATIBLE_PROFILE,
})


def _map_exception(exc: BaseException, node_key: str) -> CloudMediaError:
    if isinstance(exc, CloudMediaError):
        return exc
    if type(exc).__name__ == "ProcessingInterrupted":
        return CloudMediaError(CloudErrorCode.INTERRUPTED,
                               f"{node_key}: {exc}")
    if isinstance(exc, (asyncio.CancelledError,
                        concurrent.futures.CancelledError)):
        return CloudMediaError(CloudErrorCode.INTERRUPTED,
                               f"{node_key} cancelled")
    if isinstance(exc, (TimeoutError, concurrent.futures.TimeoutError)):
        return CloudMediaError(CloudErrorCode.TIMEOUT, f"{node_key}: {exc}")
    if isinstance(exc, (ConnectionError, OSError)):
        return CloudMediaError(CloudErrorCode.RETRYABLE_TRANSPORT,
                               f"{node_key}: {exc}")
    text = str(exc).lower()
    # Wallet-empty (HTTP 402) before AUTH: a 402 body that also says
    # "unauthorized" is still an empty account, not a flaky key.
    if is_wallet_empty_message(text):
        return CloudMediaError(
            CloudErrorCode.BUDGET,
            f"{node_key}: wallet empty ({exc})")
    if is_auth_failure_message(text):
        return CloudMediaError(CloudErrorCode.AUTH, f"{node_key}: {exc}")
    # A POLICY VERDICT IS NOT A GENERIC REJECTION, and the difference is the
    # whole reason this branch exists. PROVIDER_REJECTED is the catch-all for
    # "the provider said no and we do not know why", and the render driver
    # treats not-knowing as a crash -- one filtered prompt would end a whole
    # episode. Naming the verdict here,
    # while the provider's own words are still in hand, is what lets the
    # driver floor that one beat instead of the whole run.
    if is_content_policy_message(text):
        return CloudMediaError(CloudErrorCode.CONTENT_REFUSED,
                               f"{node_key}: {exc}")
    return CloudMediaError(CloudErrorCode.PROVIDER_REJECTED,
                           f"{node_key}: {exc}")


def _settle_failure(session, rid: str, err: CloudMediaError,
                    node_key: str) -> None:
    """Release when the provider clearly never charged; bill the
    estimate on ambiguous outcomes (timeout/interrupt/corrupt) so the
    budget ceiling stays honest."""
    try:
        # ``provider_charged`` overrides the code: a result that could not be
        # FETCHED was still produced and charged (see _stream_to_temp).
        if err.code in _RELEASE_CODES and not getattr(
                err, "provider_charged", False):
            session.release(rid)
            settlement = "released"
        else:
            session.bill(rid)  # BILLED_ESTIMATE
            settlement = "billed_estimate"
        session.ledger_append({
            "event": "invoke_failed", "node_key": node_key, "rid": rid,
            "code": err.code.value, "settlement": settlement,
        })
    except Exception as settle_exc:  # never mask the real failure
        print(f"[cloud_media] WARNING settlement for {rid} failed: "
              f"{_redact_paths(str(settle_exc))}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def invoke_partner_node(node_key: str, inputs: dict, *,
                        timeout_s: float,
                        estimated_usd: float = 0.0) -> PartnerResult:
    """Synchronous bridge the adapters call from the executor thread.

    Resolves the session from the current prompt context, injects the
    row's hidden auth inputs, reserves budget, runs the pinned partner
    coroutine on the backend loop under the interrupt/heartbeat
    watchdog, and normalizes the output to a validated PartnerResult.
    """
    # Operator directive 2026-07-02: NO hidden enable switch -- the user's
    # dropdown pick is the enable. Auth resolves fail-closed downstream
    # (resolve_auth: the queue's api_key_comfy_org, nothing else).
    if timeout_s is None or timeout_s <= 0:
        raise CloudMediaError(CloudErrorCode.MALFORMED_CONFIG,
                              f"timeout_s must be > 0, got {timeout_s!r}")
    row = _row_for(node_key)
    inputs = _validate_declared_inputs(
        row, node_key, {} if inputs is None else inputs)
    session = get_or_create_session(current_prompt_id())
    kwargs = _inject_hidden_inputs(row, inputs, session)
    sem = session.provider_semaphore(str(row.get("provider_id", "")))
    rid = session.reserve(float(estimated_usd))
    try:
        with sem:
            session.submit(rid, None)
            raw = _run_with_watchdog(
                _call_partner(row, kwargs),
                timeout_s=float(timeout_s), node_key=node_key)
        result = _normalize_result(raw, row, session, node_key)
    except BaseException as exc:
        err = _map_exception(exc, node_key)
        _settle_failure(session, rid, err, node_key)
        raise err from exc
    session.bill(rid)  # estimate; provider actuals land with S1+ metering
    session.ledger_append({
        "event": "invoke_ok", "node_key": node_key, "rid": rid,
        "provider_id": row.get("provider_id"),
        "estimated_usd": float(estimated_usd),
        # The file name only: this record lives in the output folder, which
        # ComfyUI serves, and a full path names the account.
        "path": os.path.basename(str(result["path"])),
        "content_type": result["content_type"],
    })
    return result
