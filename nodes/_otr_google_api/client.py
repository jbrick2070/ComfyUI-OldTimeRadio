"""Small stdlib Gemini Interactions API client for the Google BYO lane."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

try:
    from .._otr_shared import credential_origin
    from .._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import credential_origin  # type: ignore
    from _otr_shared import env as otr_env  # type: ignore

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_TIMEOUT_S = 120
# create_interaction's own default, which only the writer relies on (the image,
# video and Lyria engines pass their own). The writer sends no output cap, so a
# reply can take minutes, and this API returns it only when it is finished: a
# 120 s read timeout would fail a call Google has already billed, and the retry
# would bill it again. OTR_GOOGLE_TIMEOUT_S still overrides.
DEFAULT_INTERACTION_TIMEOUT_S = 600
DEFAULT_MAX_RETRIES = 2


class GoogleAPIError(RuntimeError):
    """Base class for all direct Google API lane failures."""


class GoogleAPIKeyMissingError(GoogleAPIError):
    """A Google API call was requested but no key was configured."""


class GoogleAPIRequestShapeError(GoogleAPIError):
    """The outbound Google request or inbound response has the wrong shape."""


class GoogleAPIModelUnavailableError(GoogleAPIError):
    """The selected model is unavailable or not accepted by the API."""


class GoogleAPIBillingOrQuotaError(GoogleAPIError):
    """The request hit auth, billing, quota, region, or permission limits."""


def _env(name: str) -> str | None:
    value = otr_env.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def resolve_api_key() -> str:
    """Resolve the Gemini key: environment, then the two pack files.

    Environment wins so a user can isolate this node from other Google SDKs
    in the same shell. The two files are the heading in the README: put the
    key in ``google.secret``, or put a path in ``google_api_key.location``.
    The key is returned to the caller but never logged or serialized.
    """
    from .._otr_shared.api_key_files import (
        KeyFileError,
        missing_key_hint,
        resolve_lane_key,
    )

    try:
        key = resolve_lane_key("google")
    except KeyFileError as exc:
        raise GoogleAPIKeyMissingError(str(exc)) from exc
    if not key:
        raise GoogleAPIKeyMissingError(missing_key_hint("google"))
    return key


def _error_message(body: Any, fallback: str = "") -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:500]
        if body.get("message"):
            return str(body["message"])[:500]
    return str(fallback or body or "")[:500]


def _safe_json(data: bytes) -> Any:
    if not data:
        return {}
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise GoogleAPIRequestShapeError(
            f"Google API returned non-JSON response: {data[:200]!r}"
        ) from exc


def _best_effort_json(data: bytes) -> tuple[Any, str | None]:
    """Parse an ERROR body without ever throwing.

    An error body is evidence, not a contract. Letting a non-JSON body (an
    HTML 502 page, a truncated proxy response) raise out of the parser
    destroyed the HTTP status before it could be classified -- the caller
    then saw a shape error and could not tell auth from quota from refusal.
    Returns ``(parsed_or_None, raw_text_or_None)``.
    """
    if not data:
        return None, None
    try:
        return json.loads(data.decode("utf-8")), None
    except Exception:  # noqa: BLE001
        try:
            return None, data.decode("utf-8", errors="replace")[:2000]
        except Exception:  # noqa: BLE001 -- pragma: no cover
            return None, repr(data[:200])


def _retry_after_seconds(headers: Any) -> float | None:
    """Bounded ``Retry-After``. Absent/garbage/negative -> None; capped so a
    hostile or mistaken header cannot park a probe past its deadline."""
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
    except Exception:  # noqa: BLE001
        return None
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return min(value, 300.0)


# HTTP 429 IS A RATE LIMIT BEFORE IT IS A BILLING FAULT (measured 2026-09-19 on
# the third live leg of google_veo_low_1act): four Veo clips submitted through
# the 4-wide cloud fan-out, two came back 429 "You exceeded your current
# quota" while the other two rendered seconds apart. That is consistent with
# a per-minute cap (it is also consistent with the last of a daily allowance
# running out mid-wave -- the evidence licenses a BOUNDED recovery attempt,
# not a promise that the cap clears). The classifier files 429 under
# GoogleAPIBillingOrQuotaError, and re-raising it at once would kill the whole
# shot with "no fallback" on a plain rate limit. Google reports
# per-minute and per-day exhaustion with the same 429, so the shape is a
# bounded backoff that honours Retry-After: a per-minute cap MAY clear
# inside it, a real quota wall still surfaces as the same error after the
# retries are spent.
DEFAULT_QUOTA_RETRIES = 4
_QUOTA_BACKOFF_BASE_S = 5.0
_QUOTA_BACKOFF_CAP_S = 60.0


def _quota_retries() -> int:
    raw = str(otr_env.get("OTR_GOOGLE_QUOTA_RETRIES") or "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_QUOTA_RETRIES
    except ValueError:
        return DEFAULT_QUOTA_RETRIES


def _processing_interrupted() -> bool:
    """ComfyUI's Cancel, when running inside the server; False elsewhere."""
    try:
        from comfy import model_management
        return bool(model_management.processing_interrupted())
    except Exception:  # noqa: BLE001 -- probes and tests run without ComfyUI
        return False


def _interruptible_sleep(seconds: float) -> bool:
    """Sleep in one-second slices, stopping early on Cancel. Returns True
    when the full wait elapsed, False when Cancel cut it short."""
    remaining = float(seconds)
    while remaining > 0:
        if _processing_interrupted():
            return False
        slice_s = min(1.0, remaining)
        time.sleep(slice_s)
        remaining -= slice_s
    return not _processing_interrupted()


def new_quota_budget() -> dict:
    """One 429 budget for one logical request. `create_interaction` shares a
    single budget across its own transport-retry loop so the waits cannot
    multiply (codex: a fresh budget per outer attempt allowed 12 waits)."""
    return {"used": 0}


def _quota_retry(call, *, label: str, quota: dict | None = None):
    """Run ``call()``; on an HTTP 429 sleep (Retry-After, else 5s doubling,
    capped at 60s) and try again while the budget lasts
    (OTR_GOOGLE_QUOTA_RETRIES waits, default 4). Any other error, including
    401/403, passes straight through. A Cancel during a wait, or before a
    retry, re-raises the pending 429 without sending another request."""
    import logging
    log = logging.getLogger("OTR.google_api")
    retries = _quota_retries()
    if quota is None:
        quota = new_quota_budget()
    while True:
        try:
            return call()
        except GoogleAPIBillingOrQuotaError as exc:
            if getattr(exc, "http_status", None) != 429 or quota["used"] >= retries:
                raise
            if _processing_interrupted():
                raise
            wait = getattr(exc, "retry_after_s", None) or min(
                _QUOTA_BACKOFF_BASE_S * (2 ** quota["used"]), _QUOTA_BACKOFF_CAP_S)
            wait = min(float(wait), _QUOTA_BACKOFF_CAP_S)
            quota["used"] += 1
            log.warning(
                "[OTR.google_api] %s: HTTP 429 rate limit; waiting %.0fs then "
                "retry %d/%d", label, wait, quota["used"], retries)
            if not _interruptible_sleep(wait):
                log.warning("[OTR.google_api] %s: cancelled during the 429 wait; "
                            "no further request sent", label)
                raise


#: HTTP answers that ask the caller to send again (timeout, conflict, too
#: early): create_interaction keeps retrying these whatever their class.
_RESENDABLE_HTTP = frozenset({408, 409, 425})


def _attach_evidence(exc: GoogleAPIError, *, status: int | None,
                     response_json: Any = None, raw_body: str | None = None,
                     headers: Any = None) -> GoogleAPIError:
    """Attach structured, non-secret evidence to a classified exception.

    Consumers classify on FIELDS -- never by matching exception text, which
    is how an infrastructure error gets misreported as a safety refusal.
    Preserved through every wrapper so the outermost caller still sees it.
    """
    exc.http_status = status
    exc.response_json = response_json
    exc.raw_body = raw_body
    exc.retry_after_s = _retry_after_seconds(headers)
    if status in (401, 403):
        kind, retryable = "auth", False
    elif status == 429:
        kind, retryable = "quota", True
    elif status in (400, 404, 422):
        kind, retryable = "request_shape", False
    elif isinstance(status, int) and status >= 500:
        kind, retryable = "server", True
    elif status is None:
        kind, retryable = "transport", True
    else:
        kind, retryable = "http", False
    exc.failure_kind = kind
    exc.retryable = retryable
    _stamp_cloud_code(exc, kind, response_json, raw_body)
    return exc


#: Google's own failure kinds -> the canonical cloud taxonomy. The split that
#: matters is job-scoped (floor ONE beat, keep the paid run) vs run-scoped
#: (stop, because nothing will ever render).
#:   auth          -> AUTH           run-scoped: the key is wrong for every call
#:   quota         -> BUDGET         run-scoped AND halts: an exhausted project
#:                                   quota refuses the next beat too, and
#:                                   flooring 40 beats on it would publish a void
#:   request_shape -> MALFORMED_CONFIG  run-scoped: a bad shape is bad every time
#:   server        -> RETRYABLE_TRANSPORT  job-scoped: a 5xx is about this call
#:   transport     -> RETRYABLE_TRANSPORT  job-scoped: same
#:   http          -> PROVIDER_REJECTED    job-scoped: the provider said no
_GOOGLE_KIND_TO_CLOUD_CODE = {
    "auth": "AUTH",
    "quota": "BUDGET",
    "request_shape": "MALFORMED_CONFIG",
    "server": "RETRYABLE_TRANSPORT",
    "transport": "RETRYABLE_TRANSPORT",
    "http": "PROVIDER_REJECTED",
}


def _stamp_cloud_code(exc, kind, response_json, raw_body) -> None:
    """Make a Google failure legible to the shared cloud floor.

    WHY THIS EXISTS. Google is a DIRECT BYO API lane -- it never passes through
    ``invoke_partner_node``, which is where every partner failure gets its
    ``CloudErrorCode``. So a Google engine could be correctly recognized as a
    cloud engine by ``_is_cloud_video_engine`` and still not be floorable,
    because ``cloud_job_failure_code`` reads a stamped code and Google stamped
    none. One 5xx on one beat would take a whole paid episode down -- the
    beat-40 defect on a lane that merely looked covered. Found 2026-09-16 when
    the operator asked whether ALL cloud providers were resilient.

    A CONTENT REFUSAL WINS OVER THE HTTP KIND. Google reports a safety block
    inside the RESPONSE BODY, often on an otherwise ordinary status, so the
    status alone would call it something else entirely. This reads the body's
    own fields, which is the rule :func:`_attach_evidence` already states --
    classify on fields, never on exception text.

    Best-effort and never raises: a failure to classify a failure must not
    replace the failure.
    """
    try:
        from .._otr_shared.cloud_media_backend import (
            CloudErrorCode, is_content_policy_message)
        blob = ""
        if response_json is not None:
            try:
                blob = json.dumps(response_json)
            except Exception:  # noqa: BLE001 -- unserializable body
                blob = str(response_json)
        blob = "%s %s" % (blob, raw_body or "")
        if is_content_policy_message(blob):
            exc.code = CloudErrorCode.CONTENT_REFUSED
            return
        named = _GOOGLE_KIND_TO_CLOUD_CODE.get(str(kind or ""))
        if named:
            exc.code = getattr(CloudErrorCode, named)
    except Exception:  # noqa: BLE001 -- classification is never fatal
        pass


def _classify_http_error(status: int, body: Any) -> GoogleAPIError:
    msg = _error_message(body, fallback=f"HTTP {status}")
    if status in (400, 404, 422):
        return GoogleAPIModelUnavailableError(
            f"Google API rejected the selected model or request shape "
            f"(HTTP {status}: {msg}). No fallback was attempted."
        )
    if status in (401, 403, 429):
        return GoogleAPIBillingOrQuotaError(
            f"Google API auth/billing/quota failure (HTTP {status}: {msg}). "
            "No fallback was attempted."
        )
    return GoogleAPIError(
        f"Google API call failed (HTTP {status}: {msg}). No fallback was attempted."
    )


def _post_json(
    path: str,
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout_s: int,
) -> dict[str, Any]:
    url = f"{_api_base()}{path}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with _open_on_origin(req, timeout=timeout_s) as resp:  # noqa: S310
            return _safe_json(_read_body(resp, POST_BODY_MAX_BYTES))
    except urllib.error.HTTPError as exc:
        # Read the body ONCE and parse best-effort. The previous _safe_json
        # call raised on a non-JSON error body BEFORE the status could be
        # classified, losing the one field that distinguishes auth from
        # quota from a content refusal.
        parsed, raw_text = _best_effort_json(_read_error_body(exc))
        classified = _classify_http_error(int(exc.code),
                                          parsed if parsed is not None else raw_text)
        raise _attach_evidence(classified, status=int(exc.code),
                               response_json=parsed, raw_body=raw_text,
                               headers=getattr(exc, "headers", None)) from exc
    except credential_origin.UnsafeRedirectError as exc:
        raise _refused(exc) from exc
    except urllib.error.URLError as exc:
        raise _attach_evidence(
            GoogleAPIError(
                f"Google API transport failure: {exc}. No fallback was attempted."
            ), status=None) from exc


#: Body ceilings (registry review, 2026-11-29: both paths read unbounded).
#: A POST answer carries inline media at most -- a generated image or a music
#: clip as base64 -- and a GET is a JSON resource or a finished video clip,
#: which is held in memory by its caller. Generous for either; a body past
#: them is not one of these.
POST_BODY_MAX_BYTES = 256 * 1024 ** 2
GET_BODY_MAX_BYTES = 512 * 1024 ** 2
#: An error body is only read to classify the failure.
ERROR_BODY_MAX_BYTES = 1024 ** 2


def _api_base() -> str:
    """The API base the key is sent to.

    ``OTR_GOOGLE_API_BASE`` is honoured only over https (or to a loopback
    fake while ``OTR_TEST_MODE=1``); a plain-http or malformed value is
    ignored with a warning and the default is used, so the key never leaves
    in the clear (registry review, 2026-11-29).
    """
    return credential_origin.pinned_base_url(
        _env("OTR_GOOGLE_API_BASE"), default=DEFAULT_BASE_URL,
        setting="OTR_GOOGLE_API_BASE")


def _refused(exc: Exception) -> GoogleAPIError:
    """A response the client refused (too large, or an unsafe redirect).

    Not retryable: the same request draws the same answer, and a resend of a
    POST may be billed again.
    """
    err = _attach_evidence(
        GoogleAPIError(
            f"Google API response refused: {exc}. No fallback was attempted."
        ), status=None)
    err.retryable = False
    return err


def _read_body(resp, max_bytes: int) -> bytes:
    """A success body, refused past ``max_bytes`` as a named API error."""
    try:
        return credential_origin.read_at_most(resp, max_bytes)
    except credential_origin.ResponseTooLargeError as exc:
        raise _refused(exc) from exc


def _read_error_body(exc) -> bytes:
    """An error body, truncated to ``ERROR_BODY_MAX_BYTES``: it is read only
    to classify the failure, so a longer one is cut rather than refused."""
    try:
        return exc.read(ERROR_BODY_MAX_BYTES) or b""
    except Exception:  # noqa: BLE001 -- an unreadable error body classifies as empty
        return b""


def _api_origin() -> "urllib.parse.SplitResult":
    return urllib.parse.urlsplit(_api_base())


def _absolute_url(path_or_url: str) -> str:
    value = str(path_or_url or "").strip()
    if not value:
        raise GoogleAPIRequestShapeError("Google API URL/path was blank.")
    origin = _api_origin()
    if value.startswith("http://") or value.startswith("https://"):
        # AN ABSOLUTE URL STAYS ON THE API'S OWN ORIGIN (registry review,
        # 2026-10-30): a media uri arrives inside the API's response, and
        # this client put the API key on whatever host that uri named.
        # The configured base's host, and its scheme or https.
        got = urllib.parse.urlsplit(value)
        if (got.netloc.lower() != origin.netloc.lower()
                or got.scheme not in ("https", origin.scheme)):
            raise GoogleAPIRequestShapeError(
                "Google API URL %r is not on the API origin %s://%s; no request sent."
                % (value, origin.scheme, origin.netloc))
        return value
    if not value.startswith("/"):
        value = "/" + value
    return f"{origin.scheme}://{origin.netloc}{origin.path}{value}"


class _KeyStaysOnOrigin(urllib.request.HTTPRedirectHandler):
    """A redirect off the API origin loses the API key. urllib's stock
    handler copies every header onto the new request, so a 302 to another
    host carried the key there (registry review, 2026-10-30). Origin means
    scheme AND host: https://H to http://H keeps the host and would send
    the key in the clear. Installed on the GET and the POST path alike.

    A redirect to a non-https URL, or to a host that resolves to a loopback,
    private or otherwise non-public address, is REFUSED rather than followed
    without the key (registry review, 2026-11-29): a clip download still
    follows Google's https hop to its storage host, and nothing else.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        credential_origin.refuse_unsafe_redirect(newurl, origin_url=req.full_url)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            before = urllib.parse.urlsplit(req.full_url)
            after = urllib.parse.urlsplit(newurl)
            if ((after.scheme or "").lower(), (after.netloc or "").lower()) != (
                    (before.scheme or "").lower(), (before.netloc or "").lower()):
                new.remove_header("X-goog-api-key")
        return new


def _open_on_origin(req, timeout=None):
    """The one transport for both request paths. An opener whose redirect
    handler keeps the key on the origin; `_post_json` used the stock opener
    until the Sonnet review of 636b18227, so a 30x on a POST became a GET to
    the new URL with the key copied. tests fake this name to answer HTTP."""
    return urllib.request.build_opener(_KeyStaysOnOrigin()).open(req, timeout=timeout)


def _get_bytes(
    path_or_url: str,
    *,
    api_key: str,
    timeout_s: int,
    accept: str | None = None,
) -> bytes:
    headers = {"x-goog-api-key": api_key}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(
        _absolute_url(path_or_url),
        headers=headers,
        method="GET",
    )
    try:
        with _open_on_origin(req, timeout=timeout_s) as resp:  # noqa: S310 -- origin-checked above
            return _read_body(resp, GET_BODY_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        parsed, raw_text = _best_effort_json(_read_error_body(exc))
        classified = _classify_http_error(int(exc.code),
                                          parsed if parsed is not None else raw_text)
        raise _attach_evidence(classified, status=int(exc.code),
                               response_json=parsed, raw_body=raw_text,
                               headers=getattr(exc, "headers", None)) from exc
    except credential_origin.UnsafeRedirectError as exc:
        raise _refused(exc) from exc
    except urllib.error.URLError as exc:
        raise _attach_evidence(
            GoogleAPIError(
                f"Google API transport failure: {exc}. No fallback was attempted."
            ), status=None) from exc


def get_json(
    path_or_url: str,
    *,
    timeout_s: int | None = None,
    _api_key: str | None = None,
    _get: Any | None = None,
) -> dict[str, Any]:
    """GET a Google API JSON resource using the shared BYO-key auth."""
    key = _api_key or resolve_api_key()
    timeout = int(timeout_s or otr_env.get("OTR_GOOGLE_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    getter = _get or _get_bytes
    body = _quota_retry(
        lambda: getter(
            path_or_url,
            api_key=key,
            timeout_s=timeout,
            accept="application/json",
        ),
        label=f"GET {path_or_url}")
    parsed = _safe_json(body)
    if not isinstance(parsed, dict):
        raise GoogleAPIRequestShapeError(
            "Google API JSON GET did not return a JSON object."
        )
    return parsed


def post_json(
    path: str,
    payload: dict[str, Any],
    *,
    timeout_s: int | None = None,
    _api_key: str | None = None,
    _post: Any | None = None,
) -> dict[str, Any]:
    """POST a Google API JSON resource using the shared BYO-key auth."""
    if not isinstance(payload, dict):
        raise GoogleAPIRequestShapeError("Google payload must be a dict.")
    key = _api_key or resolve_api_key()
    timeout = int(timeout_s or otr_env.get("OTR_GOOGLE_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    post = _post or _post_json
    parsed = _quota_retry(
        lambda: post(path, payload, api_key=key, timeout_s=timeout),
        label=f"POST {path}")
    if not isinstance(parsed, dict):
        raise GoogleAPIRequestShapeError(
            "Google API JSON POST did not return a JSON object."
        )
    return parsed


def download_media(
    path_or_url: str,
    *,
    timeout_s: int | None = None,
    _api_key: str | None = None,
    _get: Any | None = None,
) -> bytes:
    """Download a Google API media resource using the shared BYO-key auth."""
    key = _api_key or resolve_api_key()
    timeout = int(timeout_s or otr_env.get("OTR_GOOGLE_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    getter = _get or _get_bytes
    # The clip download runs inside the same fan-out that 429s (Sonnet):
    # it gets the same bounded backoff as the submit and the poll.
    data = _quota_retry(
        lambda: getter(
            path_or_url,
            api_key=key,
            timeout_s=timeout,
            accept="video/mp4,application/octet-stream",
        ),
        label=f"DOWNLOAD {path_or_url}")
    if not data:
        raise GoogleAPIRequestShapeError("Google API media download was empty.")
    return data


def create_interaction(
    payload: dict[str, Any],
    *,
    timeout_s: int | None = None,
    max_retries: int | None = None,
    _api_key: str | None = None,
    _post: Any | None = None,
) -> dict[str, Any]:
    """POST one Gemini Interactions request and return its parsed JSON body."""
    if not isinstance(payload, dict):
        raise GoogleAPIRequestShapeError("Google payload must be a dict.")
    if not payload.get("model"):
        raise GoogleAPIRequestShapeError("Google payload missing required 'model'.")
    if "input" not in payload:
        raise GoogleAPIRequestShapeError("Google payload missing required 'input'.")

    key = _api_key or resolve_api_key()
    timeout = int(timeout_s or otr_env.get("OTR_GOOGLE_TIMEOUT_S")
                  or DEFAULT_INTERACTION_TIMEOUT_S)
    retries = int(max_retries if max_retries is not None else (
        otr_env.get("OTR_GOOGLE_MAX_RETRIES") or DEFAULT_MAX_RETRIES
    ))
    post = _post or _post_json
    last_exc: Exception | None = None
    quota_budget = new_quota_budget()   # ONE 429 budget for the whole call
    for attempt in range(max(0, retries) + 1):
        try:
            return _quota_retry(
                lambda: post(
                    "/v1beta/interactions",
                    payload,
                    api_key=key,
                    timeout_s=timeout,
                ),
                label=f"interactions {payload.get('model')}",
                quota=quota_budget)
        except GoogleAPIBillingOrQuotaError:
            raise
        except GoogleAPIModelUnavailableError:
            raise
        except GoogleAPIError as exc:
            last_exc = exc
            # The classifier already decided (_attach_evidence): an auth,
            # request-shape or other non-retryable HTTP answer will not change
            # on a resend, so it is raised at once instead of POSTed again.
            # 408/409/425 are "try again" answers by definition and keep their
            # retries even though the classifier files them as plain http.
            final = (getattr(exc, "retryable", True) is False
                     and getattr(exc, "http_status", None) not in _RESENDABLE_HTTP)
            if attempt >= retries or final:
                raise
            time.sleep(min(2.0, 0.25 * (2 ** attempt)))
    assert last_exc is not None
    raise last_exc


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_INTERACTION_TIMEOUT_S",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT_S",
    "GoogleAPIBillingOrQuotaError",
    "GoogleAPIError",
    "GoogleAPIKeyMissingError",
    "GoogleAPIModelUnavailableError",
    "GoogleAPIRequestShapeError",
    "create_interaction",
    "download_media",
    "get_json",
    "post_json",
    "resolve_api_key",
]
