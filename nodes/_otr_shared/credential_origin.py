"""Where a request that carries a credential may go, and how much it may read.

Three transports send a key the user gave the pack: the Comfy chat proxy
(``_otr_comfy_backend``, a Bearer header), the wallet read
(``cloud_balance_preflight``, a Bearer header) and the Google client
(``_otr_google_api.client``, an ``x-goog-api-key`` header). Before the
2026-11-29 registry review each had its own answer to three questions, and
two of the answers were "anywhere":

1. A BASE URL FROM THE ENVIRONMENT. ``OTR_COMFY_API_BASE`` sent the Comfy key
   to any host it named, over any scheme. :func:`pinned_base_url` admits an
   override only on https to an allowed host, or to a loopback address while
   the suite runs (``OTR_TEST_MODE=1``); anything else is ignored with a
   warning that names the setting and the host, never a key.
2. A REDIRECT. urllib follows a 30x to http, and to a private or loopback
   address. The handlers already dropped the key off the origin; a redirect
   to a non-https URL or a non-public address is now REFUSED by
   :func:`refuse_unsafe_redirect`, not followed. The address rule is the feed
   reader's (``_otr_feed_fetch._reject_reason``): every address the name
   resolves to must be publicly routable.
3. A BODY. A balance or an API reply was read with ``resp.read()``, unbounded.
   :func:`read_at_most` reads one byte past the cap and refuses on it.

Stdlib only, and the feed reader is imported lazily, so this module stays a
leaf any transport can import at any point in boot.
"""
from __future__ import annotations

import ipaddress
import logging
import socket
import urllib.error
from urllib.parse import urlsplit

try:
    from . import env as otr_env
except ImportError:  # pragma: no cover -- flat (sys.path) load
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger("OTR.credential_origin")

__all__ = [
    "ResponseTooLargeError",
    "UnsafeRedirectError",
    "is_loopback_host",
    "pinned_base_url",
    "read_at_most",
    "refuse_unsafe_redirect",
    "shown_url",
]


class UnsafeRedirectError(urllib.error.URLError):
    """A redirect to a non-https URL or a non-public address, refused.

    A ``URLError`` so every transport's existing "transport failure" branch
    reports it; the text names scheme, host and path only.
    """


class ResponseTooLargeError(ValueError):
    """A response body passed the reader's cap and was not read further."""


def _test_mode() -> bool:
    return str(otr_env.get("OTR_TEST_MODE", "") or "").strip() == "1"


def shown_url(url) -> str:
    """A URL as a message may carry it: scheme, host, port and path only.

    No user-info and no query string, either of which can hold a secret.
    """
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


def is_loopback_host(host) -> bool:
    """``localhost`` or a loopback IP literal (v4, v6, or v4-mapped v6)."""
    name = str(host or "").strip().lower().strip("[]")
    if not name:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _host_allowed(host: str, allowed_hosts, allowed_domains) -> bool:
    if allowed_hosts is None and allowed_domains is None:
        return True  # any host, as long as the scheme is https
    if host in (allowed_hosts or ()):
        return True
    return any(host.endswith("." + domain) for domain in (allowed_domains or ()))


# One warning per distinct ignored value, so a render does not repeat it.
_WARNED: set = set()


def pinned_base_url(raw, *, default: str, setting: str,
                    allowed_hosts=None, allowed_domains=None) -> str:
    """``raw`` when it is a safe place to send a credential, else ``default``.

    Safe means one of:
      * https, no user-info, and a host in ``allowed_hosts`` or a subdomain of
        one of ``allowed_domains`` (both ``None`` admits any https host);
      * http or https to a loopback host while ``OTR_TEST_MODE=1`` -- the
        suite's local fakes, and nothing a shipped install sets.

    An unsafe value is IGNORED, never "fixed": a warning names ``setting`` and
    the value's scheme and host, and the default is used. Trailing slashes
    are stripped from whatever is returned.
    """
    value = str(raw or "").strip()
    if not value:
        return default.rstrip("/")
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").lower()
        has_userinfo = bool(parts.username or parts.password)
    except ValueError:
        parts, host, has_userinfo = None, "", True
    if parts is not None and host and not has_userinfo:
        scheme = (parts.scheme or "").lower()
        if scheme == "https" and _host_allowed(host, allowed_hosts, allowed_domains):
            return value.rstrip("/")
        if scheme in ("http", "https") and _test_mode() and is_loopback_host(host):
            return value.rstrip("/")
    shown = shown_url(value)
    if (setting, shown) not in _WARNED:
        _WARNED.add((setting, shown))
        log.warning(
            "%s=%s is ignored: a credential is sent only over https to %s. "
            "Using %s.", setting, shown, _allowed_text(allowed_hosts, allowed_domains),
            default)
    return default.rstrip("/")


def _allowed_text(allowed_hosts, allowed_domains) -> str:
    if allowed_hosts is None and allowed_domains is None:
        return "the configured host"
    names = list(allowed_hosts or ()) + ["*." + d for d in (allowed_domains or ())]
    return " or ".join(names)


def _host_addresses(host: str) -> list:
    """Every address ``host`` resolves to. A seam: tests answer it without DNS."""
    return [info[4][0] for info in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)]


def _reject_reason(ip) -> str:
    try:
        from .._otr_feed_fetch import _reject_reason as feed_reject_reason
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_feed_fetch import _reject_reason as feed_reject_reason  # type: ignore
    return feed_reject_reason(ip)


def refuse_unsafe_redirect(newurl, *, origin_url) -> None:
    """Raise :class:`UnsafeRedirectError` unless ``newurl`` is safe to follow.

    Safe means https to a host whose every resolved address is publicly
    routable. While ``OTR_TEST_MODE=1``, a redirect from a loopback origin to
    a loopback target is let through, whatever its scheme, so a local fake
    can exercise the handler. A name that does not resolve is not refused
    here: the follow then fails as the ordinary transport error it is.
    """
    shown = shown_url(newurl)
    try:
        parts = urlsplit(str(newurl))
        host = parts.hostname or ""
        scheme = (parts.scheme or "").lower()
    except ValueError:
        raise UnsafeRedirectError("redirect to an unparsable URL refused") from None
    try:
        origin_host = urlsplit(str(origin_url)).hostname or ""
    except ValueError:
        origin_host = ""
    if _test_mode() and is_loopback_host(host) and is_loopback_host(origin_host):
        return
    if scheme != "https":
        raise UnsafeRedirectError(
            "redirect to %s refused: a request carrying a key follows https only"
            % shown)
    if not host:
        raise UnsafeRedirectError("redirect to %s refused: it names no host" % shown)
    # A proxy or VPN client in fake-IP mode answers every name with a private
    # address (198.18.0.0/15), which would refuse every redirect. The cloud
    # result downloader's opt-out covers that network shape here too; https
    # is still required.
    if str(otr_env.get("OTR_CLOUD_RESULT_ANY_HOST", "") or "").strip() == "1":
        return
    try:
        addresses = _host_addresses(host)
    except (OSError, UnicodeError, ValueError):
        return
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(str(raw).split("%", 1)[0])
        except ValueError:
            continue
        reason = _reject_reason(ip)
        if reason:
            raise UnsafeRedirectError(
                "redirect to %s refused: the host resolves to an address that "
                "is %s; a request carrying a key follows public hosts only "
                "(on a network that maps every host to a private address, set "
                "OTR_CLOUD_RESULT_ANY_HOST=1)" % (shown, reason))


def read_at_most(stream, max_bytes: int) -> bytes:
    """Read a response body, refusing one larger than ``max_bytes``.

    Reads ``max_bytes + 1`` so a body of exactly the cap is accepted and one
    byte more is not, without holding more than that in memory.
    """
    chunks, total = [], 0
    while True:
        # Chunked, so an unsized (close-delimited) body does not make the
        # reader allocate the whole cap up front.
        chunk = stream.read(min(_READ_CHUNK, max_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise ResponseTooLargeError(
                "response body is larger than %d bytes; refused" % max_bytes)
    return b"".join(chunks)


#: How much :func:`read_at_most` asks the stream for at a time.
_READ_CHUNK = 1 << 20
