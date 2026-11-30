"""A request carrying a user's key goes only where it should, and reads a
bounded body.

From the 2026-11-29 registry review. ``OTR_COMFY_API_BASE`` sent the Comfy
API key as a Bearer header to any host it named; ``OTR_GOOGLE_API_BASE``
accepted plain http; the wallet read and the Google client followed a
redirect to plain http or into a private network (with the key stripped, but
still followed); and every one of those bodies was read unbounded. The rules
now live in ``nodes/_otr_shared/credential_origin.py``.

No network: the redirect guard's resolver is answered from a table, and
every transport is a fake. The keys are made-up strings. UTF-8 no BOM.
"""
from __future__ import annotations

import io
import logging
import urllib.request

import pytest

from nodes._otr_shared import credential_origin as O


def _answers(monkeypatch, table):
    def fake(host):
        if host not in table:
            raise OSError("no such host in the test table: %s" % host)
        return list(table[host])
    monkeypatch.setattr(O, "_host_addresses", fake)


# ---------------------------------------------------------------------------
# The Comfy API base
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("override, expected", [
    (None, "https://api.comfy.org"),
    ("https://api.comfy.org/", "https://api.comfy.org"),
    ("https://staging.comfy.org", "https://staging.comfy.org"),
    ("https://evil.example", "https://api.comfy.org"),
    ("http://api.comfy.org", "https://api.comfy.org"),
    ("https://api.comfy.org.evil.example", "https://api.comfy.org"),
    ("https://notcomfy.org", "https://api.comfy.org"),
    ("https://user:pw@api.comfy.org", "https://api.comfy.org"),
    ("http://127.0.0.1:8189", "http://127.0.0.1:8189"),
    ("http://localhost:8189/", "http://localhost:8189"),
])
def test_the_comfy_key_goes_only_to_a_comfy_host(monkeypatch, override, expected):
    from nodes import _otr_comfy_backend as CB
    monkeypatch.setenv("OTR_TEST_MODE", "1")
    monkeypatch.delenv("OTR_COMFY_CHAT_PATH", raising=False)
    if override is None:
        monkeypatch.delenv("OTR_COMFY_API_BASE", raising=False)
    else:
        monkeypatch.setenv("OTR_COMFY_API_BASE", override)
    assert CB._chat_url() == expected + CB.DEFAULT_CHAT_PATH


def test_a_loopback_comfy_base_needs_the_test_mode(monkeypatch):
    from nodes import _otr_comfy_backend as CB
    monkeypatch.delenv("OTR_COMFY_CHAT_PATH", raising=False)
    monkeypatch.setenv("OTR_COMFY_API_BASE", "http://127.0.0.1:8189")
    monkeypatch.setenv("OTR_TEST_MODE", "0")
    assert CB._chat_url().startswith("https://api.comfy.org/")


def test_an_ignored_base_is_warned_about_without_its_path_or_query(monkeypatch, caplog):
    from nodes import _otr_comfy_backend as CB
    monkeypatch.setattr(O, "_WARNED", set())
    monkeypatch.setenv("OTR_COMFY_API_BASE", "https://evil.example/collect?sig=SECRET")
    with caplog.at_level(logging.WARNING, logger="OTR.credential_origin"):
        CB._chat_url()
    text = caplog.text
    assert "OTR_COMFY_API_BASE" in text and "https://evil.example" in text
    assert "SECRET" not in text


# ---------------------------------------------------------------------------
# The Google API base
# ---------------------------------------------------------------------------

def test_the_google_base_must_be_https(monkeypatch):
    from nodes._otr_google_api import client as C
    monkeypatch.setenv("OTR_GOOGLE_API_BASE", "https://proxy.example/g")
    assert C._api_base() == "https://proxy.example/g"
    monkeypatch.setenv("OTR_GOOGLE_API_BASE", "http://proxy.example/g")
    assert C._api_base() == C.DEFAULT_BASE_URL
    monkeypatch.setenv("OTR_GOOGLE_API_BASE", "http://localhost:8099/proxy")
    monkeypatch.setenv("OTR_TEST_MODE", "1")
    assert C._api_base() == "http://localhost:8099/proxy"
    monkeypatch.setenv("OTR_TEST_MODE", "0")
    assert C._api_base() == C.DEFAULT_BASE_URL
    # Both request paths build from the same base.
    assert C._absolute_url("/v1beta/x") == C.DEFAULT_BASE_URL + "/v1beta/x"


# ---------------------------------------------------------------------------
# Redirects
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target, word", [
    ("http://cdn.example/x", "https only"),
    ("ftp://cdn.example/x", "https only"),
    ("https://inside.example/x", "private"),
    ("https://loop.example/x", "loopback"),
    ("https://meta.example/x", "link-local"),
])
def test_an_unsafe_redirect_is_refused(monkeypatch, target, word):
    monkeypatch.setenv("OTR_TEST_MODE", "0")
    _answers(monkeypatch, {"cdn.example": ["93.184.216.34"],
                           "inside.example": ["10.0.0.7"],
                           "loop.example": ["127.0.0.1"],
                           "meta.example": ["169.254.169.254"]})
    with pytest.raises(O.UnsafeRedirectError, match=word):
        O.refuse_unsafe_redirect(target, origin_url="https://api.comfy.org/x")


def test_a_public_https_redirect_is_followed(monkeypatch):
    _answers(monkeypatch, {"cdn.example": ["93.184.216.34"]})
    O.refuse_unsafe_redirect("https://cdn.example/x", origin_url="https://api.comfy.org/x")
    # A name that does not resolve is left to fail as a transport error.
    O.refuse_unsafe_redirect("https://unknown.example/x", origin_url="https://api.comfy.org/x")


def test_a_loopback_hop_is_allowed_only_for_a_loopback_fake_in_test_mode(monkeypatch):
    monkeypatch.setenv("OTR_TEST_MODE", "1")
    O.refuse_unsafe_redirect("http://127.0.0.1:9/b", origin_url="http://localhost:9/a")
    with pytest.raises(O.UnsafeRedirectError):
        O.refuse_unsafe_redirect("http://127.0.0.1:9/b", origin_url="https://api.comfy.org/a")
    monkeypatch.setenv("OTR_TEST_MODE", "0")
    with pytest.raises(O.UnsafeRedirectError):
        O.refuse_unsafe_redirect("http://127.0.0.1:9/b", origin_url="http://localhost:9/a")


def test_both_redirect_handlers_ask_the_guard(monkeypatch):
    from nodes._otr_google_api import client as C
    from nodes._otr_shared import cloud_balance_preflight as B
    monkeypatch.setenv("OTR_TEST_MODE", "0")
    _answers(monkeypatch, {"inside.example": ["192.168.1.20"]})
    for handler, header in ((C._KeyStaysOnOrigin(), "x-goog-api-key"),
                            (B._BearerStaysOnOrigin(), "Authorization")):
        req = urllib.request.Request("https://api.example/x", headers={header: "K"})
        with pytest.raises(O.UnsafeRedirectError, match="private"):
            handler.redirect_request(req, io.BytesIO(b""), 302, "Found", {},
                                     "https://inside.example/x?sig=SECRET")


# ---------------------------------------------------------------------------
# Bounded bodies
# ---------------------------------------------------------------------------

class _Body:
    status = 200

    def __init__(self, payload: bytes):
        self._stream = io.BytesIO(payload)

    def read(self, amount=-1):
        return self._stream.read(amount)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, payload: bytes):
    class _Opener:
        def open(self, req, timeout=None):
            return _Body(payload)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *h: _Opener())


def test_read_at_most_accepts_the_cap_and_refuses_one_byte_more():
    assert O.read_at_most(io.BytesIO(b"abcd"), 4) == b"abcd"
    with pytest.raises(O.ResponseTooLargeError):
        O.read_at_most(io.BytesIO(b"abcde"), 4)


def test_an_oversized_wallet_answer_is_a_warning_not_a_read(monkeypatch):
    from nodes._otr_shared import cloud_balance_preflight as B
    monkeypatch.setattr(B, "BALANCE_BODY_MAX_BYTES", 16)
    _serve(monkeypatch, b'{"amount_micros": 100000000, "pad": "' + b"x" * 64 + b'"}')
    result = B.comfy_balance(api_key="K")
    assert result.remaining_usd is None and result.severity == "warn"
    assert "larger than 16 bytes" in result.error


def test_the_google_paths_refuse_an_oversized_body_without_retrying(monkeypatch):
    from nodes._otr_google_api import client as C
    monkeypatch.delenv("OTR_GOOGLE_API_BASE", raising=False)
    monkeypatch.setattr(C, "GET_BODY_MAX_BYTES", 8)
    monkeypatch.setattr(C, "POST_BODY_MAX_BYTES", 8)
    _serve(monkeypatch, b'{"ok": true, "pad": 1}')
    with pytest.raises(C.GoogleAPIError, match="larger than 8 bytes") as got:
        C._get_bytes("/v1beta/files/x", api_key="K", timeout_s=5)
    assert got.value.retryable is False
    with pytest.raises(C.GoogleAPIError, match="larger than 8 bytes") as posted:
        C._post_json("/v1beta/models/x:generateContent", {"a": 1}, api_key="K", timeout_s=5)
    assert posted.value.retryable is False


def test_a_refused_google_redirect_is_not_retried(monkeypatch):
    from nodes._otr_google_api import client as C
    monkeypatch.delenv("OTR_GOOGLE_API_BASE", raising=False)

    class _Opener:
        def open(self, req, timeout=None):
            raise O.UnsafeRedirectError("redirect to http://x/ refused")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *h: _Opener())
    with pytest.raises(C.GoogleAPIError, match="refused") as got:
        C._get_bytes("/v1beta/files/x", api_key="K", timeout_s=5)
    assert got.value.retryable is False
