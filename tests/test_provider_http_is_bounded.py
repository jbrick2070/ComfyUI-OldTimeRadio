"""The OpenRouter and Comfy credits lanes' one request: no redirect, a size cap.

Runs against real local HTTP servers, so what is checked is what is sent.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from nodes import _otr_comfy_backend as COMFY
from nodes import _otr_openrouter_backend as OPENROUTER
from nodes._otr_shared import cloud_slug_preflight, provider_http


@pytest.fixture
def server():
    seen, answer = [], {"status": 200, "headers": {}, "body": b"{}"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.do_POST()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.path, dict(self.headers), body))
            reply = answer if self.path != "/elsewhere" else {
                "status": 200, "headers": {}, "body": b'{"moved": true}'}
            self.send_response(reply["status"])
            for name, value in reply["headers"].items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(reply["body"])
            except OSError:  # the client stopped reading, which is the point
                pass

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen, answer
    httpd.shutdown()
    httpd.server_close()


def _comfy(base):
    return COMFY._post_comfy_chat_completion(
        url=base + "/chat", bearer="test-key", payload={"q": "Olá"}, timeout_s=10)


def _openrouter(base):
    return OPENROUTER._post_chat_completion(
        base_url=base, api_key="test-key", payload={"q": "Olá"}, timeout_s=10)


@pytest.mark.parametrize("post", [_comfy, _openrouter])
def test_an_ordinary_reply_arrives_whole(server, post):
    base, seen, answer = server
    answer["body"] = json.dumps({"text": "Olá"}, ensure_ascii=False).encode("utf-8")
    assert post(base) == {"status_code": 200, "json": {"text": "Olá"},
                          "text": '{"text": "Olá"}'}
    _path, headers, body = seen[0]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Content-Type"] == "application/json"
    assert json.loads(body) == {"q": "Olá"}


@pytest.mark.parametrize("post", [_comfy, _openrouter])
def test_a_redirect_is_the_failure_it_is_and_sends_nothing_on(server, post):
    base, seen, answer = server
    answer.update(status=307, headers={"Location": base + "/elsewhere"}, body=b"moved")
    assert post(base)["status_code"] == 307
    assert len(seen) == 1


def test_a_reply_past_the_cap_is_refused(server, monkeypatch):
    base, _seen, answer = server
    monkeypatch.setattr(provider_http, "REPLY_MAX_BYTES", 1 << 20)
    answer["body"] = b"x" * (3 << 20)
    with pytest.raises(ValueError, match="larger than 1 MB"):
        _comfy(base)


def test_a_reply_that_is_not_json_keeps_its_text(server):
    base, _seen, answer = server
    answer.update(status=502, body=b"<html>bad gateway</html>")
    assert _comfy(base) == {"status_code": 502, "json": None,
                            "text": "<html>bad gateway</html>"}


#: Taken at import: conftest blocks the real one in every test, and here it
#: only ever talks to the local server above.
_FETCH_MODELS = OPENROUTER._fetch_models_json


def _model_list(base):
    return _FETCH_MODELS(base_url=base, api_key="test-key", timeout_s=10)


def test_the_model_list_is_read_the_same_way(server):
    base, seen, answer = server
    answer["body"] = b'{"data": [{"id": "x/y"}]}'
    assert _model_list(base) == [{"id": "x/y"}]
    assert seen[0][0] == "/models" and seen[0][1]["Authorization"] == "Bearer test-key"
    answer.update(status=307, headers={"Location": base + "/elsewhere"}, body=b"{}")
    with pytest.raises(OSError, match="HTTP 307"):
        _model_list(base)
    assert len(seen) == 2


def test_the_check_that_a_model_exists_is_bounded_too(server, monkeypatch):
    base, seen, answer = server
    answer.update(status=302, headers={"Location": base + "/elsewhere"}, body=b"{}")
    with pytest.raises(OSError, match="HTTP 302"):
        cloud_slug_preflight._live_openrouter_get_json(base + "/models")
    assert len(seen) == 1 and "Authorization" not in seen[0][1]
    monkeypatch.setattr(provider_http, "REPLY_MAX_BYTES", 1000)
    answer.update(status=200, headers={}, body=b"x" * 5000)
    with pytest.raises(ValueError, match="larger than"):
        cloud_slug_preflight._live_openrouter_get_json(base + "/models")
