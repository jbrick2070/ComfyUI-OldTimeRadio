"""The one JSON request the OpenRouter and Comfy credits lanes make.

A provider answers where it was asked, so a redirect is returned as the
failure it is and never followed: following one would send the script, and
perhaps the key, to an address nobody chose. The reply is read up to a cap.
"""
from __future__ import annotations

import json

#: Far above any script a model can write, and any model list; a reply past it
#: is not an answer.
REPLY_MAX_BYTES = 64 * 1024 ** 2


def request_json(method: str, url: str, *, headers: dict, timeout_s: int,
                 payload: "dict | None" = None) -> dict:
    """Send ``payload``, if any, and return ``{"status_code", "json", "text"}``;
    ``json`` is None when the reply is not JSON. Raises on a transport failure."""
    import requests  # lazy: importing the pack stays network-free

    with requests.request(
            method, url, timeout=timeout_s,
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
            allow_redirects=False, stream=True) as resp:
        body = bytearray()
        for chunk in resp.iter_content(1 << 16):
            body += chunk
            if len(body) > REPLY_MAX_BYTES:
                raise ValueError("the reply is larger than %d MB; it was not read"
                                 % (REPLY_MAX_BYTES >> 20))
        status = resp.status_code
    text = bytes(body).decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    return {"status_code": status, "json": parsed, "text": text}


def get_json(url: str, *, headers: dict, timeout_s: int):
    """The parsed answer of a plain read; anything but a 200 with JSON raises."""
    reply = request_json("GET", url, headers=headers, timeout_s=timeout_s)
    if reply["status_code"] != 200 or reply["json"] is None:
        raise OSError("the provider answered HTTP %s" % reply["status_code"])
    return reply["json"]
