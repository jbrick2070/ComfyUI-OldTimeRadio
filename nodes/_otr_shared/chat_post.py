"""The one POST the cloud chat writers use (OpenRouter and Comfy credits).

A chat endpoint answers where it was asked, so a redirect is returned as the
failure it is and never followed: following one would send the script, and
perhaps the key, to an address nobody chose. The reply is read up to a cap.
"""
from __future__ import annotations

import json

#: Far above any script a model can write; a reply past it is not a chat reply.
REPLY_MAX_BYTES = 64 * 1024 ** 2


def post_json(url: str, *, headers: dict, payload: dict, timeout_s: int) -> dict:
    """POST ``payload`` and return ``{"status_code", "json", "text"}``; ``json``
    is None when the reply is not JSON. Raises on a transport failure."""
    import requests  # lazy: importing the pack stays network-free

    with requests.request(
            "POST", url, data=json.dumps(payload).encode("utf-8"), timeout=timeout_s,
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
