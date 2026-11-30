"""Code review of the registry fixes, 2026-11-29."""

from __future__ import annotations

import io

import pytest

from nodes._otr_shared import credential_origin as CO


def test_a_fake_ip_network_can_opt_out_of_the_address_rule(monkeypatch):
    """A proxy in fake-IP mode answers every name with 198.18.x.x; the cloud
    result downloader's opt-out covers the credential redirects too."""
    monkeypatch.setattr(CO, "_host_addresses", lambda host: ["198.18.0.7"])
    monkeypatch.delenv("OTR_CLOUD_RESULT_ANY_HOST", raising=False)
    with pytest.raises(CO.UnsafeRedirectError, match="OTR_CLOUD_RESULT_ANY_HOST"):
        CO.refuse_unsafe_redirect("https://storage.example.com/clip",
                                  origin_url="https://api.example.com/x")
    monkeypatch.setenv("OTR_CLOUD_RESULT_ANY_HOST", "1")
    CO.refuse_unsafe_redirect("https://storage.example.com/clip",
                              origin_url="https://api.example.com/x")
    # https is still required with the opt-out.
    with pytest.raises(CO.UnsafeRedirectError):
        CO.refuse_unsafe_redirect("http://storage.example.com/clip",
                                  origin_url="https://api.example.com/x")


class _Stream:
    def __init__(self, data):
        self._io = io.BytesIO(data)
        self.asked = []

    def read(self, amount=-1):
        self.asked.append(amount)
        return self._io.read(amount)


def test_the_reader_asks_in_chunks_and_keeps_the_cap():
    stream = _Stream(b"x" * 100)
    assert CO.read_at_most(stream, 1 << 30) == b"x" * 100
    assert max(stream.asked) <= CO._READ_CHUNK
    assert CO.read_at_most(_Stream(b"y" * 10), 10) == b"y" * 10
    with pytest.raises(CO.ResponseTooLargeError):
        CO.read_at_most(_Stream(b"z" * 11), 10)


def test_a_second_clash_keeps_a_numbered_copy(monkeypatch, tmp_path):
    import sys
    import types

    from nodes import _otr_paths as P

    module = types.ModuleType("folder_paths")
    module.get_output_directory = lambda: str(tmp_path / "output")
    module.get_system_user_directory = (
        lambda name="system": str(tmp_path / "user" / ("__" + name)))
    monkeypatch.setitem(sys.modules, "folder_paths", module)
    monkeypatch.delenv("OTR_STATE_DIR", raising=False)
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path / "output"))
    old = tmp_path / "output" / "otr" / "episodes" / "_shared" / "state"
    old.mkdir(parents=True)
    (old / "news_history.json").write_text("third", encoding="utf-8")
    new = tmp_path / "user" / "__old_time_radio"
    (new / P.STATE_MOVE_CONFLICTS).mkdir(parents=True)
    (new / "news_history.json").write_text("first", encoding="utf-8")
    (new / P.STATE_MOVE_CONFLICTS / "news_history.json").write_text(
        "second", encoding="utf-8")
    monkeypatch.setattr(P, "_STATE_MOVE_TRIED", set())
    assert P.otr_state_dir() == new
    assert (new / P.STATE_MOVE_CONFLICTS / "news_history.1.json").read_text(
        encoding="utf-8") == "third"
    assert not old.exists()


def test_the_openrouter_warning_is_said_once(monkeypatch, caplog):
    from nodes import _otr_openrouter_backend as O

    monkeypatch.setattr(O, "_BASE_URL_WARNED", set())
    monkeypatch.setenv("OPENROUTER_BASE_URL", "http://proxy.example.com:8080/v1")
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert O.resolve_base_url() == O.DEFAULT_BASE_URL
    assert sum("OPENROUTER_BASE_URL" in r.getMessage() for r in caplog.records) == 1
