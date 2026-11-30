"""A prompt's Comfy API key goes when its episode ends (registry review,
2026-11-29): the mux releases it, and the next prompt sweeps any a dead
run left behind."""

from __future__ import annotations

from nodes._otr_shared import cloud_media_backend as B


def _live(monkeypatch, prompt_id):
    monkeypatch.setattr(B, "live_prompt_id", lambda: prompt_id)


def test_the_next_prompt_sweeps_a_finished_prompts_key(monkeypatch):
    monkeypatch.setattr(B, "_PROMPT_API_KEYS", {})
    _live(monkeypatch, "first")
    assert B.stash_prompt_api_key("first", "key-one")
    _live(monkeypatch, "second")
    assert B.stash_prompt_api_key("second", "key-two")
    assert B.prompt_api_key("first") is None
    assert B.prompt_api_key("second") == "key-two"


def test_without_a_live_prompt_only_age_sweeps(monkeypatch):
    monkeypatch.setattr(B, "_PROMPT_API_KEYS", {})
    _live(monkeypatch, None)
    B.stash_prompt_api_key("a", "key-a")
    B.stash_prompt_api_key("b", "key-b")
    assert B.prompt_api_key("a") == "key-a"


def test_releasing_the_live_prompt_drops_its_key(monkeypatch):
    monkeypatch.setattr(B, "_PROMPT_API_KEYS", {})
    _live(monkeypatch, "run")
    B.stash_prompt_api_key("run", "key-run")
    B.release_live_prompt()
    assert B.prompt_api_key("run") is None


def test_the_mux_releases_even_when_it_raises(monkeypatch):
    from nodes import otr_master_audio_mux as M

    released = []
    monkeypatch.setattr(M, "_release_cloud_prompt", lambda: released.append(1))

    @M._releases_cloud_prompt
    def boom(*a, **k):
        raise RuntimeError("mux failed")
    try:
        boom()
    except RuntimeError:
        pass
    assert released == [1]
    # And the node's own entry point carries it.
    assert M.OTRMasterAudioMux.mux.__wrapped__ is not M.OTRMasterAudioMux.mux
