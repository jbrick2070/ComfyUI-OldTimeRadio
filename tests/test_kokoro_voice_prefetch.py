"""A fresh install can speak without the operator downloading anything.

THE PROBLEM (operator, 2026-08-24). Someone installs the pack from the Comfy
registry, clicks Run, and needs a voice. Of the four LOCAL TTS engines, two
(`indextts2`, `chatterbox`) declare `requires_voice_ref = True` -- they
CLONE, so they need a reference WAV the user must supply, and a fresh install
ships none. That left exactly two zero-setup engines: Bark, whose voices live
inside its weights, and Kokoro, whose voices are separate files that nothing
fetched.

Measured on disk: Bark 4.2 GB, Kokoro 327 MB. A 13x tax on the 8 GB tier, and
the entire gap was ~14 MB of 523 KB voice files.

WHAT THIS SUITE PINS:
* the prefetch cannot make the RENDER path network -- that rule is why
  `eng_kokoro` fails closed instead of fetching, after a mid-render hub fetch
  once 404'd and aborted a finished episode;
* the voice names are REAL upstream files, not plausible-looking strings;
* enough voices for a full cast, since two characters never share one;
* boot survives every failure mode -- no internet, no hub library, no disk.

CPU-only: no model, no network (every network path is monkeypatched).
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "nodes"))

import _otr_kokoro_voice_prefetch as PRE  # noqa: E402


@pytest.fixture(autouse=True)
def _an_empty_hub_cache(monkeypatch, tmp_path):
    """The pinned fetch uses a verified copy already in the Hugging Face cache
    before it asks the network (``_otr_model_pins.cached_copy``). A dev box's
    real cache would then answer for every fake hub below, so each test gets
    an empty one."""
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "empty_hub"))
    # conftest turns the fetch off for the whole run; these tests ARE the fetch,
    # and every network path in them is monkeypatched.
    monkeypatch.delenv("OTR_SKIP_KOKORO_PREFETCH", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(PRE, "_SETTLED", False)


def _pin_voice_bytes(monkeypatch, data, prefetch=PRE):
    """Make ``data`` the pinned content of every voice file, for a fake hub.
    ``prefetch`` picks the module instance whose pin table is changed."""
    import hashlib

    pins = prefetch._pins
    repo, revision, files = pins.SOURCES[pins.KOKORO]
    row = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(pins.SOURCES, pins.KOKORO, (repo, revision, dict(
        files, **{name: row for name in files if name.startswith("voices/")})))


# --------------------------------------------------------------------------- #
# the voice list is real, and big enough to dress a cast
# --------------------------------------------------------------------------- #
def test_every_declared_voice_is_a_real_upstream_file():
    """The names came from a live listing of `hexgrad/Kokoro-82M`; this pins
    their SHAPE so a typo cannot creep in later. A voice that does not exist
    upstream is a 404 at boot and a voice missing at cast time -- and
    `eng_kokoro` fails an episode closed on a missing voice file."""
    for voice in PRE.ENGLISH_VOICES:
        assert voice[:2] in {"bf", "bm", "af", "am"}, voice
        assert voice[2] == "_" and voice[3:], voice
        assert voice.islower(), voice


def test_english_only_no_dead_weight():
    """The repo ships 54 voices; 26 are Spanish, French, Italian, Hindi,
    Japanese, Portuguese and Chinese. This show has no use for them, and they
    would double the download."""
    foreign_prefixes = {"ef", "em", "ff", "hf", "hm", "if", "im",
                        "jf", "jm", "pf", "pm", "zf", "zm"}
    for voice in PRE.ENGLISH_VOICES:
        assert voice[:2] not in foreign_prefixes, voice


def test_enough_voices_for_the_largest_cast():
    """TWO CHARACTERS NEVER SHARE A VOICE -- enforced by the casting
    validator's `taken` set and `_assert_unique_bark_voices`. Casts run to 6
    on the legacy banks and 10 on scifi_news_pro, and a gender-balanced cast
    halves the usable pool, so the FOUR announcer voices could never have
    dressed one."""
    males = [v for v in PRE.ENGLISH_VOICES if v[1] == "m"]
    females = [v for v in PRE.ENGLISH_VOICES if v[1] == "f"]

    assert len(PRE.ENGLISH_VOICES) >= 10, "must cover the largest cast"
    assert len(males) >= 10, f"a same-gender cast of 10 needs 10 male voices"
    assert len(females) >= 10, "same for female"


def test_the_announcer_pool_is_covered_by_the_prefetch():
    """`eng_kokoro` draws its announcer from a curated British pool and fails
    CLOSED if the file is absent, so every one of those must be fetched or a
    fresh install cannot even open an episode."""
    from nodes._otr_audio_engines.eng_kokoro import ANNOUNCER_VOICE_POOL

    for voice in ANNOUNCER_VOICE_POOL:
        assert voice in PRE.ENGLISH_VOICES, (
            f"{voice} is drawn by the announcer but never prefetched")


def test_the_prefetch_targets_the_engine_s_own_voices_dir():
    """The subdir is duplicated rather than imported (the engine cannot be
    imported this early at prestartup), so it is pinned against drift here --
    a mismatch means files land where nothing reads them."""
    from nodes._otr_audio_engines import eng_kokoro

    assert PRE._KOKORO_MODEL_SUBDIR == os.path.join(
        *eng_kokoro._KOKORO_MODEL_SUBDIR.split(os.sep))


# --------------------------------------------------------------------------- #
# the render path must stay offline -- the rule this fix must not break
# --------------------------------------------------------------------------- #
def test_the_engine_still_refuses_to_fetch_mid_render():
    """THE LOAD-BEARING GUARANTEE. `eng_kokoro` raises a named EngineUnusable
    rather than downloading inside the per-line loop, because a mid-render hub
    fetch once 404'd and aborted a finished episode. The one fetch is the
    prefetch call in begin_episode, which runs once, before the first line --
    if a future edit put a fetch anywhere else in the engine, this fails."""
    import inspect

    from nodes._otr_audio_engines import eng_kokoro

    source = inspect.getsource(eng_kokoro)
    assert "never downloads" in source
    for banned in ("hf_hub_download", "snapshot_download"):
        assert banned not in source, (
            f"{banned} in eng_kokoro would reopen the mid-render fetch that "
            "aborted a live episode")
    tree = ast.parse(source)
    callers = sorted(
        node.name for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "_fetch_missing_files"
            for call in ast.walk(node)))
    assert callers == ["begin_episode"], callers
    generate = inspect.getsource(eng_kokoro.KokoroEngine.generate_voice)
    assert "_fetch_missing_files" not in generate and "prefetch" not in generate


# --------------------------------------------------------------------------- #
# boot survives every failure mode -- a voice is never worth a dead boot
# --------------------------------------------------------------------------- #
def test_no_network_is_a_log_line_not_an_exception(monkeypatch, tmp_path):
    """A machine with no internet must boot exactly as before."""
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))

    def _boom(*_a, **_k):
        raise OSError("getaddrinfo failed")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _boom)

    receipt = PRE.prefetch_kokoro_voices()

    assert receipt["fetched"] == 0
    assert "getaddrinfo" in receipt["reason"]
    PRE.prefetch_before_first_use()          # must not raise
    assert PRE._SETTLED is False             # the next episode tries again


def test_a_missing_models_dir_is_survivable(monkeypatch):
    monkeypatch.setattr(PRE, "_models_dir", lambda: None)

    receipt = PRE.prefetch_kokoro_voices()

    assert receipt["fetched"] == 0
    assert "models" in receipt["reason"]


def test_an_offline_operator_stays_offline(monkeypatch, tmp_path):
    """A deliberate HF_HUB_OFFLINE=1 is respected -- the prefetch must not
    quietly override an operator's own decision."""
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    receipt = PRE.prefetch_kokoro_voices()

    assert receipt["skipped_offline"] is True
    assert receipt["fetched"] == 0


def test_there_is_an_explicit_opt_out(monkeypatch, tmp_path):
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))
    monkeypatch.setenv("OTR_SKIP_KOKORO_PREFETCH", "1")

    assert PRE.prefetch_kokoro_voices()["skipped_offline"] is True


# --------------------------------------------------------------------------- #
# the ordinary case: after first boot it does nothing at all
# --------------------------------------------------------------------------- #
def test_a_settled_install_fetches_nothing(monkeypatch, tmp_path):
    """THE NO-OP CASE, which is every boot after the first. It must not
    network, so the download function is detonated."""
    voices = tmp_path / PRE._KOKORO_MODEL_SUBDIR / "voices"
    voices.mkdir(parents=True)
    for voice in PRE.admitted_kokoro_voices():
        (voices / f"{voice}.pt").write_bytes(b"x")
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))

    import huggingface_hub

    def _detonate(*_a, **_k):
        raise AssertionError("a settled install must not touch the network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _detonate)

    receipt = PRE.prefetch_kokoro_voices()

    assert receipt["attempted"] == 0 and receipt["fetched"] == 0


def test_only_the_missing_voices_are_fetched(monkeypatch, tmp_path):
    """A partial install tops up rather than re-downloading everything."""
    voices = tmp_path / PRE._KOKORO_MODEL_SUBDIR / "voices"
    voices.mkdir(parents=True)
    present = PRE.ENGLISH_VOICES[:5]
    for voice in present:
        (voices / f"{voice}.pt").write_bytes(b"x")
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))

    missing = PRE.missing_voices(str(voices))

    assert len(missing) == len(PRE.admitted_kokoro_voices()) - len(present)
    for voice in present:
        assert voice not in missing


def test_a_fetched_voice_is_COPIED_not_symlinked(monkeypatch, tmp_path):
    """The hub cache is a separate tree with its own eviction, and
    `eng_kokoro` checks the destination path with os.path.exists before every
    episode -- a dangling link would read as 'voice missing' and fail an
    episode closed."""
    src_dir = tmp_path / "hubcache"
    src_dir.mkdir()
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))
    _pin_voice_bytes(monkeypatch, b"voice-bytes")

    def _fake_download(repo_id, filename, **_k):
        blob = src_dir / os.path.basename(filename)
        blob.write_bytes(b"voice-bytes")
        return str(blob)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    receipt = PRE.prefetch_kokoro_voices()
    landed = tmp_path / PRE._KOKORO_MODEL_SUBDIR / "voices" / "bf_alice.pt"

    assert receipt["fetched"] == len(PRE.admitted_kokoro_voices())
    assert landed.is_file() and not landed.is_symlink()
    assert landed.read_bytes() == b"voice-bytes"


def test_the_startup_voice_fetch_sends_no_credential(monkeypatch, tmp_path):
    """Sonnet review, 2026-11-27: the fetch that runs while ComfyUI starts
    passed no ``token`` argument, and the hub library's default is to attach
    the user's saved login or HF_TOKEN. The files are public, so every call
    says ``token=False``."""
    monkeypatch.setattr(PRE, "_models_dir", lambda: str(tmp_path))
    _pin_voice_bytes(monkeypatch, b"voice-bytes")
    tokens, revisions = [], []

    def _fake_download(repo_id, filename, **kwargs):
        tokens.append(kwargs.get("token", "not passed"))
        revisions.append(kwargs.get("revision", "not passed"))
        blob = tmp_path / os.path.basename(filename)
        blob.write_bytes(b"voice-bytes")
        return str(blob)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    PRE.prefetch_kokoro_voices()

    assert len(tokens) == len(PRE.admitted_kokoro_voices())
    assert all(token is False for token in tokens), set(map(repr, tokens))
    # And every one at the pinned commit, never the repository's `main`.
    assert set(revisions) == {PRE._pins.repo_and_revision(PRE._pins.KOKORO)[1]}


# --------------------------------------------------------------------------- #
# wiring -- the fetch runs at the first Kokoro episode, and never at startup
# --------------------------------------------------------------------------- #
def test_startup_downloads_nothing():
    """Registry review, 2026-11-29: up to ~354 MB was fetched at boot, before
    the user had placed a node, on machines that might never use Kokoro."""
    text = (REPO_ROOT / "prestartup_script.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported = {alias.name for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    modules = {node.module for node in ast.walk(tree)
               if isinstance(node, ast.ImportFrom) and node.module}
    assert "_otr_kokoro_voice_prefetch" not in modules | imported
    assert not hasattr(PRE, "prefetch_at_boot"), "the boot entry point is retired"


def test_the_first_kokoro_episode_fetches_before_any_line(monkeypatch, tmp_path):
    """The real call site: begin_episode asks for the missing files, then
    finds the announcer's voice on disk. The engine imports the PACKAGE
    instance of the prefetch module, so that is the one set up here."""
    from nodes import _otr_kokoro_voice_prefetch as prefetch
    from nodes._otr_audio_engines import eng_kokoro

    monkeypatch.setattr(prefetch, "_SETTLED", False)
    monkeypatch.setattr(prefetch, "_models_dir", lambda: str(tmp_path))
    monkeypatch.setattr(prefetch, "onnx_backend_wanted", lambda: False)
    monkeypatch.setattr(eng_kokoro, "_kokoro_model_dir",
                        lambda: str(tmp_path / prefetch._KOKORO_MODEL_SUBDIR))
    _pin_voice_bytes(monkeypatch, b"voice-bytes", prefetch)
    calls = []

    def _fake_download(repo_id, filename, **kwargs):
        calls.append((filename, kwargs.get("token", "not passed")))
        blob = tmp_path / os.path.basename(filename)
        blob.write_bytes(b"voice-bytes")
        return str(blob)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    eng_kokoro.KokoroEngine().begin_episode({"episode_seed": "first-run"})

    assert len(calls) == len(prefetch.admitted_kokoro_voices())
    assert all(token is False for _name, token in calls)
    assert prefetch._SETTLED is True

    def _detonate(*_a, **_k):
        raise AssertionError("a settled install must not touch the network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _detonate)
    eng_kokoro.KokoroEngine().begin_episode({"episode_seed": "second-run"})


def test_both_files_stay_ASCII_only():
    """Load-bearing here: a non-ASCII character in prestartup raised
    UnicodeEncodeError on a cp1252 console and made EVERY boot log a failure
    while the mock had actually worked -- a banner that lied."""
    for rel in ("prestartup_script.py", "nodes/_otr_kokoro_voice_prefetch.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        offenders = [c for c in text if ord(c) > 127]
        assert not offenders, f"{rel} carries non-ASCII: {offenders[:5]}"
