"""S30 B1a2 tests -- auto_download_if_missing + size estimate + disk pre-check
+ GatedModelError + resolve_hf_token.

All tests pass test-seam mocks to avoid real HF API calls or real downloads.
No real network, no real GPU, no real filesystem writes outside tmp_path.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nodes import _otr_model_catalog as catalog
from nodes._otr_hf_auth import resolve_hf_token
from nodes._otr_model_inputs import (
    GatedModelError,
    InsufficientDiskSpaceError,
    UnknownModelError,
)


# ---------------------------------------------------------------------------
# resolve_hf_token
# ---------------------------------------------------------------------------


def test_resolve_hf_token_from_environ(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token-abc")
    assert resolve_hf_token() == "test-token-abc"


def test_resolve_hf_token_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # The environment is the only source this resolver reads (the Windows
    # registry lookup was removed 2026-11-27), so the answer is exactly None.
    assert resolve_hf_token() is None


def test_resolve_hf_token_is_cross_platform_safe():
    """The function must not raise on any OS even with no token."""
    # Smoke: simply calling it must not crash.
    resolve_hf_token()


# ---------------------------------------------------------------------------
# estimate_model_size_gb
# ---------------------------------------------------------------------------


def test_estimate_curated_returns_the_measured_download():
    # Curated entries skip the network call entirely. Since 2026-10-14 the
    # answer is the MEASURED download (`_MEASURED_DOWNLOAD_BYTES`, in GiB as
    # this function always returned): Qwen/Qwen3.5-4B is 9,319,828,096 bytes,
    # the 8.68 its catalog row records, unrounded.
    out = catalog.estimate_model_size_gb(catalog.QWEN_LLM)
    assert out == pytest.approx(9_319_828_096 / 1024**3)
    assert out == pytest.approx(8.68, abs=0.005)


def test_estimate_uncurated_uses_hf_api_seam():
    """Uncurated repo_id falls through to the HfApi seam."""
    fake_sibling_safetensors = MagicMock()
    fake_sibling_safetensors.rfilename = "model.safetensors"
    fake_sibling_safetensors.size = 5 * 1024**3  # 5 GB
    fake_sibling_json = MagicMock()
    fake_sibling_json.rfilename = "config.json"
    fake_sibling_json.size = 1024
    fake_info = MagicMock()
    fake_info.siblings = [fake_sibling_safetensors, fake_sibling_json]
    fake_api = MagicMock()
    fake_api.model_info.return_value = fake_info

    out = catalog.estimate_model_size_gb("uncurated/test-model", _hf_api=fake_api)
    assert out == pytest.approx(5.0, abs=0.01)
    fake_api.model_info.assert_called_once_with("uncurated/test-model", files_metadata=True)


# ---------------------------------------------------------------------------
# auto_download_if_missing -- pre-flight checks
# ---------------------------------------------------------------------------


def test_auto_download_respects_disabled_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "0")
    snap = MagicMock()
    with pytest.raises(UnknownModelError) as exc:
        catalog.auto_download_if_missing(
            catalog.QWEN_LLM,
            hub_root=tmp_path,
            _snapshot_download=snap,
        )
    assert "auto-download disabled" in str(exc.value).lower()
    snap.assert_not_called()


def _seed_fake_snapshot(tmp_path: Path, repo_id: str) -> Path:
    """Build a minimal HF cache layout under `tmp_path` for `repo_id`,
    matching the directory shape scan_local_llm_cache expects.
    """
    repo_dir_name = "models--" + repo_id.replace("/", "--")
    snap_dir = tmp_path / repo_dir_name / "snapshots" / "abc123fakehash"
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text(
        '{"max_position_embeddings": 8192}', encoding="utf-8"
    )
    # A materialized weight blob so the snapshot counts as on_disk (the
    # local-cache short-circuit requires a usable snapshot, not config-only).
    (snap_dir / "model.safetensors").write_bytes(b"\0" * 64)
    return snap_dir


def test_auto_download_returns_cached_path_without_token(tmp_path, monkeypatch):
    """B1d: a cached gated repo + missing HF_TOKEN must return the local
    path immediately. The local-cache short-circuit fires BEFORE the
    gated-token check; user shouldn't be punished for losing their token
    after the one-time download landed.
    """
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("nodes._otr_hf_auth.resolve_hf_token", lambda: None)
    snap_dir = _seed_fake_snapshot(tmp_path, catalog.QWEN_LLM)

    snap = MagicMock()
    api = MagicMock()
    out = catalog.auto_download_if_missing(
        catalog.QWEN_LLM,
        hub_root=tmp_path,
        _snapshot_download=snap,
        _hf_api=api,
    )

    snap.assert_not_called()
    api.model_info.assert_not_called()
    assert out == str(snap_dir)


def test_auto_download_skips_when_on_disk(tmp_path, monkeypatch):
    """B1d: when scan_local_llm_cache reports the repo on disk, the
    short-circuit returns its snapshot_path and skips both the gated
    check and the snapshot_download call.
    """
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    snap_dir = _seed_fake_snapshot(tmp_path, "totally/uncurated-model")

    snap = MagicMock()
    api = MagicMock()
    out = catalog.auto_download_if_missing(
        "totally/uncurated-model",
        hub_root=tmp_path,
        _snapshot_download=snap,
        _hf_api=api,
    )

    snap.assert_not_called()
    api.model_info.assert_not_called()
    assert out == str(snap_dir)


def test_estimate_model_size_gb_404_raises_unknown():
    """B1d: an HfApi.model_info failure (RepositoryNotFoundError, network,
    HfHubHTTPError, etc.) must surface as UnknownModelError carrying the
    recovery hint -- not bubble the raw HF exception type out.
    """
    class _FakeRepositoryNotFoundError(Exception):
        """Stand-in for huggingface_hub.errors.RepositoryNotFoundError
        without importing huggingface_hub at unit-test time."""

    fake_api = MagicMock()
    fake_api.model_info.side_effect = _FakeRepositoryNotFoundError(
        "404 Client Error: Repository Not Found for 'totally/nonexistent'"
    )
    with pytest.raises(UnknownModelError) as exc:
        catalog.estimate_model_size_gb(
            "totally/nonexistent", _hf_api=fake_api
        )
    msg = str(exc.value)
    assert "totally/nonexistent" in msg
    assert "could not be resolved" in msg.lower()
    assert "_FakeRepositoryNotFoundError" in msg


def test_auto_download_gated_no_token_raises_before_snapshot_download(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # The code under test asks resolve_hf_token_runtime. Since PBUG-20260829-10
    # that also reads huggingface_hub.get_token() (HF_TOKEN AND
    # HUGGING_FACE_HUB_TOKEN) and the login files, not only the environment and
    # HKCU that resolve_hf_token covers. Stubbing just resolve_hf_token left the
    # rest live: on a machine with a User-level HF_TOKEN, the pack's
    # ensure_hf_token() copies it into os.environ under both names as soon as a
    # test loads the package, so the full suite saw a token, the gate never
    # fired, and the test failed there while passing alone (2026-10-24). Stub
    # the function the code actually calls.
    monkeypatch.setattr(
        "nodes._otr_hf_auth.resolve_hf_token_runtime", lambda: None
    )
    snap = MagicMock()
    api = MagicMock()
    # No curated row is gated since 2026-11-20 (operator: "no gated models";
    # tests/test_no_gated_writers.py), so a stand-in id exercises the pre-flight
    # that still guards the download path.
    gated_repo = "example-org/gated-stand-in"
    monkeypatch.setattr(catalog, "GATED_CURATED_MODELS", frozenset({gated_repo}))
    with pytest.raises(GatedModelError) as exc:
        catalog.auto_download_if_missing(
            gated_repo,
            hub_root=tmp_path,
            _snapshot_download=snap,
            _hf_api=api,
        )
    # Pre-flight check ran BEFORE the download attempt.
    snap.assert_not_called()
    api.model_info.assert_not_called()
    msg = str(exc.value)
    assert "huggingface.co/join" in msg
    assert gated_repo in msg
    assert "license" in msg.lower()


def test_auto_download_gated_with_token_proceeds(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    snap = MagicMock(return_value=str(tmp_path / "fake-snapshot"))
    out = catalog.auto_download_if_missing(
        catalog.QWEN_LLM,
        hub_root=tmp_path,
        _snapshot_download=snap,
    )
    snap.assert_called_once()
    kwargs = snap.call_args.kwargs
    assert kwargs["repo_id"] == catalog.QWEN_LLM
    assert kwargs["token"] == "fake-token"
    assert ".safetensors" in " ".join(kwargs["allow_patterns"])
    assert kwargs["cache_dir"] == str(tmp_path)
    assert out == str(tmp_path / "fake-snapshot")


def test_an_uncurated_repo_is_downloaded_without_the_token(tmp_path, monkeypatch):
    """Registry review, 2026-11-29: the user's login goes only to a repo on
    the pack's own curated list. token=False also stops huggingface_hub from
    reading the cached login on its own."""
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setattr(
        "nodes._otr_hf_auth.resolve_hf_token_runtime", lambda: "fake-token")
    snap = MagicMock(return_value=str(tmp_path / "fake-snapshot"))
    api = MagicMock()
    api.model_info.return_value = MagicMock(
        siblings=[MagicMock(rfilename="model.safetensors", size=2 * 1024**3)])
    monkeypatch.setattr(catalog._LLM, "download_destination", lambda _rid: None)
    catalog.auto_download_if_missing(
        "some-user/uncurated-model",
        hub_root=tmp_path,
        _snapshot_download=snap,
        _hf_api=api,
    )
    snap.assert_called_once()
    assert snap.call_args.kwargs["token"] is False


def test_the_size_estimate_for_an_uncurated_repo_is_anonymous(monkeypatch):
    import huggingface_hub

    built = []

    class _RecordingApi:
        def __init__(self, *args, **kwargs):
            built.append(kwargs)

        def model_info(self, repo_id, files_metadata=True):
            raise RuntimeError("no network in tests")

    monkeypatch.setattr(huggingface_hub, "HfApi", _RecordingApi)
    with pytest.raises(UnknownModelError):
        catalog.estimate_model_size_gb("some-user/uncurated-model")
    assert built == [{"token": False}]


def test_auto_download_sends_the_weights_where_it_says_it_will(
    tmp_path, monkeypatch
):
    """The download destination must equal the announced hub_root.

    2026-08-25 regression guard. `auto_download_if_missing` resolved
    `hub_root_path` and used it for the local-cache scan, the disk-space check
    and the "Downloading ... -> {hub_root_path}" console line -- but never
    passed it to snapshot_download. So the bytes went to whatever
    `huggingface_hub` had frozen into `constants.HF_HUB_CACHE` at import time,
    while every OTR reader looked at hub_root. The model then read as MISSING
    forever and re-downloaded on every single run, with the console cheerfully
    naming the folder it was not using.

    An env var cannot fix this: HF_HUB_CACHE is frozen at import, and the
    documented real-world case (ComfyUI Desktop inheriting a stale value that
    ensure_hf_home() must REPAIR afterwards) happens strictly after that
    import. Only the explicit argument wins, which is what this pins.
    """
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("nodes._otr_hf_auth.resolve_hf_token", lambda: None)
    # Point the frozen-cache lookalike somewhere ELSE entirely, so a
    # regression that silently falls back to it is caught rather than masked
    # by tmp_path happening to be the default.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "wrong-place"))

    destination = tmp_path / "the-real-hub"
    snap = MagicMock(return_value=str(destination / "snapshot"))
    ungated = "google/gemma-4-12b-it"
    assert ungated not in catalog.GATED_CURATED_MODELS

    catalog.auto_download_if_missing(
        ungated,
        hub_root=destination,
        _snapshot_download=snap,
    )

    kwargs = snap.call_args.kwargs
    assert kwargs["cache_dir"] == str(destination), (
        "snapshot_download must be told WHERE to write. Without cache_dir the "
        "weights land in huggingface_hub's import-time cache while OTR reads "
        "hub_root, so the model is never found."
    )
    assert "wrong-place" not in kwargs["cache_dir"]


def test_auto_download_disk_space_precheck(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    # Force the free-disk check to report 1 GB free; DEFAULT_LLM
    # (Qwen/Qwen3.5-4B, 9.3 GB) needs 9.3 GB + a 5 GiB (5.4 GB) margin -> raise.
    monkeypatch.setattr(catalog, "_free_disk_bytes_for", lambda _p: 1 * 1024**3)
    snap = MagicMock()
    with pytest.raises(InsufficientDiskSpaceError) as exc:
        catalog.auto_download_if_missing(
            catalog.QWEN_LLM,
            hub_root=tmp_path,
            _snapshot_download=snap,
        )
    snap.assert_not_called()
    msg = str(exc.value)
    # Decimal GB since 2026-10-14, the unit the writer tooltip and a disk use:
    # 9,319,828,096 bytes = 9.3 GB, + the 5 GiB margin (5.4 GB) = 14.7 GB,
    # against 1 GiB free = 1.1 GB.
    assert "9.3 GB" in msg and "14.7 GB" in msg, msg
    assert "1.1 GB free" in msg, msg


def test_auto_download_uncurated_uses_hf_api_for_size(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    # Plenty of free disk so the pre-check passes.
    monkeypatch.setattr(catalog, "_free_disk_bytes_for", lambda _p: 500 * 1024**3)

    fake_sibling = MagicMock()
    fake_sibling.rfilename = "model.safetensors"
    fake_sibling.size = 3 * 1024**3
    fake_info = MagicMock()
    fake_info.siblings = [fake_sibling]
    fake_api = MagicMock()
    fake_api.model_info.return_value = fake_info

    snap = MagicMock(return_value=str(tmp_path / "snap"))
    out = catalog.auto_download_if_missing(
        "uncurated/test-model",
        hub_root=tmp_path,
        _snapshot_download=snap,
        _hf_api=fake_api,
    )
    fake_api.model_info.assert_called_once()
    snap.assert_called_once()
    assert out == str(tmp_path / "snap")


def test_auto_download_refuses_an_uncurated_repo_with_no_loadable_weights(
        tmp_path, monkeypatch):
    """A well-formed id whose repo carries no safetensors is refused BEFORE
    any transfer -- not fetched for its configs and then failed at load."""

    monkeypatch.setenv("OTR_MODEL_CATALOG_AUTO_DOWNLOAD", "1")
    monkeypatch.setattr(catalog, "_free_disk_bytes_for", lambda _p: 500 * 1024**3)
    fake_sibling = MagicMock()
    fake_sibling.rfilename = "weights.onnx"
    fake_sibling.size = 3 * 1024**3
    fake_info = MagicMock()
    fake_info.siblings = [fake_sibling]
    fake_api = MagicMock()
    fake_api.model_info.return_value = fake_info

    snap = MagicMock(return_value=str(tmp_path / "snap"))
    with pytest.raises(UnknownModelError) as exc:
        catalog.auto_download_if_missing(
            "uncurated/no-safetensors",
            hub_root=tmp_path,
            _snapshot_download=snap,
            _hf_api=fake_api,
        )
    assert "safetensors" in str(exc.value)
    snap.assert_not_called()


# ---------------------------------------------------------------------------
# allow_patterns guard
# ---------------------------------------------------------------------------


def test_allow_patterns_includes_safetensors_and_tokenizer():
    assert "*.safetensors" in catalog.ALLOW_PATTERNS
    assert any(p.startswith("tokenizer") for p in catalog.ALLOW_PATTERNS)
