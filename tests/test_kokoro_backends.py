"""The kokoro engine's two backends (2026-09-02, queue item 2).

What matters, one assertion each: `auto` picks torch iff the torch package
imports, else kokoro-onnx, else a NAMED EngineUnusable that says both pip lines;
a forced backend never falls through; the torch call shape is ONE KPipeline call
over the full line with split_pattern (that is what keeps the RTX 5080's bytes
identical -- the sha256 proof rides on it); the ONNX call kwargs are pinned; the
voice table is derived from the .pt files under a digest-named file, never a
replace-in-place; the ledger's cuda stamp is logged, not raised, under ONNX; the
cache hook is empty under torch; the prefetch's gate never raises on a
sys.modules fake; nothing in the backends can reach the network; and the five
espeak rows reach kokoro-onnx as the torch pipeline's own phonemes, while
Japanese and Mandarin go to torch or refuse by name.
"""
from __future__ import annotations

import importlib
import inspect
import logging
import os
import sys
import types

import numpy as np
import pytest

os.environ.setdefault("OTR_TEST_MODE", "1")

from nodes._otr_audio_engines import _kokoro_backends as kb  # noqa: E402
from nodes._otr_audio_engines import eng_kokoro  # noqa: E402
from nodes._otr_audio_engines.registry import (  # noqa: E402
    EngineUnusable, EngineUsabilityReason,
)
import nodes._otr_kokoro_voice_prefetch as prefetch  # noqa: E402


@pytest.fixture
def torch_kokoro_reads_no_files(monkeypatch):
    """For a test that fakes kokoro's KPipeline: the torch backend's two file
    reads -- the pinned model build and the local voice load (2026-11-27) --
    are stubbed so the fake pipeline sees the voice id it always saw. OPT-IN,
    never autouse: as autouse it also stubbed the one test here that runs the
    REAL kokoro (the byte-identity check), which then built a pipeline with no
    model -- and hid that synthesize hands Japanese and Mandarin a tensor the
    pack's own pipeline did not take (found live by the other window,
    2026-11-27). The real reads are tested in tests/test_model_pins.py."""
    monkeypatch.setattr(kb, "pinned_kokoro_model", lambda device: None)
    monkeypatch.setattr(kb, "load_local_voice", lambda voices_dir, voice: voice)


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def _fake_torch_kokoro(monkeypatch):
    monkeypatch.setitem(sys.modules, "kokoro",
                        types.SimpleNamespace(KPipeline=lambda **kw: None))


def _fake_onnx(monkeypatch):
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=object))


def _absent(monkeypatch, name):
    monkeypatch.setitem(sys.modules, name, None)   # `import name` raises ImportError


def test_auto_prefers_torch_when_both_import(monkeypatch):
    _fake_torch_kokoro(monkeypatch)
    _fake_onnx(monkeypatch)
    assert kb.select_backend_name(None) == "torch"


def test_auto_falls_to_onnx_when_torch_kokoro_is_absent(monkeypatch):
    _absent(monkeypatch, "kokoro")
    _fake_onnx(monkeypatch)
    assert kb.select_backend_name("auto") == "onnx"


def test_neither_installed_names_both_pip_lines(monkeypatch):
    _absent(monkeypatch, "kokoro")
    _absent(monkeypatch, "kokoro_onnx")
    with pytest.raises(kb.BackendUnavailable) as exc:
        kb.select_backend_name(None)
    msg = str(exc.value)
    assert "pip install kokoro " in msg and "pip install kokoro-onnx" in msg


def test_forced_backend_never_falls_through(monkeypatch):
    _fake_torch_kokoro(monkeypatch)
    _absent(monkeypatch, "kokoro_onnx")
    with pytest.raises(kb.BackendUnavailable, match="OTR_KOKORO_BACKEND=onnx"):
        kb.select_backend_name("onnx")
    _absent(monkeypatch, "kokoro")
    _fake_onnx(monkeypatch)
    with pytest.raises(kb.BackendUnavailable, match="OTR_KOKORO_BACKEND=torch"):
        kb.select_backend_name("torch")
    with pytest.raises(kb.BackendUnavailable, match="auto, torch or onnx"):
        kb.select_backend_name("cuda")


def test_selection_is_re_evaluated_per_call(monkeypatch):
    _fake_torch_kokoro(monkeypatch)
    _fake_onnx(monkeypatch)
    assert kb.select_backend_name(None) == "torch"
    _absent(monkeypatch, "kokoro")
    assert kb.select_backend_name(None) == "onnx"   # no process-level cache


def test_provider_list_parsing_rejects_empty():
    assert kb.parse_onnx_providers(None) is None    # unset: the backend picks at load
    assert kb.parse_onnx_providers("CUDAExecutionProvider, CPUExecutionProvider") == [
        "CUDAExecutionProvider", "CPUExecutionProvider"]
    with pytest.raises(kb.BackendUnavailable):
        kb.parse_onnx_providers(" , ")


# --------------------------------------------------------------------------- #
# the torch call shape (the byte-identity contract)
# --------------------------------------------------------------------------- #
def test_torch_backend_is_one_pipeline_call_over_the_full_line(torch_kokoro_reads_no_files, monkeypatch):
    calls = []

    class _Pipe:
        def __init__(self, **kw):
            calls.append(("init", kw))

        def __call__(self, text, **kw):
            calls.append(("call", text, kw))
            yield ("g", "p", np.full(10, 0.5, dtype=np.float32))
            yield ("g", "p", np.full(5, -0.25, dtype=np.float32))

    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=_Pipe))
    backend = kb.TorchKokoroBackend("cpu")
    backend.load()
    out = backend.synthesize("line one\n\nline two", "bm_george", 0.95)
    init = [c for c in calls if c[0] == "init"][0][1]
    assert init["lang_code"] == "b" and init["device"] == "cpu"
    call = [c for c in calls if c[0] == "call"]
    assert len(call) == 1, "the torch backend must NOT pre-split the line"
    assert call[0][1] == "line one\n\nline two"
    assert call[0][2] == {"voice": "bm_george", "speed": 0.95, "split_pattern": r"\n+"}
    assert out.dtype == np.float32 and out.size == 15   # concatenated, not normalized here


# --------------------------------------------------------------------------- #
# the ONNX call contract
# --------------------------------------------------------------------------- #
class _StubKokoro:
    def __init__(self, voices=("bm_george", "bf_emma"), rate=24000):
        self.calls = []
        self._voices = list(voices)
        self._rate = rate

    def get_voices(self):
        return list(self._voices)

    def create(self, text, **kw):
        self.calls.append((text, kw))
        return np.full(100, 0.5, dtype=np.float32), self._rate


def _onnx_backend_with_stub(stub):
    backend = kb.OnnxKokoroBackend("model.onnx", "voices.npz")
    backend._kokoro = stub
    backend._session = object()
    return backend


def test_onnx_create_kwargs_are_pinned_and_split_on_newlines():
    stub = _StubKokoro()
    backend = _onnx_backend_with_stub(stub)
    out = backend.synthesize("first line\n\n   \nsecond line\n", "bf_emma", 0.95)
    assert [c[0] for c in stub.calls] == ["first line", "second line"]   # empties skipped
    for _, kw in stub.calls:
        assert kw == {"voice": "bf_emma", "speed": 0.95, "lang": "en-gb", "trim": False,
                      "sentence_pause": 0.25, "clause_pause": 0.1}
    assert out.dtype == np.float32 and out.size == 200


def test_onnx_unknown_voice_and_wrong_rate_fail_by_name():
    backend = _onnx_backend_with_stub(_StubKokoro())
    with pytest.raises(kb.BackendUnavailable, match="not in the ONNX voice table"):
        backend.synthesize("hello", "vz_donor_lemmy", 0.95)
    backend = _onnx_backend_with_stub(_StubKokoro(rate=22050))
    with pytest.raises(RuntimeError, match="22050"):
        backend.synthesize("hello", "bm_george", 0.95)


_CUDA, _CPU = "CUDAExecutionProvider", "CPUExecutionProvider"


def _fake_ort_with(monkeypatch, available, *, cuda_raises=False, cuda_silently_dropped=False):
    """A fake onnxruntime. ``cuda_raises``: a CUDA session fails to build (a
    missing cuDNN DLL). ``cuda_silently_dropped``: it builds but runs without
    CUDA, which onnxruntime does when the provider cannot initialise."""
    opened = []

    class _Session:
        def __init__(self, path, sess_options=None, providers=None):
            opened.append(list(providers))
            self.threads = sess_options.intra_op_num_threads
            if _CUDA in providers and cuda_raises:
                raise RuntimeError("cudnn64_9.dll not found")
            self._active = ([p for p in providers if p != _CUDA]
                            if cuda_silently_dropped else list(providers))

        def get_providers(self):
            return list(self._active)

    class _Options:
        intra_op_num_threads = 0

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        InferenceSession=_Session, SessionOptions=_Options,
        get_available_providers=lambda: list(available)))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(
        Kokoro=types.SimpleNamespace(from_session=lambda s, v: _StubKokoro())))
    return opened


def test_onnx_picks_cuda_by_itself_when_the_build_offers_it(monkeypatch):
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    monkeypatch.setenv("ONNX_PROVIDER", _CPU)   # kokoro-onnx's own knob is ignored
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    backend.load()
    assert opened == [[_CUDA, _CPU]] and backend.providers_active == [_CUDA, _CPU]
    assert 1 <= backend._session.threads <= kb.ONNX_THREAD_CAP


def test_onnx_stays_on_cpu_without_a_cuda_build_or_a_cuda_ledger(monkeypatch):
    opened = _fake_ort_with(monkeypatch, [_CPU])
    kb.OnnxKokoroBackend("m.onnx", "v.npz").load()
    _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    cpu_ledger = kb.OnnxKokoroBackend("m.onnx", "v.npz", prefer_gpu=False)
    cpu_ledger.load()
    assert opened == [[_CPU]] and cpu_ledger.providers_active == [_CPU]


@pytest.mark.parametrize("how", ["cuda_raises", "cuda_silently_dropped"])
def test_a_cuda_that_will_not_start_falls_back_to_cpu_and_never_fails(monkeypatch, caplog, how):
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU], **{how: True})
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    with caplog.at_level(logging.WARNING, logger="OTR"):
        backend.load()
    assert opened == [[_CUDA, _CPU], [_CPU]]
    assert backend.providers_active == [_CPU] and backend.providers == [_CPU]
    assert any("voicing on CPU" in r.getMessage() for r in caplog.records)


class _GpuRunFails(_StubKokoro):
    def __init__(self, error):
        super().__init__()
        self._error = error

    def create(self, text, **kw):
        raise RuntimeError(self._error)


def _auto_gpu_backend(monkeypatch, error):
    """Loaded on an automatic CUDA pick whose FIRST Run fails with ``error``;
    a CPU session voices normally."""
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(
        Kokoro=types.SimpleNamespace(from_session=lambda s, v: (
            _GpuRunFails(error) if _CUDA in s.get_providers() else _StubKokoro()))))
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    backend.load()
    assert backend.providers_active == [_CUDA, _CPU]
    return backend, opened


def test_a_cuda_kernel_failure_mid_run_voices_the_line_on_cpu(monkeypatch, caplog):
    backend, opened = _auto_gpu_backend(monkeypatch, "CUDNN_STATUS_EXECUTION_FAILED")
    with caplog.at_level(logging.WARNING, logger="OTR"):
        out = backend.synthesize("hello", "bm_george", 1.0)
    assert out.size == 100 and opened[-1] == [_CPU]
    assert backend.providers_active == [_CPU] and backend.auto is False
    assert any("failed mid-run" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("oom", [
    "Failed to allocate memory for requested buffer of size 8388608",
    "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
    "CUDA failure 2: out of memory"])
def test_a_real_cuda_oom_mid_run_still_fails_the_line(monkeypatch, oom):
    backend, opened = _auto_gpu_backend(monkeypatch, oom)
    with pytest.raises(RuntimeError, match=oom.split()[0]):
        backend.synthesize("hello", "bm_george", 1.0)
    assert opened == [[_CUDA, _CPU]]            # no CPU rebuild hid the OOM


def test_a_text_defect_outside_the_model_run_keeps_the_gpu(monkeypatch):
    """A phonemizer that chokes on one line is that line's defect, not the
    GPU's: it raises as itself and later lines stay on CUDA."""
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    backend.load()

    def g2p(chunk):
        raise ValueError("espeak choked on this line")
    g2p.language = "es"
    backend._g2p = g2p
    with pytest.raises(ValueError, match="espeak choked"):
        backend.synthesize("hola", "bm_george", 1.0)
    assert opened == [[_CUDA, _CPU]] and backend.auto is True
    assert backend.providers_active == [_CUDA, _CPU]


def test_an_english_text_defect_inside_create_keeps_the_gpu(monkeypatch):
    """English is phonemized INSIDE kokoro-onnx's create(), which refuses a
    bad line with ValueError: still the line's defect, not the GPU's."""
    class _Refuses(_StubKokoro):
        def create(self, text, **kw):
            raise ValueError("Nothing to synthesize")
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(
        Kokoro=types.SimpleNamespace(from_session=lambda s, v: _Refuses())))
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    backend.load()
    with pytest.raises(ValueError, match="Nothing to synthesize"):
        backend.synthesize("...", "bm_george", 1.0)
    assert opened == [[_CUDA, _CPU]] and backend.auto is True


def test_an_explicit_provider_list_is_exact_and_strict(monkeypatch):
    opened = _fake_ort_with(monkeypatch, [_CUDA, _CPU])
    kb.OnnxKokoroBackend("m.onnx", "v.npz", providers=[_CPU]).load()
    assert opened == [[_CPU]]                       # named CPU: no GPU pick
    bad = kb.OnnxKokoroBackend("m.onnx", "v.npz", providers=["DmlExecutionProvider"])
    with pytest.raises(kb.BackendUnavailable, match="not available"):
        bad.load()
    _fake_ort_with(monkeypatch, [_CUDA, _CPU], cuda_raises=True)
    with pytest.raises(RuntimeError, match="cudnn"):  # named CUDA: no silent fallback
        kb.OnnxKokoroBackend("m.onnx", "v.npz", providers=[_CUDA, _CPU]).load()


# --------------------------------------------------------------------------- #
# the voice table (npz) derived from the .pt files
# --------------------------------------------------------------------------- #
def _write_voice(dirpath, name, shape=(510, 1, 256)):
    import torch

    torch.save(torch.full(shape, 0.5, dtype=torch.float32), os.path.join(dirpath, name + ".pt"))


def test_voice_table_keys_are_bare_ids_and_digest_named(tmp_path):
    voices = tmp_path / "voices"
    voices.mkdir()
    for v in ("bm_george", "bf_emma", "af_heart"):
        _write_voice(str(voices), v)
    path = kb.ensure_voices_npz(str(voices))
    assert os.path.basename(path).startswith("_onnx_voices.") and path.endswith(".npz")
    with np.load(path) as table:
        assert sorted(table.files) == ["af_heart", "bf_emma", "bm_george"]
        assert table["bm_george"].shape == (510, 1, 256) and table["bm_george"].dtype == np.float32
    assert kb.ensure_voices_npz(str(voices)) == path            # reused, not rebuilt


def test_voice_table_changes_name_when_the_set_changes_and_skips_a_corrupt_file(tmp_path):
    voices = tmp_path / "voices"
    voices.mkdir()
    _write_voice(str(voices), "bm_george")
    first = kb.ensure_voices_npz(str(voices))
    (voices / "am_adam.pt").write_bytes(b"not a tensor")
    _write_voice(str(voices), "bf_emma")
    second = kb.ensure_voices_npz(str(voices))
    assert second != first and not os.path.exists(first)       # new digest, stale one removed
    with np.load(second) as table:
        assert sorted(table.files) == ["bf_emma", "bm_george"]  # the corrupt one skipped


def test_voice_table_with_no_voices_is_a_named_error(tmp_path):
    with pytest.raises(kb.BackendUnavailable, match="no kokoro voice files"):
        kb.ensure_voices_npz(str(tmp_path))


# --------------------------------------------------------------------------- #
# the engine over the ONNX backend
# --------------------------------------------------------------------------- #
class _StubOnnxBackend:
    name = "onnx"
    instances: list = []

    def __init__(self, model_path, voices_npz, providers=None, threads=None, lang_code="b",
                 prefer_gpu=True):
        self.model_path, self.voices_npz = model_path, voices_npz
        self.lang_code = lang_code
        self.prefer_gpu = prefer_gpu
        self.providers_active = ["CPUExecutionProvider"]
        self.threads = 4
        self.closed = False
        _StubOnnxBackend.instances.append(self)

    def load(self):
        pass

    def synthesize(self, text, voice_id, speed):
        return np.full(48, 0.5, dtype=np.float32)

    def close(self):
        self.closed = True


def _onnx_engine(monkeypatch, tmp_path, *, model_exists=True):
    model = tmp_path / "onnx" / "model.onnx"
    model.parent.mkdir(parents=True)
    if model_exists:
        model.write_bytes(b"onnx")
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "bm_george.pt").write_bytes(b"pt")
    monkeypatch.setattr(eng_kokoro, "_kokoro_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(kb, "select_backend_name", lambda env=None: "onnx")
    monkeypatch.setattr(kb, "ensure_voices_npz", lambda d: str(voices / "_onnx_voices.x.npz"))
    monkeypatch.setattr(kb, "OnnxKokoroBackend", _StubOnnxBackend)
    eng = eng_kokoro.KokoroEngine()
    eng.requested_device = "cuda"
    return eng


def test_engine_onnx_path_logs_the_ledger_device_and_returns_the_contract(monkeypatch, tmp_path, caplog):
    eng = _onnx_engine(monkeypatch, tmp_path)
    with caplog.at_level(logging.INFO, logger="OTR"):
        out = eng.generate_voice("hello there", "bm_george", None, 7)
    assert tuple(out["waveform"].shape) == (1, 1, 48) and out["sample_rate"] == 24000
    assert float(out["waveform"].abs().max()) == pytest.approx(0.9)
    assert eng._backend_name == "onnx"
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "backend=onnx" in text and "voice_device='cuda'" in text
    assert "on CPU (no working CUDA" in text      # the stub ran on CPU: say why
    assert _StubOnnxBackend.instances[-1].prefer_gpu is True
    assert "lang=b" in text
    eng.unload()
    assert eng._backend is None and _StubOnnxBackend.instances[-1].closed


def test_engine_missing_onnx_model_names_the_offline_fetch(monkeypatch, tmp_path):
    eng = _onnx_engine(monkeypatch, tmp_path, model_exists=False)
    with pytest.raises(EngineUnusable) as exc:
        eng.generate_voice("hello", "bm_george", None, 7)
    assert exc.value.reason == EngineUsabilityReason.MISSING_MODEL
    assert "hf download onnx-community/Kokoro-82M-v1.0-ONNX onnx/model.onnx" in str(exc.value)
    # The command names the pinned commit, so a hand fetch gets the same bytes.
    assert "--revision 1939ad2a8e416c0acfeecc08a694d14ef25f2231" in str(exc.value)


def test_engine_with_no_backend_installed_is_a_named_error(monkeypatch, tmp_path):
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "bm_george.pt").write_bytes(b"pt")
    monkeypatch.setattr(eng_kokoro, "_kokoro_model_dir", lambda: str(tmp_path))
    _absent(monkeypatch, "kokoro")
    _absent(monkeypatch, "kokoro_onnx")
    monkeypatch.delenv("OTR_KOKORO_BACKEND", raising=False)
    eng = eng_kokoro.KokoroEngine()
    with pytest.raises(EngineUnusable) as exc:
        eng.generate_voice("hello", "bm_george", None, 7)
    assert exc.value.reason == EngineUsabilityReason.MISSING_MODEL
    assert "pip install kokoro-onnx" in str(exc.value)


def test_render_time_params_is_empty_under_torch_and_stamped_under_onnx(monkeypatch, tmp_path):
    eng = eng_kokoro.KokoroEngine()
    monkeypatch.delenv("OTR_KOKORO_BACKEND", raising=False)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: True)
    assert eng.render_time_params() == {}                       # torch: caching stays "static"
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: n == "kokoro_onnx")
    monkeypatch.setattr(eng_kokoro, "_kokoro_model_dir", lambda: str(tmp_path))
    assert eng.render_time_params() == {"backend": "onnx", "onnx_model": "missing"}
    model = tmp_path / "onnx" / "model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"onnx")
    params = eng.render_time_params()
    assert params["backend"] == "onnx" and params["onnx_model"].startswith("4:")


# --------------------------------------------------------------------------- #
# prestartup prefetch of the ONNX model
# --------------------------------------------------------------------------- #
def test_spec_probe_never_raises_on_a_sys_modules_fake(monkeypatch):
    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace())   # no __spec__
    assert prefetch._spec_exists("kokoro") is False
    assert eng_kokoro._spec_present("kokoro") is False


def test_onnx_backend_wanted_gate(monkeypatch):
    monkeypatch.setenv("OTR_KOKORO_BACKEND", "onnx")
    assert prefetch.onnx_backend_wanted() is True
    monkeypatch.setenv("OTR_KOKORO_BACKEND", "torch")
    assert prefetch.onnx_backend_wanted() is False
    monkeypatch.delenv("OTR_KOKORO_BACKEND")
    monkeypatch.setattr(prefetch, "_spec_exists", lambda n: n == "kokoro_onnx")
    assert prefetch.onnx_backend_wanted() is True
    monkeypatch.setattr(prefetch, "_spec_exists", lambda n: True)
    assert prefetch.onnx_backend_wanted() is False


def test_onnx_prefetch_receipts(monkeypatch, tmp_path):
    monkeypatch.setattr(prefetch, "_models_dir", lambda: str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("OTR_SKIP_KOKORO_PREFETCH", raising=False)
    dest = tmp_path / "TTS" / "KokoroTTS" / "onnx" / "model.onnx"

    monkeypatch.setattr(prefetch, "onnx_backend_wanted", lambda: False)
    r = prefetch.prefetch_kokoro_onnx_model()
    assert r["attempted"] == 0 and "not selected" in r["reason"]

    monkeypatch.setattr(prefetch, "onnx_backend_wanted", lambda: True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    r = prefetch.prefetch_kokoro_onnx_model()
    assert r["skipped_offline"] and r["attempted"] == 0
    monkeypatch.delenv("HF_HUB_OFFLINE")

    fetched = {}

    def _fake_download(repo_id, filename, local_dir, token=None, revision=None):
        fetched["args"] = (repo_id, filename, local_dir)
        fetched["token"] = token
        fetched["revision"] = revision
        target = os.path.join(local_dir, *filename.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(b"onnx")
        return target

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(hf_hub_download=_fake_download))
    pins = prefetch._pins
    repo, revision, files = pins.SOURCES[pins.KOKORO_ONNX]
    import hashlib
    monkeypatch.setitem(pins.SOURCES, pins.KOKORO_ONNX, (repo, revision, dict(
        files, **{"onnx/model.onnx": (4, hashlib.sha256(b"onnx").hexdigest())})))
    r = prefetch.prefetch_kokoro_onnx_model()
    assert r["fetched"] == 1 and dest.exists()
    assert fetched["revision"] == revision        # the pinned commit, never `main`
    assert fetched["args"] == (prefetch.KOKORO_ONNX_REPO_ID, "onnx/model.onnx",
                               str(tmp_path / "TTS" / "KokoroTTS"))
    # A startup fetch of a public file sends no credential: left to its
    # default the hub library attaches the user's saved login or HF_TOKEN.
    assert fetched["token"] is False
    r = prefetch.prefetch_kokoro_onnx_model()
    assert r["present"] is True and r["attempted"] == 0          # second boot: nothing to do


# --------------------------------------------------------------------------- #
# spaCy's English model ships in the pack (2026-11-27)
#
# Until 2.3.64 the pack fetched spaCy's en_core_web_sm wheel at every start,
# unpacked it beside the voices and put that folder on sys.path. The registry's
# own overview names "custom pip wheels" among the things its scan looks for,
# and four independent reviewers of the published zip ranked that boot-time
# download first. The model's files are now part of the pack: a byte-for-byte
# copy of the same pinned wheel's members, with a provenance record.
# --------------------------------------------------------------------------- #
def _provenance():
    import json

    with open(os.path.join(kb.SPACY_EN_DIR, "PROVENANCE.json"), encoding="utf-8") as fh:
        return json.load(fh)


def test_the_pack_ships_spacys_english_model_byte_for_byte():
    import hashlib

    record = _provenance()
    assert record["source"]["repo_id"] == "spacy/en_core_web_sm"
    assert record["source"]["revision"] == "8fb6f8155286360bf5486fe399e2738d1df7ded2"
    assert record["source"]["sha256"] == (
        "86cc141f63942d4b2c5fcee06630fd6f904788d2f0ab005cce45aadb8fb73889")
    assert record["modified_files"] == []
    files = record["files"]
    assert len(files) == 31
    for name, facts in files.items():
        path = os.path.join(kb.SPACY_EN_DIR, *name.split("/"))
        with open(path, "rb") as fh:
            data = fh.read()
        assert len(data) == facts["bytes"], name
        assert hashlib.sha256(data).hexdigest() == facts["sha256"], name
    # Nothing in the folder that the record does not account for.
    on_disk = set()
    for base, _dirs, names in os.walk(kb.SPACY_EN_DIR):
        if "__pycache__" in base:
            continue
        for name in names:
            rel = os.path.relpath(os.path.join(base, name), kb.SPACY_EN_DIR)
            on_disk.add(rel.replace(os.sep, "/"))
    assert on_disk == set(files) | {"PROVENANCE.json"}
    # The licence travels with it, and no wheel or packaging record does.
    assert "en_core_web_sm-3.7.1.dist-info/LICENSE" in files
    assert not [n for n in on_disk if n.endswith((".whl", "/RECORD", "/WHEEL"))]
    assert kb.shipped_spacy_english() == kb.SPACY_EN_DIR


def test_nothing_downloads_or_unpacks_a_spacy_model_any_more():
    source = inspect.getsource(prefetch)
    for gone in ("spacy", "zipfile", ".whl", "extractall", "_unpack_wheel"):
        assert gone not in source, "%r is back in the boot prefetch" % gone
    for name in ("prefetch_spacy_english_model", "_unpack_wheel", "SPACY_EN_SHA256"):
        assert not hasattr(prefetch, name)
    backend = inspect.getsource(kb)
    for banned in ("hf_hub_download", "snapshot_download", "zipfile", "extractall"):
        assert banned not in backend


def test_the_shipped_model_is_a_pipeline_spacy_can_load():
    """Loaded as DATA, from its folder, with the two components misaki enables."""
    spacy = pytest.importorskip("spacy")
    import warnings

    data = os.path.join(kb.SPACY_EN_DIR, "en_core_web_sm", "en_core_web_sm-3.7.1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nlp = spacy.load(data, enable=["tok2vec", "tagger"])
    assert nlp.meta["version"] == "3.7.1" and nlp.meta["lang"] == "en"
    tags = [(token.text, token.tag_) for token in nlp("The lead singer will lead the band.")]
    assert [text for text, _tag in tags][:3] == ["The", "lead", "singer"]
    # The tagger tells the noun from the verb, which is what misaki needs it
    # for (a heteronym is pronounced by its part of speech).
    assert tags[1][1].startswith("N") or tags[1][1] == "JJ"
    assert tags[4][1].startswith("V")


def test_the_shipped_folder_is_found_the_way_an_installed_model_is(tmp_path):
    """misaki asks spaCy "is en_core_web_sm a package?" and then loads it by
    name. In a clean interpreter with ONLY the shipped folder added, both
    answers must come from the pack's copy."""
    pytest.importorskip("spacy")
    import subprocess
    import textwrap

    script = tmp_path / "probe.py"
    script.write_text(textwrap.dedent("""
        import importlib.metadata
        import sys
        import warnings

        shipped = sys.argv[1]
        sys.path.insert(0, shipped)      # first, so an installed copy cannot answer
        warnings.simplefilter("ignore")
        import spacy
        import en_core_web_sm

        assert en_core_web_sm.__file__.startswith(shipped), en_core_web_sm.__file__
        assert importlib.metadata.distribution("en_core_web_sm").version == "3.7.1"
        assert spacy.util.is_package("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
        assert nlp.meta["version"] == "3.7.1"
        print("SHIPPED-OK", len(nlp("Hello there, world.")))
    """), encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), kb.SPACY_EN_DIR],
                          capture_output=True, text=True, timeout=300)
    assert "SHIPPED-OK 5" in done.stdout, done.stdout + done.stderr


def test_english_torch_kokoro_speaks_from_the_shipped_copy(torch_kokoro_reads_no_files, monkeypatch, tmp_path):
    import importlib.util
    import warnings

    shipped = tmp_path / "_spacy_model"
    (shipped / os.path.dirname(kb.SPACY_EN_SENTINEL)).mkdir(parents=True)
    (shipped / kb.SPACY_EN_SENTINEL).write_text("{}")
    monkeypatch.setattr(kb, "SPACY_EN_DIR", str(shipped))
    import importlib.metadata

    real = importlib.metadata.distribution

    def distribution(name):
        # Installed only through the shipped copy, and only while it is whole.
        if name == "en_core_web_sm":
            if (str(shipped) in sys.path
                    and (shipped / kb.SPACY_EN_SENTINEL).exists()):
                return object()
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)
    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    monkeypatch.setattr(sys, "path", list(sys.path))
    built = []

    class KPipeline:  # noqa: N801 -- the real class name
        def __init__(self, **kw):
            warnings.warn("[W095] Model 'en_core_web_sm' (3.7.1) was trained with "
                          "spaCy v3.7.2 and may not be 100% compatible", UserWarning)
            built.append(kw)
    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=KPipeline))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            kb.TorchKokoroBackend("cpu", lang_code="b").load()
    assert [kw["lang_code"] for kw in built] == ["b", "b"]
    assert sys.path.count(str(shipped)) == 1              # appended once, after the installed paths
    assert sys.path.index(str(shipped)) == len(sys.path) - 1
    assert not [w for w in caught if "W095" in str(w.message)]

    (shipped / kb.SPACY_EN_SENTINEL).unlink()             # a partial copy is never trusted
    with pytest.raises(kb.BackendUnavailable, match="Reinstall the pack"):
        kb.TorchKokoroBackend("cpu", lang_code="b").load()


def test_an_installed_model_is_used_as_it_is(torch_kokoro_reads_no_files, monkeypatch):
    """When en_core_web_sm is installed, sys.path is not touched at all."""
    import importlib.util

    import importlib.metadata

    real = importlib.metadata.distribution
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda name: object() if name == "en_core_web_sm"
                        else real(name))
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = list(sys.path)

    class KPipeline:  # noqa: N801 -- the real class name
        def __init__(self, **kw):
            pass
    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=KPipeline))
    kb.TorchKokoroBackend("cpu", lang_code="a").load()
    assert sys.path == before


def test_prefetch_and_engine_agree_on_the_onnx_path_and_boot_stays_light():
    assert prefetch._KOKORO_ONNX_REL_PATH == eng_kokoro._KOKORO_ONNX_REL_PATH
    assert prefetch._KOKORO_MODEL_SUBDIR == eng_kokoro._KOKORO_MODEL_SUBDIR
    assert prefetch.KOKORO_ONNX_REPO_ID == eng_kokoro.KOKORO_ONNX_REPO_ID
    source = inspect.getsource(prefetch)
    for heavy in ("import torch", "import numpy", "import kokoro", "import onnxruntime"):
        assert heavy not in source, "%s must not be imported at prestartup" % heavy


def test_backends_module_cannot_reach_the_network_and_imports_nothing_heavy_at_top():
    source = inspect.getsource(kb)
    for banned in ("hf_hub_download", "snapshot_download", "requests.", "urllib"):
        assert banned not in source
    top = [n for n in importlib.import_module(kb.__name__).__dict__
           if n in ("torch", "numpy", "onnxruntime", "kokoro", "kokoro_onnx")]
    assert top == [], "heavy modules bound at module top: %s" % top


# --- PBUG-20260918-06: the Japanese row's empty MeCab dictionary -------------
# The seven-language sweep's Japanese leg died at t=229s inside
# fugashi.Tagger() with a path that does not exist, because misaki[ja] pulls
# `unidic` (a downloader, not a dictionary). These pin the two halves that
# actually cost time: the message must name the UNINSTALL as well as the
# install, and it must never reword an error it did not diagnose.

_MECAB_ERROR = RuntimeError(
    "Failed initializing MeCab. ... param.cpp(69) [ifs] no such file or "
    r"directory: C:\...\site-packages\unidic\dicdir\mecabrc")


def test_mecab_message_names_both_halves_of_the_fix():
    out = kb._mecab_dictionary_error(_MECAB_ERROR, "j")
    assert out is not _MECAB_ERROR
    text = str(out)
    # Installing unidic-lite ALONE leaves the error unchanged, because fugashi
    # prefers `unidic` whenever it imports. A message that named only the
    # install would send the reader in a circle.
    assert "pip uninstall -y unidic" in text
    assert "pip install unidic-lite" in text
    assert "not optional" in text
    assert "Original error" in text and "mecabrc" in text


def test_a_mecab_failure_on_a_non_japanese_row_is_left_alone():
    # No other language row loads MeCab, so this signature on `z` or `b` means
    # something else entirely and must keep its own words.
    for lang_code in ("z", "b", "e", "f", ""):
        assert kb._mecab_dictionary_error(_MECAB_ERROR, lang_code) is _MECAB_ERROR


def test_other_kpipeline_failures_stay_exactly_as_loud():
    other = RuntimeError("CUDA error: device-side assert triggered")
    assert kb._mecab_dictionary_error(other, "j") is other


def test_the_japanese_row_is_the_only_one_that_loads_mecab():
    assert kb._MECAB_LANG_CODES == ("j",)


# --------------------------------------------------------------------------- #
# the espeak languages on ONNX (2026-09-28)
# --------------------------------------------------------------------------- #
# ComfyUI Desktop and the portable build run Python 3.13, where neither the
# torch package nor misaki installs, and three of the operator's randomized
# runs died at the first Spanish line after the writer had spent two minutes.
# The torch pipeline voices these five rows through misaki's EspeakG2P; the
# ONNX backend now does the same, and the proof is phoneme equality with
# misaki itself wherever misaki is installed.

#: One sentence per espeak row: a borrowed English name (the language-switch
#: flags misaki strips), brackets and angle quotes (its bracket handling), and
#: the tied sounds it folds into Kokoro's own symbols.
_ESPEAK_SAMPLES = {
    "es": "Buenas noches. Esta es la se\xf1al perdida (dice Wendy): \xab\xa1muchas gracias, Chihuahua!\xbb",
    "fr-fr": "Bonsoir. Ici le signal perdu, et Wendy r\xe9pond : \xab merci beaucoup ! \xbb",
    "it": "Buonasera. Questo \xe8 il segnale perduto (dice Wendy): grazie mille!",
    "pt-br": "Boa noite. Este \xe9 o sinal perdido, e Wendy diz: muito obrigado!",
    "hi": "\u0936\u0941\u092d \u0938\u0902\u0927\u094d\u092f\u093e\u0964 \u092f\u0939 \u0916\u094b\u092f\u093e \u0939\u0941\u0906 \u0938\u0902\u0915\u0947\u0924 \u0939\u0948, \u0914\u0930 \u0935\u0947\u0902\u0921\u0940 \u0915\u0939\u0924\u0940 \u0939\u0948: \u092c\u0939\u0941\u0924 \u0927\u0928\u094d\u092f\u0935\u093e\u0926!",
}


def _kokoro_lang_codes():
    """``kokoro.pipeline.LANG_CODES``, read from the installed source. Importing
    the module would leave ``kokoro`` (and torch) in sys.modules, and the node
    tests that pin "importing the node loads no engine library" would then fail
    whenever they run after this file."""
    import ast
    import importlib.util
    try:
        spec = importlib.util.find_spec("kokoro")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("the torch kokoro package is not installed")
    path = os.path.join(list(spec.submodule_search_locations)[0], "pipeline.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(target, "id", "") == "LANG_CODES" for target in node.targets):
            return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    pytest.fail("LANG_CODES not found in %s" % path)


def test_the_espeak_set_is_the_torch_pipelines_own():
    own_g2p = ("a", "b", "j", "z")        # misaki's English, Japanese, Chinese
    assert kb.ESPEAK_LANGUAGES == {
        code: lang for code, lang in _kokoro_lang_codes().items() if code not in own_g2p}
    assert sorted(_ESPEAK_SAMPLES) == sorted(kb.ESPEAK_LANGUAGES.values())


def test_every_non_english_row_is_espeak_a_pack_copy_or_needs_torch():
    from nodes import _otr_episode_languages as langs
    rows, _by_label, _by_iso = langs.load_registry()
    codes = {row.engines["kokoro"]["lang_code"] for row in rows if row.iso != "en"}
    assert codes - set(kb.ESPEAK_LANGUAGES) - set(kb.OWN_G2P) == set()


@pytest.mark.parametrize("language", sorted(_ESPEAK_SAMPLES))
def test_the_onnx_phonemes_are_the_torch_pipelines_phonemes(language):
    misaki_espeak = pytest.importorskip("misaki.espeak")
    text = _ESPEAK_SAMPLES[language]
    ours = kb.EspeakPhonemizer(language)(text)
    theirs, _ = misaki_espeak.EspeakG2P(language=language)(text)
    assert ours and ours == theirs


class _StubG2P:
    language = "es"

    def __call__(self, text):
        return "" if text == "..." else "PH<%s>" % text


def test_an_espeak_row_goes_to_kokoro_onnx_as_phonemes():
    stub = _StubKokoro(voices=("ef_dora",))
    backend = _onnx_backend_with_stub(stub)
    backend._g2p = _StubG2P()
    out = backend.synthesize("hola\n...\nadios", "ef_dora", 0.95)
    assert [c[0] for c in stub.calls] == ["PH<hola>", "PH<adios>"]   # no phonemes: skipped
    for _, kw in stub.calls:
        assert kw == {"voice": "ef_dora", "speed": 0.95, "is_phonemes": True, "lang": "es",
                      "trim": False, "sentence_pause": 0.25, "clause_pause": 0.1}
    assert out.size == 200


def _fake_onnx_runtime(monkeypatch):
    class _Session:
        def __init__(self, path, sess_options=None, providers=None):
            self.providers = providers

        def get_providers(self):
            return list(self.providers)

    class _Options:
        intra_op_num_threads = 0

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        InferenceSession=_Session, SessionOptions=_Options,
        get_available_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(
        Kokoro=types.SimpleNamespace(from_session=lambda s, v: _StubKokoro())))


def test_load_builds_the_row_phonemizer_and_refuses_what_onnx_cannot_speak(monkeypatch):
    _fake_onnx_runtime(monkeypatch)
    built = []
    monkeypatch.setattr(kb, "EspeakPhonemizer",
                        lambda language: built.append(language) or _StubG2P())
    spanish = kb.OnnxKokoroBackend("m.onnx", "v.npz", lang_code="e")
    spanish.load()
    assert built == ["es"] and spanish._g2p is not None
    english = kb.OnnxKokoroBackend("m.onnx", "v.npz")
    english.load()
    assert english._g2p is None and built == ["es"]
    monkeypatch.setitem(kb.OWN_G2P, "z", lambda: _StubG2P())
    mandarin = kb.OnnxKokoroBackend("m.onnx", "v.npz", lang_code="z")
    mandarin.load()
    assert isinstance(mandarin._g2p, _StubG2P)
    monkeypatch.setitem(kb.OWN_G2P, "j", lambda: _StubG2P())
    japanese = kb.OnnxKokoroBackend("m.onnx", "v.npz", lang_code="j")
    japanese.load()
    assert isinstance(japanese._g2p, _StubG2P)
    _absent(monkeypatch, "onnxruntime")          # refused before any import
    with pytest.raises(kb.BackendUnavailable, match="no phonemizer for lang_code 'k'"):
        kb.OnnxKokoroBackend("m.onnx", "v.npz", lang_code="k").load()


def test_the_engine_speaks_an_espeak_row_on_onnx(monkeypatch, tmp_path):
    eng = _onnx_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: False)   # no torch kokoro
    eng._lang_code = "e"
    eng.load()
    assert eng._backend_name == "onnx"
    assert _StubOnnxBackend.instances[-1].lang_code == "e"


def test_a_row_onnx_has_no_phonemizer_for_names_the_python_it_needs(monkeypatch, tmp_path):
    # Every shipped row speaks on ONNX now; a future row without a phonemizer
    # there still refuses by name, pointing at the torch build.
    eng = _onnx_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: False)
    eng._lang_code = "k"
    with pytest.raises(EngineUnusable) as exc:
        eng.load()
    assert exc.value.reason == EngineUsabilityReason.MISSING_MODEL
    assert "'k'" in str(exc.value) and "Python 3.12" in str(exc.value)


def test_a_cjk_row_moves_to_torch_when_its_libraries_are_not_in(monkeypatch, tmp_path):
    # Forced onnx on a box with the torch build but without the Japanese
    # libraries the pack's copy needs: torch voices the row, as it always did.
    eng = _onnx_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: True)
    monkeypatch.setattr(kb, "own_g2p_missing", lambda code: ["fugashi"])
    loaded = []

    class _Torch:
        def __init__(self, device, lang_code="b", voices_dir=None):
            loaded.append(lang_code)

        def load(self):
            pass

    monkeypatch.setattr(kb, "TorchKokoroBackend", _Torch)
    eng._lang_code = "j"
    eng.load()
    assert eng._backend_name == "torch" and loaded == ["j"]


#: misaki 0.9.4's EspeakG2P on _ESPEAK_SAMPLES (espeak-ng 1.52 through
#: espeakng_loader 0.2.4), recorded 2026-09-28. The parity test above needs
#: misaki, which does not install on Python 3.13 -- the very boxes this path is
#: for -- so these hold the same line there.
_ESPEAK_GOLDEN = {
    'es': 'bw\u02c8enas n\u02c8o\u02a7es. \u02c8esta \u02c8es la se\u0272\u02c8al pe\u027e\xf0\u02c8i\xf0a (d\u02c8i\u03b8e w\u02c8\u025bndi): \u201c\xa1m\u02c8u\u02a7as \u0263\u027e\u02c8a\u03b8jas, \u02a7iw\u02c8awa!\u201d',
    'fr-fr': 'b\u0254\u0303sw\u02c8a\u0281. is\u02c8i l\u0259 sinj\u02c8al p\u025b\u0281d\u02c8y, e w\u02c8\u025bndi \u0281ep\u02c8\u0254\u0303 : \u201c m\u025b\u0281s\u02c8i bok\u02c8u ! \u201d',
    'hi': '\u0283\u02c8\u028ab\u02b0 s\u02c8\u028cnd\u02b0ja\u02d0 j\u02cc\u0259h k\u02b0\u02c8o\u02d0ja\u02d0 h\u02c8\u028aa\u02d0 s\u0259\u014bk\u02c8e\u02d0t h\u025b\u02d0, \u0254\u02d0\u027e \u028b\u02c8e\u0303\u02d0\u0256i k\u02c8\u028ch\u0259t\u02cci h\u025b\u02d0: b\u02c8\u028ch\u028at d\u02b0\u02cc\u0259nj\u0259\u028b\u02c8a\u02d0d!',
    'it': 'bw\u02cc\u0254nas\u02c8era. kw\u02c8esto \u02cc\u025b il se\u0272\u02c8ale perd\u02c8uto (d\u02c8i\u02a7e w\u02c8\u025bnd\u026a): \u0261r\u02c8a\u02a6je m\u02c8ille!',
    'pt-br': 'b\u02c8o\xe6 n\u02c8o\u026a\u02a7y. \u02cces\u02a7y \u025b \u028a sin\u02c8W p\u02cce\u027e\u0259\u02a4\u02c8id\u028a, i w\u02c8A\u014bdi \u02a4\u02c8is: mw\u02c8i\u014btw \u02ccobri\u0261\u02c8ad\u028a!',
}


@pytest.mark.parametrize("language", sorted(_ESPEAK_SAMPLES))
def test_the_onnx_phonemes_match_misakis_recorded_output(language):
    pytest.importorskip("phonemizer")
    loader = pytest.importorskip("espeakng_loader")
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    EspeakWrapper.set_library(loader.get_library_path())
    EspeakWrapper.set_data_path(loader.get_data_path())
    ours = kb.EspeakPhonemizer(language)(_ESPEAK_SAMPLES[language])
    assert ours == _ESPEAK_GOLDEN[language]


class _EchoG2P:
    language = "es"

    def __call__(self, text):
        return text


def test_a_chunk_the_model_has_no_symbol_for_is_skipped_not_fatal():
    # kokoro-onnx refuses a batch with no vocabulary symbol in it; the torch
    # pipeline speaks a quarter second of nothing. A lone inverted question
    # mark must not take the whole line with it.
    stub = _StubKokoro(voices=("ef_dora",))
    stub.tokenizer = types.SimpleNamespace(
        known=lambda ps: "".join(c for c in ps if c not in "\xbf\xa1[]{}"))
    backend = _onnx_backend_with_stub(stub)
    backend._g2p = _EchoG2P()
    backend.synthesize("hola\n\xbf\nadios", "ef_dora", 0.95)
    assert [c[0] for c in stub.calls] == ["hola", "adios"]


def test_an_espeak_row_without_its_phonemizer_never_reads_as_english():
    backend = _onnx_backend_with_stub(_StubKokoro(voices=("ef_dora",)))
    backend.lang_code = "e"
    with pytest.raises(RuntimeError, match="will not read the line as English"):
        backend.synthesize("hola", "ef_dora", 0.95)


def test_a_phonemizer_that_fails_to_build_leaves_the_backend_unloaded(monkeypatch):
    _fake_onnx_runtime(monkeypatch)

    def _broken(language):
        raise RuntimeError("espeak-ng missing")

    monkeypatch.setattr(kb, "EspeakPhonemizer", _broken)
    backend = kb.OnnxKokoroBackend("m.onnx", "v.npz", lang_code="e")
    with pytest.raises(RuntimeError, match="espeak-ng missing"):
        backend.load()
    assert backend._kokoro is None and backend._g2p is None   # a retry loads again


def test_a_forced_onnx_backend_keeps_the_espeak_rows_on_onnx(monkeypatch, tmp_path):
    # OTR_KOKORO_BACKEND=onnx on a box with the torch build: the five espeak
    # rows now stay on ONNX (they went to torch while ONNX was English-only);
    # Japanese and Mandarin still go to torch.
    eng = _onnx_engine(monkeypatch, tmp_path)          # selection forced to onnx
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: True)
    eng._lang_code = "f"
    eng.load()
    assert eng._backend_name == "onnx"
    assert _StubOnnxBackend.instances[-1].lang_code == "f"



# --------------------------------------------------------------------------- #
# Mandarin on ONNX through the pack's copy of misaki (2026-09-28)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("code", ["z", "j"])
def test_mandarin_and_japanese_on_onnx_need_only_their_libraries(monkeypatch, tmp_path, code):
    eng = _onnx_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: False)   # no torch kokoro
    monkeypatch.setattr(kb, "own_g2p_missing", lambda c: [])
    eng._lang_code = code
    eng.load()
    assert eng._backend_name == "onnx"
    assert _StubOnnxBackend.instances[-1].lang_code == code


@pytest.mark.parametrize("code,missing,pip", [
    ("z", ["jieba", "cn2an"], "pip install jieba pypinyin cn2an ordered-set"),
    ("j", ["fugashi", "unidic_lite"], "pip install fugashi jaconv unidic-lite"),
])
def test_without_their_libraries_they_name_the_pip_line(monkeypatch, tmp_path, code, missing, pip):
    eng = _onnx_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(eng_kokoro, "_spec_present", lambda n: False)
    monkeypatch.setattr(kb, "own_g2p_missing", lambda c: list(missing))
    eng._lang_code = code
    with pytest.raises(EngineUnusable) as exc:
        eng.load()
    assert exc.value.reason == EngineUsabilityReason.MISSING_MODEL
    assert ", ".join(missing) in str(exc.value) and pip in str(exc.value)


def test_the_mandarin_libraries_are_probed_without_importing_them(monkeypatch):
    import importlib.util as util
    seen = []
    monkeypatch.setattr(util, "find_spec",
                        lambda name: seen.append(name) or (None if name == "cn2an" else object()))
    assert kb.own_g2p_missing("z") == ["cn2an"]
    assert seen == list(kb.OWN_G2P_MODULES["z"])
    assert kb.own_g2p_missing("b") == [] and kb.own_g2p_missing("e") == []


# --- Sonnet QA of 503b2661 ----------------------------------------------------
def test_a_line_with_nothing_speakable_is_a_quarter_second_of_silence():
    """A line of only symbols the model has none of (an emoji, a lone percent
    sign) got 0.25 s of silence from the torch pipeline and killed the episode
    on ONNX with "produced no audio". Now it is the same short silence."""
    stub = _StubKokoro(voices=("zf_xiaobei",))
    stub.tokenizer = types.SimpleNamespace(known=lambda ps: "")
    backend = _onnx_backend_with_stub(stub)
    backend._g2p = _EchoG2P()
    out = backend.synthesize("%\n~", "zf_xiaobei", 0.95)
    assert stub.calls == []
    assert out.dtype == np.float32 and out.size == int(kb.SAMPLE_RATE * kb.UNSPEAKABLE_LINE_S)
    assert float(np.abs(out).max()) == 0.0
    with pytest.raises(RuntimeError, match="produced no audio"):
        backend.synthesize("  \n ", "zf_xiaobei", 0.95)       # truly empty is still loud


def test_jieba_caches_in_otrs_scratch_tier_not_system_temp(monkeypatch, tmp_path):
    jieba = pytest.importorskip("jieba")
    pytest.importorskip("pypinyin")
    pytest.importorskip("cn2an")
    pytest.importorskip("ordered_set")
    monkeypatch.setattr(kb, "_otr_scratch_dir", lambda: str(tmp_path))
    monkeypatch.setattr(jieba.dt, "tmp_dir", None)
    kb.MandarinPhonemizer()
    assert jieba.dt.tmp_dir == str(tmp_path)


class _SilentG2P:
    language = "ja"

    def __call__(self, text):
        return ""


def test_a_line_that_phonemizes_to_nothing_is_silence_too():
    """A line of only "...", a musical note or a star phonemizes to nothing in
    misaki; it killed the episode on ONNX (Sonnet QA of d786238d)."""
    stub = _StubKokoro(voices=("jf_alpha",))
    backend = _onnx_backend_with_stub(stub)
    backend._g2p = _SilentG2P()
    out = backend.synthesize("・・・", "jf_alpha", 0.95)
    assert stub.calls == [] and out.size == int(kb.SAMPLE_RATE * kb.UNSPEAKABLE_LINE_S)


def test_the_torch_pipeline_gives_a_line_with_nothing_to_say_silence(torch_kokoro_reads_no_files, monkeypatch):
    """KPipeline skips a line whose phonemes come back empty and yields nothing;
    the torch backend raised "produced no audio" and killed the episode. It is
    the same quarter second of silence as on ONNX; a blank line is still loud."""

    class _SkipsEverything:
        def __init__(self, **kw):
            pass

        def __call__(self, text, **kw):
            return iter(())

    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=_SkipsEverything))
    backend = kb.TorchKokoroBackend("cpu", lang_code="j")
    backend.load()
    out = backend.synthesize("・・・", "jf_alpha", 0.95)
    assert out.dtype == np.float32 and out.size == int(kb.SAMPLE_RATE * kb.UNSPEAKABLE_LINE_S)
    assert float(np.abs(out).max()) == 0.0
    with pytest.raises(RuntimeError, match="produced no audio"):
        backend.synthesize(" \n ", "jf_alpha", 0.95)


def test_the_torch_pipeline_reads_a_japanese_phone_number_digit_by_digit(torch_kokoro_reads_no_files, monkeypatch):
    """misaki's own Japanese reader raises past nine digits on the torch
    pipeline too; the torch backend hands it the same spelled-out digits the
    ONNX phonemizer reads, and only for Japanese."""
    seen = []

    class _Pipe:
        def __init__(self, **kw):
            pass

        def __call__(self, text, **kw):
            seen.append(text)
            yield ("g", "p", np.full(4, 0.5, dtype=np.float32))

    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=_Pipe))
    japanese = kb.TorchKokoroBackend("cpu", lang_code="j")
    japanese.load()
    japanese.synthesize("電話は0120123456です。価格は123456789円", "jf_alpha", 1.0)
    assert seen[-1] == ("電話は0 1 2 0 1 2 3 4 5 6です。"
                        "価格は123456789円")
    english = kb.TorchKokoroBackend("cpu", lang_code="b")
    english.load()
    english.synthesize("Call 0120123456 now.", "bm_george", 1.0)
    assert seen[-1] == "Call 0120123456 now."


# --- Sonnet QA of fd2078f4 ------------------------------------------------------
def test_long_numbers_are_counted_after_nfkc_and_foreign_digits_become_ascii():
    """misaki counts digits after its own NFKC, so a circled or superscript
    digit extends a run; and it has no entry for a digit NFKC leaves foreign.
    Runs of nine or fewer, and everything that is not a digit, stay as written."""
    spell = kb.japanese_long_numbers_spelled
    assert spell("0120123456") == "0 1 2 0 1 2 3 4 5 6"
    assert spell("\u4fa1\u683c\u306f123456789\u5186") == "\u4fa1\u683c\u306f123456789\u5186"
    circled = "".join(chr(0x2460 + i) for i in range(10))            # one to ten, circled
    assert spell(circled) == " ".join(circled)
    assert spell("123456789\u2460") == "1 2 3 4 5 6 7 8 9 \u2460"
    wide = "".join(chr(0xFF10 + i) for i in range(10))                # full-width 0-9
    assert spell(wide) == " ".join(wide)
    assert spell("\u0663") == "3"                                      # Arabic-Indic three
    assert spell("\uff5e5\u5e74") == "\uff5e5\u5e74"                    # misaki's own rules see it as written


def _torch_backend_that_voices_nothing(monkeypatch, lang_code="j"):
    class _SkipsEverything:
        def __init__(self, **kw):
            pass

        def __call__(self, text, **kw):
            return iter(())

    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=_SkipsEverything))
    backend = kb.TorchKokoroBackend("cpu", lang_code=lang_code)
    backend.load()
    return backend


def test_letters_that_make_no_sound_are_loud_not_a_silent_clip(torch_kokoro_reads_no_files, monkeypatch):
    """A Cyrillic or accented word on the Japanese lane phonemizes to nothing.
    Silence would lose the words without a trace (the no-fallback rule), so
    both backends refuse the line and say why, as they did before fd2078f4."""
    torch_backend = _torch_backend_that_voices_nothing(monkeypatch)
    with pytest.raises(RuntimeError, match="found no sound in") as exc:
        torch_backend.synthesize("\u041f\u0440\u0438\u0432\u0435\u0442", "jf_alpha", 1.0)
    assert "kokoro pipeline produced no audio" in str(exc.value)
    stub = _StubKokoro(voices=("jf_alpha",))
    onnx_backend = _onnx_backend_with_stub(stub)
    onnx_backend._g2p = _SilentG2P()
    with pytest.raises(RuntimeError, match="kokoro-onnx produced no audio: .*found no sound"):
        onnx_backend.synthesize("caf\u00e9", "jf_alpha", 1.0)
    assert stub.calls == []


def test_a_pause_line_is_a_logged_pause_on_both_backends(torch_kokoro_reads_no_files, monkeypatch, caplog):
    torch_backend = _torch_backend_that_voices_nothing(monkeypatch)
    stub = _StubKokoro(voices=("jf_alpha",))
    onnx_backend = _onnx_backend_with_stub(stub)
    onnx_backend._g2p = _SilentG2P()
    with caplog.at_level(logging.INFO, logger="OTR"):
        for backend in (torch_backend, onnx_backend):
            out = backend.synthesize("\u30fb\u30fb\u30fb", "jf_alpha", 1.0)
            assert out.size == int(kb.SAMPLE_RATE * kb.UNSPEAKABLE_LINE_S)
    pauses = [r for r in caplog.records if "voiced as a 0.25 s pause" in r.getMessage()]
    # Expected content, so INFO, not WARNING (Fable gate, 2026-09-29).
    assert len(pauses) == 2 and all(r.levelno == logging.INFO for r in pauses)


def test_dingbat_and_ethiopic_digits_become_ascii_digits():
    """Sonnet QA of 9d2bad41: digits ``unicodedata.decimal`` does not cover
    (a dingbat negative circled one, an Ethiopic one) still reached misaki,
    which raises on them. ``unicodedata.digit`` covers them."""
    spell = kb.japanese_long_numbers_spelled
    assert spell("\u2776") == "1"                 # dingbat negative circled one
    assert spell("\u1369") == "1"                 # Ethiopic digit one
    assert spell("\u624b\u9806\u2776\u3092") == "\u624b\u9806" + "1" + "\u3092"


def test_unknown_phonemes_are_logged_when_voiced_as_a_pause(caplog):
    stub = _StubKokoro(voices=("zf_xiaobei",))
    stub.tokenizer = types.SimpleNamespace(known=lambda ps: "")
    backend = _onnx_backend_with_stub(stub)
    backend._g2p = _EchoG2P()
    with caplog.at_level(logging.WARNING, logger="OTR"):
        backend.synthesize("OK", "zf_xiaobei", 1.0)
    assert any("no phoneme the model knows" in r.getMessage() for r in caplog.records)


def test_a_failure_reason_keeps_the_line_that_names_the_cause():
    mecab = RuntimeError(
        "\nFailed initializing MeCab. Please see the README for possible solutions:\n\n"
        "    https://github.com/polm/fugashi\n\n---- ERROR DETAILS ----\n"
        "param.cpp(69) [ifs] no such file or directory: /dic/mecabrc\n"
        "-------------------------\n")
    reason = kb._failure_reason(mecab)
    assert reason.startswith("RuntimeError: Failed initializing MeCab.")
    assert reason.endswith("no such file or directory: /dic/mecabrc")

    class _Unprintable(Exception):
        def __str__(self):
            raise ValueError("no")

    assert kb._failure_reason(_Unprintable()) == "_Unprintable"
    assert kb._failure_reason(OSError()) == "OSError"


# --------------------------------------------------------------------------- #
# the torch backend reads Japanese and Mandarin with the pack's copy (2026-10-21)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text", [
    "", "short.", "no sentence end at all " * 30,
    "One. Two! Three? " * 40, "a" * 1000, "Mixed. " + "x" * 450 + ". End.",
])
def test_the_chunking_is_kpipelines_own(text):
    pipeline = pytest.importorskip("kokoro.pipeline")
    source = inspect.getsource(pipeline.KPipeline.__call__)
    assert "chunk_size = %d" % kb.KPIPELINE_CHUNK_CHARS in source
    assert "> %d" % kb.KPIPELINE_MAX_PHONEMES in source
    # Run kokoro's own chunking loop, lifted from its source, on the same text.
    import re as _re
    graphemes, chunk_size = text, kb.KPIPELINE_CHUNK_CHARS
    chunks, sentences, current_chunk = [], _re.split(r"([.!?]+)", graphemes), ""
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        if i + 1 < len(sentences):
            sentence += sentences[i + 1]
        if len(current_chunk) + len(sentence) <= chunk_size:
            current_chunk += sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    if not chunks:
        chunks = [graphemes[i:i + chunk_size] for i in range(0, len(graphemes), chunk_size)]
    assert kb.kpipeline_chunks(text) == chunks


def test_the_torch_backend_takes_the_pack_copy_for_japanese(monkeypatch, tmp_path):
    made = []

    class _Own:
        def __init__(self, lang_code, device, voices_dir):
            made.append((lang_code, device, voices_dir))

    monkeypatch.setattr(kb, "OwnG2PPipeline", _Own)
    monkeypatch.setattr(kb, "own_g2p_ready", lambda code: True)
    monkeypatch.setattr(kb, "kokoro_has_pipeline_api", lambda: True)
    backend = kb.TorchKokoroBackend("cpu", lang_code="j", voices_dir=str(tmp_path))
    backend.load()
    assert made == [("j", "cpu", str(tmp_path))]


@pytest.mark.parametrize("ready, api, voices", [
    (False, True, True), (True, False, True), (True, True, False)])
def test_the_torch_backend_keeps_kpipeline_when_the_copy_cannot_serve(
        torch_kokoro_reads_no_files, monkeypatch, tmp_path, ready, api, voices):
    built = []
    fake = types.ModuleType("kokoro")

    class _KPipeline:
        def __init__(self, **kwargs):
            built.append(kwargs["lang_code"])

    fake.KPipeline = _KPipeline
    monkeypatch.setitem(sys.modules, "kokoro", fake)
    monkeypatch.setattr(kb, "own_g2p_ready", lambda code: ready)
    monkeypatch.setattr(kb, "kokoro_has_pipeline_api", lambda: api)
    backend = kb.TorchKokoroBackend("cpu", lang_code="z",
                                    voices_dir=str(tmp_path) if voices else None)
    backend.load()
    assert built == ["z"]


def test_the_engine_hands_the_torch_backend_its_voices_folder():
    source = inspect.getsource(eng_kokoro.KokoroEngine.load)
    assert "voices_dir=_kokoro_voices_dir()" in source


@pytest.mark.parametrize("lang, voice, line", [
    ("j", "jf_alpha", "海の水は塩辛い。\n第二の行です。"),
    ("z", "zf_xiaobei", "一路顺风。\n第二行。"),
])
def test_the_pack_copy_path_is_byte_identical_to_kpipeline(lang, voice, line):
    """Measured on the 5080 2026-10-21; runs wherever the torch kokoro, misaki's
    own phonemizers and the cached model and voice are all present."""
    torch = pytest.importorskip("torch")
    kokoro = pytest.importorskip("kokoro")
    if not kb.kokoro_has_pipeline_api() or not kb.own_g2p_ready(lang):
        pytest.skip("needs kokoro 0.9 and the pack copy's libraries")
    voices_dir = eng_kokoro._kokoro_voices_dir()
    if not os.path.exists(os.path.join(voices_dir, "%s.pt" % voice)):
        pytest.skip("voice file not on this box")
    try:
        ours = kb.OwnG2PPipeline(lang, "cpu", voices_dir)
        theirs = kokoro.KPipeline(lang_code=lang, repo_id=kb.KOKORO_REPO_ID,
                                  model=ours.model, device="cpu")
    except Exception as exc:  # noqa: BLE001 -- no cached model or misaki extra here
        pytest.skip("kokoro model or misaki[%s] unavailable: %s" % (lang, exc))
    torch.manual_seed(0)
    a = [r.output.audio.numpy() for r in theirs(line, voice=voice, speed=1.0)]
    torch.manual_seed(0)
    b = [audio.numpy() for _, _, audio in ours(line, voice=voice, speed=1.0)]
    assert len(a) == len(b) == 2
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
