"""The Qwen4 writer on a Mac, run by oMLX: what differs from the SmallTide writer.

The adapter, the schema on the stream, Cancel, the idle stop and the release are the
SmallTide writer's own code and are tested there. CPU only and offline: a real child
process stands in for oMLX, and nothing here needs a Mac.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import signal
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
psutil = pytest.importorskip("psutil")

from nodes import _otr_model_catalog as catalog  # noqa: E402
from nodes import _otr_model_loader as loader  # noqa: E402
from nodes import _otr_omlx_backend as mac  # noqa: E402
from nodes import _otr_smalltide_backend as st  # noqa: E402
from nodes import _otr_smalltide_install as install  # noqa: E402
from nodes import _otr_visual_assets as va  # noqa: E402
from tests.test_smalltide_writer import FakeSmallTide, _ids, tok  # noqa: E402, F401


# --------------------------------------------------------------------------- #
# which machines, and what is on them
# --------------------------------------------------------------------------- #

@pytest.fixture
def a_mac(monkeypatch, tmp_path):
    """A 24 GB Apple Silicon Mac with oMLX and an empty LLM folder."""
    monkeypatch.setattr(mac.sys, "platform", "darwin")
    monkeypatch.setattr(mac.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(mac, "_memory_gib", lambda: 24.0)
    monkeypatch.setattr(mac, "program", lambda: Path("/opt/homebrew/bin/omlx"))
    monkeypatch.setattr(mac, "program_version", lambda path: (0, 8, 9))
    monkeypatch.setattr(mac.Path, "home", lambda: tmp_path / "user")
    root = tmp_path / "LLM"
    root.mkdir()
    monkeypatch.setattr(install, "_roots", lambda: [root])
    small = lambda files: tuple((n, 4, "0" * 64) for n, _s, _h in files)  # noqa: E731
    for name in ("SERVED_FILES", "LICENSE_FILES", "TOKENIZER_FILES"):
        monkeypatch.setattr(mac, name, small(getattr(mac, name)))
    return root


def _put(folder, files):
    for name, size, _sha in files:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"x" * size)


@pytest.mark.parametrize("change, words", [
    (lambda m: m.setattr(mac.sys, "platform", "win32"), "Apple Silicon"),
    (lambda m: m.setattr(mac.platform, "machine", lambda: "x86_64"), "Apple Silicon"),
    (lambda m: m.setattr(mac, "_memory_gib", lambda: 16.0), "24 GB of memory.*has 16"),
    (lambda m: m.setattr(mac, "program", lambda: None), "brew install omlx"),
])
def test_a_machine_that_cannot_run_it_is_told_why_and_downloads_nothing(
        a_mac, monkeypatch, change, words):
    assert mac.host_problem() is None
    change(monkeypatch)
    monkeypatch.setattr(install, "download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(install.SmallTideInstallError, match=words):
        mac.ensure_installed()


@pytest.mark.parametrize("model_is_here", [False, True])
def test_an_omlx_too_old_for_the_model_is_said_first(a_mac, monkeypatch, model_is_here):
    """Before the download, and also when there is nothing left to download."""
    monkeypatch.setattr(mac, "program_version", lambda path: (0, 8, 4))
    monkeypatch.setattr(install, "download", lambda *a, **k: pytest.fail("downloaded"))
    if model_is_here:
        _put(mac.home(), mac.SERVED_FILES + mac.LICENSE_FILES + mac.TOKENIZER_FILES)
    with pytest.raises(install.SmallTideInstallError, match="0.8.4.*0.8.5.*brew upgrade"):
        mac.ensure_installed()


def test_a_first_use_fetches_the_model_and_a_second_nothing(a_mac, monkeypatch):
    asked = []

    def download(missing, base, cancel=None):
        asked.append((len(missing), base))
        for _repo, _rev, _name, size, _sha, place in missing:
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_bytes(b"x" * size)

    monkeypatch.setattr(install, "download", download)
    monkeypatch.setattr(install, "_check_disk", lambda folder, need: None)
    assert not mac.on_disk()
    mac.ensure_installed()
    mac.ensure_installed()
    files = mac.SERVED_FILES + mac.LICENSE_FILES + mac.TOKENIZER_FILES
    assert asked == [(len(files), a_mac)] and mac.on_disk()


def test_asking_omlx_its_version_shows_it_no_key(monkeypatch):
    from nodes._otr_shared import proc
    monkeypatch.setenv("HF_TOKEN", "a-secret")
    seen = []

    def run(argv, **kwargs):
        seen.append(kwargs["env"])
        return types.SimpleNamespace(stdout="omlx 0.8.6rc1")

    monkeypatch.setattr(proc, "run", run)
    assert mac.program_version("omlx") == (0, 8, 6)
    assert "a-secret" not in seen[0].values()


@pytest.mark.parametrize("where", ["any-name", mac.WEIGHTS_REPO])
def test_a_copy_omlx_already_has_is_read_where_it_is(a_mac, tmp_path, where):
    """Its owner should not download 23 GB twice. Only the tokenizer is missing then.
    oMLX's own downloader keeps owner/model; a copy made by hand often has one name."""
    theirs = tmp_path / "user" / ".omlx" / "models" / where
    _put(theirs, mac.SERVED_FILES)
    assert mac.weights_dir() == theirs
    missing = install._missing_files(mac._groups())
    assert {item[2] for item in missing} == {n for n, _s, _h in mac.TOKENIZER_FILES}
    assert all(a_mac in item[5].parents for item in missing)


def test_every_download_is_pinned_and_none_is_python():
    files = mac.SERVED_FILES + mac.LICENSE_FILES + mac.TOKENIZER_FILES
    assert len({n for n, _s, _h in files}) == len(files)
    assert all(len(sha) == 64 and size > 0 for _n, size, sha in files)
    assert not [n for n, _s, _h in files if n.endswith(".py")]
    assert {n for n, _s, _h in mac.TOKENIZER_FILES} >= {
        "tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja"}
    assert len(mac.WEIGHTS_REVISION) == 40


# --------------------------------------------------------------------------- #
# the server
# --------------------------------------------------------------------------- #

_CHILD = textwrap.dedent('''
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _say(self, code, what):
            self.send_response(code); self.end_headers(); self.wfile.write(json.dumps(what).encode())
        def do_GET(self):
            self._say(200, {"status": "healthy", "pid": os.getpid()})
        def do_POST(self):
            open("asked", "w").write(self.path)
            if os.path.exists("../too_big"): self._say(507, {"error": "does not fit"})
            else: self._say(200, {"status": "ok"})
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
''')


class _Launched(list):
    def __init__(self):
        super().__init__()
        self.watches = []


@pytest.fixture
def child(a_mac, monkeypatch, tmp_path):
    """A real process in oMLX's place, launched through the real code."""
    from nodes._otr_shared import proc
    _put(mac.home(), mac.SERVED_FILES + mac.LICENSE_FILES + mac.TOKENIZER_FILES)
    script = tmp_path / "server.py"
    script.write_text(_CHILD, encoding="utf-8")
    real, launched = proc.popen, _Launched()

    def popen(argv, **kwargs):
        assert kwargs["start_new_session"] is True
        if argv[1] != "serve":          # what ends the server with its ComfyUI: a Mac's
            launched.watches.append(argv)
            return real(argv, **kwargs) if hasattr(select, "kqueue") else (
                types.SimpleNamespace(wait=lambda timeout=None: 0))
        process = real([sys._base_executable, str(script), argv[argv.index("--port") + 1]],
                       **kwargs)
        process.argv_given, process.env_given = argv, kwargs["env"]
        launched.append(process)
        return process

    monkeypatch.setattr(proc, "popen", popen)
    monkeypatch.setattr(st, "_make_room", lambda: None)
    monkeypatch.setattr(st, "_interrupt_check", lambda: None)
    if os.name == "nt":             # no process groups, and links need a privilege
        monkeypatch.setattr(mac._OmlxServer, "_kill", staticmethod(lambda p: p.kill()))
        monkeypatch.setattr(mac.os, "symlink", shutil.copyfile)
    yield launched
    for process in launched:
        if process.poll() is None:
            process.kill()


def test_it_is_ready_once_it_says_it_loaded_the_model(child, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "a-secret")
    server = mac._OmlxServer()
    server.start()
    base = mac._base_folder()
    assert (base / "asked").read_text() == "/v1/models/%s/load" % mac._SERVED_MODEL
    argv, env = child[0].argv_given, child[0].env_given
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and "--no-cache" in argv
    assert argv[argv.index("--base-path") + 1] == str(base) == env["OMLX_BASE_PATH"]
    assert "a-secret" not in env.values()
    server.stop("done")
    assert child[0].poll() is not None and not server.running()


def test_every_server_is_watched_and_the_watch_is_cleared_away(child):
    server = mac._OmlxServer()
    server.start()
    (watch,) = child.watches
    assert Path(watch[-3]).is_file() and watch[-3].endswith("_otr_omlx_watch.py")
    assert watch[-2:] == [str(os.getpid()), str(child[0].pid)]
    cleared, clear_away = [], server._release_job
    server._release_job = lambda: (clear_away(), cleared.append(child[0].poll()))
    server.stop("done")
    assert cleared and cleared[0] is not None       # after the server, not before


def test_a_server_that_cannot_be_watched_still_starts(child, monkeypatch, caplog):
    from nodes._otr_shared import proc
    start = proc.popen

    def popen(argv, **kwargs):
        if argv[1] != "serve":
            raise OSError("no room for another program")
        return start(argv, **kwargs)

    monkeypatch.setattr(proc, "popen", popen)
    server = mac._OmlxServer()
    server.start()
    assert server.running() and "no room for another program" in caplog.text
    server.stop("done")


@pytest.mark.skipif(not hasattr(select, "kqueue"), reason="macOS only")
def test_a_killed_comfyui_takes_its_server_along_and_a_stopped_server_the_watch(tmp_path):
    """Real programs: a stand-in ComfyUI starts a server and its watch, then is killed."""
    comfyui = tmp_path / "comfyui.py"
    comfyui.write_text(textwrap.dedent('''
        import os, subprocess, sys, time
        def start(*argv): return subprocess.Popen([sys.executable, *argv], start_new_session=True)
        server = start("-c", "import time; time.sleep(60)")
        watch = start("-I", sys.argv[1], str(os.getpid()), str(server.pid))
        print(server.pid, watch.pid, flush=True)
        time.sleep(60)
    '''), encoding="utf-8")

    def gone(pid):
        for _ in range(100):
            if not psutil.pid_exists(pid) or psutil.Process(pid).status() == "zombie":
                return True
            time.sleep(0.05)
        return False

    import subprocess
    for ends_first in ("comfyui", "server"):
        parent = subprocess.Popen(
            [sys.executable, str(comfyui), str(mac.WATCH_SCRIPT)],
            stdout=subprocess.PIPE, text=True)
        server, watch = map(int, parent.stdout.readline().split())
        time.sleep(0.5)
        assert psutil.pid_exists(server) and psutil.pid_exists(watch)
        os.kill(parent.pid if ends_first == "comfyui" else server, signal.SIGKILL)
        assert gone(server) and gone(watch)
        assert ends_first == "comfyui" or parent.poll() is None
        parent.kill()
        parent.wait()


def test_a_model_that_does_not_fit_is_said_and_nothing_stays(child):
    mac._servers_folder().mkdir(parents=True)
    (mac._servers_folder() / "too_big").touch()
    with pytest.raises(st.SmallTideError, match="could not load.*does not fit"):
        mac._OmlxServer().start()
    assert child[0].poll() is not None


def test_the_folder_it_serves_has_the_weights_the_tokenizer_and_no_code(child, tmp_path):
    _put(mac.home(), (("tokenization_qwen4.py", 4, ""),))
    served = mac.prepare_base(tmp_path / "base")
    names = {p.name for p in (served / mac._SERVED_MODEL).iterdir()}
    assert names == ({n for n, _s, _h in mac.SERVED_FILES}
                     | {n.split("/", 1)[1] for n, _s, _h in mac.TOKENIZER_FILES})
    settings = json.loads((tmp_path / "base" / "model_settings.json").read_text())
    ours = settings["models"][mac._SERVED_MODEL]
    assert ours["qwen4_ple_ssd_offload"] is True and ours["ttl_seconds"] > st.IDLE_STOP_SECONDS
    mac.prepare_base(tmp_path / "base")             # a second start replaces the links
    assert (mac.home() / "config.json").is_file()   # and never the files


@pytest.mark.parametrize("parent, same, comfy_runs, ended, cleared", [
    (1, True, False, True, True),           # its ComfyUI is gone: ended
    (999, True, True, False, False),        # another ComfyUI is using it
    (1, False, False, False, True),         # its number belongs to some other program now
    (1, False, True, False, False),         # another ComfyUI, about to start its server
])
def test_only_an_orphan_of_ours_is_ended(
        a_mac, monkeypatch, parent, same, comfy_runs, ended, cleared):
    killed = []
    process = types.SimpleNamespace(
        create_time=lambda: 100.0 if same else 500.0, ppid=lambda: parent,
        kill=lambda: killed.append(1), wait=lambda timeout: None)
    monkeypatch.setattr(psutil, "Process", lambda pid: process)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: comfy_runs)
    monkeypatch.setattr(mac._OmlxServer, "_kill", staticmethod(lambda p: p.kill()))
    theirs = mac._servers_folder() / "4141"
    theirs.mkdir(parents=True)
    (theirs / "server.json").write_text('{"pid": 4242, "started": 100.0}')
    mac.end_leftovers()
    assert bool(killed) is ended and theirs.exists() is not cleared


def test_a_leftover_that_will_not_end_stays_noted(a_mac, monkeypatch):
    def refuse():
        raise psutil.AccessDenied(4242)

    monkeypatch.setattr(psutil, "Process", lambda pid: types.SimpleNamespace(
        create_time=lambda: 100.0, ppid=lambda: 1, kill=refuse))
    monkeypatch.setattr(mac._OmlxServer, "_kill", staticmethod(lambda p: p.kill()))
    theirs = mac._servers_folder() / "4141"
    theirs.mkdir(parents=True)
    (theirs / "server.json").write_text('{"pid": 4242, "started": 100.0}')
    mac.end_leftovers()
    assert (theirs / "server.json").exists()


# --------------------------------------------------------------------------- #
# the request and the wiring
# --------------------------------------------------------------------------- #

def test_the_request_names_the_model_and_carries_the_settings(tok, monkeypatch):  # noqa: F811
    fake = FakeSmallTide([(["Hi", " there"], "stop")])
    monkeypatch.setattr(mac, "_OmlxServer", lambda: fake)
    adapter = mac.OmlxAdapter(tok)
    try:
        out = adapter.generate(_ids(tok, "abc"), temperature=0.7, top_p=0.95, top_k=20,
                               max_new_tokens=20)
    finally:
        adapter.retire("test over")
        fake.http.shutdown()
        fake.http.server_close()
    assert tok.decode(out[0]) == "abcHi there"
    body = fake.bodies[0]
    assert body["model"] == mac._SERVED_MODEL and "thinking_temperature" not in body
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.95, 20)


def test_the_id_is_one_id_everywhere():
    from nodes._otr_loader_backends import chat_template_kwargs
    from nodes._otr_model_runtime import get_backend_for_row
    from nodes._otr_shared import llm_policy, shortcodes
    row = catalog._by_repo_id()[mac.MODEL_ID]
    assert catalog.QWEN4_MAC_LLM == mac.MODEL_ID == va._OMLX_WRITER
    assert (row.provider, row.loader_backend) == (mac.PROVIDER, mac.LOADER_BACKEND)
    assert row.hf_repo_id == mac.WEIGHTS_REPO
    assert row.context_window == mac.WORKING_CONTEXT_CAP < mac.SERVER_CONTEXT
    assert type(get_backend_for_row(row)).__name__ == "OmlxBackend"
    assert llm_policy.lane_for_row(row) == llm_policy.LANE_TRANSFORMERS
    assert shortcodes.code_for("llm", mac.MODEL_ID) not in (
        "unk", shortcodes.code_for("llm", st.MODEL_ID))
    assert chat_template_kwargs(mac.MODEL_ID) == {"enable_thinking": False}
    assert catalog.sampling_baseline(mac.MODEL_ID) == catalog.sampling_baseline(st.MODEL_ID)
    assert catalog.download_bytes_for(mac.MODEL_ID) == mac.DOWNLOAD_BYTES
    assert catalog.resolve_context_cap(mac.MODEL_ID, context_pin=None).value == (
        mac.WORKING_CONTEXT_CAP)
    assert mac.MODEL_ID in catalog.dropdown_choices()
    for words in ("about 23.7 GB", "brew install omlx", "24 GB"):
        assert words in catalog.writer_fit_line(mac.MODEL_ID)


def test_the_two_widgets_it_ignores_are_sent_as_off():
    from nodes.OTR_LedgerScriptWriter import _SlotScheduler
    slots = _SlotScheduler(creative_id=mac.MODEL_ID, technical_id=mac.MODEL_ID,
                           min_p=0.05, repetition_penalty=1.03)
    ours = slots.sampling_for("technical")
    assert (ours["min_p"], ours["repetition_penalty"]) == (0.0, 1.0)


@pytest.mark.parametrize("creative, technical, planned", [
    (mac.MODEL_ID, "Qwen/Qwen3.5-4B", 1), ("Qwen/Qwen3.5-4B", mac.MODEL_ID, 1),
    (mac.MODEL_ID, mac.MODEL_ID, 1), ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B", 0),
])
def test_the_preflight_installs_it_before_anything_runs(
        monkeypatch, creative, technical, planned):
    prompt = {"63": {"class_type": "OTR_WorkflowValidator", "inputs": {}},
              "1": {"class_type": "OTR_LedgerScriptWriter",
                    "inputs": {"gate_in": ["63", 0], "replay_from": "", "llm_device": "mps",
                               "creative_writing_model": creative,
                               "technical_model": technical}}}
    management = types.ModuleType("comfy.model_management")
    management.throw_exception_if_processing_interrupted = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    asked = []
    monkeypatch.setattr(mac, "ensure_installed", lambda device="", cancel=None: asked.append(1))
    monkeypatch.setattr(install, "ensure_installed", lambda *a, **k: pytest.fail("SmallTide"))
    monkeypatch.setattr(mac, "host_problem", lambda: None)
    va.ensure_prompt_visual_assets(prompt, "63")
    assert len(asked) == planned
    if planned:                     # a machine that cannot run it: before the other slot's
        monkeypatch.setattr(mac, "host_problem", lambda: "not on this machine")
        for slot in ("creative_writing_model", "technical_model"):
            if prompt["1"]["inputs"][slot] != mac.MODEL_ID:
                prompt["1"]["inputs"][slot] = st.MODEL_ID
        with pytest.raises(RuntimeError, match="not on this machine"):
            va.ensure_prompt_visual_assets(prompt, "63")
        assert len(asked) == planned


def test_both_slots_share_one_server_and_a_release_ends_it(monkeypatch, tok):  # noqa: F811
    loader.LLM_CACHE.update({"model_id": None, "slot": None, "cache_entry": None})
    for owner, name in ((catalog, "auto_download_if_missing"), (loader, "load_llm"),
                        (loader, "_assert_policy_admits_vram"), (install, "ensure_installed")):
        monkeypatch.setattr(owner, name, lambda *a, _n=name, **k: pytest.fail(_n))
    monkeypatch.setattr(mac, "ensure_installed", lambda device="", cancel=None: None)
    monkeypatch.setattr(mac, "tokenizer_dir", lambda: "tokenizer")
    monkeypatch.setattr(mac, "weights_dir", lambda: Path("model"))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: tok)
    servers = []

    class Server:
        _stopped = False
        NAME, TAG = "oMLX", "OTR.omlx"

        def __init__(self):
            self.stops = []
            servers.append(self)

        def start(self):
            pass

        def running(self):
            return not self.stops

        def stop(self, why):
            self.stops.append(why)

    monkeypatch.setattr(mac, "_OmlxServer", Server)
    try:
        first = loader.request_slot("creative", mac.MODEL_ID)
        assert loader.request_slot("technical", mac.MODEL_ID) is first
        assert len(servers) == 1 and first["device"] == "mps"
        assert loader.unload_llm_if_local_resident() is True
        assert not servers[0].running()
        with pytest.raises(st.SmallTideError, match="released"):
            first["model"].ensure_running()
    finally:
        st.shut_down("test over")
        loader.LLM_CACHE.update({"model_id": None, "slot": None, "cache_entry": None})


def test_load_llm_refuses_it_before_any_hf_work(monkeypatch):
    from nodes import _otr_hf_env
    monkeypatch.setattr(_otr_hf_env, "ensure_hf_home", lambda: pytest.fail("HF work"))
    with pytest.raises(loader.ModelLoaderError, match="request_slot"):
        loader.load_llm(mac.MODEL_ID)
