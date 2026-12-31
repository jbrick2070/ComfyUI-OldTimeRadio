"""The Qwen4-35B-A3B writer on a Mac: oMLX, a separate program, writing the script.

WHAT IT IS. The same 35-billion-parameter mixture of experts the 16 GB NVIDIA writer
uses (``_otr_smalltide_backend``), in a build for Apple Silicon Macs with 24 GB of
memory. oMLX (github.com/jundot/omlx, Apache 2.0) runs it on the Mac's own GPU and
reads the model's n-gram tables from the disk instead of keeping them in memory.
Measured on a 24 GB M6 Mac mini on 2026-12-30: 15 GB of memory, 40 to 45 tokens a
second, prompts of up to 21,762 tokens.

HOW IT FITS. It is the SmallTide writer with another program behind it. The request,
the schema enforcement, Cancel, the idle stop and the release are that module's; this
one says what oMLX needs on disk, how it is started and how it says it is ready.

THE PROGRAM IS THE USER'S. This pack downloads the model and never oMLX: installing it
is one Homebrew command, said in the message a Mac without it gets. What runs is OTR's
own copy of it, on its own port, with its own settings folder, so an oMLX the user
already runs is never asked, changed or stopped.

NOTHING FROM THE MODEL'S REPOSITORY IS RUN. It holds Python for its tokenizer, which is
neither downloaded nor allowed: the server is given a folder with the weights and the
standard tokenizer files from RadixArk's repository, the ones SmallTide's writer reads.

IMPORT-LIGHT ON PURPOSE: stdlib only at module scope. The dropdown asks it questions.
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import platform
import re
import shutil
import signal
import sys
import threading
from pathlib import Path

try:
    from . import _otr_smalltide_backend as shared
    from . import _otr_smalltide_install as install
except ImportError:  # pragma: no cover -- flat (sys.path) import
    import _otr_smalltide_backend as shared  # type: ignore
    import _otr_smalltide_install as install  # type: ignore

log = logging.getLogger(__name__)

#: The dropdown id, and the catalog row's ``provider`` and ``loader_backend``.
MODEL_ID = "omlx:qwen4-35b-a3b-mlx-24gb"
PROVIDER = "omlx"
LOADER_BACKEND = "omlx_http"

#: Ends the server with its ComfyUI. A program of its own, so it is not in ``nodes/``.
WATCH_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "_otr_omlx_watch.py"

#: The name the server gives the model: its folder's name.
_SERVED_MODEL = "qwen4-35b-a3b"

#: What one prompt and its output may fill, and the part of it OTR uses. The longest
#: prompt measured on 24 GB was 21,762 tokens; oMLX sizes its cache as it goes.
SERVER_CONTEXT = 20_480
WORKING_CONTEXT_CAP = 20_224

#: The most memory the server may take, in GB. The model is 15; with the rest of a
#: 24 GB Mac's memory in use, oMLX's own rule leaves too little to load it at all.
MEMORY_LIMIT_GB = 18
LEAST_MEMORY_GIB = 23.0
#: The first oMLX that runs this model.
LEAST_VERSION = (0, 8, 5)
#: The server lets go of the model by itself after this long without a request. OTR
#: stops the whole server sooner; this is for a ComfyUI that was killed.
_FORGET_AFTER_SECONDS = 600

WEIGHTS_REPO = "omko-ai/Qwen4-35B-A3B-AppleSilicon-24GB-MLX"
WEIGHTS_REVISION = "96ea17d79bbd7cca8e900636f05c8d85d891610d"

#: (name, bytes, sha256), like ``_otr_smalltide_install.MODEL_FILES``.
SERVED_FILES = (
    ("config.json", 253_676,
     "89ef01e6a17a0c73f9f09e1b1174315762ebbd83627b21c037e44e82bc6e291b"),
    ("generation_config.json", 201,
     "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
    ("model-00001-of-00007.safetensors", 3_250_096_554,
     "b5d83186ca2403ce13480a51417e6ce94d9cc5bcc0df68d09564833c5eb83cb3"),
    ("model-00002-of-00007.safetensors", 3_250_096_608,
     "5e60a78c57e0a5614a767bf01b4dd64c4f12d52350aef3d3768d74350d195d28"),
    ("model-00003-of-00007.safetensors", 3_718_997_315,
     "bbe9a8aee1a5a244d4dae9705a565aa8bff0ded09b63df52f371c8aa41481206"),
    ("model-00004-of-00007.safetensors", 4_090_981_416,
     "9aecc3dadc6eea97b62ea8e9dc586fc46d1327d324416b7a2276d778cf200ddc"),
    ("model-00005-of-00007.safetensors", 4_630_529_844,
     "961008278bd702dbc2a85e8f9a57e0106aa11407bb4b0193702e39510154f6e7"),
    ("model-00006-of-00007.safetensors", 4_521_477_926,
     "a33f7435dae532a5c4d8a2cec9993e8326c794a4a132b065a61902f22814f356"),
    ("model-00007-of-00007.safetensors", 218_104_667,
     "06f225f47c32cb7c4024783b157ce6be09dea24282b53963620c3a7ab3b411c9"),
    ("model.safetensors.index.json", 329_016,
     "a4badf5d2177b1285b60f715695e6999b8d776f5e6993053ae5c248e7e2a7636"),
)
#: Downloaded with them, because the license asks for it; the server never reads them.
LICENSE_FILES = (
    ("LICENSE", 22_693,
     "f737f0d67f6dcffef071cd8cfefe13bd287eea7fe904824f4d86d2332ccf5350"),
    ("LICENSES/Apache-2.0.txt", 11_358,
     "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("NOTICE", 331,
     "6a08f7bac852b5f5b9bb7e618e96ca13a82deef5f7fafe5154bbc2d06c130132"),
)
_TOKENIZER_FOLDER = "tokenizer-compat"
TOKENIZER_FILES = tuple(
    item for item in install.MODEL_FILES if item[0].startswith(_TOKENIZER_FOLDER + "/"))

#: Everything a first use downloads.
DOWNLOAD_BYTES = sum(f[1] for f in SERVED_FILES + LICENSE_FILES + TOKENIZER_FILES)

HOW_TO_INSTALL = ("install it with Homebrew (in Terminal: brew install omlx) or from "
                  "github.com/jundot/omlx, then press Run again")

#: Where the program is when ComfyUI's own PATH does not name it: an app started from
#: the Finder gets a PATH without Homebrew's folder.
_USUAL_PLACES = ("/opt/homebrew/bin/omlx", "/usr/local/bin/omlx",
                 "/Applications/oMLX.app/Contents/MacOS/omlx-cli")


def is_omlx_writer(model_id) -> bool:
    return str(model_id or "").strip() == MODEL_ID


# --------------------------------------------------------------------------- #
# can this machine run it, and what is on it
# --------------------------------------------------------------------------- #

def program() -> "Path | None":
    """The oMLX command, or None when it is not installed."""
    for place in (shutil.which("omlx"),) + _USUAL_PLACES:
        if place and os.path.isfile(place) and os.access(place, os.X_OK):
            return Path(place)
    return None


def _environment(**more) -> dict:
    """What oMLX is told about this computer: no key or token of the user's."""
    from ._otr_shared import env as otr_env
    return dict({k: v for k, v in otr_env.snapshot().items()
                 if k.upper() in shared._PASSED_ON}, **more)


def program_version(path) -> tuple:
    """``(0, 8, 9)`` for "0.8.9", or ``()`` when it does not say."""
    from ._otr_shared import proc as otr_proc
    try:
        said = otr_proc.run([str(path), "--version"], capture_output=True, text=True,
                            timeout=60, env=_environment())
    except (OSError, otr_proc.TimeoutExpired):
        return ()
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", said.stdout or "")
    return tuple(int(part) for part in found.groups()) if found else ()


def _memory_gib() -> float:
    import psutil
    return psutil.virtual_memory().total / 1024 ** 3


def host_problem() -> "str | None":
    """Why this machine cannot run the writer, in one sentence, or None. Asked before
    anything is downloaded and again before every start."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return ("this Qwen4 writer is for Macs with Apple Silicon; pick another writer "
                "(a 16 GB NVIDIA card has its own, %s)" % shared.MODEL_ID)
    memory = _memory_gib()
    if memory < LEAST_MEMORY_GIB:
        return ("this Qwen4 writer needs a Mac with 24 GB of memory, and this one has "
                "%.0f; pick another writer" % memory)
    if program() is None:
        return ("this Qwen4 writer is run by oMLX, a free program that is not installed "
                "on this Mac: " + HOW_TO_INSTALL)
    return None


def home() -> "Path | None":
    """The folder a download goes to, in ComfyUI's first LLM folder."""
    roots = install._roots()
    return roots[0] / WEIGHTS_REPO.split("/", 1)[1] if roots else None


def weights_dir() -> "Path | None":
    """The folder holding the weights: a complete one in any LLM folder, one oMLX
    downloaded for the user (its files are read, never changed), else :func:`home`.
    oMLX keeps a download as owner/model; one put there by hand is often just model."""
    name = WEIGHTS_REPO.split("/", 1)[1]
    places = [root / name for root in install._roots()]
    theirs = Path.home() / ".omlx" / "models"
    places += sorted(theirs.glob("*")) + sorted(theirs.glob("*/*"))
    for place in places:
        if install._in_place(place, SERVED_FILES):
            return place
    return home()


def tokenizer_dir() -> "Path | None":
    folder = home()
    return folder / _TOKENIZER_FOLDER if folder else None


def _groups() -> tuple:
    weights, own = weights_dir(), home()
    files = SERVED_FILES + (LICENSE_FILES if weights == own else ())
    return ((WEIGHTS_REPO, WEIGHTS_REVISION, files, weights),
            (install.MODEL_REPO, install.MODEL_REVISION, TOKENIZER_FILES, own))


def on_disk() -> bool:
    """True when the program is here and nothing is left to download."""
    try:
        return bool(home()) and program() is not None and all(
            install._in_place(folder, files) for _r, _v, files, folder in _groups())
    except Exception:  # noqa: BLE001 -- a dropdown question must never fail
        return False


def ensure_installed(device="", *, cancel=None):  # noqa: ARG001 -- the shared call
    """The model on disk and verified, and an oMLX that can run it. The device is not
    asked: oMLX has one, the Mac's own GPU."""
    problem = host_problem()
    if problem:
        raise install.SmallTideInstallError(problem)
    if home() is None:
        raise install.SmallTideInstallError(
            "ComfyUI has no LLM model folder to install the Qwen4 writer into")
    version = program_version(program())
    if version and version < LEAST_VERSION:
        raise install.SmallTideInstallError(
            "this Mac has oMLX %s, and the Qwen4 writer needs %s or newer: update it (with "
            "Homebrew: brew upgrade omlx), then press Run again"
            % (".".join(map(str, version)), ".".join(map(str, LEAST_VERSION))))
    missing = install._missing_files(_groups())
    if not missing:
        return
    install._check_disk(home(), sum(item[3] for item in missing))
    install.download(missing, home().parent, cancel=cancel)


# --------------------------------------------------------------------------- #
# the server
# --------------------------------------------------------------------------- #

def _servers_folder() -> Path:
    """Where the pack's servers keep their files, apart from the user's ``~/.omlx``."""
    return Path.home() / "Library" / "Caches" / "ComfyUI-OldTimeRadio" / "omlx"


def _base_folder() -> Path:
    """This ComfyUI's server: its settings, what it serves, its log and its number.
    Two ComfyUIs can run on one Mac, and each has its own."""
    return _servers_folder() / str(os.getpid())


def prepare_base(base: Path) -> Path:
    """Write the server's settings and the folder it serves: links to the weights and
    to the standard tokenizer, and nothing else. Returns the folder to serve."""
    served = base / "models"
    shutil.rmtree(served, ignore_errors=True)      # links only: the files stay
    model = served / _SERVED_MODEL
    model.mkdir(parents=True)
    weights, tokenizer = weights_dir(), tokenizer_dir()
    for name, _size, _sha in SERVED_FILES:
        os.symlink(weights / name, model / name)
    for name, _size, _sha in TOKENIZER_FILES:
        name = name.split("/", 1)[1]
        os.symlink(tokenizer / name, model / name)
    (base / "model_settings.json").write_text(json.dumps({"version": 3, "models": {
        _SERVED_MODEL: {"qwen4_ple_ssd_offload": True,
                        "ttl_seconds": _FORGET_AFTER_SECONDS}}}), encoding="utf-8")
    return served


def _end_with_this_process(process):
    """Have ``_otr_omlx_watch`` end ``process`` when this one ends, however it ends.
    Returns what clears the watch away once the server has stopped, or None."""
    from ._otr_shared import proc as otr_proc
    try:
        watch = otr_proc.popen(
            [sys.executable, "-I", str(WATCH_SCRIPT), str(os.getpid()), str(process.pid)],
            stdin=otr_proc.DEVNULL, stdout=otr_proc.DEVNULL, stderr=otr_proc.DEVNULL,
            start_new_session=True)
    except (OSError, otr_proc.ExecutableNotAllowed) as exc:
        log.warning("[OTR.omlx] nothing will end the server if ComfyUI is killed (%s); it "
                    "is still stopped when the writer is released", exc)
        return None

    def clear_away():
        try:
            watch.wait(timeout=5)               # it leaves with the server
        except otr_proc.TimeoutExpired:
            watch.kill()
            watch.wait()
    return clear_away


def _noted_server(folder: Path):
    """The running server ``folder`` belongs to, or None when it has ended."""
    import psutil
    try:
        said = json.loads((folder / "server.json").read_text(encoding="utf-8"))
        process = psutil.Process(int(said["pid"]))
        same = abs(process.create_time() - float(said["started"])) < 1.0
    except (OSError, ValueError, KeyError, TypeError, psutil.NoSuchProcess):
        return None
    return process if same else None


def end_leftovers():
    """End the servers earlier ComfyUIs started and could not stop, and clear up after
    them. ``_otr_omlx_watch`` ends a server with its ComfyUI; this is for one whose
    watch was ended too. A server's number is noted when it starts. Only that very
    process is ended, and only when the ComfyUI that started it is gone; one that still
    has its ComfyUI is left alone."""
    import psutil
    for folder in _servers_folder().glob("*"):
        try:
            process = _noted_server(folder)
            if process is not None:
                if process.ppid() > 1:
                    continue
                log.info("[OTR.omlx] ending a server an earlier ComfyUI left running")
                _OmlxServer._kill(process)
                process.wait(timeout=20)
            elif folder.name != str(os.getpid()) and psutil.pid_exists(int(folder.name)):
                continue                    # another ComfyUI, between two servers
        except (ValueError, psutil.Error) as exc:
            log.debug("[OTR.omlx] %s was left as it is: %s", folder.name, exc)
            continue
        try:
            os.replace(folder / "otr-server.log", _servers_folder() / "previous.log")
        except OSError:
            pass
        shutil.rmtree(folder, ignore_errors=True)       # links: the weights stay


class _OmlxServer(shared._Server):
    """One oMLX process. It answers before it has the model, so ready means that it
    was asked to load it and said it did."""

    NAME = "oMLX"
    TAG = "OTR.omlx"
    FIRST_START = "it is reading 15 GB from the disk"

    def __init__(self):
        super().__init__("mps")
        self._pid_said = None
        self._load = None

    def _launch(self):
        from ._otr_shared import proc as otr_proc

        problem = host_problem()
        if problem:
            raise shared.SmallTideError(problem)
        end_leftovers()
        base = _base_folder()
        base.mkdir(parents=True, exist_ok=True)
        served = prepare_base(base)
        if self._stopped:
            raise shared.SmallTideError("the Qwen4 writer was released while it was starting")
        shared._make_room()
        self.port = shared._free_port()
        self._log_path = base / "otr-server.log"
        environment = _environment(OMLX_BASE_PATH=str(base), HF_HUB_OFFLINE="1")
        log.info("[OTR.omlx] starting on 127.0.0.1:%d with at most %d GB of memory",
                 self.port, MEMORY_LIMIT_GB)
        with self._lock:
            if self._stopped:
                raise shared.SmallTideError(
                    "the Qwen4 writer was released while it was starting")
            with open(self._log_path, "wb") as output:
                self.process = otr_proc.popen(
                    [str(program()), "serve", "--host", "127.0.0.1", "--port",
                     str(self.port), "--base-path", str(base), "--model-dir", str(served),
                     "--no-hf-cache", "--max-concurrent-requests", "1",
                     # Storing a long prompt in its cache hung oMLX 0.8.6 for good on a
                     # 24 GB Mac (2026-12-30). OTR's prompts seldom share a beginning.
                     "--no-cache", "--memory-guard-gb", str(MEMORY_LIMIT_GB)],
                    cwd=str(base), env=environment, stdin=otr_proc.DEVNULL, stdout=output,
                    stderr=otr_proc.STDOUT, start_new_session=True)
            self._release_job = _end_with_this_process(self.process)
        self._note(base)

    def _note(self, base):
        import psutil
        process = self.process
        try:
            started = psutil.Process(process.pid).create_time()
            (base / "server.json").write_text(
                json.dumps({"pid": process.pid, "started": started}), encoding="utf-8")
        except (AttributeError, OSError, psutil.Error) as exc:
            log.debug("[OTR.omlx] the server's number was not noted: %s", exc)

    @staticmethod
    def _kill(process):
        """The server and anything it started: it leads a process group of its own."""
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()

    def _is_ours(self, answer) -> bool:
        self._pid_said = answer.get("pid")
        return answer.get("status") == "healthy"

    def _owns_port(self, pid) -> bool:
        import psutil
        try:
            family = {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
        except psutil.Error:
            return False
        return self._pid_said in family

    def _ready(self) -> bool:
        if self._load is None:
            self._load = []
            threading.Thread(target=self._ask_to_load, args=(self._load,),
                             name="otr-omlx-load", daemon=True).start()
        if not self._load:
            return False
        if self._load[0]:
            raise shared.SmallTideError(
                "oMLX could not load the Qwen4 writer (%s). Closing other apps frees "
                "memory for it" % self._load[0])
        return True

    def _ask_to_load(self, outcome):
        connection = http.client.HTTPConnection("127.0.0.1", self.port)
        try:
            connection.request("POST", "/v1/models/%s/load" % _SERVED_MODEL)
            response = connection.getresponse()
            said = response.read(4000).decode("utf-8", "replace")
            outcome.append("" if response.status == 200
                           else "HTTP %d: %s" % (response.status, said))
        except (OSError, http.client.HTTPException) as exc:
            outcome.append("%s: %s" % (type(exc).__name__, exc))
        finally:
            connection.close()


class OmlxAdapter(shared.SmallTideAdapter):
    """The shared adapter, with oMLX behind it."""

    SERVER = _OmlxServer
    CONTEXT_CAP = WORKING_CONTEXT_CAP

    def _new_server(self):
        return _OmlxServer()

    @staticmethod
    def _own_fields(temperature) -> dict:  # noqa: ARG004
        return {"model": _SERVED_MODEL}


def load_omlx_writer(model_id, *, policy=None, context_verdict=None,  # noqa: ARG001
                     still_wanted=None):
    """The Mac's ``load_smalltide_writer``: the same steps and the same entry."""
    if not is_omlx_writer(model_id):
        raise ValueError("%r is not the oMLX writer id" % (model_id,))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir()), local_files_only=True, trust_remote_code=False)
    adapter = OmlxAdapter(tokenizer)
    shared.start_as_current(adapter, still_wanted)
    log.info("[OTR.omlx] the min_p and repetition_penalty widgets do not apply to this "
             "writer; every other setting does")
    return {
        "provider": PROVIDER,
        "loader_backend": LOADER_BACKEND,
        "model": adapter,
        "tokenizer": tokenizer,
        "model_id": model_id,
        "device": "mps",
        "quantized": True,
        "quantization": "mlx",
        "context_cap": min(int(getattr(context_verdict, "value", None)
                               or WORKING_CONTEXT_CAP), WORKING_CONTEXT_CAP),
        "context_capacity_source": str(getattr(context_verdict, "source", "")
                                       or "oMLX working cap %d" % WORKING_CONTEXT_CAP),
        "native_context_capacity": SERVER_CONTEXT,
        "context_pin": getattr(context_verdict, "explicit_pin", None),
        "vram_priced_ctx": SERVER_CONTEXT,
        "weight_path": str(weights_dir()),
    }
