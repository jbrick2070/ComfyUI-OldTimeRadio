"""The Qwen4-35B-A3B writer: SmallTide, a separate program, writing the script.

WHAT IT IS. Qwen4-35B-A3B is a 35-billion-parameter mixture of experts. SmallTide
(github.com/raspy135/SmallTide, MIT) runs it on a 16 GB NVIDIA card by keeping the
experts in use in video memory and the rest in system memory and on disk, with a
small draft model (DFlash 2) guessing ahead. Measured on the RTX 5080 (16 GB, 64 GB
of system memory) on 2026-12-30: 10.9 GiB of video memory, 11.6 GiB of system
memory, 15 s to start, 118 tokens a second on creative writing.

HOW IT FITS. ``request_slot`` treats it like every other local writer: one resident
writer shared by both slots, released before the voices and the pictures. What it
holds is not a model but a server this module started on 127.0.0.1, and
:class:`SmallTideAdapter` speaks the same transformers ``generate()`` subset as the
Comfy-native writer, so OTR's three generation factories run unchanged.

THREE THINGS A SERVER DOES DIFFERENTLY, each handled here:

* It takes and streams TEXT. Prompts are decoded to text exactly, and the streamed
  text is read back into token ids for the budget, the loop guard and the stops.
* It cannot apply a schema (there is no token mask to reach). The schema is enforced
  on the stream by ``_otr_smalltide_grammar``, with the parser the others use.
* It outlives a mistake. Nothing in ComfyUI can evict another program's memory, so
  this module ends the program itself: when the writer is released, when a run is
  cancelled, when a timed-out call is abandoned, after :data:`IDLE_STOP_SECONDS`
  without a request, and with ComfyUI itself.

Only a process this module started is ever stopped.

IMPORT-LIGHT ON PURPOSE: stdlib only at module scope, like its sibling.
"""
from __future__ import annotations

import atexit
import http.client
import json
import logging
import os
import queue
import random
import socket
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

#: The dropdown id. Virtual, like the Comfy-native ids: the weights are plain
#: files SmallTide reads, not a transformers snapshot.
MODEL_ID = "smalltide:qwen4-35b-a3b-nvfp4"

#: The catalog row's ``provider`` and ``loader_backend``.
PROVIDER = "smalltide"
LOADER_BACKEND = "smalltide_http"

#: What the server names itself on /health.
_SERVED_MODEL = "qwen4-35b-a3b"

#: The context the server is started with, and the part of it a prompt and its
#: output may fill. The gap is for the difference between our token count and the
#: server's: it reads the prompt as text and a resumed text can split differently.
SERVER_CONTEXT = 32_768
WORKING_CONTEXT_CAP = 32_512

#: ``<|im_end|>`` and ``<|endoftext|>`` (the model's generation_config.json).
STOP_TOKEN_IDS = (248046, 248044)

#: Memory for the experts, in MiB. The full figures are the measured ones; a busier
#: machine gets less, down to the least SmallTide runs with. ``_VRAM_BESIDE_EXPERTS``
#: is what the server uses besides them (3.1 GiB measured), and ``_RAM_LEFT_FREE``
#: is SmallTide's own rule for what to leave the rest of the machine.
EXPERT_VRAM_MB, _EXPERT_VRAM_LEAST_MB, _VRAM_BESIDE_EXPERTS_MB = 7_800, 2_048, 3_500
EXPERT_RAM_MB, _EXPERT_RAM_LEAST_MB, _RAM_LEFT_FREE_MB = 11_000, 3_072, 4_608

IDLE_STOP_SECONDS = 120.0
#: A first start also repacks the experts (18 GB written once), so it may be long.
_START_LIMIT_SECONDS = 1_800.0
#: No text at all for this long means the server is stuck, not slow.
_STALL_LIMIT_SECONDS = 300.0
_POLL_SECONDS = 0.25


class SmallTideError(RuntimeError):
    """The server did not start, died, or answered with an error."""


def is_smalltide_writer(model_id) -> bool:
    return str(model_id or "").strip() == MODEL_ID


def _interrupt_check():
    """Raises when the user pressed Cancel in ComfyUI."""
    from ._otr_model_loader import raise_if_processing_interrupted
    raise_if_processing_interrupted()


# --------------------------------------------------------------------------- #
# the server process
# --------------------------------------------------------------------------- #

def _free_mb(index):
    """``(free video memory, available system memory)`` in MiB."""
    import psutil
    import torch
    return (int(torch.cuda.mem_get_info(index)[0]) // 1024 ** 2,
            int(psutil.virtual_memory().available) // 1024 ** 2)


def expert_budgets(free_vram_mb, available_ram_mb):
    """``(video memory, system memory)`` in MiB to give the experts right now."""
    vram = min(EXPERT_VRAM_MB, max(_EXPERT_VRAM_LEAST_MB,
                                   int(free_vram_mb) - _VRAM_BESIDE_EXPERTS_MB))
    ram = min(EXPERT_RAM_MB, max(_EXPERT_RAM_LEAST_MB,
                                 int(available_ram_mb) - _RAM_LEFT_FREE_MB))
    return vram, ram


#: What the server is given of ComfyUI's environment: what Windows, Linux and CUDA
#: need to start a program. A list of what to pass, not of what to hide, because
#: ComfyUI's environment can hold API keys and this program has no use for them.
_PASSED_ON = frozenset((
    "PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "TEMP", "TMP",
    "TMPDIR", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG", "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"))


def server_environment(base, *, model_dir, draft_dir, port, device_index,
                       expert_vram_mb, expert_ram_mb) -> dict:
    """The child's environment: :data:`_PASSED_ON`, plus the configuration measured
    on the RTX 5080 (stock-5080.env)."""
    environment = {k: v for k, v in base.items() if k.upper() in _PASSED_ON}
    context = str(SERVER_CONTEXT)
    environment.update({"SMALLTIDE_" + k: str(v) for k, v in {
        "ENGINE": "qwen4", "BACKEND": "cuda", "CUDA_DEVICE": device_index,
        "MODEL_DIR": model_dir, "DFLASH2_DIR": draft_dir, "DRAFTER": "dflash2",
        "HOST": "127.0.0.1", "PORT": port,
        "MAX_SEQ": context, "KV_POOL_TOKENS": context, "KV_INITIAL_TOKENS": context,
        "MAX_TOKENS": context, "LANES": 1, "PREFILL_CHUNK": 256,
        "VISION": 0, "VISION_MAX_TOKENS": 1024,
        "PREFIX_CACHE": 1, "PREFIX_CACHE_MIB": 512, "PREFIX_CACHE_CONVS": 4,
        "QWEN4_DENSE": "fp8", "QWEN4_LM_HEAD": "fp8",
        "EXPERT_VRAM_MB": expert_vram_mb, "EXPERT_RAM_MB": expert_ram_mb,
        "PLE_RAM_MB": 64, "RESCUE_MODE": "exact", "RESCUE_THRESHOLD": "0.10",
        "RESCUE_MUST_THRESHOLD": "0.25", "RESCUE_BUDGET": 160,
        "PERIODIC_REBALANCE_SWAPS": 32,
    }.items()})
    return environment


def _make_room():
    """Empty the card before the server measures it: ComfyUI's models, Bark and the
    allocator's cache. The same wash ``load_llm`` gives a transformers writer."""
    import gc
    import torch
    try:
        import comfy.model_management as model_management
        model_management.unload_all_models()
        model_management.soft_empty_cache()
    except Exception as exc:  # noqa: BLE001 -- best effort, and said aloud
        log.warning("[OTR.smalltide] ComfyUI's models could not be unloaded first (%s: "
                    "%s); the writer may get less video memory", type(exc).__name__, exc)
    try:
        from ._otr_bark_lib import _unload_bark
        _unload_bark()
    except Exception as exc:  # noqa: BLE001 -- Bark is usually not loaded at all
        log.debug("[OTR.smalltide] Bark unload skipped: %s", exc)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _end_with_this_process(process):
    """Have Windows end ``process`` when this one ends, however it ends.

    A ComfyUI that is killed runs no cleanup, and an orphaned server would hold 11 GB
    of the card. A job object that kills on close is Windows' own answer. Returns the
    handle, which must stay open as long as the server runs; None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _Basic),
                    ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = _Extended()
    limits.BasicLimitInformation.LimitFlags = 0x2000    # KILL_ON_JOB_CLOSE
    if not (job and kernel.SetInformationJobObject(
                job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, int(process._handle))):
        log.warning("[OTR.smalltide] Windows could not tie the server to ComfyUI (error "
                    "%d); it is still stopped when the writer is released",
                    ctypes.get_last_error())
        if job:
            kernel.CloseHandle(job)
        return None
    return lambda: kernel.CloseHandle(job)


class _Server:
    """One writer program: started once, stopped once, never reused. What differs
    between SmallTide and the Mac's oMLX (``_otr_omlx_backend``) is in the class
    attributes and in ``_launch``, ``_is_ours``, ``_owns_port``, ``_ready`` and
    ``_kill``."""

    NAME = "SmallTide"
    TAG = "OTR.smalltide"
    FIRST_START = "a first start also packs the model, 18 GB, once"

    def __init__(self, device=""):
        self.device = device
        self.port = 0
        self.process = None
        self._release_job = None
        self._stopped = False
        self._lock = threading.Lock()
        self._log_path = None

    def running(self) -> bool:
        return (not self._stopped and self.process is not None
                and self.process.poll() is None)

    def stop(self, why):
        """End the process and wait for it, so its video memory is free on return."""
        with self._lock:
            already, self._stopped = self._stopped, True
            process, self.process = self.process, None
            release_job, self._release_job = self._release_job, None
        if process is not None:
            started = time.monotonic()
            if process.poll() is None:
                self._kill(process)
            try:
                process.wait(timeout=20)
                log.info("[%s] server stopped (%s) in %.1f s", self.TAG, why,
                         time.monotonic() - started)
            except Exception as exc:  # noqa: BLE001 -- say it; the job may still end it
                log.warning("[%s] the server (pid %s) did not stop: %s",
                            self.TAG, process.pid, exc)
        elif not already:
            log.debug("[%s] a start was called off (%s)", self.TAG, why)
        if release_job is not None:
            release_job()

    @staticmethod
    def _kill(process):
        process.kill()

    def _log_tail(self) -> str:
        try:
            with open(self._log_path, "r", encoding="utf-8", errors="replace") as handle:
                lines = [line.rstrip() for line in handle.readlines()[-12:]]
            return " | ".join(line for line in lines if line)[-1500:]
        except OSError:
            return "no log"

    def _launch(self):
        from . import _otr_smalltide_install as install
        from ._otr_shared import env as otr_env
        from ._otr_shared import proc as otr_proc

        problem = install.host_problem(self.device)
        if problem:
            raise SmallTideError(problem)
        program = install.verified_executable()
        index = install.cuda_index(self.device)
        if self._stopped:
            # Released during the check above. The card is someone else's by now, and
            # making room would unload their models.
            raise SmallTideError("the Qwen4 writer was released while it was starting")
        _make_room()
        free_vram, free_ram = _free_mb(index)
        vram, ram = expert_budgets(free_vram, free_ram)
        if free_vram < vram + _VRAM_BESIDE_EXPERTS_MB:
            log.warning("[OTR.smalltide] only %d MiB of video memory is free and the Qwen4 "
                        "writer needs about %d; trying anyway. Another program may be "
                        "holding the card", free_vram, vram + _VRAM_BESIDE_EXPERTS_MB)
        self.port = _free_port()
        # A stable place beside the program, one run back kept, for a bug report.
        self._log_path = program.parent / "otr-server.log"
        try:
            os.replace(self._log_path, self._log_path.with_suffix(".previous.log"))
        except OSError:
            pass
        environment = server_environment(
            otr_env.snapshot(), model_dir=install.model_dir(),
            draft_dir=install.draft_dir(), port=self.port, device_index=index,
            expert_vram_mb=vram, expert_ram_mb=ram)
        log.info("[OTR.smalltide] starting on 127.0.0.1:%d, cuda:%d: experts get %d MiB of "
                 "%d MiB free video memory and %d MiB of %d MiB free system memory",
                 self.port, index, vram, free_vram, ram, free_ram)
        with self._lock:
            if self._stopped:
                raise SmallTideError("the Qwen4 writer was released while it was starting")
            # A FILE, not a pipe: nobody reads a pipe while the server runs, and a
            # full one would stop it dead.
            with open(self._log_path, "wb") as output:
                self.process = otr_proc.popen(
                    [str(program), "serve"], cwd=str(program.parent), env=environment,
                    stdin=otr_proc.DEVNULL, stdout=output, stderr=otr_proc.STDOUT,
                    creationflags=0x08000000 if os.name == "nt" else 0)  # no window
            self._release_job = _end_with_this_process(self.process)

    def start(self):
        """Launch and wait until OUR process answers. Raises on Cancel, on death and
        when :meth:`stop` is called meanwhile, leaving nothing running."""
        started = time.monotonic()
        try:
            self._launch()
            said = started
            while True:
                _interrupt_check()
                process = self.process
                if self._stopped or process is None:
                    raise SmallTideError("the Qwen4 writer was released while it was "
                                         "starting")
                code = process.poll()
                if code is not None:
                    raise SmallTideError("%s ended with code %s while starting. Its log "
                                         "(%s) ends: %s" % (self.NAME, code, self._log_path,
                                                            self._log_tail()))
                if self._answers() and self._owns_port(process.pid) and self._ready():
                    break
                now = time.monotonic()
                if now - started > _START_LIMIT_SECONDS:
                    raise SmallTideError("%s did not answer within %d minutes. Its log "
                                         "(%s) ends: %s"
                                         % (self.NAME, _START_LIMIT_SECONDS // 60,
                                            self._log_path, self._log_tail()))
                if now - said >= 15:
                    said = now
                    log.info("[%s] still starting after %.0f s (%s)", self.TAG,
                             now - started, self.FIRST_START)
                time.sleep(_POLL_SECONDS)
        except BaseException:
            self.stop("start failed")
            raise
        log.info("[%s] ready in %.1f s", self.TAG, time.monotonic() - started)

    def _answers(self) -> bool:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            connection.request("GET", "/health")
            answer = json.loads(connection.getresponse().read() or b"{}")
            return self._is_ours(answer)
        except (OSError, ValueError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    @staticmethod
    def _is_ours(answer) -> bool:
        return answer.get("status") == "ok" and answer.get("model") == _SERVED_MODEL

    def _ready(self) -> bool:
        """SmallTide answers only once the model is loaded."""
        return True

    def _owns_port(self, pid) -> bool:
        """The answer came from our process, not from another SmallTide."""
        import psutil
        try:
            return any(c.laddr and c.laddr.port == self.port and c.status == psutil.CONN_LISTEN
                       for c in _connections(psutil.Process(pid)))
        except psutil.Error:
            return False


def _connections(process):
    # psutil 6 renamed connections() to net_connections().
    return (getattr(process, "net_connections", None) or process.connections)(kind="tcp")


def _ports_in_use() -> set:
    import psutil
    try:
        return {c.laddr.port for c in psutil.net_connections(kind="tcp") if c.laddr}
    except psutil.AccessDenied:
        used = set()        # a Mac tells only root about everyone's; ask program by program
    for process in psutil.process_iter():
        try:
            used |= {c.laddr.port for c in _connections(process) if c.laddr}
        except psutil.Error:
            continue        # another user's
    return used


def _free_port() -> int:
    """A port no program on this machine uses, below the range the system hands out.
    Read from the system's own list: another program is never sent anything."""
    used = _ports_in_use()
    for _ in range(50):
        port = random.randint(20_000, 45_000)
        if port not in used:
            return port
    raise SmallTideError("no free local port was found for the Qwen4 writer")


# --------------------------------------------------------------------------- #
# one request
# --------------------------------------------------------------------------- #

class _Stream:
    """One ``/v1/completions`` request, read on its own thread so the caller can keep
    watching for Cancel, a dead server and a stall."""

    def __init__(self, server, body):
        self._server = server
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        self._connection = http.client.HTTPConnection("127.0.0.1", server.port)
        self._connection.request("POST", "/v1/completions", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
        # getresponse() may let go of the socket; close() needs it to wake the reader.
        self._socket = self._connection.sock
        threading.Thread(target=self._read, name="otr-smalltide-read", daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self):
        """Hang up, which also cancels the generation on the server."""
        self._closed = True
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass

    def _read(self):
        try:
            response = self._connection.getresponse()
            with response:
                if response.status != 200:
                    detail = response.read(4000).decode("utf-8", "replace")
                    self._events.put(("error", "HTTP %d: %s" % (response.status, detail)))
                    return
                for line in iter(response.readline, b""):
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    message = json.loads(data)
                    if message.get("error"):
                        self._events.put(("error", str(message["error"])))
                        return
                    choice = (message.get("choices") or [{}])[0]
                    if choice.get("text"):
                        self._events.put(("text", choice["text"]))
                    if choice.get("finish_reason"):
                        self._events.put(("finish", (choice["finish_reason"],
                                                     message.get("usage") or {})))
                        return
            # The server hangs up without a last message when its engine fails.
            self._events.put(("error", "the stream ended early"))
        except Exception as exc:  # noqa: BLE001 -- handed to the caller's thread
            self._events.put(("error", "%s: %s" % (type(exc).__name__, exc)))
        finally:
            self._connection.close()

    def events(self):
        """``("text", str)`` ... then ``("finish", (reason, usage))``. Raises on an error."""
        last = time.monotonic()
        while True:
            _interrupt_check()
            try:
                kind, value = self._events.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                if not self._server.running():
                    raise SmallTideError("%s stopped while writing. Its log ends: %s"
                                         % (self._server.NAME,
                                            self._server._log_tail())) from None
                if time.monotonic() - last > _STALL_LIMIT_SECONDS:
                    raise SmallTideError("%s wrote nothing for %d seconds"
                                         % (self._server.NAME,
                                            _STALL_LIMIT_SECONDS)) from None
                continue
            last = time.monotonic()
            if kind == "error":
                raise SmallTideError("%s failed while writing (%s). Its log ends: %s"
                                     % (self._server.NAME, value, self._server._log_tail()))
            yield kind, value
            if kind == "finish":
                return


# --------------------------------------------------------------------------- #
# generate()
# --------------------------------------------------------------------------- #

def _truthy(verdict) -> bool:
    """A stopping criterion's answer: a bool, or a bool tensor per batch row."""
    try:
        return bool(verdict.any())
    except AttributeError:
        return bool(verdict)


class _Output:
    """The token ids handed back: counted against the budget, shown to the streamer
    and to every stopping criterion one at a time, as a sampler would."""

    def __init__(self, prompt, budget, tokenizer, criteria, streamer):
        import torch
        self._buffer = torch.empty(len(prompt) + budget, dtype=torch.long)
        self._buffer[: len(prompt)] = torch.as_tensor(prompt, dtype=torch.long)
        self._start = len(prompt)
        self._tokenizer = tokenizer
        self._criteria = list(criteria or ())
        self._streamer = streamer
        self.budget = budget
        self.count = 0
        self.halted = False

    @property
    def done(self) -> bool:
        return self.halted or self.count >= self.budget

    @property
    def remaining(self) -> int:
        return self.budget - self.count

    def _add(self, token_id):
        import torch
        self._buffer[self._start + self.count] = token_id
        self.count += 1
        if self._streamer is not None:
            self._streamer.put(torch.tensor([token_id], dtype=torch.long))

    def write(self, text):
        if not text:
            return
        for token_id in self._tokenizer(text, add_special_tokens=False)["input_ids"]:
            if self.done:
                return
            self._add(int(token_id))
            view = self._buffer[: self._start + self.count].unsqueeze(0)
            if any(_truthy(criterion(view, None)) for criterion in self._criteria):
                self.halted = True

    def end_of_text(self):
        if not self.done:
            self._add(STOP_TOKEN_IDS[0])

    def tensor(self):
        return self._buffer[: self._start + self.count].clone().unsqueeze(0)


class SmallTideAdapter:
    """The transformers ``generate()`` subset OTR's factories pass, run by a SmallTide
    server this object starts when it is needed.

    Anything it cannot honour is REFUSED with an error naming it: another argument, a
    second prompt, beam search, or a ``min_p`` above 0 (the server has none). Returns
    ``[[*prompt_ids, *generated_ids]]``. A real end of text adds the end token, a
    latched stop does not, and a full budget is filled exactly, so the writer's own
    halt classification reads the truth."""

    SERVER = _Server
    CONTEXT_CAP = WORKING_CONTEXT_CAP

    def __init__(self, tokenizer, device=""):
        from types import SimpleNamespace
        self.tokenizer = tokenizer
        self._device = device
        self.generation_config = SimpleNamespace(eos_token_id=list(STOP_TOKEN_IDS))
        self.config = SimpleNamespace(eos_token_id=list(STOP_TOKEN_IDS), text_config=None)
        self._server = None
        self._retired = False
        self._lock = threading.Lock()       # guards the three fields around it
        self._call = threading.Lock()       # held for one generate()
        self._ending = threading.Lock()     # held until a server that is ending has ended
        self._idle = None
        self._special = tuple(sorted(
            {str(t) for t in tokenizer.get_added_vocab()}, key=len, reverse=True))

    @property
    def device(self):
        """Prompts are handed over as text, so tensors stay on the CPU."""
        return "cpu"

    # -- the server's life -------------------------------------------------- #

    def _new_server(self):
        return _Server(self._device)

    def ensure_running(self):
        """The server, started if it is not running. Refused once retired, so a call
        left over from a released writer can never take the card back."""
        with self._lock:
            if self._retired:
                raise SmallTideError("this Qwen4 writer was released; request the writer "
                                     "slot again for a fresh one")
            server = self._server
            if server is not None and server.running():
                return server
            died = server is not None and not server._stopped
            server = self._server = self._new_server()
        if died:
            log.warning("[%s] the server had died; starting it again", server.TAG)
        server.start()
        return server

    def stop(self, why):
        """End the server. The next request starts a new one. Whoever asks while it is
        already ending waits for that: the card is free when this returns."""
        with self._ending:
            with self._lock:
                server, self._server = self._server, None
            if server is not None:
                server.stop(why)

    def retire(self, why="the writer was released"):
        """End the server for good."""
        with self._lock:
            self._retired = True
            idle, self._idle = self._idle, None
        if idle is not None:
            idle.cancel()
        self.stop(why)

    def _arm_idle_stop(self):
        with self._lock:
            if self._retired or self._server is None:
                return
            self._idle = threading.Timer(IDLE_STOP_SECONDS, self._stop_if_idle)
            self._idle.daemon = True
            self._idle.start()

    def _stop_if_idle(self):
        if not self._call.acquire(blocking=False):
            return                          # a request is running: not idle
        try:
            self.stop("no request for %d s" % IDLE_STOP_SECONDS)
        finally:
            self._call.release()

    # -- generate ----------------------------------------------------------- #

    def generate(self, input_ids=None, attention_mask=None, *, do_sample=True,
                 temperature=1.0, max_new_tokens=None, top_p=None, top_k=None,
                 min_p=None, repetition_penalty=None, pad_token_id=None,
                 eos_token_id=None, num_beams=1, stopping_criteria=None,
                 streamer=None, prefix_allowed_tokens_fn=None, **unsupported):
        import torch

        if unsupported:
            raise TypeError("%s.generate() does not support %s"
                            % (type(self).__name__, ", ".join(sorted(unsupported))))
        if input_ids is None:
            raise TypeError("input_ids is required")
        ids = torch.as_tensor(input_ids).detach().to("cpu")
        if ids.ndim != 2 or int(ids.shape[0]) != 1:
            raise ValueError("the Qwen4 writer takes exactly one prompt (input_ids shape "
                             "[1, n]); got %s" % (tuple(ids.shape),))
        if attention_mask is not None and not bool(
                torch.as_tensor(attention_mask).detach().to("cpu").bool().all()):
            raise ValueError("a padded attention_mask is not supported; the Qwen4 writer "
                             "takes one unpadded prompt")
        if int(num_beams or 1) != 1:
            raise ValueError("beam search is not supported (num_beams=%r)" % num_beams)
        if float(min_p or 0.0) > 0.0:
            raise ValueError("%s has no min_p; pass 0 (got %r)" % (self.SERVER.NAME, min_p))
        if max_new_tokens is None or int(max_new_tokens) < 1:
            raise ValueError("max_new_tokens must be a positive int")
        prompt = [int(t) for t in ids[0].tolist()]
        output = _Output(prompt, int(max_new_tokens), self.tokenizer, stopping_criteria,
                         streamer)
        sampling = bool(do_sample) and float(temperature or 0.0) > 0.0
        settings = (float(temperature) if sampling else 0.0,
                    float(top_p) if top_p is not None else 1.0,
                    int(top_k) if top_k else 0)
        if not self._call.acquire(timeout=30):
            raise SmallTideError("the Qwen4 writer is already writing; calls must not "
                                 "overlap")
        try:
            with self._lock:
                idle, self._idle = self._idle, None
            if idle is not None:
                idle.cancel()
            if streamer is not None:
                streamer.put(torch.as_tensor(prompt, dtype=torch.long))
            self._write(prompt, output, settings, float(repetition_penalty or 1.0),
                        prefix_allowed_tokens_fn)
            if streamer is not None:
                streamer.end()
            return output.tensor()
        except BaseException as exc:
            log.warning("[%s] generate() stopped by %s: %s", self.SERVER.TAG,
                        type(exc).__name__, exc)
            if not isinstance(exc, Exception):
                # Cancel. Nobody will release the writer after it, so free the card now.
                self.stop("the run was cancelled")
            raise
        finally:
            self._call.release()
            self._arm_idle_stop()

    def _write(self, prompt, output, settings, repetition_penalty, prefix_fn):
        """Fill ``output``: one request when nothing interrupts it, more when the schema
        refuses something or the server's own limit comes before ours."""
        from ._otr_comfy_textgen_backend import native_seed
        from ._otr_smalltide_grammar import SchemaStream

        schema = SchemaStream(prefix_fn) if prefix_fn is not None else None
        prompt_text = self.tokenizer.decode(
            prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        seed = native_seed(prompt)
        written = ""
        requests, server_tokens, started = 0, 0, time.monotonic()
        if schema is not None:
            output.write(schema.fill())
        while not output.done and not (schema is not None and schema.complete):
            temperature, top_p, top_k = (
                schema.sampling(*settings) if schema is not None else settings)
            before = output.count
            body = {
                "prompt": prompt_text + (schema.committed if schema is not None else written),
                "max_tokens": output.remaining, "temperature": temperature,
                "top_p": top_p, "top_k": top_k,
                "repetition_penalty": repetition_penalty, "stream": True,
                # A new draw each time: the same seed would repeat the refused text.
                "seed": (seed + requests) % (2 ** 31),
                **self._own_fields(temperature)}
            requests += 1
            reason, broke = None, False
            with _Stream(self.ensure_running(), body) as stream:
                for kind, value in stream.events():
                    if kind == "finish":
                        reason, usage = value
                        server_tokens += int(usage.get("completion_tokens") or 0)
                        if requests == 1:
                            self._compare_counts(len(prompt), usage)
                    elif schema is None:
                        written += value
                        output.write(value)
                    else:
                        value, special = self._before_special(value)
                        final, broke = schema.feed(value)
                        broke = (broke or special) and not schema.complete
                        output.write(final)
                    if broke or output.done or (schema is not None and schema.complete):
                        break
            if output.done:
                break
            if schema is None:
                if reason == "stop":
                    output.end_of_text()
                    break
            elif not schema.complete:
                if reason == "length":
                    output.write(schema.keep_pending())
                elif reason == "stop":
                    final, broke = schema.end()
                    output.write(final)
                if broke and not schema.ask_again():
                    self._give_up(schema, len(prompt), output)
                output.write(schema.fill())
            if reason not in (None, "stop", "length"):
                raise SmallTideError("%s ended a request with %r, which this writer does "
                                     "not know" % (self.SERVER.NAME, reason))
            if reason == "length" and output.count == before:
                raise SmallTideError("%s reached its context limit without writing anything"
                                     % self.SERVER.NAME)
        if schema is not None and schema.complete:
            wrong = schema.check()
            if wrong:
                raise SmallTideError("the schema parser accepted text that is not JSON "
                                     "(%s); this is a bug in OTR" % wrong)
            output.end_of_text()
        seconds = max(1e-6, time.monotonic() - started)
        log.info("[%s] wrote %d tokens in %.1f s (%.0f tok/s), %d request(s)%s",
                 self.SERVER.TAG, output.count, seconds, output.count / seconds, requests,
                 ", %d refused by the schema" % schema.tries_total if schema is not None else "")

    @staticmethod
    def _own_fields(temperature) -> dict:
        """What this server's request has beyond the common ones."""
        return {"thinking_temperature": temperature}

    def _before_special(self, piece):
        """``piece`` up to a control token, and whether it held one. A token mask never
        allows one inside JSON, and the server streams it as ordinary text."""
        if "<" in piece:
            places = [i for i in (piece.find(s) for s in self._special) if i >= 0]
            if places:
                return piece[: min(places)], True
        return piece, False

    def _compare_counts(self, ours, usage):
        theirs = int(usage.get("prompt_tokens") or 0)
        if theirs and abs(theirs - ours) > 8:
            log.warning("[%s] this prompt is %d tokens here and %d on the server; the "
                        "tokenizer and the model files may not match", self.SERVER.TAG,
                        ours, theirs)

    def _give_up(self, schema, prompt_tokens, output):
        from ._otr_generation_budget import GenerationDegeneracyError
        raise GenerationDegeneracyError(
            "the Qwen4 writer could not continue this document inside its schema after %d "
            "tries at one place (%d in all)" % (schema.tries_here, schema.tries_total),
            halt_reason="schema_unsatisfied", raw_completion=schema.committed,
            prompt_tokens=prompt_tokens, generated_tokens=output.count,
            requested_output_tokens=output.budget, effective_output_tokens=output.budget,
            context_cap=self.CONTEXT_CAP, ended_with_eos=False)


# --------------------------------------------------------------------------- #
# load and release
# --------------------------------------------------------------------------- #

#: The one adapter that may hold a server. A new load retires the one before it.
_current = None
_current_lock = threading.Lock()


def start_as_current(adapter, still_wanted=None):
    """Make ``adapter`` the one that may hold a server, and start it. Everything that
    releases the writer finds it here, whichever program runs it."""
    global _current
    with _current_lock:
        if still_wanted is not None and not still_wanted():
            raise SmallTideError("this request for the Qwen4 writer was abandoned")
        previous, _current = _current, adapter
    if previous is not None:
        previous.retire("a new writer was loaded")
    try:
        adapter.ensure_running()
    except BaseException:
        adapter.retire("its start failed")
        raise
    adapter._arm_idle_stop()


def load_smalltide_writer(model_id, *, policy=None, context_verdict=None,
                          still_wanted=None):
    """Start the server and return the cache entry OTR's generation factories consume.

    ``still_wanted()`` is asked just before the start: a call that was abandoned while
    its files were downloading must not take the card from the caller after it."""
    if not is_smalltide_writer(model_id):
        raise ValueError("%r is not the SmallTide writer id" % (model_id,))
    from . import _otr_smalltide_install as install
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(install.tokenizer_dir()), local_files_only=True, trust_remote_code=False)
    device = str(getattr(policy, "device", "") or "").strip()
    adapter = SmallTideAdapter(tokenizer, device)
    start_as_current(adapter, still_wanted)
    log.info("[OTR.smalltide] the min_p and repetition_penalty widgets do not apply to "
             "this writer; every other setting does")
    cap = min(int(getattr(context_verdict, "value", None) or WORKING_CONTEXT_CAP),
              WORKING_CONTEXT_CAP)
    return {
        "provider": PROVIDER,
        "loader_backend": LOADER_BACKEND,
        "model": adapter,
        "tokenizer": tokenizer,
        "model_id": model_id,
        "device": "cuda:%d" % install.cuda_index(device),
        "quantized": True,
        "quantization": "nvfp4",
        "context_cap": cap,
        "context_capacity_source": str(getattr(context_verdict, "source", "")
                                       or "SmallTide working cap %d" % WORKING_CONTEXT_CAP),
        "native_context_capacity": SERVER_CONTEXT,
        "context_pin": getattr(context_verdict, "explicit_pin", None),
        "vram_priced_ctx": SERVER_CONTEXT,
        "weight_path": str(Path(install.model_dir())),
    }


def shut_down(why="the writer was released"):
    """End whatever server is running or starting, published or not. The one release
    call: every GPU handoff and the timeout path come here. Never raises."""
    global _current
    with _current_lock:
        adapter, _current = _current, None
    if adapter is not None:
        try:
            adapter.retire(why)
        except Exception as exc:  # noqa: BLE001 -- a teardown never fails a node
            log.warning("[OTR.smalltide] release failed: %s", exc)


atexit.register(shut_down, "ComfyUI is closing")
