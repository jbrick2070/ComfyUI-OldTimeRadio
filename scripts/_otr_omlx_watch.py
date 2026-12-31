"""Ends the Mac's Qwen4 writer when the ComfyUI that started it is gone.

``nodes/_otr_omlx_backend.py`` starts this beside every server, as a program of its own:
``python _otr_omlx_watch.py <ComfyUI's process> <the server's process>``. A ComfyUI
that is quit or killed while the writer is working runs no cleanup, and its server
would keep 15 GB of a 24 GB Mac. macOS tells a waiting program the moment another one
ends, so this one sleeps until then, costs nothing, and leaves with the server.

Stdlib only; imports nothing from the pack.
"""
import os
import select
import signal
import sys


def comfyui_went_first(comfyui: int, server: int) -> bool:
    """Wait until either has ended. True when the server is still running then."""
    waiting, gone = select.kqueue(), set()
    for pid in (server, comfyui):
        ends = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                             flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                             fflags=select.KQ_NOTE_EXIT)
        try:
            waiting.control([ends], 0)
        except ProcessLookupError:
            gone.add(pid)
    if os.getppid() != comfyui:                 # it ended before this program got here
        gone.add(comfyui)
    if not gone:
        gone = {event.ident for event in waiting.control(None, 2, None)}
    return server not in gone


if __name__ == "__main__":
    _comfyui, _server = int(sys.argv[1]), int(sys.argv[2])
    if comfyui_went_first(_comfyui, _server):
        try:
            os.killpg(_server, signal.SIGKILL)  # it leads a process group of its own
        except (ProcessLookupError, PermissionError):
            pass
