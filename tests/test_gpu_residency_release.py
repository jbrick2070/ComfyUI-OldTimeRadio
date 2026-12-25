"""Letting go of the GPU-residency lease, and reclaiming one, on Windows.

THE FAULT (seen live 2026-12-23 in Data Media Machine, which shares this lease
and this file): Windows refuses to delete a file while another program has it
open, and every waiting program opens the ``owner`` file four times a second.
``release()`` ignored that refusal, so the lock stayed behind with a LIVING pid
in it. Nothing may reclaim a living pid's lock, so the next ``acquire()`` --
often of the very same process -- waited out its 120 s and failed.

The other half is what must NOT happen while cleaning up: a lock that somebody
else took in the meantime is theirs, and removing it puts two heavy engines on
one card.

CPU-only: every lease lives in ``tmp_path``, never at the machine-wide place.
"""
from __future__ import annotations

import os
import threading

import pytest

from nodes._otr_shared import gpu_residency as gr

windows_only = pytest.mark.skipif(
    os.name != "nt", reason="only Windows keeps an open file from being deleted")

#: implausibly high, so it cannot exist on any box
DEAD_PID = 2_000_000_000


@pytest.fixture
def lockdir(tmp_path):
    return tmp_path / "lease.lockdir"


def _stale(lockdir):
    """A lock left by a crashed run."""
    lockdir.mkdir()
    (lockdir / "owner").write_text(f"{DEAD_PID}\nstaletoken\n0\n", encoding="utf-8")


@windows_only
def test_release_waits_for_a_program_that_is_reading_the_owner_file(lockdir):
    lease = gr.acquire(timeout_s=0, lockdir=lockdir)
    reader = open(lockdir / "owner", encoding="utf-8")  # noqa: SIM115 -- the timer closes it
    timer = threading.Timer(0.3, reader.close)
    timer.start()
    try:
        lease.release()
        assert not gr.is_held(lockdir)
    finally:
        timer.join()
    gr.acquire(timeout_s=0, lockdir=lockdir).release()


@windows_only
def test_a_lock_that_could_not_be_deleted_is_taken_over_by_its_own_process(
        lockdir, monkeypatch):
    monkeypatch.setattr(gr, "_RELEASE_TRIES_S", 0.1, raising=False)
    lease = gr.acquire(timeout_s=0, lockdir=lockdir)
    with open(lockdir / "owner", encoding="utf-8"):
        lease.release()
        assert gr.is_held(lockdir)
        # Still in the way: a clear error at the deadline, never an endless loop.
        with pytest.raises(gr.LeaseTimeout):
            gr.acquire(timeout_s=0.2, poll_s=0.02, lockdir=lockdir)
    gr.acquire(timeout_s=0, lockdir=lockdir).release()
    assert not gr.is_held(lockdir)
    assert not gr._LEFT_BEHIND


@windows_only
def test_a_stale_lock_is_reclaimed_once_nobody_reads_it_any_more(lockdir):
    _stale(lockdir)
    reader = open(lockdir / "owner", encoding="utf-8")  # noqa: SIM115 -- the timer closes it
    timer = threading.Timer(0.3, reader.close)
    timer.start()
    try:
        lease = gr.acquire(timeout_s=5, poll_s=0.02, lockdir=lockdir)
    finally:
        timer.join()
    assert gr.read_owner(lockdir) == (os.getpid(), lease.token)
    lease.release()


def test_a_release_never_deletes_the_lock_of_the_next_owner(
        tmp_path, lockdir, monkeypatch):
    """The next owner can be quicker than the clean-up of the old lock."""
    lease, taken = gr.acquire(timeout_s=0, lockdir=lockdir), []
    delete = gr.shutil.rmtree

    def slow(path, **kwargs):
        taken.append(gr.acquire(timeout_s=0, lockdir=lockdir))
        delete(path, **kwargs)

    monkeypatch.setattr(gr.shutil, "rmtree", slow)
    lease.release()
    monkeypatch.setattr(gr.shutil, "rmtree", delete)
    assert gr.read_owner(lockdir) == (os.getpid(), taken[0].token)
    assert len(taken) == 1
    taken[0].release()
    assert not list(tmp_path.iterdir()), "the clean-up left something behind"


def test_a_reclaim_never_deletes_a_lock_taken_in_the_meantime(lockdir, monkeypatch):
    """Two programs wait for the lock of a crashed run. The other one reclaims
    it and takes the lease while this one is still asking whether the crashed
    pid is alive. This one now has to wait, not to delete a living lease."""
    _stale(lockdir)
    alive, other = gr._pid_alive, []

    def slow(pid):
        if pid == DEAD_PID and not other:
            gr.shutil.rmtree(lockdir)
            other.append(gr.acquire(timeout_s=0, lockdir=lockdir))
            return False
        return alive(pid)

    monkeypatch.setattr(gr, "_pid_alive", slow)
    with pytest.raises(gr.LeaseTimeout):
        gr.acquire(timeout_s=0.1, poll_s=0.02, lockdir=lockdir)
    assert gr.read_owner(lockdir) == (os.getpid(), other[0].token)
    other[0].release()
    assert not gr.is_held(lockdir)


def test_a_lease_in_use_is_never_taken_over_by_its_own_process(lockdir):
    lease = gr.acquire(timeout_s=0, lockdir=lockdir)
    with pytest.raises(gr.LeaseTimeout):
        gr.acquire(timeout_s=0.1, poll_s=0.02, lockdir=lockdir)
    assert gr.read_owner(lockdir) == (os.getpid(), lease.token)
    lease.release()
