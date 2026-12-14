"""Tests for ``lrekit.service._proc``: liveness, zombies, groups, trees, footprint, kill order.

Every child here is a tiny ``/bin/sh`` or ``sleep`` process started in its own
session and SIGKILLed in a ``finally``, so nothing outlives the test.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from lrekit.service import _proc

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process model")


def _wait_for(pred, timeout_s: float = 5.0, poll_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(poll_s)
    return pred()


def _spawn_tree() -> subprocess.Popen:
    """A session leader shell with two ``sleep`` children (a three-process group)."""

    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 60 & sleep 60 & wait"],
                            start_new_session=True, stdin=subprocess.DEVNULL)
    assert _wait_for(lambda: len(_proc.tree_pids(proc.pid)) >= 3)
    return proc


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # macOS answers EPERM for a group that holds only zombies
    proc.wait(10)


def test_pid_alive_self_pgid_and_missing():
    assert _proc.pid_alive(os.getpid())
    assert _proc.pid_alive(os.getpid(), pgid=os.getpgid(0))
    assert not _proc.pid_alive(os.getpid(), pgid=os.getpgid(0) + 1_000_000)
    assert not _proc.pid_alive(0)
    assert not _proc.pid_alive(-5)
    # A pid that does not exist (pid_max on both platforms is far below this).
    assert not _proc.pid_alive(99_999_999)


def test_a_zombie_counts_as_dead_and_is_not_a_group_member():
    proc = subprocess.Popen(["/usr/bin/true"], stdin=subprocess.DEVNULL)
    try:
        # Not reaped yet: the child is a zombie once it has exited.
        assert _wait_for(lambda: not _proc.pid_alive(proc.pid))
        os.kill(proc.pid, 0)  # still in the process table
        assert proc.pid not in _proc.group_pids(os.getpgid(0))
    finally:
        proc.wait(10)


def test_group_and_tree_of_a_session_leader():
    proc = _spawn_tree()
    try:
        tree = _proc.tree_pids(proc.pid)
        assert tree[0] == proc.pid and len(tree) == 3
        group = _proc.group_pids(proc.pid)
        assert group == sorted(tree)
        assert _proc.pid_alive(proc.pid, pgid=proc.pid)
        assert _proc.tree_footprint_bytes(proc.pid) >= _proc.footprint_bytes(proc.pid) > 0
    finally:
        _kill_group(proc)
    assert _wait_for(lambda: _proc.group_pids(proc.pid) == [])
    assert not _proc.pid_alive(proc.pid)


def test_kill_tree_signals_deepest_first_and_skips_the_caller():
    proc = _spawn_tree()
    try:
        children = [p for p in _proc.tree_pids(proc.pid) if p != proc.pid]
        signalled = _proc.kill_tree(proc.pid, signal.SIGKILL)
        assert signalled[-1] == proc.pid
        assert sorted(signalled[:-1]) == sorted(children)
        assert os.getpid() not in _proc.kill_tree(os.getpid(), 0)
    finally:
        _kill_group(proc)
    assert _wait_for(lambda: _proc.group_pids(proc.pid) == [])


def test_vanished_pids_degrade_quietly():
    assert _proc.footprint_bytes(99_999_999) == 0
    assert _proc.tree_pids(99_999_999) == [99_999_999]
    assert _proc.group_pids(99_999_999) == []
    assert _proc.kill_tree(99_999_999, 0) == []


def test_self_footprint_is_plausible():
    fp = _proc.footprint_bytes(os.getpid())
    assert 1 << 20 < fp < 64 << 30


def test_linux_stat_parser_handles_odd_comm_names():
    row = _proc._parse_linux_stat(42, "42 (we ird) ) name) Z 7 9 9 0 -1")
    assert row == _proc.ProcInfo(pid=42, ppid=7, pgid=9, zombie=True)
    assert _proc._parse_linux_stat(1, "garbage") is None


# --------------------------------------------------------------------------- #
# process identity (review 2026-12-13: pid reuse, reboots)                      #
# --------------------------------------------------------------------------- #

def test_process_start_names_one_incarnation():
    mine = _proc.process_start(os.getpid())
    assert mine and mine == _proc.process_start(os.getpid())
    assert _proc.process_start(1)                      # another user's process (launchd/init)
    assert _proc.process_start(99_999_999) is None
    assert _proc.process_start(0) is None and _proc.process_start(-3) is None
    other = subprocess.Popen(["sleep", "30"], start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        theirs = _proc.process_start(other.pid)
        assert theirs and theirs != mine
        assert _proc.same_process(other.pid, theirs)
        assert _proc.same_process(other.pid, theirs, pgid=other.pid)
        assert not _proc.same_process(other.pid, theirs, pgid=other.pid + 1)
        assert not _proc.same_process(other.pid, mine)   # a reused pid has another token
        assert not _proc.same_process(other.pid, None)   # no token: never confirmed
    finally:
        _kill_group(other)
    assert not _proc.same_process(other.pid, theirs)     # gone


def test_a_zombie_keeps_its_token_but_is_not_the_same_live_process():
    proc = subprocess.Popen(["/usr/bin/true"], stdin=subprocess.DEVNULL)
    try:
        token = _proc.process_start(proc.pid)
        assert token
        assert _wait_for(lambda: not _proc.pid_alive(proc.pid))   # exited, not reaped
        assert not _proc.same_process(proc.pid, token)
    finally:
        proc.wait(10)


def test_boot_time_is_in_the_past():
    booted = _proc.boot_time()
    assert booted is not None and 0 < booted < time.time()
    # this process started after the boot
    token = _proc.process_start(os.getpid())
    if token.startswith("darwin:"):
        assert float(token.split(":", 1)[1]) >= booted
