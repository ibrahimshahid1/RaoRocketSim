"""CancelToken behaviour (IBR-50, plan §1.6): the CANCEL file, check(), and the armed handlers.

Fast and runner-free.  Signal tests run in the pytest main thread with every
touched disposition restored afterwards; the one that must kill a process
(the second SIGTERM) runs in a child.  Timing bounds are generous because
other agents share this machine; the M1 budget they protect is < 5 s.
"""

from __future__ import annotations

import inspect
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import lrekit
from lrekit.service import cancel as cancel_module
from lrekit.service._io import locked
from lrekit.service.cancel import (
    CancelRequest,
    CancelToken,
    CancelledError,
    critical_section,
)

SRC = Path(lrekit.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def restore_signals():
    """Every test leaves SIGUSR1/SIGTERM/SIGINT and the deferral state as it found them."""

    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        if handler is not None:
            signal.signal(sig, handler)
    cancel_module._DEFERRAL.depth = 0
    cancel_module._DEFERRAL.pending = None


def _busy_until_cancelled(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pass


def _request_later(token: CancelToken, delay: float, stamp: list[float], **kwargs) -> threading.Timer:
    def fire() -> None:
        token.request(**kwargs)
        stamp.append(time.monotonic())

    timer = threading.Timer(delay, fire)
    timer.start()
    return timer


# --------------------------------------------------------------------------- #
# CANCEL file                                                                   #
# --------------------------------------------------------------------------- #

def test_read_absent_valid_and_malformed(tmp_path):
    token = CancelToken(tmp_path)
    assert token.read() is None and not token.cancelled
    (tmp_path / "CANCEL").write_text("", encoding="utf-8")  # `touch CANCEL` from a shell
    request = token.read()
    assert request is not None and request.reason == "user" and request.hard is False
    assert request.requested_at.endswith("Z")
    with pytest.raises(ValueError, match="malformed cancel request"):
        token.read(strict=True)
    (tmp_path / "CANCEL").write_text(json.dumps(
        CancelRequest("2026-12-12T15:30:12.000000Z", True, "memory", "memory limit 6 GB exceeded",
                      "supervisor").to_dict()), encoding="utf-8")
    request = token.read(strict=True)
    assert (request.hard, request.reason, request.requested_by) == (True, "memory", "supervisor")
    assert token.cancelled


def test_request_creates_escalates_and_keeps_the_first_reason(tmp_path):
    token = CancelToken(tmp_path)
    first = token.request()
    assert first.reason == "user" and not first.hard
    on_disk = json.loads((tmp_path / "CANCEL").read_text(encoding="utf-8"))
    assert CancelRequest.from_dict(on_disk) == first
    assert token.request() == first  # idempotent
    later = token.request(hard=True, reason="memory", detail="memory limit 6 GB exceeded",
                          requested_by="supervisor")
    assert later.hard and later.reason == "user" and later.requested_at == first.requested_at
    assert token.read() == later
    assert token.request(hard=False) == later  # never de-escalates


def test_request_on_a_malformed_file_rewrites_a_valid_one(tmp_path):
    (tmp_path / "CANCEL").write_text("{", encoding="utf-8")
    token = CancelToken(tmp_path)
    request = token.request(hard=True)
    assert request.hard and request.reason == "user"
    assert token.read(strict=True) == request


def test_request_validates_before_writing(tmp_path):
    token = CancelToken(tmp_path)
    with pytest.raises(ValueError):
        token.request(reason="bored")
    with pytest.raises(ValueError):
        token.request(reason="walltime")  # detail required
    assert not (tmp_path / "CANCEL").exists()


def test_request_without_lock_inside_a_held_run_lock(tmp_path):
    token = CancelToken(tmp_path)
    with locked(tmp_path / ".lock", timeout_s=2.0):
        request = token.request(hard=True, lock=False)
    assert token.read() == request


def test_concurrent_requests_never_lose_an_escalation(tmp_path):
    token = CancelToken(tmp_path)
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def requester(index: int) -> None:
        try:
            barrier.wait()
            CancelToken(tmp_path).request(hard=index % 4 == 3)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=requester, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    final = token.read(strict=True)
    assert final.hard is True and final.reason == "user"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".lock", "CANCEL"]  # no temp files left


def test_check_raises_with_stage_and_reason_every_time(tmp_path):
    token = CancelToken(tmp_path)
    token.check("S05.contour")  # no file: no-op
    token.request(hard=True, reason="walltime", detail="walltime limit 60 s exceeded in S05.contour",
                  requested_by="supervisor")
    for _ in range(2):
        with pytest.raises(CancelledError) as info:
            token.check("S05.contour")
        assert (info.value.trigger, info.value.stage, info.value.reason) == (
            "cancel_file", "S05.contour", "walltime")


def test_check_is_cheap(tmp_path):
    token = CancelToken(tmp_path)
    started = time.perf_counter()
    for _ in range(1000):
        token.check("S05.contour")
    assert (time.perf_counter() - started) / 1000 < 0.002  # one stat, well under 2 ms


# --------------------------------------------------------------------------- #
# SIGTERM recording                                                             #
# --------------------------------------------------------------------------- #

def test_recorded_sigterm_makes_check_raise(tmp_path):
    token = CancelToken(tmp_path)
    token.install_sigterm_handler()
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.05)  # the handler records; nothing is raised while not armed
    with pytest.raises(CancelledError) as info:
        token.check("S07.cooling")
    assert (info.value.trigger, info.value.stage, info.value.reason) == ("sigterm", "S07.cooling", None)


_SECOND_SIGTERM = textwrap.dedent("""
    import os, signal, sys, time
    from lrekit.service.cancel import CancelToken
    token = CancelToken(sys.argv[1])
    token.install_sigterm_handler()
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.05)
    print("survived the first", flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(2.0)
    print("survived the second", flush=True)
""")


def test_second_sigterm_kills_the_job_host(tmp_path):
    result = subprocess.run(
        [sys.executable, "-s", "-c", _SECOND_SIGTERM, str(tmp_path)], capture_output=True,
        text=True, timeout=60, cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(SRC)})
    assert "survived the first" in result.stdout
    assert "survived the second" not in result.stdout
    assert result.returncode == -signal.SIGTERM, result.stderr[-2000:]


# --------------------------------------------------------------------------- #
# arm(): watcher + SIGUSR1                                                      #
# --------------------------------------------------------------------------- #

def test_arm_interrupts_a_busy_main_thread_soon_after_the_file_appears(tmp_path):
    token = CancelToken(tmp_path)
    calls: list[tuple[CancelRequest, str]] = []
    stamp: list[float] = []
    timer = _request_later(token, 0.1, stamp)
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: "S05.contour",
                       on_request=lambda r, t: calls.append((r, t)), poll_s=0.05):
            _busy_until_cancelled(10.0)
    raised = time.monotonic()
    timer.join()
    assert (info.value.trigger, info.value.stage, info.value.reason) == (
        "cancel_file", "S05.contour", "user")
    assert raised - stamp[0] < 1.0
    assert len(calls) == 1 and calls[0][1] == "cancel_file" and calls[0][0] == token.read()
    # disarmed: a late SIGUSR1 is ignored, SIGTERM only records, no watcher left
    assert signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN
    assert signal.getsignal(signal.SIGTERM) == token._on_sigterm
    assert not any(t.name == "lrekit-cancel-watcher" for t in threading.enumerate())
    signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1)
    time.sleep(0.05)  # still alive, nothing raised


def test_arm_interrupts_sleep(tmp_path):
    token = CancelToken(tmp_path)
    stamp: list[float] = []
    timer = _request_later(token, 0.05, stamp)
    with pytest.raises(CancelledError):
        with token.arm(current_stage=lambda: None, on_request=lambda r, t: None, poll_s=0.05):
            time.sleep(10.0)
    assert time.monotonic() - stamp[0] < 1.0
    timer.join()


def test_arm_raises_on_the_first_sigterm(tmp_path):
    """An outside SIGTERM (no CANCEL file): raised at once, reason unknown."""

    token = CancelToken(tmp_path)
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: "S11.regen_cad", on_request=lambda r, t: None,
                       poll_s=5.0):
            assert signal.getsignal(signal.SIGTERM) == token._on_sigterm
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5.0)
    assert (info.value.trigger, info.value.stage, info.value.reason) == (
        "sigterm", "S11.regen_cad", None)


def test_sigterm_recorded_before_arming_is_delivered_after_arming(tmp_path):
    token = CancelToken(tmp_path)
    token.install_sigterm_handler()
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.05)
    started = time.monotonic()
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: "S02.resolve", on_request=lambda r, t: None,
                       poll_s=0.05):
            _busy_until_cancelled(10.0)
    assert info.value.trigger == "sigterm" and info.value.stage == "S02.resolve"
    assert time.monotonic() - started < 1.0


def test_sigint_is_left_alone_when_inherited_as_ignored(tmp_path):
    token = CancelToken(tmp_path)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with token.arm(current_stage=lambda: None, on_request=lambda r, t: None):
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def test_sigint_raises_when_not_ignored_and_is_restored(tmp_path):
    token = CancelToken(tmp_path)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: "S08.injector", on_request=lambda r, t: None):
            assert signal.getsignal(signal.SIGINT) == token._on_sigint  # never KeyboardInterrupt pytest
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5.0)
    assert (info.value.trigger, info.value.stage) == ("sigint", "S08.injector")
    assert signal.getsignal(signal.SIGINT) == signal.default_int_handler


def test_arm_refuses_other_threads_and_double_arming(tmp_path):
    token = CancelToken(tmp_path)
    errors: list[BaseException] = []

    def other() -> None:
        try:
            token.arm(current_stage=lambda: None, on_request=lambda r, t: None)
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert len(errors) == 1
    with token.arm(current_stage=lambda: None, on_request=lambda r, t: None):
        with pytest.raises(RuntimeError):
            token.arm(current_stage=lambda: None, on_request=lambda r, t: None)


def test_a_boundary_raise_suppresses_the_async_one(tmp_path):
    """check() raising first means no second CancelledError lands during the unwind."""

    token = CancelToken(tmp_path)
    calls: list[str] = []
    with token.arm(current_stage=lambda: "S07.cooling", on_request=lambda r, t: calls.append(t),
                   poll_s=0.05):
        token.request()
        with pytest.raises(CancelledError) as info:
            token.check("S07.cooling")
        assert info.value.trigger == "cancel_file"
        time.sleep(0.4)  # several watcher polls: no SIGUSR1 raise must arrive here
    assert calls == ["cancel_file"]


def test_disarm_reports_a_request_the_watcher_never_polled(tmp_path):
    token = CancelToken(tmp_path)
    calls: list[tuple[CancelRequest, str]] = []
    with pytest.raises(CancelledError):
        with token.arm(current_stage=lambda: None, on_request=lambda r, t: calls.append((r, t)),
                       poll_s=30.0):
            time.sleep(0.05)  # the watcher's first poll (no file) has happened
            token.request()
            token.check("S04.performance")
    assert len(calls) == 1 and calls[0][1] == "cancel_file"
    token.disarm()  # idempotent
    assert len(calls) == 1


def test_a_hard_cancel_that_beats_the_watcher_is_reported_as_sigterm(tmp_path):
    token = CancelToken(tmp_path)
    calls: list[tuple[CancelRequest, str]] = []
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: "S11.assembly",
                       on_request=lambda r, t: calls.append((r, t)), poll_s=30.0):
            time.sleep(0.05)  # the watcher's first poll (no file) has happened
            assert signal.getsignal(signal.SIGTERM) == token._on_sigterm
            token.request(hard=True)  # api.cancel(hard=True): the file, then the signal
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5.0)
    assert info.value.trigger == "sigterm"
    assert len(calls) == 1 and calls[0][0].hard and calls[0][1] == "sigterm"


def test_a_failing_on_request_does_not_stop_the_cancel(tmp_path, capsys):
    token = CancelToken(tmp_path)

    def broken(request, trigger):
        raise OSError("events.jsonl not writable")

    token.request()
    with pytest.raises(CancelledError):
        with token.arm(current_stage=lambda: None, on_request=broken, poll_s=0.05):
            _busy_until_cancelled(10.0)
    assert "events.jsonl not writable" in capsys.readouterr().err


def test_critical_section_defers_the_async_raise_to_its_end(tmp_path):
    token = CancelToken(tmp_path)
    inside_done = []
    with pytest.raises(CancelledError):
        with token.arm(current_stage=lambda: None, on_request=lambda r, t: None, poll_s=0.02):
            with critical_section():
                with critical_section():  # nesting: only the outermost exit raises
                    token.request()
                    deadline = time.monotonic() + 0.3  # the watcher's SIGUSR1 lands in here
                    while time.monotonic() < deadline:
                        pass
                inside_done.append("inner")
                time.sleep(0.05)
                inside_done.append("outer")
    assert inside_done == ["inner", "outer"]


def test_critical_section_is_inert_off_the_main_thread():
    seen = []

    def worker() -> None:
        with critical_section():
            seen.append(cancel_module._DEFERRAL.depth)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert seen == [0]


def test_signal_handlers_do_no_io_and_take_no_locks():
    """Static: a handler runs between two bytecodes, possibly while the sink lock is held."""

    forbidden = ("open(", ".read(", ".emit(", "_state_lock", "locked(", "print(", "write(")
    for name in ("_on_sigterm", "_on_sigusr1", "_on_sigint", "_raise_async"):
        source = inspect.getsource(getattr(CancelToken, name))
        assert not [word for word in forbidden if word in source], name
