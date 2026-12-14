"""Cancellation contract (IBR-50, plan §1.6; review of the M0 contracts).

Pins the Python behaviour the job host's cancel handlers rely on (a child
process with SIGINT inherited as ``SIG_IGN``, as under ``uvicorn &``), the
``CANCEL`` request file contract, and the static fact that nothing in the
runner's call path can swallow a ``BaseException``.  Fast: one short child
process, no runner.
"""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import lrekit
from lrekit.service.cancel import CANCEL_REASONS, CancelRequest, CancelledError

SRC = Path(lrekit.__file__).resolve().parent.parent
TS = "2026-12-12T15:30:12.123456Z"

_MECHANISM = textwrap.dedent(r"""
    import _thread, json, signal, sys, threading, time

    class Cancelled(BaseException):
        pass

    out = {"sigint_ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN}

    def busy(seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            pass

    # 1. interrupt_main with SIGINT ignored: nothing happens
    threading.Timer(0.05, _thread.interrupt_main).start()
    try:
        busy(0.4)
        out["interrupt_main_ignored"] = "nothing"
    except KeyboardInterrupt:
        out["interrupt_main_ignored"] = "KeyboardInterrupt"

    # 2. interrupt_main with a flag-only SIGINT handler: flag set, nothing raised
    flag = []
    signal.signal(signal.SIGINT, lambda s, f: flag.append(s))
    threading.Timer(0.05, _thread.interrupt_main).start()
    try:
        busy(0.4)
        out["interrupt_main_flag"] = "nothing" if flag else "no flag"
    except KeyboardInterrupt:
        out["interrupt_main_flag"] = "KeyboardInterrupt"

    # 3/4. SIGUSR1 handler that raises, delivered with pthread_kill from a thread
    def raiser(signum, frame):
        raise Cancelled()
    signal.signal(signal.SIGUSR1, raiser)
    ident = threading.main_thread().ident
    for case, body in (("busy", lambda: busy(5.0)), ("sleep", lambda: time.sleep(5.0))):
        threading.Timer(0.05, lambda: signal.pthread_kill(ident, signal.SIGUSR1)).start()
        t0 = time.time()
        try:
            try:
                body()
                out[case] = "not interrupted"
            except Exception:
                out[case] = "swallowed by except Exception"
        except Cancelled:
            out[case] = round(time.time() - t0, 3)
    print(json.dumps(out))
""")


def test_cancel_mechanism_works_when_sigint_is_ignored(tmp_path):
    """interrupt_main cannot stop the runner; SIGUSR1 + pthread_kill can (cancel.py docstring)."""

    script = tmp_path / "mechanism.py"
    script.write_text(_MECHANISM, encoding="utf-8")
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # inherited across exec
    try:
        result = subprocess.run([sys.executable, "-s", str(script)], capture_output=True,
                                text=True, timeout=60, cwd=str(tmp_path))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert result.returncode == 0, result.stderr[-2000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["sigint_ignored"] is True
    assert out["interrupt_main_ignored"] == "nothing"
    assert out["interrupt_main_flag"] == "nothing"
    for case in ("busy", "sleep"):
        assert isinstance(out[case], float) and out[case] < 1.0, out


def test_nothing_in_the_runner_path_catches_base_exception():
    """CancelledError derives from BaseException; a bare/BaseException catch would swallow it."""

    pattern = re.compile(r"^\s*except\s*(BaseException\b|\(\s*BaseException\b|:)", re.M)
    offenders = []
    for path in sorted((SRC / "lrekit").rglob("*.py")):
        if "service" in path.relative_to(SRC / "lrekit").parts:
            continue
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            line = path.read_text(encoding="utf-8")[:match.start()].count("\n") + 1
            offenders.append(f"{path.relative_to(SRC)}:{line}")
    assert offenders == []


def test_cancel_request_outcomes_and_escalation():
    user = CancelRequest(TS)
    assert user.run_outcome() == ("cancelled", None)
    memory = CancelRequest(TS, True, "memory", "memory limit 6 GB exceeded in S11.regen_cad",
                           "supervisor")
    assert memory.run_outcome() == ("failed", "memory limit 6 GB exceeded in S11.regen_cad")
    for reason in CANCEL_REASONS[1:]:
        assert CancelRequest(TS, reason=reason, detail="x").run_outcome() == ("failed", "x")
    hard = user.escalate(hard=True)
    assert hard.hard and hard.reason == "user" and hard.requested_at == TS
    assert hard.escalate(hard=False) is hard  # never de-escalates
    assert user.escalate(hard=False) is user


def test_cancelled_error_carries_trigger_stage_and_reason():
    exc = CancelledError("sigterm", "S05.contour", "user")
    assert (exc.trigger, exc.stage, exc.reason) == ("sigterm", "S05.contour", "user")
    assert isinstance(exc, BaseException) and not isinstance(exc, Exception)
    assert "S05.contour" in str(exc)
    with pytest.raises(ValueError):
        CancelledError("sigkill")
    with pytest.raises(ValueError):
        CancelledError("cancel_file", reason="bored")
