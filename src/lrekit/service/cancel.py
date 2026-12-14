"""Cancellation: the ``CANCEL`` request file and the job host's interrupt handlers (plan §1.6).

A cancel is always *requested* by writing ``<run_dir>/CANCEL`` (a
:class:`CancelRequest`), so it works the same for a local worker and a Slurm
job on NFS, and so whoever finalises the run later can tell why it stopped.
A hard cancel additionally signals the process group (SIGTERM to the
supervisor and the job host; the supervisor escalates to SIGKILL of the job
host after ``kill_grace_s``; Slurm: ``scancel``/KillWait).  Who writes the
file: ``api.cancel`` (reason ``user``), the worker's supervisor on a resource
breach (``memory``/``walltime``) or when the submitting process it is tied to
has died (``submitter_lost``).  The supervisor also escalates a soft cancel
the job host has not honoured within ``worker.SOFT_CANCEL_ESCALATE_S`` (one
long native call) to a hard one, keeping the first request's reason.

How a cancel reaches the unmodified runner (zero runner edits).  The runner
never calls :meth:`CancelToken.check`, so the job host must interrupt its main
thread.  Verified on ``.venv-jax`` Python 3.12.14 (``tests/service`` pins it):

* ``_thread.interrupt_main()`` does *not* work: it runs the Python handler
  installed for SIGINT, so with a flag-setting handler nothing is raised, and
  a worker started from a backgrounded parent (``uvicorn &``, ``nohup``, a
  non-interactive shell job) inherits ``SIGINT = SIG_IGN``, in which case it
  does nothing at all;
* what works: a dedicated **SIGUSR1** handler that *raises*
  :class:`CancelledError`, triggered from the watcher thread with
  ``signal.pthread_kill(main_thread_ident, SIGUSR1)``.  It fires at the next
  bytecode boundary of the main thread, interrupts ``time.sleep`` and other
  blocking waits (PEP 475 re-raises the handler's exception), does not depend
  on the SIGINT disposition, and propagates through ``except Exception``.
  It cannot interrupt one long native call (an XLA execution, an OCCT
  boolean); it fires when that call returns.  That is what "cancelled at a
  boundary" means in the M1 acceptance;
* ``src/lrekit`` (outside ``service``) has no ``except BaseException`` or
  bare ``except:`` at 391385c, so nothing in the runner's call path can
  swallow a :class:`CancelledError` (a static test keeps it that way).

Three ways a cancel becomes a :class:`CancelledError` in the job host:

1. **cooperative, at a stage boundary** -- the banner bridge calls
   :meth:`CancelToken.check` right after it emits ``stage_started`` for a new
   banner, inside the runner's own ``print`` call (main thread only).  This
   needs no signal and no runner edit, and it is deterministic: a ``CANCEL``
   file present when the next banner prints raises there;
2. **asynchronous, mid-stage** -- while :meth:`CancelToken.arm` is active, the
   watcher thread sees ``CANCEL`` within ``poll_s`` and interrupts the main
   thread with SIGUSR1 (above);
3. **SIGTERM** -- a hard cancel, Slurm, or an outside kill.  While armed the
   first SIGTERM raises at once; otherwise (:meth:`CancelToken.install_sigterm_handler`)
   it only sets a flag that the next :meth:`~CancelToken.check` raises.  A
   second SIGTERM always kills the process.

An asynchronous raise can land between any two bytecodes.  Code that must not
be torn -- one ``events.jsonl`` append, one banner transition -- runs inside
:class:`critical_section`, which defers such a raise to the end of the block.

Standard library only.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping

from lrekit.service._io import (
    atomic_write_json,
    check_choice,
    check_document,
    check_timestamp,
    dataclass_to_dict,
    locked,
    utc_now_iso,
)
from lrekit.service.store import CANCEL_FILENAME, LOCK_FILENAME

__all__ = [
    "CANCEL_FILENAME",
    "CANCEL_POLL_S",
    "CANCEL_REASONS",
    "CANCEL_REQUESTERS",
    "CANCEL_TRIGGERS",
    "CancelRequest",
    "CancelToken",
    "CancelledError",
    "critical_section",
    "start_helper_thread",
]

#: Default interval of the job host's ``CANCEL`` watcher (plan §1.6; part of
#: the < 5 s M1 cancel budget).
CANCEL_POLL_S = 0.25

#: Why a cancel was requested (``CancelRequest.reason``).  ``user`` ends the
#: run ``cancelled``; the others end it ``failed`` with the request's detail,
#: because the run did not finish for a reason the user did not choose.
CANCEL_REASONS: tuple[str, ...] = ("user", "memory", "walltime", "submitter_lost")

#: Who wrote the request.
CANCEL_REQUESTERS: tuple[str, ...] = ("api", "supervisor", "backend")

#: How the cancel reached the job host: the ``CANCEL`` file (soft; the watcher
#: thread raises via SIGUSR1), SIGTERM (hard cancel, Slurm, or an outside
#: kill), or SIGINT (a foreground debugging session only; a backgrounded
#: worker inherits ``SIG_IGN`` and the handler is then not installed).
CANCEL_TRIGGERS: tuple[str, ...] = ("cancel_file", "sigterm", "sigint")


@dataclass(frozen=True)
class CancelRequest:
    """Contents of ``<run_dir>/CANCEL`` (JSON, written atomically).

    * ``requested_at`` -- ISO-8601 UTC time of the first request.
    * ``hard`` -- a hard cancel was requested (signals follow the file).
    * ``reason`` -- one of :data:`CANCEL_REASONS`.
    * ``detail`` -- the message a ``failed`` run carries, e.g. ``"memory
      limit 6 GB exceeded (footprint 6.4 GB) in S11.regen_cad"``; required
      for every reason except ``user``.
    * ``requested_by`` -- one of :data:`CANCEL_REQUESTERS`.

    Requests only escalate: a later request may turn ``hard`` on, but the
    first request's ``reason``/``detail``/``requested_at`` are kept (a user
    cancel followed by a memory breach while finishing stays a cancel).
    """

    requested_at: str
    hard: bool = False
    reason: str = "user"
    detail: str | None = None
    requested_by: str = "api"

    def __post_init__(self) -> None:
        check_timestamp(self.requested_at, "CancelRequest.requested_at")
        if self.requested_at is None:
            raise ValueError("CancelRequest.requested_at is required")
        if not isinstance(self.hard, bool):
            raise ValueError("CancelRequest.hard must be a bool")
        check_choice(self.reason, CANCEL_REASONS, "CancelRequest.reason")
        check_choice(self.requested_by, CANCEL_REQUESTERS, "CancelRequest.requested_by")
        if self.detail is not None and (not isinstance(self.detail, str) or not self.detail):
            raise ValueError("CancelRequest.detail must be a non-empty string or None")
        if self.reason != "user" and self.detail is None:
            raise ValueError(f"a {self.reason!r} cancel must carry a detail message")

    def run_outcome(self) -> tuple[str, str | None]:
        """``(run_status, error)`` a run stopped by this request ends with.

        ``user`` -> ``("cancelled", None)``; any other reason ->
        ``("failed", detail)``.  Used by the supervisor's finalisation and by
        ``api.status``'s lost-worker path, so both end a run the same way.
        """

        if self.reason == "user":
            return "cancelled", None
        return "failed", self.detail

    def escalate(self, *, hard: bool) -> CancelRequest:
        """The request after another one arrives: ``hard`` may only turn on."""

        if hard and not self.hard:
            return CancelRequest(self.requested_at, True, self.reason, self.detail, self.requested_by)
        return self

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> CancelRequest:
        return cls(**check_document(cls, doc))


class CancelledError(BaseException):
    """Raised in the job host's main thread once a cancel reached it.

    Attributes: ``trigger`` (one of :data:`CANCEL_TRIGGERS`), ``stage`` (the
    stage id in flight, or ``None``) and ``reason`` (the ``CANCEL`` file's
    reason when one existed, else ``None``).  It derives from
    ``BaseException`` on purpose: the runner wraps optional work in ``except
    Exception`` (figures, pump visualisation, CAD notes), and a cancellation
    must not be swallowed as one more "skipped" warning.  This mirrors
    ``KeyboardInterrupt``.  ``legacy.run_legacy`` converts it into
    ``LegacyOutcome(cancelled=True, cancel_trigger=...)``.
    """

    def __init__(self, trigger: str = "cancel_file", stage: str | None = None,
                 reason: str | None = None) -> None:
        if trigger not in CANCEL_TRIGGERS:
            raise ValueError(f"unknown cancel trigger {trigger!r}")
        if reason is not None and reason not in CANCEL_REASONS:
            raise ValueError(f"unknown cancel reason {reason!r}")
        self.trigger = trigger
        self.stage = stage
        self.reason = reason
        super().__init__(f"run cancelled ({trigger}" + (f", {reason}" if reason else "") + ")"
                         + (f" during {stage}" if stage else ""))


# --------------------------------------------------------------------------- #
# Deferral of asynchronous raises, helper threads                               #
# --------------------------------------------------------------------------- #

class _Deferral:
    """Main-thread state of :class:`critical_section` (handlers run in the main thread)."""

    depth = 0
    pending: BaseException | None = None


_DEFERRAL = _Deferral()


def _on_main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


class critical_section:
    """Defer an asynchronous :class:`CancelledError` to the end of the block.

    ``with critical_section(): ...`` -- the job host's signal handlers raise
    between two bytecodes of the main thread.  Inside this block they record
    the exception instead, and it is raised when the outermost block exits
    (also when another exception is already propagating: a cancel is never
    lost).  ``EventSink.emit`` and the banner bridge's line processing use it
    so that a cancel never leaves a half-written event, a ``stage_finished``
    without its ``stage_started``, or a sequence number used twice.

    Re-entrant (nesting counts depth).  In any thread other than the main
    thread it does nothing: asynchronous raises only ever land on the main
    thread.  Cooperative raises (:meth:`CancelToken.check`) are not deferred.
    """

    __slots__ = ("_active",)

    def __init__(self) -> None:
        self._active = False

    def __enter__(self) -> critical_section:
        if _on_main_thread():
            self._active = True
            _DEFERRAL.depth += 1
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if not self._active:
            return False
        self._active = False
        _DEFERRAL.depth -= 1
        if _DEFERRAL.depth == 0 and _DEFERRAL.pending is not None:
            pending, _DEFERRAL.pending = _DEFERRAL.pending, None
            raise pending
        return False


def _raise_or_defer(exc: BaseException) -> None:
    """Raise *exc* now, or keep it for the end of the current critical section."""

    if _DEFERRAL.depth > 0:
        if _DEFERRAL.pending is None:
            _DEFERRAL.pending = exc
        return
    raise exc


#: Signals the job host's handlers react to.  Helper threads block them so
#: the kernel delivers process-directed signals to the main thread, whose
#: blocking calls (``time.sleep``, ``select``) are then interrupted at once;
#: a signal delivered to another thread would leave a sleeping main thread
#: asleep until its call returned.
_ASYNC_SIGNALS = frozenset({signal.SIGTERM, signal.SIGINT, signal.SIGUSR1})


def start_helper_thread(target: Callable[..., Any], *, name: str, args: tuple[Any, ...] = (),
                        kwargs: Mapping[str, Any] | None = None) -> threading.Thread:
    """Start a daemon thread that blocks :data:`_ASYNC_SIGNALS` for itself.

    Used for the cancel watcher, the banner bridge's native-output tail and
    the heartbeat.  Threads created by native libraries (XLA, OCCT) are not
    covered; that only costs latency, never correctness.
    """

    def run() -> None:
        try:
            signal.pthread_sigmask(signal.SIG_BLOCK, _ASYNC_SIGNALS)
        except (AttributeError, OSError, ValueError):  # pragma: no cover - non-POSIX
            pass
        target(*args, **dict(kwargs or {}))

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread


def _mtime_iso(path: Path) -> str:
    try:
        stamp = os.stat(path).st_mtime
    except OSError:
        return utc_now_iso()
    return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# --------------------------------------------------------------------------- #
# CancelToken                                                                   #
# --------------------------------------------------------------------------- #

class CancelToken:
    """The ``CANCEL`` file of one run, and (in the job host) the interrupt handlers.

    Constructor: ``CancelToken(run_dir)``.  No side effects.

    Methods usable from any process:

    * ``read(*, strict=False) -> CancelRequest | None`` -- parse
      ``<run_dir>/CANCEL``.  A malformed or empty file (``touch CANCEL``
      from a shell is a valid way to cancel) counts as
      ``CancelRequest(<file mtime>, reason="user")``; with ``strict=True`` it
      raises ``ValueError`` instead, so whoever finalises the run can report
      it in the run's warnings.
    * ``request(*, hard=False, reason="user", detail=None,
      requested_by="api", lock=True) -> CancelRequest`` -- create or
      escalate the file atomically (``_io.atomic_write_json``) under
      ``_io.locked(<run_dir>/.lock)`` so concurrent requesters cannot lose an
      escalation; returns the request now on disk.  Idempotent.  Pass
      ``lock=False`` only when the caller already holds the run lock
      (``_io.locked`` is not re-entrant).  Invalid arguments raise
      ``ValueError`` before anything is written.
    * ``cancelled`` property -- the file exists.
    * ``check(stage=None) -> None`` -- raise ``CancelledError(trigger, stage,
      reason)`` if a SIGTERM/SIGINT arrived while the handlers were only
      recording (trigger ``sigterm``/``sigint``), or if the file exists
      (trigger ``cancel_file``).  Raises every time it is called while
      cancelled.  Cheap (one ``stat``).  Called by the banner bridge at
      every stage boundary (zero runner edits), and from M4 by stage units
      and host-side loops (channel-height steps, throttle points, MDO
      multistarts, per-part CAD, array members), never inside JAX-traced code.

    Job host only (main thread; ``RuntimeError`` elsewhere):

    * ``install_sigterm_handler()`` -- install the *recording* SIGTERM
      handler: the first SIGTERM sets the flag :meth:`check` raises on; a
      second restores ``SIG_DFL`` and re-delivers itself, so the process
      dies and the supervisor finalises.  Call it first thing in the job
      host, so a SIGTERM during start-up (JAX import) is not lost.  Returns
      the previous handler.
    * ``arm(*, current_stage: Callable[[], str | None], on_request:
      Callable[[CancelRequest, str], None], poll_s=CANCEL_POLL_S) ->
      ContextManager`` -- for the duration of the ``with`` body:

      - SIGUSR1 -> raise ``CancelledError("cancel_file", current_stage(),
        reason)`` (or the recorded signal trigger, see below), at most once
        per arming;
      - first SIGTERM -> raise ``CancelledError("sigterm", current_stage(),
        reason-or-None)``; a second SIGTERM kills the process as above;
      - SIGINT -> raise ``CancelledError("sigint", ...)`` **only** if the
        inherited disposition is not ``SIG_IGN`` (or a C-level handler);
      - a daemon watcher thread polls the file every *poll_s*.  On first
        sight it calls ``on_request(request, "cancel_file")`` (the worker
        emits ``cancel_requested`` there, from the thread) and then
        ``signal.pthread_kill(main_ident, SIGUSR1)``, once, unless a
        :class:`CancelledError` was already raised (by :meth:`check` at a
        boundary).  A SIGTERM recorded before arming is delivered the same
        way within *poll_s* of entering the body.

      Handlers never emit events, take locks or do I/O: a handler runs
      between two bytecodes of the main thread, possibly while it holds the
      ``EventSink`` lock.  The reason they report is the one the watcher (or
      :meth:`read`) last parsed, possibly ``None`` for a hard cancel whose
      file the watcher has not polled yet; the supervisor reads the file
      anyway.  Inside a :class:`critical_section` the raise is deferred to
      the end of that block.

      On exit (normal or by exception) the context calls :meth:`disarm`.

    * ``disarm()`` -- idempotent: SIGUSR1 -> ``SIG_IGN`` (not ``SIG_DFL``,
      whose default action would kill the process if the watcher races),
      SIGTERM -> the recording handler, SIGINT -> its previous handler; stop
      and join the watcher; then, if the file exists and ``on_request`` was
      not called yet (the boundary check, or a hard cancel's SIGTERM, beat
      the watcher's poll), call it now -- with trigger ``"sigterm"`` when a
      SIGTERM arrived, else ``"cancel_file"`` -- so ``cancel_requested`` is
      always emitted for a file request.  Disarming happens before the job host writes
      ``outcome.json``, so a late signal cannot interrupt that write.
      A SIGUSR1 can land at the very first bytecode of the context's
      ``__exit__``; the resulting :class:`CancelledError` then escapes the
      ``with`` before :meth:`disarm` ran, so callers that catch it
      (``legacy.run_legacy``'s outer ``except CancelledError``) must call
      :meth:`disarm` again in a ``finally``.

    Errors: ``OSError`` from ``request`` propagates; ``arm`` raises
    ``RuntimeError`` outside the main thread or when already armed.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / CANCEL_FILENAME
        self._lock_path = self.run_dir / LOCK_FILENAME
        # Bookkeeping shared by the watcher and the main thread.  Plain
        # attribute reads/writes only in signal handlers (no locks there).
        self._state_lock = threading.Lock()
        self._last_request: CancelRequest | None = None
        self._pending_trigger: str | None = None
        self._delivered = False
        self._kill_sent = False
        self._notified = False
        self._sigterm_count = 0
        self._armed = False
        self._installed = False
        self._current_stage: Callable[[], str | None] | None = None
        self._on_request: Callable[[CancelRequest, str], None] | None = None
        self._previous_sigint: Any = None
        self._sigint_installed = False
        self._watcher: threading.Thread | None = None
        self._watcher_stop: threading.Event | None = None

    # ------------------------------------------------------------------ #
    # any process                                                          #
    # ------------------------------------------------------------------ #

    def read(self, *, strict: bool = False) -> CancelRequest | None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            request = CancelRequest.from_dict(json.loads(text))
        except (ValueError, TypeError) as exc:
            if strict:
                raise ValueError(f"malformed cancel request {self.path}: {exc}") from exc
            request = CancelRequest(_mtime_iso(self.path))
        self._last_request = request
        return request

    def request(self, *, hard: bool = False, reason: str = "user", detail: str | None = None,
                requested_by: str = "api", lock: bool = True) -> CancelRequest:
        candidate = CancelRequest(utc_now_iso(), hard, reason, detail, requested_by)
        if not lock:
            return self._request_locked(candidate)
        with locked(self._lock_path):
            return self._request_locked(candidate)

    def _request_locked(self, candidate: CancelRequest) -> CancelRequest:
        malformed = False
        try:
            existing = self.read(strict=True)
        except ValueError:
            existing = self.read()
            malformed = True
        if existing is None:
            result = candidate
        else:
            result = existing.escalate(hard=candidate.hard)
            if result is existing and not malformed:
                return existing
        atomic_write_json(self.path, result.to_dict())
        self._last_request = result
        return result

    @property
    def cancelled(self) -> bool:
        return os.path.exists(self.path)

    def check(self, stage: str | None = None) -> None:
        trigger = self._pending_trigger
        present = os.path.exists(self.path)
        if trigger is None and not present:
            return
        request = self.read() if present else self._last_request
        if trigger is None:
            if request is None:  # deleted between the stat and the read
                return
            trigger = "cancel_file"
        self._delivered = True
        raise CancelledError(trigger, stage, request.reason if request is not None else None)

    # ------------------------------------------------------------------ #
    # job host: signal handlers                                            #
    # ------------------------------------------------------------------ #

    def install_sigterm_handler(self) -> Any:
        if not _on_main_thread():
            raise RuntimeError("CancelToken.install_sigterm_handler must run in the main thread")
        return signal.signal(signal.SIGTERM, self._on_sigterm)

    def arm(self, *, current_stage: Callable[[], str | None],
            on_request: Callable[[CancelRequest, str], None],
            poll_s: float = CANCEL_POLL_S) -> ContextManager[None]:
        if not _on_main_thread():
            raise RuntimeError("CancelToken.arm must be called from the main thread")
        if self._installed:
            raise RuntimeError("CancelToken is already armed")
        if not poll_s > 0:
            raise ValueError(f"poll_s must be positive, got {poll_s!r}")
        return _Armed(self, current_stage, on_request, float(poll_s))

    def _arm(self, current_stage: Callable[[], str | None],
             on_request: Callable[[CancelRequest, str], None], poll_s: float) -> None:
        if self._installed:
            raise RuntimeError("CancelToken is already armed")
        self._current_stage = current_stage
        self._on_request = on_request
        self._delivered = False
        self._kill_sent = False
        signal.signal(signal.SIGUSR1, self._on_sigusr1)
        signal.signal(signal.SIGTERM, self._on_sigterm)
        previous = signal.getsignal(signal.SIGINT)
        self._previous_sigint = previous
        if previous is not None and previous is not signal.SIG_IGN:
            signal.signal(signal.SIGINT, self._on_sigint)
            self._sigint_installed = True
        self._installed = True
        self._armed = True
        stop = threading.Event()
        self._watcher_stop = stop
        try:
            self._watcher = start_helper_thread(
                self._watch, name="lrekit-cancel-watcher",
                args=(stop, poll_s, threading.main_thread().ident))
        except BaseException:  # __exit__ will not run if __enter__ fails: undo here
            self.disarm()
            raise

    def disarm(self) -> None:
        if not _on_main_thread():
            raise RuntimeError("CancelToken.disarm must run in the main thread")
        self._armed = False  # from here every handler only records
        try:
            if self._installed:
                signal.signal(signal.SIGUSR1, signal.SIG_IGN)
                signal.signal(signal.SIGTERM, self._on_sigterm)
                if self._sigint_installed:
                    signal.signal(signal.SIGINT, self._previous_sigint)
                    self._sigint_installed = False
                self._installed = False
        finally:
            stop, watcher = self._watcher_stop, self._watcher
            self._watcher_stop = self._watcher = None
            if stop is not None:
                stop.set()
            if watcher is not None and watcher is not threading.current_thread():
                watcher.join(timeout=5.0)
        if not self._notified and self._on_request is not None:
            request = self.read() if os.path.exists(self.path) else None
            if request is not None:
                # a hard cancel can reach the job host by SIGTERM before the
                # watcher polls the file; report how it actually arrived
                self._notify(request, self._pending_trigger or "cancel_file")

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        self._sigterm_count += 1
        if self._sigterm_count >= 2:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
            return
        if self._pending_trigger is None:
            self._pending_trigger = "sigterm"
        if self._armed:
            self._raise_async("sigterm")

    def _on_sigusr1(self, signum: int, frame: Any) -> None:
        if not self._armed or self._delivered:
            return
        self._raise_async(self._pending_trigger or "cancel_file")

    def _on_sigint(self, signum: int, frame: Any) -> None:
        if not self._armed:
            return
        if self._pending_trigger is None:
            self._pending_trigger = "sigint"
        self._raise_async("sigint")

    def _raise_async(self, trigger: str) -> None:
        stage: str | None = None
        if self._current_stage is not None:
            try:
                value = self._current_stage()
            except Exception:  # noqa: BLE001 - a reporting callback must not block the cancel
                value = None
            stage = value if isinstance(value, str) else None
        request = self._last_request
        exc = CancelledError(trigger, stage, request.reason if request is not None else None)
        self._delivered = True
        _raise_or_defer(exc)

    # ------------------------------------------------------------------ #
    # job host: watcher thread                                             #
    # ------------------------------------------------------------------ #

    def _watch(self, stop: threading.Event, poll_s: float, main_ident: int | None) -> None:
        while True:
            request = None
            try:
                if os.path.exists(self.path):
                    request = self.read()
            except OSError:
                request = None
            if request is not None:
                self._notify(request)
            due = request is not None or self._pending_trigger is not None
            if due and self._armed and not self._delivered and not self._kill_sent:
                self._kill_sent = True
                if main_ident is not None:
                    try:
                        signal.pthread_kill(main_ident, signal.SIGUSR1)
                    except (OSError, ValueError):  # pragma: no cover - main thread gone
                        pass
            if self._notified and (self._kill_sent or self._delivered):
                return
            if stop.wait(poll_s):
                return

    def _notify(self, request: CancelRequest, trigger: str = "cancel_file") -> None:
        """Call ``on_request`` once per token (from the watcher, or from ``disarm``)."""

        with self._state_lock:
            if self._notified:
                return
            self._notified = True
        callback = self._on_request
        if callback is None:
            return
        try:
            callback(request, trigger)
        except Exception:  # noqa: BLE001 - reporting must not stop the cancel itself
            traceback.print_exc(file=sys.stderr)


class _Armed:
    """Context manager returned by :meth:`CancelToken.arm`."""

    def __init__(self, token: CancelToken, current_stage: Callable[[], str | None],
                 on_request: Callable[[CancelRequest, str], None], poll_s: float) -> None:
        self._token = token
        self._args = (current_stage, on_request, poll_s)

    def __enter__(self) -> None:
        self._token._arm(*self._args)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._token.disarm()
        return False
