"""``python -m lrekit.service.worker <run_dir>``: the only thing a backend launches.

One job is one worker (plan §1.6 "Isolation"), because the runner and the
solver stack hold process-wide state: the propellant registry
``_REGISTERED``, Matplotlib's ``pyplot`` global, JAX x64, and the cwd-relative
``--out``/``repository_root``.  The worker has two roles:

* the **supervisor** -- ``python -s -m lrekit.service.worker <run_dir>``,
  what the backend starts.  Standard library only; it never imports the
  runner, JAX or NumPy.  It owns the run's lifecycle: the queued -> running
  transition, resource enforcement, cancellation escalation, and the final
  manifest.  It is the **single writer of manifest.json** once launched;
* the **job host** -- ``python -s -m lrekit.service.worker --exec <run_dir>``,
  spawned by the supervisor (``subprocess``: spawn, never fork after
  importing JAX) in the *same* process group.  It imports the heavy stack,
  runs the job (M1: ``legacy.run_legacy``), writes ``events.jsonl`` and
  ``log.txt`` while it runs, and hands its observations to the supervisor
  in ``outcome.json``.  It never writes the manifest.

Why two processes (review of the M0 contracts, 2026-12-12):

* an OOM or SIGKILL of the process that runs the solver must still end the
  run ``failed`` with the stage it died in (plan §9 risk 4), and only a
  surviving process can write that manifest;
* memory and walltime cannot be enforced from a thread of the job host: the
  OCCT/pybind11 calls that blow past 7 GB in ``--regen-brep`` hold the GIL,
  so a monitor thread would be starved exactly when it matters;
* enforcement cannot live in the API process either: it may exit or restart
  while workers keep running (they are re-attached from the manifest);
* a backend kill (SIGTERM to the group) reaches the job host directly, and
  the supervisor finishes the record whether or not the job host complies.

Importing this module must stay cheap and side-effect free: the package walk
in ``tests/contracts/test_module_identity.py`` imports every module, and the
API process may import the exit-code constants.  Collaborators are reached
through their modules (``_events.EventSink``, ``_cancel.CancelToken`` ...)
at call time, so unit tests can substitute small fakes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

from lrekit.service import _io, _proc
from lrekit.service import cancel as _cancel
from lrekit.service import events as _events
from lrekit.service import legacy as _legacy
from lrekit.service import manifest as _manifest
from lrekit.service import provenance as _provenance
from lrekit.service import record as _record
from lrekit.service import store as _store
from lrekit.service import subassemblies as _subassemblies
from lrekit.service.backends.base import BACKEND_STATES
from lrekit.service.backends.local import JOB_HOST_EXTRA_KEY
from lrekit.service.legacy import LEGACY_RESEARCH_FLAGS, LegacyOutcome
from lrekit.service.record import BackendInfo, JobDocument, ProvenanceRef, RunRecordV2, StageRecord
from lrekit.service.stage_ids import LEGACY_RUNNER_STAGES

__all__ = [
    "EXIT_BLOCKED",
    "EXIT_CANCELLED",
    "EXIT_FAILED",
    "EXIT_INVALID_JOB",
    "EXIT_SUCCEEDED",
    "JAX_CACHE_DIRNAME",
    "JOB_HOST_FLAG",
    "MEMORY_FAST_FRACTION",
    "MEMORY_FAST_SAMPLE_S",
    "MEMORY_HARD_CEILING",
    "MEMORY_KILL_GRACE_S",
    "MONITOR_INTERVAL_S",
    "SOFT_CANCEL_ESCALATE_S",
    "SUPERVISOR_KILL_GRACE_S",
    "SUPERVISOR_WATCH_S",
    "WORKER_ENV",
    "execute",
    "main",
    "prepare_process",
    "supervise",
]

#: Supervisor exit statuses, one per final ``run_status``.  Informational
#: only: the manifest is authoritative; these let a backend tell "worker ran
#: and recorded an outcome" from "worker died" (any other status, or a
#: signal, with a non-terminal manifest = lost).
EXIT_SUCCEEDED = 0
EXIT_FAILED = 1
EXIT_INVALID_JOB = 2
EXIT_CANCELLED = 3
EXIT_BLOCKED = 4

_EXIT_BY_STATUS: dict[str, int] = {
    "succeeded": EXIT_SUCCEEDED,
    "failed": EXIT_FAILED,
    "cancelled": EXIT_CANCELLED,
    "blocked": EXIT_BLOCKED,
}

#: argv flag selecting the job-host role.
JOB_HOST_FLAG = "--exec"

#: Supervisor polling period for child exit, CANCEL, memory, walltime and the
#: tied submitter.  With the job host's 0.25 s CANCEL watcher this keeps a
#: soft cancel well inside the M1 budget of 5 s.
MONITOR_INTERVAL_S = 1.0

#: How long the supervisor waits for the job host after SIGTERM before it
#: SIGKILLs the job host's process tree (the backend's ``kill_grace_s``
#: overrides it through ``LREKIT_KILL_GRACE_S``).
SUPERVISOR_KILL_GRACE_S = 10.0

#: Kill grace after a *memory* breach (instead of the kill grace above): a
#: job host inside one long OCCT/XLA call cannot run its SIGTERM handler, and
#: its footprint keeps growing while the supervisor waits.  Long enough for a
#: job host in Python code to write ``outcome.json``.
MEMORY_KILL_GRACE_S = 2.0

#: Footprint, as a multiple of ``mem_gb``, at which the supervisor SIGKILLs
#: the job host tree at once, without waiting for any grace.
MEMORY_HARD_CEILING = 1.1

#: Memory sampling period once the footprint is above
#: ``MEMORY_FAST_FRACTION * mem_gb`` or a memory breach is being handled
#: (otherwise the monitor samples every :data:`MONITOR_INTERVAL_S`).  A
#: runaway that grows 0.5 GB/s is then caught within about 0.1 GB of the
#: hard ceiling.
MEMORY_FAST_SAMPLE_S = 0.25
MEMORY_FAST_FRACTION = 0.8

#: How often the job host checks that its supervisor is still its parent
#: (``execute``); when it is not, the job host kills itself and its
#: descendants, because nothing would enforce its limits or record its end.
SUPERVISOR_WATCH_S = 0.5

#: How long a soft cancel (``CANCEL`` file, ``hard=False``) may wait for the
#: job host to stop by itself before the supervisor escalates it to a hard
#: cancel (``supervise`` step 5).  Long enough for any boundary that Python
#: code reaches; short enough that a cancel cannot hang on one native call.
SOFT_CANCEL_ESCALATE_S = 30.0

#: ``<store>/jax_cache/<environment id hex>/``: JAX's persistent compilation
#: cache (plan §1.6 "Isolation"), one directory per installed environment
#: (``Provenance.environment_id``: Python, platform, arch, package versions,
#: env lock), not per ``software_id``.  JAX keys each entry on the compiled
#: computation and its own version, so two code versions can share a
#: directory safely, and an edit to the service or a doc no longer throws
#: the cache away.
JAX_CACHE_DIRNAME = "jax_cache"

#: ``jax_persistent_cache_min_compile_time_secs`` for the job host.  JAX's
#: default (1 s) caches nothing for the runner, whose many compilations are
#: each shorter than that (measured: an empty cache after a rao-bvp run).
JAX_CACHE_MIN_COMPILE_S = 0.0

#: Memory limits are GiB, like the shared ``heavy_run.py`` watchdog's ``--mem-gb``.
_GIB = 1024 ** 3

#: Environment the backend sets for the supervisor (values filled per run;
#: the job host inherits it): Agg backend (no display), no colour codes in
#: logs, unbuffered stdio so the banner bridge sees lines as printed, a
#: per-run Matplotlib cache, the kill grace, and -- only when the submitter
#: asked to tie the run to its own lifetime -- the pid to watch.  The job
#: host additionally gets ``LREKIT_EXPECTED_LREKIT_PATH`` and
#: ``LREKIT_SUPERVISOR_PID`` (its parent-death watch) from the supervisor.  ``LREKIT_REPO_ROOT`` is set for when ``lrekit.paths`` learns
#: to read it (needs a hook there; not read at 391385c).
WORKER_ENV: dict[str, str] = {
    "MPLBACKEND": "Agg",
    "NO_COLOR": "1",
    "PYTHONUNBUFFERED": "1",
    "MPLCONFIGDIR": "<run_dir>/.mpl",
    "LREKIT_REPO_ROOT": "<set per run>",
    "LREKIT_KILL_GRACE_S": "<backend kill_grace_s>",
    "LREKIT_TIE_TO_PID": "<only when manifest.backend.extra.tie_to_pid is set>",
}

_USAGE = ("usage: python -m lrekit.service.worker <absolute run_dir>\n"
          "       python -m lrekit.service.worker --exec <absolute run_dir>   (job host)")


# --------------------------------------------------------------------------- #
# Small helpers                                                                 #
# --------------------------------------------------------------------------- #

def _log(message: str) -> None:
    """One diagnostic line on stderr (``worker.stdio.log`` under a backend)."""

    print(f"[lrekit.worker {os.getpid()} {_io.utc_now_iso()}] {message}", file=sys.stderr, flush=True)


def _run_paths(run_dir: Path) -> _store.RunPaths:
    """``RunPaths`` for an absolute ``<store>/runs/<run_id>`` directory (``ValueError`` otherwise)."""

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        raise ValueError(f"the run directory must be an absolute path, got {run_dir}")
    if run_dir.parent.name != _store.RUNS_DIRNAME:
        raise ValueError(f"{run_dir} is not a <store>/{_store.RUNS_DIRNAME}/<run_id> directory")
    return _store.RunPaths(run_dir.parent.parent, run_dir.name)


def _job_host_command(run_dir: Path) -> list[str]:
    """argv of the job host (step 4); ``-s -P``, never ``-I`` (see ``backends/local.py``)."""

    return [sys.executable, *_proc.ISOLATION_FLAGS, "-m", "lrekit.service.worker", JOB_HOST_FLAG,
            str(run_dir)]


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ[name])
    except (KeyError, ValueError):
        return default
    return value if value >= 0.0 else default


def _merge(existing: Sequence[str], new: Sequence[str]) -> tuple[str, ...]:
    """*existing* followed by the items of *new* it does not already hold."""

    out = list(existing)
    out.extend(item for item in new if item not in out)
    return tuple(out)


def _lrekit_dir() -> Path:
    import lrekit

    return Path(lrekit.__file__).resolve().parent


def _restore_handlers(saved: dict[int, Any]) -> None:
    for signum, handler in saved.items():
        if handler is not None:
            with contextlib.suppress(ValueError, TypeError, OSError):
                signal.signal(signum, handler)


def _with_state(backend: BackendInfo | None, state: str) -> BackendInfo | None:
    if backend is None:
        return None
    return dataclasses.replace(backend, state=state if state in BACKEND_STATES else None)


def _write_outcome(paths: _store.RunPaths, outcome: LegacyOutcome) -> None:
    _io.atomic_write_json(paths.outcome, outcome.to_dict())


# --------------------------------------------------------------------------- #
# Supervisor                                                                    #
# --------------------------------------------------------------------------- #

def supervise(run_dir: Path) -> int:
    """Own one run from launch to its final manifest; return an ``EXIT_*`` code.

    Standard library only.  Steps:

    1. **Start (under ``_io.locked(<run_dir>/.lock)``).**  Read
       ``manifest.json``, ``backend.json`` and ``job.json``, in that order:

       - manifest missing, unreadable, or not ``queued`` (``running`` belongs
         to another supervisor; a terminal run executes once) -> exit
         ``EXIT_INVALID_JOB`` **without writing anything**;
       - local backend: ``backend.json`` missing or its ``native_id`` not
         ``str(os.getpid())`` -> the same (a duplicate or stray launch; the
         backend writes ``backend.json`` under this lock before the
         supervisor can get it);
       - ``job.json`` unreadable or invalid -> end the run ``failed`` with
         the reason (``EXIT_INVALID_JOB``);
       - ``CANCEL`` already exists -> end the run per
         ``CancelRequest.run_outcome()`` without spawning anything;
       - ``LREKIT_TIE_TO_PID`` names a dead process -> end it ``failed``
         ("submitter <pid> exited before the run started").

       "End the run" before a job host ran always means: every stage
       ``blocked`` (nothing ran, so nothing succeeded or was in flight),
       ``ended_at`` set, the manifest written, then ``failed``/``cancelled``
       and ``run_finished`` appended -- the same shape ``api.cancel`` uses
       for a queued run.
    2. **Provenance.**  ``provenance.collect_provenance()`` and compare with
       ``provenance.json`` (``provenance_differences``).  A
       ``FATAL_PROVENANCE_FIELDS`` difference ends the run ``failed``
       (``EXIT_INVALID_JOB``; error "worker imports lrekit from <x>, the job
       was submitted from <y>").  Any other difference: write
       ``worker_provenance.json``, set ``manifest.provenance`` to it,
       ``submitted_provenance`` to the original, and add a run warning
       naming the fields.
    3. **Running.**  Manifest -> ``running`` with ``started_at`` and
       ``backend = BackendInfo(name, native_id=str(os.getpid()), extra={pgid,
       host, tie_to_pid})`` (``extra`` keeps what ``submit`` recorded).
       Release the lock.
    4. **Spawn** ``[sys.executable, "-s", "-P", "-m", "lrekit.service.worker",
       "--exec", run_dir]`` with the inherited environment plus
       ``LREKIT_EXPECTED_LREKIT_PATH`` and ``LREKIT_SUPERVISOR_PID``,
       ``stdin=DEVNULL``, stdout/stderr inherited (``worker.stdio.log``),
       same process group.  Then record the job host's identity in
       ``manifest.backend.extra["job_host"]`` (``{"pid", "start"}``, a
       ``running`` manifest write under the run lock), so the backend can
       recognise an orphan without trusting a bare pid.
    5. **Monitor** every :data:`MONITOR_INTERVAL_S` until the job host exits:

       - memory: ``_proc.tree_footprint_bytes(job_host_pid)`` (job host plus
         descendants, supervisor excluded) above ``resources.mem_gb`` ->
         ``CancelToken.request(hard=True, reason="memory",
         requested_by="supervisor", detail="memory limit <mem_gb:g> GB
         exceeded (footprint <x:.1f> GB) in <stage>")``, where ``<stage>`` is
         the last ``stage_started`` in ``events.jsonl``; then SIGTERM the
         job host.  A memory breach gets its own short grace,
         :data:`MEMORY_KILL_GRACE_S`, not the kill grace, and the tree is
         SIGKILLed at once if the footprint reaches
         :data:`MEMORY_HARD_CEILING` x ``mem_gb`` (a job host in a long
         native call cannot honour SIGTERM and keeps allocating).  Memory is
         sampled every :data:`MEMORY_FAST_SAMPLE_S` once the footprint is
         above :data:`MEMORY_FAST_FRACTION` of the limit, and on every sample
         even after another breach;
       - walltime: elapsed since ``started_at`` above ``resources.walltime_s``
         -> the same with ``reason="walltime"`` ("walltime limit <s> s
         exceeded in <stage>");
       - tied submitter: ``LREKIT_TIE_TO_PID`` no longer alive ->
         ``reason="submitter_lost"`` ("submitter <pid> exited");
       - a SIGTERM to the supervisor (hard cancel: the backend signals the
         whole group, so the job host got it too) only sets a flag;
       - escalation: once a SIGTERM was sent or received, wait the kill
         grace, then ``_proc.kill_tree(job_host_pid, SIGKILL)``;
       - soft cancel: normally nothing to do, the job host's own watcher
         sees ``CANCEL`` and stops itself at the next bytecode boundary.
         But a single long native call (an OCCT boolean, a STEP export, an
         XLA execution) holds that boundary off indefinitely, so if
         ``CANCEL`` has existed for :data:`SOFT_CANCEL_ESCALATE_S` and the
         job host is still alive, the supervisor escalates:
         ``CancelToken.request(hard=True, requested_by="supervisor")``
         (``reason``/``detail`` of the first request are kept), SIGTERM to
         the job host, then the kill grace and SIGKILL as above.  A cancel
         therefore always ends the run, within ``SOFT_CANCEL_ESCALATE_S +
         kill grace`` at worst.
    6. **Finalise (under the run lock).**  Read ``outcome.json``
       (``legacy.LegacyOutcome``) or, if the job host died without one,
       synthesise it from ``events.jsonl``: ``exit_code=None``,
       ``exception="job host killed by signal <n>"`` (or "exited with
       status <n> without an outcome"), ``stages_seen``/``last_stage`` from
       ``stage_started`` events, ``failed_stage = last_stage``, ``error`` =
       the cancel request's detail if any, else "job host killed by SIGKILL
       (likely out of memory) in <stage>".  Then: read ``out/summary.json``;
       ``legacy.split_stages(summary, outcome, events=..., cancel=request)``;
       ``manifest.classify(out)`` (artifacts of the in-flight stage
       ``partial`` after a cancel or kill); ``resolve_membership`` for every
       built-in sub-assembly, then ``subassemblies.tag_members`` so each
       record's ``subassemblies`` names only the sub-assemblies it is a
       member of.  Final status: ``succeeded`` if the outcome
       succeeded; else ``CancelRequest.run_outcome()`` if a request exists;
       else ``failed`` ("terminated by SIGTERM; no cancel was requested
       through the service" when the trigger was an unrequested SIGTERM).
       ``package_status`` ``complete`` only when succeeded and no stage
       failed, else ``partial``; ``exit_code`` = runner status; ``error``.
       Order of writes: corrective ``stage_finished`` events and one
       ``artifact`` event per record (``EventSink(start_seq=None)``, safe
       because the job host has exited), then the **final manifest**, then
       ``failed``/``cancelled`` if applicable, then ``run_finished``.
    7. **Release** the run's admission reservation
       (``backends.local.release_reservation``) and call
       ``backends.local.dispatch_pending(store)`` so queued runs start even
       when no API process is alive; return the ``EXIT_*`` of the status.

    An unexpected exception in the supervisor itself still ends the run
    ``failed`` with the traceback summary when the manifest is writable.

    Implementation notes (decisions the steps leave open):

    * *run_dir* must be ``<store>/runs/<run_id>``: the store (for dispatch)
      and the run id (``write_manifest`` checks the directory name) come
      from the path;
    * the run lock is held for step 1, released while provenance is
      collected (``git`` may take seconds, and ``api.status``/``cancel``
      wait on that lock), and taken again for step 3, which re-reads the
      manifest and re-checks ``CANCEL``, the tied submitter and a SIGTERM
      received meanwhile before writing ``running``;
    * a missing ``provenance.json`` is written from the worker's provenance
      (with a run warning); an unreadable one is kept as evidence and the
      worker's goes to ``worker_provenance.json``;
    * the job host's environment forces ``MPLBACKEND=Agg``, ``NO_COLOR=1``
      and ``PYTHONUNBUFFERED=1``, defaults ``MPLCONFIGDIR`` and
      ``LREKIT_REPO_ROOT``, and puts the ``src`` directory this ``lrekit``
      was imported from first on ``PYTHONPATH``, so a supervisor started
      without the backend's environment still runs the same tree;
    * SIGINT is flagged like SIGTERM unless it was inherited as ``SIG_IGN``;
    * the supervisor sends the job host at most one SIGTERM, and none when it
      received the group's SIGTERM itself: the job host's cancel handler
      turns a *second* SIGTERM into an immediate death (no ``outcome.json``);
    * each probe (``tree_footprint_bytes``, ``pid_alive``) is isolated: one
      that raises is logged once and its limit is not enforced, the others
      still are;
    * a job host still alive one kill grace after ``outcome.json`` appeared
      (a hung interpreter shutdown) is SIGKILLed; its outcome stands;
    * ``package_kind`` (``legacy_runner_outputs``) and ``applicability``
      (``research`` when a ``LEGACY_RESEARCH_FLAGS`` flag is present) are
      filled at step 3 only when ``api.submit`` left them ``None``;
    * ``subassemblies.resolve_membership`` receives ``summary=`` (the
      interference audit lives in ``summary.engine_assembly``), and
      ``manifest.classify`` receives the in-flight stage as
      ``partial_stages`` after a cancel or a kill.
    """

    try:
        paths = _run_paths(Path(run_dir))
    except ValueError as exc:
        _log(f"not starting: {exc}")
        return EXIT_INVALID_JOB
    return _Supervisor(paths).run()


class _Supervisor:
    """State of one :func:`supervise` call."""

    def __init__(self, paths: _store.RunPaths) -> None:
        self.paths = paths
        self.token = _cancel.CancelToken(paths.root)
        self.record: RunRecordV2 | None = None
        self.job: JobDocument | None = None
        self.owned = False                     # this process launched for the run (step 1 passed)
        self.warnings: list[str] = []          # run warnings not yet in the manifest
        self.actual_provenance: Any = None
        self.provenance_ref: ProvenanceRef | None = None
        self.submitted_ref: ProvenanceRef | None = None
        self.term_received_at: float | None = None
        self.term_signal: int | None = None
        self.job_host: subprocess.Popen[bytes] | None = None
        self.job_host_rc: int | None = None
        self.start_error: str | None = None
        self.started_mono: float | None = None
        self.failed_probes: set[str] = set()

    # -- top level ----------------------------------------------------------- #

    def run(self) -> int:
        saved = self._install_signal_handlers()
        try:
            try:
                code = self._run()
            except BaseException as exc:  # the supervisor must end the run whatever happened
                code = self._crash(exc)
        finally:
            _restore_handlers(saved)
        if self.owned:
            self._release_and_dispatch()
        return code

    def _run(self) -> int:
        for step in (self._start, self._check_provenance, self._mark_running):
            code = step()
            if code is not None:
                return code
        self._spawn_and_monitor()
        return self._finalise()

    # -- signals ------------------------------------------------------------- #

    def _install_signal_handlers(self) -> dict[int, Any]:
        if threading.current_thread() is not threading.main_thread():
            return {}
        saved: dict[int, Any] = {}
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous = signal.getsignal(signum)
            if signum == signal.SIGINT and previous == signal.SIG_IGN:
                continue
            saved[signum] = previous
            signal.signal(signum, self._on_signal)
        return saved

    def _on_signal(self, signum: int, frame: Any) -> None:
        # flag only: no I/O, no locks (step 5)
        if self.term_received_at is None:
            self.term_received_at = time.monotonic()
            self.term_signal = signum

    def _term_trigger(self) -> str:
        return "sigint" if self.term_signal == signal.SIGINT else "sigterm"

    # -- step 1 -------------------------------------------------------------- #

    def _start(self) -> int | None:
        with _io.locked(self.paths.lock):
            try:
                record = _record.read_manifest(self.paths.root)
            except (OSError, ValueError) as exc:
                _log(f"not starting: manifest unreadable: {exc}")
                return EXIT_INVALID_JOB
            if record.run_status != "queued":
                _log(f"not starting: run {record.run_id} is {record.run_status}, not queued")
                return EXIT_INVALID_JOB
            if self._backend_name(record) == "local":
                native_id = self._backend_native_id()
                if native_id != str(os.getpid()):
                    _log(f"not starting: backend.json names {native_id!r}, this supervisor is {os.getpid()}")
                    return EXIT_INVALID_JOB
            self.record = record
            self.owned = True
            try:
                self.job = JobDocument.from_dict(json.loads(self.paths.job.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                return self._end_unstarted("failed", f"invalid job.json: {exc}", exit_code=EXIT_INVALID_JOB)
            return self._stop_before_start()

    @staticmethod
    def _backend_name(record: RunRecordV2) -> str:
        return record.backend.name if record.backend is not None else "local"

    def _backend_native_id(self) -> str | None:
        from lrekit.service.backends.base import BackendHandle

        try:
            return BackendHandle.from_dict(json.loads(self.paths.backend.read_text(encoding="utf-8"))).native_id
        except (OSError, ValueError, TypeError):
            return None

    def _stop_before_start(self) -> int | None:
        """End the run (lock held) if it must not start; ``None`` to go on."""

        request = self._read_request()
        if request is not None:
            status, error = request.run_outcome()
            return self._end_unstarted(status, error, reason=request.reason)
        if self.term_received_at is not None:
            return self._end_unstarted("failed", _legacy.unrequested_cancel_error(self._term_trigger()))
        tie = self._tie_pid()
        if tie is not None and self._probe(_proc.pid_alive, tie) is False:
            return self._end_unstarted("failed", f"submitter {tie} exited before the run started")
        return None

    def _probe(self, probe: Any, *args: Any) -> Any:
        """``probe(*args)``, or ``None`` if it raises (logged once per probe).

        A broken probe must not end the run nor disable the other limits.
        """

        try:
            return probe(*args)
        except Exception as exc:
            name = getattr(probe, "__name__", repr(probe))
            if name not in self.failed_probes:
                self.failed_probes.add(name)
                _log(f"{name} failed ({type(exc).__name__}: {exc}); that limit is not enforced")
            return None

    def _read_request(self) -> Any:
        try:
            return self.token.read()
        except (OSError, ValueError) as exc:
            _log(f"CANCEL unreadable: {exc}")
            return None

    def _tie_pid(self) -> int | None:
        raw: Any = os.environ.get("LREKIT_TIE_TO_PID")
        if raw in (None, "") and self.record is not None and self.record.backend is not None:
            raw = self.record.backend.extra.get("tie_to_pid")
        try:
            pid = int(raw) if raw not in (None, "") else None
        except (TypeError, ValueError):
            return None
        return pid if pid is not None and pid > 0 else None

    def _backend_info(self, record: RunRecordV2, state: str) -> BackendInfo:
        old = record.backend
        name = old.name if old is not None else "local"
        extra = dict(old.extra) if old is not None else {}
        host = socket.gethostname()
        native_id = old.native_id if old is not None else None
        if name == "local":
            native_id = str(os.getpid())
            extra.update(pgid=os.getpgrp(), host=host)
            start = self._probe(_proc.process_start, os.getpid())
            if start:
                extra["start"] = start
        tie = self._tie_pid()
        if tie is not None:
            extra["tie_to_pid"] = tie
        return BackendInfo(
            name=name, native_id=native_id,
            nodes=old.nodes if old is not None and old.nodes else (host,),
            resources=old.resources if old is not None else None,
            state=state if state in BACKEND_STATES else None, extra=extra,
        )

    def _end_unstarted(self, status: str, error: str | None, *, exit_code: int | None = None,
                       reason: str | None = None) -> int:
        """End a run no job host ran for (lock held): every stage ``blocked``."""

        record = self.record
        assert record is not None
        sources = {s.id: s.source for s in record.stages}
        ids = list(sources) or list(LEGACY_RUNNER_STAGES)
        stages = tuple(StageRecord(sid, "blocked", source=sources.get(sid, "legacy_split")) for sid in ids)
        final = record.evolve(
            run_status=status, ended_at=_io.utc_now_iso(), stages=stages, package_status="partial",
            exit_code=None, error=(error or "run failed") if status == "failed" else None,
            warnings=_merge(record.warnings, self.warnings),
            backend=self._backend_info(record, status),
            provenance=self.provenance_ref or record.provenance,
            submitted_provenance=self.submitted_ref or record.submitted_provenance,
        )
        _record.write_manifest(self.paths.root, final)
        self.record = final
        sink = self._open_sink()
        try:
            self._emit_terminal(sink, final, reason=reason, stage=None)
        finally:
            self._close_sink(sink)
        _log(f"run ended {status} before the job host started: {error or reason}")
        return exit_code if exit_code is not None else _EXIT_BY_STATUS[status]

    def _end_locked(self, status: str, error: str, exit_code: int) -> int:
        with _io.locked(self.paths.lock):
            record = _record.read_manifest(self.paths.root)
            if record.ended:
                return _EXIT_BY_STATUS.get(record.run_status, EXIT_FAILED)
            self.record = record
            return self._end_unstarted(status, error, exit_code=exit_code)

    # -- step 2 -------------------------------------------------------------- #

    def _check_provenance(self) -> int | None:
        try:
            actual = _provenance.collect_provenance()
        except Exception as exc:
            return self._end_locked(
                "failed", f"could not collect the worker's provenance: {type(exc).__name__}: {exc}",
                EXIT_INVALID_JOB)
        self.actual_provenance = actual
        submitted = None
        unreadable: str | None = None
        if self.paths.provenance.exists():
            try:
                submitted = _provenance.Provenance.from_dict(
                    json.loads(self.paths.provenance.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                unreadable = str(exc)
        if submitted is None:
            if unreadable is None:
                filename = _store.PROVENANCE_FILENAME
                note = "provenance.json was missing at worker start; it records the worker's provenance"
            else:
                filename = _store.WORKER_PROVENANCE_FILENAME
                note = f"provenance.json is unreadable ({unreadable}); worker_provenance.json records what ran"
            sha, software_id = _provenance.write_provenance(self.paths.root, actual, filename=filename)
            self.provenance_ref = ProvenanceRef(filename, sha, software_id)
            self.warnings.append(note)
            return None
        differences = _provenance.provenance_differences(submitted, actual)
        # lrekit_path is fatal only where the submitter and the worker share a
        # filesystem (local): elsewhere the code legitimately lives at another
        # path (plan §4: a git archive in /scratch), and M5 compares git_sha /
        # diff_sha256 instead.
        assert self.record is not None
        fatal_fields = (_provenance.FATAL_PROVENANCE_FIELDS
                        if self._backend_name(self.record) == "local" else ())
        if any(name in fatal_fields for name in differences):
            return self._end_locked(
                "failed",
                f"worker imports lrekit from {actual.lrekit_path}, the job was submitted from "
                f"{submitted.lrekit_path}",
                EXIT_INVALID_JOB)
        submitted_ref = self.record.provenance or ProvenanceRef(
            _store.PROVENANCE_FILENAME, _io.sha256_file(self.paths.provenance)[0], submitted.software_id)
        if differences:
            sha, software_id = _provenance.write_provenance(
                self.paths.root, actual, filename=_store.WORKER_PROVENANCE_FILENAME)
            self.provenance_ref = ProvenanceRef(_store.WORKER_PROVENANCE_FILENAME, sha, software_id)
            self.submitted_ref = submitted_ref
            self.warnings.append("code or environment changed between submit and worker start: "
                                 + ", ".join(differences))
        else:
            self.provenance_ref = submitted_ref
        return None

    # -- step 3 -------------------------------------------------------------- #

    def _mark_running(self) -> int | None:
        with _io.locked(self.paths.lock):
            record = _record.read_manifest(self.paths.root)
            if record.run_status != "queued":
                _log(f"not starting: run became {record.run_status} before the job host started")
                return _EXIT_BY_STATUS.get(record.run_status, EXIT_INVALID_JOB)
            self.record = record
            code = self._stop_before_start()
            if code is not None:
                return code
            running = record.evolve(
                run_status="running", started_at=_io.utc_now_iso(),
                backend=self._backend_info(record, "running"),
                provenance=self.provenance_ref or record.provenance,
                submitted_provenance=self.submitted_ref or record.submitted_provenance,
                package_kind=record.package_kind or self._package_kind(),
                applicability=record.applicability or self._applicability(),
                warnings=_merge(record.warnings, self.warnings),
            )
            _record.write_manifest(self.paths.root, running)
            self.record = running
            self.warnings = []
        return None

    def _package_kind(self) -> str | None:
        return "legacy_runner_outputs" if self.job is not None and self.job.legacy_argv is not None else None

    def _applicability(self) -> str | None:
        if self.job is None or self.job.legacy_argv is None:
            return None
        options = {token.split("=", 1)[0] for token in self.job.legacy_argv}
        return "research" if options & set(LEGACY_RESEARCH_FLAGS) else "supported"

    # -- steps 4 and 5 ------------------------------------------------------- #

    def _job_host_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["LREKIT_SUPERVISOR_PID"] = str(os.getpid())
        env["MPLBACKEND"] = "Agg"
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("MPLCONFIGDIR", str(self.paths.root / ".mpl"))
        src_root = str(_lrekit_dir().parent)
        entries = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if not entries or entries[0] != src_root:
            env["PYTHONPATH"] = os.pathsep.join([src_root, *(p for p in entries if p != src_root)])
        if self.actual_provenance is not None:
            env["LREKIT_EXPECTED_LREKIT_PATH"] = self.actual_provenance.lrekit_path
            repo = Path(self.actual_provenance.lrekit_path).parent.parent
            if (repo / "pyproject.toml").is_file():
                env.setdefault("LREKIT_REPO_ROOT", str(repo))
        return env

    def _spawn_and_monitor(self) -> None:
        self.started_mono = time.monotonic()
        try:
            self.job_host = subprocess.Popen(
                _job_host_command(self.paths.root), stdin=subprocess.DEVNULL,
                env=self._job_host_env(), cwd=str(self.paths.root))
        except OSError as exc:
            self.start_error = f"could not start the job host: {exc}"
            _log(self.start_error)
            return
        _log(f"job host {self.job_host.pid} started for run {self.paths.run_id}")
        self._record_job_host(self.job_host)
        self._monitor(self.job_host)
        self._reclaim_worker_group()

    def _record_job_host(self, proc: subprocess.Popen[bytes]) -> None:
        """Put the job host's identity in ``manifest.backend.extra`` (``JOB_HOST_EXTRA_KEY``).

        So that, should this supervisor die, ``LocalBackend.status`` can tell
        the run's orphaned job host from an unrelated process in a reused
        process group.  Best effort: without the record an orphan is never
        signalled by the backend (it still kills itself, see ``execute``).
        """

        start = self._probe(_proc.process_start, proc.pid)
        if not start:
            return
        try:
            with _io.locked(self.paths.lock):
                record = _record.read_manifest(self.paths.root)
                if record.ended or record.backend is None:
                    return
                extra = dict(record.backend.extra)
                extra[JOB_HOST_EXTRA_KEY] = {"pid": proc.pid, "start": start}
                updated = record.evolve(backend=dataclasses.replace(record.backend, extra=extra))
                _record.write_manifest(self.paths.root, updated)
                self.record = updated
        except Exception as exc:
            _log(f"could not record the job host in the manifest: {type(exc).__name__}: {exc}")

    def _monitor(self, proc: subprocess.Popen[bytes]) -> None:
        assert self.record is not None
        resources = self.record.backend.resources if self.record.backend is not None else None
        mem_limit = resources.mem_gb if resources is not None else None
        walltime = resources.walltime_s if resources is not None else None
        grace = _env_float("LREKIT_KILL_GRACE_S", SUPERVISOR_KILL_GRACE_S)
        tie = self._tie_pid()
        term_sent_at: float | None = None
        cancel_seen_at: float | None = None
        outcome_seen_at: float | None = None
        memory_breach_at: float | None = None
        breached = killed = False
        interval = MONITOR_INTERVAL_S
        while True:
            try:
                proc.wait(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            footprint = (self._probe(_proc.tree_footprint_bytes, proc.pid)
                         if mem_limit is not None else None)
            over = footprint is not None and mem_limit is not None and footprint > mem_limit * _GIB
            if over and memory_breach_at is None:
                # Checked on every sample, even after another breach: memory is
                # what can take the whole machine down.
                memory_breach_at = now
                detail = (f"memory limit {mem_limit:g} GB exceeded (footprint "
                          f"{footprint / _GIB:.1f} GB) in {self._current_stage()}")
                breached = True
                _log(f"stopping the job host: {detail}")
                self._request(hard=True, reason="memory", detail=detail)
                # one SIGTERM only: a second one makes the job host's
                # handler kill the process before it writes outcome.json
                if term_sent_at is None and self.term_received_at is None:
                    term_sent_at = now
                    self._terminate(proc)
            if (memory_breach_at is not None and not killed and footprint is not None
                    and footprint >= MEMORY_HARD_CEILING * mem_limit * _GIB):
                _log(f"footprint {footprint / _GIB:.2f} GB is past {MEMORY_HARD_CEILING:g} x the "
                     f"{mem_limit:g} GB limit; SIGKILL to the job host tree now")
                self._kill(proc)
                killed = True
            if not breached:
                breach = self._breach(walltime, tie, now)
                if breach is not None:
                    breached = True
                    reason, detail = breach
                    _log(f"stopping the job host: {detail}")
                    self._request(hard=True, reason=reason, detail=detail)
                    if term_sent_at is None and self.term_received_at is None:
                        term_sent_at = now
                        self._terminate(proc)
            if self.paths.cancel_flag.exists():
                if cancel_seen_at is None:
                    cancel_seen_at = now
                elif (term_sent_at is None and self.term_received_at is None
                      and now - cancel_seen_at >= SOFT_CANCEL_ESCALATE_S):
                    _log(f"soft cancel not honoured after {SOFT_CANCEL_ESCALATE_S:g} s; escalating to hard")
                    self._request(hard=True, reason="user", detail=None)
                    term_sent_at = now
                    self._terminate(proc)
            if memory_breach_at is not None and not killed and now - memory_breach_at >= MEMORY_KILL_GRACE_S:
                _log(f"memory kill grace of {MEMORY_KILL_GRACE_S:g} s expired; SIGKILL to the job host tree")
                self._kill(proc)
                killed = True
            pending = [t for t in (term_sent_at, self.term_received_at) if t is not None]
            if pending and not killed and now - min(pending) >= grace:
                _log(f"kill grace of {grace:g} s expired; SIGKILL to the job host tree")
                self._kill(proc)
                killed = True
            # outcome.json is the job host's last act; one that then hangs in
            # interpreter shutdown (XLA/OCCT threads, atexit) must not hold the slot
            if outcome_seen_at is None and self.paths.outcome.exists():
                outcome_seen_at = now
            elif outcome_seen_at is not None and not killed and now - outcome_seen_at >= grace:
                _log(f"job host wrote outcome.json but is still alive after {grace:g} s; SIGKILL")
                self._kill(proc)
                killed = True
            near_limit = (footprint is not None and mem_limit is not None
                          and footprint > MEMORY_FAST_FRACTION * mem_limit * _GIB)
            fast = (memory_breach_at is not None and not killed) or near_limit
            interval = min(MONITOR_INTERVAL_S, MEMORY_FAST_SAMPLE_S) if fast else MONITOR_INTERVAL_S
        self.job_host_rc = proc.returncode
        _log(f"job host exited with status {self.job_host_rc}")

    def _breach(self, walltime: int | None, tie: int | None, now: float) -> tuple[str, str] | None:
        """Walltime or tied-submitter breach (memory is checked separately, every sample)."""

        if walltime is not None and self.started_mono is not None and now - self.started_mono > walltime:
            return "walltime", f"walltime limit {walltime} s exceeded in {self._current_stage()}"
        if tie is not None and self._probe(_proc.pid_alive, tie) is False:
            return "submitter_lost", f"submitter {tie} exited"
        return None

    def _current_stage(self) -> str:
        stage = None
        for event in self._read_events(record_warning=False):
            if event.type == "stage_started":
                stage = event.stage
        return stage or "the job host's startup (before the first stage)"

    def _request(self, *, hard: bool, reason: str, detail: str | None) -> None:
        try:
            self.token.request(hard=hard, reason=reason, detail=detail, requested_by="supervisor")
        except Exception as exc:  # the signal still goes out
            _log(f"could not write CANCEL: {type(exc).__name__}: {exc}")

    @staticmethod
    def _terminate(proc: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(proc.pid, signal.SIGTERM)

    @staticmethod
    def _kill(proc: subprocess.Popen[bytes]) -> None:
        try:
            _proc.kill_tree(proc.pid, signal.SIGKILL)
        except Exception as exc:
            _log(f"kill_tree failed ({type(exc).__name__}: {exc}); SIGKILL to the job host only")
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGKILL)

    @staticmethod
    def _reclaim_worker_group() -> None:
        """Stop reparented helpers once the job host has exited.

        Run only in the supervisor's dedicated session. A caller that runs
        ``supervise`` inside a shared process group may have unrelated peers.
        """
        pid = os.getpid()
        if os.getpgrp() != pid or os.getsid(0) != pid:
            return
        for member in _proc.group_pids(pid):
            if member == pid:
                continue
            start = _proc.process_start(member)
            if _proc.same_process(member, start, pgid=pid):
                with contextlib.suppress(OSError):
                    os.kill(member, signal.SIGKILL)

    # -- step 6 -------------------------------------------------------------- #

    def _finalise(self) -> int:
        with _io.locked(self.paths.lock):
            record = _record.read_manifest(self.paths.root)
            if record.ended:
                _log(f"run already ended ({record.run_status}); not finalising again")
                return _EXIT_BY_STATUS.get(record.run_status, EXIT_FAILED)
            self.record = record
            events = self._read_events()
            request = self._read_request()
            summary = _legacy.read_summary(self.paths.out)
            outcome = self._read_outcome()
            synthesised = outcome is None
            if outcome is None:
                elapsed = time.monotonic() - self.started_mono if self.started_mono is not None else 0.0
                outcome = _legacy.synthesise_outcome(
                    events, returncode=self.job_host_rc, duration_s=elapsed,
                    summary_present=summary is not None, cancel=request, start_error=self.start_error)
            ended_at = _io.utc_now_iso()
            stages = _legacy.split_stages(summary, outcome, events=events, cancel=request, ended_at=ended_at)
            status, error = self._final_status(outcome, request)
            interrupted = status != "succeeded" and (outcome.cancelled or synthesised)
            artifacts = self._classify(outcome.last_stage if interrupted else None)
            memberships = self._memberships(artifacts, summary)
            artifacts = self._tag_members(artifacts, memberships)
            package = ("complete" if status == "succeeded" and all(s.status != "failed" for s in stages)
                       else "partial")
            final = record.evolve(
                run_status=status, ended_at=ended_at, stages=stages, artifacts=tuple(artifacts),
                subassemblies=tuple(memberships), package_status=package, verdict=None,
                exit_code=outcome.exit_code, error=error,
                warnings=_merge(record.warnings, self.warnings),
                backend=_with_state(record.backend, status),
            )
            ended = [s.id for s in stages if s.status in ("failed", "cancelled")]
            ended_stage = outcome.failed_stage if outcome.failed_stage in ended else next(iter(ended), None)
            sink = self._open_sink()
            try:
                if sink is not None:
                    try:
                        for stage_id, payload in _legacy.stage_corrections(stages, events):
                            sink.emit("stage_finished", stage=stage_id, payload=payload)
                        for artifact in artifacts:
                            sink.emit("artifact", stage=artifact.stage, payload=artifact.to_dict())
                    except Exception as exc:
                        _log(f"could not append corrective/artifact events: {type(exc).__name__}: {exc}")
                _record.write_manifest(self.paths.root, final)
                self.record = final
                self._emit_terminal(sink, final, reason=request.reason if request is not None else None,
                                    stage=ended_stage)
            finally:
                self._close_sink(sink)
        _log(f"run {final.run_id} ended {status}" + (f": {error}" if error else ""))
        return _EXIT_BY_STATUS[status]

    def _read_events(self, *, record_warning: bool = True) -> list[Any]:
        if not self.paths.events.exists():
            return []
        try:
            return list(_events.read_events(self.paths.events, 0, follow=False))
        except Exception as exc:
            if record_warning:
                self.warnings.append(f"events.jsonl could not be read ({type(exc).__name__}: {exc}); "
                                     "stage timestamps are missing")
            return []

    def _read_outcome(self) -> LegacyOutcome | None:
        try:
            return LegacyOutcome.from_dict(json.loads(self.paths.outcome.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError) as exc:
            self.warnings.append(f"outcome.json is unreadable ({exc}); the outcome was synthesised")
            return None

    def _final_status(self, outcome: LegacyOutcome, request: Any) -> tuple[str, str | None]:
        if outcome.succeeded:
            return "succeeded", None                     # success wins over a late cancel
        if request is not None:
            status, detail = request.run_outcome()
            if status == "failed":
                return status, detail or f"run stopped by a {request.reason} cancel"
            return status, None
        if outcome.cancelled:
            return "failed", _legacy.unrequested_cancel_error(outcome.cancel_trigger)
        return "failed", outcome.error or outcome.exception or f"runner exited with status {outcome.exit_code}"

    def _classify(self, inflight: str | None) -> list[Any]:
        if not self.paths.out.is_dir():
            return []
        try:
            return list(_manifest.classify(self.paths.out, produced_at_run=True,
                                           partial_stages=(inflight,) if inflight else ()))
        except Exception as exc:
            self.warnings.append(f"artifact classification failed: {type(exc).__name__}: {exc}")
            return []

    def _memberships(self, artifacts: list[Any], summary: dict[str, Any] | None) -> list[Any]:
        try:
            return [_subassemblies.resolve_membership(definition, artifacts, summary=summary)
                    for definition in _subassemblies.SUBASSEMBLIES.values()]
        except Exception as exc:
            self.warnings.append(f"sub-assembly resolution failed: {type(exc).__name__}: {exc}")
            return []

    def _tag_members(self, artifacts: list[Any], memberships: list[Any]) -> list[Any]:
        """``ArtifactRecord.subassemblies`` = the sub-assemblies each record is a resolved member of."""

        if not memberships:
            return artifacts
        try:
            return list(_subassemblies.tag_members(artifacts, memberships))
        except Exception as exc:
            self.warnings.append(f"sub-assembly tags not applied: {type(exc).__name__}: {exc}")
            return artifacts

    # -- events -------------------------------------------------------------- #

    def _open_sink(self) -> Any:
        try:
            return _events.EventSink(self.paths.events, self.paths.run_id)
        except Exception as exc:
            _log(f"could not open events.jsonl: {type(exc).__name__}: {exc}")
            return None

    @staticmethod
    def _close_sink(sink: Any) -> None:
        if sink is not None:
            with contextlib.suppress(Exception):
                sink.close()

    @staticmethod
    def _emit_terminal(sink: Any, final: RunRecordV2, *, reason: str | None, stage: str | None) -> None:
        """``failed``/``cancelled`` (when applicable), then ``run_finished`` -- after the manifest."""

        if sink is None:
            return
        try:
            if final.run_status == "failed":
                sink.emit("failed", stage=stage, payload={"error": final.error or "run failed"})
            elif final.run_status == "cancelled":
                sink.emit("cancelled", stage=stage, payload={"reason": reason})
            sink.emit("run_finished", payload={
                "run_status": final.run_status, "verdict": final.verdict,
                "package_status": final.package_status, "exit_code": final.exit_code,
            })
        except Exception as exc:
            _log(f"could not append the terminal events: {type(exc).__name__}: {exc}")

    # -- failure of the supervisor itself, step 7 ----------------------------- #

    def _crash(self, exc: BaseException) -> int:
        _log("supervisor error:\n" + "".join(traceback.format_exception(exc)))
        proc = self.job_host
        if proc is not None and proc.poll() is None:
            self._kill(proc)
            with contextlib.suppress(Exception):
                proc.wait(timeout=10)
        if proc is not None:
            self._reclaim_worker_group()
        if not self.owned:
            return EXIT_INVALID_JOB
        error = f"supervisor error: {type(exc).__name__}: {exc}"
        try:
            with _io.locked(self.paths.lock):
                record = _record.read_manifest(self.paths.root)
                if record.ended:
                    return _EXIT_BY_STATUS.get(record.run_status, EXIT_FAILED)
                stages = tuple(dataclasses.replace(s, status="blocked", error=None)
                               if s.status in ("pending", "running") else s for s in record.stages)
                final = record.evolve(run_status="failed", ended_at=_io.utc_now_iso(), stages=stages,
                                      package_status="partial", error=error,
                                      warnings=_merge(record.warnings, self.warnings),
                                      backend=_with_state(record.backend, "failed"))
                _record.write_manifest(self.paths.root, final)
                self.record = final
                sink = self._open_sink()
                try:
                    self._emit_terminal(sink, final, reason=None, stage=None)
                finally:
                    self._close_sink(sink)
        except Exception as second:
            _log(f"could not record the supervisor error in the manifest: {type(second).__name__}: {second}")
        return EXIT_FAILED

    def _release_and_dispatch(self) -> None:
        if self.record is not None and self._backend_name(self.record) != "local":
            return
        from lrekit.service.backends import local as _local

        store, run_id = self.paths.store, self.paths.run_id
        for name, call in (("release_reservation", lambda: _local.release_reservation(store, run_id)),
                           ("dispatch_pending", lambda: _local.dispatch_pending(store))):
            try:
                call()
            except Exception as exc:
                _log(f"{name} failed: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Job host                                                                      #
# --------------------------------------------------------------------------- #

def prepare_process(run_dir: Path) -> None:
    """Make the job host a clean, isolated job process (plan §1.6).

    Steps: ``os.chdir(run_dir)`` (so any cwd-relative path stays inside the
    run); ``matplotlib.use("Agg")`` before any pyplot import; enable JAX x64
    (``jax.config.update("jax_enable_x64", True)``); set
    ``jax_compilation_cache_dir`` to ``<store>/jax_cache/<software_id>`` when
    the installed JAX (0.6.2 CPU) supports it (plan §1.6 "I"), keyed per
    environment (:data:`JAX_CACHE_DIRNAME`), with
    ``jax_persistent_cache_min_compile_time_secs`` =
    :data:`JAX_CACHE_MIN_COMPILE_S` so the runner's short compilations are
    cached at all;
    register propellants fresh (no state from another job can exist, since
    the process is new).  Must be called before the runner is imported.

    Side effects: process-wide, by design.  Errors propagate; ``execute``
    records them in ``outcome.json`` when it can.

    Notes: x64 matches the CLI (``lrekit.numerics.jax`` enables it at import,
    which the runner's imports reach), so numerics stay identical to a
    ``python -m lrekit`` golden.  The propellant registry
    (``optimization.propellants._REGISTERED``) is empty in a new process and
    filled only by this job's resolution, so "fresh" needs no call; importing
    it here would only load ``lrekit.optimization`` early.  The compilation
    cache directory is ``<store>/jax_cache/<environment_id hex>`` (from the
    run's provenance document); a JAX that refuses the option runs uncached.
    """

    run_dir = Path(run_dir)
    os.chdir(run_dir)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mpl"))
    os.environ.setdefault("NO_COLOR", "1")
    import matplotlib

    matplotlib.use("Agg")
    import jax

    jax.config.update("jax_enable_x64", True)
    cache = _jax_cache_dir(run_dir)
    if cache is not None:
        try:
            cache.mkdir(parents=True, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", str(cache))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", JAX_CACHE_MIN_COMPILE_S)
        except Exception as exc:
            _log(f"JAX compilation cache disabled: {type(exc).__name__}: {exc}")


def _jax_cache_dir(run_dir: Path) -> Path | None:
    """``<store>/jax_cache/<id hex>`` for a run under ``<store>/runs``, else ``None``.

    The id is the run provenance's ``environment_id`` (the document the
    manifest's ``provenance`` points at), falling back to its ``software_id``
    when that document cannot be read.
    """

    if run_dir.parent.name != _store.RUNS_DIRNAME:
        return None
    try:
        doc = json.loads((run_dir / _store.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ref = doc.get("provenance") if isinstance(doc, dict) else None
    if not isinstance(ref, dict):
        return None
    root = run_dir.parent.parent / JAX_CACHE_DIRNAME
    path = ref.get("path")
    if isinstance(path, str) and path and "/" not in path and "\\" not in path:
        try:
            provenance = _provenance.read_provenance(run_dir / path)
            return root / provenance.environment_id.split(":", 1)[1]
        except (OSError, ValueError, TypeError):
            pass
    software_id = ref.get("software_id")
    if not isinstance(software_id, str) or not software_id.startswith("sw:"):
        return None
    return root / software_id[3:]


def execute(run_dir: Path) -> int:
    """Job-host role: run the job and write ``outcome.json``; return 0 if written.

    Steps:

    1. check ``store.canonical_path(Path(lrekit.__file__).parent)`` equals
       ``LREKIT_EXPECTED_LREKIT_PATH``; otherwise write an outcome with
       ``exception="lrekit imported from <x>, expected <y>"`` and return
       ``EXIT_INVALID_JOB`` (one cheap check that the job host imports the
       same tree as the supervisor, which already checked the submitter's);
    2. :func:`prepare_process`; open ``events.EventSink(start_seq=None)``;
       start the heartbeat thread; ``cancel.CancelToken(run_dir)``;
    3. dispatch on ``job_kind``/``workflow``: ``design_package`` +
       ``legacy_argv`` -> ``legacy.run_legacy`` (which arms the cancel
       handlers around ``runner.main`` and disarms them before returning);
       anything else -> an outcome with ``exception="job kind not
       implemented in M1"`` (``validate`` should have caught it);
    4. stop the heartbeat; write the ``LegacyOutcome`` atomically to
       ``outcome.json``; return 0.

    Exit statuses: 0 = ``outcome.json`` written (whatever the runner did),
    ``EXIT_INVALID_JOB`` = refused before running; anything else (a crash, a
    signal) makes the supervisor synthesise the outcome.

    First of all, :func:`_watch_supervisor` ties the job host to its
    supervisor: if the supervisor dies, the job host kills itself.

    Implementation notes: the job kind is checked *before*
    :func:`prepare_process`, so a refused job never imports JAX.  The
    token's recording SIGTERM handler is installed first thing
    (``CancelToken.install_sigterm_handler``) and the same token is armed by
    ``run_legacy``: a SIGTERM during the JAX import is recorded, then
    delivered by ``token.check()`` before the runner is imported or on
    arming (a second SIGTERM kills the job host, and the supervisor
    finalises).  SIGUSR1 is ignored until armed.  SIGTERM is made harmless
    before ``outcome.json`` is written, and the original handlers are
    restored on return.  The job host's heartbeat thread runs
    only during :func:`prepare_process`; the banner bridge runs its own
    while the runner runs.  ``analyze``/``optimize`` jobs are
    refused, not run: ``execute_engine_job`` writes its own v1 run record
    in its own directory, which the service adopts with the spec compiler (M2).
    """

    try:
        paths = _run_paths(Path(run_dir))
    except ValueError as exc:
        _log(f"job host refusing to run: {exc}")
        return EXIT_INVALID_JOB
    started = time.monotonic()
    managed = _watch_supervisor()
    token = _cancel.CancelToken(paths.root)
    saved = _install_job_host_signals(token)
    try:
        try:
            return _execute(paths, started, token)
        except _cancel.CancelledError as exc:   # cancelled before run_legacy armed the token
            _quiet_job_host_signals()
            _write_outcome(paths, LegacyOutcome(
                exit_code=None, duration_s=time.monotonic() - started,
                summary_present=_legacy.read_summary(paths.out) is not None,
                cancelled=True, cancel_trigger=exc.trigger))
            return 0
    finally:
        # A cooperative stop can leave subprocesses running (including one
        # that ignored a group SIGTERM). Once we exit, they are reparented
        # and no longer visible to the supervisor's tree walk. Stop them
        # while the tree is intact. Never touch a direct caller's children.
        if managed:
            with contextlib.suppress(OSError):
                _proc.kill_tree(os.getpid(), signal.SIGKILL)
        _restore_handlers(saved)


def _linux_group_guard(supervisor: int) -> None:
    """Clean up the private worker group if Linux kills the host first.

    PR_SET_PDEATHSIG kills only the host. Its watcher thread cannot then
    clean up any descendants. Fork this small guard before starting threads
    or importing the runner. The host's normal exit path reclaims the guard
    along with its other children. Only the supervisor's dedicated session
    qualifies, and the guard itself keeps the group id from being reused.
    """
    if os.getsid(0) != supervisor or os.getpgrp() != supervisor:
        return
    if os.fork():
        return
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # A zombie supervisor still passes kill(pid, 0) until its parent
        # reaps it. Wait for exit itself, even with a stalled submitter.
        try:
            import select

            poll = select.poll()
            poll.register(os.pidfd_open(supervisor), select.POLLIN)
            poll.poll()
        except (AttributeError, OSError):  # kernels without pidfd_open
            while _proc.pid_alive(supervisor, pgid=supervisor):
                time.sleep(SUPERVISOR_WATCH_S)
        os.killpg(0, signal.SIGKILL)
    finally:
        os._exit(0)


def _watch_supervisor() -> bool:
    """Tie the job host's life to its supervisor's (``LREKIT_SUPERVISOR_PID``).

    Memory, walltime and submitter limits, and the run's final record, all
    live in the supervisor.  A job host that outlives it is unbounded: it is
    reparented to launchd, leaves the ``heavy_run.py`` watchdog's process
    tree, and keeps the run ``running`` with its reservation held.  So:

    * Linux: ``prctl(PR_SET_PDEATHSIG, SIGKILL)``, which the kernel delivers
      even while a native call holds the GIL. A separate guard reclaims
      the remaining members of the dedicated worker group;
    * every platform: a daemon thread compares ``os.getppid()`` with the
      supervisor's pid every :data:`SUPERVISOR_WATCH_S`; once they differ
      (the supervisor died and the job host was reparented) it SIGKILLs the
      job host's descendants and then the job host itself.  (A Python thread
      can be held off by a native call that keeps the GIL; it then acts as
      soon as the call returns, and ``LocalBackend.status`` kills a recorded
      orphan as a backstop.)

    Return whether this is a managed job host. No-op for a direct caller.
    """

    raw = os.environ.get("LREKIT_SUPERVISOR_PID")
    try:
        expected = int(raw) if raw else 0
    except ValueError:
        expected = 0
    if expected <= 1:
        return False
    if os.getppid() != expected:
        _die_orphaned(expected)
    if sys.platform.startswith("linux"):
        _linux_group_guard(expected)
        with contextlib.suppress(Exception):
            import ctypes

            ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG
    if os.getppid() != expected:
        _die_orphaned(expected)
    _cancel.start_helper_thread(_supervisor_watch_loop, name="lrekit-supervisor-watch", args=(expected,))
    return True


def _supervisor_watch_loop(expected: int) -> None:
    while True:
        time.sleep(SUPERVISOR_WATCH_S)
        if os.getppid() != expected:
            _die_orphaned(expected)
            return


def _die_orphaned(supervisor: int) -> None:
    """SIGKILL the job host's descendants, then the job host (its supervisor is gone)."""

    with contextlib.suppress(Exception):
        _log(f"supervisor {supervisor} is gone; killing the job host and its descendants")
    with contextlib.suppress(Exception):
        _proc.kill_tree(os.getpid(), signal.SIGKILL)
    os.kill(os.getpid(), signal.SIGKILL)


def _install_job_host_signals(token: Any) -> dict[int, Any]:
    """Recording SIGTERM handler (``token.install_sigterm_handler``), SIGUSR1 ignored."""

    if threading.current_thread() is not threading.main_thread():
        return {}
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGUSR1)}
    token.install_sigterm_handler()
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    return saved


def _quiet_job_host_signals() -> None:
    """SIGTERM -> flag-free no-op, SIGUSR1 -> ignored: nothing may interrupt outcome.json."""

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda signum, frame: None)
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def _is_legacy_job(job: JobDocument) -> bool:
    return job.job_kind == "engine" and job.workflow == "design_package" and job.legacy_argv is not None


def _unsupported_job(job: JobDocument) -> str:
    what = f"job_kind {job.job_kind!r}" + (f" workflow {job.workflow!r}" if job.workflow else "")
    if job.job_kind == "engine" and job.workflow == "design_package":
        why = "a compiled design_package spec needs the flag compiler (M2); submit legacy_argv instead"
    elif job.job_kind == "engine":
        why = ("execute_engine_job writes its own v1 run record in its own directory; the service "
               "adopts it with the spec compiler (M2)")
    else:
        why = "only engine/design_package jobs carried as legacy_argv run in M1"
    return f"job kind not implemented in M1: {what} ({why})"


def _execute(paths: _store.RunPaths, started: float, token: Any) -> int:
    def refuse(message: str, code: int) -> int:
        _quiet_job_host_signals()
        _write_outcome(paths, LegacyOutcome(
            exit_code=None, duration_s=time.monotonic() - started, summary_present=False,
            exception=message, error=message))
        _log(message)
        return code

    expected = os.environ.get("LREKIT_EXPECTED_LREKIT_PATH")
    actual = str(_store.canonical_path(_lrekit_dir()))
    if expected and str(_store.canonical_path(expected)) != actual:
        return refuse(f"lrekit imported from {actual}, expected {expected}", EXIT_INVALID_JOB)
    try:
        job = JobDocument.from_dict(json.loads(paths.job.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:
        return refuse(f"invalid job.json: {exc}", EXIT_INVALID_JOB)
    if not _is_legacy_job(job):
        return refuse(_unsupported_job(job), 0)

    sink = _events.EventSink(paths.events, paths.run_id)
    # Heartbeat only while the heavy stack imports: once run_legacy attaches
    # the banner bridge, the bridge's own heartbeat thread takes over.
    stop = threading.Event()
    heartbeat = threading.Thread(target=sink.heartbeat_forever, args=(stop,),
                                 name="lrekit-heartbeat", daemon=True)
    heartbeat.start()
    try:
        prepare_process(paths.root)
    except Exception as exc:
        return refuse(f"could not prepare the job process: {type(exc).__name__}: {exc}", 0)
    finally:
        stop.set()
        heartbeat.join(timeout=5.0)
    try:
        token.check()            # cancelled during the import: do not import the runner
    except _cancel.CancelledError as exc:
        request = token.read()
        sink.emit("cancel_requested", payload={
            "hard": request.hard if request is not None else exc.trigger == "sigterm",
            "reason": request.reason if request is not None else exc.reason, "trigger": exc.trigger})
        raise
    try:
        outcome = _legacy.run_legacy(job, paths, sink=sink, cancel=token)
    except Exception as exc:  # a defect in the adapter, not a runner failure
        text = f"job host error: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        outcome = LegacyOutcome(
            exit_code=None, duration_s=time.monotonic() - started,
            summary_present=_legacy.read_summary(paths.out) is not None,
            exception=text, error=text)
    _quiet_job_host_signals()
    _write_outcome(paths, outcome)
    with contextlib.suppress(Exception):
        sink.close()
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: ``<run_dir>`` (supervisor) or ``--exec <run_dir>`` (job host).

    The run directory must be an absolute path.  Anything else exits
    ``EXIT_INVALID_JOB`` with a usage line on stderr.
    """

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == JOB_HOST_FLAG:
        role, raw = "exec", args[1]
    elif len(args) == 1 and not args[0].startswith("-"):
        role, raw = "supervise", args[0]
    else:
        print(_USAGE, file=sys.stderr)
        return EXIT_INVALID_JOB
    if not os.path.isabs(raw):
        print(f"error: the run directory must be an absolute path, got {raw!r}\n{_USAGE}", file=sys.stderr)
        return EXIT_INVALID_JOB
    run_dir = Path(raw)
    if not run_dir.is_dir():
        print(f"error: no run directory at {run_dir}", file=sys.stderr)
        return EXIT_INVALID_JOB
    return execute(run_dir) if role == "exec" else supervise(run_dir)


if __name__ == "__main__":  # pragma: no cover - process entry
    raise SystemExit(main())
