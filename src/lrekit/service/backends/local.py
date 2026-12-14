"""LocalBackend: run workers as subprocesses on this machine (plan §4 "Local").

Design (M1):

* **Launch.**  ``Popen(worker_command(run_dir), start_new_session=True,
  stdin=DEVNULL, stdout/stderr -> <run_dir>/worker.stdio.log, cwd=run_dir,
  env=worker_env(run_dir))`` starts the worker's *supervisor*
  (``worker.supervise``), which leads a new process group containing it and
  its job host.  A new session lets a hard cancel signal the whole group
  and lets workers survive an API restart (they are re-attached from
  ``backend.json`` and the manifest).  Right after ``Popen`` the backend
  writes ``<run_dir>/backend.json`` (a ``BackendHandle``: ``native_id`` =
  supervisor pid, ``extra`` = ``{"pgid", "host", "start"}``); it is the only
  writer of that file and never writes the manifest of a launched run.
* **Process identity.**  A pid is never trusted on its own: pids are reused
  (about 26 000 per hour on this Mac, so the space wraps in hours; a reboot
  restarts it) and most macOS processes lead their own group, so "pid ==
  pgid" proves nothing.  ``extra["start"]`` is the supervisor's
  ``_proc.process_start`` token, also kept in its :class:`LocalReservation`,
  and every liveness answer and every signal goes through
  ``_proc.same_process(pid, start, pgid=...)``.  The supervisor records its
  job host the same way in the manifest (``backend.extra["job_host"] =
  {"pid", "start"}``, :data:`JOB_HOST_EXTRA_KEY`).  A handle without a token
  (written before tokens existed) is never signalled; for status it is
  "gone" when it was submitted before the current boot, else judged by
  ``pid_alive(pid, pgid=pgid)`` as before.
* **Admission is store-wide and cross-process.**  Every LocalBackend
  instance, in any process (API, CLI, tests, a finishing supervisor),
  admits and dispatches under ``_io.locked(<store>/local/admission.lock)``
  against the reservations in ``<store>/local/running.json``
  (:class:`LocalReservation` per running run).  Reservations are pruned
  under the lock when the worker's process group is empty
  (``_proc.group_pids(pgid) == []``: an orphaned job host still holds its
  memory) or the run's manifest is terminal.  A run starts only when the
  number of running runs is below ``max_concurrent`` (default 1) and its
  ``ResourceRequest`` fits the remaining CPU/RAM budget (default: all CPUs
  and 75 % of physical RAM; on the 18 GB Mac that keeps a 12 GB
  ``--regen-brep`` job from starting next to a 6 GB one, whichever process
  submitted them).  Every process should use the same budget; jobs started
  outside the store (other agents' ``heavy_run.py`` jobs) are not counted.
  A missing or unreadable ``running.json`` is rebuilt from the run
  directories (``backend.json`` + non-terminal manifest + live worker).
  "Live" means the supervisor (or its recorded job host, which still holds
  memory) passes ``_proc.same_process``.
* **Queue.**  A run that does not fit stays ``queued`` in its manifest with
  no ``backend.json``.  :func:`dispatch_pending` scans
  ``<store>/runs/*/manifest.json`` for queued local runs in run-id order
  (= submission order) and launches them strictly FIFO (it stops at the
  first that does not fit, so a large job is not starved; a run this
  backend could *never* admit is passed over rather than blocking the
  queue).  It is called by ``api.submit`` (through :meth:`LocalBackend.submit`),
  by every supervisor when its run ends, by ``api.wait`` each poll, and by
  the API's dispatcher loop (M3) -- so the queue drains even when the
  submitting process has exited.
* **Launch under the run lock.**  For each candidate the dispatcher takes
  ``<run_dir>/.lock`` (after the admission lock; never the reverse),
  re-reads the manifest, skips it unless still ``queued`` with no
  ``backend.json``, ends it ``cancelled`` directly if ``CANCEL`` exists,
  else ``Popen``s, writes ``backend.json`` and the reservation, and
  releases.  The supervisor's own queued -> running transition takes the
  same run lock, so it starts only after ``backend.json`` exists.
* **Which code a queued run gets.**  Unless ``src_root`` is given
  explicitly, the worker's ``PYTHONPATH`` is the parent of the
  ``lrekit_path`` recorded in the run's ``provenance.json`` (the
  submitter's tree), falling back to the tree this process imported.  So a
  queued run dispatched later by another process (a finishing supervisor
  from a different worktree) still imports the code it was submitted with.
* **Enforcement** of ``mem_gb``/``walltime_s`` is the supervisor's job
  (``worker.supervise`` step 5), not this class's: it must keep working
  when the API process is gone, and from a separate process it is not
  starved by GIL-holding native calls in the job host.
* **Lifetime tie.**  ``LocalBackend(tie_to_submitter=True)`` (or
  ``api.submit(tie_to_submitter=True)``) makes ``api.submit`` record
  ``tie_to_pid = os.getpid()`` in the queued manifest's ``backend.extra``;
  :meth:`LocalBackend.worker_env` passes it on as ``LREKIT_TIE_TO_PID`` and
  the supervisor cancels the run (reason ``submitter_lost``) once that pid
  is gone.  The shared ``heavy_run.py`` watchdog kills with ``os.killpg``
  on *its* child's group, which a worker in its own session escapes, and
  once the submitter (pytest) dies the worker is reparented to launchd and
  leaves the watchdog's ppid-tree accounting.  Tests, CLI ``--wait``
  submits and anything run under the watchdog must therefore use
  ``tie_to_submitter=True``; the long-lived API server uses the default
  ``False`` so its workers survive restarts.  Slow and parity tests also
  hard-cancel every run they created in teardown.
* **Status** = manifest first (terminal wins); else no ``backend.json`` ->
  ``queued``; supervisor alive (for a supervisor this process launched for
  this run, ``Popen.poll()``; else ``_proc.same_process``) -> ``running``;
  supervisor gone but its recorded job host (or a descendant of it) still
  alive -> those exact pids are SIGKILLed (an orphan cannot finish the run
  and may still append to ``events.jsonl``) and the answer is ``running``
  until they are gone; otherwise -> ``lost``.  Never a bare ``killpg`` on a
  recorded group id: after the group ended, that number can name somebody
  else's group.  So ``api.status`` writes a lost run's manifest and events
  only once no process of that worker can write them (single-writer rule).
  (The job host also kills itself when its supervisor dies, see
  ``worker.execute``, so the orphan case is a backstop.)  Supervisors this
  process launched are reaped on every status/dispatch call, and forgotten
  once reaped (their exit status is kept per run).
* **Cancel.**  Nothing is written into a run whose manifest has ended (the
  check and the ``CANCEL`` write happen under the run lock).  Soft =
  ``CANCEL`` file (the job host's watcher stops the runner at the next
  bytecode boundary; the supervisor escalates a soft cancel that is not
  honoured within ``worker.SOFT_CANCEL_ESCALATE_S``).  Hard = ``CANCEL``
  with ``hard=True``, then, if the supervisor passes ``same_process``,
  ``os.killpg(pgid, SIGTERM)`` (a live leader proves the group is ours): the
  job host raises ``CancelledError("sigterm")`` and the supervisor escalates
  to SIGKILL of the job host after ``kill_grace_s`` and still finalises.
  Only if the same supervisor is still alive ``kill_grace_s +
  supervisor_finalise_s`` later does the backend ``killpg(pgid, SIGKILL)``,
  from a small double-forked helper (so the call returns at once, the
  deadline holds even if the caller exits, and launchd reaps the helper)
  that re-checks the start token before it signals; ``api.status`` then
  ends the run from the ``CANCEL`` file (lost-worker path).

Interpreter isolation caveat (do not "fix" by adding ``-I``): plan §1.6 says
``python -I -m lrekit.service.worker``, but ``-I`` ignores ``PYTHONPATH``,
and ``.venv-jax``'s editable install points at the main checkout's ``src``.
From a worktree, ``-I`` would silently import a different ``lrekit`` (one
without ``lrekit.service`` until this branch merges).  The command therefore
uses ``-s`` (no user site) and ``-P`` (no script/cwd directory on
``sys.path``: with ``cwd=run_dir`` a stray ``.py`` in a run directory would
otherwise shadow stdlib or lrekit modules) plus an explicit ``PYTHONPATH``
set to the ``src`` directory that contains the ``lrekit`` the submitter
imported.  The supervisor re-collects provenance and fails the run if
``lrekit_path`` differs from the submitted one, so a mismatch cannot pass
silently.
"""

from __future__ import annotations

import fnmatch
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from lrekit.service import _proc
from lrekit.service._io import (
    atomic_write_json,
    check_document,
    check_finite,
    check_timestamp,
    dataclass_to_dict,
    locked,
    utc_now_iso,
)
from lrekit.service.backends.base import (
    ArrayHandle,
    BackendCaps,
    BackendHandle,
    BackendStatus,
    FetchReport,
    JobBundle,
    ObjectStore,
    ResourceRequest,
)
from lrekit.service.cancel import CancelToken
from lrekit.service.errors import BackendError
from lrekit.service.events import read_events
from lrekit.service.record import (
    TERMINAL_RUN_STATUSES,
    RunRecordV2,
    end_unstarted,
    publish_final,
    read_manifest,
)
from lrekit.service.store import (
    ADMISSION_LOCK_FILENAME,
    BACKEND_FILENAME,
    EVENTS_FILENAME,
    LOCAL_STATE_DIRNAME,
    LOCK_FILENAME,
    MANIFEST_FILENAME,
    OUT_DIRNAME,
    PROVENANCE_FILENAME,
    RESERVATIONS_FILENAME,
    RUNS_DIRNAME,
    WORKER_STDIO_FILENAME,
    canonical_path,
    check_run_id,
    run_ids,
    store_root,
)

__all__ = [
    "JOB_HOST_EXTRA_KEY",
    "LocalBackend",
    "LocalReservation",
    "QUEUED_PREFIX",
    "RESERVATIONS_SCHEMA_VERSION",
    "SUPERVISOR_FINALISE_S",
    "WORKER_MODULE",
    "dispatch_pending",
    "job_host_identity",
    "read_handle",
    "release_reservation",
]

RESERVATIONS_SCHEMA_VERSION = "1.0.0"

#: Extra time a supervisor gets, after its own kill grace, to write the final
#: manifest before the backend SIGKILLs the whole group.
SUPERVISOR_FINALISE_S = 10.0

#: The module a backend launches (plan §1.6): the worker's supervisor.
WORKER_MODULE = "lrekit.service.worker"

#: ``BackendHandle.native_id`` prefix of a run admitted to the queue but not
#: launched yet (no process, nothing written by the backend).
QUEUED_PREFIX = "queued:"

#: Key of the supervisor's record of its job host in the manifest's
#: ``backend.extra``: ``{"pid": int, "start": <_proc.process_start token>}``.
#: Written by ``worker.supervise`` right after it spawns the job host; read by
#: :meth:`LocalBackend.status`/:meth:`LocalBackend.cancel` to find an orphan
#: that is provably this run's.
JOB_HOST_EXTRA_KEY = "job_host"

#: Removed from the caller's environment before a worker starts (see
#: :meth:`LocalBackend.worker_env`).
_WORKER_ENV_DROP: frozenset[str] = frozenset({
    "PYTHONHOME", "LREKIT_TIE_TO_PID", "LREKIT_SUPERVISOR_PID", "LREKIT_EXPECTED_LREKIT_PATH",
})

#: Hard-cancel deadline helper.  It forks at once and the parent exits (the
#: backend waits for that), so the sleeping grandchild belongs to launchd and
#: never lingers as a zombie of the API process.  After *delay* seconds it
#: SIGKILLs the worker's group only if the supervisor is still the process
#: the handle names (pid, start token, group): ``lrekit.service._proc`` is
#: standard library only, imported from the backend's ``src`` root.
_DELAYED_KILL_SRC = (
    "import os, signal, sys, time\n"
    "if os.fork():\n"
    "    os._exit(0)\n"
    "os.setsid()\n"
    "pid, pgid, start, delay = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4])\n"
    "time.sleep(delay)\n"
    "try:\n"
    "    from lrekit.service import _proc\n"
    "    if _proc.same_process(pid, start, pgid=pgid):\n"
    "        os.killpg(pgid, signal.SIGKILL)\n"
    "except Exception:\n"
    "    pass\n"
    "os._exit(0)\n"
)

#: Supervisors this process launched and has not reaped yet, by run
#: directory (``str``), so they can be reaped (no zombies) and their exit
#: status reported.  Once reaped an entry moves to ``_EXITED`` (bounded): a
#: pid is never looked up on its own, because the number may since name
#: another run's supervisor.  Both guarded by ``_CHILDREN_LOCK``.
_CHILDREN: dict[str, subprocess.Popen] = {}
_EXITED: dict[str, tuple[int, int]] = {}     # run_dir -> (pid, exit status)
_EXITED_MAX = 512
_CHILDREN_LOCK = threading.Lock()


@dataclass(frozen=True)
class LocalReservation:
    """One entry of ``<store>/local/running.json``: a running local worker's resources.

    The file is ``{"schema_version": "1.0.0", "reservations": {run_id:
    LocalReservation.to_dict(), ...}}``, read and written only under the
    admission lock (``_io.atomic_write_json``).  ``pid``/``pgid`` are the
    supervisor's; ``started_at`` is when the backend launched it; ``start``
    is the supervisor's ``_proc.process_start`` token (``None`` only in
    entries written before tokens existed), so a reused pid never keeps a
    reservation alive.
    """

    run_id: str
    pid: int
    pgid: int
    cpus: int
    mem_gb: float
    started_at: str
    start: str | None = None

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        for name in ("pid", "pgid", "cpus"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"LocalReservation.{name} must be an int >= 1")
        mem = check_finite(self.mem_gb, "LocalReservation.mem_gb", allow_none=False)
        if mem <= 0.0:
            raise ValueError("LocalReservation.mem_gb must be positive")
        object.__setattr__(self, "mem_gb", mem)
        check_timestamp(self.started_at, "LocalReservation.started_at")
        if self.started_at is None:
            raise ValueError("LocalReservation.started_at is required")
        if self.start is not None and (not isinstance(self.start, str) or not self.start):
            raise ValueError("LocalReservation.start must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> LocalReservation:
        return cls(**check_document(cls, doc))


# --------------------------------------------------------------------------- #
# Small helpers                                                                 #
# --------------------------------------------------------------------------- #

def _manifest_doc(run_dir: Path) -> dict[str, Any] | None:
    """The raw manifest JSON, or ``None`` if missing/unreadable (cheap; no validation)."""

    try:
        doc = json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _is_terminal(run_dir: Path) -> bool:
    doc = _manifest_doc(run_dir)
    return doc is not None and doc.get("run_status") in TERMINAL_RUN_STATUSES


def read_handle(run_dir: Path) -> BackendHandle | None:
    """``<run_dir>/backend.json`` as a :class:`BackendHandle`, or ``None`` if absent/invalid."""

    try:
        doc = json.loads((Path(run_dir) / BACKEND_FILENAME).read_text(encoding="utf-8"))
        return BackendHandle.from_dict(doc)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError):
        return None


def _pid_pgid(handle: BackendHandle) -> tuple[int, int] | None:
    """Supervisor pid and its group id from a launched handle (``None`` for a queued one)."""

    if handle.native_id.startswith(QUEUED_PREFIX):
        return None
    try:
        pid = int(handle.native_id)
        pgid = int(handle.extra.get("pgid", pid))
    except (TypeError, ValueError):
        return None
    if pid < 1 or pgid < 1:
        return None
    return pid, pgid


def _reap_children() -> None:
    """Poll every supervisor this process launched; forget reaped ones (exit status kept)."""

    with _CHILDREN_LOCK:
        for key, proc in list(_CHILDREN.items()):
            code = proc.poll()
            if code is None:
                continue
            del _CHILDREN[key]
            _EXITED[key] = (proc.pid, code)
            while len(_EXITED) > _EXITED_MAX:
                del _EXITED[next(iter(_EXITED))]


def _child_state(run_dir: Path | str, pid: int) -> tuple[bool, int | None] | None:
    """``(alive, exit_code)`` when this process launched *run_dir*'s supervisor *pid*, else ``None``.

    Keyed by run directory and checked against the pid, so a pid that once
    belonged to one of this process's children and now names another run's
    supervisor is never mistaken for the old child.
    """

    key = str(run_dir)
    with _CHILDREN_LOCK:
        proc = _CHILDREN.get(key)
        if proc is not None and proc.pid == pid:
            code = proc.poll()
            if code is None:
                return True, None
            del _CHILDREN[key]
            _EXITED[key] = (proc.pid, code)
            return False, code
        exited = _EXITED.get(key)
    if exited is not None and exited[0] == pid:
        return False, exited[1]
    return None


def _handle_identity(handle: BackendHandle) -> tuple[int, int, str | None] | None:
    """``(pid, pgid, start token)`` of a launched local handle, else ``None``."""

    ids = _pid_pgid(handle)
    if ids is None:
        return None
    start = handle.extra.get("start")
    return ids[0], ids[1], start if isinstance(start, str) and start else None


def _before_boot(timestamp: str | None) -> bool:
    """True when *timestamp* (ISO-8601 UTC) predates the current boot."""

    booted = _proc.boot_time()
    if booted is None or not timestamp:
        return False
    try:
        when = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return False
    return when < booted


def _supervisor_alive(run_dir: Path, pid: int, pgid: int, start: str | None,
                      launched_at: str | None) -> bool:
    """Is the supervisor this handle names still running?  (Module docstring, "Process identity".)"""

    child = _child_state(run_dir, pid)
    if child is not None:
        return child[0]
    if start is not None:
        return _proc.same_process(pid, start, pgid=pgid)
    # a handle written before start tokens existed: best effort, never signalled
    if _before_boot(launched_at):
        return False
    return _proc.pid_alive(pid, pgid=pgid)


def job_host_identity(run_dir: Path) -> tuple[int, str] | None:
    """``(pid, start token)`` the supervisor recorded for its job host, else ``None``.

    Read from the manifest's ``backend.extra[JOB_HOST_EXTRA_KEY]``.
    """

    doc = _manifest_doc(Path(run_dir)) or {}
    extra = (doc.get("backend") or {}).get("extra") or {}
    entry = extra.get(JOB_HOST_EXTRA_KEY) if isinstance(extra, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    pid, start = entry.get("pid"), entry.get("start")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
        return None
    if not isinstance(start, str) or not start:
        return None
    return pid, start


def _orphans(run_dir: Path, pgid: int) -> list[int]:
    """Live processes of this run's worker left behind by a dead supervisor.

    Only what is provably this run's: the job host the supervisor recorded
    (pid and start token still match, still in group *pgid*) and its
    descendants in that group.  Anything else in a group with that number is
    somebody else's (the number is free for reuse once the worker's group
    ended), so it is never returned.
    """

    host = job_host_identity(run_dir)
    if host is None or not _proc.same_process(host[0], host[1], pgid=pgid):
        return []
    members = set(_proc.group_pids(pgid))
    me = os.getpid()
    return [pid for pid in _proc.tree_pids(host[0]) if pid in members and pid != me]


def _worker_alive(run_dir: Path, handle: BackendHandle) -> bool:
    """Supervisor alive, or its recorded job host (orphaned, still holding memory)."""

    identity = _handle_identity(handle)
    if identity is None:
        return False
    pid, pgid, start = identity
    if _supervisor_alive(run_dir, pid, pgid, start, handle.submitted_at):
        return True
    return bool(_orphans(run_dir, pgid))


def _kill_pids(pids: Sequence[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _physical_memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, OSError, ValueError):
        pass
    try:  # macOS without SC_PHYS_PAGES
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                             timeout=5, check=True).stdout
        return int(out.strip()) / 2**30
    except (OSError, ValueError, subprocess.SubprocessError):
        return 8.0


def _normalised_arch() -> tuple[str, ...]:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return ("arm64",)
    if machine in ("x86_64", "amd64"):
        return ("x86_64",)
    return ()


def _imported_src_root() -> Path:
    import lrekit

    return canonical_path(Path(lrekit.__file__).parent).parent


def _repository_root(src_root: Path) -> Path | None:
    """Checkout root holding ``src_root`` (same rule as ``lrekit.paths.repository_root``)."""

    for parent in (src_root / "lrekit").parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "lrekit").is_dir():
            return parent
    return None


def _store_of(run_dir: Path) -> Path:
    if run_dir.parent.name != RUNS_DIRNAME:
        raise BackendError(f"{run_dir} is not a run directory (<store>/{RUNS_DIRNAME}/<run_id>)")
    return run_dir.parent.parent


# --------------------------------------------------------------------------- #
# Reservations (admission state)                                                #
# --------------------------------------------------------------------------- #

def _state_dir(store: Path) -> Path:
    path = Path(store) / LOCAL_STATE_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_reservations(store: Path) -> dict[str, LocalReservation]:
    """Reservations from ``running.json``; rebuilt from the run directories if missing/bad."""

    path = _state_dir(store) / RESERVATIONS_FILENAME
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") != RESERVATIONS_SCHEMA_VERSION:
            raise ValueError("reservations schema mismatch")
        return {run_id: LocalReservation.from_dict(entry)
                for run_id, entry in dict(doc["reservations"]).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return _rebuild_reservations(store)


def _rebuild_reservations(store: Path) -> dict[str, LocalReservation]:
    out: dict[str, LocalReservation] = {}
    for run_id in run_ids(store):
        run_dir = Path(store) / RUNS_DIRNAME / run_id
        handle = read_handle(run_dir)
        identity = _handle_identity(handle) if handle is not None and handle.backend == "local" else None
        if identity is None or _is_terminal(run_dir) or not _worker_alive(run_dir, handle):
            continue
        res = _record_resources(run_dir)
        out[run_id] = LocalReservation(run_id, identity[0], identity[1], res.cpus, res.mem_gb,
                                       handle.submitted_at, identity[2])
    return out


def _save_reservations(store: Path, reservations: Mapping[str, LocalReservation]) -> None:
    atomic_write_json(_state_dir(store) / RESERVATIONS_FILENAME, {
        "schema_version": RESERVATIONS_SCHEMA_VERSION,
        "reservations": {k: v.to_dict() for k, v in sorted(reservations.items())},
    })


def _reservation_alive(run_dir: Path, entry: LocalReservation) -> bool:
    """The reserved worker still runs: its supervisor, or its recorded orphaned job host."""

    if _supervisor_alive(run_dir, entry.pid, entry.pgid, entry.start, entry.started_at):
        return True
    return bool(_orphans(run_dir, entry.pgid))


def _prune(store: Path, reservations: Mapping[str, LocalReservation]) -> dict[str, LocalReservation]:
    """Drop reservations whose worker is gone (identity-checked) or whose manifest is terminal."""

    _reap_children()
    kept: dict[str, LocalReservation] = {}
    for run_id, entry in reservations.items():
        run_dir = Path(store) / RUNS_DIRNAME / run_id
        if _is_terminal(run_dir) or not _reservation_alive(run_dir, entry):
            continue
        kept[run_id] = entry
    return kept


def _record_resources(run_dir: Path) -> ResourceRequest:
    doc = _manifest_doc(run_dir) or {}
    backend = doc.get("backend") or {}
    try:
        if backend.get("resources") is not None:
            return ResourceRequest.from_dict(backend["resources"])
    except (ValueError, TypeError):
        pass
    return ResourceRequest()


def release_reservation(store: Path | str, run_id: str) -> None:
    """Drop *run_id*'s reservation under the admission lock (no-op if absent).

    Called by the supervisor at the end of its run, before
    :func:`dispatch_pending`.  Pruning by group liveness covers supervisors
    that died without calling it.
    """

    root = store_root(store)
    check_run_id(run_id)
    with locked(_state_dir(root) / ADMISSION_LOCK_FILENAME):
        reservations = _load_reservations(root)
        if reservations.pop(run_id, None) is not None:
            _save_reservations(root, reservations)


def dispatch_pending(store: Path | str | None = None, *,
                     backend: LocalBackend | None = None) -> list[BackendHandle]:
    """Launch queued local runs that now fit, FIFO; return the handles launched.

    See the module docstring ("Queue", "Launch under the run lock").  Uses a
    default ``LocalBackend()`` when *backend* is ``None``.  Safe to call from
    any process at any time, concurrently: the admission lock serialises it.
    Errors: ``errors.BackendError`` for a ``Popen`` failure, raised after the
    scan (that run is ended ``failed`` with the error, the scan continues,
    and the exception's ``launched`` attribute holds the handles that did
    start).
    """

    chosen = backend if backend is not None else LocalBackend()
    launched, failures = chosen._dispatch(store_root(store))
    if failures:
        error = BackendError("; ".join(f"{run_id}: {message}" for run_id, message in failures.items()))
        error.launched = launched  # type: ignore[attr-defined]
        raise error
    return launched


# --------------------------------------------------------------------------- #
# LocalBackend                                                                  #
# --------------------------------------------------------------------------- #

class LocalBackend:
    """``ComputeBackend`` for subprocess workers on the API's machine.

    Constructor: ``LocalBackend(*, python=sys.executable, src_root=None,
    max_cpus=None, max_mem_gb=None, max_concurrent=1, kill_grace_s=10.0,
    supervisor_finalise_s=SUPERVISOR_FINALISE_S, env=None,
    tie_to_submitter=False, command=None)``.

    * ``src_root`` -- the ``PYTHONPATH`` of every worker; default: the
      parent of the run's recorded ``lrekit_path`` (module docstring),
      else the directory containing the imported ``lrekit`` package.
    * ``max_cpus``/``max_mem_gb`` -- the admission budget, default
      ``os.cpu_count()`` and 75 % of physical memory; ``max_concurrent``
      -- at most this many local runs at once (default 1: one heavy job at
      a time on the 18 GB Mac).
    * ``kill_grace_s`` -- passed to the supervisor (``LREKIT_KILL_GRACE_S``);
      with ``supervisor_finalise_s`` it sets the hard-cancel deadline.
    * ``env`` -- extra variables on top of ``worker.WORKER_ENV``.
    * ``tie_to_submitter`` -- see the module docstring ("Lifetime tie").
    * ``command`` -- the worker argv *without* the run directory, which is
      appended; default ``[python, "-s", "-m", WORKER_MODULE]``.  For tests
      (a tiny fake worker) and diagnostics; production never sets it.
    """

    name = "local"

    def __init__(self, *, python: str = sys.executable, src_root: Path | None = None,
                 max_cpus: int | None = None, max_mem_gb: float | None = None,
                 max_concurrent: int = 1, kill_grace_s: float = 10.0,
                 supervisor_finalise_s: float = SUPERVISOR_FINALISE_S,
                 env: Mapping[str, str] | None = None,
                 tie_to_submitter: bool = False,
                 command: Sequence[str] | None = None) -> None:
        if not isinstance(python, str) or not python:
            raise ValueError("LocalBackend.python must be an interpreter path")
        self.python = python
        self.src_root = canonical_path(src_root) if src_root is not None else None
        self.max_cpus = int(max_cpus) if max_cpus is not None else (os.cpu_count() or 1)
        if self.max_cpus < 1:
            raise ValueError("LocalBackend.max_cpus must be >= 1")
        mem = max_mem_gb if max_mem_gb is not None else 0.75 * _physical_memory_gb()
        self.max_mem_gb = float(check_finite(mem, "LocalBackend.max_mem_gb", allow_none=False))
        if self.max_mem_gb <= 0.0:
            raise ValueError("LocalBackend.max_mem_gb must be positive")
        if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 1:
            raise ValueError("LocalBackend.max_concurrent must be an int >= 1")
        self.max_concurrent = max_concurrent
        for label, value in (("kill_grace_s", kill_grace_s),
                             ("supervisor_finalise_s", supervisor_finalise_s)):
            if check_finite(value, f"LocalBackend.{label}", allow_none=False) < 0.0:
                raise ValueError(f"LocalBackend.{label} must be non-negative")
        self.kill_grace_s = float(kill_grace_s)
        self.supervisor_finalise_s = float(supervisor_finalise_s)
        self.env = {str(k): str(v) for k, v in dict(env or {}).items()}
        if not isinstance(tie_to_submitter, bool):
            raise ValueError("LocalBackend.tie_to_submitter must be a bool")
        self.tie_to_submitter = tie_to_submitter
        if command is not None:
            if isinstance(command, (str, bytes)):
                raise ValueError("LocalBackend.command must be an argv list, not a string")
            command = [str(token) for token in command]
            if not command:
                raise ValueError("LocalBackend.command must be a non-empty argv list")
        self.command = command
        self._caps = BackendCaps(name="local", cpus=self.max_cpus, mem_gb=self.max_mem_gb,
                                 arch=_normalised_arch(), arrays=True, mpi=False, shared_fs=True)

    # -- launch recipe -------------------------------------------------------- #

    def worker_command(self, run_dir: Path) -> list[str]:
        """``[python, "-s", "-P", "-m", "lrekit.service.worker", str(run_dir)]`` (module docstring).

        Never ``-I``: it would drop ``PYTHONPATH`` and import whatever
        ``lrekit`` the interpreter's site-packages points at.  ``-P`` keeps
        the run directory (the worker's cwd) off ``sys.path``.  With an
        injected ``command`` the run directory is appended to it.
        """

        prefix = (self.command if self.command is not None
                  else [self.python, *_proc.ISOLATION_FLAGS, "-m", WORKER_MODULE])
        return [*prefix, str(run_dir)]

    def src_root_for(self, run_dir: Path) -> Path:
        """The ``src`` directory a worker for *run_dir* must import ``lrekit`` from.

        Explicit ``src_root`` > the parent of ``provenance.json``'s
        ``lrekit_path`` (when that directory still holds ``lrekit``) > the
        tree this process imported.
        """

        if self.src_root is not None:
            return self.src_root
        try:
            doc = json.loads((Path(run_dir) / PROVENANCE_FILENAME).read_text(encoding="utf-8"))
            recorded = Path(str(doc["lrekit_path"]))
            if recorded.is_absolute() and (recorded / "__init__.py").is_file():
                return recorded.parent
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return _imported_src_root()

    def worker_env(self, run_dir: Path) -> dict[str, str]:
        """``os.environ`` minus ``PYTHONHOME``, plus ``worker.WORKER_ENV`` filled for *run_dir*.

        ``MPLBACKEND=Agg``, ``NO_COLOR=1``, ``PYTHONUNBUFFERED=1``,
        ``MPLCONFIGDIR=<run_dir>/.mpl``, ``LREKIT_REPO_ROOT`` (the checkout
        holding the worker's ``src``; omitted outside a checkout),
        ``LREKIT_KILL_GRACE_S`` = ``kill_grace_s``, ``LREKIT_TIE_TO_PID``
        from the manifest's ``backend.extra.tie_to_pid`` when set (removed
        otherwise), then the constructor's ``env``, and finally
        ``PYTHONPATH=<src root>`` as the only entry.  Variables the
        supervisor sets per job host (``LREKIT_SUPERVISOR_PID``,
        ``LREKIT_EXPECTED_LREKIT_PATH``) are removed, so a value inherited
        from an enclosing run can never reach a new one.  The rest of the
        caller's environment is passed through; the variables that can change
        numbers (``JAX_*``, ``XLA_*``) are recorded in ``provenance.json``
        (``numerics_env``), so a difference is visible.
        """

        run_dir = Path(run_dir)
        src_root = self.src_root_for(run_dir)
        env = {k: v for k, v in os.environ.items() if k not in _WORKER_ENV_DROP}
        env.update({
            "MPLBACKEND": "Agg",
            "NO_COLOR": "1",
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": str(run_dir / ".mpl"),
            "LREKIT_KILL_GRACE_S": repr(self.kill_grace_s),
        })
        repo_root = _repository_root(src_root)
        if repo_root is not None:
            env["LREKIT_REPO_ROOT"] = str(repo_root)
        else:
            env.pop("LREKIT_REPO_ROOT", None)
        backend_doc = (_manifest_doc(run_dir) or {}).get("backend") or {}
        tie = (backend_doc.get("extra") or {}).get("tie_to_pid")
        if isinstance(tie, int) and not isinstance(tie, bool) and tie > 0:
            env["LREKIT_TIE_TO_PID"] = str(tie)
        env.update(self.env)
        env["PYTHONPATH"] = str(src_root)
        return env

    def capabilities(self) -> BackendCaps:
        """``BackendCaps(name="local", cpus=max_cpus, mem_gb=max_mem_gb,
        arch=(platform.machine() normalised,), arrays=True, mpi=False,
        shared_fs=True)``."""

        return self._caps

    # -- admission ------------------------------------------------------------- #

    def _fits(self, res: ResourceRequest, reservations: Mapping[str, LocalReservation]) -> bool:
        if len(reservations) >= self.max_concurrent:
            return False
        cpus = sum(r.cpus for r in reservations.values()) + res.cpus
        mem = sum(r.mem_gb for r in reservations.values()) + res.mem_gb
        return cpus <= self.max_cpus and mem <= self.max_mem_gb + 1e-9

    def _dispatch(self, store: Path) -> tuple[list[BackendHandle], dict[str, str]]:
        """One FIFO admission pass over *store*; returns (launched, {run_id: launch error})."""

        store = Path(store)
        launched: list[BackendHandle] = []
        failures: dict[str, str] = {}
        with locked(_state_dir(store) / ADMISSION_LOCK_FILENAME):
            reservations = _prune(store, _load_reservations(store))
            for run_id in run_ids(store):
                run_dir = store / RUNS_DIRNAME / run_id
                if (run_dir / BACKEND_FILENAME).exists():
                    continue
                doc = _manifest_doc(run_dir)
                if (doc is None or doc.get("run_status") != "queued"
                        or (doc.get("backend") or {}).get("name") != self.name):
                    continue
                verdict = self._admit_one(run_dir, reservations)
                if verdict == "stop":
                    break
                if isinstance(verdict, BackendHandle):
                    launched.append(verdict)
                    res = _record_resources(run_dir)
                    pid = int(verdict.native_id)
                    start = verdict.extra.get("start")
                    reservations[run_id] = LocalReservation(run_id, pid, int(verdict.extra["pgid"]),
                                                            res.cpus, res.mem_gb, verdict.submitted_at,
                                                            start if isinstance(start, str) else None)
                    _save_reservations(store, reservations)
                elif isinstance(verdict, tuple):
                    failures[run_id] = verdict[1]
            _save_reservations(store, reservations)
        return launched, failures

    def _admit_one(self, run_dir: Path, reservations: Mapping[str, LocalReservation]) -> Any:
        """Under the run lock: launch, end, skip or stop at one queued run.

        Returns a :class:`BackendHandle` (launched), ``"stop"`` (does not fit
        now: FIFO stops here), ``"skip"`` (not queued any more, never
        admissible here, or ended because of a ``CANCEL`` file) or
        ``("failed", message)`` (launch failed; the run was ended ``failed``).
        """

        with locked(run_dir / LOCK_FILENAME):
            try:
                record = read_manifest(run_dir)
            except (OSError, ValueError):
                return "skip"
            if (record.run_status != "queued" or record.origin != "service"
                    or record.backend is None or record.backend.name != self.name
                    or (run_dir / BACKEND_FILENAME).exists()):
                return "skip"
            request = CancelToken(run_dir).read()
            if request is not None:
                run_status, error = request.run_outcome()
                publish_final(run_dir, end_unstarted(record, run_status=run_status, error=error),
                              cancel_reason=request.reason)
                return "skip"
            res = record.backend.resources or ResourceRequest()
            if self._caps.admits(res):
                return "skip"
            if not self._fits(res, reservations):
                return "stop"
            try:
                return self._launch(run_dir)
            except BackendError as exc:
                message = str(exc)
                publish_final(run_dir, end_unstarted(record, run_status="failed", error=message))
                return ("failed", message)

    def _launch(self, run_dir: Path) -> BackendHandle:
        """``Popen`` the supervisor and write ``backend.json``; the caller holds the run lock."""

        command = self.worker_command(run_dir)
        env = self.worker_env(run_dir)
        try:
            with open(run_dir / WORKER_STDIO_FILENAME, "ab") as stdio:
                proc = subprocess.Popen(
                    command, cwd=str(run_dir), env=env, stdin=subprocess.DEVNULL,
                    stdout=stdio, stderr=subprocess.STDOUT, start_new_session=True,
                    close_fds=True,
                )
        except OSError as exc:
            raise BackendError(f"local backend could not launch the worker: {exc}") from exc
        extra: dict[str, Any] = {"pgid": proc.pid, "host": socket.gethostname()}
        # The child's identity token.  It cannot have been reaped yet (only
        # this process waits for it) and a zombie still has one, so the token
        # is recorded unless the platform gives none; such a handle is never
        # signalled.
        start = _proc.process_start(proc.pid)
        if start is not None:
            extra["start"] = start
        handle = BackendHandle(
            backend=self.name, native_id=str(proc.pid), run_id=run_dir.name,
            run_dir=str(run_dir), submitted_at=utc_now_iso(), extra=extra,
        )
        try:
            atomic_write_json(run_dir / BACKEND_FILENAME, handle.to_dict())
        except BaseException as exc:
            # Without backend.json the supervisor refuses to start anyway; make sure it is gone.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            raise BackendError(f"local backend could not record the worker handle: {exc}") from exc
        with _CHILDREN_LOCK:
            _CHILDREN[str(run_dir)] = proc
            _EXITED.pop(str(run_dir), None)
        return handle

    # -- ComputeBackend --------------------------------------------------------- #

    def submit(self, bundle: JobBundle, res: ResourceRequest) -> BackendHandle:
        """Admit and launch one run now, or leave it queued; return immediately.

        Refuses with ``errors.BackendError`` if ``capabilities().admits(res)``
        reports a reason (the job could never run here).  Otherwise runs one
        FIFO admission pass over the store (earlier queued runs go first):
        launched -> the handle written to ``backend.json`` (``native_id`` =
        supervisor pid, ``extra={"pgid", "host"}``); not admitted -> a handle
        with ``native_id="queued:<run_id>"`` and ``extra={"state": "queued"}``,
        nothing written (``dispatch_pending`` launches it later).  If this
        run's launch failed, the dispatcher has ended it ``failed`` and
        ``BackendError`` is raised.  Needs the queued manifest ``api.submit``
        writes; a run without one is never launched.
        """

        reasons = self._caps.admits(res)
        if reasons:
            raise BackendError("local backend cannot run this job: " + "; ".join(reasons))
        run_dir = Path(bundle.run_dir)
        store = _store_of(run_dir)
        _launched, failures = self._dispatch(store)
        if bundle.run_id in failures:
            raise BackendError(failures[bundle.run_id])
        handle = read_handle(run_dir)
        if handle is not None:
            return handle
        return BackendHandle(self.name, QUEUED_PREFIX + bundle.run_id, bundle.run_id,
                             str(run_dir), utc_now_iso(), {"state": "queued"})

    def submit_array(self, bundles: Sequence[JobBundle], res: ResourceRequest,
                     max_parallel: int) -> ArrayHandle:
        """Submit each bundle; admission decides how many run at once.

        Locally the store-wide admission (``max_concurrent``, CPU/RAM) is
        what limits parallelism; *max_parallel* is recorded on the handle
        and is effective only when it is the smaller bound (M5 arrays run on
        Slurm, where ``%K`` enforces it).
        """

        if not bundles:
            raise ValueError("submit_array needs at least one bundle")
        handles = tuple(self.submit(bundle, res) for bundle in bundles)
        return ArrayHandle(self.name, "array:" + bundles[0].run_id, handles, max_parallel)

    def status(self, h: BackendHandle) -> BackendStatus:
        """Manifest terminal state if any; else ``queued`` without ``backend.json``,
        ``running`` while the supervisor (identity-checked) or its recorded,
        orphaned job host lives (the orphan's exact pids are SIGKILLed), and
        ``lost`` otherwise (module docstring, "Status")."""

        run_dir = Path(h.run_dir)
        now = utc_now_iso()
        handle = read_handle(run_dir)
        native_id = handle.native_id if handle is not None else h.native_id
        _reap_children()
        identity = _handle_identity(handle) if handle is not None else None
        exit_code = None
        if identity is not None:
            child = _child_state(run_dir, identity[0])
            exit_code = child[1] if child is not None else None
        doc = _manifest_doc(run_dir)
        run_status = doc.get("run_status") if doc else None
        if run_status in TERMINAL_RUN_STATUSES:
            state = run_status if run_status != "blocked" else "failed"
            return BackendStatus(state, native_id, now, exit_code=exit_code)
        if handle is None:
            return BackendStatus("queued", native_id, now)
        if identity is None:
            return BackendStatus("lost", native_id, now, detail=f"unusable backend handle {native_id!r}")
        pid, pgid, start = identity
        if _supervisor_alive(run_dir, pid, pgid, start, handle.submitted_at):
            return BackendStatus("running", native_id, now)
        orphans = _orphans(run_dir, pgid)
        if orphans:
            _kill_pids(list(reversed(orphans)), signal.SIGKILL)   # deepest first
            return BackendStatus(
                "running", native_id, now, exit_code=exit_code,
                detail=f"supervisor {pid} exited; orphaned process(es) {orphans} killed",
            )
        if start is None:
            detail = f"supervisor pid {pid} cannot be identified (no start token) or exited"
        else:
            detail = f"supervisor pid {pid} exited"
            if exit_code is not None:
                detail += f" with status {exit_code}" if exit_code >= 0 else f" on signal {-exit_code}"
        detail += " without finishing the run"
        return BackendStatus("lost", native_id, now, exit_code=exit_code, detail=detail)

    def cancel(self, h: BackendHandle, hard: bool = False) -> None:
        """Soft: ``CANCEL``.  Hard: ``CANCEL`` (hard) + SIGTERM to the group; SIGKILL to the
        group only if the same supervisor outlives ``kill_grace_s + supervisor_finalise_s``.

        Returns at once.  A run whose manifest has ended gets nothing (the
        check and the write share the run lock).  A queued run (no
        ``backend.json``) only gets the file; the dispatcher ends it.  Signals
        go only to processes that pass ``_proc.same_process``: the group via
        its live supervisor, else the recorded orphaned job host and its
        descendants (SIGKILL; it cannot finalise anyway).  Raises
        ``errors.BackendError`` if the live group cannot be signalled.
        """

        run_dir = Path(h.run_dir)
        with locked(run_dir / LOCK_FILENAME):
            if _is_terminal(run_dir):
                return
            CancelToken(run_dir).request(hard=hard, reason="user", requested_by="backend", lock=False)
        if not hard:
            return
        handle = read_handle(run_dir)
        identity = _handle_identity(handle) if handle is not None else None
        if identity is None:
            return
        pid, pgid, start = identity
        child = _child_state(run_dir, pid)
        if child is not None:
            confirmed = child[0]    # this process's unreaped child: its pid cannot have been reused
        else:
            confirmed = _proc.same_process(pid, start, pgid=pgid)
        if not confirmed:
            _kill_pids(list(reversed(_orphans(run_dir, pgid))), signal.SIGKILL)
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError as exc:
            # macOS answers EPERM for a group that holds only zombies (a
            # supervisor that has just exited and is not reaped yet).
            if not _proc.group_pids(pgid):
                return
            raise BackendError(f"cannot signal worker group {pgid}: {exc}") from exc
        if start is None:
            return   # cannot be re-identified later: no deadline kill
        self._schedule_deadline_kill(pid, pgid, start)

    def _schedule_deadline_kill(self, pid: int, pgid: int, start: str) -> None:
        """Run :data:`_DELAYED_KILL_SRC`; it double-forks, so this returns at once."""

        delay = self.kill_grace_s + self.supervisor_finalise_s
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHOME"}
        env["PYTHONPATH"] = str(_imported_src_root())
        try:
            subprocess.run(
                [self.python, *_proc.ISOLATION_FLAGS, "-c", _DELAYED_KILL_SRC, str(pid), str(pgid), start,
                 repr(delay)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, close_fds=True, env=env, cwd="/", timeout=30, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendError(f"cannot schedule the hard-cancel deadline: {exc}") from exc

    def stream_events(self, h: BackendHandle, since_seq: int) -> Iterator[Any]:
        """``events.read_events(<run_dir>/events.jsonl, since_seq, follow=True)``."""

        return read_events(Path(h.run_dir) / EVENTS_FILENAME, since_seq, follow=True)

    def fetch_artifacts(self, h: BackendHandle, store: ObjectStore,
                        include: Sequence[str] | None = None) -> FetchReport:
        """Copy the run's artifacts into *store*; local runs already live in the app store.

        An object store whose ``root`` attribute is this run's store root
        is the same place, so nothing is copied (empty report).  Otherwise
        every manifest artifact (``out/<path>``) matching one of the
        *include* globs (all when ``None``) is put under the key
        ``<run_id>/<path>``; keys the store already holds are skipped and
        per-file errors are reported, not raised.
        """

        run_dir = Path(h.run_dir)
        same_root = getattr(store, "root", None)
        if same_root is not None and canonical_path(same_root) == canonical_path(_store_of(run_dir)):
            return FetchReport()
        try:
            record: RunRecordV2 | None = read_manifest(run_dir)
        except (OSError, ValueError):
            record = None
        paths = [a.path for a in record.artifacts] if record is not None else []
        if include is not None:
            paths = [p for p in paths if any(fnmatch.fnmatch(p, pattern) for pattern in include)]
        fetched: list[str] = []
        skipped: list[str] = []
        failed: dict[str, str] = {}
        total = 0
        for path in paths:
            key = f"{h.run_id}/{path}"
            local = run_dir / OUT_DIRNAME / path
            try:
                if store.exists(key):
                    skipped.append(path)
                    continue
                store.put_file(local, key)
                total += local.stat().st_size
                fetched.append(path)
            except OSError as exc:
                failed[path] = str(exc)
        return FetchReport(tuple(fetched), tuple(skipped), failed, total)
