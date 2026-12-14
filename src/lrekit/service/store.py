"""App store root, run-directory layout and run ids.

The store is the service's own storage, never ``builds/``:

    <store>/runs/<run_id>/        one directory per run (plan §1.4, immutable once ended)
        job.json                  the submitted JobDocument (record.JobDocument), staged form
        manifest.json             RunRecordV2, schema 2.0.0 (single writer, see below)
        provenance.json           git/deps/platform as seen at submission (plan §1.6)
        worker_provenance.json    only when the worker saw different code than submit did
        backend.json              the backend's handle (BackendHandle), once launched
        events.jsonl              append-only event log (plan §1.6)
        log.txt                   raw stdout/stderr of the job host (banner bridge)
        native.stdout.log         raw native fd 1 output of the job host (C/Fortran, subprocesses;
        native.stderr.log           fd 2, e.g. a faulthandler traceback); tailed into log.txt
        worker.stdio.log          stdout/stderr of the supervisor process itself
        outcome.json              what the job host observed (legacy.LegacyOutcome)
        CANCEL                    present once a cancel was requested (cancel.CancelRequest)
        .lock                     fcntl lock file for manifest/events writers (_io.locked)
        inputs/                   input files staged at submission (record.InputRef)
        out/                      the deliverables (legacy: the runner's --out)
        viewer/                   GLB/VTKJS derivatives (plan §5)
        .mpl/                     the job host's MPLCONFIGDIR
    <store>/jax_cache/<hex>/      JAX compilation cache per software_id (worker.JAX_CACHE_DIRNAME)
    <store>/backfill/<id>/        manifest.inferred.json for an existing build (plan §6)
    <store>/local/                LocalBackend's cross-process admission state
        admission.lock            fcntl lock serialising admission and dispatch
        running.json              reservations of running local workers

Writers (the single-writer rule).  Before launch, ``api.submit`` writes
``job.json``, ``provenance.json`` and the ``queued`` manifest.  From the
moment a backend launches the worker (``backend.json`` exists), the worker's
supervisor is the only writer of ``manifest.json``, and the supervisor plus
its job host are the only writers of ``events.jsonl`` (never at the same
time).  The API writes those two files again only when no worker can exist
-- a queued run cancelled before launch, or a lost worker -- and then only
while holding ``.lock`` and after re-reading the manifest under it.
``backend.json`` is written only by the backend that launched the worker.

The root is ``$LREKIT_STORE`` when set, else ``~/.local/share/lrekit/store``.
Tests must pass an explicit temporary root.  Nothing here imports anything
heavier than the standard library.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from lrekit.service.errors import UnknownRunError

__all__ = [
    "ADMISSION_LOCK_FILENAME",
    "BACKEND_FILENAME",
    "BACKFILL_DIRNAME",
    "CANCEL_FILENAME",
    "DEFAULT_STORE",
    "EVENTS_FILENAME",
    "INFERRED_MANIFEST_FILENAME",
    "INPUTS_DIRNAME",
    "JOB_FILENAME",
    "LOCAL_STATE_DIRNAME",
    "LOCK_FILENAME",
    "LOG_FILENAME",
    "MANIFEST_FILENAME",
    "OUTCOME_FILENAME",
    "OUT_DIRNAME",
    "PROVENANCE_FILENAME",
    "RESERVATIONS_FILENAME",
    "RUNS_DIRNAME",
    "RUN_ID_RE",
    "RunPaths",
    "STORE_ENV",
    "VIEWER_DIRNAME",
    "WORKER_PROVENANCE_FILENAME",
    "WORKER_STDIO_FILENAME",
    "backfill_dir",
    "backfill_id",
    "canonical_path",
    "check_run_id",
    "local_state_dir",
    "new_run_id",
    "run_ids",
    "run_paths",
    "store_root",
]

STORE_ENV = "LREKIT_STORE"
DEFAULT_STORE = "~/.local/share/lrekit/store"

RUNS_DIRNAME = "runs"
BACKFILL_DIRNAME = "backfill"
LOCAL_STATE_DIRNAME = "local"

JOB_FILENAME = "job.json"
MANIFEST_FILENAME = "manifest.json"
INFERRED_MANIFEST_FILENAME = "manifest.inferred.json"
PROVENANCE_FILENAME = "provenance.json"
WORKER_PROVENANCE_FILENAME = "worker_provenance.json"
BACKEND_FILENAME = "backend.json"
EVENTS_FILENAME = "events.jsonl"
LOG_FILENAME = "log.txt"
WORKER_STDIO_FILENAME = "worker.stdio.log"
OUTCOME_FILENAME = "outcome.json"
CANCEL_FILENAME = "CANCEL"
LOCK_FILENAME = ".lock"
INPUTS_DIRNAME = "inputs"
OUT_DIRNAME = "out"
VIEWER_DIRNAME = "viewer"

ADMISSION_LOCK_FILENAME = "admission.lock"
RESERVATIONS_FILENAME = "running.json"

#: Run ids are path components, Slurm job names and URL segments, so they are
#: restricted to a conservative alphabet and can never contain ``/`` or ``..``.
#: Service runs use :func:`new_run_id`'s ``YYYYmmddTHHMMSSZ-<12 hex>`` form
#: (sortable by submission time); backfill records use ``bf-<16 hex>``.
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def canonical_path(path: str | os.PathLike[str]) -> Path:
    """Absolute, symlink-free path with the on-disk spelling of every component.

    ``Path.resolve()`` keeps the case it was given on a case-insensitive
    filesystem: on this Mac ``~/Documents/Github/RaoRocketSim`` and
    ``~/documents/github/raorocketsim`` are the same directory (same
    ``st_ino``) but resolve to different strings.  Anything that hashes or
    compares paths (``backfill_id``, the "source is inside the store" check)
    must use this function instead.

    Method: ``resolve()`` first; then, for the longest existing prefix, ask
    the kernel for the stored spelling (``fcntl.F_GETPATH`` on macOS) or,
    where that is unavailable, walk the components and take the directory
    entry whose name matches case- and normalisation-insensitively.  A
    non-existing tail is appended as given.  Never raises for a missing
    path; permission errors fall back to the ``resolve()`` spelling of that
    component.
    """

    resolved = Path(path).expanduser().resolve()
    existing = resolved
    tail: list[str] = []
    while not existing.exists() and existing != existing.parent:
        tail.append(existing.name)
        existing = existing.parent
    canonical = _kernel_spelling(existing) or _walk_spelling(existing)
    for name in reversed(tail):
        canonical = canonical / name
    return canonical


def _kernel_spelling(path: Path) -> Path | None:
    """macOS: the stored spelling via ``F_GETPATH`` on an open descriptor."""

    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    getpath = getattr(fcntl, "F_GETPATH", None)
    if getpath is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        raw = fcntl.fcntl(fd, getpath, bytes(1024))
    except OSError:
        return None
    finally:
        os.close(fd)
    text = raw.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")
    return Path(text) if text.startswith("/") else None


def _fold(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _walk_spelling(path: Path) -> Path:
    """Portable fallback: match each component against its parent's listing."""

    current = Path(path.anchor)
    for part in path.parts[1:]:
        try:
            names = os.listdir(current)
        except OSError:
            names = []
        if part in names:
            current = current / part
            continue
        folded = [n for n in names if _fold(n) == _fold(part)]
        current = current / (folded[0] if len(folded) == 1 else part)
    return current


def store_root(explicit: str | os.PathLike[str] | None = None, *,
               env: Mapping[str, str] | None = None) -> Path:
    """Resolve the store root: *explicit* > ``$LREKIT_STORE`` > the default.

    ``~`` is expanded and the result made canonical (:func:`canonical_path`),
    so two spellings of one store give equal ``RunHandle.run_dir`` strings.
    Nothing is created; the caller (``submit``/backfill) creates directories
    when it writes.  *env* defaults to ``os.environ`` and exists so tests
    never touch the real store.
    """

    environ = os.environ if env is None else env
    raw = explicit if explicit is not None else (environ.get(STORE_ENV) or DEFAULT_STORE)
    return canonical_path(raw)


def local_state_dir(store: str | os.PathLike[str] | None = None) -> Path:
    """``<store>/local``: LocalBackend's admission lock and reservations."""

    return store_root(store) / LOCAL_STATE_DIRNAME


def new_run_id(now: datetime | None = None) -> str:
    """A fresh run id, ``YYYYmmddTHHMMSSZ-<12 hex>`` in UTC.

    Lexicographic order equals submission order, which keeps a plain ``ls
    runs/`` and the builds browser chronological and gives the local
    dispatcher its FIFO order.  The suffix is the microsecond within the
    second as 5 hex digits (``< 0x100000``) followed by 7 random hex digits:
    without the microsecond prefix, two runs submitted in the same second
    would sort by their random suffix and the queue could start the later
    one first.  The 28 random bits make same-microsecond collisions
    negligible; ``RunPaths.create`` still refuses an existing directory.
    """

    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"{moment:%Y%m%dT%H%M%SZ}-{moment.microsecond:05x}{uuid.uuid4().hex[:7]}"


def check_run_id(run_id: object) -> str:
    """Return *run_id* if it matches :data:`RUN_ID_RE`, else raise ``ValueError``."""

    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run id {run_id!r}")
    return run_id


@dataclass(frozen=True)
class RunPaths:
    """Every path of one run directory; pure path arithmetic, no I/O.

    ``root`` is ``<store>/runs/<run_id>``.  All other attributes are derived
    from it, so the layout is defined in exactly one place.
    """

    store: Path
    run_id: str

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        object.__setattr__(self, "store", Path(self.store))

    @property
    def root(self) -> Path:
        return self.store / RUNS_DIRNAME / self.run_id

    @property
    def job(self) -> Path:
        return self.root / JOB_FILENAME

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST_FILENAME

    @property
    def provenance(self) -> Path:
        return self.root / PROVENANCE_FILENAME

    @property
    def worker_provenance(self) -> Path:
        return self.root / WORKER_PROVENANCE_FILENAME

    @property
    def backend(self) -> Path:
        return self.root / BACKEND_FILENAME

    @property
    def events(self) -> Path:
        return self.root / EVENTS_FILENAME

    @property
    def log(self) -> Path:
        return self.root / LOG_FILENAME

    @property
    def worker_stdio(self) -> Path:
        return self.root / WORKER_STDIO_FILENAME

    @property
    def outcome(self) -> Path:
        return self.root / OUTCOME_FILENAME

    @property
    def cancel_flag(self) -> Path:
        return self.root / CANCEL_FILENAME

    @property
    def lock(self) -> Path:
        return self.root / LOCK_FILENAME

    @property
    def inputs(self) -> Path:
        return self.root / INPUTS_DIRNAME

    @property
    def out(self) -> Path:
        return self.root / OUT_DIRNAME

    @property
    def viewer(self) -> Path:
        return self.root / VIEWER_DIRNAME

    def exists(self) -> bool:
        """True when the run directory exists (``manifest.json`` may still be absent)."""

        return self.root.is_dir()

    def create(self) -> RunPaths:
        """Create ``root``, ``out/`` and ``viewer/``; refuse an existing run.

        Raises ``FileExistsError`` if ``root`` already exists: a run id names
        exactly one run, and an existing directory may be an ended (immutable)
        run.  Parents (``<store>/runs``) are created as needed.  ``inputs/``
        is created by input staging only when there is something to stage.
        """

        self.root.parent.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(exist_ok=False)
        self.out.mkdir()
        self.viewer.mkdir()
        return self

    def require(self) -> RunPaths:
        """Return self if the run directory exists, else raise ``UnknownRunError``."""

        if not self.exists():
            raise UnknownRunError(self.run_id, self.store)
        return self


def run_paths(run_id: str, store: str | os.PathLike[str] | None = None) -> RunPaths:
    """``RunPaths`` for *run_id* under :func:`store_root` (*store* overrides)."""

    return RunPaths(store_root(store), run_id)


def run_ids(store: str | os.PathLike[str] | None = None) -> list[str]:
    """Run ids present under ``<store>/runs``, sorted (= submission order for service runs).

    Only directories whose names are valid run ids are listed; stray files
    and temporary names are ignored.  A missing ``runs/`` gives ``[]``.
    Used by the local dispatcher's FIFO scan and by listings.
    """

    runs = store_root(store) / RUNS_DIRNAME
    try:
        entries = list(os.scandir(runs))
    except FileNotFoundError:
        return []
    return sorted(e.name for e in entries if RUN_ID_RE.match(e.name) and e.is_dir())


def backfill_id(source: str | os.PathLike[str]) -> str:
    """Stable id of a backfilled build: ``bf-`` + 16 hex of its canonical path.

    The path is canonicalised with :func:`canonical_path` first, so the two
    spellings of this checkout (``Documents/Github/RaoRocketSim`` and
    ``documents/github/raorocketsim``) give one id, not two entries in the
    builds browser.  The path, not ``(st_dev, st_ino)``, is the identity:
    inode numbers are reused after a directory is deleted, which would let a
    new build inherit an old build's id.  Re-running the backfill on the same
    directory overwrites the same record (backfill records are inferred, not
    runs, so they are not immutable).
    """

    canonical = str(canonical_path(source))
    return "bf-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def backfill_dir(source: str | os.PathLike[str],
                 store: str | os.PathLike[str] | None = None) -> Path:
    """``<store>/backfill/<backfill_id(source)>``: where ``manifest.inferred.json`` goes.

    Never inside *source*: backfill must not write into ``builds/`` (plan §6).
    """

    return store_root(store) / BACKFILL_DIRNAME / backfill_id(source)
