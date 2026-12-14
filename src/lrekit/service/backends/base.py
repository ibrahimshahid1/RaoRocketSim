"""Compute-backend protocol and its data contracts (plan §4).

A backend launches exactly one thing, ``python -m lrekit.service.worker
<run_dir>``, and reports where that process is.  It never decides a run's
outcome: terminal state comes from the worker-written ``manifest.json``, and
the backend is consulted only for queued, running or lost (plan §4, Slurm
"Accounting gap"; the same rule keeps LocalBackend honest).

Backends: ``local`` (M1, ``backends/local.py``), ``slurm`` over SSH with node01
as head (M5), cloud later.  Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from lrekit.service._io import (
    check_choice,
    check_document,
    check_finite,
    check_timestamp,
    dataclass_to_dict,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from lrekit.service.events import Event

__all__ = [
    "ARCHES",
    "ArrayHandle",
    "BACKEND_NAMES",
    "BACKEND_STATES",
    "BackendCaps",
    "BackendHandle",
    "BackendStatus",
    "ComputeBackend",
    "FetchReport",
    "JobBundle",
    "ObjectStore",
    "ResourceRequest",
    "TERMINAL_BACKEND_STATES",
]

BACKEND_NAMES: tuple[str, ...] = ("local", "slurm", "cloud")
BACKEND_STATES: tuple[str, ...] = ("queued", "running", "succeeded", "failed", "cancelled", "lost")
TERMINAL_BACKEND_STATES = frozenset({"succeeded", "failed", "cancelled", "lost"})
#: node01/02/04 are x86_64; node05 (Lima) and the Mac are arm64.
ARCHES: tuple[str, ...] = ("x86_64", "arm64")


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class ResourceRequest:
    """What one job asks of a backend.

    Defaults come from ``validate()``'s estimate (plan §4: full engine with
    ``--regen-brep`` asks for ``mem_gb >= 12``).  ``cpus`` counts logical CPUs
    (Slurm counts hyperthreads, so ``-c 2`` per physical core).  ``walltime_s``
    ``None`` means the backend default.  ``machine_type`` and ``spot`` are for
    the cloud backend and ignored elsewhere.
    """

    cpus: int = 1
    mem_gb: float = 2.0
    walltime_s: int | None = None
    gpus: int = 0
    nodes: int = 1
    arch: str | None = None
    partition: str | None = None
    exclusive: bool = False
    machine_type: str | None = None
    spot: bool = False

    def __post_init__(self) -> None:
        _positive_int(self.cpus, "ResourceRequest.cpus")
        mem = check_finite(self.mem_gb, "ResourceRequest.mem_gb", allow_none=False)
        if mem <= 0.0:
            raise ValueError("ResourceRequest.mem_gb must be positive")
        object.__setattr__(self, "mem_gb", mem)
        if self.walltime_s is not None:
            _positive_int(self.walltime_s, "ResourceRequest.walltime_s")
        _positive_int(self.gpus, "ResourceRequest.gpus", minimum=0)
        _positive_int(self.nodes, "ResourceRequest.nodes")
        if self.arch is not None:
            check_choice(self.arch, ARCHES, "ResourceRequest.arch")
        for name in ("exclusive", "spot"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"ResourceRequest.{name} must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ResourceRequest:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class BackendCaps:
    """What a backend can offer (plan §4 ``capabilities()``).

    ``shared_fs`` is True when the worker writes the run directory the API
    reads (LocalBackend; Slurm over NFS from node01, owner decision
    2026-12-12), which is what makes events live.
    """

    name: str
    cpus: int
    mem_gb: float
    gpus: int = 0
    arch: tuple[str, ...] = ()
    arrays: bool = False
    mpi: bool = False
    max_walltime_s: int | None = None
    max_nodes: int = 1
    shared_fs: bool = True

    def __post_init__(self) -> None:
        check_choice(self.name, BACKEND_NAMES, "BackendCaps.name")
        _positive_int(self.cpus, "BackendCaps.cpus")
        mem = check_finite(self.mem_gb, "BackendCaps.mem_gb", allow_none=False)
        if mem <= 0.0:
            raise ValueError("BackendCaps.mem_gb must be positive")
        object.__setattr__(self, "mem_gb", mem)
        _positive_int(self.gpus, "BackendCaps.gpus", minimum=0)
        arch = tuple(self.arch)
        for item in arch:
            check_choice(item, ARCHES, "BackendCaps.arch")
        object.__setattr__(self, "arch", arch)
        if self.max_walltime_s is not None:
            _positive_int(self.max_walltime_s, "BackendCaps.max_walltime_s")
        _positive_int(self.max_nodes, "BackendCaps.max_nodes")
        for name in ("arrays", "mpi", "shared_fs"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"BackendCaps.{name} must be a bool")

    def admits(self, request: ResourceRequest) -> list[str]:
        """Reasons *request* can never run here (empty list = admissible)."""

        reasons = []
        if request.cpus > self.cpus:
            reasons.append(f"needs {request.cpus} cpus, backend has {self.cpus}")
        if request.mem_gb > self.mem_gb:
            reasons.append(f"needs {request.mem_gb:g} GB, backend has {self.mem_gb:g} GB")
        if request.gpus > self.gpus:
            reasons.append(f"needs {request.gpus} gpus, backend has {self.gpus}")
        if request.nodes > self.max_nodes:
            reasons.append(f"needs {request.nodes} nodes, backend allows {self.max_nodes}")
        if request.arch is not None and self.arch and request.arch not in self.arch:
            reasons.append(f"needs arch {request.arch}, backend offers {', '.join(self.arch)}")
        if (request.walltime_s is not None and self.max_walltime_s is not None
                and request.walltime_s > self.max_walltime_s):
            reasons.append(f"needs {request.walltime_s} s walltime, backend allows {self.max_walltime_s} s")
        return reasons

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> BackendCaps:
        data = check_document(cls, doc)
        data["arch"] = tuple(data.get("arch", ()))
        return cls(**data)


@dataclass(frozen=True)
class JobBundle:
    """What a backend ships: the run directory (plan §4).

    ``run_dir`` holds ``job.json`` and ``provenance.json``; ``env_lock_sha256``
    names the environment the worker must run in (uv lock, M0) so Slurm nodes
    can build or reuse ``/scratch/rrs/envs/<hash>``.  ``git_sha`` lets a remote
    node fetch code as ``git archive <sha>`` (clean by construction).
    """

    run_id: str
    run_dir: str
    env_lock_sha256: str | None = None
    git_sha: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("JobBundle.run_id must be a non-empty string")
        if not isinstance(self.run_dir, str) or not Path(self.run_dir).is_absolute():
            raise ValueError("JobBundle.run_dir must be an absolute path string")

    @property
    def job_path(self) -> Path:
        return Path(self.run_dir) / "job.json"

    @property
    def provenance_path(self) -> Path:
        return Path(self.run_dir) / "provenance.json"

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> JobBundle:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class BackendHandle:
    """A submitted job as the backend knows it.

    ``native_id``: the worker's *supervisor* pid (local; it leads the
    worker's process group) or the Slurm job id.  ``extra`` carries backend
    specifics needed to act on the job later, e.g. ``{"pgid": 4242, "host":
    "mac"}`` for local or ``{"host": "node01"}`` for Slurm.  Persisted in
    ``<run_dir>/backend.json``, written once by the backend that launched the
    worker and by nothing else (the single-writer rule, ``store`` module
    docstring), so an API restart can re-attach without touching
    ``manifest.json``.
    """

    backend: str
    native_id: str
    run_id: str
    run_dir: str
    submitted_at: str
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_choice(self.backend, BACKEND_NAMES, "BackendHandle.backend")
        if not isinstance(self.native_id, str) or not self.native_id:
            raise ValueError("BackendHandle.native_id must be a non-empty string")
        check_timestamp(self.submitted_at, "BackendHandle.submitted_at")
        object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> BackendHandle:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class ArrayHandle:
    """An array submission: one native id plus one handle per member (plan §4 arrays)."""

    backend: str
    native_id: str
    members: tuple[BackendHandle, ...]
    max_parallel: int

    def __post_init__(self) -> None:
        check_choice(self.backend, BACKEND_NAMES, "ArrayHandle.backend")
        members = tuple(self.members)
        if not members or any(not isinstance(m, BackendHandle) for m in members):
            raise ValueError("ArrayHandle.members must be a non-empty tuple of BackendHandle")
        object.__setattr__(self, "members", members)
        _positive_int(self.max_parallel, "ArrayHandle.max_parallel")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ArrayHandle:
        data = check_document(cls, doc)
        data["members"] = tuple(BackendHandle.from_dict(m) for m in data["members"])
        return cls(**data)


@dataclass(frozen=True)
class BackendStatus:
    """The backend's view of a job: where the process is, not how the run went.

    ``lost`` means the backend no longer knows the job (supervisor pid gone,
    or Slurm has forgotten it) while the manifest is not terminal.
    ``api.status`` then ends the run under the run lock: from the ``CANCEL``
    file if one exists (``CancelRequest.run_outcome()``: a user cancel ends
    ``cancelled``, a memory/walltime/submitter_lost request ``failed`` with
    its detail), else ``failed`` with ``"worker lost: <detail>"``.
    """

    state: str
    native_id: str
    observed_at: str
    exit_code: int | None = None
    detail: str | None = None
    nodes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_choice(self.state, BACKEND_STATES, "BackendStatus.state")
        check_timestamp(self.observed_at, "BackendStatus.observed_at")
        if self.exit_code is not None and (isinstance(self.exit_code, bool)
                                           or not isinstance(self.exit_code, int)):
            raise ValueError("BackendStatus.exit_code must be an int or None")
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_BACKEND_STATES

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> BackendStatus:
        data = check_document(cls, doc)
        data["nodes"] = tuple(data.get("nodes", ()))
        return cls(**data)


@dataclass(frozen=True)
class FetchReport:
    """Result of copying a run's artifacts into an object store."""

    fetched: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    failed: Mapping[str, str] = field(default_factory=dict)
    bytes: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "fetched", tuple(self.fetched))
        object.__setattr__(self, "skipped", tuple(self.skipped))
        object.__setattr__(self, "failed", dict(self.failed))
        _positive_int(self.bytes, "FetchReport.bytes", minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> FetchReport:
        return cls(**check_document(cls, doc))


@runtime_checkable
class ObjectStore(Protocol):
    """Where artifacts end up (filesystem now; MinIO/S3/GCS later, plan §4)."""

    def put_file(self, local_path: Path, key: str) -> str:
        """Store *local_path* under *key*; return its sha256 hex."""
        ...

    def exists(self, key: str) -> bool:
        """True when *key* is present."""
        ...


@runtime_checkable
class ComputeBackend(Protocol):
    """A place jobs run (plan §4).  Implementations: ``LocalBackend`` (M1), ``SlurmBackend`` (M5).

    Contract shared by every method:

    * a backend launches only ``python -s -m lrekit.service.worker <run_dir>``
      (the supervisor; it spawns its own job host);
    * it never writes ``manifest.json`` or ``events.jsonl``; the only file it
      writes in a run directory is ``backend.json`` (its handle), once, at
      launch.  A vanished worker is reported as ``lost`` by :meth:`status`
      and ended by ``api.status``, not by the backend;
    * errors talking to the scheduler raise ``errors.BackendError``.
    """

    name: str

    def capabilities(self) -> BackendCaps:
        """Static description of what this backend can run."""
        ...

    def submit(self, bundle: JobBundle, res: ResourceRequest) -> BackendHandle:
        """Start one worker for *bundle*; return without waiting for it."""
        ...

    def submit_array(self, bundles: Sequence[JobBundle], res: ResourceRequest,
                     max_parallel: int) -> ArrayHandle:
        """Start one worker per bundle, at most *max_parallel* at a time."""
        ...

    def status(self, h: BackendHandle) -> BackendStatus:
        """Where the worker process is now (queued/running/.../lost)."""
        ...

    def cancel(self, h: BackendHandle, hard: bool = False) -> None:
        """Soft: let the worker stop at a boundary.  Hard: SIGTERM then SIGKILL."""
        ...

    def stream_events(self, h: BackendHandle, since_seq: int) -> Iterator["Event"]:
        """Events with ``seq > since_seq`` from the run's ``events.jsonl``."""
        ...

    def fetch_artifacts(self, h: BackendHandle, store: ObjectStore,
                        include: Sequence[str] | None = None) -> FetchReport:
        """Copy the run's artifacts (optionally only *include* globs) into *store*."""
        ...
