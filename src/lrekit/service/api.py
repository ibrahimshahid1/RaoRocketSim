"""The job service's Python API (plan §1.2): validate, submit, status, cancel, events, artifacts.

No web dependencies: ``apps/api`` (FastAPI, M3) wraps these functions and
derives JSON Schema from the dataclasses with ``pydantic.TypeAdapter``.  The
API process never imports JAX (plan §1.6), so anything that needs the solver
stack (resolving an ``EngineJobSpec``, running the runner) happens in the
worker process, never here.

M1 scope: ``engine`` jobs with ``workflow="design_package"`` carried as
``legacy_argv`` (the four ``examples/cli/*.args`` files), on the ``local``
backend.  Everything else is refused by ``validate`` with a reason.

Backends.  Every entry point takes a backend *name* (``"local"``), or for
``validate``/``submit``/``dispatch_pending`` also a ``ComputeBackend``
instance.  Functions that find a run again later (``status``, ``cancel``,
``wait``) use the backend named in its manifest, looked up with
:func:`get_backend`: the instance registered with :func:`register_backend`
(tests register a ``LocalBackend`` with a fake worker command, a server can
register one with its own budget), else a default ``LocalBackend()``.

Writers: the API writes a run's ``manifest.json``/``events.jsonl`` only
before launch and when no worker can exist (queued cancel, refused submit,
lost worker), always under ``_io.locked(<run_dir>/.lock)`` (``store`` module
docstring).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from lrekit.service import legacy as _legacy
from lrekit.service import provenance as _provenance
from lrekit.service._io import (
    atomic_write_json,
    check_choice,
    check_document,
    check_timestamp,
    dataclass_to_dict,
    locked,
    utc_now_iso,
)
from lrekit.service.backends import local as _local
from lrekit.service.backends.base import (
    BACKEND_NAMES,
    BACKEND_STATES,
    BackendHandle,
    ComputeBackend,
    JobBundle,
    ResourceRequest,
)
from lrekit.service.cancel import CancelRequest, CancelToken
from lrekit.service.errors import BackendError, JobRejectedError, UnknownRunError
from lrekit.service.events import Event, read_events
from lrekit.service.manifest import ARTIFACT_ROLES, COMPONENTS, ArtifactRecord, classify
from lrekit.service.record import (
    APPLICABILITY,
    PACKAGE_STATUSES,
    RUN_STATUSES,
    STAGE_STATUSES,
    TERMINAL_RUN_STATUSES,
    VERDICTS,
    BackendInfo,
    FileRef,
    JobDocument,
    ProvenanceRef,
    RunRecordV2,
    StageRecord,
    blocked_stages,
    end_unstarted,
    publish_final,
    read_manifest,
    write_manifest,
)
from lrekit.service.stage_ids import LEGACY_ALWAYS_RUN, LEGACY_RUNNER_STAGES, check_stage_id
from lrekit.service.subassemblies import (
    SUBASSEMBLIES,
    SubassemblyMembership,
    resolve_membership,
    tag_members,
)
from lrekit.service.store import (
    JOB_FILENAME,
    OUTCOME_FILENAME,
    PROVENANCE_FILENAME,
    RunPaths,
    canonical_path,
    check_run_id,
    new_run_id,
    store_root,
)

__all__ = [
    "LEGACY_PACKAGE_KIND",
    "RunHandle",
    "RunStatus",
    "StageState",
    "ValidationReport",
    "artifacts",
    "cancel",
    "dispatch_pending",
    "events",
    "get_backend",
    "register_backend",
    "status",
    "submit",
    "submit_legacy_argv",
    "validate",
    "wait",
]

#: ``manifest.package_kind`` of a legacy ``design_package`` run: the runner's
#: ``out/`` directory, classified (plan §3 Step 1).
LEGACY_PACKAGE_KIND = "legacy_runner_outputs"


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate` (plan §1.2): no side effects were taken.

    ``ok`` is True exactly when ``errors`` is empty.  ``job`` is the
    normalised :class:`JobDocument` that :func:`submit` would write as
    ``job.json`` (``None`` when the document could not be normalised).
    ``resources`` is the estimate the backend request defaults to.
    ``applicability`` is ``research`` when an override flag or out-of-domain
    request is present (§2 advanced tier, §11 conflict 1), else ``supported``.
    """

    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    job: JobDocument | None = None
    resources: ResourceRequest | None = None
    applicability: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ok, bool):
            raise ValueError("ValidationReport.ok must be a bool")
        errors = tuple(self.errors)
        warnings = tuple(self.warnings)
        if any(not isinstance(e, str) or not e for e in errors + warnings):
            raise ValueError("ValidationReport errors/warnings must be non-empty strings")
        object.__setattr__(self, "errors", errors)
        object.__setattr__(self, "warnings", warnings)
        if self.ok == bool(errors):
            raise ValueError("ValidationReport.ok must be True exactly when there are no errors")
        if self.job is not None and not isinstance(self.job, JobDocument):
            raise ValueError("ValidationReport.job must be a JobDocument")
        if self.resources is not None and not isinstance(self.resources, ResourceRequest):
            raise ValueError("ValidationReport.resources must be a ResourceRequest")
        if self.applicability is not None:
            check_choice(self.applicability, APPLICABILITY, "ValidationReport.applicability")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ValidationReport:
        data = check_document(cls, doc)
        data["errors"] = tuple(data.get("errors", ()))
        data["warnings"] = tuple(data.get("warnings", ()))
        if data.get("job") is not None:
            data["job"] = JobDocument.from_dict(data["job"])
        if data.get("resources") is not None:
            data["resources"] = ResourceRequest.from_dict(data["resources"])
        return cls(**data)


@dataclass(frozen=True)
class RunHandle:
    """What :func:`submit` returns: enough to find the run again.

    ``native_id`` is the backend's id once launched (local: supervisor pid;
    Slurm: job id) and ``None`` while the run waits in the local queue.
    """

    run_id: str
    run_dir: str
    backend: str
    submitted_at: str
    native_id: str | None = None

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        if not isinstance(self.run_dir, str) or not os.path.isabs(self.run_dir):
            raise ValueError("RunHandle.run_dir must be an absolute path string")
        check_choice(self.backend, BACKEND_NAMES, "RunHandle.backend")
        check_timestamp(self.submitted_at, "RunHandle.submitted_at")
        if self.native_id is not None and (not isinstance(self.native_id, str) or not self.native_id):
            raise ValueError("RunHandle.native_id must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> RunHandle:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class StageState:
    """One stage's id and status inside :class:`RunStatus`."""

    id: str
    status: str

    def __post_init__(self) -> None:
        check_stage_id(self.id)
        check_choice(self.status, STAGE_STATUSES, "StageState.status")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> StageState:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class RunStatus:
    """Snapshot returned by :func:`status` (plan §1.2).

    ``run_status``/``verdict``/``package_status``/``stages`` come from
    ``manifest.json``; ``backend_state`` from the backend (``None`` once the
    manifest is terminal and the backend is no longer asked);
    ``current_stage`` and ``last_seq`` from the tail of ``events.jsonl``.
    """

    run_id: str
    run_status: str
    package_status: str
    stages: tuple[StageState, ...] = ()
    verdict: str | None = None
    backend_state: str | None = None
    current_stage: str | None = None
    last_seq: int = 0
    updated_at: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        check_choice(self.run_status, RUN_STATUSES, "RunStatus.run_status")
        check_choice(self.package_status, PACKAGE_STATUSES, "RunStatus.package_status")
        stages = tuple(self.stages)
        if any(not isinstance(s, StageState) for s in stages):
            raise ValueError("RunStatus.stages must be StageState records")
        object.__setattr__(self, "stages", stages)
        if self.verdict is not None:
            check_choice(self.verdict, VERDICTS, "RunStatus.verdict")
        if self.backend_state is not None:
            check_choice(self.backend_state, BACKEND_STATES, "RunStatus.backend_state")
        if self.current_stage is not None:
            check_stage_id(self.current_stage)
        if isinstance(self.last_seq, bool) or not isinstance(self.last_seq, int) or self.last_seq < 0:
            raise ValueError("RunStatus.last_seq must be a non-negative int")
        check_timestamp(self.updated_at, "RunStatus.updated_at")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("RunStatus.error must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> RunStatus:
        data = check_document(cls, doc)
        data["stages"] = tuple(StageState.from_dict(s) for s in data.get("stages", ()))
        return cls(**data)


# --------------------------------------------------------------------------- #
# Backend registry                                                              #
# --------------------------------------------------------------------------- #

_BACKENDS: dict[str, ComputeBackend] = {}
_BACKENDS_LOCK = threading.Lock()


def register_backend(backend: ComputeBackend | None, *, name: str | None = None) -> ComputeBackend | None:
    """Make *backend* the instance used for its name; return the previous registration.

    ``register_backend(None, name="local")`` removes a registration (the
    default ``LocalBackend()`` is used again).  Process-wide; meant for the
    server's start-up and for tests, which restore the previous value.
    """

    key = name if name is not None else getattr(backend, "name", None)
    check_choice(key, BACKEND_NAMES, "backend name")
    with _BACKENDS_LOCK:
        previous = _BACKENDS.get(key)
        if backend is None:
            _BACKENDS.pop(key, None)
        else:
            _BACKENDS[key] = backend
    return previous


def get_backend(backend: str | ComputeBackend = "local") -> ComputeBackend:
    """The backend instance for *backend* (a name or an instance, returned as is).

    Raises ``ValueError`` for a name outside ``BACKEND_NAMES`` and for a
    known backend that is not implemented yet (``slurm`` M5, ``cloud``
    later) and has not been registered.
    """

    if not isinstance(backend, str):
        check_choice(getattr(backend, "name", None), BACKEND_NAMES, "backend name")
        return backend
    check_choice(backend, BACKEND_NAMES, "backend name")
    with _BACKENDS_LOCK:
        found = _BACKENDS.get(backend)
    if found is not None:
        return found
    if backend == "local":
        return _local.LocalBackend()
    raise ValueError(f"backend {backend!r} is not available in M1 (only 'local')")


def _backend_of(record: RunRecordV2) -> ComputeBackend | None:
    name = record.backend.name if record.backend is not None else "local"
    try:
        return get_backend(name)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# validate                                                                      #
# --------------------------------------------------------------------------- #

def _option(token: str) -> str:
    return token.split("=", 1)[0]


def _unstage(job: JobDocument) -> JobDocument:
    """A staged job (``inputs`` present) mapped back to its source files.

    ``job.json`` is always the staged form; re-submitting it must re-stage
    from ``InputRef.source`` (the run-relative ``inputs/...`` path means
    nothing outside that run directory).
    """

    if not job.inputs or job.legacy_argv is None:
        return job
    sources = {(ref.flag, ref.path): ref.source for ref in job.inputs}
    argv = list(job.legacy_argv)
    out: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        option, eq, inline = token.partition("=")
        if eq and (option, inline) in sources:
            out.append(f"{option}={sources[(option, inline)]}")
        elif index + 1 < len(argv) and (token, argv[index + 1]) in sources:
            out.extend([token, sources[(token, argv[index + 1])]])
            index += 1
        else:
            out.append(token)
        index += 1
    return dataclasses.replace(job, legacy_argv=tuple(out), inputs=())


def _path_flag_errors(argv: Sequence[str], submit_cwd: str | None) -> list[str]:
    """Check 4 of :func:`validate`: path-valued flags name readable files (or literals)."""

    flags = _legacy.LEGACY_PATH_FLAGS
    errors: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        option, eq, inline = token.partition("=")
        if option in flags:
            if eq:
                value = inline
            elif index + 1 < len(argv):
                index += 1
                value = argv[index]
            else:
                errors.append(f"{option} needs a value")
                break
            error = _path_value_error(option, value, submit_cwd)
            if error:
                errors.append(error)
        elif option.startswith("--") and len(option) > 2:
            targets = [flag for flag in flags if flag.startswith(option)]
            if targets:
                errors.append(f"{token}: abbreviation of {', '.join(targets)}; write the flag in full "
                              "so its file can be staged into the run directory")
        index += 1
    return errors


def _path_value_error(flag: str, value: str, submit_cwd: str | None) -> str | None:
    if value in _legacy.LEGACY_PATH_FLAGS[flag]:
        return None
    if not value:
        return f"{flag}: empty value"
    path = Path(value)
    if not path.is_absolute():
        if submit_cwd is None:
            return (f"{flag} {value}: a relative path needs submit_cwd "
                    "(submit_legacy_argv sets it, or pass an absolute path)")
        path = Path(submit_cwd) / path
    if not path.is_file():
        return f"{flag} {value}: no such file ({path})"
    return None


def _research_flags(argv: Sequence[str]) -> list[str]:
    """Research overrides present in *argv*, including argparse abbreviations of them."""

    found: list[str] = []
    for token in argv:
        option = _option(token)
        if not option.startswith("--") or len(option) <= 2:
            continue
        for flag in _legacy.LEGACY_RESEARCH_FLAGS:
            if flag.startswith(option) and flag not in found:
                found.append(flag)
    return found


def validate(doc: Mapping[str, Any] | JobDocument, *,
             backend: str | ComputeBackend = "local") -> ValidationReport:
    """Check a job without side effects (plan §1.2).

    Inputs: a job document mapping (``JobDocument.to_dict()`` shape) or a
    :class:`JobDocument`; *backend* whose ``capabilities()`` bound the
    resource estimate.

    Checks, in order, collecting every error rather than stopping at the first:

    1. the document parses as a :class:`JobDocument` (unknown keys refused);
    2. the kind/workflow is implemented: M1 accepts only ``engine`` +
       ``design_package`` with ``legacy_argv``;
    3. ``legacy_argv`` is non-empty (a bare argv starts the runner's
       interactive menu) and ``legacy.refused_tokens`` finds nothing: no
       ``LEGACY_REFUSED_FLAGS`` entry (interactive/TTY/help flags and the
       alternate-mode flags ``--engine-mdo``, ``--engine-mdo-optimize``,
       ``--requirements``, ``--isp-sweep``, ``--mdo-station-study``), no
       abbreviation of one (argparse ``allow_abbrev``), no short cluster
       containing ``-i``/``-h``, no ``--``;
    4. path-valued flags (``legacy.LEGACY_PATH_FLAGS``): each value is a
       literal of that flag or names an existing regular file relative to
       ``submit_cwd`` (absolute values as given); a token that is a proper
       prefix of a path flag is refused ("write the flag in full"), because
       staging only recognises full flag names (no runner flag at 391385c
       is itself such a prefix; a static test keeps it so).  A relative
       value without a ``submit_cwd`` is an error;
    5. ``legacy.LEGACY_RESEARCH_FLAGS`` present (or an abbreviation of
       one) -> warning and ``applicability="research"``;
    6. resource estimate (``legacy.estimate_resources``) admitted by the
       backend's ``BackendCaps.admits``.

    A job that already carries staged ``inputs`` (a ``job.json`` being
    re-submitted) is first mapped back to its ``InputRef.source`` files, so
    the report's ``job`` is always the unstaged form :func:`submit` stages.
    It does not parse the argv with the runner's argparse (that imports the
    runner and JAX); other argparse errors surface as a failed
    ``S02.resolve``/``S03.thermo`` in the run.  Output:
    :class:`ValidationReport`.  Never raises for a bad job; raises
    ``ValueError`` only for an unknown *backend* name (a known but
    unavailable backend, such as ``slurm`` in M1, is reported as an error).
    """

    if isinstance(backend, str):
        check_choice(backend, BACKEND_NAMES, "backend name")
    errors: list[str] = []
    warnings: list[str] = []
    try:
        backend_obj: ComputeBackend | None = get_backend(backend)
    except ValueError as exc:
        backend_obj = None
        errors.append(str(exc))
    try:
        job = doc if isinstance(doc, JobDocument) else JobDocument.from_dict(doc)
    except (ValueError, TypeError) as exc:
        return ValidationReport(False, tuple(errors) + (f"invalid job document: {exc}",))

    if job.job_kind != "engine" or job.workflow != "design_package" or job.legacy_argv is None:
        errors.append(
            f"job_kind {job.job_kind!r} / workflow {job.workflow!r} is not implemented in M1: "
            "only engine design_package jobs carried as legacy_argv run"
        )
        return ValidationReport(False, tuple(errors), job=job)

    job = _unstage(job)
    argv = list(job.legacy_argv or ())
    if not argv:
        errors.append("legacy_argv is empty: a bare argv opens the runner's interactive menu")
    refused = _legacy.refused_tokens(argv)
    if refused:
        errors.append(
            "refused token(s) " + ", ".join(refused) + ": interactive, help, '--' and the "
            "alternate pipelines (engine MDO, requirements, Isp sweep) are not a design_package"
        )
    errors.extend(_path_flag_errors(argv, job.submit_cwd))
    research = _research_flags(argv)
    applicability = "research" if research else "supported"
    if research:
        warnings.append("research applicability: override flag(s) " + ", ".join(research)
                        + " stamp the run 'research' (plan §2, §11 conflict 1)")
    resources = _legacy.estimate_resources(argv)
    if backend_obj is not None:
        errors.extend(f"resources: {reason}" for reason in backend_obj.capabilities().admits(resources))
    return ValidationReport(not errors, tuple(errors), tuple(warnings), job=job,
                            resources=resources, applicability=applicability)


# --------------------------------------------------------------------------- #
# submit                                                                        #
# --------------------------------------------------------------------------- #

def _create_run(root: Path) -> RunPaths:
    for _attempt in range(8):
        try:
            return RunPaths(root, new_run_id()).create()
        except FileExistsError:
            continue
    raise BackendError(f"could not allocate a fresh run id under {root}")


def submit(spec: Mapping[str, Any] | JobDocument, *, backend: str | ComputeBackend = "local",
           resources: ResourceRequest | None = None,
           store: str | os.PathLike[str] | None = None,
           tie_to_submitter: bool = False) -> RunHandle:
    """Create a run and hand it to a backend (plan §1.2, §3 Step 1).

    Steps: :func:`validate` (raise ``errors.JobRejectedError`` carrying the
    report if not ok, or if explicit *resources* are not admissible;
    nothing is created); ``store.new_run_id``; ``RunPaths.create``;
    ``legacy.stage_inputs`` (copies path-flag files into ``inputs/`` and
    rewrites ``legacy_argv``); write ``job.json`` (the staged form) and
    ``provenance.json`` (as seen by the submitter).  If any of that fails
    the new directory is removed again and the error propagates (a
    staging ``ValueError`` as ``JobRejectedError``): a rejected job leaves no
    trace.  Then write the initial manifest under
    ``_io.locked(<run_dir>/.lock)`` (``run_status="queued"``,
    ``package_status="in_progress"``, ``created_at``, ``submitted_job``,
    ``provenance``, ``applicability``, the validation warnings, ``backend
    = BackendInfo(name, resources=<resources or the estimate>,
    state="queued", extra={"tie_to_pid": os.getpid()} if tied)``, every
    ``LEGACY_RUNNER_STAGES`` stage ``pending`` with
    ``source="legacy_split"``).  Only then ``backend.submit(JobBundle,
    resources)``: the backend launches now (writing ``backend.json``) or
    leaves the run queued.  ``submit`` never writes the manifest after the
    launch: from then on the worker's supervisor is its only writer.  If
    the backend refuses, the run is ended ``failed`` with the backend's
    error (under the run lock, before any launch; the directory is kept as
    evidence) and ``errors.BackendError`` is raised.

    Output: :class:`RunHandle`; the call returns once the worker is launched
    or queued, not when it finishes (``native_id`` is ``None`` while
    queued).  *store* overrides ``store.store_root()``.  The run is tied
    to this process when *tie_to_submitter* or the backend's own
    ``tie_to_submitter`` is set (``backends/local.py``, "Lifetime tie");
    tests and CLI ``--wait`` do that.
    """

    backend_obj = get_backend(backend)
    report = validate(spec, backend=backend_obj)
    if not report.ok:
        raise JobRejectedError(report)
    res = report.resources if resources is None else resources
    if not isinstance(res, ResourceRequest):
        raise TypeError("resources must be a ResourceRequest")
    if resources is not None:
        reasons = backend_obj.capabilities().admits(res)
        if reasons:
            raise JobRejectedError(dataclasses.replace(
                report, ok=False, errors=tuple(f"resources: {r}" for r in reasons)))
    job = report.job
    assert job is not None and job.legacy_argv is not None  # validate guarantees both

    root = store_root(store)
    paths = _create_run(root)
    try:
        created_at = utc_now_iso()
        cwd = Path(job.submit_cwd) if job.submit_cwd else canonical_path(os.getcwd())
        try:
            argv, inputs = _legacy.stage_inputs(list(job.legacy_argv), cwd=cwd, run_dir=paths.root)
        except ValueError as exc:
            raise JobRejectedError(dataclasses.replace(
                report, ok=False, errors=(f"input staging failed: {exc}",))) from exc
        staged = dataclasses.replace(job, legacy_argv=tuple(argv), inputs=tuple(inputs))
        job_sha = atomic_write_json(paths.job, staged.to_dict())
        prov = _provenance.collect_provenance()
        prov_sha, software_id = _provenance.write_provenance(paths.root, prov)
    except BaseException:
        shutil.rmtree(paths.root, ignore_errors=True)
        raise

    tied = tie_to_submitter or bool(getattr(backend_obj, "tie_to_submitter", False))
    record = RunRecordV2(
        run_id=paths.run_id, job_kind=staged.job_kind, run_status="queued",
        workflow=staged.workflow, package_kind=LEGACY_PACKAGE_KIND, label=staged.label,
        applicability=report.applicability, created_at=created_at,
        submitted_job=FileRef(JOB_FILENAME, job_sha),
        provenance=ProvenanceRef(PROVENANCE_FILENAME, prov_sha, software_id),
        backend=BackendInfo(backend_obj.name, resources=res, state="queued",
                            extra={"tie_to_pid": os.getpid()} if tied else {}),
        stages=tuple(StageRecord(stage, "pending", source="legacy_split")
                     for stage in LEGACY_RUNNER_STAGES),
        warnings=report.warnings,
    )
    with locked(paths.lock):
        write_manifest(paths.root, record)

    bundle = JobBundle(paths.run_id, str(paths.root), env_lock_sha256=prov.env_lock_sha256,
                       git_sha=prov.git_sha)
    try:
        handle = backend_obj.submit(bundle, res)
    except Exception as exc:
        _end_refused(paths, f"backend {backend_obj.name!r} refused the run: {exc}")
        if isinstance(exc, BackendError):
            raise
        raise BackendError(f"backend {backend_obj.name!r} refused run {paths.run_id}: {exc}") from exc
    native_id = None if handle.native_id.startswith(_local.QUEUED_PREFIX) else handle.native_id
    return RunHandle(paths.run_id, str(paths.root), backend_obj.name, created_at, native_id)


def _end_refused(paths: RunPaths, error: str) -> None:
    """End a run the backend refused, unless something already launched or ended it."""

    with locked(paths.lock):
        record = read_manifest(paths.root)
        if record.ended or paths.backend.exists():
            return
        publish_final(paths.root, end_unstarted(record, run_status="failed", error=error))


def submit_legacy_argv(argv: Sequence[str], *, cwd: str | os.PathLike[str] | None = None,
                       backend: str | ComputeBackend = "local",
                       resources: ResourceRequest | None = None,
                       store: str | os.PathLike[str] | None = None,
                       label: str | None = None, tie_to_submitter: bool = False) -> RunHandle:
    """Submit runner argv (``@argfile`` tokens allowed) as a ``design_package`` job.

    Resolves *cwd* (default ``os.getcwd()`` of the caller, matching the CLI)
    with ``store.canonical_path`` and records it as ``submit_cwd``; expands
    ``@`` tokens with ``legacy.expand_argfiles`` relative to it, recording
    each argfile as an ``ArgfileRef``; builds the :class:`JobDocument` and
    calls :func:`submit` (which stages path-flag inputs).  This is how the
    four parity argfiles run via ``submit`` (M1 acceptance).  Errors:
    ``ValueError`` for an unreadable or recursive argfile (before anything
    is created), else as :func:`submit`.
    """

    if isinstance(argv, str):
        raise ValueError("argv must be a sequence of tokens, not one string")
    base = canonical_path(cwd if cwd is not None else os.getcwd())
    tokens, argfiles = _legacy.expand_argfiles(list(argv), cwd=base)
    job = JobDocument("engine", workflow="design_package", legacy_argv=tuple(tokens),
                      argfiles=tuple(argfiles), submit_cwd=str(base), label=label)
    return submit(job, backend=backend, resources=resources, store=store,
                  tie_to_submitter=tie_to_submitter)


# --------------------------------------------------------------------------- #
# status / wait / dispatch                                                      #
# --------------------------------------------------------------------------- #

def _require(run_id: str, store: str | os.PathLike[str] | None) -> RunPaths:
    """``RunPaths`` of an existing run (``UnknownRunError`` otherwise; ``ValueError`` if malformed)."""

    return RunPaths(store_root(store), check_run_id(run_id)).require()


def _read_record(paths: RunPaths) -> RunRecordV2:
    try:
        return read_manifest(paths.root)
    except FileNotFoundError:
        # The directory exists but submit has not published the manifest yet.
        raise UnknownRunError(paths.run_id, paths.store) from None


def _scan_events(path: Path) -> tuple[int, list[Event]]:
    """``(last seq, stage events)`` of an ``events.jsonl``; tolerant, for status snapshots.

    Only complete lines count (a torn tail is a writer mid-append or killed);
    malformed lines are skipped here -- ``read_events`` is the strict reader
    that reports a corrupt log.
    """

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return 0, []
    lines = text.split("\n")[:-1]
    stage_events: list[Event] = []
    for line in lines:
        if '"stage_started"' in line or '"stage_finished"' in line:
            try:
                event = Event.from_json_line(line)
            except ValueError:
                continue
            if event.type in ("stage_started", "stage_finished"):
                stage_events.append(event)
    last_seq = 0
    for line in reversed(lines):
        try:
            seq = json.loads(line).get("seq")
        except (ValueError, AttributeError):
            continue
        if isinstance(seq, int) and not isinstance(seq, bool):
            last_seq = seq
            break
    return last_seq, stage_events


def _read_handle_or_queued(paths: RunPaths, record: RunRecordV2) -> BackendHandle:
    handle = _local.read_handle(paths.root)
    if handle is not None:
        return handle
    name = record.backend.name if record.backend is not None else "local"
    return BackendHandle(name, _local.QUEUED_PREFIX + record.run_id, record.run_id,
                         str(paths.root), record.created_at or utc_now_iso(), {"state": "queued"})


def status(run_id: str, *, store: str | os.PathLike[str] | None = None) -> RunStatus:
    """Current :class:`RunStatus` of *run_id* (plan §1.2).

    Reads ``manifest.json`` (never trusting the backend for terminal state);
    while not terminal, asks the backend recorded in ``manifest.backend``
    (with the handle from ``backend.json``) and, if it answers ``lost``,
    takes ``_io.locked(<run_dir>/.lock)``, re-reads the manifest and, if it
    is still non-terminal and the backend still answers ``lost`` (local: no
    live process left in the worker's group, so neither the supervisor nor
    an orphaned job host can still write the run), ends the run:

    * with a ``CANCEL`` file: ``CancelRequest.run_outcome()`` -- a user
      cancel (soft or hard) whose worker is gone ends ``cancelled``; a
      memory/walltime/submitter_lost request ends ``failed`` with its detail;
    * without one: ``failed``, error ``"worker lost: <backend detail>"``;
    * the in-flight stage (last ``stage_started`` in ``events.jsonl``) gets
      the same status/error (``cancelled``, or ``failed`` with the error),
      later stages ``blocked``, earlier ones the status of their last
      ``stage_finished`` event (``succeeded`` if none: a later stage
      started; an earlier stage that never started is ``succeeded`` when it
      is in ``LEGACY_ALWAYS_RUN``, else ``skipped``); with no
      ``stage_started`` at all every stage is ``blocked`` and the error is
      run-level only.  ``outcome.json``, if the job host left one, is
      honoured like the supervisor would (``legacy.split_stages``; a
      successful outcome ends the run ``succeeded`` with a warning);
    * ``out/`` is classified best effort (artifacts of the in-flight stage
      ``partial``) and the built-in sub-assemblies resolved (records tagged
      with the sub-assemblies they are members of); a failure of either
      becomes a run warning, and so does the fact that the hashes were taken
      by this call, after the loss, not at production time;
    * corrective ``stage_finished`` events, the manifest, then
      ``failed``/``cancelled`` and ``run_finished`` are written
      (``record.publish_final``; still under the lock; no worker is alive).

    That is the only manifest write ``status`` may make.  ``current_stage``
    is the last ``stage_started`` stage, ``last_seq`` the last event's seq,
    ``updated_at`` the last event's time (else the latest manifest
    timestamp).  ``backend_state`` is ``None`` once the manifest is terminal
    (``lost`` when this call ended the run).  Errors:
    ``errors.UnknownRunError`` for an unknown run.
    """

    paths = _require(run_id, store)
    record = _read_record(paths)
    backend_state: str | None = None
    if not record.ended:
        backend_obj = _backend_of(record)
        if backend_obj is not None:
            observed = backend_obj.status(_read_handle_or_queued(paths, record))
            backend_state = observed.state
            if observed.state == "lost":
                record = _end_lost(paths, backend_obj, observed.detail)
                backend_state = "lost" if record.ended else None
            elif observed.terminal:
                # The manifest turned terminal between our read and the backend's.
                record = _read_record(paths)
                backend_state = None if record.ended else observed.state
    last_seq, stage_events = _scan_events(paths.events)
    current_stage = next((e.stage for e in reversed(stage_events) if e.type == "stage_started"), None)
    updated_at = None
    if last_seq:
        updated_at = _last_event_ts(paths.events)
    updated_at = updated_at or record.ended_at or record.started_at or record.created_at
    return RunStatus(
        run_id=record.run_id, run_status=record.run_status, package_status=record.package_status,
        stages=tuple(StageState(s.id, s.status) for s in record.stages), verdict=record.verdict,
        backend_state=backend_state, current_stage=current_stage, last_seq=last_seq,
        updated_at=updated_at, error=record.error,
    )


def _last_event_ts(path: Path) -> str | None:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            chunk = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(chunk.split("\n")[:-1]):
        try:
            ts = json.loads(line).get("ts")
        except (ValueError, AttributeError):
            continue
        if isinstance(ts, str):
            try:
                return check_timestamp(ts, "event ts")
            except ValueError:
                continue
    return None


def _read_outcome(paths: RunPaths) -> Any:
    try:
        doc = json.loads((paths.root / OUTCOME_FILENAME).read_text(encoding="utf-8"))
        return _legacy.LegacyOutcome.from_dict(doc)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError):
        return None


def _lost_stages(record: RunRecordV2, stage_events: Sequence[Event], *, run_status: str,
                 error: str | None, ended_at: str) -> tuple[tuple[StageRecord, ...], str | None]:
    """Final stages of a lost run without ``outcome.json``; also the in-flight stage id."""

    started: dict[str, str] = {}
    order: list[str] = []
    finished: dict[str, Event] = {}
    for event in stage_events:
        if event.type == "stage_started":
            started.setdefault(event.stage, event.ts)
            order.append(event.stage)
        else:
            finished[event.stage] = event
    if not order:
        return blocked_stages(record.stages), None
    inflight = order[-1]
    stages = list(record.stages)
    if inflight not in {s.id for s in stages}:
        stages.append(StageRecord(inflight, "running", started[inflight], source="legacy_split"))
    position = next(i for i, s in enumerate(stages) if s.id == inflight)
    out: list[StageRecord] = []
    for index, stage in enumerate(stages):
        keep = dict(gates=stage.gates, warnings=stage.warnings, summary_keys=stage.summary_keys,
                    source=stage.source)
        if index == position:
            status_ = "cancelled" if run_status == "cancelled" else "failed"
            out.append(StageRecord(stage.id, status_, started.get(stage.id), ended_at,
                                   error=error if status_ == "failed" else None, **keep))
        elif index > position:
            out.append(dataclasses.replace(stage, status="blocked", error=None)
                       if stage.status in ("pending", "running") else stage)
        elif stage.status not in ("pending", "running"):
            out.append(stage)
        elif stage.id in finished:
            event = finished[stage.id]
            status_ = event.payload.get("status")
            if status_ not in STAGE_STATUSES or status_ in ("pending", "running"):
                status_ = "succeeded"
            stage_error = event.payload.get("error") if status_ not in ("succeeded", "skipped") else None
            if status_ == "failed" and not stage_error:
                stage_error = "stage failed"
            out.append(StageRecord(stage.id, status_, started.get(stage.id), event.ts,
                                   error=stage_error if isinstance(stage_error, str) else None, **keep))
        elif stage.id in started:
            out.append(StageRecord(stage.id, "succeeded", started[stage.id], None, **keep))
        else:
            implied = stage.id in LEGACY_ALWAYS_RUN
            out.append(StageRecord(stage.id, "succeeded" if implied else "skipped", **keep))
    return tuple(out), inflight


def _classify_partial(paths: RunPaths, inflight: str | None,
                      warnings: list[str]) -> tuple[ArtifactRecord, ...]:
    """Best-effort artifacts of a lost run (``partial`` for the in-flight stage)."""

    try:
        if not paths.out.is_dir() or not any(paths.out.iterdir()):
            return ()
        # Same call as the supervisor's finalisation (worker._Supervisor._classify).
        return tuple(classify(paths.out, produced_at_run=True,
                              partial_stages=(inflight,) if inflight else ()))
    except Exception as exc:  # noqa: BLE001 - recorded on the run instead of failing status()
        warnings.append(f"artifacts not classified after the worker was lost: {type(exc).__name__}: {exc}")
        return ()


def _memberships(artifacts: Sequence[ArtifactRecord], summary: Mapping[str, Any] | None,
                 warnings: list[str]) -> tuple[SubassemblyMembership, ...]:
    """Built-in sub-assembly membership of a lost run's artifacts (best effort, as the supervisor)."""

    if not artifacts:
        return ()
    try:
        return tuple(resolve_membership(definition, artifacts, summary=summary)
                     for definition in SUBASSEMBLIES.values())
    except Exception as exc:  # noqa: BLE001 - recorded on the run instead of failing status()
        warnings.append(f"sub-assembly resolution failed: {type(exc).__name__}: {exc}")
        return ()


def _end_lost(paths: RunPaths, backend_obj: ComputeBackend, detail: str | None) -> RunRecordV2:
    """End a run whose worker is gone (see :func:`status`); returns the record now on disk."""

    with locked(paths.lock):
        record = read_manifest(paths.root)
        if record.ended:
            return record
        observed = backend_obj.status(_read_handle_or_queued(paths, record))
        if observed.state != "lost":
            return record
        detail = observed.detail or detail or "worker process group is empty"
        request: CancelRequest | None = CancelToken(paths.root).read()
        outcome = _read_outcome(paths)
        _seq, stage_events = _scan_events(paths.events)
        ended_at = utc_now_iso()
        warnings: list[str] = []
        exit_code = None
        if outcome is not None:
            stages = tuple(_legacy.split_stages(_legacy.read_summary(paths.out), outcome,
                                                events=stage_events, cancel=request,
                                                ended_at=ended_at))
            if outcome.succeeded:
                run_status, error = "succeeded", None
            elif request is not None:
                run_status, error = request.run_outcome()
            elif outcome.cancelled:
                run_status, error = "failed", _legacy.unrequested_cancel_error(outcome.cancel_trigger)
            else:
                run_status, error = "failed", outcome.error or f"worker lost: {detail}"
            warnings.append(f"worker lost after the job host finished ({detail}); "
                            "the run was finalised by api.status")
            exit_code = outcome.exit_code
            inflight = None if outcome.succeeded else outcome.last_stage
        else:
            if request is not None:
                run_status, error = request.run_outcome()
            else:
                run_status, error = "failed", f"worker lost: {detail}"
            stages, inflight = _lost_stages(record, stage_events, run_status=run_status,
                                            error=error, ended_at=ended_at)
        artifacts = _classify_partial(paths, inflight, warnings)
        if artifacts:
            # Hashed now, not when the files were written: the worker died, and
            # this call may come hours later.  Same basis as a finalised run
            # (path_only), so say when the hashes were taken.
            warnings.append(f"artifact hashes were taken by api.status at {utc_now_iso()}, after the "
                            "worker was lost, not at production time")
        memberships = _memberships(artifacts, _legacy.read_summary(paths.out), warnings)
        if memberships:
            artifacts = tag_members(artifacts, memberships)
        package_status = ("complete" if run_status == "succeeded"
                          and not any(s.status == "failed" for s in stages) else "partial")
        backend_info = (dataclasses.replace(record.backend, state="lost")
                        if record.backend is not None else None)
        final = record.evolve(
            run_status=run_status, ended_at=ended_at, error=error, stages=stages,
            artifacts=artifacts or record.artifacts,
            subassemblies=memberships or record.subassemblies, package_status=package_status,
            exit_code=exit_code, backend=backend_info,
            warnings=tuple(record.warnings) + tuple(warnings),
        )
        publish_final(paths.root, final, corrective=_legacy.stage_corrections(stages, stage_events),
                      cancel_reason=request.reason if request is not None else None)
        return final


def wait(run_id: str, *, timeout_s: float | None = None, poll_s: float = 0.5,
         store: str | os.PathLike[str] | None = None) -> RunStatus:
    """Block until *run_id* is terminal; return its final :class:`RunStatus`.

    Each poll calls :func:`dispatch_pending` (so a queued run can start even
    if its submitter has exited; launch failures are recorded on their runs
    and not raised here) and then :func:`status` (so a lost worker is
    ended).  Raises ``TimeoutError`` after *timeout_s* (``None`` waits
    forever) and ``errors.UnknownRunError``.  For tests and the CLI; the web
    API tails events instead.
    """

    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        try:
            dispatch_pending(store=store)
        except BackendError:
            pass
        current = status(run_id, store=store)
        if current.run_status in TERMINAL_RUN_STATUSES:
            return current
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"run {run_id} still {current.run_status} after {timeout_s} s")
        time.sleep(poll_s)


def dispatch_pending(*, backend: str | ComputeBackend = "local",
                     store: str | os.PathLike[str] | None = None) -> list[RunHandle]:
    """Start queued runs that now fit (``backends.local.dispatch_pending``).

    Returns handles of the runs launched by this call.  Idempotent and safe
    to call concurrently from several processes.  ``apps/api`` calls it from
    its dispatcher loop; supervisors call the backend function directly when
    their run ends.  A backend other than a ``LocalBackend`` has no local
    queue and returns ``[]``.  Errors: ``errors.BackendError`` when a launch
    failed (that run is ended ``failed``; ``exc.launched`` holds the
    backend handles that did start).
    """

    backend_obj = get_backend(backend)
    if not isinstance(backend_obj, _local.LocalBackend):
        return []
    handles = _local.dispatch_pending(store_root(store), backend=backend_obj)
    return [RunHandle(h.run_id, h.run_dir, h.backend, h.submitted_at, h.native_id) for h in handles]


# --------------------------------------------------------------------------- #
# cancel / events / artifacts                                                   #
# --------------------------------------------------------------------------- #

def cancel(run_id: str, *, hard: bool = False,
           store: str | os.PathLike[str] | None = None) -> None:
    """Request cancellation of *run_id* (plan §1.6).

    Cancelling an ended run is a no-op (nothing is written into an ended
    run directory).  Under ``_io.locked(<run_dir>/.lock)`` the manifest is
    re-read, an ended run returns, and only then is
    ``CancelToken.request(hard=hard, reason="user", requested_by="api",
    lock=False)`` written; still under the lock:

    * a ``queued`` run with no ``backend.json`` (never launched; the
      dispatcher launches only under the same lock, so this cannot race) is
      ended ``cancelled`` here: every stage ``blocked`` (nothing ran),
      ``ended_at`` set, ``package_status="partial"``, the manifest written,
      then ``cancelled`` and ``run_finished`` events.  If a dispatcher
      launched it meanwhile, the supervisor finds ``CANCEL`` at startup and
      ends it the same way itself;
    * a launched run is left to its worker: soft -> the job host's watcher
      raises at the next bytecode boundary (the supervisor escalates a soft
      cancel that is not honoured within ``worker.SOFT_CANCEL_ESCALATE_S``);
      hard -> also ``backend.cancel(handle, hard=True)`` (SIGTERM to the
      group; the supervisor escalates and finalises; the backend SIGKILLs
      the group if the supervisor outlives its deadline).

    ``api.cancel`` never appends ``cancel_requested`` for a launched run (the
    job host emits it when it notices).  Errors: ``errors.UnknownRunError``;
    ``errors.BackendError`` if a hard cancel cannot reach the backend.

    M1 acceptance, measured: a test tails events, calls ``cancel(run_id)``
    as soon as it sees a chosen boundary event (``stage_started`` for that
    stage), and asserts ``run_status == "cancelled"``, the stage
    ``cancelled``, and ``manifest.ended_at - <that event's ts> < 5 s``.  The
    budget is the 0.25 s watcher poll + the next bytecode boundary (a single
    long XLA/OCCT call delays it; the test picks a boundary followed by
    Python-level work) + finalisation (classify ``out/``, manifest write).
    """

    paths = _require(run_id, store)
    with locked(paths.lock):
        # Check and write under one lock: the supervisor publishes the final
        # manifest under it, so a CANCEL never lands in an ended run directory.
        record = _read_record(paths)
        if record.ended:
            return
        request = CancelToken(paths.root).request(hard=hard, reason="user", requested_by="api",
                                                  lock=False)
        if record.run_status == "queued" and not paths.backend.exists():
            run_status, error = request.run_outcome()
            publish_final(paths.root, end_unstarted(record, run_status=run_status, error=error),
                          cancel_reason=request.reason)
            return
    if not hard:
        return
    handle = _local.read_handle(paths.root)
    backend_obj = _backend_of(record)
    if handle is None or backend_obj is None:
        return
    backend_obj.cancel(handle, hard=True)


def events(run_id: str, since_seq: int = 0, *, follow: bool = False,
           store: str | os.PathLike[str] | None = None) -> Iterator[Event]:
    """Events of *run_id* with ``seq > since_seq`` (plan §1.2, §1.6).

    Thin wrapper over ``events.read_events`` on the run's ``events.jsonl``;
    *follow* tails until ``run_finished`` (or a terminal manifest with the
    file drained) -- the API's SSE stream.  The run is looked up eagerly,
    so ``errors.UnknownRunError`` is raised by the call, not by the first
    ``next()``; ``ValueError`` for a negative or non-int *since_seq*.
    """

    if isinstance(since_seq, bool) or not isinstance(since_seq, int) or since_seq < 0:
        raise ValueError(f"since_seq must be a non-negative int, got {since_seq!r}")
    paths = _require(run_id, store)
    return read_events(paths.events, since_seq, follow=follow)


def artifacts(run_id: str, *, role: str | None = None, component: str | None = None,
              subassembly: str | None = None,
              store: str | os.PathLike[str] | None = None) -> list[ArtifactRecord]:
    """Artifact records of *run_id*, optionally filtered (plan §1.2).

    Filters combine with AND: ``role`` equals ``ArtifactRecord.role``;
    ``component`` equals ``ArtifactRecord.component``; ``subassembly`` is in
    ``ArtifactRecord.subassemblies``.  Reads ``manifest.json`` only (empty
    while the run has not published artifacts).  Output order: manifest order
    (sorted by path).  Errors: ``errors.UnknownRunError``; ``ValueError`` for
    a role/component outside the manifest vocabularies.
    """

    if role is not None:
        check_choice(role, ARTIFACT_ROLES, "role")
    if component is not None:
        check_choice(component, COMPONENTS, "component")
    if subassembly is not None and (not isinstance(subassembly, str) or not subassembly):
        raise ValueError("subassembly must be a non-empty string")
    record = _read_record(_require(run_id, store))
    return [
        artifact for artifact in record.artifacts
        if (role is None or artifact.role == role)
        and (component is None or artifact.component == component)
        and (subassembly is None or subassembly in artifact.subassemblies)
    ]
