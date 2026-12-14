"""RunRecordV2: ``manifest.json`` schema 2.0.0, and the ``job.json`` envelope.

Implements plan §1.4.  Schema 2.0.0 extends the v1 manifest written by
``lrekit.optimization.run_record.RunRecord`` (schema 1.0.0):

* every v1 key is kept with its meaning -- ``run_id``, ``job_digest``,
  ``package_kind``, ``package_status``, ``run_status``, ``requested_reports``,
  ``reports``, ``unavailable_reports``, ``parts``, ``submitted_job``,
  ``hardware_release``, ``verdict``, ``exit_code``, ``error`` -- except that
  ``run_status`` uses the plan's lifecycle vocabulary (v1 ``in_progress`` ->
  ``running``, ``completed`` -> ``succeeded``; :func:`upgrade_v1_manifest`);
* new keys: ``job_kind``, ``workflow``, ``digest_version``,
  ``configuration_id``, ``verdict`` (four-valued or null), ``stages[]``,
  ``artifacts[]``, ``subassemblies[]``, ``models_used[]`` (§7),
  ``provenance``, ``backend``, ``events``, plus ``origin``, ``applicability``
  (§11 conflict 1), ``label`` and the three timestamps.

Immutability: once ``run_status`` is terminal the record is ended.
:meth:`RunRecordV2.evolve` refuses to change an ended record and
:func:`write_manifest` refuses to replace an ended manifest on disk with
different content.  Postgres indexes run directories and can be rebuilt from
them, so the directory is the source of truth.

The atomic writer mirrors ``run_record._write_json`` byte for byte (see
``_io.atomic_write_json``); it is not imported because importing
``lrekit.optimization`` imports JAX.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from lrekit.service._io import (
    atomic_write_json,
    check_choice,
    check_document,
    check_finite,
    check_timestamp,
    dataclass_to_dict,
    json_text,
    to_jsonable,
    utc_now_iso,
)
from lrekit.service.backends.base import BACKEND_NAMES, ResourceRequest
from lrekit.service.errors import RunRecordImmutableError
from lrekit.service.events import EventSink
from lrekit.service.manifest import ArtifactRecord, check_relative_path
from lrekit.service.stage_ids import check_stage_id
from lrekit.service.store import EVENTS_FILENAME, INPUTS_DIRNAME, MANIFEST_FILENAME, check_run_id
from lrekit.service.subassemblies import SubassemblyMembership

__all__ = [
    "APPLICABILITY",
    "ArgfileRef",
    "BackendInfo",
    "ENGINE_WORKFLOWS",
    "FileRef",
    "GateRecord",
    "InputRef",
    "JOB_KINDS",
    "JOB_SCHEMA_VERSION",
    "JobDocument",
    "MANIFEST_SCHEMA_VERSION",
    "MODEL_KINDS",
    "MODEL_POLICIES",
    "ModelUse",
    "ORIGINS",
    "PACKAGE_STATUSES",
    "ProvenanceRef",
    "RUN_STATUSES",
    "RunRecordV2",
    "STAGE_SOURCES",
    "STAGE_STATUSES",
    "StageRecord",
    "TERMINAL_RUN_STATUSES",
    "V1_RUN_STATUS_MAP",
    "VERDICTS",
    "atomic_write_json",
    "blocked_stages",
    "end_unstarted",
    "publish_final",
    "read_manifest",
    "upgrade_v1_manifest",
    "write_manifest",
]

MANIFEST_SCHEMA_VERSION = "2.0.0"
JOB_SCHEMA_VERSION = "1.0.0"

#: Job kinds (plan §1.2).  Only ``engine`` is executable in M1; ``comparison``
#: arrives in M5 and the research kinds in M8/M9.  The contract accepts them
#: all so records written later stay readable now; ``api.validate`` refuses
#: what is not implemented.
JOB_KINDS: tuple[str, ...] = ("engine", "comparison", "simulation", "fit", "evidence_import")
#: ``engine`` workflows: the three of ``optimization.job.Workflow`` plus the
#: runner pipeline ``design_package`` (plan §1.2).
ENGINE_WORKFLOWS: tuple[str, ...] = ("analyze", "optimize", "pareto", "design_package")

RUN_STATUSES: tuple[str, ...] = ("queued", "running", "succeeded", "failed", "cancelled", "blocked")
TERMINAL_RUN_STATUSES = frozenset({"succeeded", "failed", "cancelled", "blocked"})
#: Extra status allowed only on backfilled records: a build directory without
#: ``summary.json`` has an unknown outcome (plan §6 limit 5).
_BACKFILL_ONLY_STATUSES = ("unknown",)

#: v1 ``run_status`` -> v2.  v1 has no queued/cancelled/blocked.
V1_RUN_STATUS_MAP: dict[str, str] = {
    "in_progress": "running",
    "completed": "succeeded",
    "failed": "failed",
}

VERDICTS: tuple[str, ...] = ("MET", "CANDIDATE_VIOLATES", "INDETERMINATE", "SOLVER_FAILED")
PACKAGE_STATUSES: tuple[str, ...] = ("in_progress", "partial", "complete")

#: ``succeeded/failed/blocked/skipped`` are the StageResult outcomes of §1.3;
#: ``pending``/``running`` are live states and ``cancelled`` marks the stage
#: in flight when a cancel landed.
STAGE_STATUSES: tuple[str, ...] = (
    "pending", "running", "succeeded", "failed", "blocked", "skipped", "cancelled",
)
_LIVE_STAGE_STATUSES = frozenset({"pending", "running"})

#: Where a stage's status came from: an extracted stage unit, the legacy
#: summary-key/banner split (inferred, plan §3 Step 1), or a backfill.
STAGE_SOURCES: tuple[str, ...] = ("stage", "legacy_split", "backfill")

#: ``service`` = written by the worker; ``backfill`` = inferred from an
#: existing build (manifest.inferred.json); ``v1_upgrade`` = read from a v1
#: manifest.
ORIGINS: tuple[str, ...] = ("service", "backfill", "v1_upgrade")
APPLICABILITY: tuple[str, ...] = ("supported", "research")
MODEL_KINDS: tuple[str, ...] = ("analytic", "fitted", "fused")
MODEL_POLICIES: tuple[str, ...] = ("baseline", "prefer_supplied", "require_evidence")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONFIGURATION_ID_RE = re.compile(r"^cfg:[0-9a-f]{64}$")
_SOFTWARE_ID_RE = re.compile(r"^sw:[0-9a-f]{64}$")
_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def _check_sha256(value: Any, name: str, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{name} must be 64 lowercase hex characters")
    return value


def _check_str(value: Any, name: str, *, allow_none: bool = True) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _str_tuple(values: Any, name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence of strings, not a string")
    out = tuple(values)
    if any(not isinstance(v, str) for v in out):
        raise ValueError(f"{name} must contain only strings")
    return out


# --------------------------------------------------------------------------- #
# Small references                                                              #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class FileRef:
    """A file inside the run directory and the sha256 of its bytes (v1 ``submitted_job``)."""

    path: str
    sha256: str

    def __post_init__(self) -> None:
        _check_str(self.path, "FileRef.path", allow_none=False)
        _check_sha256(self.sha256, "FileRef.sha256")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> FileRef:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class ProvenanceRef:
    """Pointer to ``provenance.json`` plus the ``software_id`` derived from it (§1.6)."""

    path: str
    sha256: str
    software_id: str

    def __post_init__(self) -> None:
        _check_str(self.path, "ProvenanceRef.path", allow_none=False)
        _check_sha256(self.sha256, "ProvenanceRef.sha256")
        if not isinstance(self.software_id, str) or not _SOFTWARE_ID_RE.match(self.software_id):
            raise ValueError("ProvenanceRef.software_id must be 'sw:<64 hex>'")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ProvenanceRef:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class ArgfileRef:
    """One ``@argfile`` expanded into a legacy job's argv.

    ``given`` is the token as typed (without ``@``); ``resolved`` the absolute
    path that was read; ``sha256`` the file's bytes at submission.  Nested
    includes are listed too, in expansion order.  The argfile is provenance
    only: the job replays from the expanded ``legacy_argv``, never by
    re-reading the file.
    """

    given: str
    resolved: str
    sha256: str

    def __post_init__(self) -> None:
        _check_str(self.given, "ArgfileRef.given", allow_none=False)
        if not isinstance(self.resolved, str) or not Path(self.resolved).is_absolute():
            raise ValueError("ArgfileRef.resolved must be an absolute path string")
        _check_sha256(self.sha256, "ArgfileRef.sha256")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ArgfileRef:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class InputRef:
    """One input file staged into ``<run_dir>/inputs/`` at submission.

    ``flag`` is the path-valued runner flag (``legacy.LEGACY_PATH_FLAGS``);
    ``given`` the value as typed; ``source`` the absolute path that was read
    (resolved against ``JobDocument.submit_cwd``); ``path`` the run-relative
    copy (``inputs/<sha256[:12]>-<name>``) that ``legacy_argv`` now carries;
    ``sha256`` the bytes.  The run replays from ``path``, never ``source``,
    so a run directory is self-contained and portable to Slurm nodes (M5).
    """

    flag: str
    given: str
    source: str
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.flag, str) or not self.flag.startswith("--"):
            raise ValueError("InputRef.flag must be a long option such as '--frozen-gas-table'")
        _check_str(self.given, "InputRef.given", allow_none=False)
        if not isinstance(self.source, str) or not Path(self.source).is_absolute():
            raise ValueError("InputRef.source must be an absolute path string")
        check_relative_path(self.path, "InputRef.path")
        if not self.path.startswith(INPUTS_DIRNAME + "/"):
            raise ValueError(f"InputRef.path must live under {INPUTS_DIRNAME}/, got {self.path!r}")
        _check_sha256(self.sha256, "InputRef.sha256")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> InputRef:
        return cls(**check_document(cls, doc))


def _flag_value_pairs(argv: tuple[str, ...]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for index, token in enumerate(argv):
        if "=" in token and token.startswith("--"):
            flag, value = token.split("=", 1)
            pairs.add((flag, value))
        elif index + 1 < len(argv):
            pairs.add((token, argv[index + 1]))
    return pairs


# --------------------------------------------------------------------------- #
# job.json                                                                      #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class JobDocument:
    """The submitted job, as written to ``<run_dir>/job.json``.

    Exactly one of ``spec`` or ``legacy_argv`` is set for an ``engine`` job:

    * ``spec`` -- an ``EngineJobSpec`` document (``EngineJobSpec.to_document()``
      form) for ``analyze``/``optimize``/``pareto``, and from M2 the compiled
      form of a ``design_package`` job;
    * ``legacy_argv`` -- runner argv tokens, already ``@``-expanded, passed
      verbatim to ``runner.main(argv + ["--out", <run_dir>/out])`` (plan §3
      Step 1).  Only valid with ``workflow == "design_package"``.  An argv
      ``--out`` is allowed (the argfiles carry one) and overridden, because
      argparse keeps the last value.

    ``comparison`` jobs carry their member job documents in ``members``
    (M5); every other kind must leave it empty.

    ``submit_cwd`` is the absolute directory relative tokens were resolved
    against at submission (argfiles, path-valued flags); it is provenance
    only, because the worker runs with cwd = run directory.  ``inputs``
    lists the staged files; each ``InputRef.path`` must appear in
    ``legacy_argv`` as the value of its ``flag`` (``--flag path`` or
    ``--flag=path``).  ``job.json`` is always the staged form.
    """

    job_kind: str
    schema_version: str = JOB_SCHEMA_VERSION
    workflow: str | None = None
    spec: Mapping[str, Any] | None = None
    legacy_argv: tuple[str, ...] | None = None
    argfiles: tuple[ArgfileRef, ...] = ()
    inputs: tuple[InputRef, ...] = ()
    submit_cwd: str | None = None
    members: tuple[Mapping[str, Any], ...] = ()
    label: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != JOB_SCHEMA_VERSION:
            raise ValueError(
                f"job.json schema_version {self.schema_version!r} is not {JOB_SCHEMA_VERSION!r}"
            )
        check_choice(self.job_kind, JOB_KINDS, "JobDocument.job_kind")
        if self.spec is not None:
            if not isinstance(self.spec, Mapping):
                raise ValueError("JobDocument.spec must be a mapping")
            object.__setattr__(self, "spec", dict(self.spec))
        if self.legacy_argv is not None:
            argv = _str_tuple(self.legacy_argv, "JobDocument.legacy_argv")
            unexpanded = [tok for tok in argv if tok.startswith("@") and len(tok) > 1]
            if unexpanded:
                raise ValueError(
                    "JobDocument.legacy_argv must be @-expanded before submission; found "
                    + ", ".join(unexpanded)
                )
            object.__setattr__(self, "legacy_argv", argv)
        argfiles = tuple(self.argfiles)
        if any(not isinstance(a, ArgfileRef) for a in argfiles):
            raise ValueError("JobDocument.argfiles must be ArgfileRef records")
        object.__setattr__(self, "argfiles", argfiles)
        inputs = tuple(self.inputs)
        if any(not isinstance(i, InputRef) for i in inputs):
            raise ValueError("JobDocument.inputs must be InputRef records")
        object.__setattr__(self, "inputs", inputs)
        if self.submit_cwd is not None and (not isinstance(self.submit_cwd, str)
                                            or not Path(self.submit_cwd).is_absolute()):
            raise ValueError("JobDocument.submit_cwd must be an absolute path string")
        members = tuple(self.members)
        if any(not isinstance(m, Mapping) for m in members):
            raise ValueError("JobDocument.members must be job documents (mappings)")
        object.__setattr__(self, "members", tuple(dict(m) for m in members))
        _check_str(self.label, "JobDocument.label")

        if self.job_kind == "engine":
            check_choice(self.workflow, ENGINE_WORKFLOWS, "JobDocument.workflow")
            if (self.spec is None) == (self.legacy_argv is None):
                raise ValueError("an engine job carries exactly one of spec or legacy_argv")
            if self.legacy_argv is not None and self.workflow != "design_package":
                raise ValueError("legacy_argv is only valid for workflow 'design_package'")
        elif self.legacy_argv is not None:
            raise ValueError(f"job_kind {self.job_kind!r} cannot carry legacy_argv")
        if self.argfiles and self.legacy_argv is None:
            raise ValueError("argfiles record a legacy_argv expansion and need legacy_argv")
        if self.inputs:
            if self.legacy_argv is None:
                raise ValueError("inputs are staged for legacy_argv and need legacy_argv")
            pairs = _flag_value_pairs(self.legacy_argv)
            stray = [i.path for i in self.inputs if (i.flag, i.path) not in pairs]
            if stray:
                raise ValueError("JobDocument.inputs not referenced by legacy_argv: " + ", ".join(stray))
        if self.job_kind == "comparison":
            if len(self.members) < 2:
                raise ValueError("a comparison job needs at least two members")
        elif self.members:
            raise ValueError(f"job_kind {self.job_kind!r} cannot carry members")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> JobDocument:
        data = check_document(cls, doc)
        if data.get("legacy_argv") is not None:
            data["legacy_argv"] = tuple(data["legacy_argv"])
        data["argfiles"] = tuple(ArgfileRef.from_dict(a) for a in data.get("argfiles", ()))
        data["inputs"] = tuple(InputRef.from_dict(i) for i in data.get("inputs", ()))
        data["members"] = tuple(data.get("members", ()))
        return cls(**data)


# --------------------------------------------------------------------------- #
# Stages, gates, models, backend                                                #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GateRecord:
    """One gate outcome (§1.6 ``gate`` event: name, value, limit, passed).

    ``passed`` is ``None`` when the gate could not be evaluated (not "passed").
    ``value``/``limit`` are scalars as the producer reported them.
    """

    name: str
    passed: bool | None = None
    value: float | int | str | bool | None = None
    limit: float | int | str | bool | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        _check_str(self.name, "GateRecord.name", allow_none=False)
        if self.passed is not None and not isinstance(self.passed, bool):
            raise ValueError("GateRecord.passed must be a bool or None")
        for name in ("value", "limit"):
            value = getattr(self, name)
            if isinstance(value, float):
                check_finite(value, f"GateRecord.{name}")
            elif value is not None and not isinstance(value, (int, str, bool)):
                raise ValueError(f"GateRecord.{name} must be a JSON scalar")
        _check_str(self.detail, "GateRecord.detail")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> GateRecord:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class StageRecord:
    """One entry of ``manifest.stages[]`` (plan §1.4).

    ``summary_keys`` lists the legacy ``summary.json`` keys this stage owns in
    this run (``manifest.SUMMARY_KEY_OWNERS``); ``source`` says how the status
    was established -- ``legacy_split`` statuses are inferred from banners and
    key ownership, not observed (plan §3 Step 1).  A ``failed`` stage must
    carry ``error``.
    """

    id: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    gates: tuple[GateRecord, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None
    summary_keys: tuple[str, ...] = ()
    source: str = "stage"

    def __post_init__(self) -> None:
        check_stage_id(self.id)
        check_choice(self.status, STAGE_STATUSES, "StageRecord.status")
        check_timestamp(self.started_at, "StageRecord.started_at")
        check_timestamp(self.finished_at, "StageRecord.finished_at")
        gates = tuple(self.gates)
        if any(not isinstance(g, GateRecord) for g in gates):
            raise ValueError("StageRecord.gates must be GateRecord records")
        object.__setattr__(self, "gates", gates)
        object.__setattr__(self, "warnings", _str_tuple(self.warnings, "StageRecord.warnings"))
        object.__setattr__(self, "summary_keys", _str_tuple(self.summary_keys, "StageRecord.summary_keys"))
        _check_str(self.error, "StageRecord.error")
        check_choice(self.source, STAGE_SOURCES, "StageRecord.source")
        if self.status == "failed" and self.error is None:
            raise ValueError(f"failed stage {self.id} must carry an error")
        if self.status in ("succeeded", "skipped", "pending") and self.error is not None:
            raise ValueError(f"stage {self.id} with status {self.status!r} cannot carry an error")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> StageRecord:
        data = check_document(cls, doc)
        data["gates"] = tuple(GateRecord.from_dict(g) for g in data.get("gates", ()))
        data["warnings"] = tuple(data.get("warnings", ()))
        data["summary_keys"] = tuple(data.get("summary_keys", ()))
        return cls(**data)


@dataclass(frozen=True)
class ModelUse:
    """One entry of ``manifest.models_used[]`` (plan §7, research plan §5.1).

    Covers every model, including today's analytic correlations from
    ``model_provenance_dict``; ``bundle_sha256`` is set for fitted/fused
    bundles and feeds ``configuration_id``.
    """

    quantity: str
    model_id: str
    kind: str
    policy: str = "baseline"
    bundle_sha256: str | None = None
    fallback_reason: str | None = None
    applicability: str | None = None

    def __post_init__(self) -> None:
        _check_str(self.quantity, "ModelUse.quantity", allow_none=False)
        _check_str(self.model_id, "ModelUse.model_id", allow_none=False)
        check_choice(self.kind, MODEL_KINDS, "ModelUse.kind")
        check_choice(self.policy, MODEL_POLICIES, "ModelUse.policy")
        _check_sha256(self.bundle_sha256, "ModelUse.bundle_sha256", allow_none=True)
        if self.kind in ("fitted", "fused") and self.bundle_sha256 is None:
            raise ValueError(f"a {self.kind} model must name its bundle_sha256")
        _check_str(self.fallback_reason, "ModelUse.fallback_reason")
        if self.applicability is not None:
            check_choice(self.applicability, APPLICABILITY, "ModelUse.applicability")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ModelUse:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class BackendInfo:
    """``manifest.backend``: where the run executes (plan §1.4).

    ``native_id`` is the supervisor pid (local; it leads the process group)
    or the Slurm job id; ``extra`` holds what the backend needs to act on the
    run later: ``pgid``, ``host`` and, when the submitter asked for it,
    ``tie_to_pid`` (the supervisor cancels the run with reason
    ``submitter_lost`` once that pid is gone).  ``state`` is the last
    observed ``BackendStatus.state``.  Written by ``api.submit`` (queued)
    and by the supervisor (running); the backend's own handle lives in
    ``backend.json``, which only the backend writes.
    """

    name: str
    native_id: str | None = None
    nodes: tuple[str, ...] = ()
    resources: ResourceRequest | None = None
    state: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_choice(self.name, BACKEND_NAMES, "BackendInfo.name")
        _check_str(self.native_id, "BackendInfo.native_id")
        object.__setattr__(self, "nodes", _str_tuple(self.nodes, "BackendInfo.nodes"))
        if self.resources is not None and not isinstance(self.resources, ResourceRequest):
            raise ValueError("BackendInfo.resources must be a ResourceRequest")
        _check_str(self.state, "BackendInfo.state")
        object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> BackendInfo:
        data = check_document(cls, doc)
        data["nodes"] = tuple(data.get("nodes", ()))
        if data.get("resources") is not None:
            data["resources"] = ResourceRequest.from_dict(data["resources"])
        return cls(**data)


# --------------------------------------------------------------------------- #
# RunRecordV2                                                                   #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RunRecordV2:
    """``manifest.json`` schema 2.0.0 (plan §1.4).  See the module docstring.

    Invariants checked in ``__post_init__``:

    * ``schema_version`` has major 2;
    * ``run_status`` in :data:`RUN_STATUSES` (``unknown`` only for backfill);
    * a non-terminal run has no ``ended_at``; a terminal service run has one;
    * a terminal run has no ``pending``/``running`` stage;
    * stage ids are unique; ``hardware_release`` is always ``False``
      (LREKit never releases hardware);
    * ``configuration_id`` is ``cfg:<64 hex>`` or null;
    * ``events`` is ``"events.jsonl"`` or null.

    Unknown top-level keys from a newer 2.x writer are preserved in ``extra``
    and written back at top level, so a rewrite never drops data.

    Provenance: ``provenance`` points at what actually ran.  The supervisor
    re-collects provenance at startup; when it differs from the submitted
    ``provenance.json`` in ``git_sha``/``git_dirty``/``diff_sha256``/
    ``branch``/packages, it writes ``worker_provenance.json``, points
    ``provenance`` at it, keeps the submitted one in
    ``submitted_provenance`` and adds a ``warnings`` entry naming the
    changed fields (a different ``lrekit_path`` fails the run instead).
    ``warnings`` holds such run-level notices; stage warnings stay on the
    stages.
    """

    run_id: str
    job_kind: str
    run_status: str
    schema_version: str = MANIFEST_SCHEMA_VERSION
    origin: str = "service"
    workflow: str | None = None
    package_kind: str | None = None
    package_status: str = "in_progress"
    verdict: str | None = None
    exit_code: int | None = None
    error: str | None = None
    job_digest: str | None = None
    digest_version: int | None = None
    configuration_id: str | None = None
    applicability: str | None = None
    hardware_release: bool = False
    label: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    submitted_job: FileRef | None = None
    requested_reports: tuple[str, ...] = ()
    reports: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    unavailable_reports: tuple[str, ...] = ()
    parts: Mapping[str, Any] | None = None
    stages: tuple[StageRecord, ...] = ()
    artifacts: tuple[ArtifactRecord, ...] = ()
    subassemblies: tuple[SubassemblyMembership, ...] = ()
    models_used: tuple[ModelUse, ...] = ()
    provenance: ProvenanceRef | None = None
    submitted_provenance: ProvenanceRef | None = None
    backend: BackendInfo | None = None
    events: str | None = EVENTS_FILENAME
    warnings: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        match = _SEMVER_RE.match(str(self.schema_version))
        if match is None or match.group(1) != "2":
            raise ValueError(f"RunRecordV2 needs schema 2.x.y, got {self.schema_version!r}")
        check_run_id(self.run_id)
        check_choice(self.job_kind, JOB_KINDS, "RunRecordV2.job_kind")
        check_choice(self.origin, ORIGINS, "RunRecordV2.origin")
        if self.workflow is not None:
            if self.job_kind == "engine":
                check_choice(self.workflow, ENGINE_WORKFLOWS, "RunRecordV2.workflow")
            else:
                _check_str(self.workflow, "RunRecordV2.workflow")
        allowed = RUN_STATUSES + (_BACKFILL_ONLY_STATUSES if self.origin == "backfill" else ())
        check_choice(self.run_status, allowed, "RunRecordV2.run_status")
        check_choice(self.package_status, PACKAGE_STATUSES, "RunRecordV2.package_status")
        if self.verdict is not None:
            check_choice(self.verdict, VERDICTS, "RunRecordV2.verdict")
        if self.exit_code is not None and (isinstance(self.exit_code, bool)
                                           or not isinstance(self.exit_code, int)):
            raise ValueError("RunRecordV2.exit_code must be an int or None")
        for name in ("package_kind", "error", "job_digest", "label"):
            _check_str(getattr(self, name), f"RunRecordV2.{name}")
        if self.digest_version is not None and (isinstance(self.digest_version, bool)
                                                or self.digest_version not in (1, 2)):
            raise ValueError("RunRecordV2.digest_version must be 1, 2 or None")
        if self.configuration_id is not None and not _CONFIGURATION_ID_RE.match(str(self.configuration_id)):
            raise ValueError("RunRecordV2.configuration_id must be 'cfg:<64 hex>'")
        if self.applicability is not None:
            check_choice(self.applicability, APPLICABILITY, "RunRecordV2.applicability")
        if self.hardware_release is not False:
            raise ValueError("hardware_release is always False: LREKit output is never a hardware release")
        for name in ("created_at", "started_at", "ended_at"):
            check_timestamp(getattr(self, name), f"RunRecordV2.{name}")
        if self.ended and self.origin == "service" and self.ended_at is None:
            raise ValueError("an ended service run must carry ended_at")
        if not self.ended and self.run_status != "unknown" and self.ended_at is not None:
            raise ValueError(f"run_status {self.run_status!r} is not terminal but ended_at is set")
        if self.submitted_job is not None and not isinstance(self.submitted_job, FileRef):
            raise ValueError("RunRecordV2.submitted_job must be a FileRef")
        object.__setattr__(self, "requested_reports",
                           _str_tuple(self.requested_reports, "RunRecordV2.requested_reports"))
        object.__setattr__(self, "unavailable_reports",
                           _str_tuple(self.unavailable_reports, "RunRecordV2.unavailable_reports"))
        object.__setattr__(self, "reports", {str(k): dict(v) for k, v in dict(self.reports).items()})
        if self.parts is not None:
            object.__setattr__(self, "parts", dict(self.parts))
        for name, kind in (("stages", StageRecord), ("artifacts", ArtifactRecord),
                           ("subassemblies", SubassemblyMembership), ("models_used", ModelUse)):
            items = tuple(getattr(self, name))
            if any(not isinstance(item, kind) for item in items):
                raise ValueError(f"RunRecordV2.{name} must contain {kind.__name__} records")
            object.__setattr__(self, name, items)
        ids = [s.id for s in self.stages]
        if len(set(ids)) != len(ids):
            raise ValueError("RunRecordV2.stages has duplicate stage ids")
        if self.ended and any(s.status in _LIVE_STAGE_STATUSES for s in self.stages):
            raise ValueError("an ended run cannot have pending or running stages")
        for name in ("provenance", "submitted_provenance"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, ProvenanceRef):
                raise ValueError(f"RunRecordV2.{name} must be a ProvenanceRef")
        object.__setattr__(self, "warnings", _str_tuple(self.warnings, "RunRecordV2.warnings"))
        if any(not w for w in self.warnings):
            raise ValueError("RunRecordV2.warnings must be non-empty strings")
        if self.backend is not None and not isinstance(self.backend, BackendInfo):
            raise ValueError("RunRecordV2.backend must be a BackendInfo")
        if self.events not in (None, EVENTS_FILENAME):
            raise ValueError(f"RunRecordV2.events must be {EVENTS_FILENAME!r} or None")
        extra = dict(self.extra)
        clash = sorted(set(extra) & {f.name for f in dataclasses.fields(self)})
        if clash:
            raise ValueError(f"RunRecordV2.extra shadows known keys: {clash}")
        object.__setattr__(self, "extra", extra)

    # -- lifecycle ----------------------------------------------------------- #

    @property
    def ended(self) -> bool:
        """True once ``run_status`` is terminal; the record is then immutable."""

        return self.run_status in TERMINAL_RUN_STATUSES

    def evolve(self, **changes: Any) -> RunRecordV2:
        """Return a copy with *changes*; refuse once the run has ended.

        Raises ``RunRecordImmutableError`` if this record is ended (plan §1.4:
        a run directory is immutable once the run ends).  Ending the run is
        itself an ``evolve`` from a non-terminal record.
        """

        if self.ended:
            raise RunRecordImmutableError(
                f"run {self.run_id} ended with status {self.run_status!r}; its record is immutable"
            )
        return dataclasses.replace(self, **changes)

    # -- serialisation ------------------------------------------------------- #

    def to_dict(self) -> dict[str, Any]:
        payload = {f.name: to_jsonable(getattr(self, f.name))
                   for f in dataclasses.fields(self) if f.name != "extra"}
        payload.update(to_jsonable(self.extra))
        return payload

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> RunRecordV2:
        """Parse a manifest document; schema 1.x documents are upgraded first."""

        if not isinstance(doc, Mapping):
            raise ValueError("manifest must be a mapping")
        version = str(doc.get("schema_version", ""))
        if version.startswith("1."):
            doc = upgrade_v1_manifest(doc)
        known = {f.name for f in dataclasses.fields(cls)} - {"extra"}
        data = {k: v for k, v in doc.items() if k in known}
        extra = {k: v for k, v in doc.items() if k not in known}
        if "extra" in doc:
            raise ValueError("'extra' is not a manifest key")
        missing = sorted({"run_id", "job_kind", "run_status"} - set(data))
        if missing:
            raise ValueError(f"RunRecordV2: missing required keys {missing}")
        if data.get("submitted_job") is not None:
            data["submitted_job"] = FileRef.from_dict(data["submitted_job"])
        for name in ("provenance", "submitted_provenance"):
            if data.get(name) is not None:
                data[name] = ProvenanceRef.from_dict(data[name])
        if data.get("backend") is not None:
            data["backend"] = BackendInfo.from_dict(data["backend"])
        data["stages"] = tuple(StageRecord.from_dict(s) for s in data.get("stages", ()))
        data["artifacts"] = tuple(ArtifactRecord.from_dict(a) for a in data.get("artifacts", ()))
        data["subassemblies"] = tuple(
            SubassemblyMembership.from_dict(s) for s in data.get("subassemblies", ())
        )
        data["models_used"] = tuple(ModelUse.from_dict(m) for m in data.get("models_used", ()))
        for name in ("requested_reports", "unavailable_reports", "warnings"):
            if name in data:
                data[name] = tuple(data[name])
        return cls(**data, extra=extra)


def upgrade_v1_manifest(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a schema 1.x manifest (``optimization/run_record.py``) to 2.0.0.

    Keeps every v1 key and value except ``run_status``, which is mapped through
    :data:`V1_RUN_STATUS_MAP`; adds ``job_kind="engine"``,
    ``origin="v1_upgrade"``, ``digest_version=1`` (v1 digests are
    ``EngineJobSpec.digest``) and ``events=None`` (v1 runs have no event log).
    Raises ``ValueError`` for an unknown v1 status.  Pure; nothing is written.
    """

    upgraded = dict(doc)
    status = upgraded.get("run_status")
    if status not in V1_RUN_STATUS_MAP:
        raise ValueError(f"unknown v1 run_status {status!r}")
    upgraded["run_status"] = V1_RUN_STATUS_MAP[status]
    upgraded["schema_version"] = MANIFEST_SCHEMA_VERSION
    upgraded.setdefault("job_kind", "engine")
    upgraded["origin"] = "v1_upgrade"
    upgraded.setdefault("digest_version", 1)
    upgraded["events"] = None
    if upgraded.get("submitted_job") is None:
        upgraded.pop("submitted_job", None)
    return upgraded


def write_manifest(run_dir: Path, record: RunRecordV2, *,
                   filename: str = MANIFEST_FILENAME) -> str:
    """Atomically publish *record* as ``<run_dir>/<filename>``; return the text sha256.

    Refuses (``RunRecordImmutableError``) to replace a manifest whose on-disk
    ``run_status`` is terminal unless the new text is byte-identical (an
    idempotent re-write is harmless).  A service record must live in a
    directory named after its ``run_id``.  ``filename`` is
    ``manifest.inferred.json`` for backfill records, which are inferred and
    may be regenerated, so the immutability check applies only to service
    records.

    Concurrency: the terminal check and the replace are not atomic together,
    so this function relies on the single-writer rule (``store`` module
    docstring).  Every caller that can race another writer -- ``api.submit``
    while a dispatcher may launch, ``api.cancel`` of a queued run,
    ``api.status`` ending a lost run, the dispatcher, and the supervisor's
    own transitions (queued -> running, running -> terminal) -- must hold
    ``_io.locked(<run_dir>/.lock)`` and re-read the manifest under it before
    deciding to write.
    """

    run_dir = Path(run_dir)
    if record.origin == "service" and run_dir.name != record.run_id:
        raise ValueError(f"run {record.run_id} must be written in a directory of that name, not {run_dir}")
    path = run_dir / filename
    text = json_text(record.to_dict())
    if record.origin == "service" and path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RunRecordImmutableError(f"cannot verify existing manifest {path}: {exc}") from exc
        if existing.get("run_status") in TERMINAL_RUN_STATUSES and path.read_text(encoding="utf-8") != text:
            raise RunRecordImmutableError(
                f"run {record.run_id} already ended ({existing.get('run_status')}); manifest is immutable"
            )
    return atomic_write_json(path, record.to_dict())


def read_manifest(run_dir: Path, *, filename: str = MANIFEST_FILENAME) -> RunRecordV2:
    """Read and validate ``<run_dir>/<filename>`` (v1 manifests are upgraded).

    Raises ``FileNotFoundError`` if absent and ``ValueError`` if invalid.
    """

    text = (Path(run_dir) / filename).read_text(encoding="utf-8")
    return RunRecordV2.from_dict(json.loads(text))


# --------------------------------------------------------------------------- #
# Ending a run that no worker can finish                                        #
# --------------------------------------------------------------------------- #

def blocked_stages(stages: tuple[StageRecord, ...]) -> tuple[StageRecord, ...]:
    """*stages* with every ``pending``/``running`` stage turned ``blocked``.

    Used when a run ends before (or without) a job host finishing it: a
    stage that never started did not succeed, fail or get skipped -- it was
    blocked by the run ending.  Ended stages are kept as they are.
    """

    return tuple(
        dataclasses.replace(stage, status="blocked", error=None)
        if stage.status in _LIVE_STAGE_STATUSES else stage
        for stage in stages
    )


def end_unstarted(record: RunRecordV2, *, run_status: str, error: str | None = None,
                  warnings: tuple[str, ...] = ()) -> RunRecordV2:
    """The ended form of a run that no job host ever ran.

    Every live stage becomes ``blocked``, ``ended_at`` is now,
    ``package_status`` is ``partial`` (nothing was delivered) and *warnings*
    are appended to the run's warnings.  Used by ``api.cancel`` (a queued
    run cancelled before launch), ``api.submit`` (the backend refused the
    run), the local dispatcher (a queued run with a ``CANCEL`` file, or a
    launch failure) and the supervisor's start-up refusals, so all of them
    end a run in the same shape.  Pure; see :func:`publish_final` for the
    writes.
    """

    if run_status not in TERMINAL_RUN_STATUSES:
        raise ValueError(f"run_status {run_status!r} is not terminal")
    if run_status == "failed" and not error:
        raise ValueError("a failed run must carry an error")
    return record.evolve(
        run_status=run_status, ended_at=utc_now_iso(), error=error,
        stages=blocked_stages(record.stages), package_status="partial",
        warnings=tuple(record.warnings) + tuple(warnings),
    )


def publish_final(run_dir: Path, final: RunRecordV2, *,
                  corrective: Sequence[tuple[str, Mapping[str, Any]]] = (),
                  cancel_reason: str | None = None) -> str:
    """Write a run's ending in the order clients rely on; return the manifest sha256.

    Order (``events.Event`` docstring, "Ordering at the end of a run"):
    one ``stage_finished`` per ``(stage_id, payload)`` in *corrective*
    (``legacy.stage_corrections`` builds them: ``status``, ``source``,
    ``corrective: true`` and ``error`` when set), then the final manifest
    (:func:`write_manifest`), then ``failed`` (payload ``error``) or
    ``cancelled`` (payload ``reason`` when known), then ``run_finished``
    copied from the manifest.

    The caller must hold ``_io.locked(<run_dir>/.lock)`` and be the only
    possible writer of ``events.jsonl`` (no live worker process): the
    ``EventSink`` continues after the last sequence number on disk and may
    truncate a torn final line left by a killed writer.
    """

    if not final.ended:
        raise ValueError(f"run {final.run_id} is not ended ({final.run_status})")
    run_dir = Path(run_dir)
    with EventSink(run_dir / EVENTS_FILENAME, final.run_id) as sink:
        for stage_id, payload in corrective:
            sink.emit("stage_finished", stage=stage_id, payload=payload)
        digest = write_manifest(run_dir, final)
        if final.run_status == "failed":
            sink.emit("failed", payload={"error": final.error or "run failed"})
        elif final.run_status == "cancelled":
            sink.emit("cancelled", payload={"reason": cancel_reason} if cancel_reason else {})
        sink.emit("run_finished", payload={
            "run_status": final.run_status, "verdict": final.verdict,
            "package_status": final.package_status,
        })
    return digest
