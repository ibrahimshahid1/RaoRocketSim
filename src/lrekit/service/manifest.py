"""Artifact records, legacy summary-key ownership and the shared file classifier.

Implements plan §1.5 (the artifact record), the "Legacy summary keys" column of
§1.3 (``SUMMARY_KEY_OWNERS``) and the rule table of §6 that both the legacy
adapter (plan §3 Step 1, at production time) and the backfill (§6, after the
fact) use to turn a directory of loose files into typed records.

Paths in an :class:`ArtifactRecord` are POSIX and relative to the *artifact
root*: ``<run_dir>/out`` for a service run, the source build directory for a
backfill.  Derivative paths (GLB/VTKJS) are relative to the run directory
(``viewer/...``) or, for a backfill, to its record directory in app storage.

Standard library only; importing this module must not import JAX.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from lrekit.service._io import (
    check_choice,
    check_document,
    check_finite,
    dataclass_to_dict,
)
from lrekit.service.stage_ids import (
    LEGACY_STAGE_ORDER,
    STAGE_IDS,
    check_stage_id,
    legacy_index,
)

__all__ = [
    "ARTIFACT_ID_RE",
    "ARTIFACT_ROLES",
    "ARTIFACT_STATUSES",
    "ArtifactRecord",
    "CLASSIFIER_RULES",
    "COMPONENTS",
    "ClassifiedTree",
    "ClassifierRule",
    "DIM_CLASSES",
    "DERIVATIVE_KINDS",
    "Derivative",
    "DimensionBasis",
    "FIDELITY_BASES",
    "FIDELITY_LEVELS",
    "Fidelity",
    "Frame",
    "LEGACY_SUMMARY_KEY_ORDER",
    "PLACEMENT_BASES",
    "STAGE_RULES",
    "ARTIFACT_ALSO_WRITTEN_BY",
    "SUMMARY_KEY_ALSO_WRITTEN_BY",
    "SUMMARY_KEY_FIRST_WRITER",
    "SUMMARY_KEY_OWNERS",
    "SkippedFile",
    "SummaryFailure",
    "UNKNOWN_FORMAT",
    "UNOWNED_FRAGMENT",
    "VIEWER_DERIVATIVE_ROLES",
    "Validity",
    "artifact_format",
    "artifact_stage",
    "check_relative_path",
    "classify",
    "classify_tree",
    "derive_glb",
    "dimension_basis_from_sidecar",
    "match_rule",
    "split_summary",
    "summary_evidence",
    "summary_failures",
    "summary_fragments",
    "summary_run_status",
    "viewer_derivative_candidates",
]

# --------------------------------------------------------------------------- #
# Vocabularies                                                                  #
# --------------------------------------------------------------------------- #

#: §1.5 roles, plus ``other`` for files no rule can place.  ``other`` is an
#: addition: the classifier must account for every file and must not pretend
#: an unknown file is a report.
ARTIFACT_ROLES: tuple[str, ...] = (
    "cad.part", "cad.assembly", "mesh", "figure", "animation", "table",
    "report", "field", "log", "other",
)

#: Component tabs of plan §5, plus ``pump`` for files shared by both pump lines
#: (``pump.json``, ``pump/pump_parameters.json``).  ``None`` means run-level
#: (``summary.json``).
COMPONENTS: tuple[str, ...] = (
    "nozzle", "chamber", "regen", "injector", "pump", "pump.fuel", "pump.ox",
    "electrical", "assembly",
)

ARTIFACT_STATUSES: tuple[str, ...] = ("complete", "partial", "failed")

#: ``BuildFidelity`` (optimization/build.py) as short labels, ordered.
FIDELITY_LEVELS: tuple[str, ...] = ("L0", "L1", "L2", "L3", "L4", "L5")

#: How the fidelity was established.  ``backfilled`` records claim nothing
#: (plan §6 limit 2): ``achieved`` must be ``None``.
FIDELITY_BASES: tuple[str, ...] = ("producer_validated", "path_only", "backfilled")

PLACEMENT_BASES: tuple[str, ...] = ("placeholder", "interface_derived")

#: The 2026-11-11/13 ``DimClass`` set (docs/audits/CAD_GEOMETRY_PROVENANCE_DECISION_2026-11-11.md).
DIM_CLASSES: tuple[str, ...] = ("SOLVED", "RULE", "STANDARD", "MFG", "HEURISTIC", "PLACEHOLDER")

#: DimClasses that block promotion to L4 when they hold a load-bearing dimension.
_BLOCKING_DIM_CLASSES = frozenset({"HEURISTIC", "PLACEHOLDER"})

DERIVATIVE_KINDS: tuple[str, ...] = ("glb", "gltf", "vtkjs", "stl", "png")

ARTIFACT_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_FORMAT_RE = re.compile(r"^[a-z0-9][a-z0-9.]*$")
_CONFIGURATION_ID_RE = re.compile(r"^cfg:[0-9a-f]{64}$")


def check_relative_path(value: Any, field_name: str) -> str:
    """Return *value* if it is a clean relative POSIX path, else ``ValueError``.

    Refuses absolute paths, backslashes, empty segments, ``.`` and ``..``: an
    artifact path is joined onto a run directory by the API, and a path that
    escapes it would let a manifest point the server at arbitrary files.
    """

    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    if "\\" in value or value.startswith("/"):
        raise ValueError(f"{field_name} must be a relative POSIX path: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{field_name} has an empty, '.' or '..' segment: {value!r}")
    return value


def _check_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{field_name} must be 64 lowercase hex characters")
    return value


# --------------------------------------------------------------------------- #
# Artifact record (plan §1.5)                                                   #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Frame:
    """Placement of an artifact in a named frame.

    ``transform`` is a row-major 4x4 homogeneous matrix (16 floats) mapping the
    artifact's own coordinates into ``name``, or ``None`` when unplaced.
    ``placement_basis`` is ``interface_derived`` only where a producer supplies
    the placement (today only the coaxial injector does); everything placed by
    ``export_engine_assembly``'s z-shift layout is ``placeholder`` (§11.7).
    """

    name: str
    placement_basis: str
    transform: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Frame.name must be a non-empty string")
        check_choice(self.placement_basis, PLACEMENT_BASES, "Frame.placement_basis")
        if self.transform is not None:
            values = tuple(self.transform)
            if len(values) != 16:
                raise ValueError(f"Frame.transform needs 16 floats, got {len(values)}")
            object.__setattr__(
                self, "transform",
                tuple(check_finite(v, "Frame.transform", allow_none=False) for v in values),
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Frame:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class Fidelity:
    """Achieved vs supported fidelity of one artifact (RW-S11-02).

    ``achieved`` is what the producer demonstrated (``None`` = no claim);
    ``supported_max`` is the repository ceiling for that part (``PartSpec``).
    L5 is never awarded by software (``optimization/build.py``), so it is
    refused here as an achieved level.
    """

    basis: str
    achieved: str | None = None
    supported_max: str | None = None

    def __post_init__(self) -> None:
        check_choice(self.basis, FIDELITY_BASES, "Fidelity.basis")
        if self.achieved is not None:
            check_choice(self.achieved, FIDELITY_LEVELS, "Fidelity.achieved")
            if self.achieved == "L5":
                raise ValueError("Fidelity.achieved L5 (qualified hardware) is never awarded by software")
        if self.supported_max is not None:
            check_choice(self.supported_max, FIDELITY_LEVELS, "Fidelity.supported_max")
        if self.basis == "backfilled" and self.achieved is not None:
            raise ValueError("a backfilled artifact claims no fidelity: achieved must be None")
        if (self.achieved is not None and self.supported_max is not None
                and FIDELITY_LEVELS.index(self.achieved) > FIDELITY_LEVELS.index(self.supported_max)):
            raise ValueError(
                f"Fidelity.achieved {self.achieved} exceeds supported_max {self.supported_max}"
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Fidelity:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class DimensionBasis:
    """DimClass counts from an artifact's ``.cad.json`` sidecar.

    ``load_bearing_blockers`` names the load-bearing dimensions (sidecar
    ``DimRecord.key``) that are still HEURISTIC or PLACEHOLDER; any entry
    blocks promotion to L4.  Keys must stay stable because RW-S11-07
    tolerances will be keyed by ``(part_key, DimRecord.key)``.
    """

    sidecar: str
    counts: Mapping[str, int] = field(default_factory=dict)
    load_bearing_blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_relative_path(self.sidecar, "DimensionBasis.sidecar")
        counts = dict(self.counts)
        for name, count in counts.items():
            check_choice(name, DIM_CLASSES, "DimensionBasis.counts key")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"DimensionBasis.counts[{name!r}] must be a non-negative int")
        object.__setattr__(self, "counts", counts)
        blockers = tuple(self.load_bearing_blockers)
        if any(not isinstance(b, str) or not b for b in blockers):
            raise ValueError("DimensionBasis.load_bearing_blockers must be non-empty strings")
        object.__setattr__(self, "load_bearing_blockers", blockers)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> DimensionBasis:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class Validity:
    """Geometric validity of a solid or mesh (``None`` = not checked)."""

    valid_solid: bool | None = None
    watertight: bool | None = None
    volume_m3: float | None = None

    def __post_init__(self) -> None:
        for name in ("valid_solid", "watertight"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"Validity.{name} must be a bool or None")
        volume = check_finite(self.volume_m3, "Validity.volume_m3")
        if volume is not None and volume < 0.0:
            raise ValueError("Validity.volume_m3 must be non-negative")
        object.__setattr__(self, "volume_m3", volume)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Validity:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class Derivative:
    """A viewer derivative of an artifact (plan §5), cached by source sha256."""

    kind: str
    path: str
    sha256: str
    linear_tol: float | None = None
    angular_tol: float | None = None

    def __post_init__(self) -> None:
        check_choice(self.kind, DERIVATIVE_KINDS, "Derivative.kind")
        check_relative_path(self.path, "Derivative.path")
        _check_sha256(self.sha256, "Derivative.sha256")
        for name in ("linear_tol", "angular_tol"):
            value = check_finite(getattr(self, name), f"Derivative.{name}")
            if value is not None and value <= 0.0:
                raise ValueError(f"Derivative.{name} must be positive")
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Derivative:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class ArtifactRecord:
    """One produced file, typed and hashed (plan §1.5).

    Field meanings:

    * ``artifact_id`` -- ``"sha256:" + hex`` of the file bytes (content id; two
      byte-identical files share it, ``path`` disambiguates).
    * ``path`` / ``bytes`` -- relative to the artifact root (module docstring).
    * ``role`` / ``component`` / ``part_key`` -- classification.  ``part_key``
      is file level (``fuel_impeller``); ``subassemblies.PART_KEY_TO_PART_ID``
      maps it to one of the 27 ``PartSpec`` ids.
    * ``subassemblies`` -- built-in sub-assembly keys this artifact belongs to.
    * ``format`` -- lowercase file format (``step``, ``stl``, ``png`` ...).
    * ``units`` -- e.g. ``{"length": "mm"}`` (neutral CAD files are mm).
    * ``frame`` / ``fidelity`` / ``dimension_basis`` / ``validity`` -- optional
      evidence; ``None`` means "not established", never "fine".
    * ``stage`` -- producing stage id; ``configuration_id`` -- ``cfg:`` + hex.
    * ``derivatives`` -- viewer derivatives.
    * ``tolerances`` / ``tolerance_scheme`` -- reserved for RW-S11-07 and must
      be ``None`` until then (export control, §11.3).
    * ``status`` -- ``complete``, ``partial`` (e.g. in flight at cancel) or
      ``failed``.

    Invariants: no L4 while ``dimension_basis.load_bearing_blockers`` is
    non-empty; a backfilled artifact claims no fidelity (``Fidelity`` checks).
    """

    artifact_id: str
    path: str
    bytes: int
    role: str
    format: str
    status: str = "complete"
    component: str | None = None
    part_key: str | None = None
    subassemblies: tuple[str, ...] = ()
    units: Mapping[str, str] = field(default_factory=dict)
    frame: Frame | None = None
    fidelity: Fidelity | None = None
    dimension_basis: DimensionBasis | None = None
    validity: Validity | None = None
    stage: str | None = None
    configuration_id: str | None = None
    derivatives: tuple[Derivative, ...] = ()
    tolerances: None = None
    tolerance_scheme: None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not ARTIFACT_ID_RE.match(self.artifact_id):
            raise ValueError(f"artifact_id must be 'sha256:<64 hex>', got {self.artifact_id!r}")
        check_relative_path(self.path, "ArtifactRecord.path")
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int) or self.bytes < 0:
            raise ValueError("ArtifactRecord.bytes must be a non-negative int")
        check_choice(self.role, ARTIFACT_ROLES, "ArtifactRecord.role")
        if not isinstance(self.format, str) or not _FORMAT_RE.match(self.format):
            raise ValueError(f"ArtifactRecord.format must be lowercase, got {self.format!r}")
        check_choice(self.status, ARTIFACT_STATUSES, "ArtifactRecord.status")
        if self.component is not None:
            check_choice(self.component, COMPONENTS, "ArtifactRecord.component")
        if self.part_key is not None and not _KEY_RE.match(str(self.part_key)):
            raise ValueError(f"ArtifactRecord.part_key must be snake_case, got {self.part_key!r}")
        subassemblies = tuple(self.subassemblies)
        for key in subassemblies:
            if not isinstance(key, str) or not _KEY_RE.match(key):
                raise ValueError(f"sub-assembly key must be snake_case, got {key!r}")
        object.__setattr__(self, "subassemblies", subassemblies)
        units = dict(self.units)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in units.items()):
            raise ValueError("ArtifactRecord.units must map strings to strings")
        object.__setattr__(self, "units", units)
        for name, kind in (("frame", Frame), ("fidelity", Fidelity),
                           ("dimension_basis", DimensionBasis), ("validity", Validity)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise ValueError(f"ArtifactRecord.{name} must be a {kind.__name__} or None")
        if self.stage is not None:
            check_stage_id(self.stage)
        if self.configuration_id is not None and not _CONFIGURATION_ID_RE.match(str(self.configuration_id)):
            raise ValueError("ArtifactRecord.configuration_id must be 'cfg:<64 hex>'")
        derivatives = tuple(self.derivatives)
        if any(not isinstance(d, Derivative) for d in derivatives):
            raise ValueError("ArtifactRecord.derivatives must be Derivative records")
        object.__setattr__(self, "derivatives", derivatives)
        if self.tolerances is not None or self.tolerance_scheme is not None:
            raise ValueError(
                "tolerances/tolerance_scheme are reserved (RW-S11-07) and must be None"
            )
        if (self.fidelity is not None and self.fidelity.achieved == "L4"
                and self.dimension_basis is not None
                and self.dimension_basis.load_bearing_blockers):
            raise ValueError(
                "no L4 while a load-bearing dimension is HEURISTIC/PLACEHOLDER: "
                + ", ".join(self.dimension_basis.load_bearing_blockers)
            )

    @property
    def sha256(self) -> str:
        """Hex digest without the ``sha256:`` prefix."""

        return self.artifact_id.split(":", 1)[1]

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ArtifactRecord:
        data = check_document(cls, doc)
        for name, kind in (("frame", Frame), ("fidelity", Fidelity),
                           ("dimension_basis", DimensionBasis), ("validity", Validity)):
            if data.get(name) is not None:
                data[name] = kind.from_dict(data[name])
        data["derivatives"] = tuple(Derivative.from_dict(d) for d in data.get("derivatives", ()))
        data["subassemblies"] = tuple(data.get("subassemblies", ()))
        return cls(**data)


# --------------------------------------------------------------------------- #
# Legacy summary.json key ownership (plan §1.3)                                 #
# --------------------------------------------------------------------------- #

#: Top-level ``summary.json`` key -> owning stage id.
#:
#: Source: the §1.3 "Legacy summary keys" column, extended to every key the
#: runner at 391385c assigns (``summary = {...}`` at 4923 plus each
#: ``summary["k"] = ...``) and to the older keys found across ``builds/``.
#: Keys the plan table does not list are assigned by the runner block that
#: writes them (noted per line).  A key absent here is "unowned": the split
#: keeps it raw (plan §6 limit 4, schema drift).
SUMMARY_KEY_OWNERS: dict[str, str] = {
    # S02.resolve -- run defaults and wall material
    "run_defaults": "S02.resolve",
    "material": "S02.resolve",
    # S03.thermo -- F -> Rt -> mdot and the gas model
    "gamma": "S03.thermo",
    "Rt": "S03.thermo",
    # S04.performance
    "performance": "S04.performance",
    "Cf": "S04.performance",
    "thrust_closure": "S04.performance",
    # S05/S06.contour
    "backend": "S05.contour",
    "contour_method": "S05.contour",
    "epsilon": "S05.contour",
    "length_pct": "S05.contour",
    "theta_N_deg": "S05.contour",
    "theta_E_deg": "S05.contour",
    "contour_reliability": "S05.contour",
    "gate_2e3": "S05.contour",
    "throat_geometry": "S05.contour",
    "chamber": "S05.contour",
    "exit_radius": "S05.contour",
    "max_scaled": "S05.contour",       # not in §1.3; contour solver residual (r.max_scaled)
    "gate_report": "S05.contour",      # not in §1.3; sol.construction_diagnostics["gate_report"]
    # S07
    "wall_sizing": "S07.wall_sizing",
    "wall_profile": "S07.wall_sizing",
    "channel_sizing": "S07.wall_sizing",  # not in §1.3; --auto-size branch at 5424
    "cooling": "S07.cooling",
    "structural": "S07.structural",
    # S08.injector
    "injector": "S08.injector",
    "spray_cstar_coupling": "S08.injector",
    # S09
    "electric_pump": "S09.pump",
    "pump_package": "S09.pump",        # pump CAD runs inside the S09 block at 391385c
    "injector_throttle_map": "S09.throttle_map",  # not in §1.3; 6475
    # S11.injector_package
    "injector_package": "S11.injector_package",   # not in §1.3; 6555
    "injector_cad": "S11.injector_package",       # pre-2026-11 builds only
    # S10.interface
    "injector_interface_resolution": "S10.interface",  # not in §1.3; written at 6444 inside
    #   the S09 line range, but it is the bolted-interface resolution S10 consumes
    "injector_interface": "S10.interface",        # 6655
    # S11 CAD
    "wall_geometry": "S11.wall_cad",   # 6727 (+ nested step/jacket/regen_step keys)
    "regen": "S11.regen_cad",          # 6922
    "engine_assembly": "S11.assembly",  # 6968
    # S14.summary / release / panel
    "configuration_id": "S14.summary",
    "hardware_qualified": "S14.summary",
    "physical_release_readiness": "S14.summary",
    "model_registry_audit": "S14.summary",
    "model_provenance": "S14.summary",
    "flow_model_gates": "S14.summary",
    "reliability": "S14.summary",      # §1.3 places it here, although it is sol.reliability
}

#: Keys that a later stage rewrites after the owner set them, at 391385c.
#: The legacy split attributes the final value to the owner; parity on the
#: owner's fragment must therefore run after these writers too.
SUMMARY_KEY_ALSO_WRITTEN_BY: dict[str, tuple[str, ...]] = {
    "cooling": ("S08.injector",),           # 6045: spray c* coupling re-runs cooling
    "structural": ("S08.injector",),        # 6079: same re-run
    "performance": ("S08.injector",),       # 6186: summary["performance"].update(...) in the
    #   spray c* fixed point (S04's key)
    "thrust_closure": ("S08.injector",),    # 6195: summary["thrust_closure"].update(...), same branch
    "spray_cstar_coupling": ("S14.summary",),  # 5000: default "disabled" stub born in the
    #   summary block, then replaced by S08 at 6182/6208
}

#: Insertion order of the runner's ``summary`` dict at 391385c (dict birth at
#: 4923, then each first assignment).  ``S14.summary`` merges stage fragments in
#: this order so the merged ``summary.json`` matches the legacy key order.
LEGACY_SUMMARY_KEY_ORDER: tuple[str, ...] = (
    "backend", "contour_method", "Rt", "epsilon", "length_pct", "gamma",
    "run_defaults", "max_scaled", "gate_2e3", "reliability",
    "contour_reliability", "theta_N_deg", "theta_E_deg", "Cf",
    "thrust_closure", "exit_radius", "throat_geometry", "chamber",
    "hardware_qualified", "gate_report", "configuration_id",
    "physical_release_readiness", "model_registry_audit", "model_provenance",
    "spray_cstar_coupling", "flow_model_gates", "performance", "material",
    "wall_sizing", "wall_profile", "channel_sizing", "cooling", "structural",
    "injector", "electric_pump", "pump_package",
    "injector_interface_resolution", "injector_throttle_map",
    "injector_package", "injector_interface", "wall_geometry", "regen",
    "engine_assembly",
)


def summary_fragments(summary: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Split a legacy ``summary.json`` into per-stage fragments by key ownership.

    Returns ``(fragments, unowned)``: ``fragments[stage_id]`` holds that
    stage's keys in the order they appear in *summary*; ``unowned`` holds keys
    with no owner (schema drift, research-script summaries such as ``best``),
    kept raw.  Values are not copied.  This is the split plan §3 Step 1 uses
    to fill ``stages[]`` and plan §6 uses for backfilled builds.
    """

    fragments: dict[str, dict[str, Any]] = {}
    unowned: dict[str, Any] = {}
    for key, value in summary.items():
        owner = SUMMARY_KEY_OWNERS.get(key)
        if owner is None:
            unowned[key] = value
        else:
            fragments.setdefault(owner, {})[key] = value
    return fragments, unowned


#: Name of the fragment :func:`split_summary` puts unowned keys in.  It is not
#: a stage id (no ``S<nn>.`` prefix), so it can never collide with one.
UNOWNED_FRAGMENT = "unowned"


def split_summary(summary: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Per-stage fragments of a legacy ``summary.json``, plus an ``unowned`` fragment.

    The single-mapping form of :func:`summary_fragments`: keys are stage ids
    in ``LEGACY_STAGE_ORDER`` (only stages that own at least one present
    key), then :data:`UNOWNED_FRAGMENT` when any key has no owner (schema
    drift and research summaries, kept raw: plan §6 limit 4).  Inside a
    fragment, keys keep their order in *summary*.  ``None`` or ``{}`` gives
    ``{}``.  Values are not copied.  Pure.
    """

    fragments, unowned = summary_fragments(summary or {})
    ordered = {stage: fragments[stage] for stage in LEGACY_STAGE_ORDER if stage in fragments}
    # owners outside the legacy order cannot occur (_check_owner_stages), but
    # keep them rather than drop data if the registries ever diverge
    ordered.update({stage: frag for stage, frag in fragments.items() if stage not in ordered})
    if unowned:
        ordered[UNOWNED_FRAGMENT] = unowned
    return ordered


#: Runner block that *first* writes each owned key at 391385c.  It differs
#: from the owner for keys the summary dict is born with (4923) or that the
#: summary block assigns right after (4992-5059): they are all written inside
#: S05.contour's line range, long before their owners' own blocks (S14's keys
#: in particular exist on every early-exit summary).  It also differs for
#: ``injector_interface_resolution``, written at 6444 inside S09.pump.
#: Ownership (``SUMMARY_KEY_OWNERS``) decides which fragment a key belongs to
#: for parity; the first writer decides what a key's *presence proves*: that
#: the writer's block ran (``summary_evidence``).  This is also why the
#: ``spray_cstar_coupling`` "disabled" stub (5000) no longer marks S08 as run
#: on nozzle-only builds.
SUMMARY_KEY_FIRST_WRITER: dict[str, str] = {
    key: owner for key, owner in SUMMARY_KEY_OWNERS.items()
}
SUMMARY_KEY_FIRST_WRITER.update({
    key: "S05.contour"
    for key in LEGACY_SUMMARY_KEY_ORDER[:LEGACY_SUMMARY_KEY_ORDER.index("material") + 1]
})
SUMMARY_KEY_FIRST_WRITER["injector_interface_resolution"] = "S09.pump"


def summary_evidence(summary: Mapping[str, Any] | None) -> dict[str, tuple[str, ...]]:
    """Stage id -> the present keys proving that stage's runner block executed.

    A key proves its :data:`SUMMARY_KEY_FIRST_WRITER` block ran, not its
    owner.  Unowned keys prove nothing.  ``None`` (no ``summary.json``) gives
    ``{}``.  Pure.
    """

    evidence: dict[str, list[str]] = {}
    for key in summary or {}:
        writer = SUMMARY_KEY_FIRST_WRITER.get(key)
        if writer is not None:
            evidence.setdefault(writer, []).append(key)
    return {stage: tuple(keys) for stage, keys in evidence.items()}


@dataclass(frozen=True)
class SummaryFailure:
    """An in-band failure recorded inside ``summary.json``: the stage, the key, a message."""

    stage: str
    key: str
    error: str

    def __post_init__(self) -> None:
        check_stage_id(self.stage, known_only=True)
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("SummaryFailure.key must be a non-empty string")
        if not isinstance(self.error, str) or not self.error:
            raise ValueError("SummaryFailure.error must be a non-empty string")


def _mapping(summary: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = summary.get(key)
    return value if isinstance(value, Mapping) else {}


def summary_failures(summary: Mapping[str, Any] | None) -> tuple[SummaryFailure, ...]:
    """In-band failures the runner wrote into ``summary.json`` before exiting 2.

    One entry per stage at most, in ``LEGACY_STAGE_ORDER``.  Predicates
    (runner lines at 391385c):

    * ``S08.injector``: ``injector.rejected`` (6214); else ``injector.feasible
      is False`` with no ``wall_geometry`` key (the injector gate exit at
      6386; with ``--allow-infeasible-injector`` the run continues, reaches
      wall CAD and writes ``wall_geometry``, so it is not a failure);
    * ``S09.pump``: ``pump_package.status == "failed"`` (6343); else
      ``electric_pump.feasible is False`` with no ``wall_geometry`` (the pump
      gate exit at 6378; ``--allow-infeasible-pump`` as above);
    * ``S09.throttle_map``: ``injector_throttle_map.status == "failed"`` (6527);
    * ``S11.injector_package``: ``injector_package.status == "failed"`` (6574).

    ``wall_geometry`` is the end-of-run marker: it is written at 6727 outside
    any ``if``, after every early exit that writes ``summary.json``, so its
    presence means the run got past all of them.  Values that are not
    mappings (older schemas) are ignored.  Shared by ``legacy.split_stages``
    (failed-stage attribution) and the backfill (``run_status``).  Pure.
    """

    if not summary:
        return ()
    past_gates = "wall_geometry" in summary
    found: dict[str, SummaryFailure] = {}

    injector = _mapping(summary, "injector")
    if injector.get("rejected"):
        found["S08.injector"] = SummaryFailure(
            "S08.injector", "injector", f"injector rejected: {injector['rejected']}")
    elif injector.get("feasible") is False and not past_gates:
        found["S08.injector"] = SummaryFailure(
            "S08.injector", "injector", "injector gates FAILED (injector.feasible is false)")

    package = _mapping(summary, "pump_package")
    pump = _mapping(summary, "electric_pump")
    if package.get("status") == "failed":
        found["S09.pump"] = SummaryFailure(
            "S09.pump", "pump_package",
            f"pump CAD package failed: {package.get('error') or 'no error recorded'}")
    elif pump.get("feasible") is False and not past_gates:
        found["S09.pump"] = SummaryFailure(
            "S09.pump", "electric_pump", "electric pump gates FAILED (electric_pump.feasible is false)")

    for key, stage, what in (("injector_throttle_map", "S09.throttle_map", "throttle map"),
                             ("injector_package", "S11.injector_package", "pintle CAD package")):
        value = _mapping(summary, key)
        if value.get("status") == "failed":
            found[stage] = SummaryFailure(
                stage, key, f"{what} failed: {value.get('error') or 'no error recorded'}")

    return tuple(found[stage] for stage in sorted(found, key=legacy_index))


def summary_run_status(summary: Mapping[str, Any] | None) -> str:
    """``failed``, ``succeeded`` or ``unknown`` from a ``summary.json`` alone (backfill).

    ``failed`` when :func:`summary_failures` finds anything; ``succeeded``
    when ``wall_geometry`` is present (the end-of-run marker every 391385c
    success writes); otherwise ``unknown``.  An older-schema summary without
    ``wall_geometry`` and without a failure marker (the 2026-07 ``run_*``
    builds) is ``unknown``, not ``succeeded``: the runner also writes
    ``summary.json`` on early exits, so its presence proves nothing.  No
    summary (``None``) is ``unknown`` (plan §6 limit 5).  Pure.
    """

    if summary is None:
        return "unknown"
    if summary_failures(summary):
        return "failed"
    return "succeeded" if "wall_geometry" in summary else "unknown"


# --------------------------------------------------------------------------- #
# Classifier rules (plan §6, seeded from builds/_archive_2026-11-05/tests/13kn_sl_full) #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ClassifierRule:
    """One filename rule: ``fnmatch.fnmatchcase(relpath, pattern)``, first match wins.

    ``relpath`` is the POSIX path relative to the artifact root.  Note that
    fnmatch's ``*`` also matches ``/``; rules therefore spell out directory
    prefixes, and the extension fallbacks at the end deliberately match at
    any depth.  ``part_key`` may be the template ``"{stem}"`` (file name up to
    its first ``.``, so ``wall.cad.json`` -> ``wall``).  ``sidecar`` marks
    ``.cad.json`` files whose DimClass counts become the ``dimension_basis``
    of the artifact with the same stem in the same directory.
    """

    pattern: str
    role: str
    component: str | None = None
    part_key: str | None = None
    sidecar: bool = False

    def __post_init__(self) -> None:
        check_choice(self.role, ARTIFACT_ROLES, "ClassifierRule.role")
        if self.component is not None:
            check_choice(self.component, COMPONENTS, "ClassifierRule.component")
        if self.part_key not in (None, "{stem}") and not _KEY_RE.match(str(self.part_key)):
            raise ValueError(f"ClassifierRule.part_key must be snake_case or '{{stem}}': {self.part_key!r}")


def _rules(role: str, component: str | None, part_key: str | None, *patterns: str) -> list[ClassifierRule]:
    return [ClassifierRule(p, role, component, part_key) for p in patterns]


#: Ordered rule table.  Specific names first, then directory families, then
#: per-extension fallbacks, then ``*`` -> ``other`` so every file gets a role.
CLASSIFIER_RULES: tuple[ClassifierRule, ...] = tuple([
    ClassifierRule("summary.json", "report"),
    ClassifierRule("*.cad.json", "report", None, "{stem}", sidecar=True),
    # nozzle / contour
    *_rules("table", "nozzle", None, "contour.csv", "contour_moc_crossings.csv"),
    *_rules("figure", "nozzle", None, "profile.png", "separation_contour.png",
            "kernel_fan.png", "rao_topology.png", "bde_*.png", "flowfield*.png",
            "frame_moc.png", "frame_particles.png"),
    *_rules("animation", "nozzle", None, "anim_*.gif"),
    # nozzle-only outputs of older builds (vNNN series, visual runs)
    *_rules("table", "nozzle", None, "rao_nozzle_profile.csv", "thrust_chamber_profile.csv"),
    *_rules("cad.part", "nozzle", "{stem}", "rao_nozzle.step", "rao_nozzle.stl",
            "nozzle.step", "nozzle.stl"),
    *_rules("report", "nozzle", None, "design_report*.json"),
    # regen / thrust-chamber wall
    *_rules("figure", "regen", None, "cooling_profile.png", "channel_march.png",
            "cross_section.png", "structural_life.png", "regen_3d.png"),
    *_rules("cad.part", "regen", "wall", "wall.step", "wall.stl"),
    *_rules("cad.part", "regen", "jacket", "jacket.step", "jacket.stl"),
    # regen.step is the channel-wall B-rep (--regen-brep); regen.stl is the
    # "coils" channel visualisation (generate_regen_nozzle, 6905), a visual
    # proxy, never the part
    *_rules("cad.part", "regen", "regen", "regen.step"),
    *_rules("mesh", "regen", "regen", "regen.stl"),
    *_rules("report", "regen", "wall", "wall_ipt_manifest.json"),
    # engine assembly
    *_rules("cad.assembly", "assembly", "engine_assembly", "engine_assembly.step"),
    # injector
    *_rules("report", "injector", None, "pintle.json"),
    *_rules("cad.assembly", "injector", "injector_assembly",
            "pintle/injector_assembly_machined.step"),
    # pintle_reference.* is the whole pintle in one file (export_pintle_cad
    # mode "reference": an assembly of the reference bodies): the STEP is an
    # assembly, the STL its preview mesh.  pintle_parts/* are the four named
    # reference solids (build_pintle_parts), so they stay cad.part below.
    *_rules("cad.assembly", "injector", "pintle_reference", "pintle/pintle_reference.step"),
    *_rules("mesh", "injector", "pintle_reference", "pintle/pintle_reference.stl"),
    # pintle_assembly.step is the runner's second engine-assembly candidate (6950)
    *_rules("cad.assembly", "injector", "pintle_assembly", "pintle/pintle_assembly.step"),
    *_rules("cad.part", "injector", "{stem}", "pintle/pintle_parts/*.step",
            "pintle/pintle_parts/*.stl", "pintle/*.step", "pintle/*.stl"),
    *_rules("figure", "injector", None, "pintle/*.png", "pintle/*.svg", "pintle/*.dxf",
            "injector_*.png"),
    *_rules("table", "injector", None, "pintle/*.csv"),
    *_rules("report", "injector", None, "pintle/*.json"),
    # the coaxial 5-part set written outside pintle/ (e.g. the coaxial_injector
    # study's holes/ and slots/ variants): same file names, any directory
    *_rules("cad.assembly", "injector", "injector_assembly", "*/injector_assembly_machined.step"),
    *_rules("cad.part", "injector", "{stem}", "*/pintle_body.step", "*/pintle_tip.step",
            "*/injector_body.step", "*/orifice_plate.step", "*/faceplate.step"),
    *_rules("report", "injector", None, "*/injector_manufacturing_report.json",
            "*/injector_cad_units.json", "*/pintle_cad_units.json"),
    # June-2026 injector layout (nozzle_run_like10, nozzle_run_copper_pintle):
    # one OCCT STEP of the whole injector plus one STL per body
    *_rules("cad.assembly", "injector", "{stem}", "pintle.step"),
    *_rules("cad.part", "injector", "{stem}", "pintle_stl/*.stl"),
    # pumps.  pump/pump_parts/*.stl are the fast prism envelope meshes
    # (components/pump/cad.py; "plain stl would ship only the placeholder
    # prisms", examples/cli/test_13kn_sealevel_regen_allstl.args) and the
    # reference assembly is a layout of those envelopes: meshes, never parts.
    # Their part_key is kept so a component tab can still show the envelope.
    *_rules("mesh", "electrical", "{stem}", "pump/pump_parts/*_motor.stl",
            "pump/pump_parts/*_inverter.stl", "pump/pump_parts/shared_battery_pack.stl"),
    *_rules("mesh", "pump.fuel", "{stem}", "pump/pump_parts/fuel_*.stl"),
    *_rules("mesh", "pump.ox", "{stem}", "pump/pump_parts/oxidizer_*.stl"),
    *_rules("mesh", "pump", "pump_reference_assembly", "pump/pump_reference_assembly.stl"),
    # pump/pump_brep/: the CadQuery B-rep set (STEP + STL per part); electrical
    # bodies first, then the per-line parts
    *_rules("cad.part", "electrical", "{stem}", "pump/pump_brep/*_motor.st*",
            "pump/pump_brep/*_inverter.st*", "pump/pump_brep/shared_battery_pack.st*"),
    *_rules("cad.assembly", "pump.fuel", "fuel_pump", "pump/pump_brep/fuel_pump.step"),
    *_rules("cad.assembly", "pump.ox", "oxidizer_pump", "pump/pump_brep/oxidizer_pump.step"),
    *_rules("cad.part", "pump.fuel", "{stem}", "pump/pump_brep/fuel_*.st*"),
    *_rules("cad.part", "pump.ox", "{stem}", "pump/pump_brep/oxidizer_*.st*"),
    *_rules("report", "pump", None, "pump.json", "pump_bom.json",
            "pump_reference_geometry.json", "pump/*.json"),
    *_rules("table", "pump", None, "pump/*.csv"),
    *_rules("animation", "pump", None, "pump_particles.gif"),
    # legacy vNNN runs (metadata.txt, cli_*.csv)
    *_rules("table", "nozzle", None, "cli_*.csv"),
    *_rules("report", None, None, "metadata.txt"),
    # CFD result folders (builds/results/*): the reduced nozzle flow fields
    *_rules("field", "nozzle", None, "sims/key_fields/*"),
    # frozen CEA property tables (_archive_2026-11-05/cea_tables/*.npz)
    *_rules("table", None, None, "cea_tables/*.npz", "*/cea_tables/*.npz"),
    # logs that are not *.log: OpenFOAM's log.<utility> (log.blockMesh,
    # log.foamRun.gz ...), compressed or not; before the *.gz field rule
    *_rules("log", None, None, "log.*", "*/log.*"),
    # archives (postProcessing.tar.gz) are not fields; job scripts are the
    # inputs a CFD case was run with
    *_rules("other", None, None, "*.tar.gz", "*.tgz", "*.zip"),
    *_rules("report", None, None, "*.sbatch", "*.sh"),
    # per-extension fallbacks (any depth)
    *_rules("figure", None, None, "*.png", "*.svg", "*.jpg", "*.jpeg", "*.dxf"),
    *_rules("animation", None, None, "*.gif", "*.mp4"),
    *_rules("table", None, None, "*.csv", "*.dat", "*.xy", "*.tsv", "*.xlsx"),
    *_rules("cad.part", None, None, "*.step", "*.stp"),
    *_rules("mesh", None, None, "*.stl", "*.obj", "*.ply", "*.glb", "*.gltf"),
    *_rules("field", None, None, "*.vtk", "*.vtu", "*.vtp", "*.npz", "*.npy", "*.gz"),
    *_rules("log", None, None, "*.log", "*.out", "*.err"),
    *_rules("report", None, None, "*.json", "*.txt", "*.md", "*.pdf", "*.html", "*.tex"),
    ClassifierRule("*", "other"),
])


#: Producing stage per runner output path, ordered ``fnmatch`` patterns, first
#: match wins; paths relative to the runner's ``--out``.  Runner line at
#: 391385c in each comment.  A path no pattern matches (a CFD folder, a
#: research script's output) has no stage (``None``).  Kept apart from
#: :data:`CLASSIFIER_RULES` because the stage depends on which runner block
#: wrote a file, not on what the file is: ``regen.step`` is written in the
#: S11.wall_cad block (6844, ``summary["wall_geometry"]["regen_step"]``),
#: ``regen.stl`` in S11.regen_cad (6917).
STAGE_RULES: tuple[tuple[str, str], ...] = (
    ("summary.json", "S14.summary"),                  # 6982 (and the early exits)
    ("contour.csv", "S05.contour"),                   # 5067
    ("contour_moc_crossings.csv", "S05.contour"),     # 5080
    ("profile.png", "S05.contour"),                   # 5076
    ("separation_contour.png", "S04.performance"),    # 5102
    ("kernel_fan.png", "S12.contour_figures"),        # 5120-5139
    ("rao_topology.png", "S12.contour_figures"),
    ("bde_*.png", "S12.contour_figures"),
    ("flowfield*.png", "S12.contour_figures"),        # 5157
    ("anim_*.gif", "S12.contour_figures"),            # 5182, 5193
    ("frame_*.png", "S12.contour_figures"),
    ("cooling_profile.png", "S07.cooling"),           # 5524 (redrawn by S08 at 6116)
    ("channel_march.png", "S07.cooling"),             # 5530
    ("cross_section.png", "S07.cooling"),             # 5548
    ("structural_life.png", "S07.structural"),        # 5636
    ("pintle.json", "S08.injector"),                  # 6229
    ("pump.json", "S09.pump"),                        # 6244
    ("pump_bom.json", "S09.pump"),                    # 6248
    ("pump_reference_geometry.json", "S09.pump"),     # 6259
    ("pump_particles.gif", "S09.pump"),               # 6368
    ("pump/*", "S09.pump"),                           # 6277-6343 (pump CAD runs inside S09)
    ("pintle/*", "S11.injector_package"),             # 6551
    ("pintle.step", "S11.injector_package"),          # June-2026 layout (pre-391385c)
    ("pintle_stl/*", "S11.injector_package"),
    ("injector_*.png", "S12.injector_figures"),       # 6589
    ("wall.*", "S11.wall_cad"),                       # 6715, 6773 (+ wall.cad.json)
    ("jacket.*", "S11.wall_cad"),                     # 6758, 6811
    ("wall_ipt_manifest.json", "S11.wall_cad"),       # 6889
    ("regen.step", "S11.wall_cad"),                   # 6844 (--regen-brep)
    ("regen.cad.json", "S11.wall_cad"),
    ("regen.stl", "S11.regen_cad"),                   # 6917
    ("regen_3d.png", "S11.regen_cad"),                # 6918
    ("engine_assembly.*", "S11.assembly"),            # 6964 (+ engine_assembly.cad.json)
)

#: Files a later stage rewrites after the producing stage in :data:`STAGE_RULES`
#: wrote them, at 391385c: the S08 spray c* fixed point redraws the S07
#: figures (6116, 6122, 6149, 6171).  ``classify`` marks such a file
#: ``partial`` when any of its writers was in flight, because a cancel during
#: the redraw can leave it half written.
ARTIFACT_ALSO_WRITTEN_BY: dict[str, tuple[str, ...]] = {
    "cooling_profile.png": ("S08.injector",),
    "channel_march.png": ("S08.injector",),
    "cross_section.png": ("S08.injector",),
    "structural_life.png": ("S08.injector",),
}

#: Roles a viewer derivative (GLB) is made for in ``S11.viewer`` (plan §5).
VIEWER_DERIVATIVE_ROLES: tuple[str, ...] = ("cad.part", "cad.assembly", "mesh")

#: ``format`` of a file whose extension is missing or not a usable token.
UNKNOWN_FORMAT = "unknown"

#: Roles that are CAD, i.e. that can carry a ``Fidelity`` at run time.
_CAD_ROLES = frozenset({"cad.part", "cad.assembly"})
#: Finder/AppleDouble metadata: listed as skipped, never classified.
_SKIPPED_NAMES = frozenset({".DS_Store"})
_APPLEDOUBLE_PREFIX = "._"
#: Schema of the per-directory unit sidecars (``pump_cad_units.json``,
#: ``pintle_cad_units.json``, ``injector_cad_units.json``).
_UNIT_SIDECAR_SCHEMA = "raosim.cad_units.v1"
_UNIT_SIDECAR_PATTERN = "*cad_units.json"
#: Headers of LREKit's own binary STL writers.  All write the caller's SI
#: arrays unscaled, so the coordinates are metres:
#: ``geometry.export._write_stl`` (``wall.stl``, ``jacket.stl`` and the pump
#: envelopes in ``pump/pump_parts/``) and ``components.cooling.geometry.write_stl``
#: (``regen.stl``).  Verified on ``13kn_sl_full``: ``wall.stl`` spans 0.47 in
#: x for a 0.47 m chamber.  Older builds carry the same writer's header from
#: before the rename (``RaoRocketSim nozzle``, changed in 30c9e02) and an
#: earlier wall writer's ``rao_wall`` (``run_anim/wall.stl``: 0.15 long, 0.063
#: in radius, a nozzle in metres).  OCCT-written STLs ("STL Exported by Open
#: CASCADE Technology") carry no unit at all and get one only from a sidecar.
_SI_STL_HEADERS: tuple[bytes, ...] = (b"LREKit nozzle", b"regen_nozzle", b"RaoRocketSim nozzle",
                                      b"rao_wall")
_STEP_SI_PREFIX_UNITS: dict[str | None, str] = {
    None: "m", "MILLI": "mm", "CENTI": "cm", "DECI": "dm", "MICRO": "um", "KILO": "km",
}
_STEP_CONVERSION_UNITS: dict[str, str] = {"INCH": "in", "FOOT": "ft", "MIL": "mil"}
_STEP_UNIT_STATEMENT_RE = re.compile(rb"\(\s*([^;]*\bLENGTH_UNIT\s*\(\s*\)[^;]*)\)\s*;")
_STEP_SI_UNIT_RE = re.compile(rb"SI_UNIT\s*\(\s*(?:\$|\.([A-Z]+)\.)\s*,\s*\.METRE\.\s*\)")
_STEP_CONVERSION_RE = re.compile(rb"CONVERSION_BASED_UNIT\s*\(\s*'([^']*)'")
#: Bytes carried from one hashing chunk to the next so a STEP unit statement
#: split across a chunk boundary is still seen whole.
_STEP_PROBE_OVERLAP = 4096
_HASH_CHUNK = 1 << 20
#: Provisional names of the DimRecord list in a ``.cad.json`` sidecar.  The
#: schema is IBR-48's to define (CAD provenance decision P0.5: key, value,
#: class, source_id, ...); no sidecar at 391385c carries one.
_DIM_RECORD_KEYS: tuple[str, ...] = ("dim_records", "dimensions")


@dataclass(frozen=True)
class SkippedFile:
    """A directory entry the classifier did not turn into a record, and why.

    Skipped entries are reported, never dropped silently: Finder metadata
    (``.DS_Store``, AppleDouble ``._*``), symlinks that leave the artifact
    root or are broken, directory symlinks (not followed, so a link cycle
    cannot loop), special files, and names that are not a clean relative
    POSIX path.  ``path`` is relative to the artifact root.
    """

    path: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)


@dataclass(frozen=True)
class ClassifiedTree:
    """Everything :func:`classify_tree` found: the records and the skipped entries."""

    artifacts: tuple[ArtifactRecord, ...]
    skipped: tuple[SkippedFile, ...] = ()


def match_rule(relpath: str) -> ClassifierRule:
    """First :data:`CLASSIFIER_RULES` entry matching *relpath* (the ``*`` rule at worst)."""

    for rule in CLASSIFIER_RULES:
        if fnmatch.fnmatchcase(relpath, rule.pattern):
            return rule
    raise AssertionError("CLASSIFIER_RULES must end with the '*' rule")  # pragma: no cover


def artifact_stage(relpath: str) -> str | None:
    """Producing stage of a runner output at *relpath* (:data:`STAGE_RULES`), or ``None``."""

    for pattern, stage in STAGE_RULES:
        if fnmatch.fnmatchcase(relpath, pattern):
            return stage
    return None


def artifact_format(relpath: str) -> str:
    """Lowercased final extension of *relpath*; ``step`` for ``.stp``.

    :data:`UNKNOWN_FORMAT` when there is no extension, or when it is not a
    usable token (all digits, as in OpenFOAM time directories such as
    ``0.0164``, or characters outside ``[a-z0-9.]``).
    """

    suffix = PurePosixPath(relpath).suffix.lower()[1:]
    if suffix == "stp":
        return "step"
    if not suffix or suffix.isdigit() or not _FORMAT_RE.match(suffix):
        return UNKNOWN_FORMAT
    return suffix


def _stem(relpath: str) -> str:
    """File name up to its first ``.`` (``wall.cad.json`` -> ``wall``)."""

    return PurePosixPath(relpath).name.split(".", 1)[0]


def _step_length_unit(window: bytes) -> str | None:
    """Length unit declared by the first complete ``LENGTH_UNIT`` statement in *window*."""

    for statement in _STEP_UNIT_STATEMENT_RE.finditer(window):
        body = statement.group(1)
        si_unit = _STEP_SI_UNIT_RE.search(body)
        if si_unit is not None:
            prefix = si_unit.group(1).decode("ascii") if si_unit.group(1) else None
            unit = _STEP_SI_PREFIX_UNITS.get(prefix)
            if unit is not None:
                return unit
        conversion = _STEP_CONVERSION_RE.search(body)
        if conversion is not None:
            unit = _STEP_CONVERSION_UNITS.get(conversion.group(1).decode("ascii", "replace").upper())
            if unit is not None:
                return unit
    return None


def _hash_and_probe(path: Path, *, probe_step: bool) -> tuple[str, int, bytes, str | None]:
    """One streamed pass: ``(sha256 hex, bytes, first 80 bytes, STEP length unit)``.

    The STEP unit is read from the file itself (``LENGTH_UNIT`` + ``SI_UNIT``
    or ``CONVERSION_BASED_UNIT``), which is the only unit statement a STEP
    reader honours; OCCT writes it near the end of a part file, so the whole
    file is scanned, in the same pass as the hash.  Memory stays flat
    (1 MiB chunks) for the 45 MB ``regen.stl`` and large CFD fields.
    """

    digest = hashlib.sha256()
    size = 0
    head = b""
    unit: str | None = None
    tail = b""
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
            if not size:
                head = chunk[:80]
            size += len(chunk)
            if probe_step and unit is None:
                window = tail + chunk
                if b"LENGTH_UNIT" in window:
                    unit = _step_length_unit(window)
                tail = window[-_STEP_PROBE_OVERLAP:]
    return digest.hexdigest(), size, head, unit


def _read_json(path: Path) -> Any:
    """Parsed JSON of a small sidecar, or ``None`` if it is not valid JSON."""

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def dimension_basis_from_sidecar(doc: Any, sidecar: str) -> DimensionBasis | None:
    """DimClass counts and load-bearing blockers from a ``.cad.json`` document.

    PROVISIONAL until IBR-48 fixes the sidecar's DimRecord schema.  Reads a
    list under ``dim_records`` or ``dimensions`` whose entries carry ``key``
    and ``class`` (or ``dim_class``) per the CAD provenance decision (P0.5).
    That ledger is scoped to load-bearing dimensions, so a HEURISTIC or
    PLACEHOLDER record is a blocker unless it says ``"load_bearing": false``.
    Entries with an unknown class are ignored.  Returns ``None`` when the
    sidecar has no such list, which is every sidecar at 391385c
    (``raosim.cad_export.v1``, ``raosim.engine_cad.v1``).  Pure.
    """

    if not isinstance(doc, Mapping):
        return None
    records = next((doc[k] for k in _DIM_RECORD_KEYS if isinstance(doc.get(k), list)), None)
    if records is None:
        return None
    counts: dict[str, int] = {}
    blockers: list[str] = []
    for entry in records:
        if not isinstance(entry, Mapping):
            continue
        dim_class = entry.get("class", entry.get("dim_class"))
        if dim_class not in DIM_CLASSES:
            continue
        counts[dim_class] = counts.get(dim_class, 0) + 1
        key = entry.get("key")
        if (dim_class in _BLOCKING_DIM_CLASSES and entry.get("load_bearing", True) is not False
                and isinstance(key, str) and key):
            blockers.append(key)
    return DimensionBasis(sidecar, counts, tuple(blockers))


@dataclass
class _Entry:
    """Working state of one file while the tree is classified."""

    relpath: str
    path: Path
    rule: ClassifierRule
    format: str
    role: str
    component: str | None
    part_key: str | None
    sha256: str = ""
    size: int = 0
    head: bytes = b""
    step_unit: str | None = None


def _scan(root: Path) -> tuple[list[tuple[str, Path]], list[SkippedFile]]:
    """Regular files under *root* as ``(relpath, path)``, plus what was skipped.

    Directory symlinks are listed as skipped and not followed.  A file
    symlink is classified (under its own path, with its target's bytes) only
    when the target is a regular file inside *root*.  Listing errors raise
    ``OSError`` rather than silently shortening the result.
    """

    files: list[tuple[str, Path]] = []
    skipped: list[SkippedFile] = []
    root_real = os.path.realpath(root)

    def on_error(exc: OSError) -> None:
        raise exc

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=on_error):
        directory = Path(dirpath)
        dirnames.sort()
        for name in list(dirnames):
            if (directory / name).is_symlink():
                skipped.append(SkippedFile(
                    (directory / name).relative_to(root).as_posix(),
                    "directory symlink (not followed)"))
        for name in sorted(filenames):
            path = directory / name
            relpath = path.relative_to(root).as_posix()
            if name in _SKIPPED_NAMES or name.startswith(_APPLEDOUBLE_PREFIX):
                skipped.append(SkippedFile(relpath, "macOS metadata"))
                continue
            try:
                check_relative_path(relpath, "artifact path")
            except ValueError as exc:
                skipped.append(SkippedFile(relpath, f"path not representable: {exc}"))
                continue
            if path.is_symlink():
                target = os.path.realpath(path)
                if not os.path.exists(target):
                    skipped.append(SkippedFile(relpath, "broken symlink"))
                    continue
                if os.path.commonpath([root_real, target]) != root_real:
                    skipped.append(SkippedFile(relpath, "symlink leaves the artifact root"))
                    continue
            if not path.is_file():
                skipped.append(SkippedFile(relpath, "not a regular file"))
                continue
            files.append((relpath, path))
    files.sort(key=lambda item: item[0])
    return files, skipped


def classify_tree(out_dir: Path, *, produced_at_run: bool = True,
                  partial_stages: Iterable[str] = ()) -> ClassifiedTree:
    """:func:`classify`, plus the entries that were skipped and why.

    The backfill records ``skipped`` in the inferred manifest so a skipped
    file is visible.  See :func:`classify` for the rules.
    """

    from lrekit.service.subassemblies import (  # local: subassemblies imports this module
        PART_KEY_TO_PART_ID,
        PART_SUPPORTED_FIDELITY,
        subassemblies_for_part_key,
    )

    root = Path(out_dir)
    if not root.exists():
        raise FileNotFoundError(f"artifact root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"artifact root is not a directory: {root}")
    partial = frozenset(partial_stages)
    for stage in partial:
        check_stage_id(stage)

    files, skipped = _scan(root)
    entries: list[_Entry] = []
    for relpath, path in files:
        rule = match_rule(relpath)
        part_key = _stem(relpath) if rule.part_key == "{stem}" else rule.part_key
        entries.append(_Entry(relpath, path, rule, artifact_format(relpath), rule.role,
                              rule.component, part_key))

    # STEP/STL siblings: the STL is the tessellation of that B-rep
    step_stems = {(str(PurePosixPath(e.relpath).parent), PurePosixPath(e.relpath).stem)
                  for e in entries if e.format == "step"}
    for entry in entries:
        key = (str(PurePosixPath(entry.relpath).parent), PurePosixPath(entry.relpath).stem)
        if entry.role == "cad.part" and entry.format == "stl" and key in step_stems:
            entry.role = "mesh"

    for entry in entries:
        entry.sha256, entry.size, entry.head, entry.step_unit = _hash_and_probe(
            entry.path, probe_step=entry.format == "step")

    by_path = {entry.relpath: entry for entry in entries}

    # per-directory unit sidecars (raosim.cad_units.v1): {dir: {basename: unit}}
    unit_maps: dict[str, dict[str, str]] = {}
    for entry in entries:
        if fnmatch.fnmatchcase(PurePosixPath(entry.relpath).name, _UNIT_SIDECAR_PATTERN):
            doc = _read_json(entry.path)
            if (isinstance(doc, Mapping) and doc.get("schema") == _UNIT_SIDECAR_SCHEMA
                    and isinstance(doc.get("files"), Mapping)):
                unit_maps.setdefault(str(PurePosixPath(entry.relpath).parent), {}).update({
                    str(name): unit for name, unit in doc["files"].items()
                    if isinstance(unit, str) and unit
                })

    # .cad.json sidecars: subject -> (sidecar relpath, linear unit, dimension basis)
    cad_sidecars: dict[str, tuple[str, str | None, DimensionBasis | None]] = {}
    sidecar_subject: dict[str, str] = {}
    for entry in entries:
        if not entry.rule.sidecar:
            continue
        doc = _read_json(entry.path)
        directory = PurePosixPath(entry.relpath).parent
        named = doc.get("artifact") if isinstance(doc, Mapping) else None
        if isinstance(named, str) and named and "/" not in named and "\\" not in named:
            subject = (directory / named).as_posix()
        else:
            subject = (directory / f"{_stem(entry.relpath)}.step").as_posix()
        unit = None
        if isinstance(doc, Mapping):
            unit = doc.get("neutral_file_linear_unit")
            units_doc = doc.get("units")
            if unit is None and isinstance(units_doc, Mapping):
                unit = units_doc.get("neutral_file_linear_unit")
        sidecar_subject[entry.relpath] = subject
        cad_sidecars[subject] = (
            entry.relpath,
            unit if isinstance(unit, str) and unit else None,
            dimension_basis_from_sidecar(doc, entry.relpath),
        )

    records: list[ArtifactRecord] = []
    for entry in entries:
        relpath = entry.relpath
        name = PurePosixPath(relpath).name
        directory = str(PurePosixPath(relpath).parent)
        component, part_key, stage = entry.component, entry.part_key, artifact_stage(relpath)
        subject = by_path.get(sidecar_subject.get(relpath, ""))
        if subject is not None:  # a sidecar describes its subject's component/part
            component = subject.component if component is None else component
            part_key = subject.part_key or part_key
            stage = stage or artifact_stage(subject.relpath)

        units: dict[str, str] = {}
        sidecar_info = cad_sidecars.get(relpath)
        mapped = unit_maps.get(directory, {}).get(name)
        if entry.format == "step":
            candidates = ((entry.step_unit, "step_header"), (mapped, "unit_sidecar"),
                          (sidecar_info[1] if sidecar_info else None, "cad_sidecar"))
        elif entry.format == "stl":
            header_unit = "m" if entry.head.startswith(_SI_STL_HEADERS) else None
            candidates = ((mapped, "unit_sidecar"),
                          (sidecar_info[1] if sidecar_info else None, "cad_sidecar"),
                          (header_unit, "stl_header"))
        else:
            candidates = ((mapped, "unit_sidecar"),)
        for unit, basis in candidates:
            if unit:
                units = {"length": unit, "length_basis": basis}
                break

        supported_max = None
        if entry.role in _CAD_ROLES:
            part_id = PART_KEY_TO_PART_ID.get(part_key or "")
            supported_max = PART_SUPPORTED_FIDELITY.get(part_id) if part_id else None
        if not produced_at_run:
            fidelity: Fidelity | None = Fidelity("backfilled", supported_max=supported_max)
        elif entry.role in _CAD_ROLES:
            fidelity = Fidelity("path_only", supported_max=supported_max)
        else:
            fidelity = None

        records.append(ArtifactRecord(
            artifact_id=f"sha256:{entry.sha256}",
            path=relpath,
            bytes=entry.size,
            role=entry.role,
            format=entry.format,
            status=("partial" if (stage is not None and stage in partial)
                    or any(s in partial for s in ARTIFACT_ALSO_WRITTEN_BY.get(relpath, ()))
                    else "complete"),
            component=component,
            part_key=part_key,
            subassemblies=(subassemblies_for_part_key(part_key)
                           if entry.role == "cad.part" else ()),
            units=units,
            fidelity=fidelity,
            dimension_basis=sidecar_info[2] if sidecar_info else None,
            stage=stage,
        ))
    return ClassifiedTree(tuple(records), tuple(skipped))


def classify(out_dir: Path, *, produced_at_run: bool = True,
             partial_stages: Iterable[str] = ()) -> list[ArtifactRecord]:
    """Classify every file under *out_dir* into hashed :class:`ArtifactRecord`s.

    Implements the shared classifier of plan §3 Step 1 and §6 (one function
    for both the legacy adapter and the backfill).

    Inputs:
        out_dir: the artifact root (``<run_dir>/out``, or a build directory
            for backfill).  Read-only: this function never writes.
        produced_at_run: ``True`` when called by the worker right after the
            runner exits (hashes taken at production time); ``False`` for the
            backfill, where hashes are taken long after the fact.
        partial_stages: stage ids whose artifacts get ``status="partial"``
            (the stage in flight when a cancel or kill landed, plan §1.6),
            including files that stage rewrites
            (:data:`ARTIFACT_ALSO_WRITTEN_BY`); every other record is
            ``complete``.

    Output: one record per regular file, sorted by ``path``.  Rules:

    * walk recursively; Finder metadata (``.DS_Store``, ``._*``), broken
      symlinks, symlinks that leave *out_dir*, directory symlinks and special
      files are skipped (:func:`classify_tree` reports them); match each
      POSIX relpath against :data:`CLASSIFIER_RULES` (first match, the ``*``
      rule gives role ``other``, so no file is dropped); fill
      ``role``/``component``/``part_key`` (expanding ``{stem}``) and
      ``format`` (:func:`artifact_format`);
    * ``artifact_id``/``bytes`` from one streamed sha256 pass;
    * ``units`` -- ``{"length": <unit>, "length_basis": <where it came
      from>}``, only when there is evidence, else ``{}``:

      - STEP: the file's own ``LENGTH_UNIT`` statement (``step_header``),
        else the directory's ``*cad_units.json`` map (``unit_sidecar``), else
        the ``.cad.json`` sidecar's ``neutral_file_linear_unit``
        (``cad_sidecar``);
      - STL (no unit in the format): ``unit_sidecar``, else ``cad_sidecar``,
        else ``stl_header`` = ``m`` for LREKit's own STL writers, which write
        SI arrays unscaled.  So ``wall.stl``, ``jacket.stl``, ``regen.stl``
        and the ``pump/pump_parts`` envelopes are **metres**, while the OCCT
        STLs in ``pump/pump_brep`` are millimetres (``pump_cad_units.json``)
        and an OCCT STL without a sidecar (13kn_sl_full's
        ``pintle/pintle_reference.stl``) has no unit.  "Neutral CAD is mm"
        holds only for STEP and sidecar-covered files;
      - other files: ``unit_sidecar`` only;
    * ``*.cad.json`` sidecars: ``report`` records with the component,
      part key and stage of their subject (the sidecar's ``artifact``, else
      ``<stem>.step`` in the same directory); their DimClass counts
      (:func:`dimension_basis_from_sidecar`, provisional until IBR-48 defines
      the DimRecord schema) set the subject's ``dimension_basis``;
    * STEP/STL siblings: when a ``.step`` and ``.stl`` share a stem in one
      directory, the STEP keeps its role and the STL becomes ``mesh`` (it is
      the tessellation of that B-rep).  Envelopes and proxies are ``mesh`` by
      rule already (``pump/pump_parts/*.stl``, ``regen.stl``,
      ``pintle/pintle_reference.stl``), with their ``part_key`` kept.  So
      ``cad.part`` means "a B-rep, or the only exported solid of a part"
      (``wall.stl``/``jacket.stl`` without a STEP), and two ``cad.part``
      records can share a ``part_key`` only across directories (e.g.
      ``pintle/pintle_tip.step`` and ``pintle/pintle_parts/pintle_tip.stl``);
      ``subassemblies.resolve_membership`` picks one per part key;
    * ``subassemblies`` from ``subassemblies.subassemblies_for_part_key``, for
      ``cad.part`` records only (a mesh or a figure is not a member);
    * ``fidelity``: ``produced_at_run=False`` -> ``Fidelity("backfilled")``
      on every record (no claim, plan §6 limit 2); ``True`` ->
      ``Fidelity("path_only")`` on CAD roles, ``None`` otherwise, because
      the legacy runner validates nothing per artifact
      (``_PART_ARTIFACT_KEYS = {}``); ``supported_max`` is the ``PartSpec``
      ceiling (``subassemblies.PART_SUPPORTED_FIDELITY``) for CAD records
      whose part key has one; ``producer_validated`` is reserved for the
      ArtifactWriter (M4);
    * ``stage``: :func:`artifact_stage` (:data:`STAGE_RULES`); ``None``
      outside the runner's layout;
    * ``frame``/``validity``/``configuration_id``: ``None`` in M1 (no
      producer supplies them yet); ``derivatives`` empty (GLBs are M3:
      :func:`viewer_derivative_candidates`, :func:`derive_glb`).

    Side effects: none (pure read).  Errors: ``FileNotFoundError`` if
    *out_dir* does not exist, ``NotADirectoryError`` if it is a file; an
    unreadable file or directory raises ``OSError`` (the caller records the
    failure instead of publishing a partial list).

    Reference acceptance (M1): ``builds/_archive_2026-11-05/tests/13kn_sl_full``
    yields 102 records with components nozzle, regen, injector, pump,
    pump.fuel, pump.ox and electrical, and no ``other``; no ``pump_parts/``
    envelope and not ``regen.stl`` is a ``cad.part``.
    """

    return list(classify_tree(out_dir, produced_at_run=produced_at_run,
                              partial_stages=partial_stages).artifacts)


def viewer_derivative_candidates(artifacts: Iterable[ArtifactRecord]) -> tuple[ArtifactRecord, ...]:
    """Records ``S11.viewer`` will make a GLB for (plan §5): the M3 hook's input.

    CAD and mesh roles (:data:`VIEWER_DERIVATIVE_ROLES`) in STEP or STL,
    one per source sha256 (derivatives are cached by source hash, so
    byte-identical files share one GLB), first path wins.  Pure.
    """

    seen: set[str] = set()
    picked: list[ArtifactRecord] = []
    for record in sorted(artifacts, key=lambda r: r.path):
        if (record.role in VIEWER_DERIVATIVE_ROLES and record.format in ("step", "stl")
                and record.artifact_id not in seen):
            seen.add(record.artifact_id)
            picked.append(record)
    return tuple(picked)


def derive_glb(record: ArtifactRecord, *, artifact_root: Path, viewer_dir: Path,
               linear_tol: float = 0.1, angular_tol: float = 0.1) -> Derivative:
    """HOOK, not implemented in M1: write the GLB derivative of *record*.

    M3 (``S11.viewer``, plan §5) fills this in: STEP via a one-part
    ``cq.Assembly`` export, STL via ``trimesh`` (both outside this
    standard-library module), metres plus the engine-frame transform applied
    explicitly, cached under *viewer_dir* by the source sha256, returning
    the :class:`Derivative` to add to ``record.derivatives``.  Until then
    every record has ``derivatives=()`` and the backfill generates nothing
    (plan §6: GLBs are made lazily).
    """

    raise NotImplementedError(
        "GLB derivatives are produced by S11.viewer in M3 (plan §5); M1 records derivatives=()"
    )


def _check_owner_stages() -> None:  # pragma: no cover - import-time self check
    bad = sorted(set(SUMMARY_KEY_OWNERS.values()) - STAGE_IDS)
    if bad:
        raise RuntimeError(f"SUMMARY_KEY_OWNERS names unregistered stages: {bad}")


_check_owner_stages()
