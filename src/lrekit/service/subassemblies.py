"""Built-in sub-assemblies keyed on the 27 ``PartSpec`` ids (plan §5).

Two levels of part identity meet here:

* ``PART_IDS`` -- the 27 ``PartSpec.part_id`` values of
  ``lrekit.optimization.build.ENGINE_PART_MANIFEST`` (the expected-part
  contract, including the 13 ``L0`` parts nothing models yet).  They are
  copied, not imported, because importing ``lrekit.optimization`` imports JAX
  and this module is loaded by the API process.  ``tests/service`` asserts the
  copy equals the manifest.
* file-level ``part_key`` values on :class:`~lrekit.service.manifest.ArtifactRecord`
  (``fuel_impeller``, ``wall``).  ``PART_KEY_TO_PART_ID`` maps them up.

A :class:`SubassemblyDef` names ``PartSpec`` ids; a run's manifest stores the
*resolved* :class:`SubassemblyMembership`: which artifact files represent each
part in that run (:class:`SubassemblyMember`), and which parts have none.
User-defined sub-assemblies are named member lists in Postgres (M3) and never
pass through this registry.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from lrekit.service._io import check_choice, check_document, check_finite, dataclass_to_dict
from lrekit.service.manifest import check_relative_path

__all__ = [
    "ENGINE_ASSEMBLY_CHILD_PART_IDS",
    "InterferenceCheck",
    "PART_IDS",
    "PART_KEY_TO_PART_ID",
    "PART_SUPPORTED_FIDELITY",
    "MEMBER_FORMAT_PREFERENCE",
    "SUBASSEMBLIES",
    "SubassemblyDef",
    "SubassemblyMember",
    "SubassemblyMembership",
    "candidate_artifacts",
    "interference_from_summary",
    "resolve_builtin_memberships",
    "resolve_membership",
    "subassemblies_for_part_key",
    "tag_members",
]

_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_PLACEMENT_BASES = ("placeholder", "interface_derived", "none")

#: The 27 PartSpec ids, in ENGINE_PART_MANIFEST order (optimization/build.py at 391385c).
PART_IDS: tuple[str, ...] = (
    "thrust_chamber.liner",
    "thrust_chamber.channel_lands",
    "thrust_chamber.closeout",
    "chamber_interface.flange",
    "injector.body",
    "injector.faceplate",
    "injector.pintle_post",
    "injector.pintle_tip",
    "injector.orifice_plate",
    "feed.fuel_pump",
    "feed.oxidizer_pump",
    "electrical.motor",
    "electrical.inverter",
    "electrical.battery",
    "valves.main_fuel",
    "valves.main_oxidizer",
    "valves.igniter",
    "lines.fuel",
    "lines.oxidizer",
    "rotating.bearings",
    "rotating.seals",
    "structure.gimbal",
    "structure.mounts",
    "igniter.assembly",
    "injector.film_ring",
    "fasteners.interface_bolts",
    "avionics.harness",
)

_PART_ID_SET = frozenset(PART_IDS)

#: ``PartSpec.supported_fidelity`` per part id, as ``manifest.FIDELITY_LEVELS``
#: labels (copied from ``ENGINE_PART_MANIFEST`` at 391385c for the same
#: import-weight reason; ``tests/service`` asserts the copy).  This is the
#: repository ceiling, used as ``Fidelity.supported_max``; it is never an
#: achieved level.
PART_SUPPORTED_FIDELITY: dict[str, str] = {
    **{part_id: "L2" for part_id in PART_IDS[:11]},   # thrust chamber .. oxidizer pump
    "electrical.motor": "L1",
    "electrical.inverter": "L1",
    "electrical.battery": "L1",
    **{part_id: "L0" for part_id in PART_IDS[14:25]},  # valves .. film ring: no model
    "fasteners.interface_bolts": "L1",
    "avionics.harness": "L0",
}


def _pump_line(role: str, part_id: str) -> dict[str, str]:
    bodies = ("impeller", "inducer", "diffuser_ring", "diffuser_volute", "volute_body",
              "volute_casing", "volute_front_cover", "shaft", "pump")
    mapping = {f"{role}_{body}": part_id for body in bodies}
    mapping[f"{role}_motor"] = "electrical.motor"
    mapping[f"{role}_inverter"] = "electrical.inverter"
    return mapping


#: File-level part key -> PartSpec id, seeded from the 13kn_sl_full inventory
#: and the 391385c exporters.  A part key absent here has no PartSpec (e.g.
#: ``injector_assembly``, ``engine_assembly``, ``pintle_reference``).
PART_KEY_TO_PART_ID: dict[str, str] = {
    # thrust chamber (wall.stl/.step is the liner and carries the flange stub;
    # regen.step is the full-N channel-wall B-rep, regen.stl the coil proxy)
    "wall": "thrust_chamber.liner",
    "regen": "thrust_chamber.channel_lands",
    "jacket": "thrust_chamber.closeout",
    # injector, coaxial 5-part set (components/injector/coaxial.py)
    "pintle_body": "injector.pintle_post",
    "pintle_tip": "injector.pintle_tip",
    "injector_body": "injector.body",
    "orifice_plate": "injector.orifice_plate",
    "faceplate": "injector.faceplate",
    # injector, pre-coaxial machined/reference sets still present in builds/
    "pintle_post_slotted": "injector.pintle_post",
    "pintle_rod": "injector.pintle_post",
    "injector_face": "injector.faceplate",
    "injector_face_machined": "injector.faceplate",
    "annular_sleeve": "injector.body",
    # June-2026 per-body STLs (pintle_stl/)
    "hollow_pintle_body": "injector.pintle_post",
    "injector_faceplate": "injector.faceplate",
    # pumps and their drives (components/pump/{cad,brep}.py)
    **_pump_line("fuel", "feed.fuel_pump"),
    **_pump_line("oxidizer", "feed.oxidizer_pump"),
    "shared_battery_pack": "electrical.battery",
}


@dataclass(frozen=True)
class SubassemblyDef:
    """A built-in sub-assembly: a key, a label and its PartSpec members."""

    key: str
    label: str
    part_ids: tuple[str, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not _KEY_RE.match(self.key):
            raise ValueError(f"SubassemblyDef.key must be snake_case, got {self.key!r}")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("SubassemblyDef.label must be a non-empty string")
        part_ids = tuple(self.part_ids)
        if not part_ids:
            raise ValueError(f"sub-assembly {self.key!r} has no members")
        unknown = sorted(set(part_ids) - _PART_ID_SET)
        if unknown:
            raise ValueError(f"sub-assembly {self.key!r} names unknown PartSpec ids: {unknown}")
        if len(set(part_ids)) != len(part_ids):
            raise ValueError(f"sub-assembly {self.key!r} lists a PartSpec id twice")
        object.__setattr__(self, "part_ids", part_ids)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> SubassemblyDef:
        data = check_document(cls, doc)
        data["part_ids"] = tuple(data["part_ids"])
        return cls(**data)


def _registry(*defs: SubassemblyDef) -> dict[str, SubassemblyDef]:
    return {d.key: d for d in defs}


#: Built-in sub-assemblies (plan §5).  ``full_engine`` lists all 27 parts on
#: purpose: unmodelled parts resolve to no members and stay visible as gaps.
SUBASSEMBLIES: dict[str, SubassemblyDef] = _registry(
    SubassemblyDef(
        "injector_assembly", "Injector assembly",
        ("injector.body", "injector.faceplate", "injector.pintle_post",
         "injector.pintle_tip", "injector.orifice_plate"),
        "coaxial 5-part pintle set; manifolds have no PartSpec yet",
    ),
    SubassemblyDef(
        "thrust_chamber", "Thrust chamber",
        ("thrust_chamber.liner", "thrust_chamber.channel_lands",
         "thrust_chamber.closeout", "chamber_interface.flange"),
        "wall, regen channel body, jacket and flange",
    ),
    SubassemblyDef(
        "fuel_pump", "Fuel pump", ("feed.fuel_pump",),
        "impeller, inducer, volute, diffuser, casing, shaft",
    ),
    SubassemblyDef(
        "ox_pump", "Oxidizer pump", ("feed.oxidizer_pump",),
        "impeller, inducer, volute, diffuser, casing, shaft",
    ),
    SubassemblyDef(
        "electric_drive", "Electric drive",
        ("electrical.motor", "electrical.inverter", "electrical.battery"),
        "motors, inverters and the shared battery pack",
    ),
    SubassemblyDef("full_engine", "Full engine", PART_IDS, "every expected part"),
)


@dataclass(frozen=True)
class InterferenceCheck:
    """Whether members were checked for overlap, and the worst overlap found."""

    checked: bool = False
    max_overlap_mm3: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.checked, bool):
            raise ValueError("InterferenceCheck.checked must be a bool")
        overlap = check_finite(self.max_overlap_mm3, "InterferenceCheck.max_overlap_mm3")
        if overlap is not None and overlap < 0.0:
            raise ValueError("InterferenceCheck.max_overlap_mm3 must be non-negative")
        if not self.checked and overlap is not None:
            raise ValueError("an unchecked sub-assembly cannot report an overlap")
        object.__setattr__(self, "max_overlap_mm3", overlap)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> InterferenceCheck:
        return cls(**check_document(cls, doc))


#: Representation preference when several ``cad.part`` artifacts share a part
#: key: lower rank wins, then the shallower path, then the path itself.  A
#: STEP is a B-rep; an STL ``cad.part`` is a tessellated solid with no STEP
#: (``wall.stl`` on a run without ``--cad step``).  Envelopes and proxies
#: never compete: the classifier makes them ``mesh``.
MEMBER_FORMAT_PREFERENCE: dict[str, int] = {"step": 0, "stp": 0, "stl": 1}


@dataclass(frozen=True)
class SubassemblyMember:
    """One part of a resolved sub-assembly: which file represents it in this run.

    ``path`` is the artifact path (unique within a run's manifest; an
    ``artifact_id`` is not, since byte-identical files share it), so the
    client loads exactly this file's GLB derivative and transform.
    ``part_key`` is the file-level key and ``part_id`` its ``PartSpec`` id.
    """

    part_id: str
    part_key: str
    path: str

    def __post_init__(self) -> None:
        if self.part_id not in _PART_ID_SET:
            raise ValueError(f"SubassemblyMember.part_id {self.part_id!r} is not a PartSpec id")
        if not isinstance(self.part_key, str) or not _KEY_RE.match(self.part_key):
            raise ValueError(f"SubassemblyMember.part_key must be snake_case, got {self.part_key!r}")
        check_relative_path(self.path, "SubassemblyMember.path")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> SubassemblyMember:
        return cls(**check_document(cls, doc))


@dataclass(frozen=True)
class SubassemblyMembership:
    """A sub-assembly as resolved for one run (stored in ``manifest.subassemblies[]``).

    ``members`` are artifact references (one per distinct ``part_key``),
    in ``PartSpec`` order then path order.  ``missing_part_ids`` lists the
    definition's ``PartSpec`` ids no artifact represents, so the viewer can
    show the gaps explicitly.  ``placement_basis`` is the weakest basis among
    members (``none`` when no member is placed); ``interference`` reports
    the run's overlap audit.
    """

    key: str
    label: str
    members: tuple[SubassemblyMember, ...] = ()
    missing_part_ids: tuple[str, ...] = ()
    placement_basis: str = "none"
    interference: InterferenceCheck = field(default_factory=InterferenceCheck)

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not _KEY_RE.match(self.key):
            raise ValueError(f"SubassemblyMembership.key must be snake_case, got {self.key!r}")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("SubassemblyMembership.label must be a non-empty string")
        members = tuple(self.members)
        if any(not isinstance(m, SubassemblyMember) for m in members):
            raise ValueError("SubassemblyMembership.members must be SubassemblyMember records")
        paths = [m.path for m in members]
        if len(set(paths)) != len(paths):
            raise ValueError("SubassemblyMembership.members lists a path twice")
        object.__setattr__(self, "members", members)
        missing = tuple(self.missing_part_ids)
        unknown = sorted(set(missing) - _PART_ID_SET)
        if unknown:
            raise ValueError(f"SubassemblyMembership.missing_part_ids names unknown PartSpec ids: {unknown}")
        if set(missing) & {m.part_id for m in members}:
            raise ValueError("a PartSpec id cannot be both a member and missing")
        object.__setattr__(self, "missing_part_ids", missing)
        check_choice(self.placement_basis, _PLACEMENT_BASES, "SubassemblyMembership.placement_basis")
        if not isinstance(self.interference, InterferenceCheck):
            raise ValueError("SubassemblyMembership.interference must be an InterferenceCheck")

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> SubassemblyMembership:
        data = check_document(cls, doc)
        data["members"] = tuple(SubassemblyMember.from_dict(m) for m in data.get("members", ()))
        data["missing_part_ids"] = tuple(data.get("missing_part_ids", ()))
        if "interference" in data:
            data["interference"] = InterferenceCheck.from_dict(data["interference"])
        return cls(**data)


def subassemblies_for_part_key(part_key: str | None) -> tuple[str, ...]:
    """Built-in sub-assembly keys containing *part_key* (registry order).

    A part key with no PartSpec (or ``None``) belongs to none.  Pure lookup.
    """

    part_id = PART_KEY_TO_PART_ID.get(part_key or "")
    if part_id is None:
        return ()
    return tuple(key for key, d in SUBASSEMBLIES.items() if part_id in d.part_ids)


#: ``export_engine_assembly`` child name -> the PartSpec ids that child holds
#: (runner 6944-6961 at 391385c).  ``fuel_pump``/``oxidizer_pump`` are the
#: per-line ``cq.Assembly`` STEPs, which carry the motor and inverter too.
ENGINE_ASSEMBLY_CHILD_PART_IDS: dict[str, tuple[str, ...]] = {
    "wall": ("thrust_chamber.liner",),
    "jacket": ("thrust_chamber.closeout",),
    "regen_wall": ("thrust_chamber.channel_lands",),
    "pintle_injector": ("injector.body", "injector.faceplate", "injector.pintle_post",
                        "injector.pintle_tip", "injector.orifice_plate"),
    "fuel_pump": ("feed.fuel_pump", "electrical.motor", "electrical.inverter"),
    "oxidizer_pump": ("feed.oxidizer_pump", "electrical.motor", "electrical.inverter"),
    "shared_battery_pack": ("electrical.battery",),
}

_PLACEMENT_RANK = {"none": 0, "placeholder": 1, "interface_derived": 2}


def _interference_sources(summary: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], Any]]:
    """``(audit, name -> part ids or None)`` for every interference audit in *summary*.

    * ``engine_assembly.assembly_gates.component_interference``: pairs of
      engine-assembly children (``ENGINE_ASSEMBLY_CHILD_PART_IDS``);
    * ``pump_package.assembly_gates.<role>_component_interference``: pairs of
      one pump line's bodies (``impeller`` -> ``fuel_impeller`` -> PartSpec).
    """

    sources: list[tuple[Mapping[str, Any], Any]] = []
    engine = summary.get("engine_assembly")
    gates = engine.get("assembly_gates") if isinstance(engine, Mapping) else None
    audit = gates.get("component_interference") if isinstance(gates, Mapping) else None
    if isinstance(audit, Mapping):
        sources.append((audit, lambda name: ENGINE_ASSEMBLY_CHILD_PART_IDS.get(name)))
    package = summary.get("pump_package")
    gates = package.get("assembly_gates") if isinstance(package, Mapping) else None
    if isinstance(gates, Mapping):
        for role in ("fuel", "oxidizer"):
            audit = gates.get(f"{role}_component_interference")
            if isinstance(audit, Mapping):
                def pump_body(name: Any, role: str = role) -> tuple[str, ...] | None:
                    part_id = PART_KEY_TO_PART_ID.get(f"{role}_{name}")
                    return (part_id,) if part_id else None
                sources.append((audit, pump_body))
    return sources


def interference_from_summary(definition: SubassemblyDef,
                              summary: Mapping[str, Any] | None) -> InterferenceCheck:
    """The run's overlap audit restricted to pairs inside *definition* (pure).

    Sources: the engine-assembly audit and the per-pump audits
    (:func:`_interference_sources`).  A pair counts when both of its bodies
    map to PartSpec ids that all belong to *definition*; for a definition
    that lists every PartSpec (``full_engine``) every evaluated pair counts,
    including bodies this registry does not know.  An audit whose
    ``status`` is ``failed_to_evaluate`` is ignored (its pair list is
    incomplete).  No counted pair -> unchecked: the engine audit never
    compares two bodies of one pump, so ``fuel_pump`` is checked only by
    the pump's own audit.  ``max_overlap_mm3`` is the largest counted
    overlap (mm^3, as the audits report it).
    """

    if not isinstance(summary, Mapping):
        return InterferenceCheck()
    members = set(definition.part_ids)
    everything = members == _PART_ID_SET
    overlaps: list[float] = []
    for audit, part_ids_of in _interference_sources(summary):
        if audit.get("status") == "failed_to_evaluate" or not isinstance(audit.get("pairs"), list):
            continue
        for pair in audit["pairs"]:
            if not isinstance(pair, Mapping):
                continue
            names = pair.get("components")
            overlap = pair.get("overlap_mm3")
            if (not isinstance(names, (list, tuple)) or len(names) != 2
                    or isinstance(overlap, bool) or not isinstance(overlap, (int, float))
                    or not math.isfinite(overlap)):
                continue
            if not everything:
                ids = [part_ids_of(name) for name in names]
                if any(i is None or not set(i) <= members for i in ids):
                    continue
            overlaps.append(max(0.0, float(overlap)))
    if not overlaps:
        return InterferenceCheck()
    return InterferenceCheck(checked=True, max_overlap_mm3=max(overlaps))


def resolve_membership(definition: SubassemblyDef,
                       artifacts: Iterable[Any], *,
                       summary: Mapping[str, Any] | None = None) -> SubassemblyMembership:
    """Resolve *definition* against one run's artifact records (plan §5).

    Inputs: a :class:`SubassemblyDef`, the run's
    :class:`~lrekit.service.manifest.ArtifactRecord` list and, optionally,
    the run's parsed ``summary.json`` (for the interference audits).

    Output: a :class:`SubassemblyMembership`:

    * candidates are ``cad.part`` artifacts (never ``mesh``: envelopes,
      proxies and STL tessellations of a STEP are meshes by classification)
      whose ``PART_KEY_TO_PART_ID`` entry is in ``definition.part_ids``;
    * per ``part_key`` exactly one member, the best candidate by
      :data:`MEMBER_FORMAT_PREFERENCE`, then shallower path, then path --
      across directories (``pintle/pintle_tip.step`` beats
      ``pintle/pintle_parts/pintle_tip.stl``);
    * members in ``PartSpec`` order, then path order; ``missing_part_ids``
      = the definition's ids with no member, in definition order;
    * ``placement_basis`` is the weakest over the members, where a member
      without a ``frame`` counts as ``none``: so ``none`` when no member is
      placed (every M1 record) and also when only some are, because a
      sub-assembly with one unplaced member cannot be composed;
      ``placeholder`` < ``interface_derived`` otherwise;
    * ``interference`` = :func:`interference_from_summary` (``summary`` is
      ``None`` -> unchecked).

    Several part keys may map to one ``PartSpec`` id; each stays a member.
    That is legitimate in one run, but a backfilled build that mixes several
    runs (``13kn_sl_full``: the old machined set next to the coaxial set) would
    overlay design generations, so the backfill resolves only the candidates
    from the run that wrote ``summary.json`` (or, when every candidate is
    left over, only the newest generation; ``backfill._resolve_memberships``).
    A service run has a fresh ``out/`` and cannot mix.  Callers then apply
    :func:`tag_members` so the records' tags match the members.

    Side effects: none.  Errors: none for missing parts (an empty member list
    is a valid answer and is how the viewer shows a gap).
    """

    order = {part_id: index for index, part_id in enumerate(definition.part_ids)}
    best: dict[str, Any] = {}
    for record in artifacts:
        if getattr(record, "role", None) != "cad.part":
            continue
        part_key = getattr(record, "part_key", None)
        if PART_KEY_TO_PART_ID.get(part_key or "") not in order:
            continue
        rank = (MEMBER_FORMAT_PREFERENCE.get(record.format, len(MEMBER_FORMAT_PREFERENCE)),
                record.path.count("/"), record.path)
        current = best.get(part_key)
        if current is None or rank < current[0]:
            best[part_key] = (rank, record)

    chosen = sorted((record for _rank, record in best.values()),
                    key=lambda r: (order[PART_KEY_TO_PART_ID[r.part_key]], r.path))
    members = tuple(SubassemblyMember(PART_KEY_TO_PART_ID[r.part_key], r.part_key, r.path)
                    for r in chosen)
    covered = {m.part_id for m in members}
    if members:
        bases = [r.frame.placement_basis if r.frame is not None else "none" for r in chosen]
        placement = min(bases, key=_PLACEMENT_RANK.__getitem__)
    else:
        placement = "none"
    return SubassemblyMembership(
        key=definition.key,
        label=definition.label,
        members=members,
        missing_part_ids=tuple(p for p in definition.part_ids if p not in covered),
        placement_basis=placement,
        interference=interference_from_summary(definition, summary),
    )


def candidate_artifacts(definition: SubassemblyDef, artifacts: Iterable[Any]) -> tuple[Any, ...]:
    """The records :func:`resolve_membership` would consider for *definition* (pure).

    ``cad.part`` records whose part key maps to one of the definition's
    ``PartSpec`` ids.  Callers that must drop some candidates first (the
    backfill drops stale files) filter this list and resolve the rest.
    """

    wanted = set(definition.part_ids)
    return tuple(r for r in artifacts
                 if getattr(r, "role", None) == "cad.part"
                 and PART_KEY_TO_PART_ID.get(getattr(r, "part_key", None) or "") in wanted)


def tag_members(artifacts: Iterable[Any],
                memberships: Iterable[SubassemblyMembership]) -> tuple[Any, ...]:
    """*artifacts* with ``subassemblies`` set to the keys of the memberships each is a member of.

    ``manifest.classify`` tags every ``cad.part`` from its part key, so two
    files of one part (``pintle/pintle_tip.step`` and
    ``pintle/pintle_parts/pintle_tip.stl``) both carry ``injector_assembly``
    although only one is the member.  After resolution the tags must agree
    with ``subassemblies[].members``, which is what ``api.artifacts(
    subassembly=...)`` filters on.  Keys keep registry order (the order of
    *memberships*); records whose tags are already right are returned as
    they are.  Pure.
    """

    tags: dict[str, list[str]] = {}
    for membership in memberships:
        for member in membership.members:
            keys = tags.setdefault(member.path, [])
            if membership.key not in keys:
                keys.append(membership.key)
    out: list[Any] = []
    for record in artifacts:
        wanted = tuple(tags.get(record.path, ()))
        out.append(record if tuple(record.subassemblies) == wanted
                   else dataclasses.replace(record, subassemblies=wanted))
    return tuple(out)


def resolve_builtin_memberships(artifacts: Iterable[Any], *,
                                summary: Mapping[str, Any] | None = None,
                                ) -> tuple[SubassemblyMembership, ...]:
    """:func:`resolve_membership` for every built-in sub-assembly, registry order.

    What the worker's finalisation and the backfill store in
    ``manifest.subassemblies[]``.  Pure.
    """

    records = tuple(artifacts)
    return tuple(resolve_membership(definition, records, summary=summary)
                 for definition in SUBASSEMBLIES.values())
