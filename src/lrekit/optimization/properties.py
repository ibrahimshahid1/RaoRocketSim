"""
raosim.mdo.properties -- chamber-state property surfaces, v2 (IBR-54).

CEA is never autodiffed.  The chamber state of each propellant pair is
computed OFFLINE by NASA CEA 3.3.4 (``scripts/generate_chamber_tables.py``)
on a (Pc, O/F) grid, packaged as a hash-pinned v2 table
(:mod:`lrekit.thermochemistry.chamber_table`) and evaluated here through the
shared C2 tensor not-a-knot spline
(:class:`lrekit.optimization.spline_table.TensorSpline2D`, ln Pc x O/F).

Thermochemistry baseline: ``thermochemistry_mode = 'frozen_chamber'``.  The
optimizer's gamma is the FROZEN chamber ratio of specific heats
``gamma_fr = cp_fr/cv_fr``, ``R_gas = Ru/MW`` and ``Tc``; c*, Cf, the exit
state, the Mach field and the recovery temperature all follow from that one
calorically perfect frozen gas (the convention of the SP-125 frozen examples
and of its efficiency factors, NASA SP-125 PDF pp. 94-95).  The chamber
transport properties (frozen cp, viscosity, frozen conductivity, frozen Pr)
come from the same CEA solve.  The equilibrium ``gamma_s`` and c* are carried
as diagnostics only.

Domain policy (plan rule 7): queries are clamped to the tabulated box only to
stay finite; :meth:`ChamberSurfaces.domain_margin` is the exact normalized
signed distance (zero on the boundary) for a hard ``>= 0`` model-validity
constraint, and a concrete host query outside the box raises
:class:`~lrekit.optimization.spline_table.PropertyDomainError`.

Selection: ``MissionSpec.cea_table_path`` / ``ModelSelection
.chamber_property_table`` default to ``"catalog"`` (the packaged v2 table for
the mission propellant).  ``"constant"`` explicitly selects flat surfaces from
the mission's labelled constants (``constant_screening(<source>)``).  A path
loads a v2 file.  A v1 table is refused.  Nothing falls back silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from importlib import resources
from io import BytesIO
import json
from pathlib import Path
from typing import Mapping, NamedTuple

import numpy as np

import lrekit.numerics.jax  # noqa: F401  -- enables x64
import jax.numpy as jnp

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
from lrekit.core.json_validation import parse_unique_json
from lrekit.optimization.spline_table import (
    SPLINE_TABLE_VERSION,
    PropertyDomainError,
    TensorSpline2D,
)
from lrekit.thermochemistry import chamber_table as ct

Array = jnp.ndarray

PROPERTY_TABLE_SCHEMA_VERSION = ct.CHAMBER_TABLE_SCHEMA_VERSION
INTERPOLATOR_VERSION = f"{SPLINE_TABLE_VERSION}:not_a_knot:logPc-OF"
OF_CONVENTION = ct.OF_CONVENTION
THERMOCHEMISTRY_MODE = ct.THERMOCHEMISTRY_MODE
GAMMA_DEFINITION = ct.GAMMA_DEFINITION
SAMPLED_BOUNDED = "sampled_bounded"
CONSTANT_UNBOUNDED = "constant_unbounded"

CEA_CATALOG_SENTINEL = "catalog"
CONSTANT_SENTINEL = "constant"
CEA_CATALOG_MANIFEST_SCHEMA_VERSION = 2
CEA_CATALOG_MANIFEST_RESOURCE = "data/cea_tables/catalog_v2.json"
CEA_CATALOG_VALIDATION_GATE = "ibr54_heldout_values_and_cea_fd_gradients"

#: Fields interpolated at runtime (storage order of the v2 table).
CHAMBER_FIELDS = ct.CHAMBER_FIELDS
#: Fields that define the gas the optimizer uses (fingerprinted in the
#: EngineState identity together with the full spline).
GAS_MODEL_FIELDS = ("gamma_fr", "Tc", "MW", "cp_fr", "mu", "k_fr", "Pr_fr")


class CatalogTableUnavailable(ValueError):
    """The packaged catalog has no validated table for this propellant pair
    (unknown, user-registered or blocked pair).  Integrity failures of an
    installed table are plain ``ValueError`` and are never caught as this."""


class GasTransportState(NamedTuple):
    """Chamber-stagnation transport properties (SI) for Bartz and film."""

    cp: Array    # J/(kg K), frozen
    Pr: Array    # 1, frozen
    mu: Array    # Pa s


@dataclass(frozen=True)
class CatalogCEATableResource:
    """One hash-verified v2 table resolved from installed package data."""

    propellant: str
    resource_name: str
    package_path: str
    catalog_version: str
    table_content_sha256: str
    file_sha256: str
    manifest_entry: Mapping[str, object]
    _payload: bytes = field(repr=False, compare=False)


def _canonical_name(value: object) -> str:
    key = "".join(ch for ch in str(value).strip().lower() if ch.isalnum())
    aliases = {
        "o2": "lox", "oxygen": "lox", "liquidoxygen": "lox",
        "rp1": "rp1", "kerosene": "rp1",
        "ch4": "lch4", "methane": "lch4", "liquidmethane": "lch4",
        "h2": "lh2", "hydrogen": "lh2", "liquidhydrogen": "lh2",
        "etoh": "ethanol",
    }
    return aliases.get(key, key)


# --------------------------------------------------------------------------- #
# Surfaces                                                                     #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class ChamberSurfaces:
    """Frozen-chamber gas state over (Pc, O/F) from one v2 table.

    Every property method is pure ``jnp`` (jit/grad/vmap safe).  ``gamma`` is
    the frozen chamber gamma; ``c_star_ideal`` is the calorically perfect c*
    derived from (gamma, R_gas, Tc) at evaluation time, so the c* convention
    stays pinned in exactly one place (plan rule 2).
    """

    table: TensorSpline2D
    provenance: str = "unspecified"
    domain_policy: str = SAMPLED_BOUNDED
    propellant: str = "unspecified"
    oxidizer: str = "unspecified"
    fuel: str = "unspecified"
    thermochemistry_mode: str = THERMOCHEMISTRY_MODE
    gamma_definition: str = GAMMA_DEFINITION
    of_convention: str = OF_CONVENTION
    units_json: str = json.dumps(dict(ct.FIELD_UNITS), sort_keys=True)
    schema_version: int = PROPERTY_TABLE_SCHEMA_VERSION
    interpolator_version: str = INTERPOLATOR_VERSION
    content_sha256: str = ""
    source_path: str = ""
    source_class: str = "unspecified"
    constant_source: str = ""
    transport_is_estimate: bool = False
    transport_source: str = ""
    generator: Mapping[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------ gas model
    def gamma(self, Pc: Array, OF: Array) -> Array:
        """Frozen chamber gamma = cp_fr/cv_fr."""

        return self.table.field("gamma_fr", Pc, OF)

    def Tc(self, Pc: Array, OF: Array) -> Array:
        return self.table.field("Tc", Pc, OF)

    def MW(self, Pc: Array, OF: Array) -> Array:
        """Mixture molecular weight M = 1/n, kg/kmol."""

        return self.table.field("MW", Pc, OF)

    def R_gas(self, Pc: Array, OF: Array) -> Array:
        """Specific gas constant Ru/MW, J/(kg K) (Ru CODATA 2018 exact)."""

        return R_UNIVERSAL_J_KMOL_K / self.MW(Pc, OF)

    def cp(self, Pc: Array, OF: Array) -> Array:
        """Frozen chamber cp, J/(kg K)."""

        return self.table.field("cp_fr", Pc, OF)

    def mu(self, Pc: Array, OF: Array) -> Array:
        """Chamber viscosity, Pa s."""

        return self.table.field("mu", Pc, OF)

    def Pr(self, Pc: Array, OF: Array) -> Array:
        """Frozen chamber Prandtl number."""

        return self.table.field("Pr_fr", Pc, OF)

    def k(self, Pc: Array, OF: Array) -> Array:
        """Frozen chamber thermal conductivity, W/(m K)."""

        return self.table.field("k_fr", Pc, OF)

    def transport(self, Pc: Array, OF: Array) -> GasTransportState:
        return GasTransportState(cp=self.cp(Pc, OF), Pr=self.Pr(Pc, OF),
                                 mu=self.mu(Pc, OF))

    def c_star_ideal(self, Pc: Array, OF: Array) -> Array:
        """Calorically perfect frozen c* from (gamma_fr, Ru/MW, Tc)."""

        g = self.gamma(Pc, OF)
        Tc = self.Tc(Pc, OF)
        R = self.R_gas(Pc, OF)
        gp1 = g + 1.0
        gm1 = g - 1.0
        return jnp.sqrt(g * R * Tc) / (g * jnp.sqrt((2.0 / gp1) ** (gp1 / gm1)))

    # ---------------------------------------------------------- diagnostics
    def gamma_eq(self, Pc: Array, OF: Array) -> Array:
        """Diagnostic: CEA shifting-equilibrium chamber gamma_s."""

        return self.table.field("gamma_s_eq", Pc, OF)

    def c_star_eq(self, Pc: Array, OF: Array) -> Array:
        """Diagnostic: CEA shifting-equilibrium c*, m/s."""

        return self.table.field("cstar_eq", Pc, OF)

    def c_star_frozen_cea(self, Pc: Array, OF: Array) -> Array:
        """Diagnostic: CEA frozen-at-chamber (n_frz=1) c*, m/s."""

        return self.table.field("cstar_fr", Pc, OF)

    # --------------------------------------------------------------- domain
    def domain_violation(self, Pc: Array, OF: Array) -> Array:
        """``(Pc_low, Pc_high, OF_low, OF_high)``, positive outside the box
        (ln-Pc and O/F normalized by their spans)."""

        return self.table.violation(Pc, OF)

    def domain_margin(self, Pc: Array, OF: Array) -> Array:
        """Exact min normalized signed distance to the sampled box.

        Constant surfaces have no claimed physical validity domain (the grid
        exists only because the interpolator needs one) and return an inert
        ``1.0``; the constraint manifest separately marks that row
        not-applicable.
        """

        if self.domain_policy == CONSTANT_UNBOUNDED:
            return jnp.asarray(1.0, dtype=jnp.float64)
        return self.table.margin(Pc, OF)

    @property
    def Pc_bounds(self) -> tuple[float, float]:
        return self.table.x_bounds

    @property
    def OF_bounds(self) -> tuple[float, float]:
        return self.table.y_bounds

    # ------------------------------------------------------------ host twin
    def evaluate_host(self, Pc: float, OF: float, *, context: str = "") -> dict[str, float]:
        """Concrete chamber state (floats) at one point.

        Raises :class:`PropertyDomainError` outside a sampled box.
        """

        check = self.domain_policy != CONSTANT_UNBOUNDED
        label = context or f"{self.propellant} chamber table"
        raw = self.table.evaluate_host(float(Pc), float(OF), check_domain=check,
                                       context=label)
        values = {name: float(raw[k]) for k, name in enumerate(self.table.field_names)}
        g = values["gamma_fr"]
        R = R_UNIVERSAL_J_KMOL_K / values["MW"]
        values["gamma"] = g
        values["R_gas"] = R
        values["c_star_ideal"] = float(ct.cpg_cstar(g, R, values["Tc"]))
        return values

    # ------------------------------------------------------------- coverage
    def has_meaningful_of_dependence(self, *, rtol: float = 1.0e-10) -> bool:
        """Whether at least one gas-model property varies along O/F."""

        for name in ("gamma_fr", "Tc", "MW"):
            values = self.table.node_field(name)
            variation = np.max(np.ptp(values, axis=1))
            reference = max(float(np.max(np.abs(values))), 1.0)
            if variation > rtol * reference:
                return True
        return False

    def validate_for_of_optimization(self) -> None:
        if self.domain_policy != SAMPLED_BOUNDED:
            raise ValueError(
                "O/F optimization requires a bounded sampled chamber-property table"
            )
        if not self.has_meaningful_of_dependence():
            raise ValueError(
                "O/F optimization requires meaningful O/F dependence in at least "
                "one of gamma, Tc, or MW; the supplied table is flat"
            )

    @property
    def label(self) -> str:
        """Short provenance label for snapshots and reports."""

        if self.domain_policy == CONSTANT_UNBOUNDED:
            return f"constant_screening({self.constant_source or 'unspecified'})"
        prefix = ("cea_frozen_chamber_v2" if self.source_class == "generated"
                  else f"{self.source_class}_chamber_table_v2")
        return f"{prefix}:{self.content_sha256[:12]}"


def _build_table(arrays: Mapping[str, np.ndarray], *, name: str) -> TensorSpline2D:
    return TensorSpline2D.build(
        arrays["Pc_grid"], arrays["OF_grid"],
        {f: np.asarray(arrays[f], dtype=float) for f in CHAMBER_FIELDS},
        x_transform=ct.INTERPOLATION["x_transform"],
        y_transform=ct.INTERPOLATION["y_transform"],
        method=ct.INTERPOLATION["method"],
        name=name,
    )


def constant_chamber_surfaces(*, gamma: float, Tc: float, R_gas: float,
                              source: str = "unspecified",
                              cp: float | None = None, Pr: float | None = None,
                              mu: float | None = None,
                              Pc_range=(1.0e6, 8.0e6), OF_range=(1.5, 3.5),
                              ) -> ChamberSurfaces:
    """Flat surfaces from labelled constants (explicit ``'constant'`` mode).

    ``source`` names where the constants come from; it is carried into the
    provenance label ``constant_screening(<source>)``.  Transport properties
    not given explicitly are the labelled estimates of
    :func:`lrekit.thermochemistry.gas_transport.estimate_chamber_transport`
    (cp from the calorically perfect identity, Pr and mu from NASA SP-125
    eqs. 4-15/4-16), so ``transport_is_estimate`` is set.  Not for final
    results.
    """

    from lrekit.thermochemistry.gas_transport import estimate_chamber_transport

    g = float(gamma)
    R = float(R_gas)
    if not (np.isfinite(g) and g > 1.0 and np.isfinite(R) and R > 0.0
            and np.isfinite(Tc) and Tc > 0.0):
        raise ValueError("constant chamber surfaces need gamma > 1, R_gas > 0, Tc > 0")
    MW = R_UNIVERSAL_J_KMOL_K / R
    estimate = estimate_chamber_transport(gamma=g, MW_kg_per_kmol=MW, Tc=float(Tc))
    cp_v = float(cp) if cp is not None else estimate.cp
    Pr_v = float(Pr) if Pr is not None else estimate.Pr
    mu_v = float(mu) if mu is not None else estimate.mu
    is_estimate = cp is None or Pr is None or mu is None
    transport_source = estimate.source if is_estimate else "explicit constants"
    xg = np.geomspace(Pc_range[0], Pc_range[1], 4)
    xg[0], xg[-1] = Pc_range
    yg = np.linspace(OF_range[0], OF_range[1], 4)
    ones = np.ones((xg.size, yg.size))
    cstar = float(ct.cpg_cstar(g, R, float(Tc)))
    arrays = {
        "Pc_grid": xg, "OF_grid": yg,
        "Tc": float(Tc) * ones, "MW": MW * ones, "gamma_fr": g * ones,
        "cp_fr": cp_v * ones, "mu": mu_v * ones, "k_fr": (mu_v * cp_v / Pr_v) * ones,
        "Pr_fr": Pr_v * ones, "gamma_s_eq": g * ones, "cstar_eq": cstar * ones,
        "cstar_fr": cstar * ones,
    }
    metadata = {"kind": "constant_screening", "source": str(source),
                "transport_source": transport_source,
                "interpolation": dict(ct.INTERPOLATION)}
    digest = ct.chamber_table_digest(arrays, ct.canonical_metadata_json(metadata))
    return ChamberSurfaces(
        table=_build_table(arrays, name="constant_chamber"),
        provenance=f"constant_screening({source})",
        domain_policy=CONSTANT_UNBOUNDED,
        thermochemistry_mode="constant",
        content_sha256=digest,
        source_class="constant_screening",
        constant_source=str(source),
        transport_is_estimate=is_estimate,
        transport_source=transport_source,
    )


# --------------------------------------------------------------------------- #
# Catalog (installed, hash-pinned v2 tables)                                   #
# --------------------------------------------------------------------------- #
def _catalog_resource(relative_path: str):
    resource = resources.files("lrekit")
    for part in relative_path.split("/"):
        resource = resource.joinpath(part)
    return resource


def load_cea_catalog_manifest() -> dict[str, object]:
    """Load and minimally validate the installed v2 CEA catalog manifest."""

    manifest_resource = _catalog_resource(CEA_CATALOG_MANIFEST_RESOURCE)
    try:
        payload = parse_unique_json(manifest_resource.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            "could not read installed CEA catalog manifest "
            f"{CEA_CATALOG_MANIFEST_RESOURCE}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("installed CEA catalog manifest must be a JSON object")
    if payload.get("manifest_schema_version") != CEA_CATALOG_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "unsupported CEA catalog manifest_schema_version="
            f"{payload.get('manifest_schema_version')!r}; expected "
            f"{CEA_CATALOG_MANIFEST_SCHEMA_VERSION}"
        )
    if not isinstance(payload.get("catalog_version"), str) or not payload["catalog_version"]:
        raise ValueError("CEA catalog manifest needs a nonempty catalog_version")
    if payload.get("table_format") != ct.CHAMBER_TABLE_SCHEMA:
        raise ValueError(
            f"CEA catalog table_format must be {ct.CHAMBER_TABLE_SCHEMA!r}"
        )
    if not isinstance(payload.get("tables"), list):
        raise ValueError("CEA catalog manifest tables must be a list")
    if not isinstance(payload.get("blocked_pairs"), list):
        raise ValueError("CEA catalog manifest blocked_pairs must be a list")
    return payload


def _canonical_pair_spelling(propellant: str) -> tuple[str, str]:
    """Canonicalize a manifest-controlled OXIDIZER/FUEL spelling."""

    try:
        oxidizer, fuel = str(propellant).strip().split("/", 1)
    except ValueError as exc:
        raise ValueError(
            "catalog chamber-property resolution requires a selected "
            f"OXIDIZER/FUEL propellant, got {propellant!r}"
        ) from exc
    return _canonical_name(oxidizer), _canonical_name(fuel)


def _canonical_catalog_pair(propellant: str) -> tuple[str, str]:
    """Resolve only repository-catalog names/aliases to a certified pair.

    Reactant spelling aliases alone are not certification: a runtime-registered
    propellant must not inherit a packaged table because its name
    canonicalizes to the same oxidizer and fuel tokens.
    """

    from lrekit.optimization.propellants import get_propellant, registered_propellants

    requested = str(propellant).strip()
    requested_key = requested.lower().replace(" ", "")
    if requested_key in registered_propellants():
        raise CatalogTableUnavailable(
            f"catalog chamber-property resolution refuses user-registered "
            f"propellant {requested!r}: certified table identity cannot be "
            "inherited through reactant-name aliases"
        )
    try:
        spec = get_propellant(requested)
    except KeyError as exc:
        raise CatalogTableUnavailable(
            "CEA catalog has no validated chamber-property table for "
            f"{propellant!r}; use a repository catalog name or public alias"
        ) from exc
    if spec.provenance != "catalog":
        raise CatalogTableUnavailable(
            f"catalog chamber-property resolution refuses user-registered "
            f"propellant {spec.name!r}: certified table identity cannot be "
            "inherited through reactant-name aliases"
        )
    return _canonical_pair_spelling(spec.name)


def _catalog_entry_pair(entry: Mapping[str, object], *, label: str) -> tuple[str, str]:
    propellant = entry.get("propellant")
    pair = entry.get("pair")
    if not isinstance(propellant, str) or not isinstance(pair, dict):
        raise ValueError(f"CEA catalog {label} needs string propellant and object pair fields")
    if not isinstance(pair.get("oxidizer"), str) or not isinstance(pair.get("fuel"), str):
        raise ValueError(f"CEA catalog {label} pair needs string oxidizer and fuel fields")
    pair_from_name = _canonical_pair_spelling(propellant)
    pair_from_fields = (_canonical_name(pair["oxidizer"]), _canonical_name(pair["fuel"]))
    if pair_from_name != pair_from_fields:
        raise ValueError(f"CEA catalog {label} propellant and pair fields disagree")
    return pair_from_name


def _catalog_mapping(entry: Mapping[str, object], name: str, *, label: str) -> Mapping[str, object]:
    value = entry.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"CEA catalog {label} field {name!r} must be an object")
    return value


def _catalog_sha256(value: object, *, label: str) -> str:
    text_value = str(value)
    if len(text_value) != 64 or any(char not in "0123456789abcdef" for char in text_value):
        raise ValueError(f"CEA catalog {label} must be a lowercase SHA-256")
    return text_value


def resolve_catalog_cea_table(propellant: str) -> CatalogCEATableResource:
    """Resolve and hash-check the installed v2 table for ``propellant``.

    Fail-closed: only manifest entries whose generator gates passed are
    eligible; the packaged file hash and the logical content hash are both
    recomputed before the resource is returned.
    """

    manifest = load_cea_catalog_manifest()
    requested_pair = _canonical_catalog_pair(propellant)
    selected: Mapping[str, object] | None = None
    seen: set[tuple[str, str]] = set()
    for index, raw_entry in enumerate(manifest["tables"]):
        label = f"tables[{index}]"
        if not isinstance(raw_entry, dict):
            raise ValueError(f"CEA catalog {label} must be an object")
        entry_pair = _catalog_entry_pair(raw_entry, label=label)
        if entry_pair in seen:
            raise ValueError(
                f"CEA catalog contains duplicate table identity {raw_entry['propellant']!r}"
            )
        seen.add(entry_pair)
        if entry_pair == requested_pair:
            selected = raw_entry

    for index, raw_blocked in enumerate(manifest["blocked_pairs"]):
        label = f"blocked_pairs[{index}]"
        if not isinstance(raw_blocked, dict):
            raise ValueError(f"CEA catalog {label} must be an object")
        blocked_name = raw_blocked.get("propellant")
        reason = raw_blocked.get("reason")
        if not isinstance(blocked_name, str) or not isinstance(reason, str):
            raise ValueError(f"CEA catalog {label} needs string propellant and reason")
        blocked_pair = _canonical_pair_spelling(blocked_name)
        if blocked_pair in seen:
            raise ValueError(f"CEA catalog lists {blocked_name!r} as both blocked and available")
        if blocked_pair == requested_pair:
            raise CatalogTableUnavailable(
                f"catalog chamber-property table for {blocked_name} is unavailable: {reason}"
            )
    if selected is None:
        raise CatalogTableUnavailable(
            f"CEA catalog has no validated chamber-property table for {propellant!r}"
        )

    selected_name = str(selected["propellant"])
    label = f"table {selected_name!r}"
    resource_name = selected.get("resource")
    if (not isinstance(resource_name, str) or not resource_name or "/" in resource_name
            or "\\" in resource_name or resource_name in {".", ".."}):
        raise ValueError(f"CEA catalog {label} has an unsafe resource name")

    table_info = _catalog_mapping(selected, "table", label=label)
    if table_info.get("schema") != ct.CHAMBER_TABLE_SCHEMA or table_info.get(
            "schema_version") != ct.CHAMBER_TABLE_SCHEMA_VERSION:
        raise ValueError(f"CEA catalog {label} table schema does not match this evaluator")
    if table_info.get("thermochemistry_mode") != THERMOCHEMISTRY_MODE:
        raise ValueError(f"CEA catalog {label} must select {THERMOCHEMISTRY_MODE!r}")
    if table_info.get("gamma_definition") != GAMMA_DEFINITION:
        raise ValueError(f"CEA catalog {label} must define gamma as {GAMMA_DEFINITION!r}")
    expected_content_sha = _catalog_sha256(table_info.get("content_sha256"),
                                           label=f"{label} content_sha256")
    expected_file_sha = _catalog_sha256(table_info.get("file_sha256"),
                                        label=f"{label} file_sha256")

    validation = _catalog_mapping(selected, "validation", label=label)
    if validation.get("status") != "passed":
        raise ValueError(f"CEA catalog {label} is not eligible: generator gates did not pass")
    if validation.get("gate") != CEA_CATALOG_VALIDATION_GATE:
        raise ValueError(f"CEA catalog {label} has an unsupported validation gate")
    generator = _catalog_mapping(selected, "generator", label=label)
    if generator.get("tool") != "cea" or not isinstance(generator.get("version"), str):
        raise ValueError(f"CEA catalog {label} needs the NASA CEA tool version")

    package_path = f"lrekit/data/cea_tables/{resource_name}"
    table_resource = _catalog_resource(f"data/cea_tables/{resource_name}")
    try:
        payload = table_resource.read_bytes()
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f"installed CEA catalog resource is missing: {package_path}") from exc
    file_sha = hashlib.sha256(payload).hexdigest()
    if file_sha != expected_file_sha:
        raise ValueError(
            f"installed CEA catalog file SHA-256 mismatch for {selected_name}: "
            "the packaged resource does not match the versioned manifest"
        )
    data = ct.read_chamber_table(BytesIO(payload), label=package_path)
    if data.content_sha256 != expected_content_sha:
        raise ValueError(
            f"installed CEA catalog content SHA-256 mismatch for {selected_name}: "
            "the table does not match the versioned manifest identity"
        )
    _check_identity(data.metadata, selected_name, label=package_path)
    meta = data.metadata
    if meta["source_class"] != "generated":
        raise ValueError(f"CEA catalog {label} requires a generated table")
    if (manifest.get("generator") != meta["generator"]["script"]
            or generator.get("version") != meta["tool"]["version"]
            or generator.get("script_sha256") != meta["generator"]["script_sha256"]):
        raise ValueError(f"CEA catalog {label} generator disagrees with table")
    attempt = meta["gates"]["grid_attempts"][-1]
    if (validation.get("holdout_points") != meta["gates"]["holdout"]["count"]
            or validation.get("worst_holdout_relative_error") != attempt["worst_holdout_relative"]
            or validation.get("worst_gradient_ratio") != attempt["worst_gradient_ratio"]):
        raise ValueError(f"CEA catalog {label} validation disagrees with table")
    sidecar_name = Path(resource_name).with_suffix(".json").name
    if selected.get("metadata_resource") != sidecar_name:
        raise ValueError(f"CEA catalog {label} metadata resource disagrees with table")
    sidecar_resource = _catalog_resource(f"data/cea_tables/{sidecar_name}")
    try:
        sidecar = parse_unique_json(sidecar_resource.read_text(encoding="utf-8"))
        sidecar_meta = sidecar.get("metadata") if isinstance(sidecar, dict) else None
        sidecar_matches = (
            isinstance(sidecar_meta, dict)
            and sidecar.get("resource") == resource_name
            and sidecar.get("content_sha256") == data.content_sha256
            and sidecar.get("file_sha256") == file_sha
            and ct.canonical_metadata_json(sidecar_meta) == ct.canonical_metadata_json(meta)
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read CEA catalog {label} metadata sidecar: {exc}") from exc
    if not sidecar_matches:
        raise ValueError(f"CEA catalog {label} metadata sidecar disagrees with table")

    grid = _catalog_mapping(selected, "grid", label=label)
    domain = _catalog_mapping(selected, "domain", label=label)
    pc_domain = _catalog_mapping(domain, "Pc_Pa", label=f"{label} domain")
    of_domain = _catalog_mapping(domain, "OF", label=f"{label} domain")
    pc_grid = np.asarray(data.arrays["Pc_grid"], dtype=float)
    of_grid = np.asarray(data.arrays["OF_grid"], dtype=float)
    if (grid.get("Pc_nodes"), grid.get("OF_nodes")) != (pc_grid.size, of_grid.size):
        raise ValueError(f"CEA catalog {label} grid metadata disagrees with table")
    manifest_domain = (pc_domain.get("min"), pc_domain.get("max"),
                       of_domain.get("min"), of_domain.get("max"))
    try:
        domain_matches = np.array_equal(
            np.asarray(manifest_domain, dtype=float),
            np.asarray((pc_grid[0], pc_grid[-1], of_grid[0], of_grid[-1]), dtype=float),
        )
    except (TypeError, ValueError):
        domain_matches = False
    if not domain_matches:
        raise ValueError(f"CEA catalog {label} domain metadata disagrees with table")

    return CatalogCEATableResource(
        propellant=selected_name,
        resource_name=resource_name,
        package_path=package_path,
        catalog_version=str(manifest["catalog_version"]),
        table_content_sha256=data.content_sha256,
        file_sha256=file_sha,
        manifest_entry=dict(selected),
        _payload=payload,
    )


def _check_identity(metadata: Mapping[str, object], expected_propellant: str | None,
                    *, label: str) -> None:
    if expected_propellant is None:
        return
    try:
        expected_oxidizer, expected_fuel = str(expected_propellant).split("/", 1)
    except ValueError as exc:
        raise ValueError(
            f"expected propellant identity must be OXIDIZER/FUEL, got {expected_propellant!r}"
        ) from exc
    actual = (_canonical_name(metadata.get("oxidizer")), _canonical_name(metadata.get("fuel")))
    expected = (_canonical_name(expected_oxidizer), _canonical_name(expected_fuel))
    if actual != expected:
        raise ValueError(
            f"property table propellant identity mismatch: {label} stores "
            f"{metadata.get('oxidizer')}/{metadata.get('fuel')}, mission requires "
            f"{expected_propellant}"
        )


def surfaces_from_table_data(data: ct.ChamberTableData, *, provenance: str,
                             packaged: bool = False) -> ChamberSurfaces:
    metadata = data.metadata
    source_class = str(metadata["source_class"])
    return ChamberSurfaces(
        table=_build_table(data.arrays, name=str(metadata.get("propellant", "chamber"))),
        provenance=provenance,
        domain_policy=SAMPLED_BOUNDED,
        propellant=str(metadata.get("propellant", "unspecified")),
        oxidizer=str(metadata.get("oxidizer", "unspecified")),
        fuel=str(metadata.get("fuel", "unspecified")),
        thermochemistry_mode=str(metadata["thermochemistry_mode"]),
        gamma_definition=str(metadata["gamma_definition"]),
        of_convention=str(metadata["of_convention"]),
        units_json=json.dumps(metadata["units"], sort_keys=True),
        schema_version=int(metadata["schema_version"]),
        interpolator_version=INTERPOLATOR_VERSION,
        content_sha256=data.content_sha256,
        source_path=data.source_label,
        source_class=source_class,
        transport_is_estimate=False,
        transport_source=(
            f"NASA CEA frozen transport ({'packaged' if packaged else 'external'} v2 table)"
            if source_class == "generated"
            else f"{source_class} table"
        ),
        generator=dict(metadata.get("generator", {}) or {}),
    )


def load_chamber_surfaces(
    path: str | Path,
    *,
    expected_propellant: str | None = None,
    require_of_dependence: bool = False,
) -> ChamberSurfaces:
    """Load and validate a v2 chamber table before granting model coverage.

    ``"catalog"`` resolves the hash-pinned installed table for
    ``expected_propellant``; any other value is a filesystem path to a v2
    table.  v1 tables are refused. The ``"constant"`` sentinel requires a
    selected propellant and uses its labelled screening constants.
    """

    text = str(path)
    if text == CONSTANT_SENTINEL:
        # Labelled constants of the catalog propellant record (validation
        # callers that hold no MissionSpec); a mission-level constant set is
        # resolved by surfaces_for_mission().
        if expected_propellant is None:
            raise ValueError(
                "chamber_property_table='constant' requires a selected propellant"
            )
        from lrekit.optimization.propellants import get_propellant

        spec = get_propellant(expected_propellant)
        surfaces = constant_chamber_surfaces(gamma=spec.gamma, Tc=spec.Tc,
                                             R_gas=spec.R_gas,
                                             source=spec.chamber_constants_source)
        if require_of_dependence:
            surfaces.validate_for_of_optimization()
        return surfaces
    if not text:
        raise ValueError(
            "chamber property table path is empty; select 'catalog', 'constant' "
            "or a v2 table path explicitly"
        )
    catalog_resource: CatalogCEATableResource | None = None
    if text == CEA_CATALOG_SENTINEL:
        if expected_propellant is None:
            raise ValueError(
                "chamber_property_table='catalog' requires a selected mission "
                "propellant; no catalog table is assumed implicitly"
            )
        catalog_resource = resolve_catalog_cea_table(expected_propellant)
        data = ct.read_chamber_table(BytesIO(catalog_resource._payload),
                                     label=catalog_resource.package_path)
        if data.content_sha256 != catalog_resource.table_content_sha256:
            raise ValueError("installed CEA catalog table changed between resolution and load")
        identity = catalog_resource.propellant
    else:
        table_path = Path(text).expanduser()
        if not table_path.is_file():
            raise ValueError(f"chamber property table does not exist: {table_path}")
        data = ct.read_chamber_table(table_path, label=str(table_path))
        identity = expected_propellant
    _check_identity(data.metadata, identity, label=data.source_label)
    surfaces = surfaces_from_table_data(data, provenance="", packaged=catalog_resource is not None)
    if catalog_resource is None and surfaces.source_class == "generated":
        # An external file carries its own hash. Replay its holdouts before
        # reporting its validation summary, even if it was rehashed.
        values = data.arrays
        got = surfaces.table.evaluate_host(values["holdout_Pc"], values["holdout_OF"])
        reference = values["holdout_values"]
        errors = np.max(np.abs(got - reference) / reference, axis=0)
        holdout = data.metadata["gates"]["holdout"]["per_field"]
        recorded = [holdout[name]["max_relative_error"] for name in CHAMBER_FIELDS]
        if not np.allclose(errors, recorded, atol=1e-12, rtol=0):
            raise ct.ChamberTableError(
                f"{data.source_label}: holdout errors disagree with the generated table"
            )
    surfaces = _with_provenance(surfaces, surfaces.label)
    if require_of_dependence:
        surfaces.validate_for_of_optimization()
    return surfaces


def _catalog_surfaces_cached(propellant: str) -> ChamberSurfaces:
    # Registrations can change after a cache fill. Recheck the requested
    # spelling before allowing access to the immutable packaged resource.
    _canonical_catalog_pair(propellant)
    return _cached_installed_surfaces(propellant)


@lru_cache(maxsize=32)
def _cached_installed_surfaces(propellant: str) -> ChamberSurfaces:
    # Installed package data is immutable and hash-verified on first load, so
    # one ChamberSurfaces instance per catalog pair is shared (this also lets
    # jitted closures over the same mission reuse their compilation).
    return load_chamber_surfaces(CEA_CATALOG_SENTINEL, expected_propellant=propellant)


def surfaces_for_mission(mission) -> ChamberSurfaces:
    """Resolve the chamber surfaces a :class:`MissionSpec` selects.

    * ``"catalog"`` -> packaged v2 table for ``mission.propellant_name``;
    * ``"constant"`` -> flat surfaces from ``mission.gamma/Tc/R_gas``,
      labelled ``constant_screening(mission.chamber_constants_source)``;
    * otherwise a v2 table path.

    O/F dependence is required when the mission leaves O/F free.
    """

    path = str(mission.cea_table_path)
    if path == CONSTANT_SENTINEL:
        return constant_chamber_surfaces(
            gamma=mission.gamma, Tc=mission.Tc, R_gas=mission.R_gas,
            source=str(getattr(mission, "chamber_constants_source", "unspecified")),
        )
    require = not bool(getattr(mission, "of_is_pinned", True))
    if path == CEA_CATALOG_SENTINEL:
        surfaces = _catalog_surfaces_cached(str(mission.propellant_name))
        if require:
            surfaces.validate_for_of_optimization()
        return surfaces
    return load_chamber_surfaces(path, expected_propellant=mission.propellant_name,
                                 require_of_dependence=require)


def _with_provenance(surfaces: ChamberSurfaces, provenance: str) -> ChamberSurfaces:
    from dataclasses import replace

    return replace(surfaces, provenance=provenance)


def check_host_query(surfaces: ChamberSurfaces, Pc: float, OF: float, *,
                     context: str = "") -> None:
    """Raise :class:`PropertyDomainError` for a concrete query outside a
    sampled table (no-op for constant surfaces)."""

    if surfaces.domain_policy == CONSTANT_UNBOUNDED:
        return
    surfaces.table.check_domain_host(float(Pc), float(OF),
                                     context=context or f"{surfaces.propellant} chamber table")


__all__ = [
    "CEA_CATALOG_MANIFEST_RESOURCE", "CEA_CATALOG_MANIFEST_SCHEMA_VERSION",
    "CEA_CATALOG_SENTINEL", "CEA_CATALOG_VALIDATION_GATE", "CHAMBER_FIELDS",
    "CONSTANT_SENTINEL", "CONSTANT_UNBOUNDED", "CatalogCEATableResource",
    "CatalogTableUnavailable",
    "ChamberSurfaces", "GAMMA_DEFINITION", "GAS_MODEL_FIELDS", "GasTransportState",
    "INTERPOLATOR_VERSION", "OF_CONVENTION", "PROPERTY_TABLE_SCHEMA_VERSION",
    "PropertyDomainError", "SAMPLED_BOUNDED", "THERMOCHEMISTRY_MODE",
    "check_host_query", "constant_chamber_surfaces", "load_cea_catalog_manifest",
    "load_chamber_surfaces", "resolve_catalog_cea_table", "surfaces_for_mission",
    "surfaces_from_table_data",
]
