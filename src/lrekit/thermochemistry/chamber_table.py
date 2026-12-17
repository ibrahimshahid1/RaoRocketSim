"""
lrekit.thermochemistry.chamber_table -- the v2 chamber-state table format.

Pure NumPy (no JAX, no CEA) so the offline generator
(``scripts/generate_chamber_tables.py``, run in a tools environment with NASA
CEA) and the runtime loaders of both pipelines share one reader, one writer
and one content hash.

What a v2 table is
------------------
A 2-D table over (chamber pressure Pc [Pa], O/F mass ratio) of the chamber
(infinite-area combustor, station 0) state computed by NASA CEA 3.3.4 for one
propellant pair.  Each node comes from two strict CEA solves:

* (a) shifting-equilibrium rocket solve with ``transport=True`` -> chamber
  ``Tc``, molecular weight ``MW`` (= 1/n), frozen ``cp_fr``/``cv_fr``,
  viscosity ``mu``, frozen conductivity ``k_fr``, frozen Prandtl ``Pr_fr``,
  equilibrium isentropic exponent ``gamma_s_eq`` and equilibrium ``cstar_eq``;
* (b) composition frozen at the chamber (``n_frz=1``) with
  ``transport=False`` -> frozen ``cstar_fr`` and the validation-only
  ``Isp_vac_fr``/``Pe_over_Pc_fr`` at reference area ratios ``eps_ref``.

``gamma_fr = cp_fr / cv_fr`` (frozen chamber ratio of specific heats).  The
optimizer's single thermochemistry baseline is *frozen at the chamber,
calorically perfect*: ``gamma_fr``, ``R = Ru/MW`` and ``Tc`` drive the CPG
c*, Cf, exit state, Mach field and recovery temperature (NASA SP-125 p. 94
convention; the SP-125 eta_c* 0.975 / eta_CF 0.98 factors are quoted against
frozen composition, SP-125 PDF pp. 94-95).

Model-form residual of the CPG nozzle (a documented choice, not a table error)
----------------------------------------------------------------------------
The CPG nozzle holds the chamber ``gamma_fr`` constant through the expansion;
CEA's frozen (``n_frz=1``) expansion integrates the temperature-dependent
frozen cp.  The two therefore differ even where the table reproduces CEA
exactly.  CPG is the larger of the two in every case below (relative
difference ``CPG/CEA - 1``), so CPG Isp is slightly optimistic and CPG exit
pressure is optimistic for the separation margin.  Measured over the
LOX/RP-1 v2 table (Pc 1-8 MPa, O/F 1.6-3.4):

* c*: +0.040 to +0.083 % (also a generator gate, 2e-3);
* eps 5: Isp_vac +0.26 to +0.54 %, Pe/Pc +2.5 to +5.9 %;
* the residual grows with area ratio: eps 3 Isp_vac +0.16 to +0.33 %,
  Pe/Pc +1.5 to +3.5 %; eps 8 +0.37 to +0.77 % and +3.7 to +8.8 %;
  eps 20 +0.64 to +1.29 % and +6.9 to +16.3 %; eps 40 +0.88 to +1.74 % and
  +10.3 to +24.0 %.

Source class: generated (NASA CEA 3.3.4).  The node-wise values are the
generator's own ``metadata["cpg_model_form_error"]`` block in each
``<pair>_chamber_v2.json``, recomputed from the packaged validation arrays
(``Isp_vac_fr``, ``Pe_over_Pc_fr`` at ``eps_ref``) with
:func:`cpg_cstar` / :func:`cpg_vacuum_performance` and reproduced exactly
(IBR-54 round 4, ``builds/ibr54/gas/r4/cpg_residual.py``).  An independent
check at 150 fresh off-grid points against live CEA 3.3.4 (IBR-54 round 3
architect batch, ``builds/ibr54/arch/r3/batch_r3.log``, ``table_vs_cea``)
gave eps 5 Isp_vac +0.266 to +0.530 % and Pe/Pc +2.61 to +5.77 %.  The other
catalog pairs are of the same size (eps 5 Isp_vac: LOX/LCH4 +0.28 to +0.52 %,
LOX/LH2 +0.34 to +0.68 %, N2O4/MMH +0.32 to +0.53 %).  No code path corrects
for it: removing it needs a variable-cp (thermally perfect) nozzle.  SP-125's
worked examples apply its eta_c*/eta_CF factors to c* and Cf computed from a
single frozen gamma (LO2/RP-1 gamma 1.222, PDF p94; for the LO2/LH2 example
at gamma 1.213, eps 40: "Cf can also be calculated using equations (1-33a)
and (1-20)", PDF p95), i.e. the same CPG basis.

The v1 tables (RocketCEA ``get_Chamber_MolWt_gamma``, i.e. the EQUILIBRIUM
chamber gamma_s stored under a "frozen" label) are refused by
:func:`read_chamber_table`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Mapping
from zipfile import BadZipFile

import numpy as np

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
from lrekit.core.json_validation import parse_unique_json

CHAMBER_TABLE_SCHEMA = "raosim.chamber-property-table.v2"
CHAMBER_TABLE_SCHEMA_VERSION = 2
LEGACY_V1_SCHEMA = "raosim.chamber-property-table.v1"
REGENERATE_HINT = (
    "regenerate it with scripts/generate_chamber_tables.py (NASA CEA 3.3.4, "
    "frozen-at-chamber baseline) or select the packaged table with 'catalog'"
)

#: Interpolated chamber fields, in storage order.
CHAMBER_FIELDS: tuple[str, ...] = (
    "Tc", "MW", "gamma_fr", "cp_fr", "mu", "k_fr", "Pr_fr",
    "gamma_s_eq", "cstar_eq", "cstar_fr",
)
FIELD_UNITS: Mapping[str, str] = {
    "Pc_grid": "Pa",
    "OF_grid": "kg_oxidizer/kg_fuel",
    "Tc": "K",
    "MW": "kg/kmol",
    "gamma_fr": "1",
    "cp_fr": "J/(kg*K)",
    "mu": "Pa*s",
    "k_fr": "W/(m*K)",
    "Pr_fr": "1",
    "gamma_s_eq": "1",
    "cstar_eq": "m/s",
    "cstar_fr": "m/s",
    "eps_ref": "1",
    "Isp_vac_fr": "s",
    "Isp_vac_eq": "s",
    "Pe_over_Pc_fr": "1",
    "holdout_Pc": "Pa",
    "holdout_OF": "kg_oxidizer/kg_fuel",
    "holdout_values": "per CHAMBER_FIELDS",
}
#: Validation-only arrays (never interpolated at runtime).
VALIDATION_ARRAYS: tuple[str, ...] = (
    "eps_ref", "Isp_vac_fr", "Isp_vac_eq", "Pe_over_Pc_fr",
    "holdout_Pc", "holdout_OF", "holdout_values",
)
GAMMA_DEFINITION = "frozen_chamber_cp_over_cv"
THERMOCHEMISTRY_MODE = "frozen_chamber"
THERMO_BASELINE = "frozen_at_chamber (CEA n_frz=1)"
OF_CONVENTION = "oxidizer_to_fuel_mass_ratio"
INTERPOLATION = {
    "class": "TensorSpline2D",
    "method": "not_a_knot",
    "x_axis": "Pc_grid",
    "x_transform": "log",
    "y_axis": "OF_grid",
    "y_transform": "identity",
    "field_transforms": "identity",
}
_POSITIVE_FIELDS = ("Tc", "MW", "cp_fr", "mu", "k_fr", "Pr_fr", "cstar_eq", "cstar_fr")


class ChamberTableError(ValueError):
    """A chamber-property table failed its format or content contract."""


class LegacyChamberTableError(ChamberTableError):
    """A retired v1 table (equilibrium gamma under a 'frozen' label)."""


@dataclass(frozen=True)
class ChamberTableData:
    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, object]
    content_sha256: str
    source_label: str


def canonical_metadata_json(metadata: Mapping[str, object]) -> str:
    return json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def chamber_table_digest(arrays: Mapping[str, np.ndarray], metadata_json: str) -> str:
    """Logical content identity: schema tag, metadata and every array."""

    digest = hashlib.sha256()
    digest.update(CHAMBER_TABLE_SCHEMA.encode("ascii") + b"\0")
    digest.update(metadata_json.encode("utf-8") + b"\0")
    for name in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[name], dtype="<f8"))
        digest.update(name.encode("ascii") + b"\0")
        digest.update(json.dumps(list(array.shape)).encode("ascii") + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def write_chamber_table(path: str | Path, arrays: Mapping[str, np.ndarray],
                        metadata: Mapping[str, object]) -> tuple[str, str]:
    """Write a v2 table; return ``(content_sha256, file_sha256)``."""

    clean = {name: np.asarray(value, dtype=np.float64) for name, value in arrays.items()}
    meta_json = canonical_metadata_json(metadata)
    _validate_table(clean, metadata, label=str(path))
    identity = chamber_table_digest(clean, meta_json)
    buffer = BytesIO()
    np.savez(buffer, **clean, metadata_json=np.asarray(meta_json),
             content_sha256=np.asarray(identity))
    payload = buffer.getvalue()
    Path(path).write_bytes(payload)
    return identity, hashlib.sha256(payload).hexdigest()


def _validate_table(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, object],
                    *, label: str) -> None:
    if not isinstance(metadata, Mapping):
        raise ChamberTableError(f"{label}: metadata_json must be an object")
    for key, expected in (
        ("schema", CHAMBER_TABLE_SCHEMA), ("schema_version", CHAMBER_TABLE_SCHEMA_VERSION),
        ("gamma_definition", GAMMA_DEFINITION),
        ("thermochemistry_mode", THERMOCHEMISTRY_MODE),
        ("of_convention", OF_CONVENTION), ("baseline", THERMO_BASELINE),
        ("fields", list(CHAMBER_FIELDS)), ("units", FIELD_UNITS),
        ("interpolation", INTERPOLATION),
    ):
        if metadata.get(key) != expected:
            raise ChamberTableError(f"{label}: metadata {key} does not match the v2 contract")
    source = metadata.get("source_class")
    if source not in ("generated", "synthetic"):
        raise ChamberTableError(f"{label}: unknown or missing source_class")
    pair = [metadata.get(key) for key in ("oxidizer", "fuel")]
    if (not all(isinstance(s, str) and s.strip() and "/" not in s for s in pair)
            or not isinstance(metadata.get("propellant"), str)
            or [s.strip() for s in metadata["propellant"].split("/")] != pair):
        raise ChamberTableError(f"{label}: propellant and reactant identity disagree")
    required = ("Pc_grid", "OF_grid") + CHAMBER_FIELDS
    if source == "generated":
        required += VALIDATION_ARRAYS
    missing = [name for name in required if name not in arrays]
    if missing:
        raise ChamberTableError(f"{label}: missing arrays {missing}")
    pc = np.asarray(arrays["Pc_grid"], dtype=float)
    of = np.asarray(arrays["OF_grid"], dtype=float)
    for axis_name, axis in (("Pc_grid", pc), ("OF_grid", of)):
        if axis.ndim != 1 or axis.size < 4:
            raise ChamberTableError(f"{label}: {axis_name} needs >= 4 nodes (C2 spline)")
        if not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0.0):
            raise ChamberTableError(f"{label}: {axis_name} must be finite and increasing")
    if pc[0] <= 0.0:
        raise ChamberTableError(f"{label}: Pc_grid must be positive (log axis)")
    if of[0] <= 0.0:
        raise ChamberTableError(f"{label}: OF_grid must be positive")
    shape = (pc.size, of.size)
    for name in CHAMBER_FIELDS:
        values = np.asarray(arrays[name], dtype=float)
        if values.shape != shape:
            raise ChamberTableError(f"{label}: {name} shape {values.shape} != {shape}")
        if not np.all(np.isfinite(values)):
            raise ChamberTableError(f"{label}: {name} has non-finite values")
    for name in _POSITIVE_FIELDS:
        if np.any(np.asarray(arrays[name]) <= 0.0):
            raise ChamberTableError(f"{label}: {name} must be positive")
    for name in ("gamma_fr", "gamma_s_eq"):
        if np.any(np.asarray(arrays[name]) <= 1.0):
            raise ChamberTableError(f"{label}: {name} must exceed 1")
    if source == "generated":
        _validate_generated(arrays, metadata, label=label)


def _validate_generated(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, object],
                        *, label: str) -> None:
    """Check the evidence embedded in a generated table, including explicit paths."""
    pc, of, eps = (arrays[k] for k in ("Pc_grid", "OF_grid", "eps_ref"))
    hp, ho = arrays["holdout_Pc"], arrays["holdout_OF"]
    if eps.ndim != 1 or not eps.size or not np.all(np.diff(eps) > 0):
        raise ChamberTableError(f"{label}: invalid eps_ref axis")
    if (hp.ndim != 1 or hp.size < 400 or ho.shape != hp.shape
            or np.any((hp <= pc[0]) | (hp >= pc[-1]) | (ho <= of[0]) | (ho >= of[-1]))):
        raise ChamberTableError(f"{label}: invalid holdout coordinates")
    for name in VALIDATION_ARRAYS:
        values = arrays[name]
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ChamberTableError(f"{label}: invalid validation values in {name}")
    for name in ("Isp_vac_fr", "Isp_vac_eq", "Pe_over_Pc_fr"):
        if arrays[name].shape != (pc.size, of.size, eps.size):
            raise ChamberTableError(f"{label}: invalid {name} shape")
    if arrays["holdout_values"].shape != (hp.size, len(CHAMBER_FIELDS)):
        raise ChamberTableError(f"{label}: invalid holdout_values shape")
    try:
        tool, generator = metadata["tool"], metadata["generator"]
        gates = metadata["gates"]
        attempt = gates["grid_attempts"][-1]
        grid, domain = metadata["grid"], metadata["domain"]
        if (tool["python_package"] != "cea" or tool["version"] != "3.3.4"
                or generator["script"] != "scripts/generate_chamber_tables.py"
                or len(generator["script_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in generator["script_sha256"])):
            raise ChamberTableError(f"{label}: invalid CEA generator provenance")
        if (domain["Pc_Pa"] != [pc[0], pc[-1]] or domain["OF"] != [of[0], of[-1]]
                or (grid["Pc_nodes"], grid["OF_nodes"]) != (pc.size, of.size)
                or attempt["grid"] != [pc.size, of.size]):
            raise ChamberTableError(f"{label}: embedded domain or grid disagrees with arrays")
        if (attempt["passed"] is not True or gates["holdout"]["count"] != hp.size
                or not 60 <= gates["gradients"]["count"] <= hp.size
                or (metadata["propellant"] == "LOX/RP-1"
                    and gates["sp125_crosscheck"]["passed"] is not True)):
            raise ChamberTableError(f"{label}: missing or failed generator checks")
        for group, summary, metric, threshold, limit in (
            ("holdout", "worst_holdout_relative", "max_relative_error",
             "holdout_max_relative_error", 1.0e-4),
            ("gradients", "worst_gradient_ratio", "max_error_over_mean_abs_gradient",
             "gradient_max_error_over_mean_abs_gradient", 0.03),
        ):
            fields = gates[group]["per_field"]
            records = ([fields[f] for f in CHAMBER_FIELDS] if group == "holdout" else
                       [fields[f][axis] for f in CHAMBER_FIELDS for axis in ("d_dlnPc", "d_dOF")])
            errors = [record[metric] for record in records]
            if (gates["thresholds"][threshold] != limit
                    or not all(type(e) in (float, int) and 0 <= e <= limit for e in errors)
                    or max(errors) != attempt[summary]):
                raise ChamberTableError(f"{label}: inconsistent {group} validation evidence")
    except (KeyError, IndexError, TypeError) as exc:
        raise ChamberTableError(f"{label}: incomplete generator metadata: {exc}") from exc


def read_chamber_table(source: object, *, label: str) -> ChamberTableData:
    """Read and verify a v2 table from a path or file-like object.

    Refuses v1 tables with :class:`LegacyChamberTableError`.
    """

    try:
        with np.load(source, allow_pickle=False) as dat:
            files = set(dat.files)
            if len(files) != len(dat.files):
                raise ChamberTableError(f"{label}: duplicate archive members")
            if "metadata_json" not in files:
                if {"gamma", "Tc", "R_gas", "schema_version"} <= files:
                    raise LegacyChamberTableError(
                        f"{label} is a retired v1 chamber table "
                        f"({LEGACY_V1_SCHEMA}): it stores RocketCEA's EQUILIBRIUM "
                        "chamber gamma_s under a 'frozen' label and the RocketCEA "
                        "RP-1 card; v1 tables are no longer accepted -- "
                        + REGENERATE_HINT
                    )
                raise ChamberTableError(f"{label}: not a v2 chamber table (no metadata_json)")
            meta_json = str(np.asarray(dat["metadata_json"]).item())
            claimed = str(np.asarray(dat["content_sha256"]).item())
            arrays = {}
            for name in files - {"metadata_json", "content_sha256"}:
                values = dat[name]
                if (not name.isascii() or not isinstance(values, np.ndarray)
                        or values.dtype.kind not in "fiu"):
                    raise ChamberTableError(f"{label}: unsupported array {name!r}")
                arrays[name] = np.asarray(values, dtype=np.float64)
    except ChamberTableError:
        raise
    except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError) as exc:
        raise ChamberTableError(f"could not read chamber table {label}: {exc}") from exc
    try:
        metadata = parse_unique_json(meta_json)
        _validate_table(arrays, metadata, label=label)
        canonical = canonical_metadata_json(metadata)
    except ChamberTableError:
        raise
    except ValueError as exc:
        raise ChamberTableError(f"{label}: metadata_json is not valid JSON: {exc}") from exc
    actual = chamber_table_digest(arrays, canonical)
    if actual != claimed:
        raise ChamberTableError(
            f"{label}: content SHA-256 mismatch; arrays or metadata changed after writing"
        )
    return ChamberTableData(arrays=arrays, metadata=metadata,
                            content_sha256=actual, source_label=label)


# --------------------------------------------------------------------------- #
# Calorically-perfect frozen relations (NumPy; used by generator gates and    #
# host-side reporting): ideal c*, isentropic area-Mach relation, ideal Cf.   #
# --------------------------------------------------------------------------- #
def gas_constant(MW_kg_per_kmol):
    """Specific gas constant R = Ru/MW, J/(kg K)."""

    return R_UNIVERSAL_J_KMOL_K / np.asarray(MW_kg_per_kmol, dtype=float)


def cpg_cstar(gamma, R, Tc):
    """Ideal c* of a calorically perfect gas, m/s."""

    g = np.asarray(gamma, dtype=float)
    return np.sqrt(g * R * Tc) / (g * np.sqrt((2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0))))


def cpg_supersonic_mach(eps: float, gamma: float) -> float:
    """Supersonic root of the isentropic area-Mach relation (bisection)."""

    g = float(gamma)

    def area(M):
        return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** (
            (g + 1.0) / (2.0 * (g - 1.0)))

    lo, hi = 1.0, 2.0
    while area(hi) < eps:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if area(mid) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cpg_vacuum_performance(gamma: float, eps: float) -> tuple[float, float]:
    """``(Cf_vac, Pe/Pc)`` for a calorically perfect, shock-free 1-D nozzle."""

    g = float(gamma)
    Me = cpg_supersonic_mach(float(eps), g)
    pr = (1.0 + 0.5 * (g - 1.0) * Me * Me) ** (-g / (g - 1.0))
    big_gamma = math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    # Momentum term Gamma*sqrt(2g/(g-1)*(1 - pr^((g-1)/g))) with
    # Gamma = sqrt(g)*(2/(g+1))^((g+1)/(2(g-1))): the ideal (isentropic,
    # calorically perfect) thrust coefficient, derived, no fitted constants.
    cf_mom = big_gamma * math.sqrt(2.0 * g / (g - 1.0) * (1.0 - pr ** ((g - 1.0) / g)))
    return cf_mom + eps * pr, pr


def synthetic_table_metadata(*, propellant: str, note: str) -> dict[str, object]:
    """Metadata for a SYNTHETIC v2 table (tests, demonstrations).

    ``source_class='synthetic'`` makes every downstream label read
    ``synthetic_chamber_table_v2:<sha12>`` instead of the CEA label, so a
    synthetic table can never pass as generated thermochemistry.
    """

    oxidizer, fuel = (part.strip() for part in str(propellant).split("/", 1))
    return {
        "schema": CHAMBER_TABLE_SCHEMA,
        "schema_version": CHAMBER_TABLE_SCHEMA_VERSION,
        "propellant": str(propellant),
        "oxidizer": oxidizer,
        "fuel": fuel,
        "of_convention": OF_CONVENTION,
        "units": dict(FIELD_UNITS),
        "fields": list(CHAMBER_FIELDS),
        "interpolation": dict(INTERPOLATION),
        "gamma_definition": GAMMA_DEFINITION,
        "thermochemistry_mode": THERMOCHEMISTRY_MODE,
        "baseline": THERMO_BASELINE,
        "source_class": "synthetic",
        "note": str(note),
    }


def write_synthetic_chamber_table(path: str | Path, *, propellant: str, Pc_grid, OF_grid,
                                  gamma_fr, Tc, MW, mu, Pr_fr,
                                  note: str = "synthetic test fixture") -> tuple[str, str]:
    """Write a self-consistent SYNTHETIC v2 table from caller-supplied fields.

    The remaining fields follow by definition: ``cp_fr = gamma R/(gamma-1)``
    with ``R = Ru/MW``, ``k_fr = mu cp/Pr``, ``gamma_s_eq = gamma_fr`` and both
    c* fields the calorically perfect value.  The caller supplies every
    physical input; nothing is defaulted.
    """

    pc = np.asarray(Pc_grid, dtype=float)
    of = np.asarray(OF_grid, dtype=float)
    shape = (pc.size, of.size)

    def full(value):
        return np.broadcast_to(np.asarray(value, dtype=float), shape).copy()

    g = full(gamma_fr)
    T = full(Tc)
    M = full(MW)
    m = full(mu)
    pr = full(Pr_fr)
    R = gas_constant(M)
    cp = g * R / (g - 1.0)
    cstar = cpg_cstar(g, R, T)
    arrays = {
        "Pc_grid": pc, "OF_grid": of, "Tc": T, "MW": M, "gamma_fr": g,
        "cp_fr": cp, "mu": m, "k_fr": m * cp / pr, "Pr_fr": pr,
        "gamma_s_eq": g.copy(), "cstar_eq": cstar, "cstar_fr": cstar.copy(),
    }
    return write_chamber_table(path, arrays,
                               synthetic_table_metadata(propellant=propellant, note=note))


__all__ = [
    "CHAMBER_FIELDS", "CHAMBER_TABLE_SCHEMA", "CHAMBER_TABLE_SCHEMA_VERSION",
    "ChamberTableData", "ChamberTableError", "FIELD_UNITS", "GAMMA_DEFINITION",
    "INTERPOLATION", "LEGACY_V1_SCHEMA", "LegacyChamberTableError",
    "OF_CONVENTION", "REGENERATE_HINT", "THERMOCHEMISTRY_MODE", "THERMO_BASELINE",
    "VALIDATION_ARRAYS", "canonical_metadata_json", "chamber_table_digest",
    "cpg_cstar", "cpg_supersonic_mach", "cpg_vacuum_performance", "gas_constant",
    "read_chamber_table", "synthetic_table_metadata", "write_chamber_table",
    "write_synthetic_chamber_table",
]
