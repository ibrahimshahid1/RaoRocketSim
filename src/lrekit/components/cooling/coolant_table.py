"""
lrekit.components.cooling.coolant_table -- the coolant property-table format.

Pure NumPy (no JAX, no CoolProp) so the offline generator
(``scripts/generate_rp1_coolant_table.py``, run in a tools environment with
CoolProp) and the runtime loader (:mod:`lrekit.optimization.coolant_properties`,
used by both pipelines) share one reader, one writer and one content hash.

What a coolant table is
-----------------------
A 2-D table of single-phase coolant properties over (bulk temperature T [K],
static pressure p [Pa]):

    rho [kg/m3], cp [J/(kg K)], mu [Pa s], k [W/(m K)], w [m/s]

for one canonical coolant (``lrekit.core.coolants.canonical_coolant_name``).
The table is interpolated in (T, ln p) on log-transformed fields by the shared
C2 tensor spline (:mod:`lrekit.optimization.spline_table`).  The metadata
records the model, its source class (``derived_interim`` for the current RP-1
table, which is NOT the Huber 2009 multi-fluid model), the calibration data,
validation residuals, the measured envelope per property and the generator
hash.  The npz also stores seeded hold-out points with the generating
backend's values, so the interpolant can be checked without the backend.

Packaged tables are pinned by ``catalog_v1.json`` (content and file SHA-256).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Mapping
from zipfile import BadZipFile

import numpy as np

from lrekit.core.json_validation import parse_unique_json

COOLANT_TABLE_SCHEMA = "raosim.coolant-property-table.v1"
COOLANT_CATALOG_SCHEMA = "raosim.coolant-property-catalog.v1"
COOLANT_FIELDS: tuple[str, ...] = ("rho", "cp", "mu", "k", "w")
FIELD_UNITS: Mapping[str, str] = {
    "T_grid": "K", "p_grid": "Pa", "rho": "kg/m3", "cp": "J/(kg K)",
    "mu": "Pa s", "k": "W/(m K)", "w": "m/s",
}
TABLE_DIR = Path(__file__).resolve().parents[2] / "data" / "coolant_tables"
CATALOG_PATH = TABLE_DIR / "catalog_v1.json"
REGENERATE_HINT = (
    "regenerate it with scripts/generate_rp1_coolant_table.py (scratch tools "
    "venv with CoolProp) or select the packaged table with 'catalog'"
)


class CoolantTableError(ValueError):
    """A coolant table is missing, malformed, mislabelled or tampered with."""


def _json_object(raw: str, name: str) -> dict:
    try:
        obj = parse_unique_json(raw)
    except ValueError as exc:
        raise CoolantTableError(f"{name}: invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise CoolantTableError(f"{name}: expected a JSON object")
    return obj


def _read_json(path: Path) -> dict:
    try:
        return _json_object(path.read_text(encoding="utf-8"), path.name)
    except (OSError, UnicodeError) as exc:
        raise CoolantTableError(f"Cannot read coolant metadata {path}: {exc}") from exc


def coolant_table_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """Canonical SHA-256 of the table arrays.

    Sorted array names; for each: the name, then either the ``|``-joined
    UTF-8 strings (string arrays) or ``str(shape)`` plus the C-order
    little-endian float64 bytes.  ``metadata_json`` is excluded (it carries the
    digest itself).
    """

    digest = hashlib.sha256()
    for name in sorted(arrays):
        if name == "metadata_json":
            continue
        a = np.asarray(arrays[name])
        digest.update(name.encode())
        if a.dtype.kind in "US":
            digest.update("|".join(map(str, a.ravel().tolist())).encode())
        else:
            b = np.ascontiguousarray(a, dtype="<f8")
            digest.update(str(b.shape).encode())
            digest.update(b.tobytes())
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class CoolantTableData:
    """A validated coolant table (physical units)."""

    path: str
    coolant: str
    table_id: str
    T_grid: np.ndarray
    p_grid: np.ndarray
    fields: Mapping[str, np.ndarray]
    holdout_T: np.ndarray
    holdout_p: np.ndarray
    holdout: Mapping[str, np.ndarray]
    metadata: Mapping[str, object]
    content_sha256: str
    file_sha256: str
    method: str = "not_a_knot"
    extra: Mapping[str, object] = field(default_factory=dict)

    @property
    def source_class(self) -> str:
        return str(self.metadata.get("source_class", "unknown"))

    @property
    def label(self) -> str:
        return str(self.metadata.get("label", ""))

    @property
    def backend_id(self) -> str:
        """Short, stable identity: ``<table_id>:<content sha12>``."""

        return f"{self.table_id}:{self.content_sha256[:12]}"


def _check_holdout(gate: dict, Tq: np.ndarray, pq: np.ndarray, label: str) -> None:
    """A passing summary must agree with the recorded errors and sample locations."""
    def finite(value):
        return type(value) in (float, int) and math.isfinite(value)

    try:
        tol = gate["tol_rel_max"]
        if not finite(tol) or tol <= 0:
            raise CoolantTableError(f"{label}: invalid holdout tolerance")
        for field in COOLANT_FIELDS:
            stats = gate["per_field"][field]
            peak, rms = stats["max"], stats["rms"]
            t, p = stats["argmax_T_K"], stats["argmax_p_Pa"]
            if (not all(map(finite, (peak, rms, t, p))) or not 0 <= rms <= peak <= tol
                    or not np.any((Tq == t) & (pq == p))):
                raise CoolantTableError(f"{label}: inconsistent holdout evidence for {field}")
    except (KeyError, TypeError, OverflowError) as exc:
        raise CoolantTableError(f"{label}: invalid holdout evidence") from exc


def _check_interim_provenance(meta: dict, label: str) -> None:
    """Mirror the recorded gates of the interim v1 generator for explicit paths too."""
    try:
        gen, model, validation = meta["generator"], meta["model"], meta["validation"]
        digest = gen["sha256"]
        if (gen["script"] != "scripts/generate_rp1_coolant_table.py"
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or meta["coolant"] != "rp1" or meta["label"] != model["label"]
                or meta["source_class"] != model["source_class"]
                or meta["source_class"] != "derived_interim"):
            raise CoolantTableError(f"{label}: inconsistent interim table provenance")
        anchors = validation["huber2009_table3_anchors_288.7K"]["values"]
        required_checks = (
            "nistir6646_table10_conductivity_le600K",
            "nistir6646_table11_kinematic_viscosity_other_samples",
            "nistir6646_table12_eta_rho_original_sample_400K",
            "outcalt_table1_density", "outcalt_table2_density",
            "outcalt_table4_viscosity", "sp125_cp_point",
        )
        if (validation["monotonicity_pass"] is not True
                or any(anchors[k]["pass"] is not True for k in ("rho", "mu", "k", "w"))
                or any(validation[k]["pass"] is not True for k in required_checks)):
            raise CoolantTableError(f"{label}: failed interim validation")
    except (KeyError, TypeError) as exc:
        raise CoolantTableError(f"{label}: incomplete interim table provenance") from exc


def read_coolant_table(path: str | Path, *,
                       expected_content_sha256: str | None = None,
                       expected_file_sha256: str | None = None) -> CoolantTableData:
    """Load and validate a coolant table npz (schema, shapes, finiteness, hash).

    Raises :class:`CoolantTableError` on any defect; nothing is repaired.
    """

    path = Path(path)
    if not path.is_file():
        raise CoolantTableError(f"coolant table not found: {path}; {REGENERATE_HINT}")
    # Pin and parse the same bytes even if a user replaces the path mid-read.
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise CoolantTableError(f"Cannot read coolant table {path}: {exc}") from exc
    fsha = hashlib.sha256(payload).hexdigest()
    if expected_file_sha256 is not None and fsha != expected_file_sha256:
        raise CoolantTableError(
            f"{path.name}: file sha256 {fsha[:12]} != catalog {expected_file_sha256[:12]}")
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as npz:
            if len(npz.files) != len(set(npz.files)):
                raise CoolantTableError(f"{path.name}: duplicate archive members")
            arrays = {k: np.array(npz[k]) for k in npz.files}
    except CoolantTableError:
        raise
    except (OSError, EOFError, TypeError, ValueError, BadZipFile) as exc:
        raise CoolantTableError(f"{path.name}: invalid coolant archive") from exc
    if "metadata_json" not in arrays:
        raise CoolantTableError(f"{path.name}: no metadata_json; {REGENERATE_HINT}")
    meta = _json_object(str(arrays["metadata_json"]), path.name)
    if meta.get("schema") != COOLANT_TABLE_SCHEMA:
        raise CoolantTableError(
            f"{path.name}: schema {meta.get('schema')!r} != {COOLANT_TABLE_SCHEMA!r}; "
            f"{REGENERATE_HINT}")
    for key in ("coolant", "table_id", "label", "source_class"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise CoolantTableError(f"{path.name}: missing or invalid {key}")
    if meta["table_id"] == "rp1_coolant_interim_v1":
        _check_interim_provenance(meta, path.name)
    if (meta.get("fields") != list(COOLANT_FIELDS)
            or not np.array_equal(arrays.get("field_names"), COOLANT_FIELDS)):
        raise CoolantTableError(f"{path.name}: field names or order disagree with schema")
    if meta.get("units") != FIELD_UNITS:
        raise CoolantTableError(f"{path.name}: field units disagree with schema")
    if meta.get("field_transforms") != dict.fromkeys(COOLANT_FIELDS, "log"):
        raise CoolantTableError(f"{path.name}: invalid field transforms")
    interpolant = meta.get("interpolant")
    method = interpolant.get("method") if isinstance(interpolant, dict) else None
    if method not in ("not_a_knot", "pchip"):
        raise CoolantTableError(f"{path.name}: invalid interpolation method")
    for key, array in arrays.items():
        if key not in ("field_names", "metadata_json") and array.dtype.kind not in "fiu":
            raise CoolantTableError(f"{path.name}: {key} must contain real numbers")
    content = coolant_table_digest(arrays)
    if content != meta.get("content_sha256"):
        raise CoolantTableError(
            f"{path.name}: content sha256 {content[:12]} does not match its "
            f"metadata {str(meta.get('content_sha256'))[:12]} (table edited?)")
    if expected_content_sha256 is not None and content != expected_content_sha256:
        raise CoolantTableError(
            f"{path.name}: content sha256 {content[:12]} != catalog "
            f"{expected_content_sha256[:12]}")
    T = np.asarray(arrays.get("T_grid"), dtype=np.float64)
    p = np.asarray(arrays.get("p_grid"), dtype=np.float64)
    if T.ndim != 1 or p.ndim != 1 or T.size < 4 or p.size < 4:
        raise CoolantTableError(f"{path.name}: bad T/p grids")
    axes = meta.get("axes")
    for key, name, grid, transform in (("x", "T", T, "identity"), ("y", "p", p, "log")):
        if not (np.isfinite(grid).all() and np.all(np.diff(grid) > 0) and grid[0] > 0):
            raise CoolantTableError(
                f"{path.name}: {name} grid must be finite, positive and strictly increasing")
        axis = axes.get(key) if isinstance(axes, dict) else None
        expected = {"name": name, "unit": FIELD_UNITS[f"{name}_grid"], "transform": transform,
                    "min": grid[0], "max": grid[-1], "n": grid.size}
        if not isinstance(axis, dict) or any(axis.get(k) != v for k, v in expected.items()):
            raise CoolantTableError(f"{path.name}: inconsistent axis metadata for {name}")
    fields = {}
    for name in COOLANT_FIELDS:
        v = np.asarray(arrays.get(name), dtype=np.float64)
        if v.shape != (T.size, p.size):
            raise CoolantTableError(f"{path.name}: field {name} shape {v.shape}")
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            raise CoolantTableError(f"{path.name}: field {name} must be finite and > 0")
        fields[name] = v
    hold = {name: np.asarray(arrays.get(f"holdout_{name}"), dtype=np.float64)
            for name in ("T", "p", *COOLANT_FIELDS)}
    Tq, pq = hold.pop("T"), hold.pop("p")
    gate = meta.get("holdout_gate")
    if (Tq.ndim != 1 or not Tq.size or not isinstance(gate, dict)
            or (meta["table_id"] == "rp1_coolant_interim_v1" and Tq.size < 400)
            or gate.get("n") != Tq.size or gate.get("pass") is not True):
        raise CoolantTableError(f"{path.name}: invalid holdout count or failed gate")
    if (pq.shape != Tq.shape or not np.all((T[0] <= Tq) & (Tq <= T[-1]))
            or not np.all((p[0] <= pq) & (pq <= p[-1]))):
        raise CoolantTableError(f"{path.name}: invalid holdout coordinates")
    _check_holdout(gate, Tq, pq, path.name)
    for name, values in hold.items():
        if values.shape != Tq.shape or not np.isfinite(values).all() or np.any(values <= 0):
            raise CoolantTableError(f"{path.name}: invalid holdout field {name}")
    return CoolantTableData(
        path=str(path), coolant=meta["coolant"], table_id=meta["table_id"],
        T_grid=T, p_grid=p, fields=fields,
        holdout_T=Tq, holdout_p=pq,
        holdout=hold, metadata=meta, content_sha256=content, file_sha256=fsha,
        method=method,
    )


def read_catalog(catalog_path: str | Path = CATALOG_PATH) -> dict:
    catalog_path = Path(catalog_path)
    if not catalog_path.is_file():
        raise CoolantTableError(f"coolant table catalog missing: {catalog_path}")
    cat = _read_json(catalog_path)
    if cat.get("schema") != COOLANT_CATALOG_SCHEMA:
        raise CoolantTableError(f"{catalog_path.name}: schema {cat.get('schema')!r}")
    tables = cat.get("tables")
    if not isinstance(tables, dict) or not tables:
        raise CoolantTableError(f"{catalog_path.name}: missing or empty coolant tables")
    if "rp1" not in tables:
        raise CoolantTableError(f"{catalog_path.name}: missing required rp1 table")
    for coolant, entry in tables.items():
        if not isinstance(entry, dict) or entry.get("schema") != COOLANT_TABLE_SCHEMA:
            raise CoolantTableError(f"{catalog_path.name}: invalid table entry for {coolant}")
        for key in ("file", "metadata", "content_sha256", "file_sha256"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise CoolantTableError(f"{catalog_path.name}: missing {key} for {coolant}")
    return cat


def packaged_coolants(catalog_path: str | Path = CATALOG_PATH) -> tuple[str, ...]:
    """Canonical coolant names that have a packaged, pinned table."""

    # Only a valid catalog can establish that a coolant has no table.
    # Returning () for a broken installation silently selects constants.
    return tuple(sorted(read_catalog(catalog_path)["tables"]))


def read_packaged_table(coolant: str, catalog_path: str | Path = CATALOG_PATH
                        ) -> CoolantTableData:
    """Load the hash-pinned packaged table for a canonical coolant name."""

    cat = read_catalog(catalog_path)
    entry = cat["tables"].get(coolant)
    if entry is None:
        raise CoolantTableError(f"no packaged coolant table for {coolant!r}")
    table = read_coolant_table(
        Path(catalog_path).parent / entry["file"],
        expected_content_sha256=entry["content_sha256"],
        expected_file_sha256=entry["file_sha256"],
    )
    if table.coolant != coolant:
        raise CoolantTableError(
            f"{entry['file']}: table describes {table.coolant!r}, catalog says {coolant!r}")
    for key in ("table_id", "label", "source_class"):
        if entry.get(key) != table.metadata[key]:
            raise CoolantTableError(f"{entry['file']}: catalog {key} disagrees with table")
    domain = {"T_K": [float(table.T_grid[0]), float(table.T_grid[-1])],
              "p_Pa": [float(table.p_grid[0]), float(table.p_grid[-1])]}
    if entry.get("domain") != domain:
        raise CoolantTableError(f"{entry['file']}: catalog domain disagrees with table")
    sidecar = _read_json(Path(catalog_path).parent / entry["metadata"])
    # Compare JSON types as well as values. Python equality treats True as 1.
    if json.dumps(sidecar, sort_keys=True) != json.dumps(table.metadata, sort_keys=True):
        raise CoolantTableError(f"{entry['file']}: metadata sidecar disagrees with table")
    return table


__all__ = [
    "CATALOG_PATH", "COOLANT_CATALOG_SCHEMA", "COOLANT_FIELDS", "COOLANT_TABLE_SCHEMA",
    "CoolantTableData", "CoolantTableError", "FIELD_UNITS", "REGENERATE_HINT",
    "TABLE_DIR", "coolant_table_digest", "file_sha256", "packaged_coolants",
    "read_catalog", "read_coolant_table", "read_packaged_table",
]
