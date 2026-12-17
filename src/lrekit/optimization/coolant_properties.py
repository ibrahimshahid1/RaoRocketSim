"""
lrekit.optimization.coolant_properties -- sampled coolant property surfaces.

The regenerative-cooling march needs the coolant's density, heat capacity,
viscosity, conductivity and sound speed as smooth functions of bulk
temperature and pressure (viscosity of RP-1 falls ~3x between 293 and 373 K,
Outcalt et al. 2009 Table 4; a constant cannot represent a heated channel).
Property libraries (CoolProp, REFPROP) are compiled code that JAX cannot
differentiate, so an offline generator writes a table
(:mod:`lrekit.components.cooling.coolant_table`) and this module reads it:

* :class:`CoolantSurfaces` -- the JAX evaluator (shared C2 tensor spline,
  :mod:`lrekit.optimization.spline_table`, over (T, ln p) on log fields) plus
  its host twin, domain margin and measured-envelope report;
* :func:`coolant_surfaces_for` -- the selection rule for a mission
  (``MissionSpec.coolant_property_table``):
    - ``"catalog"`` (default): the hash-pinned packaged table for the
      mission's canonical coolant if one exists, otherwise ``None`` -- the
      coolant then uses the labelled ``PropellantSpec`` constants, reported as
      backend ``constant_screening(<coolant>)``;
    - ``"constant"``: ``None`` (explicit constants);
    - anything else: a path to a coolant table npz (refused if its coolant
      differs from the mission's);
* :func:`evaluate_coolant_state` -- host NumPy evaluation for the traditional
  pipeline, with a typed status and the clamped-point count.

Validity policy (no silent extrapolation): queries are clamped to the table box
for finiteness only.  The MDO carries ``coolant_property_domain_margin`` (bulk
temperature and reference pressure inside the box) as a hard model-validity
row; wall-temperature queries (Sieder-Tate mu_w) beyond the box are clamped and
COUNTED; host callers get a status string.  The packaged RP-1 table is the
interim ECS model labelled ``derived_interim`` -- NOT the Huber et al. (2009)
multi-fluid surrogate -- see its metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import lrekit.numerics.jax  # noqa: F401  -- enables float64
import jax
import jax.numpy as jnp

from lrekit.components.cooling import coolant_table as ctab
from lrekit.core.coolants import canonical_coolant_name
from lrekit.optimization.spline_table import (
    HOST_DOMAIN_RTOL, PropertyDomainError, TensorSpline2D,
)

Array = jnp.ndarray

CATALOG = "catalog"
CONSTANT = "constant"
FIELDS = ctab.COOLANT_FIELDS


@dataclass(frozen=True, eq=False)
class CoolantSurfaces:
    """Coolant properties over (T [K], p [Pa]); physical SI units out."""

    table: ctab.CoolantTableData
    spline: TensorSpline2D

    # ------------------------------------------------------------ identity
    @property
    def coolant(self) -> str:
        return self.table.coolant

    @property
    def backend_id(self) -> str:
        return self.table.backend_id

    @property
    def content_sha256(self) -> str:
        return self.table.content_sha256

    @property
    def source_class(self) -> str:
        return self.table.source_class

    @property
    def label(self) -> str:
        return self.table.label

    @property
    def provenance(self) -> Mapping[str, Any]:
        return self.table.metadata

    @property
    def pseudo_critical_point(self) -> tuple[float | None, float | None]:
        """``(Tc [K], pc [Pa])`` of the modelled fluid as recorded in the table
        metadata (RP-1: Huber et al. 2009 Table 3, PDF p.4, surrogate-
        calculated), or ``(None, None)`` if the table records none."""

        lit = self.table.metadata.get("literature", {})
        src = lit.get("huber2009", {}) if isinstance(lit, Mapping) else {}
        Tc, pc = src.get("Tc_K"), src.get("pc_Pa")
        return (float(Tc) if Tc is not None else None,
                float(pc) if pc is not None else None)

    def Tc_literature(self) -> float | None:
        """Literature critical temperature of the modelled fluid [K] (RP-1:
        677 K, Huber et al. 2009 Table 3, PDF p.4 -- calculated from the
        surrogate, not measured), or ``None`` if the table records none."""

        return self.pseudo_critical_point[0]

    # --------------------------------------------- pseudo-critical line
    @cached_property
    def _pseudo_critical_curve(self) -> "_PseudoCriticalCurve":
        return _PseudoCriticalCurve.build(self.spline)

    def pseudo_critical_temperature(self, p: Array) -> Array:
        """Temperature of the cp maximum along an isobar, T_pc(p) [K] (jnp).

        Derived from this table: at every pressure node the cp spline is
        maximised in T (bracketed node argmax, golden-section refinement);
        those node values are joined by a 1-D not-a-knot cubic in ln p.  Where
        the isobar's cp maximum lies on (or beyond) the table's upper T edge
        the node value is the edge temperature and the node is flagged
        (:meth:`pseudo_critical_in_box`).  ``p`` is clamped to the table's
        pressure range for finiteness; the bulk ``coolant_property_domain``
        row governs that range.  C2 in ln p between edge-flagged nodes."""

        return self._pseudo_critical_curve(p)

    def pseudo_critical_temperature_host(self, p) -> np.ndarray:
        """NumPy twin of :meth:`pseudo_critical_temperature`."""

        return self._pseudo_critical_curve.host(p)

    def pseudo_critical_in_box(self, p) -> np.ndarray:
        """Host bool: is the isobar's cp maximum strictly inside the table's
        T range?  ``False`` where the largest cp is at the upper T edge (RP-1
        table: p above ~6.9 MPa), i.e. :meth:`pseudo_critical_temperature`
        returns the 800 K edge (a bound, not a located maximum)."""

        return self._pseudo_critical_curve.in_box_host(p)

    @property
    def pseudo_critical_method(self) -> Mapping[str, Any]:
        """Provenance of the T_pc(p) curve (numerical-method choices)."""

        return self._pseudo_critical_curve.method_record()

    @property
    def T_bounds(self) -> tuple[float, float]:
        return self.spline.x_bounds

    @property
    def p_bounds(self) -> tuple[float, float]:
        return self.spline.y_bounds

    # ------------------------------------------------------------- jnp path
    def props(self, T: Array, p: Array) -> Array:
        """All fields, ``broadcast(T, p).shape + (5,)`` in :data:`FIELDS` order."""

        return self.spline(T, p)

    def state(self, T: Array, p: Array) -> dict[str, Array]:
        v = self.props(T, p)
        return {name: v[..., k] for k, name in enumerate(FIELDS)}

    def rho(self, T, p):
        return self.spline.field("rho", T, p)

    def cp(self, T, p):
        return self.spline.field("cp", T, p)

    def mu(self, T, p):
        return self.spline.field("mu", T, p)

    def k(self, T, p):
        return self.spline.field("k", T, p)

    def w(self, T, p):
        return self.spline.field("w", T, p)

    def domain_margin(self, T: Array, p: Array) -> Array:
        """Exact min normalized signed distance of (T, p) to the box (>= 0 in)."""

        return self.spline.margin(T, p)

    def outside_count(self, T: Array, p: Array) -> Array:
        """Number of query points outside the box (float, traced-safe)."""

        margin = self.spline.margin(T, p)
        outside = ~jnp.isfinite(margin) | (margin < -HOST_DOMAIN_RTOL)
        return jnp.sum(jnp.where(outside, 1.0, 0.0))

    # ------------------------------------------------------------ host path
    def evaluate_host(self, T, p, *, strict: bool = False,
                      context: str = "") -> dict[str, Any]:
        """NumPy twin.  ``strict`` raises :class:`PropertyDomainError` outside
        the box; otherwise values are clamped and the count is returned.
        Nonfinite inputs are invalid in either mode."""

        T = np.asarray(T, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64)
        if not (np.isfinite(T).all() and np.isfinite(p).all()):
            raise PropertyDomainError(f"{context or self.backend_id}: T and p must be finite")
        margins = self.spline.margin_host(T, p)
        outside = np.asarray(margins) < -HOST_DOMAIN_RTOL
        if strict and np.any(outside):
            self.spline.check_domain_host(T, p, context=context)
        vals = self.spline.evaluate_host(T, p, check_domain=False)
        out: dict[str, Any] = {name: vals[..., k] for k, name in enumerate(FIELDS)}
        n_out = int(np.count_nonzero(outside))
        out.update({
            "status": "ok" if n_out == 0 else "clamped_outside_table",
            "clamped_count": n_out,
            "backend": self.backend_id,
            "content_sha256": self.content_sha256,
            "file_sha256": self.table.file_sha256,
            "source_class": self.source_class,
        })
        return out

    def envelope_report(self, T, p) -> dict[str, Any]:
        """Fraction of query points beyond each property's MEASURED envelope.

        The table is valid (model) over its whole box; the measured envelope is
        where calibration/validation data exist.  Reported, never gated.
        """

        T = np.atleast_1d(np.asarray(T, dtype=np.float64))
        p = np.broadcast_to(np.asarray(p, dtype=np.float64), T.shape)
        env = self.table.metadata.get("measured_envelope", {})
        report: dict[str, Any] = {}
        for name, spec in env.items():
            lo, hi = spec.get("T_K", [None, None])
            beyond = np.zeros(T.shape, dtype=bool)
            if lo is not None:
                beyond |= (T < float(lo)) | (T > float(hi))
            prange = spec.get("p_Pa")
            if prange is not None:
                beyond |= (p < float(prange[0])) | (p > float(prange[1]))
            report[name] = {"fraction_beyond_measured": float(np.mean(beyond)) if T.size else 0.0,
                            "measured_T_K": [lo, hi], "measured_p_Pa": prange,
                            "source": spec.get("source", "")}
        return report


# --------------------------------------------------------------------------- #
# Pseudo-critical line T_pc(p) = argmax_T cp(T, p)                              #
# --------------------------------------------------------------------------- #
#: Golden-section tolerance of the per-node cp maximum [K] (numerical-method
#: choice: far below the 0.25-1 K table T spacing and the 0.5 K acceptance).
PSEUDO_CRITICAL_T_TOL_K = 1.0e-6
_GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


def _golden_argmax(f, lo: np.ndarray, hi: np.ndarray, tol: float) -> np.ndarray:
    """Vectorised golden-section maximiser of ``f`` on ``[lo, hi]``."""

    a, b = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if np.all(b - a <= tol):
            break
        left = fc >= fd           # maximum in [a, d]
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c_new = b - _GOLDEN * (b - a)
        d_new = a + _GOLDEN * (b - a)
        c, d = c_new, d_new
        fc, fd = f(c), f(d)
    return 0.5 * (a + b)


@dataclass(frozen=True, eq=False)
class _PseudoCriticalCurve:
    """Host-built T_pc(ln p) cubic; jnp and NumPy evaluation."""

    knots: np.ndarray          # ln p breakpoints of the cubic
    coeffs: np.ndarray         # (4, n-1) local power-basis, highest first
    ln_p_nodes: np.ndarray     # ln p of the table pressure nodes
    node_T: np.ndarray         # T_pc at the pressure nodes [K]
    node_in_box: np.ndarray    # bool per node
    T_edge: float
    spline: TensorSpline2D

    @classmethod
    def build(cls, spline: TensorSpline2D) -> "_PseudoCriticalCurve":
        from scipy.interpolate import PPoly, make_interp_spline

        T_nodes = np.asarray(spline.x_nodes, dtype=np.float64)
        p_nodes = np.asarray(spline.y_nodes, dtype=np.float64)
        cp_nodes = np.asarray(spline.node_field("cp"), dtype=np.float64)
        T_lo, T_hi = float(T_nodes[0]), float(T_nodes[-1])
        n_T = T_nodes.size
        k = np.argmax(cp_nodes, axis=0)                     # per p node
        lo = T_nodes[np.clip(k - 1, 0, n_T - 1)]
        hi = T_nodes[np.clip(k + 1, 0, n_T - 1)]

        def cp_at(T):
            return spline.field_host("cp", T, p_nodes, check_domain=False)

        T_star = _golden_argmax(cp_at, lo, hi, PSEUDO_CRITICAL_T_TOL_K)
        # Edge flag: the isobar's cp maximum is at the upper T edge.
        in_box = np.argmax(cp_nodes, axis=0) < n_T - 1
        T_star = np.where(in_box, T_star, T_hi)
        if not np.all(np.isfinite(T_star)) or np.any(T_star < T_lo):
            raise ValueError("pseudo-critical search failed on the coolant table")
        ln_p = np.log(p_nodes)
        # scipy default bc_type=None is the not-a-knot condition.
        pp = PPoly.from_spline(make_interp_spline(ln_p, T_star, k=3))
        # Piecewise-power form over the B-spline breakpoints (not-a-knot drops
        # the second and penultimate nodes as breaks; zero-width end breaks
        # are discarded).
        x_pp = np.asarray(pp.x)
        keep = np.flatnonzero(np.diff(x_pp) > 0.0)
        knots = x_pp[np.r_[keep, keep[-1] + 1]]
        coeffs = np.asarray(pp.c)[:, keep]
        if abs(knots[0] - ln_p[0]) > 1e-12 or abs(knots[-1] - ln_p[-1]) > 1e-12:
            raise ValueError("unexpected T_pc spline breakpoints")
        return cls(knots=knots.copy(), coeffs=coeffs.copy(), ln_p_nodes=ln_p,
                   node_T=T_star,
                   node_in_box=np.asarray(in_box, dtype=bool), T_edge=T_hi,
                   spline=spline)

    @staticmethod
    def _interior_max_host(spline: TensorSpline2D, p) -> np.ndarray:
        """The isobar's largest cp over the table's T nodes is not at the
        upper T edge.  (A slope test at the edge is wrong near p_c: cp falls
        after the pseudo-critical peak and rises again towards the
        ideal-gas limit.)"""

        p = np.atleast_1d(np.asarray(p, dtype=np.float64))
        T_nodes = np.asarray(spline.x_nodes, dtype=np.float64)
        TT = np.broadcast_to(T_nodes[:, None], (T_nodes.size, p.size))
        PP = np.broadcast_to(p.ravel()[None, :], TT.shape)
        cp = spline.field_host("cp", TT, PP, check_domain=False)
        inside = np.argmax(cp, axis=0) < T_nodes.size - 1
        return inside.reshape(p.shape)

    # ---------------------------------------------------------- evaluation
    def __call__(self, p: Array) -> Array:
        lnp = jnp.log(jnp.asarray(p, dtype=jnp.float64))
        lo, hi = float(self.knots[0]), float(self.knots[-1])
        # Clamp to the knot range with jnp.where (unit derivative inside the
        # closed range, matching TensorSpline2D).
        lnp = jnp.where(lnp < lo, lo, jnp.where(lnp > hi, hi, lnp))
        knots = jnp.asarray(self.knots)
        idx = jax.lax.stop_gradient(jnp.clip(
            jnp.searchsorted(knots, lnp, side="right") - 1, 0, knots.size - 2))
        s = lnp - knots[idx]
        c = jnp.asarray(self.coeffs)
        return ((c[0, idx] * s + c[1, idx]) * s + c[2, idx]) * s + c[3, idx]

    def host(self, p) -> np.ndarray:
        lnp = np.log(np.asarray(p, dtype=np.float64))
        lnp = np.clip(lnp, self.knots[0], self.knots[-1])
        idx = np.clip(np.searchsorted(self.knots, lnp, side="right") - 1,
                      0, self.knots.size - 2)
        s = lnp - self.knots[idx]
        c = self.coeffs
        return ((c[0, idx] * s + c[1, idx]) * s + c[2, idx]) * s + c[3, idx]

    def in_box_host(self, p) -> np.ndarray:
        p_arr = np.asarray(p, dtype=np.float64)
        return self._interior_max_host(self.spline, p_arr).reshape(p_arr.shape)

    def method_record(self) -> dict[str, Any]:
        flagged = np.exp(self.ln_p_nodes[~self.node_in_box])
        return {
            "definition": "T_pc(p) = argmax_T cp(T, p) of the coolant table's cp spline",
            "class": "derived (from the table) + numerical-method choices",
            "node_search": ("bracket [T_(k-1), T_(k+1)] around the per-isobar node "
                            "argmax, golden-section refinement to "
                            f"{PSEUDO_CRITICAL_T_TOL_K:g} K on the C2 cp spline"),
            "interpolant": ("1-D cubic in ln p through the node values, not-a-knot "
                            "end conditions (scipy.interpolate.make_interp_spline "
                            "k=3, bc_type=None): C2 like the property spline"),
            "edge_rule": ("isobars whose largest node cp is at the upper T edge use "
                          f"the edge temperature {self.T_edge:g} K and are flagged; the "
                          "cubic rings by < 0.3 K about the edge value beyond the "
                          "kink (~6.9 MPa for the RP-1 table)"),
            "edge_flagged_pressure_min_Pa": (float(flagged.min()) if flagged.size else None),
            "n_pressure_nodes": int(self.ln_p_nodes.size),
        }


# --------------------------------------------------------------------------- #
# Loading / selection                                                          #
# --------------------------------------------------------------------------- #
def _surfaces_from_table(table: ctab.CoolantTableData) -> CoolantSurfaces:
    xform = table.metadata.get("field_transforms", {})
    # The first request may arrive while a cooling march is being traced
    # (inside a jit/Newton root): build the constant spline eagerly, never as
    # traced values (which the lru caches would otherwise retain).
    with jax.ensure_compile_time_eval():
        spline = _build_spline(table, xform)
    return CoolantSurfaces(table=table, spline=spline)


def _build_spline(table: ctab.CoolantTableData, xform: Mapping[str, str]) -> TensorSpline2D:
    return TensorSpline2D.build(
        table.T_grid, table.p_grid, {name: table.fields[name] for name in FIELDS},
        x_transform="identity", y_transform="log",
        field_transforms={name: xform.get(name, "log") for name in FIELDS},
        method=table.method, name=f"coolant[{table.table_id}]",
    )


@lru_cache(maxsize=8)
def _packaged(coolant: str) -> CoolantSurfaces:
    return _surfaces_from_table(ctab.read_packaged_table(coolant))


@lru_cache(maxsize=8)
def _from_path(path: str, file_sha256: str) -> CoolantSurfaces:
    return _surfaces_from_table(
        ctab.read_coolant_table(path, expected_file_sha256=file_sha256))


def load_coolant_table(path: str | Path | None = None, *,
                       coolant: str | None = None) -> CoolantSurfaces:
    """Load a coolant table: ``path`` (validated by its own content hash) or,
    with ``coolant``, the hash-pinned packaged table for that coolant."""

    if path is not None:
        # Explicit paths are user-editable. Replacing a file at the same
        # path must invalidate the cache even for a metadata-only change.
        path = Path(path).resolve()
        try:
            digest = ctab.file_sha256(path)
        except OSError as exc:
            raise ctab.CoolantTableError(f"Cannot read coolant table {path}: {exc}") from exc
        return _from_path(str(path), digest)
    if coolant is None:
        raise ValueError("load_coolant_table needs a path or a coolant name")
    return _packaged(canonical_coolant_name(coolant))


@lru_cache(maxsize=1)
def _catalog_coolants() -> tuple[str, ...]:
    return ctab.packaged_coolants()


def has_packaged_table(coolant: str) -> bool:
    return canonical_coolant_name(coolant) in _catalog_coolants()


def mission_coolant_name(mission: Any) -> str | None:
    """Canonical coolant of a mission's propellant (``None`` if unresolved).

    Only the propellant registry's lookup failure (``KeyError``: an unknown or
    unregistered propellant) maps to ``None`` -- no table selection, reported
    as a constant-property coolant.  Any other exception (a missing
    ``propellant_name``, a broken registry entry) propagates.
    """

    from lrekit.optimization.propellants import get_propellant

    try:
        spec = get_propellant(mission.propellant_name)
    except KeyError:
        return None
    return canonical_coolant_name(spec.coolant_name)


def coolant_surfaces_for_coolant(coolant: str | None,
                                 mode: str = CATALOG) -> CoolantSurfaces | None:
    """Selection rule for a canonical coolant and a ``coolant_property_table``
    value (``"catalog"``, ``"constant"`` or a table path)."""

    mode = str(mode or CATALOG)
    coolant = canonical_coolant_name(coolant) if coolant else None
    if mode == CONSTANT:
        return None
    if mode == CATALOG:
        if coolant is None or not has_packaged_table(coolant):
            return None
        return _packaged(coolant)
    surfaces = load_coolant_table(mode)
    if coolant is not None and surfaces.coolant != coolant:
        raise ctab.CoolantTableError(
            f"coolant table {mode!r} describes {surfaces.coolant!r} but the "
            f"coolant is {coolant!r}")
    return surfaces


def coolant_surfaces_for(mission: Any) -> CoolantSurfaces | None:
    """Resolve the coolant surfaces for a mission (host side, cached loads).

    Reads ``mission.coolant_property_table`` (default ``"catalog"``) and the
    mission's canonical coolant.  Returns ``None`` for constant-property
    coolants; the caller then uses the mission constants and must report
    backend ``constant_screening(<name>)``.
    """

    mode = str(getattr(mission, "coolant_property_table", CATALOG) or CATALOG)
    return coolant_surfaces_for_coolant(mission_coolant_name(mission), mode)


def coolant_property_identity(mission: Any) -> tuple[str, str | None]:
    """``(backend, table sha256)`` for reports: the table identity, or
    ``constant_screening(<coolant>)`` with no hash."""

    surfaces = coolant_surfaces_for(mission)
    if surfaces is None:
        name = mission_coolant_name(mission) or str(
            getattr(mission, "propellant_name", "unknown"))
        return f"constant_screening({name})", None
    return surfaces.backend_id, surfaces.content_sha256


def march_property_report(mission: Any, march: Any) -> dict[str, Any]:
    """Host-side property report for a solved MDO cooling march.

    For a table-backed coolant: the table identity, the bulk-state domain
    margin (the hard ``coolant_property_domain`` row), the count of clamped
    wall-viscosity queries, the pressure spread of the single property
    pressure, the fraction of stations beyond each property's MEASURED
    envelope (bulk states at the property pressure, and the wall viscosity
    queries at T_wc), and the jacket-outlet state relative to the modelled
    fluid's pseudo-critical point.  Informational -- nothing here gates.
    Constant-property coolants return the ``constant_screening`` identity.
    """

    backend, sha = coolant_property_identity(mission)
    surfaces = coolant_surfaces_for(mission)
    report: dict[str, Any] = {
        "coolant_property_backend": backend,
        "coolant_property_table_sha256": sha,
        # Coolant-side correlation actually used (contract item 5).
        "coolant_correlation_id": getattr(march, "coolant_correlation_id", None),
    }
    if surfaces is None:
        report["status"] = "constant_property_screen"
        return report
    T_bulk = np.atleast_1d(np.asarray(march.T_coolant, dtype=np.float64))
    T_wall = np.atleast_1d(np.asarray(march.T_wc, dtype=np.float64))
    p_out = float(np.asarray(march.coolant_pressure, dtype=np.float64).ravel()[0])
    Tc, pc = surfaces.pseudo_critical_point
    T_exit = float(np.asarray(march.T_coolant_exit))
    report.update({
        "status": "sampled_property_table",
        "source_class": surfaces.source_class,
        "label": surfaces.label,
        "property_pressure_Pa": p_out,
        "property_pressure_spread": float(np.asarray(march.property_pressure_spread)),
        "bulk_domain_margin": float(np.asarray(march.coolant_property_margin)),
        "wall_viscosity_points_clamped": int(round(float(
            np.asarray(march.mu_wall_clamped_count)))),
        "bulk_envelope": surfaces.envelope_report(T_bulk, p_out),
        "wall_viscosity_envelope": {
            "mu": surfaces.envelope_report(T_wall, p_out).get("mu", {})},
        "jacket_outlet_temperature_K": T_exit,
        # Literature critical point of the modelled fluid (Huber 2009 Table 3;
        # the historical key names say "pseudo_critical" -- kept for
        # compatibility; the table's own pseudo-critical line is below).
        "pseudo_critical_temperature_K": Tc,
        "pseudo_critical_pressure_Pa": pc,
        "jacket_outlet_reduced_temperature": (T_exit / Tc) if Tc else None,
        "jacket_outlet_reduced_pressure": (p_out / pc) if pc else None,
        # IBR-54 round 3: the table's cp-maximum line at the property
        # pressure, the literature Tc and the coolant-wall validity margins.
        "critical_temperature_literature_K": surfaces.Tc_literature(),
        "table_pseudo_critical_temperature_K": float(
            surfaces.pseudo_critical_temperature_host(p_out)),
        "table_pseudo_critical_in_box": bool(surfaces.pseudo_critical_in_box(p_out)),
        "coolant_wall_reference": getattr(march, "coolant_wall_reference", None),
        "coolant_wall_reference_temperature_K": float(np.asarray(
            getattr(march, "T_pc_ref", np.nan))),
        "max_coolant_side_wall_temperature_K": float(np.max(T_wall)),
        "coolant_wall_subcritical_margin_K": float(np.asarray(
            getattr(march, "coolant_wall_subcritical_margin", np.nan))) * 100.0,
        "coolant_wall_Tc_literature_margin_K": float(np.asarray(
            getattr(march, "coolant_wall_Tc_literature_margin", np.nan))),
        "pseudo_critical_method": dict(surfaces.pseudo_critical_method),
    })
    return report


def evaluate_coolant_state(name: str, T, p, *, strict: bool = False) -> dict[str, Any]:
    """Host evaluation of a packaged coolant table for the traditional path.

    Returns ``rho, cp, mu, k, w`` (NumPy, SI), ``status`` (``"ok"`` or
    ``"clamped_outside_table"``), ``clamped_count``, ``backend`` and
    ``content_sha256``, plus the pseudo-critical temperature of the table at
    ``p`` (``T_pc`` [K], broadcast to ``p``; ``T_pc_in_box`` False where the
    cp maximum lies on the table's T edge) and ``Tc_literature`` (the modelled
    fluid's literature critical temperature, RP-1 677 K Huber 2009 Table 3).
    Raises :class:`lrekit.components.cooling.coolant_table.CoolantTableError`
    if the coolant has no packaged table, and :class:`PropertyDomainError`
    outside the box when ``strict``.
    """

    surfaces = _packaged(canonical_coolant_name(name))
    out = surfaces.evaluate_host(T, p, strict=strict, context=f"coolant {name}")
    p_arr = np.asarray(p, dtype=np.float64)
    out["T_pc"] = surfaces.pseudo_critical_temperature_host(p_arr)
    out["T_pc_in_box"] = surfaces.pseudo_critical_in_box(p_arr)
    out["Tc_literature"] = surfaces.Tc_literature()
    return out


__all__ = [
    "CATALOG", "CONSTANT", "CoolantSurfaces", "FIELDS", "PropertyDomainError",
    "coolant_property_identity", "coolant_surfaces_for",
    "coolant_surfaces_for_coolant", "evaluate_coolant_state",
    "has_packaged_table", "load_coolant_table", "march_property_report",
    "mission_coolant_name",
]
