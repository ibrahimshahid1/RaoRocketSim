"""
lrekit.optimization.spline_table -- C2 tensor-product cubic spline tables.

One shared, JAX-differentiable interpolant for every sampled property table
(the CEA chamber-state table and the RP-1 coolant table, IBR-54).  Property
generators (NASA CEA, CoolProp) are compiled code that JAX cannot
differentiate, so they run offline and the optimizer reads a table through
this module.

Construction (host, NumPy/SciPy, once at load)
----------------------------------------------
``method="not_a_knot"`` (default): the tensor product of two 1-D cubic
interpolating splines with not-a-knot end conditions (de Boor, *A Practical
Guide to Splines*, ch. IV; SciPy ``make_interp_spline(k=3)`` with its default
``bc_type`` for odd ``k``).  The 1-D interpolation operator is linear, so its
action on node values is precomputed per axis as a matrix ``B[cell, power,
node]`` by splining unit vectors; the 2-D per-cell coefficients follow as
``C[i, j, a, b, :] = sum_pq Bx[i, a, p] By[j, b, q] Z[p, q, :]``.  The surface
is C2 in each variable (a tensor spline of class C2 x C2).

``method="pchip"``: the repository's previous C1 scheme (Fritsch & Carlson
1980 monotone node slopes per grid line, bicubic Hermite patches with zero
twist), kept as a per-table fallback only for fields where the C2 spline fails
its hold-out gate.  It is C1, not C2.

Each cell stores a 4x4 power-basis polynomial in the local normalized
coordinates ``s = (x_t - x_t[i]) / h_i`` and ``u = (y_t - y_t[j]) / h_j``
(``x_t``, ``y_t`` are the transformed axes).  This choice of local, scaled
coordinates is a numerical-method choice: it keeps the coefficients O(1) and
the Horner evaluation well conditioned.

Transforms
----------
Axes and fields may be stored in ``log`` space (``identity`` otherwise).  A
log axis makes a wide pressure range scale-free; a log field (viscosity)
interpolates a quantity that varies by orders of magnitude.  ``field`` and
``__call__`` return physical values (inverse transform applied).

Evaluation (runtime, pure ``jnp``)
---------------------------------
The cell index is located with ``searchsorted`` under ``stop_gradient``; the
interpolant is C2 (C1 for pchip), so the derivative is continuous across
cells.  Queries are clamped to the sampled box *for finiteness only*:
``margin`` returns the exact minimum normalized distance to the box (exactly
zero on the boundary, negative outside) for a hard model-validity constraint,
and the host-side :meth:`TensorSpline2D.evaluate_host` raises
:class:`PropertyDomainError` for a concrete query outside the box.  Nothing
here extrapolates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

import lrekit.numerics.jax  # noqa: F401  -- enables float64 before any array
import jax
import jax.numpy as jnp

Array = jax.Array

SPLINE_TABLE_VERSION = "tensor-spline2d-v1"
TRANSFORMS = ("identity", "log")
METHODS = ("not_a_knot", "pchip")

#: Relative tolerance (in normalized box units) for the host-side domain
#: check.  A numerical-method choice: it absorbs one-ulp round-off in a value
#: computed to equal a table edge, and nothing larger.
HOST_DOMAIN_RTOL = 1.0e-12


class PropertyDomainError(ValueError):
    """A concrete (host-side) property query left the sampled table box."""


# --------------------------------------------------------------------------- #
# Transforms                                                                   #
# --------------------------------------------------------------------------- #
def _check_transform(name: str, kind: str) -> str:
    if kind not in TRANSFORMS:
        raise ValueError(f"{name}: transform must be one of {TRANSFORMS}, got {kind!r}")
    return kind


def _forward_np(values: np.ndarray, kind: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if kind == "log":
        return np.log(values)
    return values


def _inverse_np(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "log":
        return np.exp(values)
    return values


def _forward_jnp(values: Array, kind: str) -> Array:
    if kind == "log":
        # Clamp to the smallest positive normal so a nonpositive trial value
        # stays finite; such a query is outside every log-axis box and the
        # margin reports it.
        return jnp.log(jnp.maximum(values, jnp.finfo(jnp.float64).tiny))
    return values


def _inverse_jnp(values: Array, kind: str) -> Array:
    if kind == "log":
        return jnp.exp(values)
    return values


# --------------------------------------------------------------------------- #
# Host-side coefficient construction                                           #
# --------------------------------------------------------------------------- #
def _validate_axis(name: str, nodes: np.ndarray, *, minimum: int) -> None:
    if nodes.ndim != 1 or nodes.size < minimum:
        raise ValueError(f"{name} axis needs a 1-D grid with >= {minimum} nodes")
    if not np.all(np.isfinite(nodes)) or not np.all(np.diff(nodes) > 0.0):
        raise ValueError(f"{name} axis must be finite and strictly increasing")


def not_a_knot_cell_operator(nodes_t: np.ndarray) -> np.ndarray:
    """Linear map from node values to local cubic coefficients, per cell.

    Returns ``B`` with shape ``(m-1, 4, m)``: the cubic on cell ``i`` of the
    not-a-knot interpolating spline through values ``z`` is
    ``sum_a (B[i, a] @ z) * s**a`` with ``s = (x - x_i)/(x_{i+1} - x_i)``.

    Built by splining the unit vectors (``scipy.interpolate.make_interp_spline``
    with ``k=3``; for odd ``k`` its default end condition is not-a-knot) and
    Taylor-shifting each cell's derivatives from the cell midpoint -- where no
    knot ambiguity exists -- to the left node.
    """

    from scipy.interpolate import make_interp_spline

    x = np.asarray(nodes_t, dtype=np.float64)
    m = x.size
    if m < 4:
        raise ValueError("a not-a-knot cubic needs at least 4 nodes per axis")
    basis = make_interp_spline(x, np.eye(m), k=3)
    h = np.diff(x)
    xm = x[:-1] + 0.5 * h
    # d[k][i, p] = k-th derivative of basis function p at the midpoint of cell i
    d = [np.asarray(basis(xm, nu=k), dtype=np.float64) for k in range(4)]
    out = np.zeros((m - 1, 4, m), dtype=np.float64)
    delta = (-0.5 * h)[:, None]
    for k in range(4):
        acc = np.zeros((m - 1, m), dtype=np.float64)
        for j in range(k, 4):
            acc += d[j] * delta ** (j - k) / math.factorial(j - k)
        out[:, k, :] = acc / math.factorial(k) * (h[:, None] ** k)
    return out


def fritsch_carlson_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Monotonicity-limited node derivatives (Fritsch & Carlson 1980).

    Interior nodes use the weighted harmonic mean of adjacent secants when they
    share a sign, else zero; end nodes use the one-sided three-point estimate
    with the shape-preserving clamps of SciPy's ``PchipInterpolator``.
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros_like(y)
    for k in range(1, x.size - 1):
        if delta[k - 1] == 0.0 or delta[k] == 0.0 or (
                np.sign(delta[k - 1]) != np.sign(delta[k])):
            d[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def edge(h0, h1, d0, d1):
        val = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(val) != np.sign(d0):
            val = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(val) > 3.0 * abs(d0):
            val = 3.0 * d0
        return val

    if x.size == 2:
        d[0] = d[1] = delta[0]
    else:
        d[0] = edge(h[0], h[1], delta[0], delta[1])
        d[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
    return d


# Power-basis coefficients of the cubic Hermite basis on [0, 1], rows in the
# order (h00, h01, h10, h11) = (value@0, value@1, slope@0, slope@1).
_HERMITE_POWER = np.array([
    [1.0, 0.0, -3.0, 2.0],
    [0.0, 0.0, 3.0, -2.0],
    [0.0, 1.0, -2.0, 1.0],
    [0.0, 0.0, -1.0, 1.0],
])


def _pchip_cell_coefficients(xt: np.ndarray, yt: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Zero-twist bicubic Hermite coefficients from FC-limited partials."""

    m, n = xt.size, yt.size
    hx = np.diff(xt)
    hy = np.diff(yt)
    Zx = np.stack([fritsch_carlson_slopes(xt, Z[:, j]) for j in range(n)], axis=1)
    Zy = np.stack([fritsch_carlson_slopes(yt, Z[i, :]) for i in range(m)], axis=0)
    C = np.zeros((m - 1, n - 1, 4, 4), dtype=np.float64)
    M = _HERMITE_POWER
    for i in range(m - 1):
        for j in range(n - 1):
            G = np.array([
                [Z[i, j], Z[i, j + 1], hy[j] * Zy[i, j], hy[j] * Zy[i, j + 1]],
                [Z[i + 1, j], Z[i + 1, j + 1],
                 hy[j] * Zy[i + 1, j], hy[j] * Zy[i + 1, j + 1]],
                [hx[i] * Zx[i, j], hx[i] * Zx[i, j + 1], 0.0, 0.0],
                [hx[i] * Zx[i + 1, j], hx[i] * Zx[i + 1, j + 1], 0.0, 0.0],
            ])
            C[i, j] = M.T @ G @ M
    return C


# --------------------------------------------------------------------------- #
# The table                                                                    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class TensorSpline2D:
    """Several fields over one rectilinear (x, y) grid; see module docstring.

    Construct with :meth:`build`.  All arrays are float64.  Instances are
    static host objects (closed over by jitted functions), never traced
    arguments.
    """

    name: str
    field_names: tuple[str, ...]
    field_transforms: tuple[str, ...]
    x_transform: str
    y_transform: str
    method: str
    x_nodes: np.ndarray          # (m,) physical
    y_nodes: np.ndarray          # (n,) physical
    node_values: np.ndarray      # (m, n, F) physical
    _xt: np.ndarray = field(repr=False)        # (m,) transformed
    _yt: np.ndarray = field(repr=False)        # (n,)
    _coeffs: np.ndarray = field(repr=False)    # (m-1, n-1, 4, 4, F) transformed fields
    _jxt: Array = field(repr=False)
    _jyt: Array = field(repr=False)
    _jcoeffs: Array = field(repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        xg: Sequence[float],
        yg: Sequence[float],
        fields: Mapping[str, np.ndarray],
        *,
        x_transform: str = "identity",
        y_transform: str = "identity",
        field_transforms: Mapping[str, str] | None = None,
        method: str = "not_a_knot",
        name: str = "table",
    ) -> "TensorSpline2D":
        """Build from physical node vectors and ``(m, n)`` field arrays."""

        if method not in METHODS:
            raise ValueError(f"{name}: method must be one of {METHODS}, got {method!r}")
        _check_transform(f"{name} x", x_transform)
        _check_transform(f"{name} y", y_transform)
        x = np.asarray(xg, dtype=np.float64)
        y = np.asarray(yg, dtype=np.float64)
        minimum = 4 if method == "not_a_knot" else 2
        _validate_axis(f"{name} x", x, minimum=minimum)
        _validate_axis(f"{name} y", y, minimum=minimum)
        if x_transform == "log" and np.any(x <= 0.0):
            raise ValueError(f"{name}: log x axis needs positive nodes")
        if y_transform == "log" and np.any(y <= 0.0):
            raise ValueError(f"{name}: log y axis needs positive nodes")
        if not fields:
            raise ValueError(f"{name}: at least one field is required")
        names = tuple(str(key) for key in fields)
        transforms_in = dict(field_transforms or {})
        unknown = sorted(set(transforms_in) - set(names))
        if unknown:
            raise ValueError(f"{name}: transforms given for unknown fields {unknown}")
        transforms = tuple(
            _check_transform(f"{name}.{key}", transforms_in.get(key, "identity"))
            for key in names
        )
        stacked = []
        for key, kind in zip(names, transforms):
            values = np.asarray(fields[key], dtype=np.float64)
            if values.shape != (x.size, y.size):
                raise ValueError(
                    f"{name}.{key}: shape {values.shape} != grid ({x.size}, {y.size})"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name}.{key}: values must be finite")
            if kind == "log" and np.any(values <= 0.0):
                raise ValueError(f"{name}.{key}: log transform needs positive values")
            stacked.append(values)
        Z = np.stack(stacked, axis=-1)                       # (m, n, F) physical
        Zt = np.stack(
            [_forward_np(Z[..., k], kind) for k, kind in enumerate(transforms)],
            axis=-1,
        )
        # Transformed axes are computed with jnp so the jnp evaluation path
        # reproduces the node coordinates bit-for-bit.  A table may be loaded
        # while a caller is tracing (e.g. a jitted NLP callback resolving the
        # mission's surfaces), so every jnp construction step is forced to
        # evaluate eagerly: the table holds concrete arrays, never tracers.
        with jax.ensure_compile_time_eval():
            xt = np.asarray(_forward_jnp(jnp.asarray(x), x_transform), dtype=np.float64)
            yt = np.asarray(_forward_jnp(jnp.asarray(y), y_transform), dtype=np.float64)
        _validate_axis(f"{name} transformed x", xt, minimum=minimum)
        _validate_axis(f"{name} transformed y", yt, minimum=minimum)

        if method == "not_a_knot":
            Bx = not_a_knot_cell_operator(xt)
            By = not_a_knot_cell_operator(yt)
            coeffs = np.einsum("iap,jbq,pqf->ijabf", Bx, By, Zt, optimize=True)
        else:
            coeffs = np.stack(
                [_pchip_cell_coefficients(xt, yt, Zt[..., k])
                 for k in range(Zt.shape[-1])],
                axis=-1,
            )
        coeffs = np.ascontiguousarray(coeffs, dtype=np.float64)
        with jax.ensure_compile_time_eval():
            jxt, jyt, jcoeffs = jnp.asarray(xt), jnp.asarray(yt), jnp.asarray(coeffs)
        return cls(
            name=str(name),
            field_names=names,
            field_transforms=transforms,
            x_transform=x_transform,
            y_transform=y_transform,
            method=method,
            x_nodes=x,
            y_nodes=y,
            node_values=Z,
            _xt=xt,
            _yt=yt,
            _coeffs=coeffs,
            _jxt=jxt,
            _jyt=jyt,
            _jcoeffs=jcoeffs,
        )

    # ------------------------------------------------------------ introspect
    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x_nodes.size), int(self.y_nodes.size))

    @property
    def x_bounds(self) -> tuple[float, float]:
        return (float(self.x_nodes[0]), float(self.x_nodes[-1]))

    @property
    def y_bounds(self) -> tuple[float, float]:
        return (float(self.y_nodes[0]), float(self.y_nodes[-1]))

    def field_index(self, name: str) -> int:
        try:
            return self.field_names.index(name)
        except ValueError:
            raise KeyError(
                f"{self.name}: no field {name!r}; available {self.field_names}"
            ) from None

    def node_field(self, name: str) -> np.ndarray:
        """Physical node values of one field, shape ``(m, n)`` (a copy)."""

        return np.array(self.node_values[..., self.field_index(name)])

    # ------------------------------------------------------------- jnp core
    def _scalar_transformed(self, x: Array, y: Array, k: int | None = None) -> Array:
        """Transformed fields at one point; ``k`` selects a single field
        (its coefficient block is sliced before the contraction, so a
        one-field query does not evaluate the other ``F - 1`` fields)."""

        xg, yg = self._jxt, self._jyt
        C = self._jcoeffs if k is None else self._jcoeffs[..., k:k + 1]
        xt = _forward_jnp(x, self.x_transform)
        yt = _forward_jnp(y, self.y_transform)
        # Clamp for finiteness only.  ``where`` keeps a unit derivative on
        # the closed box (``jnp.clip`` would halve it exactly at an edge).
        xc = jnp.where(xt < xg[0], xg[0], jnp.where(xt > xg[-1], xg[-1], xt))
        yc = jnp.where(yt < yg[0], yg[0], jnp.where(yt > yg[-1], yg[-1], yt))
        i = jax.lax.stop_gradient(
            jnp.clip(jnp.searchsorted(xg, xc, side="right") - 1, 0, xg.size - 2)
        )
        j = jax.lax.stop_gradient(
            jnp.clip(jnp.searchsorted(yg, yc, side="right") - 1, 0, yg.size - 2)
        )
        s = (xc - xg[i]) / (xg[i + 1] - xg[i])
        u = (yc - yg[j]) / (yg[j + 1] - yg[j])
        ps = jnp.stack([jnp.ones_like(s), s, s * s, s * s * s])
        pu = jnp.stack([jnp.ones_like(u), u, u * u, u * u * u])
        return jnp.einsum("a,b,abf->f", ps, pu, C[i, j])

    def _scalar_physical(self, x: Array, y: Array) -> Array:
        raw = self._scalar_transformed(x, y)
        return jnp.stack([
            _inverse_jnp(raw[k], kind) for k, kind in enumerate(self.field_transforms)
        ])

    def call_transformed(self, x: Array, y: Array) -> Array:
        """Fields in their stored (transformed) space; shape ``x.shape+(F,)``."""

        x = jnp.asarray(x, dtype=jnp.float64)
        y = jnp.asarray(y, dtype=jnp.float64)
        return jnp.vectorize(self._scalar_transformed, signature="(),()->(f)")(x, y)

    def __call__(self, x: Array, y: Array) -> Array:
        """All fields in physical units, stacked last: ``x.shape + (F,)``.

        Broadcasts over array ``x``/``y``; jit/grad/vmap safe.  Out-of-box
        queries are clamped (finite, zero gradient outside); use
        :meth:`margin` to constrain membership.
        """

        x = jnp.asarray(x, dtype=jnp.float64)
        y = jnp.asarray(y, dtype=jnp.float64)
        return jnp.vectorize(self._scalar_physical, signature="(),()->(f)")(x, y)

    def field(self, name: str, x: Array, y: Array) -> Array:
        """One field in physical units (inverse transform applied)."""

        k = self.field_index(name)
        kind = self.field_transforms[k]
        x = jnp.asarray(x, dtype=jnp.float64)
        y = jnp.asarray(y, dtype=jnp.float64)

        def scalar(xs, ys):
            return _inverse_jnp(self._scalar_transformed(xs, ys, k)[0], kind)

        return jnp.vectorize(scalar)(x, y)

    # ---------------------------------------------------------- domain (jnp)
    def _normalized_margins_jnp(self, x: Array, y: Array) -> Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        y = jnp.asarray(y, dtype=jnp.float64)
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        xspan = float(self._xt[-1] - self._xt[0])
        yspan = float(self._yt[-1] - self._yt[0])
        tiny = jnp.finfo(jnp.float64).tiny

        def pair(v, lo, hi, kind, span):
            if kind == "log":
                # Ratio form: exactly zero at either edge (log(1) == 0).
                v = jnp.maximum(v, tiny)
                return jnp.log(v / lo) / span, jnp.log(hi / v) / span
            return (v - lo) / span, (hi - v) / span

        xl, xh = pair(x, x0, x1, self.x_transform, xspan)
        yl, yh = pair(y, y0, y1, self.y_transform, yspan)
        return jnp.stack(jnp.broadcast_arrays(xl, xh, yl, yh), axis=-1)

    def margin(self, x: Array, y: Array) -> Array:
        """Exact min normalized signed distance to the box (transformed axes).

        ``>= 0`` inside, exactly ``0`` on an edge, ``< 0`` outside.  Feed it to
        a hard ``margin >= 0`` model-validity constraint.
        """

        return jnp.min(self._normalized_margins_jnp(x, y), axis=-1)

    def violation(self, x: Array, y: Array) -> Array:
        """Four normalized components ``(x_low, x_high, y_low, y_high)``,
        positive outside the box (``= -margins``)."""

        return -self._normalized_margins_jnp(x, y)

    # ---------------------------------------------------------- host twin
    def _normalized_margins_host(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        xspan = float(self._xt[-1] - self._xt[0])
        yspan = float(self._yt[-1] - self._yt[0])
        tiny = np.finfo(np.float64).tiny

        def pair(v, lo, hi, kind, span):
            if kind == "log":
                v = np.maximum(v, tiny)
                return np.log(v / lo) / span, np.log(hi / v) / span
            return (v - lo) / span, (hi - v) / span

        xl, xh = pair(x, x0, x1, self.x_transform, xspan)
        yl, yh = pair(y, y0, y1, self.y_transform, yspan)
        return np.stack(np.broadcast_arrays(xl, xh, yl, yh), axis=-1)

    def margin_host(self, x, y) -> np.ndarray:
        return np.min(self._normalized_margins_host(x, y), axis=-1)

    def check_domain_host(self, x, y, *, context: str = "") -> None:
        """Raise :class:`PropertyDomainError` if any concrete query is outside."""

        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise PropertyDomainError(f"{self.name} ({context}): query must be finite")
        margins = self.margin_host(x, y)
        bad = ~np.isfinite(margins) | (np.asarray(margins) < -HOST_DOMAIN_RTOL)
        if np.any(bad):
            xa = np.broadcast_to(np.asarray(x, dtype=float), np.shape(margins))
            ya = np.broadcast_to(np.asarray(y, dtype=float), np.shape(margins))
            k = int(np.argmin(np.asarray(margins).reshape(-1)))
            label = f" ({context})" if context else ""
            raise PropertyDomainError(
                f"{self.name}{label}: query (x={xa.reshape(-1)[k]:.9g}, "
                f"y={ya.reshape(-1)[k]:.9g}) lies outside the sampled table box "
                f"x in [{self.x_bounds[0]:.9g}, {self.x_bounds[1]:.9g}], "
                f"y in [{self.y_bounds[0]:.9g}, {self.y_bounds[1]:.9g}]; "
                "property tables are never extrapolated"
            )

    def evaluate_host_transformed(self, x, y) -> np.ndarray:
        """NumPy twin of :meth:`call_transformed` (no domain check)."""

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x, y = np.broadcast_arrays(x, y)
        xg, yg, C = self._xt, self._yt, self._coeffs
        if self.x_transform == "log":
            xt = np.log(np.maximum(x, np.finfo(np.float64).tiny))
        else:
            xt = x
        if self.y_transform == "log":
            yt = np.log(np.maximum(y, np.finfo(np.float64).tiny))
        else:
            yt = y
        xc = np.clip(xt, xg[0], xg[-1])
        yc = np.clip(yt, yg[0], yg[-1])
        i = np.clip(np.searchsorted(xg, xc, side="right") - 1, 0, xg.size - 2)
        j = np.clip(np.searchsorted(yg, yc, side="right") - 1, 0, yg.size - 2)
        s = (xc - xg[i]) / (xg[i + 1] - xg[i])
        u = (yc - yg[j]) / (yg[j + 1] - yg[j])
        ps = np.stack([np.ones_like(s), s, s * s, s * s * s], axis=-1)
        pu = np.stack([np.ones_like(u), u, u * u, u * u * u], axis=-1)
        return np.einsum("...a,...b,...abf->...f", ps, pu, C[i, j])

    def evaluate_host(self, x, y, *, check_domain: bool = True,
                      context: str = "") -> np.ndarray:
        """NumPy twin of :meth:`__call__`: physical fields, ``shape+(F,)``.

        Raises :class:`PropertyDomainError` for a query outside the box unless
        ``check_domain=False`` (then the value is the clamped one).
        """

        if check_domain:
            self.check_domain_host(x, y, context=context)
        raw = self.evaluate_host_transformed(x, y)
        out = np.empty_like(raw)
        for k, kind in enumerate(self.field_transforms):
            out[..., k] = _inverse_np(raw[..., k], kind)
        return out

    def field_host(self, name: str, x, y, *, check_domain: bool = True,
                   context: str = "") -> np.ndarray:
        k = self.field_index(name)
        return self.evaluate_host(x, y, check_domain=check_domain,
                                  context=context)[..., k]

    # ------------------------------------------------------------ identity
    def fingerprint_arrays(self) -> dict[str, np.ndarray]:
        """Every array that defines the evaluator (for content hashing)."""

        return {
            "x_nodes": np.ascontiguousarray(self.x_nodes, dtype="<f8"),
            "y_nodes": np.ascontiguousarray(self.y_nodes, dtype="<f8"),
            "x_nodes_transformed": np.ascontiguousarray(self._xt, dtype="<f8"),
            "y_nodes_transformed": np.ascontiguousarray(self._yt, dtype="<f8"),
            "node_values": np.ascontiguousarray(self.node_values, dtype="<f8"),
            "coefficients": np.ascontiguousarray(self._coeffs, dtype="<f8"),
        }

    def identity(self) -> dict[str, object]:
        """Non-array identity (names, transforms, method, version)."""

        return {
            "spline_table_version": SPLINE_TABLE_VERSION,
            "name": self.name,
            "field_names": list(self.field_names),
            "field_transforms": list(self.field_transforms),
            "x_transform": self.x_transform,
            "y_transform": self.y_transform,
            "method": self.method,
        }

    def content_digest(self) -> str:
        """SHA-256 over :meth:`identity` and :meth:`fingerprint_arrays`."""

        digest = hashlib.sha256()
        digest.update(b"lrekit.TensorSpline2D.v1\0")
        digest.update(json.dumps(self.identity(), sort_keys=True,
                                 separators=(",", ":")).encode("utf-8"))
        for key, array in self.fingerprint_arrays().items():
            digest.update(key.encode("ascii") + b"\0")
            digest.update(json.dumps(array.shape).encode("ascii") + b"\0")
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()


__all__ = [
    "HOST_DOMAIN_RTOL",
    "METHODS",
    "PropertyDomainError",
    "SPLINE_TABLE_VERSION",
    "TRANSFORMS",
    "TensorSpline2D",
    "fritsch_carlson_slopes",
    "not_a_knot_cell_operator",
]
