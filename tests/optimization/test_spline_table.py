"""Tests for the shared C2 tensor spline (lrekit.optimization.spline_table).

The reference spline is SciPy's FITPACK interpolating ``RectBivariateSpline``
with ``s=0`` (knots per not-a-knot), which is the same mathematical object as
the tensor not-a-knot spline built here.  ``RegularGridInterpolator(method=
"cubic")`` is *not* used as the reference: in SciPy 1.17 it differs from the
FITPACK s=0 interpolant by ~3e-5 on smooth data, so it is a different spline.
"""

from __future__ import annotations

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401  -- x64
import jax
import jax.numpy as jnp
from scipy.interpolate import RectBivariateSpline, make_interp_spline

from lrekit.optimization.spline_table import (
    PropertyDomainError,
    TensorSpline2D,
    not_a_knot_cell_operator,
)


def _grid():
    x = np.geomspace(1.0e6, 8.0e6, 11)
    y = np.linspace(1.6, 3.4, 13)
    X, Y = np.meshgrid(x, y, indexing="ij")
    a = 3000.0 + 400.0 * np.sin(Y) + 50.0 * np.log(X / 1.0e6) + 7.0 * Y * np.log(X / 1e6)
    b = 1.0e-4 * np.exp(0.2 * np.cos(Y)) * (X / 1.0e6) ** 0.05
    return x, y, a, b


def _table(method="not_a_knot"):
    x, y, a, b = _grid()
    return TensorSpline2D.build(
        x, y, {"a": a, "b": b}, x_transform="log",
        field_transforms={"b": "log"}, method=method, name="test",
    )


def _random_points(n, seed=7):
    rng = np.random.default_rng(seed)
    xq = np.exp(rng.uniform(np.log(1.0e6), np.log(8.0e6), n))
    yq = rng.uniform(1.6, 3.4, n)
    return xq, yq


def test_one_dimensional_operator_matches_scipy_not_a_knot():
    x = np.sort(np.random.default_rng(3).uniform(0.0, 2.0, 9))
    z = np.sin(3.0 * x) + x ** 2
    coeffs = not_a_knot_cell_operator(x) @ z
    xq = np.random.default_rng(4).uniform(x[0], x[-1], 50)
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    s = (xq - x[i]) / (x[i + 1] - x[i])
    mine = sum(coeffs[i, a] * s ** a for a in range(4))
    ref = make_interp_spline(x, z, k=3)(xq)
    assert np.max(np.abs(mine - ref)) <= 1.0e-12


def test_values_match_fitpack_interpolating_spline():
    x, y, a, b = _grid()
    t = _table()
    xq, yq = _random_points(200)
    lx = np.log(x)
    ref_a = RectBivariateSpline(lx, y, a, kx=3, ky=3, s=0).ev(np.log(xq), yq)
    ref_b = np.exp(RectBivariateSpline(lx, y, np.log(b), kx=3, ky=3, s=0)
                   .ev(np.log(xq), yq))
    got = np.asarray(t(xq, yq))
    assert np.max(np.abs(got[:, 0] - ref_a) / np.abs(ref_a)) <= 1.0e-12
    assert np.max(np.abs(got[:, 1] - ref_b) / np.abs(ref_b)) <= 1.0e-12


def test_reproduces_nodes_exactly():
    x, y, a, b = _grid()
    t = _table()
    X, Y = np.meshgrid(x, y, indexing="ij")
    got = t.evaluate_host(X, Y)
    assert np.max(np.abs(got[..., 0] - a) / np.abs(a)) <= 1.0e-13
    assert np.max(np.abs(got[..., 1] - b) / np.abs(b)) <= 1.0e-13


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_host_domain_rejects_nonfinite_batch_member(invalid):
    t = _table()
    with pytest.raises(PropertyDomainError):
        t.evaluate_host([2.0e6, invalid], 2.1)
    with pytest.raises(PropertyDomainError):
        t.evaluate_host(2.0e6, [2.1, invalid])


@pytest.mark.parametrize("method", ["not_a_knot", "pchip"])
def test_jax_gradient_matches_central_difference(method):
    t = _table(method)
    xq, yq = _random_points(8, seed=11)
    grad = jax.grad(lambda p, o: t.field("a", p, o), argnums=(0, 1))
    grad_b = jax.grad(lambda p, o: t.field("b", p, o), argnums=(0, 1))
    for k in range(xq.size):
        for name, g in (("a", grad), ("b", grad_b)):
            gx, gy = (float(v) for v in g(xq[k], yq[k]))
            hx = xq[k] * 1.0e-6
            hy = 1.0e-6
            fx = (t.field_host(name, xq[k] + hx, yq[k])
                  - t.field_host(name, xq[k] - hx, yq[k])) / (2.0 * hx)
            fy = (t.field_host(name, xq[k], yq[k] + hy)
                  - t.field_host(name, xq[k], yq[k] - hy)) / (2.0 * hy)
            assert gx == pytest.approx(float(fx), rel=1.0e-7)
            assert gy == pytest.approx(float(fy), rel=1.0e-7, abs=1e-12)


def _cell_derivatives(coeffs, s, u, ds, du):
    """d^ds/ds^ds d^du/du^du of the local polynomial at (s, u)."""

    total = np.zeros(coeffs.shape[-1])
    for a in range(ds, 4):
        fa = np.prod(range(a - ds + 1, a + 1)) if ds else 1.0
        for b in range(du, 4):
            fb = np.prod(range(b - du + 1, b + 1)) if du else 1.0
            total += coeffs[a, b] * fa * fb * s ** (a - ds) * u ** (b - du)
    return total


@pytest.mark.parametrize("method,order", [("not_a_knot", 2), ("pchip", 1)])
def test_continuity_across_interior_knots(method, order):
    """C2 (not-a-knot) / C1 (pchip) across every interior knot line."""

    t = _table(method)
    C = t._coeffs
    hx = np.diff(t._xt)
    hy = np.diff(t._yt)
    m1, n1 = C.shape[:2]
    worst = 0.0
    for u in (0.0, 0.31, 0.77):
        for i in range(m1 - 1):
            for j in range(n1):
                for d in range(order + 1):
                    left = _cell_derivatives(C[i, j], 1.0, u, d, 0) / hx[i] ** d
                    right = _cell_derivatives(C[i + 1, j], 0.0, u, d, 0) / hx[i + 1] ** d
                    scale = np.maximum(np.abs(left), 1.0)
                    worst = max(worst, float(np.max(np.abs(left - right) / scale)))
    for s in (0.0, 0.42, 0.9):
        for i in range(m1):
            for j in range(n1 - 1):
                for d in range(order + 1):
                    left = _cell_derivatives(C[i, j], s, 1.0, 0, d) / hy[j] ** d
                    right = _cell_derivatives(C[i, j + 1], s, 0.0, 0, d) / hy[j + 1] ** d
                    scale = np.maximum(np.abs(left), 1.0)
                    worst = max(worst, float(np.max(np.abs(left - right) / scale)))
    assert worst <= 1.0e-8


def test_jit_vmap_and_host_twin_agree():
    t = _table()
    xq, yq = _random_points(64, seed=5)
    eager = np.asarray(t(xq, yq))
    jitted = np.asarray(jax.jit(lambda p, o: t(p, o))(xq, yq))
    vmapped = np.asarray(jax.vmap(lambda p, o: t(p, o))(jnp.asarray(xq), jnp.asarray(yq)))
    host = t.evaluate_host(xq, yq)
    assert eager.dtype == np.float64
    np.testing.assert_allclose(jitted, eager, rtol=1e-14, atol=0)
    np.testing.assert_allclose(vmapped, eager, rtol=1e-14, atol=0)
    np.testing.assert_allclose(host, eager, rtol=1e-14, atol=0)
    single = np.asarray(t.field("b", xq[3], yq[3]))
    assert single.shape == ()
    assert float(single) == pytest.approx(eager[3, 1], rel=1e-14)


def test_margin_violation_and_host_refusal():
    t = _table()
    x0, x1 = t.x_bounds
    y0, y1 = t.y_bounds
    for xx, yy in ((x0, 2.0), (x1, 2.0), (2.0e6, y0), (2.0e6, y1), (x0, y1)):
        assert float(t.margin(xx, yy)) == 0.0
        assert float(t.margin_host(xx, yy)) == 0.0
        t.check_domain_host(xx, yy)            # on the edge is inside
    assert float(t.margin(2.0e6, 2.5)) > 0.0
    assert float(t.margin(0.5e6, 2.5)) < 0.0
    viol = np.asarray(t.violation(0.5e6, 3.6))
    assert viol.shape == (4,)
    assert viol[0] > 0.0 and viol[3] > 0.0 and viol[1] < 0.0 and viol[2] < 0.0
    with pytest.raises(PropertyDomainError):
        t.evaluate_host(0.5e6, 2.0)
    with pytest.raises(PropertyDomainError):
        t.field_host("a", 2.0e6, 3.5)
    # the traced path clamps (finite, never raises)
    clamped = np.asarray(t(0.5e6, 2.0))
    edge = np.asarray(t(x0, 2.0))
    np.testing.assert_allclose(clamped, edge, rtol=1e-15)
    g = jax.grad(lambda p: t.field("a", p, 2.0))(0.5e6)
    assert float(g) == 0.0
    # gradient of the margin is informative inside and outside
    gm = jax.grad(lambda p: t.margin(p, 2.5))(0.5e6)
    assert np.isfinite(float(gm)) and float(gm) > 0.0


def test_build_validation():
    x, y, a, _ = _grid()
    with pytest.raises(ValueError):
        TensorSpline2D.build(x[:3], y, {"a": a[:3]})
    with pytest.raises(ValueError):
        TensorSpline2D.build(x, y, {"a": -a}, field_transforms={"a": "log"})
    with pytest.raises(ValueError):
        TensorSpline2D.build(x, y, {"a": a}, method="cubic")
    with pytest.raises(KeyError):
        TensorSpline2D.build(x, y, {"a": a}).field_index("missing")
    t = TensorSpline2D.build(x, y, {"a": a})
    arrays = t.fingerprint_arrays()
    assert set(arrays) >= {"x_nodes", "y_nodes", "node_values", "coefficients"}
    assert len(t.content_digest()) == 64
    assert t.content_digest() == TensorSpline2D.build(x, y, {"a": a}).content_digest()


def test_pchip_slopes_match_scipy_pchip_interpolator():
    """The pchip fallback keeps the retired v1 Fritsch-Carlson limiter
    (parity with SciPy PchipInterpolator, moved here from the v1
    test_mdo_properties)."""

    from scipy.interpolate import PchipInterpolator

    from lrekit.optimization.spline_table import fritsch_carlson_slopes

    x = np.array([0.0, 0.7, 1.1, 2.4, 3.0, 4.5])
    y = np.array([1.0, 1.4, 1.5, 2.9, 3.0, 3.05])
    ref = PchipInterpolator(x, y).derivative()(x)
    np.testing.assert_allclose(fritsch_carlson_slopes(x, y), ref, rtol=1e-12, atol=1e-12)


def test_build_inside_a_jit_trace_holds_concrete_arrays():
    """A table may be loaded while a caller is tracing (a jitted NLP callback
    resolving the mission's surfaces).  The build must not capture tracers."""

    x, y, a, b = _grid()
    built = []

    @jax.jit
    def f(q):
        table = TensorSpline2D.build(x, y, {"a": a, "b": b}, x_transform="log",
                                     field_transforms={"b": "log"}, name="in-trace")
        built.append(table)
        return table.field("a", q, jnp.asarray(2.5))

    out = f(jnp.asarray(3.0e6))
    table = built[0]
    assert not isinstance(table._jcoeffs, jax.core.Tracer)
    assert not isinstance(table._jxt, jax.core.Tracer)
    ref = table.evaluate_host(3.0e6, 2.5)[0]
    assert float(out) == pytest.approx(float(ref), rel=1e-13)
