"""IBR-53 W2 (S5): C1 D placement along BD for the fixed-end shooting.

``nasa.calc_mdot_bd_grid`` (the NASA rule, linear in BD arc length) makes
the fixed-end residuals C0 in the D arc fraction: their slopes jump when D
crosses a BD node, and the implicit theta_B/t_D derivatives jumped 0.4-2.8 %
there (round-1 handoff).  ``nasa.calc_mdot_bd_c1`` interpolates D's state and
the wall-side BD mass with cubic Hermites in arc length (node slopes: the
non-uniform three-point difference; mass slopes: the exact local annular
mass-flux density).  These tests pin: node values identical to the linear
rule; slope continuity of mass, state and the DE endpoint across a node
(linear jumps); second-order slope accuracy; the default and the
``rao_free`` path unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.nasa as nasa
import lrekit.components.nozzle.solvers.variational as rv

RT = 0.02
GAMMA = 1.24
FD_H = 1e-7     # one-sided arc-fraction step (absolute) for slope-jump probes


@pytest.fixture(scope="module")
def kernel():
    return nasa.build_kernel(RT, 0.382 * RT, math.radians(28.0), GAMMA, 24,
                             Ru=1.5 * RT, dtheta_limit=math.radians(0.25))


def _bd(kernel):
    bd = list(kernel.bd)
    mf = np.asarray(kernel.massflow[-1], dtype=float)
    arc = nasa._bd_arc_lengths(bd)
    return bd, mf, arc / arc[-1]


def test_c1_equals_linear_at_bd_nodes(kernel):
    bd, mf, frac = _bd(kernel)
    for j in (1, 5, 17, 40, len(bd) // 2):
        a = nasa.calc_mdot_bd_grid(bd, mf, float(frac[j]))
        b = nasa.calc_mdot_bd_c1(bd, mf, float(frac[j]))
        assert a[0] == pytest.approx(b[0], rel=0.0, abs=1e-15 * abs(a[0]) + 1e-18)
        for f in ("x", "r", "M", "theta"):
            assert getattr(a[1], f) == pytest.approx(getattr(b[1], f), abs=1e-14)
        assert a[2] == b[2]


def _one_sided(fn, f0, h=FD_H):
    left = (fn(f0) - fn(f0 - h)) / h
    right = (fn(f0 + h) - fn(f0)) / h
    return left, right


@pytest.mark.parametrize("j", [7, 30, 60])
def test_c1_slopes_are_continuous_across_a_node_linear_jumps(kernel, j):
    bd, mf, frac = _bd(kernel)
    f0 = float(frac[j])
    for quantity in ("mass", "theta", "M", "x"):
        def pick(rule, f, q=quantity):
            m, D, _, _ = rule(bd, mf, f)
            return m if q == "mass" else getattr(D, q)
        lin = _one_sided(lambda f: pick(nasa.calc_mdot_bd_grid, f), f0)
        c1 = _one_sided(lambda f: pick(nasa.calc_mdot_bd_c1, f), f0)
        scale = max(abs(c1[0]), abs(c1[1]))
        # C1: the one-sided slopes agree to the O(h) FD error.
        assert abs(c1[1] - c1[0]) <= 1e-3 * scale
        # The linear rule's slope jumps by far more (it is C0 only).
        assert abs(lin[1] - lin[0]) > 10.0 * abs(c1[1] - c1[0])


def test_c1_mass_slope_equals_the_local_mass_flux_density(kernel):
    bd, mf, frac = _bd(kernel)
    arc = nasa._bd_arc_lengths(bd)
    total = float(arc[-1])
    j = 25
    left, right = _one_sided(lambda f: nasa.calc_mdot_bd_c1(bd, mf, f)[0], float(frac[j]))
    xs = np.array([p.x for p in bd])
    rs = np.array([p.r for p in bd])
    dens = nasa.bd_c1_mass_density(bd, nasa.bd_c1_node_slopes(arc, xs),
                                   nasa.bd_c1_node_slopes(arc, rs))
    # d(wall-side mass)/d(fraction) = density * total arc length.
    assert 0.5 * (left + right) == pytest.approx(dens[j] * total, rel=1e-3)
    # And the node sums are the linear rule's trapezoid sums (consistency
    # of the density with the discrete mass increments to O(h^2)).
    seg_mass = (mf[0] - mf[j + 1]) - (mf[0] - mf[j])
    seg_len = float(arc[j + 1] - arc[j])
    assert seg_mass == pytest.approx(0.5 * (dens[j] + dens[j + 1]) * seg_len, rel=2e-2)


def test_node_slopes_are_second_order_on_a_nonuniform_grid():
    rng = np.random.default_rng(3)
    for n in (20, 40, 80):
        s = np.sort(rng.uniform(0.0, 1.0, n))
        s[0], s[-1] = 0.0, 1.0
        y = np.sin(3.0 * s) + s ** 3
        exact = 3.0 * np.cos(3.0 * s) + 3.0 * s ** 2
        err = np.max(np.abs(nasa.bd_c1_node_slopes(s, y) - exact))
        h = np.max(np.diff(s))
        assert err <= 30.0 * h * h


def test_de_endpoint_is_c1_in_the_d_fraction_with_c1_rule(kernel):
    """The fixed-end inner residual (DE endpoint radius) is C1 across a BD
    node with the C1 rule; with the linear rule its slope jumps."""
    bd, mf, frac = _bd(kernel)
    f0 = float(frac[20])

    def e_r(rule, f):
        m, D, _, _ = rule(bd, mf, f)
        de, _ = nasa.find_point_e(D, m, GAMMA, n_steps=48)
        return de[-1].r

    h = 1e-6
    lin = _one_sided(lambda f: e_r(nasa.calc_mdot_bd_grid, f), f0, h)
    c1 = _one_sided(lambda f: e_r(nasa.calc_mdot_bd_c1, f), f0, h)
    scale = max(abs(c1[0]), abs(c1[1]))
    assert abs(c1[1] - c1[0]) <= 2e-3 * scale
    assert abs(lin[1] - lin[0]) > 5.0 * abs(c1[1] - c1[0])


def test_calc_lrc_de_c1_option_is_fixed_end_only_and_close_to_linear(kernel):
    eps = 10.0
    L = rv._target_length(RT, eps, 80.0)
    Re = math.sqrt(eps) * RT
    kw = dict(x_E=L, r_E=Re, gamma=GAMMA, Rt=RT, epsilon=eps, n_points=48,
              end_condition="fixed_end")
    lin = nasa.calc_lrc_de(kernel, **kw)
    c1 = nasa.calc_lrc_de(kernel, **kw, bd_interpolation="c1")
    assert (lin.walk_diagnostics or {}).get("bd_interpolation") is None
    assert c1.walk_diagnostics["bd_interpolation"] == "c1"
    assert abs(c1.E.r / Re - 1.0) <= nasa.FIXED_END_INNER_ACCEPT_REL_TOL
    # Same bracket, nearby root: interpolation error, not a different branch.
    assert abs(c1.d_fraction - lin.d_fraction) < 1e-4
    with pytest.raises(ValueError):
        nasa.calc_lrc_de(kernel, x_E=L, r_E=Re, gamma=GAMMA, Rt=RT,
                         epsilon=eps, bd_interpolation="c1")
    with pytest.raises(ValueError):
        nasa.calc_lrc_de(kernel, **kw, bd_interpolation="spline")


def test_solver_config_default_is_linear_and_validates():
    assert rv.RaoSolverConfig(Rt=RT, epsilon=10.0).bd_interpolation == "linear"
    assert rv.RaoSolverConfig(Rt=RT, epsilon=10.0, bd_interpolation="c1").bd_interpolation == "c1"
    with pytest.raises(ValueError):
        rv.RaoSolverConfig(Rt=RT, epsilon=10.0, bd_interpolation="cubic")
    assert rv.BD_INTERPOLATION_MODES == nasa.BD_INTERPOLATION_MODES == ("linear", "c1")
