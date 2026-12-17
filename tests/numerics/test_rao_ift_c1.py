"""IBR-53 round 2 / S9 (b): the C1 D placement in the JAX fixed-end shooting.

``rao_ift.bd_c1_locate`` ports ``nasa.calc_mdot_bd_c1`` (cubic Hermites in
BD arc length for D's state and the wall-side mass) onto the padded in-graph
BD row, with the bracket found in-graph, so ``z = (theta_B, f_D)`` (global
arc fraction) has no kink when D crosses a BD node.  Pinned here: host
parity <= 1e-12 at and between nodes, JAX derivative == host slope across a
node, the static option threads through the shooting, and (slow) the C1
implicit derivatives agree with central differences at three designs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import lrekit.components.nozzle.solvers.nasa as nasa
import lrekit.components.nozzle.solvers.variational as rv
from lrekit.numerics.jax import rao_ift
from lrekit.numerics.jax.moc_kernel import KernelRow

RT = 0.02
GAMMA = 1.24
N_PAD = 7          # axis-state padding beyond the valid prefix (as the march)
PARITY_TOL = 1.0e-12
FD_REL_TOL = 1.0e-4   # same as tests/numerics/test_rao_ift.py
H_EPS_REL = 1.0e-3
H_LPCT = 0.05
# f_D (reported as "t_D" under c1) is D's global BD arc fraction s_D / total.
# The total arc length runs over the near-axis nodes of the final clamped row
# (module docstring Round 3 of rao_ift), so f_D(p) is only piecewise smooth
# while the physical D (x_D) is smooth.  At eps 4.524 / gamma 1.24 the central
# difference of f_D converges to the implicit derivative as the step shrinks
# (eps: 1.09e-2, 2.4e-3, 1.5e-4 at h, h/4, h/16; L: 2.9e-2, 3.5e-3, 1.2e-3,
# builds/ibr53/r2/solver3/dbg_c1_fd.py) with x_D at <= 8.9e-6 throughout.  So
# f_D is checked at the step h / 16 with this tolerance; every physical
# output keeps FD_REL_TOL at the full step.
F_D_STEP_DIVISOR = 16.0
F_D_FD_REL_TOL = 2.0e-3


@pytest.fixture(scope="module")
def host_bd():
    kernel = nasa.build_kernel(RT, 0.382 * RT, math.radians(28.0), GAMMA, 24,
                               Ru=1.5 * RT, dtheta_limit=math.radians(0.25))
    bd = list(kernel.bd)
    mf = nasa.calc_massflow_along_rrc(bd, GAMMA)
    arc = nasa._bd_arc_lengths(bd)
    return bd, mf, arc / arc[-1]


def _padded_row(bd):
    def col(f):
        v = [float(getattr(n, f)) for n in bd]
        return jnp.asarray(v + [v[-1]] * N_PAD, dtype=jnp.float64)
    mu = jnp.arcsin(1.0 / jnp.maximum(col("M"), 1.000001))
    return KernelRow(x=col("x"), r=col("r"), theta=col("theta"),
                     nu=jnp.zeros_like(mu), mu=mu, M=col("M"))


def _locate(row, f, n_valid):
    head = rao_ift.bd_wall_side_massflow(row, GAMMA)
    return rao_ift.bd_c1_locate(row, head, jnp.float64(f), jnp.int64(n_valid), GAMMA)


def test_c1_locator_matches_the_host_rule(host_bd):
    bd, mf, frac = host_bd
    row = _padded_row(bd)
    n = len(bd)
    fracs = [float(frac[j]) for j in (1, 2, 9, 30, n // 2, n - 2)]
    fracs += [float(0.5 * (frac[j] + frac[j + 1])) for j in (0, 4, 17, 40, n - 2)]
    fracs += [0.0, 1.0, 0.0123, 0.777]
    for f in fracs:
        m_h, D_h, i_h, ratio_h = nasa.calc_mdot_bd_c1(bd, mf, f)
        xD, rD, MD, thD, mass, i, ratio = _locate(row, f, n)
        if int(i) == i_h:
            assert float(ratio) == pytest.approx(ratio_h, abs=PARITY_TOL)
        else:
            # Exactly at a node the in-graph cumsum and the host's running
            # sum may round to opposite brackets (one ulp); the node value
            # is the same from both sides (C0), checked below.
            assert abs(int(i) - i_h) == 1
            assert {round(float(ratio)), round(ratio_h)} == {0, 1}
            assert min(abs(float(ratio) - round(float(ratio))),
                       abs(ratio_h - round(ratio_h))) <= 1e-9
        assert float(xD) == pytest.approx(D_h.x, abs=PARITY_TOL * RT)
        assert float(rD) == pytest.approx(D_h.r, abs=PARITY_TOL * RT)
        assert float(MD) == pytest.approx(D_h.M, abs=PARITY_TOL)
        assert float(thD) == pytest.approx(D_h.theta, abs=PARITY_TOL)
        assert float(mass) == pytest.approx(m_h, rel=PARITY_TOL, abs=1e-18)


@pytest.mark.parametrize("j", [5, 30, 60])
def test_jax_slope_in_f_is_continuous_and_equals_the_host_slope(host_bd, j):
    bd, mf, frac = host_bd
    row = _padded_row(bd)
    n = len(bd)
    f0 = float(frac[j])

    def theta_of(f):
        return _locate(row, f, n)[3]

    def mass_of(f):
        return _locate(row, f, n)[4]

    h = 1e-7
    for fn, host_q in ((theta_of, lambda m, D: D.theta), (mass_of, lambda m, D: m)):
        g_left = float(jax.grad(fn)(jnp.float64(f0 - 1e-9)))
        g_right = float(jax.grad(fn)(jnp.float64(f0 + 1e-9)))
        hp = nasa.calc_mdot_bd_c1(bd, mf, f0 + h)
        hm = nasa.calc_mdot_bd_c1(bd, mf, f0 - h)
        fd = (host_q(hp[0], hp[1]) - host_q(hm[0], hm[1])) / (2 * h)
        scale = max(abs(fd), 1e-30)
        assert abs(g_right - g_left) <= 1e-5 * scale
        assert abs(g_left - fd) <= 1e-4 * scale


def test_static_option_validation_and_minimum_length_refusal():
    with pytest.raises(ValueError):
        rao_ift._state_core(
            jnp.zeros(2), jnp.zeros(2), None, None, 0, 1.0, 1.0, 1.4, 1,
            n_rows=0, n_de=4, dtheta_limit=0.0, final_row_only=True,
            bd_interpolation="cubic")
    static = rao_ift.ShootingStatic(
        start_line=None, Rt=RT, Rd=0.382 * RT, gamma=GAMMA, n_rows=1,
        dtheta_limit=0.01, seg=1, n_de=4, bd_interpolation="c1")
    with pytest.raises(ValueError):
        rao_ift.make_minimum_length_fn(static)
    assert rao_ift.BD_INTERPOLATION_MODES == nasa.BD_INTERPOLATION_MODES


def _host_c1(eps, lpct, gamma):
    cfg = rv.RaoSolverConfig(Rt=RT, epsilon=eps, gamma=gamma, pa_over_p0=0.0,
                             length_pct=lpct, n_control=10, n_kernel=10)
    topo, kernel = nasa.set_theta_b(
        RT, eps, lpct, gamma, 0.0, n_kernel=cfg.n_kernel,
        n_de_points=rv.FIXED_END_SHOOTING_MIN_DE_POINTS,
        n_de_polish=rv.FIXED_END_SHOOTING_POLISH_DE_POINTS,
        starting_line_method=cfg.starting_line_method,
        L_target=rv._target_length(RT, eps, lpct),
        Ru=cfg.throat_upstream_radius_factor * RT,
        Rd=cfg.throat_downstream_radius_factor * RT,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
        mdot_tol=cfg.kernel_massflow_rel_tol, max_rrcs=cfg.kernel_max_rrcs,
        end_condition="fixed_end", max_iter=cfg.kernel_seed_max_iter,
        abs_tol=cfg.kernel_seed_abs_tol, bd_interpolation="c1",
    )
    return cfg, topo, kernel


@pytest.mark.slow
@pytest.mark.parametrize("eps,lpct,gamma", [
    (6.0, 70.0, 1.4), (15.0, 80.0, 1.4), (4.524, 80.0, 1.24),
])
def test_c1_implicit_derivatives_match_central_differences(eps, lpct, gamma):
    """Central differences of the JAX root (H_EPS_REL * eps, H_LPCT) vs the
    C1 implicit derivatives, FD_REL_TOL relative for the physical outputs
    (f_D: see F_D_FD_REL_TOL).  Under "c1" the stencil may cross a BD node
    (no kink), so only the row window is checked."""
    cfg, topo, kernel = _host_c1(eps, lpct, gamma)
    sens = rao_ift.solve_shooting(
        kernel, topo, epsilon=eps, length_pct=lpct, Rt=RT,
        Rd=cfg.throat_downstream_radius_factor * RT, gamma=gamma,
        dtheta_limit=cfg.kernel_dtheta_limit_rad, bd_interpolation="c1",
    )
    assert sens.bd_interpolation == "c1"
    assert np.max(np.abs(sens.residual)) < 1e-12
    assert sens.derivatives_valid, sens.derivative_refusal_reasons
    assert abs(math.degrees(sens.z[0] - sens.host_root[0])) < 5e-3
    assert "segment" not in {sens.topology_margin_p[k]["binding_plus"]
                             for k in ("epsilon", "length_pct")}
    outputs = rao_ift.make_outputs_fn(sens.static)
    z0 = jnp.asarray(sens.z)
    rows0 = sens.theta_b_window["final_row_index"]
    for j, h in ((0, H_EPS_REL * eps), (1, H_LPCT)):
        pp = np.array([eps, lpct], dtype=float)
        pm = pp.copy()
        pp[j] += h
        pm[j] -= h
        op = np.asarray(outputs(jnp.asarray(pp), z0))
        om = np.asarray(outputs(jnp.asarray(pm), z0))
        for o in (op, om):
            assert rao_ift.theta_b_row_window(sens.static, float(o[0]))["final_row_index"] == rows0
        fd = (op - om) / (2.0 * h)
        ift = np.array([sens.d_outputs_d_p[k][j] for k in rao_ift.OUTPUT_NAMES])
        rel = np.abs(ift - fd) / np.maximum(np.abs(fd), 1e-12)
        i_f = rao_ift.OUTPUT_NAMES.index("t_D")
        physical = np.delete(rel, i_f)
        assert physical.max() <= FD_REL_TOL, (rao_ift.OUTPUT_NAMES, ift, fd, rel)
        hf = h / F_D_STEP_DIVISOR
        pp = np.array([eps, lpct], dtype=float)
        pm = pp.copy()
        pp[j] += hf
        pm[j] -= hf
        fd_f = (float(np.asarray(outputs(jnp.asarray(pp), z0))[i_f])
                - float(np.asarray(outputs(jnp.asarray(pm), z0))[i_f])) / (2.0 * hf)
        rel_f = abs(ift[i_f] - fd_f) / max(abs(fd_f), 1e-12)
        assert rel_f <= F_D_FD_REL_TOL, (j, ift[i_f], fd_f, rel_f)
