"""IBR-53 F7: implicit (custom_root) derivatives of the fixed-end Rao shooting.

The residual system is ``R(z; p) = 0`` with ``z = (theta_B, t_D)`` and
``p = (epsilon, length_pct)`` (see ``lrekit.numerics.jax.rao_ift``).  The
derivative check compares the implicit ``dz/dp`` (and the chained output
derivatives) with central finite differences of the re-converged root:

* steps: h_eps = 1e-3 * epsilon, h_L = 0.05 percentage points;
* acceptance: |IFT - FD| / |FD| <= 1e-4 for every output (measured maximum
  2.2e-5, x_D wrt L at eps 45/L90 -- the FD truncation error);
* topology: the kernel's final row index (active row count) and the BD
  segment holding D must be identical at p - h, p and p + h.  The check
  asserts it; a change would make the derivative one-sided and is never
  absorbed into the tolerance.

Round 3 (R2-P5): the residual sweeps only the clamped final kernel row
from the frozen row before it (exact inside the row window), the jitted
functions are module level with ``seg``, ``Rt``, ``Rd``, ``gamma`` and the
start line as traced arguments, and the BD parity gate covers the nodes the
residual depends on (``0..seg``).  The FD check now covers gamma 1.24 at
eps 4.524 and 6 / L80 (refused in round 2 by the full-row parity gate) and
the host root comes from the two-level shooting (scan n_de 48, polish 192)
used by the BVP seed.  Measured: IFT vs FD <= 4.3e-5 (h) / 1.1e-5 (h/2) at
L80/L70/L90 gamma 1.4 and <= 5e-6 at gamma 1.23/1.24; about 1 s per design
after one ~10-20 s compile per row bucket (builds/ibr53/r3/ift_b.log).
The multi-design FD check is marked slow; the parity tests are fast.

Round 4 (R3-P3, R3-P5):

* Rao's valid-region boundary (b - c = 0 at D; rao1999.pdf PDF p4) bounds
  the derivatives: ``derivatives_valid`` also requires the linear distance
  to it to exceed ``BOUNDARY_MIN_DISTANCE_RAD`` (30/L80 gamma 1.4, root
  0.17 deg from the boundary, is refused with reason ``boundary``).
* ``solve_minimum_length`` returns the boundary point itself (the
  boundary-limited minimum fixed-end length) with the DE integrated in a
  parameter that is regular at b - c = 0; its implicit d/d(epsilon) is
  checked against central differences of the re-converged root at eps 30,
  40, 50 (gamma 1.4): h = 2e-3 eps and h/2, acceptance 1e-4 relative,
  measured <= 1.2e-5 with O(h^2) decay (builds/ibr53/b3/lmin_probe*.json).
* Rows are allocated for the 44-deg bracket top, so every design shares
  one compile per (dtheta_limit, n_de, start-line length).

Round 5 (review): ``solve_shooting`` gates the derivatives on convergence of
the root system (residual at the returned root finite and <=
``ROOT_RESIDUAL_TOL``), because ``lax.custom_root`` differentiates wherever
Newton stopped; checked by direct construction (fast) and by forcing the
Newton loop to stop at the host root (slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.nasa as nasa
import lrekit.components.nozzle.solvers.variational as rv
from lrekit.numerics.jax import rao_ift

jax = pytest.importorskip("jax")
jnp = jax.numpy

FD_REL_TOL = 1.0e-4
H_EPS_REL = 1.0e-3
H_LPCT = 0.05


def _host(eps: float, lpct: float, gamma: float = 1.4):
    cfg = rv.RaoSolverConfig(Rt=0.020, epsilon=eps, gamma=gamma, pa_over_p0=0.0,
                             length_pct=lpct, n_control=10, n_kernel=10)
    Rt = cfg.Rt
    topo, kernel = nasa.set_theta_b(
        Rt, eps, lpct, gamma, 0.0, n_kernel=cfg.n_kernel,
        n_de_points=rv.FIXED_END_SHOOTING_MIN_DE_POINTS,
        n_de_polish=rv.FIXED_END_SHOOTING_POLISH_DE_POINTS,
        starting_line_method=cfg.starting_line_method,
        L_target=rv._target_length(Rt, eps, lpct),
        Ru=cfg.throat_upstream_radius_factor * Rt,
        Rd=cfg.throat_downstream_radius_factor * Rt,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
        mdot_tol=cfg.kernel_massflow_rel_tol, max_rrcs=cfg.kernel_max_rrcs,
        end_condition="fixed_end", max_iter=cfg.kernel_seed_max_iter,
        abs_tol=cfg.kernel_seed_abs_tol,
    )
    return cfg, topo, kernel


# ---------------------------------------------------------------------
#  Fast parity tests of the ported pieces
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def host_kernel():
    Rt = 0.02
    return nasa.build_kernel(Rt, 0.382 * Rt, math.radians(25.0), 1.4, 10,
                             Ru=1.5 * Rt)


def _row(nodes):
    from lrekit.numerics.jax.moc_kernel import KernelRow
    from lrekit.numerics.jax.primitives import mach_angle, prandtl_meyer

    M = jnp.asarray([float(n.M) for n in nodes])
    return KernelRow(
        x=jnp.asarray([float(n.x) for n in nodes]),
        r=jnp.asarray([float(n.r) for n in nodes]),
        theta=jnp.asarray([float(n.theta) for n in nodes]),
        nu=prandtl_meyer(M, 1.4), mu=mach_angle(M), M=M,
    )


def test_bd_massflow_matches_host_including_axis_padding(host_kernel):
    bd = host_kernel.bd
    ref = nasa.calc_massflow_along_rrc(bd, 1.4)
    row = _row(bd)
    # Pad with the axis state the way march_kernel does.
    pad = 7
    padded = type(row)(*[jnp.concatenate([f, jnp.full((pad,), f[-1])]) for f in row])
    got = np.asarray(rao_ift.bd_cumulative_massflow(padded, 1.4))
    np.testing.assert_allclose(got[:len(bd)], ref, rtol=1e-12, atol=1e-15)
    assert np.all(got[len(bd):] == 0.0)


def test_de_integration_matches_host_find_point_e(host_kernel):
    bd = host_kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, 1.4)
    m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, 0.15)
    status = {}
    de, m_de = nasa.find_point_e(D, m_bd, 1.4, n_steps=400, max_steps=2000,
                                 status=status)
    assert status["termination"] == "mass_closed"
    E = de[-1]
    xE, ME, thE, mass_j, min_bc, _ = rao_ift.integrate_de(
        jnp.float64(D.x), jnp.float64(D.r), jnp.float64(D.M),
        jnp.float64(D.theta), jnp.float64(E.r), 1.4, 512)
    # Host DE is adaptive (400 mass-capped steps), JAX is uniform in r.
    assert float(xE) == pytest.approx(E.x, rel=2e-5)
    assert float(ME) == pytest.approx(E.M, rel=2e-5)
    assert float(thE) == pytest.approx(E.theta, rel=2e-4)
    assert float(mass_j) == pytest.approx(m_de, rel=2e-5)
    assert float(min_bc) > 0.0


def test_wall_side_massflow_is_the_host_bd_mass_up_to_each_node(host_kernel):
    """mass_BD(D at node k) = mf[0] - mf[k] on the host; the in-graph
    wall-side sum depends on nodes 0..k only (R2-P5 parity scope)."""
    bd = host_kernel.bd
    ref = nasa.calc_massflow_along_rrc(bd, 1.4)
    got = np.asarray(rao_ift.bd_wall_side_massflow(_row(bd), 1.4))
    np.testing.assert_allclose(got, ref[0] - ref, rtol=1e-12, atol=1e-15)


def test_final_row_model_reproduces_the_full_march(host_kernel):
    """Inside the row window the BD is the clamped special row swept from
    the frozen row before it: same floating-point result as the full
    march, so the residual and its derivatives are unchanged."""
    from types import SimpleNamespace

    Rt = 0.02
    static, z = rao_ift.static_from_host(
        host_kernel, SimpleNamespace(d_fraction=0.15), Rt=Rt, Rd=0.382 * Rt,
        gamma=1.4)
    assert static.prev_row is not None
    full = rao_ift._full_march(static, float(z[0]))
    bd, axis_idx, _ = rao_ift._bd_final_row_jit(
        jnp.float64(z[0]), static.prev_row, jnp.int64(static.prev_axis_idx),
        jnp.float64(static.Rt), jnp.float64(static.Rd), jnp.float64(static.gamma))
    n = int(axis_idx) + 1
    assert n == int(full.bd_axis_idx) + 1 == len(host_kernel.bd)
    for f in ("x", "r", "M", "theta"):
        np.testing.assert_allclose(np.asarray(getattr(bd, f))[:n],
                                   np.asarray(getattr(full.bd, f))[:n],
                                   rtol=0.0, atol=rao_ift.FINAL_ROW_PARITY_TOL)


def test_fold_proximity_invalidates_the_derivatives():
    """d theta_B/dp ~ 1/s at the minimum-length fold: a root closer to the
    fold than FOLD_MIN_DISTANCE_RAD is refused even inside both windows."""
    base = dict(
        p=np.zeros(2), z=np.zeros(2), outputs={}, d_outputs_d_p={},
        residual=np.zeros(2), host_root=np.zeros(2), theta_b_window={},
        segment=3, inside_theta_b_window=True, inside_segment=True,
        min_b_minus_c=1.0, min_theta_DE=0.1, bd_parity_max_abs=0.0,
        b_minus_c_D=1.0, b_minus_c_D_slope=-1.0, boundary_distance_rad=1.0,
    )
    far = rao_ift.ShootingSensitivity(**base, reduced_slope=-2.0,
                                      reduced_slope_derivative=20.0,
                                      fold_distance_rad=0.1)
    near = rao_ift.ShootingSensitivity(
        **base, reduced_slope=-0.05, reduced_slope_derivative=20.0,
        fold_distance_rad=0.0025)
    flat = rao_ift.ShootingSensitivity(**base, reduced_slope=0.0,
                                       reduced_slope_derivative=20.0,
                                       fold_distance_rad=0.0)
    assert far.derivatives_valid
    assert not near.away_from_fold and not near.derivatives_valid
    assert not flat.derivatives_valid


def test_boundary_proximity_invalidates_the_derivatives():
    """R3-P3 (1): the minimum fixed-end length is boundary-limited (b - c
    at D -> 0, Rao 1999 PDF p4), so a root closer than
    BOUNDARY_MIN_DISTANCE_RAD to that boundary is refused with reason
    'boundary' even when the quadratic fold model sees no fold."""
    base = dict(
        p=np.zeros(2), z=np.zeros(2), outputs={}, d_outputs_d_p={},
        residual=np.zeros(2), host_root=np.zeros(2), theta_b_window={},
        segment=3, inside_theta_b_window=True, inside_segment=True,
        min_b_minus_c=0.5, min_theta_DE=0.1, bd_parity_max_abs=0.0,
        reduced_slope=-2.0, reduced_slope_derivative=0.0,
        fold_distance_rad=math.inf, b_minus_c_D=0.5,
    )
    d = rao_ift.BOUNDARY_MIN_DISTANCE_RAD
    far = rao_ift.ShootingSensitivity(**base, b_minus_c_D_slope=-0.5 / (2.0 * d),
                                      boundary_distance_rad=2.0 * d)
    near = rao_ift.ShootingSensitivity(**base, b_minus_c_D_slope=-0.5 / (0.5 * d),
                                       boundary_distance_rad=0.5 * d)
    assert far.derivatives_valid and far.derivative_refusal_reasons == ()
    assert not near.derivatives_valid
    assert near.derivative_refusal_reasons == ("boundary",)
    on = rao_ift.ShootingSensitivity(**{**base, "b_minus_c_D": 0.0},
                                     b_minus_c_D_slope=-1.0, boundary_distance_rad=0.0)
    assert "boundary" in on.derivative_refusal_reasons


def test_unconverged_root_refuses_the_derivatives():
    """Round-4 review: ``lax.custom_root`` differentiates wherever Newton
    stopped, so a finite but unconverged residual at the returned root must
    refuse the derivatives (reason ``not_converged``), as
    ``solve_minimum_length`` already does, even inside every window."""
    base = dict(
        p=np.zeros(2), z=np.zeros(2), outputs={}, d_outputs_d_p={},
        host_root=np.zeros(2), theta_b_window={},
        segment=3, inside_theta_b_window=True, inside_segment=True,
        min_b_minus_c=1.0, min_theta_DE=0.1, bd_parity_max_abs=0.0,
        reduced_slope=-2.0, reduced_slope_derivative=0.0,
        fold_distance_rad=math.inf, b_minus_c_D=1.0, b_minus_c_D_slope=-1.0,
        boundary_distance_rad=1.0,
    )
    tol = rao_ift.ROOT_RESIDUAL_TOL
    ok = rao_ift.ShootingSensitivity(**base, residual=np.array([0.5 * tol, -0.5 * tol]))
    assert ok.converged and ok.derivatives_valid
    for bad in (np.array([2.0 * tol, 0.0]), np.array([0.0, math.nan]),
                np.array([math.inf, 0.0])):
        sens = rao_ift.ShootingSensitivity(**base, residual=bad)
        assert not sens.converged
        assert sens.derivative_refusal_reasons == ("not_converged",)
        assert not sens.derivatives_valid


def test_row_allocation_matches_the_host_bracket_top():
    """R3-P5: rows are allocated for the largest theta_B the host fixed-end
    shooting can return, so one compile serves every design."""
    assert rao_ift.ROW_ALLOCATION_THETA_B_MAX_DEG == nasa.FIXED_END_THETA_B_MAX_DEG


def test_sigma_de_matches_r_de_away_from_the_boundary(host_kernel):
    """The regular-parameter DE (dr/dsigma = r sin(theta+mu)(b-c)) is the
    same characteristic ODE as NASA Deriv in r wherever b - c > 0.  From a
    D with b - c >> 0, with sigma_E closed on r_E = Re, both at 256 steps
    reproduce a 4096-step r-parametrised reference: x_E, M_E, theta_E to
    1e-9 relative (measured: sigma 1e-11, r 2e-8), the trapezoidal DE mass
    to 1e-5 (measured 4e-6 for both; O(h^2))."""
    bd = host_kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, 1.4)
    m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, 0.15)
    status = {}
    de, _ = nasa.find_point_e(D, m_bd, 1.4, n_steps=192, status=status)
    assert status["termination"] == "mass_closed"
    assert nasa._b_minus_c(D.M, D.theta, 1.4) > 1.0
    Re = float(de[-1].r)
    args = (jnp.float64(D.x), jnp.float64(D.r), jnp.float64(D.M), jnp.float64(D.theta))
    ref = rao_ift.integrate_de(*args, jnp.float64(Re), 1.4, 4096)
    sig = rao_ift._sigma_from_host_de(de, 1.4)

    def r_err(sv):
        return float(rao_ift.integrate_de_sigma(*args, jnp.float64(sv), 1.4, 256)[1]) - Re

    s0, s1 = sig, 1.01 * sig
    f0, f1 = r_err(s0), r_err(s1)
    for _ in range(40):
        if f1 == f0 or abs(f1) < 1e-16:
            break
        s0, f0, s1 = s1, f1, s1 - f1 * (s1 - s0) / (f1 - f0)
        f1 = r_err(s1)
    assert abs(f1) <= 1e-14
    got = rao_ift.integrate_de_sigma(*args, jnp.float64(s1), 1.4, 256)
    for got_v, ref_v in ((got[0], ref[0]), (got[2], ref[1]), (got[3], ref[2])):
        assert float(got_v) == pytest.approx(float(ref_v), rel=1e-9)
    assert float(got[4]) == pytest.approx(float(ref[3]), rel=1e-5)
    assert float(got[5]) > 0.0 and float(got[6]) > 0.0


def test_sigma_de_is_regular_on_the_valid_region_boundary():
    """At b - c = 0 NASA Deriv's d(M, theta)/dr is singular (denominator
    r sin(theta+mu)(b-c), rao1999.pdf PDF p4); the sigma form is not:
    starting exactly on the boundary, dr/dsigma = 0, the end state and its
    Jacobian in the start state are finite, and r grows past D once theta
    turns (b - c > 0 after D)."""
    gamma, M = 1.4, 3.0
    m2 = M * M
    c = (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0
    theta = math.atan(2.0 * (m2 - 1.0) ** 1.5 / c)
    assert abs(float(rao_ift._b_minus_c(jnp.float64(M), jnp.float64(theta), gamma))) < 1e-9
    dx, dr, dM, dth = rao_ift._de_sigma_rhs(0.0, jnp.float64(1.0), jnp.float64(M),
                                            jnp.float64(theta), gamma)
    assert abs(float(dr)) < 1e-9 and abs(float(dx)) < 1e-9
    assert float(dth) < 0.0          # theta falls along DE: b - c turns positive

    def end(z0):
        return jnp.stack(rao_ift.integrate_de_sigma(
            jnp.float64(0.0), jnp.float64(1.0), z0[0], z0[1], jnp.float64(0.02), gamma, 64)[:5])

    z0 = jnp.asarray([M, theta])
    out = np.asarray(end(z0))
    jac = np.asarray(jax.jacfwd(end)(z0))
    assert np.all(np.isfinite(out)) and np.all(np.isfinite(jac))
    assert out[1] > 1.0
    assert float(rao_ift.integrate_de_sigma(
        jnp.float64(0.0), jnp.float64(1.0), z0[0], z0[1], jnp.float64(0.02), gamma, 64)[5]) > 0.0


def test_target_length_matches_variational_definition():
    for eps, lpct in ((6.0, 70.0), (45.0, 90.0)):
        assert float(rao_ift.target_length(0.02, eps, lpct)) == pytest.approx(
            rv._target_length(0.02, eps, lpct), rel=1e-15)


# ---------------------------------------------------------------------
#  IFT vs central finite differences (slow: one jit compile per design)
# ---------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("eps,lpct,gamma", [
    (6.0, 70.0, 1.4), (15.0, 80.0, 1.4), (45.0, 90.0, 1.4),
    # Refused in round 2 (full-row BD parity 5e-4 / 4e-3 near the axis,
    # outside the nodes the residual depends on).
    (4.524, 80.0, 1.24), (6.0, 80.0, 1.24),
])
def test_implicit_derivatives_match_central_differences(eps, lpct, gamma):
    cfg, topo, kernel = _host(eps, lpct, gamma)
    assert kernel.theta_b_seed_report["parameter_criterion_met"] is True
    sens = rao_ift.solve_shooting(
        kernel, topo, epsilon=eps, length_pct=lpct, Rt=cfg.Rt,
        Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=cfg.gamma,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
    )
    # Converged residual system, in-graph BD == host BD, physically valid DE.
    assert np.max(np.abs(sens.residual)) < 1e-12
    assert sens.bd_parity_max_abs < 1e-7
    assert sens.min_b_minus_c > 0.0
    assert sens.final_row_model
    assert sens.fold_distance_rad > rao_ift.FOLD_MIN_DISTANCE_RAD
    assert sens.boundary_distance_rad > rao_ift.BOUNDARY_MIN_DISTANCE_RAD
    assert sens.derivatives_valid
    # The JAX root (256 uniform RK4 steps) and the host root (adaptive DE)
    # describe the same solution to well under a hundredth of a degree.
    assert abs(math.degrees(sens.z[0] - sens.host_root[0])) < 5e-3

    # The FD stencils below stay inside the predicted topology margins.
    margins = sens.topology_margin_p
    assert min(margins["epsilon"]["plus"], margins["epsilon"]["minus"]) > H_EPS_REL * eps
    assert min(margins["length_pct"]["plus"], margins["length_pct"]["minus"]) > H_LPCT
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
        # Explicit topology check: same active rows, same BD segment.
        for o in (op, om):
            w = rao_ift.theta_b_row_window(sens.static, float(o[0]))
            assert w["final_row_index"] == rows0
            assert 0.0 < float(o[1]) < 1.0
        fd = (op - om) / (2.0 * h)
        ift = np.array([sens.d_outputs_d_p[k][j] for k in rao_ift.OUTPUT_NAMES])
        rel = np.abs(ift - fd) / np.maximum(np.abs(fd), 1e-12)
        assert rel.max() <= FD_REL_TOL, (rao_ift.OUTPUT_NAMES, ift, fd, rel)


@pytest.mark.slow
def test_designs_in_one_row_bucket_share_one_compile():
    """R2-P5: seg, Rt, Rd, gamma and the start line are traced arguments and
    n_rows is bucketed, so two designs in the same bucket (and with the same
    start-line length) reuse one compiled root/Jacobian."""
    sizes = []
    statics = []
    for eps, lpct in ((15.0, 80.0), (25.0, 80.0)):
        cfg, topo, kernel = _host(eps, lpct)
        sens = rao_ift.solve_shooting(
            kernel, topo, epsilon=eps, length_pct=lpct, Rt=cfg.Rt,
            Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=cfg.gamma,
            dtheta_limit=cfg.kernel_dtheta_limit_rad,
        )
        statics.append(sens.static)
        sizes.append((rao_ift._root_jit._cache_size(),
                      rao_ift._outputs_and_jacobian_jit._cache_size()))
    assert statics[0].n_rows == statics[1].n_rows
    assert statics[0].seg != statics[1].seg
    assert sizes[1] == sizes[0]


@pytest.mark.slow
def test_root_next_to_the_valid_region_boundary_refuses_derivatives():
    """30/L80 gamma 1.4 has a fixed-end root (theta_B 30.175 deg) about
    0.17 deg below Rao's valid-region boundary (b - c = 0 at D, boundary
    ~30.345 deg from solve_minimum_length): the derivatives are refused with
    reason 'boundary' (R3-P3 (1); Opus A round 3: host FD error 0.17-1.5
    there)."""
    cfg, topo, kernel = _host(30.0, 80.0, 1.4)
    sens = rao_ift.solve_shooting(
        kernel, topo, epsilon=30.0, length_pct=80.0, Rt=cfg.Rt,
        Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=1.4,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
    )
    assert np.max(np.abs(sens.residual)) < 1e-12
    assert sens.b_minus_c_D > 0.0 and sens.b_minus_c_D_slope < 0.0
    assert sens.boundary_distance_rad < rao_ift.BOUNDARY_MIN_DISTANCE_RAD
    assert not sens.derivatives_valid
    assert "boundary" in sens.derivative_refusal_reasons


@pytest.mark.slow
def test_newton_stopped_before_convergence_refuses_the_derivatives(monkeypatch):
    """Round-4 review: force the Newton loop under ``lax.custom_root`` to
    stop at the host root (NEWTON_MAX_ITER = 0; the root function is
    re-traced through a fresh jit wrapper, because the iteration cap is read
    at trace time).  The JAX residual at the host root is finite but not
    converged (host and JAX DE discretisations differ), the derivatives
    are still finite, and ``solve_shooting`` must refuse them with
    ``not_converged``."""
    cfg, topo, kernel = _host(15.0, 80.0, 1.4)

    def fresh_root(*args, **kwargs):
        return rao_ift._root_core(*args, **kwargs)

    monkeypatch.setattr(rao_ift, "NEWTON_MAX_ITER", 0)
    monkeypatch.setattr(rao_ift, "_root_jit",
                        jax.jit(fresh_root, static_argnames=rao_ift._STATIC))
    sens = rao_ift.solve_shooting(
        kernel, topo, epsilon=15.0, length_pct=80.0, Rt=cfg.Rt,
        Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=cfg.gamma,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
    )
    np.testing.assert_array_equal(sens.z, sens.host_root)   # no Newton step taken
    assert np.all(np.isfinite(sens.residual))
    assert np.max(np.abs(sens.residual)) > rao_ift.ROOT_RESIDUAL_TOL
    assert not sens.converged
    assert "not_converged" in sens.derivative_refusal_reasons
    assert not sens.derivatives_valid


def _boundary_seed(eps: float, theta_deg: float, gamma: float = 1.4,
                   starting_line_method: str | None = None):
    """Host fixed-end topology at a valid theta_B just below the boundary
    (the last valid probe of the round-3 FixedEndLengthInfeasible verdicts,
    builds/ibr53/a3/grid_g1.4.json)."""
    Rt = 0.020
    extra = {} if starting_line_method is None else {
        "starting_line_method": starting_line_method}
    cfg = rv.RaoSolverConfig(Rt=Rt, epsilon=eps, gamma=gamma, pa_over_p0=0.0,
                             length_pct=80.0, n_control=10, n_kernel=10, **extra)
    kernel = nasa.build_kernel(
        Rt, cfg.throat_downstream_radius_factor * Rt, math.radians(theta_deg), gamma, 10,
        starting_line_method=cfg.starting_line_method,
        Ru=cfg.throat_upstream_radius_factor * Rt,
        dtheta_limit=cfg.kernel_dtheta_limit_rad,
        mdot_tol=cfg.kernel_massflow_rel_tol, max_rrcs=cfg.kernel_max_rrcs)
    topo = nasa.calc_lrc_de(
        kernel, x_E=1.0, r_E=math.sqrt(eps) * Rt, gamma=gamma, Rt=Rt, epsilon=eps,
        pa_over_p0=0.0, n_points=rv.FIXED_END_SHOOTING_POLISH_DE_POINTS,
        end_condition="fixed_end")
    return cfg, kernel, topo


MINLEN_H_EPS_REL = 2.0e-3


@pytest.mark.slow
@pytest.mark.parametrize("eps,seed_deg", [(30.0, 30.32), (40.0, 30.528), (50.0, 30.666)])
def test_minimum_length_boundary_root_matches_central_differences(eps, seed_deg):
    """R3-P3 (2): the valid-region boundary point solves [R_mass, b - c at
    D, r_E - Re] = 0 with a regular DE; its minimum length and implicit
    d/d(epsilon) are checked against central differences of the
    re-converged root (h = 2e-3 eps and h/2, rel. tol. 1e-4, O(h^2) decay),
    inside one topology (same kernel row, same BD segment at eps +- h)."""
    cfg, kernel, topo = _boundary_seed(eps, seed_deg)
    sol = rao_ift.solve_minimum_length(
        kernel, topo, epsilon=eps, Rt=cfg.Rt,
        Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=1.4,
        dtheta_limit=cfg.kernel_dtheta_limit_rad)
    assert sol.converged and np.max(np.abs(sol.residual)) < 1e-12  # all dimensionless
    assert sol.derivatives_valid
    assert sol.boundary_limited          # x_E still falling at the boundary
    # The boundary lies just above the last valid host probe (< 0.05 deg).
    assert 0.0 < math.degrees(sol.z[0]) - seed_deg < 0.05
    # The round-3 verdicts at L80 / L70 are consistent with the boundary:
    # L80 is feasible exactly when the minimum length is below 80 %.
    assert (sol.length_pct < 80.0) == (eps <= 30.0)
    assert sol.length_pct > 70.0
    fn = rao_ift.make_minimum_length_fn(sol.static)
    z0 = jnp.asarray(sol.z)
    names = rao_ift.MINIMUM_LENGTH_OUTPUT_NAMES
    ift = np.array([sol.d_outputs_d_epsilon[k] for k in names])
    errs = []
    for h in (MINLEN_H_EPS_REL * eps, 0.5 * MINLEN_H_EPS_REL * eps):
        assert min(sol.topology_margin_epsilon["plus"],
                   sol.topology_margin_epsilon["minus"]) > h
        op = np.asarray(fn(jnp.asarray([eps + h]), z0))
        om = np.asarray(fn(jnp.asarray([eps - h]), z0))
        for o in (op, om):
            th = float(o[names.index("theta_B")])
            w = rao_ift.theta_b_row_window(sol.static, th)
            assert w["final_row_index"] == sol.theta_b_window["final_row_index"]
            assert 0.0 < float(o[names.index("t_D")]) < 1.0
        fd = (op - om) / (2.0 * h)
        rel = np.abs(ift - fd) / np.maximum(np.abs(fd), 1e-12)
        assert rel.max() <= FD_REL_TOL, (names, ift, fd, rel)
        errs.append(rel.max())
    # FD truncation, not an IFT error: halving h cuts the error (~4x).
    assert errs[1] < 0.5 * errs[0] or errs[1] < 1e-7


@pytest.mark.slow
def test_minimum_length_survives_a_segment_reseed():
    """Round-4 review run: with the nasa_visible_kliegel_levine start line
    the 15/L70 boundary root leaves D's BD segment, and the segment re-seed
    wrote into a read-only view of the JAX root ("assignment destination is
    read-only").  Seed = the last valid host probe of that verdict
    (builds/ibr53/b4/lmin_e15_L70_d0.5_n10_nasa_visible_kliegel_levine.json)."""
    cfg, kernel, topo = _boundary_seed(
        15.0, 30.618033988749904, starting_line_method="nasa_visible_kliegel_levine")
    sol = rao_ift.solve_minimum_length(
        kernel, topo, epsilon=15.0, Rt=cfg.Rt,
        Rd=cfg.throat_downstream_radius_factor * cfg.Rt, gamma=1.4,
        dtheta_limit=cfg.kernel_dtheta_limit_rad)
    assert sol.reseeds >= 1              # the re-seed path is exercised
    assert sol.converged
    assert sol.boundary_limited
    # Above the requested 70 % (the typed verdict) and within the start-line
    # spread of the kliegel_levine minimum (70.97 %, same run family).
    assert 70.0 < sol.length_pct < 72.0
