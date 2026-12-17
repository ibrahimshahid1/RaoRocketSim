"""IBR-53 round 2 / S9 (a): the C1 LM exact-D attachment.

``nasa.calc_mdot_bd`` (the variational LM's D locator: a polyline cut at the
BD arc fraction plus the polyline mass ``curve_mass_flux``) is C0 in the
fraction.  ``nasa.calc_mdot_bd_lm_c1`` keeps its node values and makes D's
state and the mass C1 (cubic Hermites in BD arc length).
``nasa.calc_mdot_bd_rule`` selects between them; ``"linear"`` must stay
bit-identical to ``calc_mdot_bd``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.nasa as nasa
import lrekit.components.nozzle.solvers.variational as rv

RT = 0.02
GAMMA = 1.24
FD_H = 1e-7


@pytest.fixture(scope="module")
def bd():
    kernel = nasa.build_kernel(RT, 0.382 * RT, math.radians(28.0), GAMMA, 24,
                               Ru=1.5 * RT, dtheta_limit=math.radians(0.25))
    nodes = tuple(n.to_flow_node() for n in kernel.bd)
    s = np.concatenate([[0.0], np.cumsum([math.hypot(b.x - a.x, b.r - a.r)
                                          for a, b in zip(nodes[:-1], nodes[1:])])])
    return nodes, s / s[-1]


def test_linear_rule_is_bit_identical_to_calc_mdot_bd(bd):
    nodes, frac = bd
    for f in (0.0, 0.013, float(frac[9]), 0.37, 0.5, 0.91, 1.0):
        a = nasa.calc_mdot_bd(nodes, f, GAMMA)
        b = nasa.calc_mdot_bd_rule(nodes, f, GAMMA, "linear")
        assert a[0] == b[0] and len(a[1]) == len(b[1])
        assert all(p == q for p, q in zip(a[1], b[1]))
    with pytest.raises(ValueError):
        nasa.calc_mdot_bd_rule(nodes, 0.5, GAMMA, "cubic")


def test_c1_equals_linear_at_bd_nodes(bd):
    nodes, frac = bd
    for j in (1, 5, 17, 40, len(nodes) // 2, len(nodes) - 1):
        a = nasa.calc_mdot_bd(nodes, float(frac[j]), GAMMA)
        b = nasa.calc_mdot_bd_lm_c1(nodes, float(frac[j]), GAMMA)
        assert b[0] == pytest.approx(a[0], rel=1e-12, abs=1e-18)
        assert len(a[1]) == len(b[1])
        for f in ("x", "r", "M", "theta"):
            assert getattr(b[1][-1], f) == pytest.approx(getattr(a[1][-1], f), abs=1e-14)
        for p, q in zip(a[1][:-1], b[1][:-1]):
            assert (p.x, p.r) == (q.x, q.r)


@pytest.mark.parametrize("j", [7, 30, 60])
def test_c1_slopes_continuous_across_a_node_linear_jumps(bd, j):
    nodes, frac = bd
    f0 = float(frac[j])
    for quantity in ("mass", "theta", "M", "x", "r"):
        def pick(rule, f, q=quantity):
            m, seg = rule(nodes, f, GAMMA)
            return m if q == "mass" else getattr(seg[-1], q)
        def one_sided(fn):
            return ((fn(f0) - fn(f0 - FD_H)) / FD_H, (fn(f0 + FD_H) - fn(f0)) / FD_H)
        lin = one_sided(lambda f: pick(nasa.calc_mdot_bd, f))
        c1 = one_sided(lambda f: pick(nasa.calc_mdot_bd_lm_c1, f))
        scale = max(abs(c1[0]), abs(c1[1]), 1e-30)
        assert abs(c1[1] - c1[0]) <= 1e-3 * scale, (quantity, c1)
        if quantity in ("mass", "theta", "M"):
            assert abs(lin[1] - lin[0]) > 10.0 * abs(c1[1] - c1[0]), (quantity, lin, c1)


def test_c1_mass_close_to_linear_between_nodes(bd):
    """Mid-segment the Hermite mass differs from the polyline cut mass only
    by the two second-order quadratures of the same flux: measured <= 0.2 %
    of that segment's mass (kernel theta_B 28 deg, n24, gamma 1.24); bound
    5e-3 of the segment mass."""
    nodes, frac = bd
    for j in (1, 5, 30, 60):
        f = 0.5 * (frac[j] + frac[j + 1])
        a = nasa.calc_mdot_bd(nodes, float(f), GAMMA)[0]
        b = nasa.calc_mdot_bd_lm_c1(nodes, float(f), GAMMA)[0]
        seg = nasa.curve_mass_flux([nodes[j], nodes[j + 1]], GAMMA)
        assert abs(b - a) <= 5e-3 * seg, (j, (b - a) / seg)


def test_config_threads_c1_into_the_lm_unpack():
    cfg = rv.RaoSolverConfig(Rt=RT, epsilon=4.524, bd_interpolation="c1")
    assert cfg.bd_interpolation == "c1"
    import inspect
    assert "bd_interpolation" in inspect.signature(rv._unpack_bvp).parameters


# ----------------------------------------------------------------------
#  Sigma-parametrised DE march (S8 stage 3 building block)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("M,theta", [(2.6, math.radians(25.0)), (3.4, math.radians(18.0)),
                                     (4.0, math.radians(12.0))])
def test_sigma_rhs_is_nasa_deriv_times_its_denominator(M, theta):
    r = 0.013
    dx, dr, dM, dth = nasa._de_sigma_rhs(r, M, theta, GAMMA)
    assert dM / dr == pytest.approx(nasa.nasa_deriv(0, r, M, theta, GAMMA), rel=1e-12)
    assert dth / dr == pytest.approx(nasa.nasa_deriv(2, r, M, theta, GAMMA), rel=1e-12)
    assert dx / dr == pytest.approx(nasa.nasa_deriv(1, r, M, theta, GAMMA), rel=1e-12)


def test_sigma_march_matches_find_point_e_inside_the_valid_region():
    """From a D with b - c > 0 both marches integrate the same C+ line to
    the same mass: E agrees to the integrators' discretisation error."""
    D = nasa.MOCNode(0.05, 0.012, 2.9, math.radians(22.0), GAMMA)
    assert nasa._b_minus_c(D.M, D.theta, GAMMA) > 0.0
    target = 0.3 * math.pi * (0.025 ** 2 - 0.012 ** 2)
    st_r, st_s = {}, {}
    de_r, m_r = nasa.find_point_e(D, target, GAMMA, n_steps=192, status=st_r)
    de_s, m_s = nasa.find_point_e_sigma(D, target, GAMMA, n_steps=192, status=st_s)
    assert st_r["termination"] == st_s["termination"] == "mass_closed"
    assert m_s == pytest.approx(target, rel=1e-8)
    E_r, E_s = de_r[-1], de_s[-1]
    assert E_s.r == pytest.approx(E_r.r, rel=2e-6)
    assert E_s.x == pytest.approx(E_r.x, rel=2e-6)
    assert E_s.theta == pytest.approx(E_r.theta, abs=2e-6)
    assert st_s["min_bc_after_D"] > 0.0


def test_sigma_march_starts_on_the_boundary():
    """A post-jump D' on b - c = 0 (def_jump) marches with dR = 0 at D' and
    b - c > 0 afterwards, or ends with a typed termination."""
    from lrekit.components.nozzle.solvers import def_branch

    th = def_branch.rao1999_boundary_theta(3.0, GAMMA)
    j = def_branch.def_jump(3.0, th + math.radians(1.0), GAMMA)
    assert j.status == "jump" and abs(j.margin_post) < 1e-6
    D = nasa.MOCNode(0.05, 0.012, j.M_post, j.theta_post, GAMMA)
    st = {}
    target = 0.2 * math.pi * (0.02 ** 2 - 0.012 ** 2)
    de, m = nasa.find_point_e_sigma(D, target, GAMMA, n_steps=96, status=st)
    assert st["termination"] in ("mass_closed", "radial_increment_vanishes")
    if st["termination"] == "mass_closed":
        assert m == pytest.approx(target, rel=1e-8)
        assert st["min_bc_after_D"] > 0.0
        assert all(b.r >= a.r for a, b in zip(de[:-1], de[1:]))


# ----------------------------------------------------------------------
#  The JAX LM backend (numerics.jax.assembly) uses the same rule
# ----------------------------------------------------------------------


def test_jax_assembly_c1_locator_matches_the_host_rule(bd):
    """solver_backend='jax' (the default) evaluates the LM residual with
    numerics.jax.assembly; under 'c1' its D point and B->D mass must be the
    host calc_mdot_bd_lm_c1 values (<= 1e-12), not the linear ones."""
    import jax.numpy as jnp
    from dataclasses import replace

    from lrekit.numerics.jax import assembly

    nodes, frac = bd
    cfg = replace(rv.RaoSolverConfig(Rt=RT, epsilon=4.524, gamma=GAMMA,
                                     bd_interpolation="c1"),
                  kernel_bd=nodes)
    sp = assembly.params_from_config(cfg)
    assert sp.bd_interpolation == "c1" and sp.bd_c1 is not None
    lin = assembly.params_from_config(replace(cfg, bd_interpolation="linear"))
    assert lin.bd_c1 is None
    for f in [0.0, 1.0, 0.0123, 0.37, 0.777] + [float(frac[j]) for j in (3, 30)] + [
            float(0.5 * (frac[j] + frac[j + 1])) for j in (2, 40)]:
        m_h, seg = nasa.calc_mdot_bd_lm_c1(nodes, f, GAMMA)
        D = seg[-1]
        xD, rD, thD, MD = (float(v) for v in assembly.bd_point_at_fraction(sp, jnp.float64(f)))
        assert xD == pytest.approx(D.x, abs=1e-12 * RT)
        assert rD == pytest.approx(D.r, abs=1e-12 * RT)
        assert thD == pytest.approx(D.theta, abs=1e-12)
        assert MD == pytest.approx(D.M, abs=1e-12)
        assert float(assembly.bd_flux_to_fraction(sp, jnp.float64(f))) == pytest.approx(
            m_h, rel=1e-12, abs=1e-18)


def test_jax_assembled_residual_parity_under_c1():
    """The J2 parity gate (1e-8, tests/numerics/test_jax_assembly_parity.py)
    holds under bd_interpolation='c1' on the real coupled-wall seed and on
    in-bounds perturbations, and the c1 residual differs from the linear one
    (the option is not silently ignored)."""
    import jax.numpy as jnp
    from dataclasses import replace

    from lrekit.numerics.jax import assembly

    config = rv.RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.01, length_pct=80.0,
        n_control=12, n_kernel=12, n_wall=12, max_nfev=800, residual_tol=2e-3,
        evaluate_moc=False, couple_wall=True, kernel_d_fraction_max=0.7,
        bd_interpolation="c1")
    ce0, kernel_bd_seed, topology_seed, _kernel = rv._initial_ce_from_kernel(config)
    solve_config = replace(config, kernel_bd=tuple(kernel_bd_seed))
    log_C0 = rv._seed_log_C_from_ce(ce0, config.gamma)
    ce0.log_C = log_C0
    n = len(ce0.r)
    wall_seed = rv._initial_wall_guess(solve_config, ce0, topology_seed)
    ce0.pair_fractions = np.linspace(0.0, 1.0, n)
    u0 = rv._pack_bvp(ce0, -0.5, 0.01, log_C0, wall=wall_seed)
    fn = assembly.make_residual(assembly.params_from_config(solve_config))
    fn_lin = assembly.make_residual(assembly.params_from_config(
        replace(solve_config, bd_interpolation="linear")))
    rng = np.random.default_rng(11)
    scalar_kdf = 3 * n + 4 * 12 + 3
    for k in range(6):
        u = np.asarray(u0, dtype=float).copy()
        if k:
            u[:3 * n] *= 1.0 + 0.01 * rng.normal(size=3 * n)
            u[scalar_kdf] = float(np.clip(u0[scalar_kdf] + 0.02 * rng.normal(), 0.01, 0.69))
        r_np = np.asarray(rv._scaled_rao_bvp_residual(u, ce0.r, solve_config), dtype=float)
        r_jx = np.asarray(fn(jnp.asarray(u)))
        np.testing.assert_allclose(r_jx, r_np, rtol=1e-8, atol=1e-8)
    r_lin = np.asarray(fn_lin(jnp.asarray(u)))
    assert np.max(np.abs(r_lin - r_jx)) > 1e-10
    # The exact LM Jacobian under 'c1' (jax.jacfwd) vs NumPy central
    # differences (step 1e-7, rtol 2e-4 / atol 5e-6: the J3 gate of
    # test_jax_assembly_parity) at three states, on the D-fraction column
    # and three random columns.
    import jax

    for k, scale in enumerate((0.0, 0.01, 0.02)):
        u = np.asarray(u0, dtype=float).copy()
        u[:3 * n] *= 1.0 + scale * rng.normal(size=3 * n)
        u[scalar_kdf] = float(np.clip(u0[scalar_kdf] + 2 * scale * rng.normal(), 0.01, 0.69))
        J = np.asarray(jax.jacfwd(fn)(jnp.asarray(u)))
        assert np.all(np.isfinite(J))
        for col in [scalar_kdf] + list(rng.choice(3 * n, size=3, replace=False)):
            up, um = u.copy(), u.copy()
            up[col] += 1e-7
            um[col] -= 1e-7
            fd = (np.asarray(rv._scaled_rao_bvp_residual(up, ce0.r, solve_config))
                  - np.asarray(rv._scaled_rao_bvp_residual(um, ce0.r, solve_config))) / 2e-7
            np.testing.assert_allclose(J[:, col], fd, rtol=2e-4, atol=5e-6,
                                       err_msg=f"state {k} column {col}")
