"""IBR-53 W5 (S6 stages 1-2): Rao 1999 DEF building blocks.

* The perfect-gas valid-region boundary of rao1999.pdf PDF p3 ("the
  following relation between alpha and theta at point D", read from the
  page image) is the zero of the repository's NASA ``Deriv`` margin
  ``b - c`` (``nasa._b_minus_c``, ``rao_ift._b_minus_c``) -- checked to
  round-off for gamma 1.14-1.4 and M 2.5-6.
* The D' jump (rao1999.pdf PDF p5: "a bundle of isentropic compression
  waves coalescing at point D' ... such that Eq. (6) is satisfied") under
  the documented closure choices: theta - nu conserved, post-jump state on
  the boundary, zero turn on the boundary, typed refusal beyond the turn
  limit, and an oblique-shock cross-check that agrees to third order.

Round 2 (S8 stages 3-5): the DEF fixed-end shooting, the centred
compression fan at D' in the B-D-E march, the DEF wall audit and the
``wall_stations`` ``family="def"`` answer.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.nasa as nasa
from lrekit.components.nozzle.solvers import def_branch as d
from lrekit.core.gas_dynamics import prandtl_meyer

GAMMAS = (1.14, 1.2, 1.24, 1.4)
MACHS = (2.5, 4.0, 6.0)


def _c(M, gamma):
    m2 = M * M
    return (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0


@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("mach", MACHS)
def test_rao1999_closed_form_boundary_is_the_nasa_deriv_margin_zero(gamma, mach):
    theta = d.rao1999_boundary_theta(mach, gamma)
    assert theta is not None
    assert abs(d.rao1999_boundary_residual(mach, theta, gamma)) < 1e-13
    scale = _c(mach, gamma)
    assert abs(nasa._b_minus_c(mach, theta, gamma)) / scale < 1e-12
    assert abs(d.nasa_boundary_margin(mach, theta, gamma)) / scale < 1e-12
    # Valid side (smaller theta) is positive, invalid side negative.
    assert nasa._b_minus_c(mach, theta - 1e-3, gamma) > 0.0
    assert nasa._b_minus_c(mach, theta + 1e-3, gamma) < 0.0


def test_rao1999_closed_form_matches_the_jax_margin():
    jax = pytest.importorskip("jax")
    from lrekit.numerics.jax import rao_ift

    for gamma in GAMMAS:
        for mach in MACHS:
            theta = d.rao1999_boundary_theta(mach, gamma)
            value = float(rao_ift._b_minus_c(jax.numpy.float64(mach),
                                             jax.numpy.float64(theta), gamma))
            assert abs(value) / _c(mach, gamma) < 1e-12


def test_rao1999_boundary_angles_independent_values():
    # Independent check of the closed form (def-branch scout, numeric):
    # gamma 1.4, M 4 -> 22.74 deg; M 2.5 -> 33.48 deg.
    assert math.degrees(d.rao1999_boundary_theta(4.0, 1.4)) == pytest.approx(22.74, abs=0.01)
    assert math.degrees(d.rao1999_boundary_theta(2.5, 1.4)) == pytest.approx(33.48, abs=0.01)


def test_def_jump_is_zero_inside_the_valid_region():
    theta_b = d.rao1999_boundary_theta(4.0, 1.4)
    jump = d.def_jump(4.0, theta_b - math.radians(0.5), 1.4)
    assert jump.status == "no_jump"
    assert jump.turn_rad == 0.0
    assert jump.M_post == 4.0


@pytest.mark.parametrize(("gamma", "mach", "excess_deg"),
                         [(1.4, 4.0, 1.26), (1.4, 4.0, 0.26), (1.24, 3.0, 2.0), (1.24, 3.0, 6.0)])
def test_def_jump_is_an_isentropic_compression_onto_the_boundary(gamma, mach, excess_deg):
    theta_pre = d.rao1999_boundary_theta(mach, gamma) + math.radians(excess_deg)
    jump = d.def_jump(mach, theta_pre, gamma)
    assert jump.status == "jump"
    assert jump.margin_pre < 0.0
    assert jump.turn_rad < 0.0                     # compression: theta drops
    assert jump.M_post < mach                      # ... and Mach drops
    # theta - nu conserved across the right-running simple wave.
    nu_post = prandtl_meyer(jump.M_post, gamma)
    assert abs((jump.theta_post - nu_post) - (theta_pre - jump.nu_pre)) < 1e-12
    # Equality closure: the post-jump state lies on the boundary.
    assert abs(jump.margin_post) / _c(jump.M_post, gamma) < 1e-12
    assert abs(d.rao1999_boundary_residual(jump.M_post, jump.theta_post, gamma)) < 1e-10
    # Oblique-shock cross-check: a small total-pressure loss.
    assert 0.98 < jump.oblique_shock_p0_ratio < 1.0


def test_def_jump_vanishes_continuously_at_the_boundary():
    theta_b = d.rao1999_boundary_theta(4.0, 1.4)
    turns = [abs(d.def_jump(4.0, theta_b + math.radians(e), 1.4).turn_rad)
             for e in (0.4, 0.2, 0.1, 0.05)]
    assert all(a > b for a, b in zip(turns, turns[1:]))
    assert turns[-1] < math.radians(0.05)
    # Linear in the excess angle near the boundary (ratio ~2 per halving).
    for a, b in zip(turns, turns[1:]):
        assert 1.8 < a / b < 2.2


def test_isentropic_and_oblique_shock_jumps_agree_to_third_order():
    theta_b = d.rao1999_boundary_theta(4.0, 1.4)
    small = d.def_jump(4.0, theta_b + math.radians(0.5), 1.4)
    large = d.def_jump(4.0, theta_b + math.radians(1.0), 1.4)
    loss_s = 1.0 - small.oblique_shock_p0_ratio
    loss_l = 1.0 - large.oblique_shock_p0_ratio
    ratio = abs(large.turn_rad / small.turn_rad) ** 3
    assert 0.8 * ratio < loss_l / loss_s < 1.25 * ratio


def test_def_jump_beyond_the_turn_limit_is_a_typed_refusal():
    theta_pre = d.rao1999_boundary_theta(3.0, 1.24) + math.radians(6.0)
    jump = d.def_jump(3.0, theta_pre, 1.24, max_turn_deg=0.5)
    assert jump.status == "refused"
    assert math.isnan(jump.M_post) and math.isnan(jump.turn_rad)
    assert "refusal" in jump.detail
    with pytest.raises(ValueError):
        d.def_jump(0.9, 0.3, 1.24)


def test_def_family_label_is_explicit():
    assert d.DEF_FAMILY == "rao_def_rao1999"


# ----------------------------------------------------------------------
#  Stage 3 (IBR-53 round 2, S8): DEF fixed-end shooting + C-D'-E thrust
# ----------------------------------------------------------------------


def test_d_closure_is_validated_and_fixed_end_only():
    kernel = nasa.build_kernel(0.02, 0.382 * 0.02, math.radians(25.0), 1.4, 10,
                               Ru=1.5 * 0.02)
    with pytest.raises(ValueError, match="d_closure"):
        nasa.calc_lrc_de(kernel, gamma=1.4, x_E=0.2, r_E=0.06, Rt=0.02, epsilon=9.0,
                         end_condition="fixed_end", d_closure="shock")
    with pytest.raises(ValueError, match="fixed_end"):
        nasa.calc_lrc_de(kernel, gamma=1.4, x_E=0.2, r_E=0.06, Rt=0.02, epsilon=9.0,
                         end_condition="free_end", d_closure="def_rao1999")
    with pytest.raises(ValueError, match="d_closure"):
        nasa.set_theta_b(0.02, 10.0, 80.0, 1.4, 0.0, n_kernel=10,
                         end_condition="fixed_end", d_closure="shock")
    assert nasa.D_CLOSURES == ("valid", "def_rao1999")


def _def_solve(eps, lpct, gamma, closure, n_kernel=10):
    from lrekit.components.nozzle.solvers.variational import _target_length

    Rt = 0.02
    return nasa.set_theta_b(
        Rt, eps, lpct, gamma, 0.0, n_kernel=n_kernel, n_de_points=48, n_de_polish=192,
        starting_line_method="kliegel_levine", L_target=_target_length(Rt, eps, lpct),
        Ru=1.5 * Rt, Rd=0.382 * Rt, dtheta_limit=math.radians(0.25),
        end_condition="fixed_end", max_iter=16, abs_tol=1e-8, d_closure=closure)


def test_def_control_surface_thrust_equals_the_full_surface_without_a_jump():
    """At a valid-region design (no jump) the split C-D'-E integral equals
    nasa.full_control_surface_thrust's C-D and D-E parts."""
    topo, kernel = _def_solve(10.0, 80.0, 1.4, "valid")
    cs = d.def_control_surface_thrust(kernel, topo, gamma=1.4, Rt=0.02)
    full = nasa.full_control_surface_thrust(kernel, topo.DE, gamma=1.4, Rt=0.02)
    assert cs.cf_cd == pytest.approx(full.cf_cd, rel=1e-12)
    assert cs.cf_de == pytest.approx(full.cf_de, rel=1e-12)
    assert cs.cf_cde == pytest.approx(full.cf_cd + full.cf_de, rel=1e-12)
    assert cs.jump_turn_rad == 0.0 and cs.complete == full.complete
    assert abs(cs.mass_residual_rel - full.mass_residual_rel) <= 1e-12


@pytest.mark.slow
def test_def_shooting_below_the_minimum_length_gamma_1p24():
    """eps 4.524 / gamma 1.24 (L_min 52.43 %, n24): the valid family refuses
    L 51 % and the DEF closure solves it with a typed jump onto b - c = 0;
    above L_min the DEF closure has no jump and matches the valid root;
    the C-D'-E vacuum Cf falls with L (builds/ibr53/r2/solver2/s8_*)."""
    eps, gam = 4.524, 1.24
    with pytest.raises(nasa.RaoKernelError):
        _def_solve(eps, 51.0, gam, "valid", n_kernel=24)
    t53v, k53v = _def_solve(eps, 53.0, gam, "valid", n_kernel=24)
    t53, k53 = _def_solve(eps, 53.0, gam, "def_rao1999", n_kernel=24)
    assert t53.walk_diagnostics["def_jump"]["status"] == "no_jump"
    assert abs(math.degrees(k53.theta_B - k53v.theta_B)) < 2e-3
    cf = {}
    for L in (53.0, 51.0, 48.0):
        topo, kernel = (t53, k53) if L == 53.0 else _def_solve(eps, L, gam, "def_rao1999", n_kernel=24)
        wd = topo.walk_diagnostics
        assert wd["d_closure"] == "def_rao1999" and wd["de_integrator"] == "sigma_rk4"
        if L < 52.43:
            j = wd["def_jump"]
            assert j["status"] == "jump" and j["turn_rad"] < 0.0
            assert abs(j["margin_post"]) < 1e-8
            assert 0.9 < j["oblique_shock_p0_ratio"] < 1.0
        cs = d.def_control_surface_thrust(kernel, topo, gamma=gam, Rt=0.02)
        # Before S10 (a) the C-D' trace ended on the kernel start line here
        # (mass residual -1.1 to -3.8 %); it now closes along the start line
        # (nasa.trace_kernel_cd) and the surface is complete.
        assert cs.d_projection_distance_over_rt <= 1e-12 and cs.monotone_cd
        assert cs.reached_axis and cs.complete
        assert abs(cs.mass_residual_rel) < 2e-3
        cf[L] = (cs.cf_cde, cs.cf_cde_mass_normalized)
    for i in (0, 1):
        assert cf[53.0][i] > cf[51.0][i] > cf[48.0][i]


# ----------------------------------------------------------------------
#  Stages 4-5 (IBR-53 round 2, S8): compression fan at D', DEF wall
# ----------------------------------------------------------------------


@pytest.fixture
def _release_jax_memory():
    yield
    import gc

    import jax

    jax.clear_caches()
    gc.collect()


@pytest.mark.parametrize("gamma", (1.2, 1.24, 1.4))
@pytest.mark.parametrize("turn_deg", (0.1, 3.0, 8.85))
def test_def_fan_rays_conserve_theta_minus_nu_and_resolve_the_turn(gamma, turn_deg):
    M_pre, th_pre = 2.8, math.radians(36.0)
    nu_pre = float(prandtl_meyer(M_pre, gamma))
    turn = -math.radians(turn_deg)
    M_post = float(nasa.mach_from_prandtl_meyer(nu_pre + turn, gamma))
    pre = nasa.MOCNode(1.3, 1.4, M_pre, th_pre, gamma)
    post = nasa.MOCNode(1.3, 1.4, M_post, th_pre + turn, gamma)
    fan = nasa.def_fan_nodes(pre, post, gamma)
    n = math.ceil(turn_deg / 0.25 - 1e-12)
    assert len(fan) == n - 1
    states = [pre, *fan, post]
    for a, b in zip(states[:-1], states[1:]):
        assert b.theta < a.theta and b.M < a.M  # isentropic compression
        assert a.theta - b.theta <= nasa.DEF_FAN_DTHETA_MAX_RAD * (1 + 1e-12)
    for node in states:
        assert node.theta - float(prandtl_meyer(node.M, gamma)) == pytest.approx(
            th_pre - nu_pre, abs=1e-12)
    assert all((f.x, f.r) == (pre.x, pre.r) for f in fan)


def test_def_fan_is_empty_without_a_compression():
    pre = nasa.MOCNode(1.0, 1.0, 2.5, 0.5, 1.24)
    assert nasa.def_fan_nodes(pre, pre, 1.24) == []
    turned_out = nasa.MOCNode(1.0, 1.0, 2.6, 0.52, 1.24)
    assert nasa.def_fan_nodes(pre, turned_out, 1.24) == []


def test_def_admissibility_and_identity_are_typed(monkeypatch):
    from types import SimpleNamespace

    import lrekit.components.nozzle.solvers.wall_stations as ws

    # Round 3 (S12 a): "wall_tangency" (every wall segment, E included,
    # within the valid family's tolerance) joined the DEF criteria.
    good = SimpleNamespace(audit={"mesh_complete": True, "measured_crossing_passes": True,
                                  "wall_monotone_x": True,
                                  "measured_wall_tangency_passes": True},
                           control_surface=SimpleNamespace(complete=True))
    assert ws._def_admissibility(good) == (True, ())
    bad = SimpleNamespace(audit={"mesh_complete": True, "measured_crossing_passes": False,
                                 "wall_monotone_x": True,
                                 "measured_wall_tangency_passes": True},
                          control_surface=SimpleNamespace(complete=False))
    assert ws._def_admissibility(bad) == (
        False, ("bde_crossings", "control_surface_complete"))
    kinked = SimpleNamespace(audit=dict(good.audit, measured_wall_tangency_passes=False),
                             control_surface=SimpleNamespace(complete=True))
    assert ws._def_admissibility(kinked) == (False, ("wall_tangency",))
    req_v = ws.RaoWallRequest(epsilon=4.524, gamma=1.24, length_pct=50.0)
    req_d = ws.RaoWallRequest(epsilon=4.524, gamma=1.24, length_pct=50.0, family="def")
    assert ws.model_identity(req_v, "fd_resolve") != ws.model_identity(req_d, "fd_resolve")
    assert "valid_region" in ws.STATUSES and "def_refused" in ws.STATUSES
    assert ws.DEF_WALL_IMPLEMENTED and ws.DEF_FAMILY_AVAILABLE is False
    off = ws.solve_rao_wall_stations(req_d)
    assert off.status == "def_refused" and off.family == ws.FAMILY_DEF
    assert off.n_host_solves == 0 and not off.admissible


@pytest.mark.slow
def test_def_wall_stations_below_the_minimum_length_gamma_1p24(_release_jax_memory,
                                                              monkeypatch):
    """eps 4.524 / gamma 1.24 / L 50 % (L_min 52.43 %): a complete DEF wall
    with a 13-ray fan at D', zero crossings outside the fan, a monotone wall,
    a closed C-D'-E surface whose vacuum Cf is below the boundary nozzle's,
    and fd_resolve station derivatives (builds/ibr53/r2/solver3/
    dbg_ws_def_e4.524_L50.json: turn -3.084 deg, cf 1.48545 vs 1.49663)."""
    import lrekit.components.nozzle.solvers.wall_stations as ws

    assert ws.DEF_WALL_IMPLEMENTED
    # The published gate stays False this round (owner confirmation of the
    # closures pending); the test opens it explicitly.
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    req = ws.RaoWallRequest(epsilon=4.524, gamma=1.24, length_pct=50.0, family="def",
                            derivatives=("epsilon",))
    a = ws.solve_rao_wall_stations(req)
    assert a.status == "ok" and a.family == d.DEF_FAMILY
    assert a.admissible and a.admissibility_failures == ()
    j = a.def_jump
    assert -3.3 < j["turn_deg"] < -2.9
    assert j["fan_rows"] == math.ceil(abs(j["turn_deg"]) / 0.25)
    assert abs(j["margin_post"]) < 1e-8 and 0.99 < j["oblique_shock_p0_ratio"] < 1.0
    assert j["boundary_length_pct"] == pytest.approx(52.43, abs=0.05)
    assert a.cf_vac_cde is not None and a.cf_vac_boundary is not None
    assert a.cf_vac_cde < a.cf_vac_boundary
    assert a.internal_shock["present"] and a.internal_shock["inside_nozzle"]
    assert 0.0 < a.internal_shock["x_over_xe"] < 1.0
    assert max(abs(v) for v in a.end_mismatch_over_rt) <= ws.EXIT_RADIUS_TOL_OVER_RT
    assert a.r_over_rt[-1] == pytest.approx(math.sqrt(4.524), abs=1e-3)
    assert np.all(np.diff(a.x_over_rt) > 0.0)
    assert a.fd_stencils == {"epsilon": "central"} and a.derivatives_valid
    assert np.all(np.isfinite(a.jac_r)) and math.isfinite(a.d_theta_B_d_p[0])
    # One wall node per B-D-E row; the fan rows are B-D-E rows, so a change of
    # the fan count changes the fd_resolve topology signature.
    assert a.topology_signature[2] == a.topology_signature[3] > j["fan_rows"]
