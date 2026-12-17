"""IBR-53 W1: shock-free verification tooling and resolution evidence.

Fast tests pin the ``fold_scope`` option of the bounded forward march and
the solved-slope wall.  Slow tests (BVP solves) pin the round-1 W1 findings:

* the C+ compatibility residual of the B-D-E strip is under-resolution
  (about h^3: the n24/n12 ratio of ``cplus_max`` is ~0.12 at eps 10);
* the solved eps-4.524 wall marches to the exit with no in-nozzle fold and
  exit-plane mass closure, once folds beyond the exit plane (outside the
  nozzle's domain of dependence) are recorded instead of stopping the march;
* at eps 30 / L80 the forward march folds below DE inside the nozzle, at
  the location the BVP's own DE-to-axis continuation caustic reports -- the
  internal shock of a thrust-optimised contour (nasuti2008.pdf PDF p6, p8).

Evidence: builds/ibr53/r2/w1/w1_e*_n*.json (lead, round 1).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.variational as rv
from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.components.nozzle.solvers.bounded import (
    CompositeWall,
    march_bounded_net,
)
from lrekit.components.nozzle.solvers.moc import solve_flowfield
from lrekit.components.nozzle.solvers.nasa import ArcWall, _make_throat_initial_line
from lrekit.components.nozzle.solvers.wall import SplineWall

RT = 0.02
RD_OVER_RT = 0.382
GAMMA = 1.24
LPCT = 80.0


# --------------------------------------------------------------------------- #
# Fast: fold_scope semantics                                                  #
# --------------------------------------------------------------------------- #


def _pinned_bezier_march_inputs(n_char=24):
    c = bell_nozzle_contour(Rt=RT, epsilon=10.0, length_pct=80.0, gamma=1.2,
                            theta_n_deg=30.0, theta_e_deg=15.5)
    xb, yb = np.asarray(c["x_bell"]), np.asarray(c["y_bell"])
    bell = SplineWall(xb, yb, slope_start=math.tan(math.radians(c["theta_n"])),
                      slope_end=math.tan(math.radians(c["theta_e"])))
    theta_n = float(bell.theta(bell.x_start))
    arc = ArcWall(RT, RD_OVER_RT * RT, theta_n)
    start = _make_throat_initial_line(RT, 1.5 * RT, theta_n, 1.2, n_char, "kliegel_levine")
    return start, CompositeWall(arc, bell), arc, bell


def _net_fingerprint(net):
    return (
        [[(p.x, p.r, p.M, p.theta) for p in row] for row in net.rows],
        net.parents, net.special, net.massflow, net.mdot_rel_err,
        net.complete, net.stop_reason, net.n_refined,
        net.containment_violations, net.truncated_rows, net.wall_x,
        net.fold_location,
    )


def test_default_fold_scope_is_the_historical_anywhere_march():
    start, comp, arc, _ = _pinned_bezier_march_inputs()
    kw = dict(arc=arc, dtheta_limit=math.radians(0.5), mass_tol=0.05)
    default = march_bounded_net(start, comp, 1.2, **kw)
    explicit = march_bounded_net(start, comp, 1.2, fold_scope="anywhere", **kw)
    assert _net_fingerprint(default) == _net_fingerprint(explicit)
    assert default.fold_scope == "anywhere"
    assert default.stop_reason == "rrc_coalescence"
    assert default.outside_exit_folds == 0
    assert default.first_outside_exit_fold is None


def test_fold_scope_rejects_unknown_values():
    start, comp, arc, _ = _pinned_bezier_march_inputs(n_char=8)
    with pytest.raises(ValueError, match="fold_scope"):
        march_bounded_net(start, comp, 1.2, arc=arc, fold_scope="everywhere")


def test_inside_exit_scope_records_folds_beyond_the_exit_plane():
    """With the exit plane placed just upstream of the pinned wall's
    coalescence, 'anywhere' stops on a fold that is outside the nozzle;
    'inside_exit' records it and completes the in-nozzle net."""
    start, comp, arc, _ = _pinned_bezier_march_inputs()
    kw = dict(arc=arc, dtheta_limit=math.radians(0.5), mass_tol=0.05)
    ref = march_bounded_net(start, comp, 1.2, **kw)
    assert ref.stop_reason == "rrc_coalescence"
    x_fold = ref.fold_location[0]
    x_exit = x_fold - 1e-4
    anywhere = march_bounded_net(start, comp, 1.2, x_exit=x_exit, **kw)
    inside = march_bounded_net(start, comp, 1.2, x_exit=x_exit,
                               fold_scope="inside_exit", **kw)
    assert anywhere.stop_reason == "rrc_coalescence"
    assert anywhere.fold_location[0] > x_exit
    assert inside.complete and inside.stop_reason == "exit_reached"
    assert inside.fold_location is None
    assert inside.outside_exit_folds >= 1
    assert inside.first_outside_exit_fold[0] > x_exit
    # Rows built before the out-of-domain fold are the same rows.
    n_common = anywhere.n_rows
    assert _net_fingerprint(anywhere)[0][:n_common] == _net_fingerprint(inside)[0][:n_common]
    assert 0.0 <= inside.mdot_rel_err_inside_max <= 0.05


def test_inside_exit_scope_still_stops_on_an_in_nozzle_fold():
    _, _, _, bell = _pinned_bezier_march_inputs()
    res = solve_flowfield(RT, 10.0, 1.2, bell, n_char=24, dtheta_limit_deg=0.5,
                          mass_tol=0.05, fold_scope="inside_exit")
    assert res["stop_reason"] == "rrc_coalescence"
    assert res["net"].fold_location[0] < bell.x_end
    assert res["net"].fold_scope == "inside_exit"


def test_solved_node_wall_uses_the_solved_slopes():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    r = np.array([1.0, 1.4, 1.7, 1.9])
    th = np.radians([25.0, 20.0, 14.0, 9.0])
    w = SplineWall.from_solved_nodes(x, r, th)
    assert w.slope_basis == "solved_wall_angles"
    for xi, ri, ti in zip(x, r, th):
        assert w.r(float(xi)) == pytest.approx(ri, abs=1e-15)
        assert w.theta(float(xi)) == pytest.approx(ti, abs=1e-14)
    with pytest.raises(ValueError):
        SplineWall.from_solved_nodes(x[::-1], r, th)


# --------------------------------------------------------------------------- #
# Slow: solved-wall evidence (production profile, n_control = n_kernel = n)   #
# --------------------------------------------------------------------------- #


def _prod_config(eps: float, n: int) -> rv.RaoSolverConfig:
    return rv.RaoSolverConfig(
        Rt=RT, epsilon=eps, gamma=GAMMA, pa_over_p0=0.0, length_pct=LPCT,
        n_control=n, n_kernel=n, max_nfev=4000, residual_tol=2e-3,
        evaluate_moc=True, wall_method="bde", exact_d_attachment=True,
        kernel_d_fraction_max=0.7, physics_weight=1.0,
        kernel_dtheta_limit_deg=0.25, starting_line_method="kliegel_levine",
        angle_boundary_mode="free",
    )


_SOLVES: dict[tuple[float, int], rv.RaoSolution] = {}


def _solve(eps: float, n: int) -> rv.RaoSolution:
    key = (eps, n)
    if key not in _SOLVES:
        _SOLVES[key] = rv.solve_rao_bvp(_prod_config(eps, n))
    return _SOLVES[key]


def _forward(sol, eps, n_char=48, dtheta_deg=0.25):
    wall = rv.solved_bell_wall(sol, Rt=RT, rd_over_rt=RD_OVER_RT)
    res = solve_flowfield(RT, eps, GAMMA, wall, n_char=n_char,
                          dtheta_limit_deg=dtheta_deg, fold_scope="inside_exit")
    return wall, res


@pytest.mark.slow
def test_cplus_compatibility_residual_is_under_resolution_at_eps10():
    coarse = _solve(10.0, 12).construction_diagnostics["net_report"]["cplus_max"]
    fine = _solve(10.0, 24).construction_diagnostics["net_report"]["cplus_max"]
    # Measured 1.11e-2 -> 1.36e-3 deg (ratio 0.12, about h^3).
    assert fine / coarse <= 0.25
    assert fine <= 2e-3


@pytest.mark.slow
def test_solved_eps4524_wall_is_shock_free_inside_the_nozzle():
    sol = _solve(4.524, 24)
    wall, res = _forward(sol, 4.524)
    net = res["net"]
    assert wall.slope_basis == "solved_wall_angles"
    assert res["complete"] and net.stop_reason == "exit_reached"
    assert net.fold_location is None
    # Measured 2.4e-5 and |1.0000017 - 1| at 48/0.25 (w1_e4.524_n24.json, hs).
    assert net.mdot_rel_err_inside_max < 1e-4
    assert abs(res["exit_metrics"]["mdot_exit_over_start"] - 1.0) < 1e-4
    shock = sol.construction_diagnostics["internal_shock"]
    assert shock["basis"] == rv.INTERNAL_SHOCK_BASIS
    assert shock["inside_nozzle"] is False
    if shock["present"]:
        assert shock["x_over_xe"] > 1.0  # measured 1.52: downstream of E


@pytest.mark.slow
def test_eps30_internal_shock_lies_below_de_inside_the_nozzle():
    sol = _solve(30.0, 24)
    wall, res = _forward(sol, 30.0)
    net = res["net"]
    assert net.stop_reason == "rrc_coalescence"
    x_f, r_f = net.fold_location
    x_e = wall.x_end
    assert x_f < x_e
    topo = sol.construction_diagnostics["bde_artifacts"]["nasa_topology"]
    de = sorted((float(p.x), float(p.r)) for p in topo.DE)
    r_de = float(np.interp(x_f, [p[0] for p in de], [p[1] for p in de]))
    assert r_f < r_de  # downstream of the control surface, not in B-D-E
    shock = sol.construction_diagnostics["internal_shock"]
    assert shock["present"] and shock["inside_nozzle"]
    # Measured: BVP caustic 0.886, forward fold (hs, 48/0.25) 0.913.
    assert abs(shock["x_over_xe"] - x_f / x_e) < 0.1
    assert any("Internal shock inside the exit plane" in w for w in sol.warnings)
