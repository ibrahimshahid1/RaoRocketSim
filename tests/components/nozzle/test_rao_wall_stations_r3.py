"""IBR-53 round 3 (S12 c/d, S13): wall_stations Cf derivatives, the DEF
boundary reference memo, and the L_min node fallbacks.

Fast tests replace the host solves by analytic stand-ins:

* ``d_cf_vac_cde_d_p`` comes from the same fd_resolve re-solves and stencil
  as the station Jacobian (central, second-order one-sided at a domain
  edge), and is NaN with a ``cf_vac_cde:`` refusal reason when a needed
  point has no complete C-D-E surface; the station ``derivatives_valid``
  is unaffected;
* ``d_cf_vac_boundary_d_p`` (DEF only, None for the valid family) is the
  total derivative along L = L_min(p): sides re-solve L_min with the
  solver's own L_min, or use supplied slopes with a supplied L_min, and a
  missing supplied slope is refused;
* ``def_boundary_reference(request, l_min_pct=...)`` skips
  rao_minimum_length, and its memo never aliases across resolution,
  bd_interpolation or length and is bounded;
* the L_min seed bisection ends at a numerically failed probe only after
  ``_LMIN_SEED_MIN_BISECTIONS`` halvings, and a failed gamma side gives the
  second-order one-sided difference.

Slow tests (heavy_run) pin the DEF eps station derivative at
(1.24, 4.524, L50) against a cold 2h central difference (K5-B) and the cf
derivative fields against cold central differences at three designs.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.def_branch as dfb
import lrekit.components.nozzle.solvers.wall_stations as ws


@pytest.fixture(autouse=True)
def _clean_memo():
    ws.clear_def_boundary_memo()
    yield
    ws.clear_def_boundary_memo()


# ----------------------------------------------------------------------
#  Analytic stand-ins
# ----------------------------------------------------------------------


def _cf_valid(eps, gamma):
    return 1.55 + 0.03 * math.log(eps) - 0.4 * (gamma - 1.24) ** 2


def _stations(req):
    n = int(req.n_arc) + int(req.n_bell)
    k = np.arange(n, dtype=float)
    eps, gam = float(req.epsilon), float(req.gamma)
    return {"x": k * (1.0 + 0.01 * eps), "r": 1.0 + 0.1 * k * math.sqrt(eps) + 0.002 * gam * k,
            "theta_B": 0.5 + 0.01 * eps - 0.1 * gam, "theta_max": 0.6,
            "end_mismatch": (0.0, 0.0), "exit_radius_error": 0.0, "b_minus_c_D": 0.1}


def _valid_sol(cf, complete=True):
    return SimpleNamespace(
        theta_E=0.2, rao_validity=SimpleNamespace(valid=True),
        reliability=SimpleNamespace(value="rao_variational_residual_solved"),
        thrust_coefficient=cf, converged=True,
        construction_diagnostics={"net_report": {}, "gate_report": {},
                                  "thrust_sanity": {"cde_reconstruction_complete": complete}})


class _ValidFake:
    """Valid-family point: cf = _cf_valid unless ``incomplete_above``."""

    def __init__(self, incomplete_above=None):
        self.incomplete_above = incomplete_above

    def __call__(self, request, *, warm_theta_b_deg=None, warm_label=None):
        eps, gam = float(request.epsilon), float(request.gamma)
        complete = not (self.incomplete_above is not None and eps > self.incomplete_above)
        sol = _valid_sol(_cf_valid(eps, gam), complete)
        return ws._Point(status="ok", sol=sol, stations=_stations(request),
                         signature=(100, 4, 20, 30), admissible=True, failures=(), label=3,
                         cf=ws._usable_cf(sol))


def _req(eps, gamma=1.24, length=80.0, derivatives=("epsilon", "gamma"), **kw):
    return ws.RaoWallRequest(epsilon=eps, gamma=gamma, length_pct=length,
                             derivatives=derivatives, **kw)


def test_usable_cf_requires_a_complete_surface():
    assert ws._usable_cf(_valid_sol(1.6, True)) == 1.6
    assert ws._usable_cf(_valid_sol(1.6, False)) is None
    assert ws._usable_cf(_valid_sol(float("nan"), True)) is None
    sol = _valid_sol(1.6, True)
    sol.construction_diagnostics.pop("thrust_sanity")
    assert ws._usable_cf(sol) is None
    cs = SimpleNamespace(complete=True, cf_cde=1.5)
    assert ws._usable_cf(SimpleNamespace(jump={}, control_surface=cs)) == 1.5
    cs.complete = False
    assert ws._usable_cf(SimpleNamespace(jump={}, control_surface=cs)) is None
    assert ws._usable_cf(SimpleNamespace(jump={}, control_surface=None)) is None


def test_valid_cf_derivative_is_central_with_the_stations(monkeypatch):
    monkeypatch.setattr(ws, "_solve_point", _ValidFake())
    ans = ws.solve_rao_wall_stations(_req(6.0, gamma=1.30))
    assert ans.ok and ans.derivatives_valid and not ans.derivative_refusal_reasons
    assert ans.fd_stencils == {"epsilon": "central", "gamma": "central"}
    assert ans.gates["cde_reconstruction_complete"]
    assert ans.d_cf_vac_boundary_d_p is None
    d = ans.d_cf_vac_cde_d_p
    assert d.shape == (2,)
    h = ws._step("epsilon", 6.0)
    # Central difference of log: exact derivative 0.03/eps, O(h^2) error.
    assert d[0] == pytest.approx(0.03 / 6.0, rel=1e-6)
    assert h < 6.0
    # Quadratic in gamma: the central difference is exact.
    assert d[1] == pytest.approx(-0.8 * (1.30 - 1.24), rel=1e-8)
    # Same through the two-call path.
    base = ws.solve_rao_wall_stations(_req(6.0, gamma=1.30, derivatives=()))
    assert base.d_cf_vac_cde_d_p.shape == (0,)
    der = ws.wall_station_derivatives(base, ("epsilon", "gamma"))
    merged = ws.merge_wall_station_derivatives(base, der)
    assert np.array_equal(merged.d_cf_vac_cde_d_p, ans.d_cf_vac_cde_d_p)
    assert merged.derivative_refusal_reasons == ans.derivative_refusal_reasons


def test_cf_derivative_one_sided_at_the_domain_edge(monkeypatch):
    monkeypatch.setattr(ws, "_solve_point", _ValidFake())
    ans = ws.solve_rao_wall_stations(_req(3.0, gamma=1.20))
    assert ans.fd_stencils == {"epsilon": "one_sided_plus", "gamma": "one_sided_plus"}
    # Second-order one-sided: exact for the quadratic gamma term.
    assert ans.d_cf_vac_cde_d_p[1] == pytest.approx(-0.8 * (1.20 - 1.24), rel=1e-8)
    assert ans.d_cf_vac_cde_d_p[0] == pytest.approx(0.01, rel=1e-5)


def test_incomplete_side_surface_refuses_only_the_cf_column(monkeypatch):
    monkeypatch.setattr(ws, "_solve_point", _ValidFake(incomplete_above=6.0))
    ans = ws.solve_rao_wall_stations(_req(6.0, gamma=1.30))
    assert ans.ok and ans.derivatives_valid          # the stations are fine
    assert math.isnan(ans.d_cf_vac_cde_d_p[0])
    assert ans.d_cf_vac_cde_d_p[1] == pytest.approx(-0.8 * 0.06, rel=1e-8)
    assert ans.derivative_refusal_reasons == ("cf_vac_cde:epsilon:surface_incomplete",)


def test_non_ok_answers_carry_nan_cf_fields():
    ans = ws.solve_rao_wall_stations(_req(2.0))
    assert ans.status == "outside_domain"
    assert ans.d_cf_vac_cde_d_p.shape == (2,) and np.all(np.isnan(ans.d_cf_vac_cde_d_p))
    assert ans.d_cf_vac_boundary_d_p is None
    d = ws.solve_rao_wall_stations(_req(2.0, family="def"))
    assert d.status == "def_refused"
    assert d.d_cf_vac_boundary_d_p.shape == (2,) and np.all(np.isnan(d.d_cf_vac_boundary_d_p))


# ----------------------------------------------------------------------
#  S12 (b): valid seed retry with the DEF (sigma-RK4) seed closure
# ----------------------------------------------------------------------


class _ValidClosureFake:
    """Stand-in for _solve_point_valid: the r-stepped seed is unresolved
    for eps <= ``unresolved_upto``; the retry closure always solves."""

    def __init__(self, unresolved_upto):
        self.unresolved_upto = unresolved_upto
        self.calls = []

    def __call__(self, request, *, warm_theta_b_deg, warm_label, seed_de_closure):
        eps = float(request.epsilon)
        self.calls.append((eps, seed_de_closure))
        if seed_de_closure == "valid" and eps <= self.unresolved_upto:
            return ws._Point(status="seed_unresolved", detail="fake: inner D not closed")
        sol = _valid_sol(_cf_valid(eps, float(request.gamma)))
        return ws._Point(status="ok", sol=sol, stations=_stations(request),
                         signature=(100, 4, 20, 30), admissible=True, failures=(), label=3,
                         cf=ws._usable_cf(sol), seed_de_closure=seed_de_closure)


def test_seed_unresolved_valid_point_is_retried_with_the_def_closure(monkeypatch):
    fake = _ValidClosureFake(unresolved_upto=10.0)
    monkeypatch.setattr(ws, "_solve_point_valid", fake)
    ans = ws.solve_rao_wall_stations(_req(6.0, derivatives=("epsilon",)))
    assert ans.ok and ans.gates["valid_seed_def_closure_retry"]
    assert "seed_de_closure='def_rao1999_no_jump'" in ans.detail
    assert ans.fd_stencils == {"epsilon": "central"} and ans.derivatives_valid
    # Base: r-step then retry; the sides go straight to the retry closure.
    assert fake.calls[:2] == [(6.0, "valid"), (6.0, ws.VALID_SEED_RETRY_CLOSURE)]
    assert all(c[1] == ws.VALID_SEED_RETRY_CLOSURE for c in fake.calls[2:])
    assert ws.VALID_SEED_RETRY_CLOSURE in ws.rv.SEED_DE_CLOSURES


def test_side_needing_the_retry_against_an_rstep_base_is_dirty(monkeypatch):
    eps = 6.0
    h = ws._step("epsilon", eps)
    fake = _ValidClosureFake(unresolved_upto=eps - 0.5 * h)   # only the -h side
    monkeypatch.setattr(ws, "_solve_point_valid", fake)
    ans = ws.solve_rao_wall_stations(_req(eps, derivatives=("epsilon",)))
    assert ans.ok and not ans.gates["valid_seed_def_closure_retry"]
    assert ans.fd_stencils == {"epsilon": "one_sided_plus"}
    assert "seed_closure_change" in ans.detail


def test_failed_retry_keeps_seed_unresolved(monkeypatch):
    def fake(request, *, warm_theta_b_deg, warm_label, seed_de_closure):
        return ws._Point(status="seed_unresolved", detail=f"fake {seed_de_closure}")

    monkeypatch.setattr(ws, "_solve_point_valid", fake)
    ans = ws.solve_rao_wall_stations(_req(6.0))
    assert ans.status == "seed_unresolved"
    assert "retry with seed_de_closure" in ans.detail


def test_seed_de_closure_config_is_validated():
    cfg = ws.rao_wall_config(_req(6.0), seed_de_closure="def_rao1999_no_jump")
    assert cfg.seed_de_closure == "def_rao1999_no_jump"
    assert ws.rao_wall_config(_req(6.0)).seed_de_closure == "valid"
    with pytest.raises(ValueError):
        ws.rao_wall_config(_req(6.0), seed_de_closure="sigma")


# ----------------------------------------------------------------------
#  DEF family: cf_vac_cde and cf_vac_boundary derivatives
# ----------------------------------------------------------------------


def _lmin(eps, gamma):
    return 40.0 + 2.0 * eps + 10.0 * (gamma - 1.24)


def _cfb(eps, gamma):
    return 1.55 + 0.03 * math.log(eps) + 0.02 * (gamma - 1.24) ** 2


def _cf_def(eps, gamma, length, l_min=None):
    short = (_lmin(eps, gamma) if l_min is None else l_min) - length
    return _cfb(eps, gamma) - 1.0e-3 * short - 2.0e-4 * short ** 2


def _def_sol(eps, gamma, length):
    return SimpleNamespace(
        theta_E=0.15,
        jump={"turn_rad": -0.05, "M_pre": 3.0, "theta_pre": 0.1, "M_post": 2.9,
              "theta_post": 0.05, "oblique_shock_p0_ratio": 0.9999, "margin_post": 0.01},
        topology=SimpleNamespace(D=SimpleNamespace(x=0.02, r=0.04)),
        bde_region=SimpleNamespace(def_fan_rows=12),
        audit={"mesh_complete": True, "measured_crossing_passes": True,
               "wall_monotone_x": True},
        control_surface=SimpleNamespace(complete=True, cf_cde=_cf_def(eps, gamma, length)))


def _def_point(request, *, warm_theta_b_deg=None, warm_label=None):
    eps, gam, length = float(request.epsilon), float(request.gamma), float(request.length_pct)
    sol = _def_sol(eps, gam, length)
    return ws._Point(status="ok", sol=sol, stations=_stations(request),
                     signature=(100, -1, 20, 30), admissible=True, failures=(), label=1,
                     cf=ws._usable_cf(sol))


class _BoundaryRef:
    """Stand-in for def_boundary_reference; records its calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, request, *, l_min_pct=None):
        eps, gam = float(request.epsilon), float(request.gamma)
        self.calls.append((eps, gam, l_min_pct))
        length = _lmin(eps, gam) if l_min_pct is None else float(l_min_pct)
        # The boundary Cf depends on the length it is built at (the
        # supplied-slope path must move the length with p).
        return _cfb(eps, gam) + 5.0e-3 * (length - _lmin(eps, gam)), length, "stand-in"


@pytest.fixture
def def_on(monkeypatch):
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    monkeypatch.setattr(ws, "_solve_point", _def_point)
    ref = _BoundaryRef()
    monkeypatch.setattr(ws, "def_boundary_reference", ref)
    return ref


def test_def_cf_and_boundary_derivatives_with_the_solver_lmin(def_on):
    eps, gam, L = 4.524, 1.24, 48.0
    ans = ws.solve_rao_wall_stations(_req(eps, gamma=gam, length=L, family="def"))
    assert ans.ok and ans.family == ws.FAMILY_DEF
    assert ans.def_jump["boundary_length_source"] == "rao_minimum_length"
    assert ans.cf_vac_boundary == pytest.approx(_cfb(eps, gam))
    assert not [r for r in ans.derivative_refusal_reasons if r.startswith("cf_")]
    # cf_vac_cde: central differences of the analytic DEF Cf.
    h = ws._step("epsilon", eps)
    fd = (_cf_def(eps + h, gam, L) - _cf_def(eps - h, gam, L)) / (2.0 * h)
    assert ans.d_cf_vac_cde_d_p[0] == pytest.approx(fd, rel=1e-12)
    # cf_vac_boundary: each side re-solves L_min (no l_min_pct passed), so
    # the result is the plain central difference of _cfb.
    assert ans.d_cf_vac_boundary_d_p[0] == pytest.approx(
        (_cfb(eps + h, gam) - _cfb(eps - h, gam)) / (2.0 * h), rel=1e-12)
    assert ans.d_cf_vac_boundary_d_p[1] == pytest.approx(0.04 * (gam - 1.24), abs=1e-12)
    assert all(c[2] is None for c in def_on.calls)


def test_def_boundary_derivative_with_a_supplied_lmin_and_slopes(def_on):
    eps, gam, L = 6.0, 1.30, 50.0
    l_sup = _lmin(eps, gam) + 0.3               # an MDO table value, slightly off
    ans = ws.solve_rao_wall_stations(
        _req(eps, gamma=gam, length=L, family="def"),
        boundary_length_pct=l_sup, boundary_length_slopes={"epsilon": 2.5})
    assert ans.ok
    assert ans.def_jump["boundary_length_source"] == "supplied"
    assert ans.def_jump["boundary_length_pct"] == l_sup
    assert ans.def_jump["boundary_d_length_pct_d_p"] == {"length_pct": 0.0, "epsilon": 2.5}
    assert ans.cf_vac_boundary == pytest.approx(_cfb(eps, gam) + 5e-3 * 0.3)
    h = ws._step("epsilon", eps)
    # Boundary built at l_sup + 2.5 (+-h): the stand-in's Cf moves with
    # 5e-3 (2.5 - 2) per unit eps on top of d _cfb / d eps.
    expect = ((_cfb(eps + h, gam) - _cfb(eps - h, gam)) / (2.0 * h)
              + 5.0e-3 * (2.5 - 2.0))
    assert ans.d_cf_vac_boundary_d_p[0] == pytest.approx(expect, rel=1e-9)
    # No supplied gamma slope: refused, not guessed.
    assert math.isnan(ans.d_cf_vac_boundary_d_p[1])
    assert "cf_vac_boundary:gamma:no_l_min_slope" in ans.derivative_refusal_reasons
    assert ans.derivatives_valid       # the station Jacobian is unaffected
    assert all(c[2] is not None for c in def_on.calls)


def test_def_length_column_of_the_boundary_derivative_is_zero(def_on):
    ans = ws.solve_rao_wall_stations(
        _req(5.0, gamma=1.24, length=45.0, family="def", derivatives=("length_pct",)))
    assert ans.ok
    assert ans.d_cf_vac_boundary_d_p.tolist() == [0.0]
    h = ws._step("length_pct", 45.0)
    fd = (_cf_def(5.0, 1.24, 45.0 + h) - _cf_def(5.0, 1.24, 45.0 - h)) / (2.0 * h)
    assert ans.d_cf_vac_cde_d_p[0] == pytest.approx(fd, rel=1e-10)


def test_valid_family_ignores_boundary_arguments(monkeypatch):
    monkeypatch.setattr(ws, "_solve_point", _ValidFake())
    ans = ws.solve_rao_wall_stations(_req(6.0), boundary_length_pct=55.0,
                                     boundary_length_slopes={"epsilon": 1.0})
    assert ans.ok and ans.d_cf_vac_boundary_d_p is None and ans.cf_vac_boundary is None
    with pytest.raises(ValueError):
        ws.solve_rao_wall_stations(_req(6.0), boundary_length_slopes=[1.0])


# ----------------------------------------------------------------------
#  def_boundary_reference: l_min_pct and the memo
# ----------------------------------------------------------------------


class _Counters:
    def __init__(self):
        self.lmin = 0
        self.shoot = []


@pytest.fixture
def fake_boundary_solver(monkeypatch):
    c = _Counters()

    def fake_lmin(eps, gamma, **kw):
        c.lmin += 1
        return SimpleNamespace(status="ok", length_pct=_lmin(eps, gamma),
                               d_length_pct_d_epsilon=2.0, d_length_pct_d_gamma=10.0,
                               detail="", theta_B_rad=0.6)

    def fake_shooting(config, **kw):
        c.shoot.append((config.epsilon, config.gamma, config.length_pct, config.n_kernel,
                        config.bd_interpolation))
        topo = SimpleNamespace(walk_diagnostics={"def_jump": {"status": "no_jump"}})
        return topo, SimpleNamespace(theta_B=0.6, length=config.length_pct,
                                     bd=config.bd_interpolation, n=config.n_kernel)

    def fake_cs(kernel, topo, *, gamma, Rt, pa_over_p0=0.0):
        cf = 1.5 + 1e-3 * kernel.length + (1e-4 if kernel.bd == "c1" else 0.0) + 1e-5 * kernel.n
        return SimpleNamespace(complete=True, cf_cde=cf, mass_residual_rel=0.0)

    monkeypatch.setattr(ws, "rao_minimum_length", fake_lmin)
    monkeypatch.setattr(dfb, "def_shooting", fake_shooting)
    monkeypatch.setattr(dfb, "def_control_surface_thrust", fake_cs)
    return c


def test_supplied_lmin_skips_the_minimum_length_solve(fake_boundary_solver):
    req = _req(4.524, length=48.0, family="def")
    cf, length, detail = ws.def_boundary_reference(req, l_min_pct=52.43)
    assert fake_boundary_solver.lmin == 0
    assert length == 52.43 and cf == pytest.approx(1.5 + 1e-3 * 52.43 + 1e-5 * 24)
    assert "no_jump" in detail
    with pytest.raises(ValueError):
        ws.def_boundary_reference(req, l_min_pct=float("nan"))


def test_boundary_memo_hits_and_never_aliases(fake_boundary_solver):
    c = fake_boundary_solver
    req = _req(4.524, length=48.0, family="def")
    a = ws.def_boundary_reference(req)
    b = ws.def_boundary_reference(ws.RaoWallRequest(       # other length, same boundary
        epsilon=4.524, gamma=1.24, length_pct=45.0, family="def"))
    assert a == b and c.lmin == 1 and len(c.shoot) == 1
    # A supplied length equal to the solver's L_min reuses the entry; any
    # other supplied length does not.
    assert ws.def_boundary_reference(req, l_min_pct=a[1]) == a and len(c.shoot) == 1
    assert ws.def_boundary_reference(req, l_min_pct=a[1] + 0.1)[0] != a[0]
    assert len(c.shoot) == 2
    # Resolution and BD rule are part of both keys.
    p36 = ws.def_boundary_reference(_req(4.524, length=48.0, family="def",
                                         resolution="prod36"))
    c1 = ws.def_boundary_reference(_req(4.524, length=48.0, family="def",
                                        bd_interpolation="c1"))
    assert p36[0] != a[0] and c1[0] != a[0] and p36[0] != c1[0]
    assert c.lmin == 2                       # c1 shares the linear L_min entry
    assert len(c.shoot) == 4
    assert {s[4] for s in c.shoot} == {"linear", "c1"}


def test_boundary_memo_is_bounded_lru(fake_boundary_solver):
    c = fake_boundary_solver
    req = _req(4.524, length=48.0, family="def")
    for k in range(ws.DEF_BOUNDARY_MEMO_MAX + 6):
        ws.def_boundary_reference(req, l_min_pct=50.0 + 0.01 * k)
    assert len(ws._BOUNDARY_MEMO) == ws.DEF_BOUNDARY_MEMO_MAX
    n = len(c.shoot)
    ws.def_boundary_reference(req, l_min_pct=50.0 + 0.01 * (ws.DEF_BOUNDARY_MEMO_MAX + 5))
    assert len(c.shoot) == n                 # most recent: a hit
    ws.def_boundary_reference(req, l_min_pct=50.0)
    assert len(c.shoot) == n + 1             # oldest: evicted, solved again
    assert ws.DEF_BOUNDARY_MEMO_MAX == 64


# ----------------------------------------------------------------------
#  S13: L_min seed and gamma-side fallbacks
# ----------------------------------------------------------------------


def _scripted_probe(table):
    def probe(theta, eps, gamma, *a, **k):
        for (lo, hi), st in table:
            if lo <= theta < hi:
                return st
        return "invalid_physical"
    return probe


def test_seed_bisection_stops_at_a_late_numerical_probe(monkeypatch):
    # Scan: valid to 34, invalid_physical at 36; bisections 35 (inv), 34.5
    # (valid), 34.75 (inv), then invalid_numerical at 34.625 (k = 3).
    table = [((0.0, 34.6), "valid"), ((34.6, 34.7), "invalid_numerical")]
    monkeypatch.setattr(ws, "_branch_probe", _scripted_probe(table))
    seed, why = ws._boundary_seed_theta_deg(3.0, 1.25, {}, 0.02, 0.03, 0.00764)
    assert seed == 34.5 and why.startswith("seed_note:")
    assert ws._LMIN_SEED_MIN_BISECTIONS == 3


def test_seed_bisection_early_numerical_probe_stays_seed_failed(monkeypatch):
    table = [((0.0, 34.9), "valid"), ((34.9, 35.1), "invalid_numerical")]
    monkeypatch.setattr(ws, "_branch_probe", _scripted_probe(table))
    seed, why = ws._boundary_seed_theta_deg(3.0, 1.25, {}, 0.02, 0.03, 0.00764)
    assert seed is None and why.startswith("seed_failed:")


def _fake_root_factory(fail_gammas=(), fail_warm_only=()):
    def L(eps, gamma):
        return 50.0 + eps + 30.0 * (gamma - 1.3) + 40.0 * (gamma - 1.3) ** 2

    def root(eps, gamma, seed, *a, **k):
        g = round(gamma, 9)
        if g in fail_gammas or (g in fail_warm_only and abs(seed - 33.0) > 1e-9):
            raise RuntimeError("fake boundary root failure")
        return SimpleNamespace(converged=True, boundary_limited=True,
                               length_pct=L(eps, gamma), z=np.array([math.radians(33.2)]),
                               derivatives_valid=True,
                               d_outputs_d_epsilon={"length_pct": 1.0},
                               topology_margin_epsilon={})
    return root, L


def test_gamma_derivative_one_sided_when_a_side_fails(monkeypatch):
    root, L = _fake_root_factory(fail_gammas=(round(1.351, 9),))
    monkeypatch.setattr(ws, "_boundary_root", root)
    monkeypatch.setattr(ws, "_boundary_seed_theta_deg", lambda *a, **k: (33.0, ""))
    a = ws.rao_minimum_length(3.0, 1.35)
    assert a.status == "ok"
    assert a.gamma_derivative_basis == "fd_resolve_one_sided_minus"
    # Second-order one-sided: exact for the quadratic L(gamma).
    assert a.d_length_pct_d_gamma == pytest.approx(30.0 + 80.0 * 0.05, rel=1e-6)
    assert "second-order one-sided" in a.detail


def test_gamma_side_rescanned_before_it_counts_as_failed(monkeypatch):
    # The warm seed (root theta - 0.125 deg) fails at gamma 1.351; the
    # side's own host scan (33.0 deg) succeeds -> central difference.
    root, L = _fake_root_factory(fail_warm_only=(round(1.351, 9),))
    monkeypatch.setattr(ws, "_boundary_root", root)
    monkeypatch.setattr(ws, "_boundary_seed_theta_deg", lambda *a, **k: (33.0, ""))
    a = ws.rao_minimum_length(3.0, 1.35)
    assert a.gamma_derivative_basis == "fd_resolve"
    assert a.d_length_pct_d_gamma == pytest.approx(30.0 + 80.0 * 0.05, rel=1e-6)
    assert "re-seeded from its host scan" in a.detail


def test_gamma_derivative_refused_when_both_sides_fail(monkeypatch):
    root, _ = _fake_root_factory(fail_gammas=(round(1.351, 9), round(1.349, 9)))
    monkeypatch.setattr(ws, "_boundary_root", root)
    monkeypatch.setattr(ws, "_boundary_seed_theta_deg", lambda *a, **k: (33.0, ""))
    a = ws.rao_minimum_length(3.0, 1.35)
    assert a.status == "ok" and math.isnan(a.d_length_pct_d_gamma)
    assert a.gamma_derivative_basis == "unavailable"


def test_seed_note_is_reported_in_the_detail(monkeypatch):
    root, _ = _fake_root_factory()
    monkeypatch.setattr(ws, "_boundary_root", root)
    monkeypatch.setattr(ws, "_boundary_seed_theta_deg",
                        lambda *a, **k: (33.0, "seed_note: test"))
    a = ws.rao_minimum_length(3.0, 1.25, gamma_derivative=False)
    assert a.status == "ok" and a.detail == "seed_note: test"
    assert a.seed_theta_B_deg == 33.0


# ----------------------------------------------------------------------
#  Slow: real solves (heavy_run)
# ----------------------------------------------------------------------


@pytest.fixture
def _release_jax():
    yield
    import gc

    import jax

    jax.clear_caches()
    gc.collect()


def _cold(req):
    return ws._solve_point(req)


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


@pytest.mark.slow
@pytest.mark.parametrize("gam,eps,L", [(1.4, 14.0, 68.0), (1.24, 4.524, 50.0),
                                       (1.4, 35.0, 78.0)])
def test_def_eps_derivatives_against_cold_central_differences(monkeypatch, _release_jax,
                                                              gam, eps, L):
    """S12 (c, e): at three DEF designs (the round-3 K5-B set), the
    fd_resolve answer (warm sides at h = FD_STEPS) against central
    differences of COLD re-solves at 2h:

    * station eps column: max|dr| / max|fd| <= 1e-5 (K5-B measured 4.4e-7
      at (1.24, 4.524, 50));
    * d_cf_vac_cde/deps: relative error <= 1e-4 (K5-B FD values 0.00499,
      0.03570, 0.00115 per unit eps);
    * d_cf_vac_boundary/deps (solver L_min re-solved at each side): cold
      2h central of def_boundary_reference, relative error <= 1e-4.
    DEF_FAMILY_AVAILABLE is monkeypatched True in this test only."""
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    req = ws.RaoWallRequest(epsilon=eps, gamma=gam, length_pct=L, family="def",
                            derivatives=("epsilon",))
    ans = ws.solve_rao_wall_stations(req)
    assert ans.ok and ans.family == ws.FAMILY_DEF, (ans.status, ans.detail)
    assert ans.fd_stencils == {"epsilon": "central"}
    assert ans.derivatives_valid and not ans.derivative_refusal_reasons
    h2 = 2.0 * ws._step("epsilon", eps)
    pts = {sg: _cold(ws._replace_param(req, "epsilon", eps + sg * h2)) for sg in (1.0, -1.0)}
    assert all(p.status == "ok" for p in pts.values())
    assert pts[1.0].signature == pts[-1.0].signature == ans.topology_signature
    fd_r = (pts[1.0].stations["r"] - pts[-1.0].stations["r"]) / (2.0 * h2)
    rel_r = float(np.max(np.abs(ans.jac_r[:, 0] - fd_r)) / np.max(np.abs(fd_r)))
    fd_cf = (pts[1.0].cf - pts[-1.0].cf) / (2.0 * h2)
    cfb = [ws.def_boundary_reference(ws._replace_param(req, "epsilon", eps + sg * h2))[0]
           for sg in (1.0, -1.0)]
    fd_cfb = (cfb[0] - cfb[1]) / (2.0 * h2)
    print(f"\nDEF ({gam}, {eps}, {L}): rel_err_r {rel_r:.3e}; d_cf_cde {ans.d_cf_vac_cde_d_p[0]:.8g}"
          f" vs {fd_cf:.8g}; d_cf_boundary {ans.d_cf_vac_boundary_d_p[0]:.8g} vs {fd_cfb:.8g};"
          f" timings {ans.timings_s}")
    assert rel_r <= 1e-5
    assert _rel(ans.d_cf_vac_cde_d_p[0], fd_cf) <= 1e-4
    assert _rel(ans.d_cf_vac_boundary_d_p[0], fd_cfb) <= 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("gam,eps,L,gamma_boundary", [
    (1.24, 4.524, 80.0, "topology_change"),
    (1.24, 6.0, 80.0, None),
    (1.4, 14.0, 80.0, "outside_domain"),
])
def test_valid_cf_derivative_against_cold_differences(
    _release_jax, gam, eps, L, gamma_boundary,
):
    """S12 (c): compare against independently cold re-solved wall points.

    Require central stencils at smooth points and retain the wider-step
    check there. A verified domain or topology edge requires a one-sided
    stencil, with the same error bound and all reference samples on the
    base branch. Keep the boundary thrust derivative absent.
    """
    req = ws.RaoWallRequest(epsilon=eps, gamma=gam, length_pct=L)
    ans = ws.solve_rao_wall_stations(req)
    assert ans.ok and ans.gates["cde_reconstruction_complete"], (ans.status, ans.detail)
    assert ans.d_cf_vac_boundary_d_p is None
    assert not [r for r in ans.derivative_refusal_reasons if r.startswith("cf_")]
    for col, name in enumerate(req.derivatives):
        value = req.parameter(name)
        h = ws._step(name, value)

        def point(offset):
            return _cold(ws._replace_param(req, name, value + offset))

        if name == "gamma" and gamma_boundary is not None:
            assert ans.fd_stencils[name] == "one_sided_minus", ans.detail
            if gamma_boundary == "outside_domain":
                assert value == ws.PROVIDER_GAMMA_DOMAIN[1] < value + h
                assert "fd_solve_outside_domain" in ans.detail
            else:
                positive = point(h)
                assert positive.status == "ok", positive.detail
                assert positive.signature != ans.topology_signature
                assert "topology_change" in ans.detail
            samples = (point(0.0), point(-h), point(-2.0 * h))
            assert all(p.status == "ok" and p.cf is not None
                       and p.signature == ans.topology_signature for p in samples)
            f0, f1, f2 = (p.cf for p in samples)
            fd = (3.0 * f0 - 4.0 * f1 + f2) / (2.0 * h)
        else:
            assert ans.fd_stencils[name] == "central", (name, ans.fd_stencils[name], ans.detail)
            h2 = 2.0 * h
            plus, minus = (point(h2), point(-h2))
            assert plus.status == minus.status == "ok"
            assert plus.cf is not None and minus.cf is not None
            fd = (plus.cf - minus.cf) / (2.0 * h2)
        print(f"\nvalid ({gam}, {eps}, {L}) {name}: {ans.d_cf_vac_cde_d_p[col]:.8g} vs {fd:.8g}")
        assert _rel(ans.d_cf_vac_cde_d_p[col], fd) <= 1e-4


@pytest.mark.slow
def test_c1_central_stencils_at_eps_3p5_match_cold_differences(_release_jax):
    """S16 (optional pin, evidence for the owner's c1 decision; no default
    change): under bd_interpolation='c1' the eps 3.5 / gamma 1.24 / L80 /
    prod24 design takes central stencils in both columns (the linear rule
    takes one-sided stencils there: a D crossing of a BD node), and
    d(theta_B)/dp agrees with central differences of cold re-solves at the
    same h within 1e-4 relative (round-3 lead measurement: 6.6e-6 eps,
    2.1e-5 gamma)."""
    req = ws.RaoWallRequest(epsilon=3.5, gamma=1.24, length_pct=80.0, bd_interpolation="c1")
    ans = ws.solve_rao_wall_stations(req)
    assert ans.ok, (ans.status, ans.detail)
    assert ans.fd_stencils == {"epsilon": "central", "gamma": "central"}
    for col, name in enumerate(req.derivatives):
        h = ws._step(name, req.parameter(name))
        th = [_cold(ws._replace_param(req, name, req.parameter(name) + sg * h)).stations["theta_B"]
              for sg in (1.0, -1.0)]
        fd = (th[0] - th[1]) / (2.0 * h)
        print(f"\nc1 eps 3.5 {name}: {ans.d_theta_B_d_p[col]:.10g} vs cold {fd:.10g}")
        assert _rel(ans.d_theta_B_d_p[col], fd) <= 1e-4


def test_def_boundary_eps_column_uses_the_memoised_implicit_slope(def_on, monkeypatch):
    """With a memoised solver L_min (its implicit dL/deps), the eps column is
    built at L_min + slope (+-h) (two boundary shootings, no L_min
    re-solves); gamma (no implicit slope) re-solves L_min at each side."""
    eps, gam, L = 4.524, 1.24, 48.0
    monkeypatch.setattr(ws, "_peek_eps_slope", lambda request: 2.0)
    ans = ws.solve_rao_wall_stations(_req(eps, gamma=gam, length=L, family="def"))
    assert ans.def_jump["boundary_d_length_pct_d_p"]["epsilon"] == 2.0
    h = ws._step("epsilon", eps)
    # The stand-in's L_min slope is exactly 2, so the predictor lands on it.
    assert ans.d_cf_vac_boundary_d_p[0] == pytest.approx(
        (_cfb(eps + h, gam) - _cfb(eps - h, gam)) / (2.0 * h), rel=1e-9)
    eps_calls = [c for c in def_on.calls if c[0] != eps]
    assert eps_calls and all(c[2] is not None for c in eps_calls)
    gam_calls = [c for c in def_on.calls if c[0] == eps and c[1] != gam]
    assert gam_calls and all(c[2] is None for c in gam_calls)
