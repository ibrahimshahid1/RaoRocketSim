"""IBR-53 round 2 / S7: wall_stations as the single source for the MDO.

Fast tests replace the host solve (``wall_stations._solve_point``) by an
analytic stand-in, so the contract logic is pinned without a BVP solve:

* ``solve_rao_wall_stations(derivatives=names)`` is bit-identical to the
  base solve merged with ``wall_station_derivatives(base, names)``;
* a side outside the provider domain is dirty, so the eps 3.0 domain edge
  gives a ``one_sided_plus`` stencil, not a refusal;
* a failed warm side is retried cold once;
* a topology change on one side gives the second-order one-sided stencil;
* admissibility flags and the endpoint checks are set from fake solutions.

Slow tests (heavy_run) check the same identity on real solves at eps 4.524
and 6 (gamma 1.24, L80, prod24), and that the stations equal the MDO
provider's host stations.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.wall_stations as ws


@pytest.fixture(autouse=True)
def _bounded_jax_memory():
    """IBR-53 S10 (e): release JAX compile caches and Python garbage after
    every test.  The slow tests solve many distinct designs (each BVP
    compiles its own JAX kernels); without this the module peaked at a
    5.53 GB footprint (round-1 lead run j6_slow_ws.log).  Behaviour of the
    tests is unchanged; only memory between tests is released."""
    yield
    import gc

    import jax

    jax.clear_caches()
    gc.collect()


# ----------------------------------------------------------------------
#  Analytic stand-in for one host solve
# ----------------------------------------------------------------------


def _fake_sol():
    return SimpleNamespace(
        theta_E=0.2, rao_validity=SimpleNamespace(valid=True),
        reliability=SimpleNamespace(value="rao_variational_residual_solved"),
        thrust_coefficient=1.6, converged=True,
        construction_diagnostics={"net_report": {}, "gate_report": {}},
    )


def _fake_stations(req):
    n = int(req.n_arc) + int(req.n_bell)
    k = np.arange(n, dtype=float)
    eps, gam = float(req.epsilon), float(req.gamma)
    x = k * (1.0 + 0.01 * eps) + 0.003 * gam * k
    r = 1.0 + 0.1 * k * math.sqrt(eps) + 0.002 * gam * k ** 2
    return {"x": x, "r": r, "theta_B": 0.5 + 0.01 * eps - 0.1 * gam,
            "theta_max": 0.6, "end_mismatch": (0.0, 0.0), "exit_radius_error": 0.0,
            "b_minus_c_D": 0.1}


class _FakeSolver:
    """Signature changes when eps crosses a multiple of 0.1 (a fake D-node
    crossing); ``fail_warm_above`` makes warm solves above that eps fail."""

    def __init__(self, fail_warm_above=None, inadmissible_above=None):
        self.calls = []
        self.fail_warm_above = fail_warm_above
        self.inadmissible_above = inadmissible_above

    def __call__(self, request, *, warm_theta_b_deg=None, warm_label=None):
        self.calls.append((float(request.epsilon), float(request.gamma), warm_theta_b_deg))
        eps = float(request.epsilon)
        if (self.fail_warm_above is not None and warm_theta_b_deg is not None
                and eps > self.fail_warm_above):
            return ws._Point(status="solve_failed", detail="fake warm failure")
        admissible = not (self.inadmissible_above is not None and eps > self.inadmissible_above)
        return ws._Point(
            status="ok", sol=_fake_sol(), stations=_fake_stations(request),
            signature=(100, int(math.floor(eps * 10.0)), 20, 30),
            admissible=admissible, failures=() if admissible else ("lm_success",), label=3)


def _req(eps, gamma=1.24, derivatives=("epsilon", "gamma")):
    return ws.RaoWallRequest(epsilon=eps, gamma=gamma, length_pct=80.0,
                             derivatives=derivatives)


def test_two_call_paths_are_bit_identical(monkeypatch):
    fake = _FakeSolver()
    monkeypatch.setattr(ws, "_solve_point", fake)
    names = ("epsilon", "gamma")
    full = ws.solve_rao_wall_stations(_req(4.55, derivatives=names))
    base = ws.solve_rao_wall_stations(_req(4.55, derivatives=()))
    assert base.ok and base.n_host_solves == 1 and base.jac_r.shape == (14, 0)
    assert base.topology_signature == (100, 45, 20, 30) and base.admissible
    d = ws.wall_station_derivatives(base, names)
    merged = ws.merge_wall_station_derivatives(base, d)
    assert full.ok and full.derivatives_valid and merged.derivatives_valid
    for attr in ("x_over_rt", "r_over_rt", "jac_x", "jac_r", "d_theta_B_d_p"):
        a, b = getattr(full, attr), getattr(merged, attr)
        assert a.shape == b.shape and np.array_equal(a, b), attr
    assert full.fd_stencils == merged.fd_stencils == {"epsilon": "central", "gamma": "central"}
    assert full.topology_margin == merged.topology_margin
    assert full.warm_state.d_theta_B_d_p == merged.warm_state.d_theta_B_d_p
    assert full.model_identity == merged.model_identity
    assert full.request == merged.request
    assert full.n_host_solves == merged.n_host_solves == 5
    # Analytic check of the central columns: d theta_B / d eps = 0.01,
    # d theta_B / d gamma = -0.1; dr_k/d gamma = 0.002 k^2.
    assert d.d_theta_B_d_p[0] == pytest.approx(0.01, rel=1e-9)
    assert d.d_theta_B_d_p[1] == pytest.approx(-0.1, rel=1e-9)
    k = np.arange(14.0)
    assert np.allclose(d.jac_r[:, 1], 0.002 * k ** 2, rtol=1e-8, atol=1e-12)
    assert np.allclose(d.jac_r[:, 0], 0.05 * k / math.sqrt(4.55), rtol=1e-6, atol=1e-12)


def test_domain_edge_is_one_sided_plus_not_a_refusal(monkeypatch):
    fake = _FakeSolver()
    monkeypatch.setattr(ws, "_solve_point", fake)
    ans = ws.solve_rao_wall_stations(_req(3.0, gamma=1.20))
    assert ans.ok and ans.derivatives_valid, ans.derivative_refusal_reasons
    assert ans.fd_stencils == {"epsilon": "one_sided_plus", "gamma": "one_sided_plus"}
    # No solve below the domain edge.
    assert min(c[0] for c in fake.calls) >= ws.PROVIDER_EPSILON_DOMAIN[0]
    assert min(c[1] for c in fake.calls) >= ws.PROVIDER_GAMMA_DOMAIN[0]
    h = ws._step("epsilon", 3.0)
    assert ans.topology_margin["epsilon"] == (0.0, 2.0 * h)
    assert "outside_domain" in ans.detail
    # Second-order one-sided stencil is exact for theta_B (linear) and the
    # quadratic gamma term.
    assert ans.d_theta_B_d_p[0] == pytest.approx(0.01, rel=1e-9)
    assert ans.d_theta_B_d_p[1] == pytest.approx(-0.1, rel=1e-9)
    assert np.allclose(ans.jac_r[:, 1], 0.002 * np.arange(14.0) ** 2, rtol=1e-8, atol=1e-12)


def test_topology_change_on_one_side_uses_the_one_sided_stencil(monkeypatch):
    monkeypatch.setattr(ws, "_solve_point", _FakeSolver())
    eps = 4.5995  # +h = 4.6009 crosses the fake node at 4.6
    ans = ws.solve_rao_wall_stations(_req(eps, derivatives=("epsilon",)))
    assert ans.fd_stencils == {"epsilon": "one_sided_minus"}
    assert ans.derivatives_valid
    assert "topology_change" in ans.detail
    h = ws._step("epsilon", eps)
    assert ans.topology_margin["epsilon"] == (2.0 * h, 0.0)
    # One-sided O(h^2) error of the sqrt term only.
    k = np.arange(14.0)
    assert np.allclose(ans.jac_r[:, 0], 0.05 * k / math.sqrt(eps), rtol=1e-6, atol=1e-10)


def test_both_sides_dirty_refuses_the_column(monkeypatch):
    class _Kinky(_FakeSolver):
        def __call__(self, request, **kw):
            p = super().__call__(request, **kw)
            if abs(float(request.epsilon) - 4.55) > 1e-12:
                p.signature = (101,) + tuple(p.signature[1:])
            return p

    monkeypatch.setattr(ws, "_solve_point", _Kinky())
    ans = ws.solve_rao_wall_stations(_req(4.55, derivatives=("epsilon",)))
    assert ans.ok and not ans.derivatives_valid
    assert ans.derivative_refusal_reasons == ("epsilon:topology_change",)
    assert ans.fd_stencils == {"epsilon": "unavailable"}
    assert np.all(np.isnan(ans.jac_r))


def test_failed_warm_side_is_retried_cold(monkeypatch):
    fake = _FakeSolver(fail_warm_above=4.55)
    monkeypatch.setattr(ws, "_solve_point", fake)
    base = ws.solve_rao_wall_stations(_req(4.55, derivatives=()))
    d = ws.wall_station_derivatives(base, ("epsilon",))
    assert d.cold_retries == 1
    assert d.stencils == {"epsilon": "central"} and d.derivatives_valid
    cold_calls = [c for c in fake.calls if c[2] is None]
    assert len(cold_calls) == 2  # the cold base solve + the cold retry
    assert d.n_host_solves == 3


def test_inadmissible_side_against_admissible_base_is_dirty(monkeypatch):
    fake = _FakeSolver(inadmissible_above=4.55)
    monkeypatch.setattr(ws, "_solve_point", fake)
    ans = ws.solve_rao_wall_stations(_req(4.55, derivatives=("epsilon",)))
    assert ans.admissible
    assert ans.fd_stencils == {"epsilon": "one_sided_minus"}
    assert "fd_side_not_admissible" in ans.detail
    assert ans.n_host_solves == 1 + 2 + 1 + 1  # base, +h warm+cold, -h, -2h


def test_derivatives_of_a_non_ok_base_are_refused():
    base = ws.solve_rao_wall_stations(_req(2.0))
    assert base.status == "outside_domain"
    d = ws.wall_station_derivatives(base, ("epsilon", "gamma"))
    assert not d.derivatives_valid and d.n_host_solves == 0
    assert d.refusal_reasons == ("epsilon:status:outside_domain", "gamma:status:outside_domain")
    assert d.stencils == {"epsilon": "unavailable", "gamma": "unavailable"}
    with pytest.raises(ValueError):
        ws.wall_station_derivatives(base, ("Rt",))
    with pytest.raises(ValueError):
        ws.wall_station_derivatives(base, ("epsilon", "epsilon"))


# ----------------------------------------------------------------------
#  Admissibility and endpoint checks from fake solutions
# ----------------------------------------------------------------------


def _adm_sol(*, valid=True, mesh=True, cross=True, opt=True, mass=1e-4, length=1e-5):
    return SimpleNamespace(
        rao_validity=SimpleNamespace(valid=valid),
        construction_diagnostics={"net_report": {
            "bde_physical_mesh_complete": mesh, "measured_crossing_passes": cross}},
        control_surface=SimpleNamespace(optimizer_success=opt),
        residuals=SimpleNamespace(mass_residual_rel=mass, length_residual_rel=length),
    )


def test_admissibility_flags_from_fake_solutions():
    req = _req(4.524)
    tol = ws.RESOLUTION_PROFILES[req.resolution]["residual_tol"]
    assert ws.admissibility(_adm_sol(), req) == (True, ())
    cases = [
        (dict(valid=False), ("rao_valid",)),
        (dict(mesh=False), ("bde_mesh_complete",)),
        (dict(cross=False), ("bde_crossings",)),
        (dict(opt=False), ("lm_success",)),
        (dict(mass=2.0 * tol), ("lm_success",)),
        (dict(length=-2.0 * tol), ("lm_success",)),
        (dict(length=float("nan")), ("lm_success",)),
        (dict(valid=False, cross=False), ("rao_valid", "bde_crossings")),
    ]
    for kw, fails in cases:
        assert ws.admissibility(_adm_sol(**kw), req) == (False, fails), kw
    sol = _adm_sol()
    sol.rao_validity = None
    assert ws.admissibility(sol, req) == (False, ("rao_valid",))


def _endpoint_sol(req, *, x_scale=1.0, r_offset=0.0):
    """A B->E wall: a cubic from B (slope tan theta_B) to E (slope tan 8 deg)."""
    Rt = ws.RT_CANONICAL
    theta_b = math.radians(30.0)
    rd = req.rd_over_rt
    xb, rb = rd * math.sin(theta_b), 1.0 + rd * (1.0 - math.cos(theta_b))
    xe, re = req.x_exit_over_rt * x_scale, math.sqrt(req.epsilon) + r_offset
    te = math.radians(8.0)
    s = np.linspace(0.0, 1.0, 12)[1:]
    h = xe - xb
    x = xb + s * h
    r = ((2 * s**3 - 3 * s**2 + 1) * rb + (s**3 - 2 * s**2 + s) * h * math.tan(theta_b)
         + (-2 * s**3 + 3 * s**2) * re + (s**3 - s**2) * h * math.tan(te))
    dr = ((6 * s**2 - 6 * s) * rb + (3 * s**2 - 4 * s + 1) * h * math.tan(theta_b)
          + (-6 * s**2 + 6 * s) * re + (3 * s**2 - 2 * s) * h * math.tan(te)) / h
    nodes = [SimpleNamespace(x=xi * Rt, r=ri * Rt, theta=math.atan(di))
             for xi, ri, di in zip(x, r, dr)]
    return SimpleNamespace(construction_diagnostics={"bde_artifacts": {
        "kernel": SimpleNamespace(theta_B=theta_b),
        "bde_region": SimpleNamespace(wall_contour=nodes, rows=[]),
        "nasa_topology": SimpleNamespace(D=SimpleNamespace(M=2.5, theta=0.3)),
    }}, theta_N=theta_b)


def test_endpoint_checks():
    req = _req(4.524)
    st = ws._stations_from_solution(_endpoint_sol(req), req)
    assert st["x"][-1] == req.x_exit_over_rt and st["r"][-1] == math.sqrt(req.epsilon)
    assert abs(st["exit_radius_error"]) < 1e-12
    # Ends short by 0.5 % of the span: refused.
    with pytest.raises(ws.StationEndpointMismatch, match="short of the exit plane"):
        ws._stations_from_solution(_endpoint_sol(req, x_scale=0.995), req)
    # Ends short by less than EXIT_SPAN_REL_TOL: accepted (extrapolated cubic).
    ws._stations_from_solution(_endpoint_sol(req, x_scale=1.0 - 1e-5), req)
    # Exit radius off by 2e-3 Rt: refused.
    with pytest.raises(ws.StationEndpointMismatch, match="misses sqrt"):
        ws._stations_from_solution(_endpoint_sol(req, r_offset=2e-3), req)


def test_endpoint_mismatch_is_a_typed_status(monkeypatch):
    def fake_solve(config):
        return "ok", _endpoint_sol(_req(4.524), x_scale=0.99), ""

    monkeypatch.setattr(ws, "_solve", fake_solve)
    ans = ws.solve_rao_wall_stations(_req(4.524))
    assert ans.status == "endpoint_mismatch" and not ans.ok
    assert "short of the exit plane" in ans.detail
    assert np.all(np.isnan(ans.r_over_rt)) and not ans.admissible


def test_public_constants_for_the_mdo():
    assert ws.RT_CANONICAL == 0.02
    assert ws.PROVIDER_EPSILON_DOMAIN == (3.0, 50.0)
    assert ws.PROVIDER_GAMMA_DOMAIN[1] == 1.40
    assert ws.EXIT_SPAN_REL_TOL == 1e-3 and ws.EXIT_RADIUS_TOL_OVER_RT == 1e-3
    assert set(ws.FD_STEPS) == set(ws.DERIVATIVE_PARAMETERS)
    for prof in ws.RESOLUTION_PROFILES.values():
        assert prof["kernel_seed_abs_tol"] == 1e-8 and prof["kernel_seed_max_iter"] == 16
    assert ws._topology_signature is ws.topology_signature
    # S8: stage 3 landed, the DEF wall (stage 4) did not.
    assert ws.DEF_FAMILY_AVAILABLE is False
    ans = ws.solve_rao_wall_stations(ws.RaoWallRequest(
        epsilon=4.524, gamma=1.24, length_pct=50.0, family="def"))
    assert ans.status == "def_refused" and not ans.ok and ans.n_host_solves == 0


def _signature_sol(walk_interp, d_fraction):
    """Minimal solved-topology stand-in for topology_signature."""
    bd = tuple(SimpleNamespace(x=0.001 * k, r=0.02 - 0.0004 * k) for k in range(30))
    topo = SimpleNamespace(BD=bd, d_fraction=d_fraction,
                           walk_diagnostics=({"bd_interpolation": walk_interp}
                                             if walk_interp else None))
    kernel = SimpleNamespace(rrcs=[None] * 77)
    region = SimpleNamespace(rows=[None] * 41, wall_contour=[None] * 55)
    return SimpleNamespace(construction_diagnostics={"bde_artifacts": {
        "kernel": kernel, "nasa_topology": topo, "bde_region": region}})


def test_c1_signature_omits_the_bd_segment():
    """S9 (c): under 'c1' D crossing a BD node is smooth, so the fd_resolve
    guard must not flag it; the segment entry is -1 (from the walk
    diagnostics or the explicit argument), and only the other entries can
    change.  Under 'linear' two fractions on different segments differ."""
    a = ws.topology_signature(_signature_sol(None, 0.10))
    b = ws.topology_signature(_signature_sol(None, 0.20))
    assert a[1] != b[1] and a[0] == b[0] and a[2:] == b[2:]
    c = ws.topology_signature(_signature_sol("c1", 0.10))
    d = ws.topology_signature(_signature_sol("c1", 0.20))
    assert c == d and c[1] == -1
    assert ws.topology_signature(_signature_sol(None, 0.10), bd_interpolation="c1")[1] == -1


# ----------------------------------------------------------------------
#  Slow: real solves
# ----------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("eps", [4.524, 6.0])
def test_base_plus_derivatives_equals_the_one_call_answer(eps):
    names = ("epsilon", "gamma")
    full = ws.solve_rao_wall_stations(_req(eps, derivatives=names))
    base = ws.solve_rao_wall_stations(_req(eps, derivatives=()))
    assert full.ok and base.ok, (full.detail, base.detail)
    assert full.admissible and base.admissible, base.admissibility_failures
    assert base.topology_signature == full.topology_signature
    merged = ws.merge_wall_station_derivatives(base, ws.wall_station_derivatives(base, names))
    assert merged.fd_stencils == full.fd_stencils
    for attr in ("x_over_rt", "r_over_rt", "jac_x", "jac_r", "d_theta_B_d_p"):
        a, b = getattr(full, attr), getattr(merged, attr)
        err = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
        scale = max(float(np.nanmax(np.abs(a))) if a.size else 1.0, 1.0)
        print(f"eps {eps} {attr}: max |diff| {err:.3g}")
        assert err <= 1e-12 * scale, (attr, err)


@pytest.mark.slow
def test_stations_equal_the_mdo_provider_host_stations():
    provider = pytest.importorskip("lrekit.optimization.rao_bvp_provider")
    for eps in (4.524, 6.0):
        ans = ws.solve_rao_wall_stations(_req(eps, derivatives=()))
        assert ans.ok
        out = provider.host_solve({
            "epsilon": eps, "gamma": 1.24, "length_pct": 80.0, "ru_over_rt": 1.5,
            "rd_over_rt": 0.382, "n_arc": 4, "n_bell": 10, "resolution": "prod24",
            "family": "valid"})
        assert out["status"] == "ok", out.get("message")
        for key, mine in (("x_over_rt", ans.x_over_rt), ("r_over_rt", ans.r_over_rt)):
            err = float(np.max(np.abs(np.asarray(out[key]) - mine)))
            print(f"eps {eps} {key}: provider - wall_stations {err:.3g} Rt")
            assert err <= 1e-12, (eps, key, err)
        assert tuple(out["topology_signature"]) == ans.topology_signature
        assert ans.admissible == (out["status"] == "ok")
