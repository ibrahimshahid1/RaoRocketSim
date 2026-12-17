"""Gates for the Rao BVP MDO contour provider (IBR-53 W6, M1/M2).

Fast tests replace the host solver by an analytic stand-in (in-process
worker), so they exercise the JAX boundary, the memo, the lazy fd_resolve
Jacobian, the typed failure outcome and the job wiring without a 15 s BVP
solve.  Tests marked ``slow`` run the real fixed-end Rao/MOC BVP.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401 -- x64 before JAX arrays
import jax
import jax.numpy as jnp

import lrekit.optimization.rao_bvp_provider as rbp
from lrekit.components.nozzle.solvers import wall_stations as ws
from lrekit.optimization.engine import solve_engine
from lrekit.optimization.grid import GridTopology, build_station_grid
from lrekit.optimization.job import (
    ArchitectureSelection,
    EngineJobSpec,
    JobValidationError,
    MissionRequest,
    ModelSelection,
    ObjectiveRequest,
    VariableRequest,
    resolve_engine_job,
)
from lrekit.optimization.nozzle import (
    ANALYTIC_TOP_PROVIDER_ID,
    RAO_BVP_MODEL_CODE,
    RAO_BVP_PROVIDER_ID,
    ContourOutcomeReason,
    evaluate_contour,
    provider_design_space,
    resolve_contour_provider,
)
from lrekit.optimization.schema import DesignVector, MissionSpec, default_design_space


def _design(eps: float = 4.6) -> DesignVector:
    return DesignVector(
        Pc=jnp.asarray(3.0e6),
        eps=jnp.asarray(eps),
        dp_f_frac=jnp.asarray(0.2),
        dp_o_frac=jnp.asarray(0.2),
        D_pintle=jnp.asarray(0.020),
        N_rpm=jnp.asarray(30000.0),
        channel_width=jnp.asarray(5.0e-4),
        channel_height=jnp.asarray(1.5e-3),
        film_frac=jnp.asarray(0.10),
        t_wall=jnp.asarray(8.0e-4),
    )


# --------------------------------------------------------------------------- #
# Analytic stand-in for the host solver                                       #
# --------------------------------------------------------------------------- #
# IBR-53 M7: the provider's backend is the solver track's wall_stations API,
# so the stand-in replaces wall_stations._solve_point -- the solver's
# documented test seam (tests/components/nozzle/test_rao_wall_stations_s7.py
# fakes the same function) -- and the REAL wall_stations orchestration
# (solve_rao_wall_stations, wall_station_derivatives: warm sides, cold
# retries, topology guard, one-sided stencil) runs on top of it.
def _fake_sol(reliability: str = "rao_variational_residual_solved"):
    return SimpleNamespace(
        theta_E=0.2,
        rao_validity=SimpleNamespace(valid=True),
        reliability=SimpleNamespace(value=reliability),
        thrust_coefficient=1.6,
        converged=True,
        construction_diagnostics={
            "net_report": {}, "gate_report": {},
            "internal_shock": {"present": False, "basis": "stand-in"},
        },
    )


class _FakeSolver:
    """Smooth analytic stations with the real layout, as ws._Point objects.

    ``signature(eps)``, ``admissible(eps, warm)`` and ``reliability`` let a
    test script topology changes, failed warm sides and unpromoted contours.
    """

    def __init__(self, status: str = "ok", *, signature=None, admissible=None,
                 reliability: str = "rao_variational_residual_solved") -> None:
        self.status = status
        self.signature = signature or (lambda eps: (1, 1, 1, 1))
        self.admissible = admissible or (lambda eps, warm: True)
        self.reliability = reliability
        self.calls: list[tuple[float, float, bool]] = []

    @staticmethod
    def stations(eps: float, gamma: float, *, rd: float = 0.382, n_arc: int = 4,
                 n_bell: int = 10, length_pct: float = 80.0):
        theta_b = 0.30 + 0.012 * eps + 0.2 * (gamma - 1.24)
        t = np.arange(n_arc) / n_arc * theta_b
        x_arc = rd * np.sin(t)
        r_arc = 1.0 + rd * (1.0 - np.cos(t))
        x_b = rd * math.sin(theta_b)
        r_b = 1.0 + rd * (1.0 - math.cos(theta_b))
        x_e = length_pct / 100.0 * (math.sqrt(eps) - 1.0) / (
            math.tan(math.radians(15.0))
        )
        s = np.linspace(0.0, 1.0, n_bell)
        x_bell = x_b + s * (x_e - x_b)
        bulge = 1.0 + 0.05 * gamma * s * (1.0 - s)
        r_bell = r_b + (math.sqrt(eps) - r_b) * (1.0 - (1.0 - s) ** 2) * bulge
        r_bell[-1] = math.sqrt(eps)
        return theta_b, np.concatenate([x_arc, x_bell]), np.concatenate([r_arc, r_bell])

    def __call__(self, request, *, warm_theta_b_deg=None, warm_label=None):
        eps, gamma = float(request.epsilon), float(request.gamma)
        warm = warm_theta_b_deg is not None
        self.calls.append((eps, gamma, warm))
        if self.status != "ok":
            return ws._Point(status=self.status, detail="forced")
        theta_b, x, r = self.stations(
            eps, gamma, rd=float(request.rd_over_rt), n_arc=int(request.n_arc),
            n_bell=int(request.n_bell), length_pct=float(request.length_pct),
        )
        admissible = bool(self.admissible(eps, warm))
        return ws._Point(
            status="ok", sol=_fake_sol(self.reliability),
            stations={"x": x, "r": r, "theta_B": theta_b, "theta_max": theta_b,
                      "end_mismatch": (0.0, 0.0), "exit_radius_error": 0.0,
                      "b_minus_c_D": 1.0},
            signature=tuple(self.signature(eps)), admissible=admissible,
            failures=() if admissible else ("lm_success",), label=1,
        )


class _FakeMinimumLength:
    """Smooth stand-in for wall_stations.rao_minimum_length."""

    def __init__(self, status: str = "ok") -> None:
        self.status = status
        self.calls: list[tuple[float, float]] = []

    def __call__(self, request):
        eps, gamma = float(request["epsilon"]), float(request["gamma"])
        self.calls.append((eps, gamma))
        return {"status": self.status,
                "length_pct": 40.0 + 2.0 * eps + 10.0 * (gamma - 1.24),
                "d_eps": 2.0, "d_gamma": 10.0, "solve_s": 0.0,
                "model_identity": "stand-in"}


# IBR-53 M11: a stand-in for both families.  The valid family answers
# 'minimum_length' below its boundary L_min_valid(eps, gamma); the DEF family
# answers 'valid_region' at or above L_min_def(eps, gamma) and otherwise a
# DEF contour with a smooth analytic C-D'-E vacuum Cf.  Both boundaries
# default to the _FakeMinimumLength row (40 + 2 eps + 10 (gamma - 1.24)), and
# a test may offset either to script a wrong prediction or a disagreement.
def _fake_lmin_pct(eps: float, gamma: float) -> float:
    return 40.0 + 2.0 * eps + 10.0 * (gamma - 1.24)


def _fake_cf_boundary(eps: float, gamma: float) -> float:
    return 1.55 + 0.03 * math.log(eps) + 0.02 * (gamma - 1.24)


def _fake_cf_def(eps: float, gamma: float, length_pct: float) -> float:
    short = _fake_lmin_pct(eps, gamma) - length_pct
    return _fake_cf_boundary(eps, gamma) - 1.0e-3 * short - 2.0e-4 * short ** 2


def _fake_multiplier(eps: float, gamma: float, length_pct: float) -> float:
    if length_pct >= _fake_lmin_pct(eps, gamma):
        return 1.0
    return _fake_cf_def(eps, gamma, length_pct) / _fake_cf_boundary(eps, gamma)


def _fake_multiplier_d_eps(eps: float, gamma: float, length_pct: float) -> float:
    """Analytic d m / d eps on the DEF branch (dL_min/deps = 2)."""
    cfb = _fake_cf_boundary(eps, gamma)
    short = _fake_lmin_pct(eps, gamma) - length_pct
    d_cfb = 0.03 / eps
    d_cfd = d_cfb - 1.0e-3 * 2.0 - 4.0e-4 * short * 2.0
    return (d_cfd * cfb - _fake_cf_def(eps, gamma, length_pct) * d_cfb) / cfb ** 2


def _fake_def_sol(eps: float, gamma: float, length_pct: float):
    cf = _fake_cf_def(eps, gamma, length_pct)
    return SimpleNamespace(
        theta_E=0.15,
        jump={"turn_rad": 0.01, "M_pre": 3.0, "theta_pre": 0.1, "M_post": 2.9,
              "theta_post": 0.09, "oblique_shock_p0_ratio": 0.9999,
              "margin_post": 0.01},
        topology=SimpleNamespace(D=SimpleNamespace(x=0.02, r=0.04)),
        bde_region=SimpleNamespace(def_fan_rows=3),
        audit={"mesh_complete": True, "measured_crossing_passes": True,
               "wall_monotone_x": True},
        control_surface=SimpleNamespace(complete=True, cf_cde=cf),
    )


class _FakeFamilySolver(_FakeSolver):
    """_FakeSolver for both wall_stations families (IBR-53 M11).

    ``calls`` records (eps, gamma, warm, family).  ``status`` forces a
    status per family ({"valid": "seed_unresolved"}); ``valid_offset`` and
    ``def_offset`` shift each family's boundary from the L_min row.
    """

    def __init__(self, *, status=None, valid_offset: float = 0.0,
                 def_offset: float = 0.0, **kw) -> None:
        super().__init__(**kw)
        self.forced = dict(status or {})
        self.valid_offset = float(valid_offset)
        self.def_offset = float(def_offset)

    def __call__(self, request, *, warm_theta_b_deg=None, warm_label=None):
        eps, gamma = float(request.epsilon), float(request.gamma)
        length = float(request.length_pct)
        family = str(request.family)
        self.calls.append((eps, gamma, warm_theta_b_deg is not None, family))
        if family in self.forced:
            return ws._Point(status=self.forced[family], detail="forced")
        if family == "valid":
            if length < _fake_lmin_pct(eps, gamma) + self.valid_offset:
                return ws._Point(status="minimum_length",
                                 detail="stand-in valid boundary")
            point = super().__call__(request, warm_theta_b_deg=warm_theta_b_deg,
                                     warm_label=warm_label)
            self.calls.pop()          # the parent recorded a 3-tuple
            return point
        if length >= _fake_lmin_pct(eps, gamma) + self.def_offset:
            return ws._Point(status="valid_region", detail="stand-in: no jump")
        theta_b, x, r = self.stations(
            eps, gamma, rd=float(request.rd_over_rt), n_arc=int(request.n_arc),
            n_bell=int(request.n_bell), length_pct=length,
        )
        r = r.copy()
        r[-3:-1] *= 0.999             # a DEF wall differs from the valid one
        return ws._Point(
            status="ok", sol=_fake_def_sol(eps, gamma, length),
            stations={"x": x, "r": r, "theta_B": theta_b, "theta_max": theta_b,
                      "end_mismatch": (0.0, 0.0), "exit_radius_error": 0.0,
                      "b_minus_c_D": -0.1},
            signature=(1, 1, 1, 2), admissible=True, failures=(), label=1,
            cf=_fake_cf_def(eps, gamma, length),
        )


def _fake_boundary_reference(request, **kwargs):
    """Stand-in for wall_stations.def_boundary_reference."""
    eps, gamma = float(request.epsilon), float(request.gamma)
    l_min = kwargs.get("l_min_pct")
    l_min = _fake_lmin_pct(eps, gamma) if l_min is None else float(l_min)
    return _fake_cf_boundary(eps, gamma), l_min, "stand-in boundary"


@pytest.fixture
def def_available(monkeypatch):
    """Both DEF gates set (the provider mirror and the solver's own), with
    the boundary reference replaced by its stand-in."""
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    monkeypatch.setattr(rbp, "DEF_FAMILY_AVAILABLE", True)
    monkeypatch.setattr(ws, "def_boundary_reference", _fake_boundary_reference)
    rbp.reset_services()
    yield
    rbp.reset_services()


@pytest.fixture
def fake_lmin(monkeypatch):
    fake = _FakeMinimumLength()
    monkeypatch.setattr(rbp, "host_minimum_length", fake)
    return fake


def _install(monkeypatch, fake: _FakeSolver) -> _FakeSolver:
    rbp.reset_services()
    monkeypatch.setattr(ws, "_solve_point", fake)
    return fake


@pytest.fixture
def fake_host(monkeypatch, fake_lmin):
    fake = _install(monkeypatch, _FakeSolver())
    yield fake
    rbp.reset_services()


_INPROC = rbp.RaoBVPContourProvider(worker="inprocess")


# --------------------------------------------------------------------------- #
# Registry, identity, design space                                            #
# --------------------------------------------------------------------------- #
def test_bvp_provider_is_registered_with_its_own_identity():
    provider = resolve_contour_provider(RAO_BVP_PROVIDER_ID)
    assert isinstance(provider, rbp.RaoBVPContourProvider)
    assert provider.provider_id == RAO_BVP_PROVIDER_ID == "rao_bvp_fixed_end"
    assert provider.model_code == RAO_BVP_MODEL_CODE == 2
    assert provider.resolution == "prod24"
    assert provider.short_nozzle_policy == "constrain"
    assert rbp.WALL_STATIONS_BACKEND in provider.model_identity
    assert int(ContourOutcomeReason.RAO_MINIMUM_LENGTH) == 3
    assert int(ContourOutcomeReason.OUTSIDE_PROVIDER_DOMAIN) == 7


def test_unknown_provider_text_is_unchanged():
    with pytest.raises(ValueError, match="unknown MDO contour provider"):
        resolve_contour_provider("variational_rao_not_registered")
    with pytest.raises(JobValidationError, match="unknown MDO contour provider"):
        ModelSelection(contour_provider="variational_rao_not_registered")


def test_design_space_is_provider_aware_and_top_default_unchanged():
    mission = MissionSpec()
    base = default_design_space(mission)
    assert provider_design_space(mission, None) == base
    assert provider_design_space(mission, ANALYTIC_TOP_PROVIDER_ID) == base
    bvp = {s.name: s for s in provider_design_space(mission, RAO_BVP_PROVIDER_ID)}
    top = {s.name: s for s in base}
    assert (bvp["eps"].lower, bvp["eps"].upper) == rbp.PROVIDER_EPS_DOMAIN
    assert top["eps"].lower == 5.0          # the TOP chart floor
    for name in top:
        if name != "eps":
            assert bvp[name] == top[name]


def test_nlp_space_admits_eps_below_the_chart_only_with_bvp():
    from lrekit.optimization.nlp import _OptimizationSpace

    mission = MissionSpec()
    top = _OptimizationSpace.for_mission(mission, bounds={"eps": (4.0, 7.0)})
    bvp = _OptimizationSpace.for_mission(
        mission, bounds={"eps": (4.0, 7.0)},
        contour_provider=RAO_BVP_PROVIDER_ID,
    )
    eps_top = next(s for s in top.free_specs if s.name == "eps")
    eps_bvp = next(s for s in bvp.free_specs if s.name == "eps")
    assert (eps_top.lower, eps_top.upper) == (5.0, 7.0)
    assert (eps_bvp.lower, eps_bvp.upper) == (4.0, 7.0)


def test_provider_rejects_malformed_options():
    with pytest.raises(ValueError):
        rbp.RaoBVPContourProvider(resolution="prod99")
    with pytest.raises(ValueError):
        rbp.RaoBVPContourProvider(short_nozzle_policy="truncate")
    with pytest.raises(ValueError):
        rbp.RaoBVPContourProvider(worker="threads")


# --------------------------------------------------------------------------- #
# JAX boundary with the analytic stand-in                                     #
# --------------------------------------------------------------------------- #
def test_station_grid_layout_and_exact_endpoints(fake_host):
    mission = MissionSpec()
    topo = GridTopology()
    Rt, eps = jnp.asarray(0.031), jnp.asarray(4.524)
    out = evaluate_contour(Rt, eps, mission, topo, gamma=jnp.asarray(1.24),
                           provider=_INPROC)
    grid = out.grid
    ti = topo.throat_index
    assert bool(out.available) and not bool(out.infeasible)
    assert int(out.reason_code) == 0
    assert int(out.provider_model_code) == RAO_BVP_MODEL_CODE
    assert grid.x.shape == (topo.n,) and grid.throat_index == ti
    assert float(grid.x[ti]) == 0.0 and float(grid.r[ti]) == float(Rt)
    L_div = 0.8 * (float(Rt) * math.sqrt(4.524) - float(Rt)) / math.tan(
        math.radians(15.0)
    )
    assert float(grid.x[-1]) == pytest.approx(L_div, rel=1e-14)
    assert float(grid.r[-1]) == pytest.approx(float(Rt) * math.sqrt(4.524), rel=1e-14)
    # Upstream stations are identical to the analytic grid's.
    top = build_station_grid(Rt, eps, mission, topo, gamma=1.24)
    np.testing.assert_array_equal(np.asarray(grid.x[:ti]), np.asarray(top.x[:ti]))
    np.testing.assert_array_equal(np.asarray(grid.r[:ti]), np.asarray(top.r[:ti]))
    # Divergent stations are the host's, scaled by Rt.
    _, xw, rw = _FakeSolver.stations(4.524, 1.24)
    np.testing.assert_allclose(np.asarray(grid.r[ti:])[1:-1],
                               float(Rt) * rw[1:-1], rtol=0, atol=1e-15)
    dom = np.asarray(grid.chart_domain_violation)
    assert dom[0] == pytest.approx(3.0 - 4.524) and dom[1] == pytest.approx(4.524 - 50.0)
    # Slot 2: L_min(eps) - L% from the minimum-length source (stand-in).
    assert rbp.MINIMUM_LENGTH_SOURCE == "wall_stations.rao_minimum_length"
    assert dom[2] == pytest.approx(40.0 + 2.0 * 4.524 - 80.0, rel=1e-12)
    assert dom[3] == pytest.approx(80.0 - 100.0)


@pytest.mark.parametrize("eps", [3.5, 5.0, 7.5])
def test_minimum_length_row_value_and_derivatives(fake_host, fake_lmin, eps):
    """Slot 2 carries the Hermite table of L_min - L%; for the linear
    stand-in the interpolant is exact, so d/deps = 2.0 and, with
    gamma_derivative, d/dgamma = 10.0; central FD of the row agrees (step
    1e-4, relative tolerance 1e-8).  With gamma_derivative the row is the
    2-D (eps, gamma) table (IBR-53 M9), which also reproduces a linear
    function exactly."""

    mission = MissionSpec()
    topo = GridTopology()
    provider = rbp.RaoBVPContourProvider(worker="inprocess", gamma_derivative=True)

    def row(e, g):
        out = evaluate_contour(jnp.asarray(0.03), e, mission, topo, gamma=g,
                               provider=provider)
        return out.grid.chart_domain_violation[2]

    e, g = jnp.asarray(eps), jnp.asarray(1.24)
    de, dg = jax.grad(row, argnums=(0, 1))(e, g)
    assert float(de) == pytest.approx(2.0, rel=1e-12)
    assert float(dg) == pytest.approx(10.0, rel=1e-12)
    h = 1e-4
    fd = (float(row(e + h, g)) - float(row(e - h, g))) / (2 * h)
    assert fd == pytest.approx(2.0, rel=1e-8)
    stats = provider.statistics(mission)
    # Only the brackets' table nodes are solved.  Re-pinned in IBR-53 M9
    # (stated reason): the 2-D table needs the four (eps, gamma) corners of
    # a bracket, and the FD probe at a node (eps 5.0) straddles two eps
    # brackets: at most 3 eps nodes x 2 gamma nodes = 6 (round 1 allowed
    # <= 3: eps nodes at the design gamma only), all at table gamma nodes.
    assert set(stats["lmin_status_counts"]) == {"ok"}
    assert stats["lmin_solves"] <= 6
    assert all(e in rbp.MINIMUM_LENGTH_EPS_NODES for e, _ in fake_lmin.calls)
    assert all(g in rbp.MINIMUM_LENGTH_GAMMA_NODES for _, g in fake_lmin.calls)


def test_minimum_length_hermite_table_is_c1_and_exact_at_nodes(fake_host, monkeypatch):
    """A curved stand-in L = 30 + 12 ln(eps): the table matches it at the
    nodes exactly, within 0.1 % between them (cubic Hermite error bound h^4 max|f''''|/384), and its derivative is the
    interpolant's own (central FD agreement 1e-7) and continuous across a
    node."""

    def curved(request):
        e = float(request["epsilon"])
        return {"status": "ok", "length_pct": 30.0 + 12.0 * math.log(e),
                "d_eps": 12.0 / e, "d_gamma": 0.0, "solve_s": 0.0}

    monkeypatch.setattr(rbp, "host_minimum_length", curved)
    service = _INPROC.host_service(MissionSpec())
    for e in rbp.MINIMUM_LENGTH_EPS_NODES:
        assert service.minimum_length(e, 1.24)[0] == pytest.approx(
            30.0 + 12.0 * math.log(e), rel=1e-14)
    for e in (3.7, 4.524, 6.3, 10.0, 33.0):
        v, d = service.minimum_length(e, 1.24)[:2]
        assert v == pytest.approx(30.0 + 12.0 * math.log(e), rel=1e-3)
        h = 1e-5
        fd = (service.minimum_length(e + h, 1.24)[0]
              - service.minimum_length(e - h, 1.24)[0]) / (2 * h)
        assert d == pytest.approx(fd, rel=1e-7)
    left = service.minimum_length(5.0 - 1e-9, 1.24)[1]
    right = service.minimum_length(5.0 + 1e-9, 1.24)[1]
    assert left == pytest.approx(right, rel=1e-6)


@pytest.mark.parametrize("status", ["not_boundary_limited", "seed_failed",
                                    "not_converged", "outside_domain"])
def test_minimum_length_row_is_inactive_and_counted_without_a_minimum(
    fake_host, monkeypatch, status,
):
    monkeypatch.setattr(rbp, "host_minimum_length", _FakeMinimumLength(status))
    mission = MissionSpec()

    def row(e):
        out = evaluate_contour(jnp.asarray(0.03), e, mission, GridTopology(),
                               gamma=jnp.asarray(1.24), provider=_INPROC)
        return out.grid.chart_domain_violation[2]

    assert float(row(jnp.asarray(5.0))) == -80.0
    assert float(jax.grad(row)(jnp.asarray(5.0))) == 0.0
    assert _INPROC.statistics(mission)["lmin_status_counts"] == {status: 1}


def test_typed_failure_returns_finite_cone_carrier_never_top(monkeypatch, fake_lmin):
    _install(monkeypatch, _FakeSolver(status="minimum_length"))
    mission = MissionSpec()
    topo = GridTopology()
    Rt, eps = jnp.asarray(0.03), jnp.asarray(8.0)
    out = evaluate_contour(Rt, eps, mission, topo, gamma=jnp.asarray(1.24),
                           provider=_INPROC)
    assert not bool(out.available) and bool(out.infeasible)
    assert int(out.reason_code) == int(ContourOutcomeReason.RAO_MINIMUM_LENGTH)
    ti = topo.throat_index
    r_div = np.asarray(out.grid.r[ti:])
    assert np.all(np.isfinite(np.asarray(out.grid.r)))
    # Straight cone from the throat to (L_div, Re): constant slope.
    slopes = np.diff(r_div) / np.diff(np.asarray(out.grid.x[ti:]))
    np.testing.assert_allclose(slopes, slopes[0], rtol=1e-12)
    top = build_station_grid(Rt, eps, mission, topo, gamma=1.24)
    assert not np.allclose(np.asarray(top.r[ti:]), r_div)
    # Reaches the engine as a failed final gate, without an exception.
    result = solve_engine(_design(8.0), mission, contour_provider=_INPROC)
    assert float(result.constraints["contour_provider_margin"]) == -1.0
    assert int(result.diagnostics["contour_provider_reason_code"]) == 3
    rbp.reset_services()


def test_outside_domain_is_typed_without_solving(monkeypatch):
    """Re-written in IBR-53 M7 (stated reason): the provider no longer has a
    solver-config builder of its own; the guard is that wall_stations'
    solve seam is never reached outside the domain or for 'def'."""
    rbp.reset_services()
    calls = []

    def must_not_solve(*args, **kwargs):
        calls.append(1)
        raise AssertionError("solver called outside the provider domain")

    monkeypatch.setattr(ws, "_solve_point", must_not_solve)
    out = rbp.host_solve({"epsilon": 2.0, "gamma": 1.24, "length_pct": 80.0,
                          "ru_over_rt": 1.5, "rd_over_rt": 0.382, "n_arc": 4,
                          "n_bell": 10, "resolution": "prod24",
                          "family": "valid"})
    assert out["status"] == "outside_domain" and not calls
    out = rbp.host_solve({"epsilon": 5.0, "gamma": 1.14, "length_pct": 80.0,
                          "ru_over_rt": 1.5, "rd_over_rt": 0.382, "n_arc": 4,
                          "n_bell": 10, "resolution": "prod24",
                          "family": "valid"})
    assert out["status"] == "outside_domain" and not calls
    out = rbp.host_solve({"epsilon": 5.0, "gamma": 1.24, "length_pct": 80.0,
                          "ru_over_rt": 1.5, "rd_over_rt": 0.382, "n_arc": 4,
                          "n_bell": 10, "resolution": "prod24",
                          "family": "def"})
    assert out["status"] == "def_refused" and not calls


def test_def_policy_is_a_typed_refusal_only_below_the_minimum_length(
        monkeypatch, fake_lmin):
    """Re-written in IBR-53 M11 (stated reason): the 'def' policy now selects
    the family per design, so with the DEF family unavailable (the shipped
    gate) it is a typed RAO_DEF_UNAVAILABLE only for designs below L_min; a
    design at or above L_min is routed to the valid family.  The old test
    asserted the refusal at L 80 % (above any L_min) on the real host, which
    is exactly the behaviour M11 removes; it now runs on the stand-ins (the
    per-design prediction needs the L_min row, a 40-60 s real solve).
    The L_min row stays active while DEF is unavailable, and the multiplier
    stays the Python 1.0."""
    fake = _install(monkeypatch, _FakeFamilySolver())
    assert not rbp.def_family_available()
    provider = rbp.RaoBVPContourProvider(worker="inprocess",
                                         short_nozzle_policy="def")
    mission = MissionSpec(length_pct=50.0)
    key = provider.service_key(mission)
    assert key.short_nozzle_policy == "def" and key.def_available is False
    # eps 4.0: L_min 48 % <= 50 %: valid family, a contour.
    above = evaluate_contour(jnp.asarray(0.03), jnp.asarray(4.0), mission,
                             GridTopology(), gamma=jnp.asarray(1.24),
                             provider=provider)
    assert bool(above.available) and int(above.reason_code) == 0
    assert float(above.grid.chart_domain_violation[2]) == pytest.approx(-2.0)
    # eps 6.0: L_min 52 % > 50 %: the DEF family is requested and refused
    # by wall_stations before any solve.
    below = evaluate_contour(jnp.asarray(0.03), jnp.asarray(6.0), mission,
                             GridTopology(), gamma=jnp.asarray(1.24),
                             provider=provider)
    assert not bool(below.available)
    assert int(below.reason_code) == int(ContourOutcomeReason.RAO_DEF_UNAVAILABLE)
    assert float(below.grid.chart_domain_violation[2]) == pytest.approx(2.0)
    assert [c[3] for c in fake.calls] == ["valid"]     # DEF never reached the seam
    stats = provider.statistics(mission)
    assert stats["family_predictions"] == {"valid": 1, "def": 1}
    assert stats["status_counts"] == {"ok": 1, "def_refused": 1}
    value = provider.cf_multiplier(eps=jnp.asarray(6.0), gamma=jnp.asarray(1.24),
                                   mission=mission)
    assert type(value) is float and value == 1.0
    rbp.reset_services()


def test_rt_derivative_is_exact_scaling(fake_host):
    mission = MissionSpec()
    topo = GridTopology()
    ti = topo.throat_index

    def div_r(Rt):
        out = evaluate_contour(Rt, jnp.asarray(5.5), mission, topo,
                               gamma=jnp.asarray(1.24), provider=_INPROC)
        return out.grid.r[ti:]

    Rt = jnp.asarray(0.027)
    jac = jax.jacrev(div_r)(Rt)
    np.testing.assert_allclose(np.asarray(jac), np.asarray(div_r(Rt)) / 0.027,
                               rtol=1e-12)


_PROGRAMS: dict = {}


def _engine_eps_programs():
    """jit(f) and jit(jacrev(f)) compiled once for the module (memory: every
    engine compilation costs hundreds of MB in one pytest process)."""

    if not _PROGRAMS:
        mission = MissionSpec()

        def f(e):
            r = solve_engine(replace(_design(), eps=e), mission,
                             contour_provider=_INPROC)
            return jnp.stack([r.dry_mass_partial_objective_mass,
                              r.chamber_mass.total, jnp.max(r.T_wg),
                              r.constraints["wall_monotonic_margin"]])

        _PROGRAMS["f"] = jax.jit(f)
        _PROGRAMS["jac"] = jax.jit(jax.jacrev(f))
    return _PROGRAMS["f"], _PROGRAMS["jac"]


@pytest.mark.parametrize("eps", [4.2, 5.0, 7.5])
def test_eps_gradient_through_engine_matches_central_fd(fake_host, eps):
    """AD (custom_vjp + lazy fd_resolve Jacobian) vs central FD of the engine.

    Step 1e-4*eps on the engine; relative tolerance 2e-4 (the provider's
    fd_resolve step FD_REL_STEP_EPS*eps = 3e-4*eps on a smooth analytic
    stand-in contributes O(h^2) ~ 1e-8).
    """

    names = ("dry_mass_partial", "thrust_chamber", "T_wg_max", "wall_mono")
    jf, jac = _engine_eps_programs()
    g = np.asarray(jac(jnp.asarray(eps)))
    h = 1e-4 * eps
    fd = (np.asarray(jf(jnp.asarray(eps + h)))
          - np.asarray(jf(jnp.asarray(eps - h)))) / (2 * h)
    for name, a, b in zip(names, g, fd):
        assert abs(a - b) <= 2e-4 * max(abs(b), 1e-9) + 1e-12, (name, a, b)


def test_one_host_solve_per_design_across_compiled_programs(fake_host):
    mission = MissionSpec()
    jf, jac = _engine_eps_programs()
    e = jnp.asarray(4.75)
    jf(e)
    jac(e)
    jac(e)
    solve_engine(replace(_design(), eps=e), mission, contour_provider=_INPROC)
    primal_calls = [call for call in fake_host.calls if call[0] == 4.75]
    assert len(primal_calls) == 1
    stats = _INPROC.statistics(mission)
    assert stats["primal_solves"] == 1
    # One lazy Jacobian: two fd_resolve solves for eps (gamma constant).
    assert stats["fd_solves"] == 2
    assert stats["jacobian_hits"] >= 1


def test_gamma_derivative_follows_the_property_model(fake_host):
    mission = MissionSpec()
    key = _INPROC.service_key(mission)
    assert key.gamma_derivative is False      # constant property fallback
    explicit = rbp.RaoBVPContourProvider(worker="inprocess", gamma_derivative=True)
    service = explicit.host_service(mission)
    jx, jr = service.jacobian(5.0, 1.24)
    h = 1e-6
    _, _, rp = _FakeSolver.stations(5.0, 1.24 + h)
    _, _, rm = _FakeSolver.stations(5.0, 1.24 - h)
    np.testing.assert_allclose(jr[1:-1, 1], ((rp - rm) / (2 * h))[1:-1],
                               rtol=1e-5, atol=1e-9)
    assert service.statistics()["fd_solves"] == 4


def test_warm_start_uses_nearest_cached_design(fake_host):
    service = _INPROC.host_service(MissionSpec())
    service.entry(5.0, 1.24)
    service.jacobian(5.0, 1.24)
    service.entry(5.2, 1.24)
    eps, gamma, warm = fake_host.calls[-1]
    # Memo keys are quantised to KEY_REL_QUANTUM (1e-11 relative).
    assert eps == pytest.approx(5.2, rel=1e-10)
    assert gamma == pytest.approx(1.24, rel=1e-10) and warm is True
    stats = service.statistics()
    assert stats["cold_solves"] == 1 and stats["warm_solves"] == 1


def test_topology_change_falls_back_to_one_sided_then_nan(monkeypatch):
    """Re-written in IBR-53 M7 (stated reason): the stencil is now the
    solver track's wall_station_derivatives (second-order one-sided
    (-3 f0 + 4 f1 - f2) / (2 s h) on the clean side, refusal when both
    sides are dirty), not the provider's round-1 first-order difference.
    The one-sided column matches the analytic stand-in's derivative to
    O(h^2) (h = 3e-4 eps; tolerance 1e-4 relative)."""

    h7 = rbp.FD_REL_STEP_EPS * 7.0

    def both_change(eps):
        if eps > 6.0 + 1e-9:
            return (2, 1, 1, 1)
        if 5.9 < eps < 6.0 - 1e-9:
            return (3, 1, 1, 1)
        return (1, 1, 1, 1)

    _install(monkeypatch, _FakeSolver(signature=both_change))
    service = _INPROC.host_service(MissionSpec())
    jx, jr = service.jacobian(6.0, 1.24)
    assert np.all(np.isnan(jr[1:, 0]))
    stats = service.statistics()
    assert stats["jacobian_unavailable"] == 1
    assert stats["reason_counts"]["RAO_DERIVATIVE_UNAVAILABLE"] == 1
    assert "topology_change" in stats["derivative_refusals"][0]["reasons"][0]

    fake = _install(monkeypatch, _FakeSolver(
        signature=lambda eps: (2, 1, 1, 1) if eps > 7.0 + 1e-9 else (1, 1, 1, 1)))
    service = _INPROC.host_service(MissionSpec())
    jx, jr = service.jacobian(7.0, 1.24)
    assert np.all(np.isfinite(jr))
    assert service.entries()[0].jacobian_info["epsilon"] == "one_sided_minus"
    # The extra -2h side was solved (3 FD solves: +h, -h, -2h).
    assert service.statistics()["fd_solves"] == 3
    assert any(abs(e - (7.0 - 2.0 * h7)) < 1e-12 for e, _, _ in fake.calls)
    d = 1e-6
    _, _, rp = _FakeSolver.stations(7.0 + d, 1.24)
    _, _, rm = _FakeSolver.stations(7.0 - d, 1.24)
    np.testing.assert_allclose(jr[1:-1, 0], ((rp - rm) / (2 * d))[1:-1],
                               rtol=1e-4, atol=1e-9)
    rbp.reset_services()


def test_failed_warm_fd_side_is_retried_cold(monkeypatch):
    """A warm FD side that is not admissible (against an admissible base) is
    retried cold once by wall_station_derivatives; the cold root is clean,
    so the column stays central."""
    _install(monkeypatch, _FakeSolver(
        admissible=lambda eps, warm: not (eps > 5.0 + 1e-9 and warm)))
    service = _INPROC.host_service(MissionSpec())
    jx, jr = service.jacobian(5.0, 1.24)
    stats = service.statistics()
    assert stats["fd_cold_retries"] == 1
    assert stats["fd_solves"] == 3
    assert service.entries()[0].jacobian_info["epsilon"] == "central"
    assert np.all(np.isfinite(jr))
    rbp.reset_services()


# --------------------------------------------------------------------------- #
# Backend switch (IBR-53 M7), reliability policy and report (M10)              #
# --------------------------------------------------------------------------- #
def test_backend_is_the_wall_stations_api_with_no_interim_copies():
    assert rbp.WALL_STATIONS_BACKEND == "wall_stations"
    assert rbp.WALL_STATIONS_BACKENDS == ("wall_stations",)
    for name in ("_stations_from_solution", "_hermite", "_StationError",
                 "_topology_signature", "_solver_config", "_summarise_solution",
                 "EXIT_SPAN_REL_TOL", "EXIT_RADIUS_TOL_OVER_RT"):
        assert not hasattr(rbp, name), name
    # Single source of truth: the solver track's objects, not copies.
    assert rbp.RESOLUTION_PROFILES is ws.RESOLUTION_PROFILES
    assert rbp.FD_STEPS is ws.FD_STEPS
    assert rbp.PROVIDER_EPS_DOMAIN is ws.PROVIDER_EPSILON_DOMAIN
    assert rbp.PROVIDER_GAMMA_DOMAIN is ws.PROVIDER_GAMMA_DOMAIN
    assert rbp.RT_CANONICAL == ws.RT_CANONICAL
    assert rbp.FD_REL_STEP_EPS == ws.FD_STEPS["epsilon"][1]
    assert rbp.FD_STEP_GAMMA == ws.FD_STEPS["gamma"][1]
    assert "wall_stations" in rbp.RaoBVPContourProvider().model_identity


def test_provider_stations_and_jacobian_are_the_wall_stations_answer(fake_host):
    """Bitwise: the provider's primal is solve_rao_wall_stations' stations
    and its Jacobian is wall_station_derivatives' columns (same seam)."""
    service = rbp.RaoBVPContourProvider(
        worker="inprocess", gamma_derivative=True).host_service(MissionSpec())
    eps, gamma = rbp._quantise(4.6), rbp._quantise(1.24)   # the memo key
    x, r, aux = service.primal(eps, gamma)
    jx, jr = service.jacobian(eps, gamma)
    base = ws.solve_rao_wall_stations(ws.RaoWallRequest(
        epsilon=eps, gamma=gamma, length_pct=80.0, derivatives=()))
    deriv = ws.wall_station_derivatives(base, ("epsilon", "gamma"))
    np.testing.assert_array_equal(x, base.x_over_rt)
    np.testing.assert_array_equal(r, base.r_over_rt)
    assert aux[1] == base.theta_B_rad and int(aux[0]) == 0
    np.testing.assert_array_equal(jx[1:], deriv.jac_x[1:])
    np.testing.assert_array_equal(jr[1:], deriv.jac_r[1:])
    # The predictor slopes of the next warm start are the solver's.
    entry = service.entries()[0]
    assert entry.warm_state.d_theta_B_d_p["epsilon"] == deriv.d_theta_B_d_p[0]


def test_not_admissible_answer_is_rao_solve_failed(monkeypatch, fake_lmin):
    _install(monkeypatch, _FakeSolver(admissible=lambda eps, warm: False))
    out = evaluate_contour(jnp.asarray(0.03), jnp.asarray(5.0), MissionSpec(),
                           GridTopology(), gamma=jnp.asarray(1.24),
                           provider=_INPROC)
    assert not bool(out.available)
    assert int(out.reason_code) == int(ContourOutcomeReason.RAO_SOLVE_FAILED)
    stats = _INPROC.statistics(MissionSpec())
    assert stats["status_counts"] == {"not_admissible": 1}
    rbp.reset_services()


@pytest.mark.parametrize("reliability,policy,code", [
    ("moc_compatible", "require_promoted", ContourOutcomeReason.RAO_NOT_PROMOTED),
    ("geometric_approximation", "require_promoted",
     ContourOutcomeReason.RAO_NOT_PROMOTED),
    ("rao_variational_residual_solved", "require_promoted",
     ContourOutcomeReason.AVAILABLE),
    ("moc_compatible", "report", ContourOutcomeReason.AVAILABLE),
])
def test_reliability_policy_refuses_unpromoted_contours(
    monkeypatch, fake_lmin, reliability, policy, code,
):
    _install(monkeypatch, _FakeSolver(reliability=reliability))
    provider = rbp.RaoBVPContourProvider(worker="inprocess",
                                         reliability_policy=policy)
    mission = MissionSpec()
    out = evaluate_contour(jnp.asarray(0.03), jnp.asarray(5.0), mission,
                           GridTopology(), gamma=jnp.asarray(1.24),
                           provider=provider)
    assert int(out.reason_code) == int(code)
    assert bool(out.available) == (code == ContourOutcomeReason.AVAILABLE)
    assert int(ContourOutcomeReason.RAO_NOT_PROMOTED) == 9
    service = provider.host_service(mission)
    jx, jr = service.jacobian(5.0, 1.24)
    if code == ContourOutcomeReason.RAO_NOT_PROMOTED:
        # Carrier: zero station Jacobian and no FD solves.
        assert not np.any(jr) and service.statistics()["fd_solves"] == 0
        r = np.asarray(out.grid.r[GridTopology().throat_index:])
        slopes = np.diff(r) / np.diff(np.asarray(
            out.grid.x[GridTopology().throat_index:]))
        np.testing.assert_allclose(slopes, slopes[0], rtol=1e-12)
    rbp.reset_services()


def test_contour_report_has_the_final_design_diagnostics(fake_host):
    mission = MissionSpec()
    service = _INPROC.host_service(mission)
    service.jacobian(4.8, 1.24)
    solves = service.statistics()["primal_solves"]
    report = _INPROC.contour_report(mission, 4.8, 1.24)
    assert service.statistics()["primal_solves"] == solves   # memo hit
    assert report["provider_id"] == RAO_BVP_PROVIDER_ID
    assert report["model_identity"] == _INPROC.model_identity
    assert report["backend"] == "wall_stations"
    assert report["reliability_policy"] == "report"
    design = report["design"]
    theta_b, _, _ = _FakeSolver.stations(4.8, 1.24)
    assert design["status"] == "ok" and design["reason_code"] == 0
    assert design["theta_B_deg"] == pytest.approx(math.degrees(theta_b), rel=1e-12)
    assert design["theta_max_deg"] == pytest.approx(math.degrees(theta_b), rel=1e-12)
    assert design["theta_E_deg"] == pytest.approx(math.degrees(0.2), rel=1e-12)
    assert design["reliability"] == "rao_variational_residual_solved"
    assert design["promoted"] is True and design["admissible"] is True
    assert design["internal_shock"] == {"present": False, "basis": "stand-in"}
    assert design["cf_vac_cde"] == 1.6
    assert isinstance(design["failing_gates"], list)
    assert design["jacobian"]["epsilon"] == "central"
    assert design["wall_model_identity"].startswith(ws.MODEL_VERSION)
    stats = report["statistics"]
    assert "worker_peak_rss_gb" in stats and stats["worker_mode"] == "inprocess"
    json.dumps(report)          # the run record serialises it


# --------------------------------------------------------------------------- #
# Job wiring (M2)                                                             #
# --------------------------------------------------------------------------- #
_JOB_A_DIGEST = "8654e0a305189f1d9605a6207daf038a040cdbd302891229706175d85f61627a"
_JOB_B_DIGEST = "16351464a71a1e958ca654b647175a3b47dd38d4759f0c32293640e31849de1e"


def _job(models: ModelSelection | None = None, **kw) -> EngineJobSpec:
    params = dict(
        mission=MissionRequest(thrust="13 kN"), workflow="optimize",
        architecture=ArchitectureSelection(
            liner_material="OFHC Copper", closeout_material="Stainless 316L"),
        variables=(VariableRequest("channel_width", "bounded",
                                   lower="0.51 mm", upper="1.2 mm"),),
        objective=ObjectiveRequest("masses.dry_mass_partial"),
    )
    if models is not None:
        params["models"] = models
    params.update(kw)
    return EngineJobSpec(**params)


def test_existing_job_digests_are_unchanged():
    """Digests computed with the pre-IBR-53-W6 code (commit 8d906ed)."""
    assert _job().digest() == _JOB_A_DIGEST
    assert EngineJobSpec(mission=MissionRequest(thrust="13 kN")).digest() == _JOB_B_DIGEST
    payload = _job().to_dict()["models"]
    for name in ("contour_resolution", "short_nozzle_policy",
                 "optimizer_n_starts", "optimizer_start_seed",
                 "contour_reliability_policy", "contour_bd_interpolation",
                 "contour_lmin_cache_path", "contour_gamma_derivative"):
        assert name not in payload


def test_new_model_fields_round_trip_through_the_job_document():
    from lrekit.job_cli import _build_spec

    models = ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                            contour_resolution="prod12",
                            short_nozzle_policy="constrain",
                            optimizer_n_starts=3, optimizer_start_seed=7,
                            contour_reliability_policy="require_promoted")
    spec = _job(models)
    rebuilt = _build_spec(spec.to_document())
    assert rebuilt.models == spec.models
    assert rebuilt.digest() == spec.digest() != _JOB_A_DIGEST
    default_policy = _job(replace(models, contour_reliability_policy="report"))
    assert default_policy.digest() != spec.digest()
    assert "contour_reliability_policy" not in default_policy.to_dict()["models"]
    # IBR-53 M13 options round-trip and change the digest.
    m13 = replace(models, contour_bd_interpolation="c1",
                  contour_lmin_cache_path="builds/lmin.json",
                  contour_gamma_derivative=False)
    spec13 = _job(m13)
    rebuilt13 = _build_spec(spec13.to_document())
    assert rebuilt13.models == m13
    assert rebuilt13.digest() == spec13.digest() != spec.digest()


def test_model_selection_validates_bvp_options():
    for field, value in (("contour_resolution", []),
                         ("contour_lmin_cache_path", "   ")):
        with pytest.raises(JobValidationError, match=field):
            ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID, **{field: value})
        with pytest.raises(ValueError, match=field.removeprefix("contour_")):
            rbp.RaoBVPContourProvider(**{field.removeprefix("contour_"): value})
    with pytest.raises(JobValidationError, match="applies only"):
        ModelSelection(contour_resolution="prod24")
    with pytest.raises(JobValidationError, match="contour_resolution"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       contour_resolution="prod48")
    with pytest.raises(JobValidationError, match="not implemented"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       short_nozzle_policy="def")
    with pytest.raises(JobValidationError, match="applies only"):
        ModelSelection(contour_reliability_policy="require_promoted")
    with pytest.raises(JobValidationError, match="contour_reliability_policy"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       contour_reliability_policy="strict")
    assert ModelSelection(
        contour_provider=RAO_BVP_PROVIDER_ID,
        contour_reliability_policy="require_promoted",
    ).contour_reliability_policy == "require_promoted"
    # IBR-53 M13: BD interpolation, L_min node cache, gamma derivative.
    for name, value in (("contour_bd_interpolation", "c1"),
                        ("contour_lmin_cache_path", "lmin.json"),
                        ("contour_gamma_derivative", True)):
        with pytest.raises(JobValidationError, match="applies only"):
            ModelSelection(**{name: value})
        assert getattr(ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                                      **{name: value}), name) == value
    with pytest.raises(JobValidationError, match="contour_bd_interpolation"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       contour_bd_interpolation="cubic")
    with pytest.raises(JobValidationError, match="contour_lmin_cache_path"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       contour_lmin_cache_path="")
    with pytest.raises(JobValidationError, match="contour_gamma_derivative"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       contour_gamma_derivative="yes")
    with pytest.raises(JobValidationError, match="optimizer_n_starts"):
        ModelSelection(optimizer_n_starts=0)
    with pytest.raises(JobValidationError, match="optimizer_start_seed"):
        ModelSelection(optimizer_start_seed=True)
    with pytest.raises(JobValidationError, match="requires contour_provider"):
        from lrekit.optimization.contour_validation import (
            VARIATIONAL_VALIDATOR_MODEL_ID,
        )

        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       postsolve_contour_validator=VARIATIONAL_VALIDATOR_MODEL_ID)


def test_job_resolution_uses_the_provider_eps_window():
    top = resolve_engine_job(_job())
    bvp = resolve_engine_job(_job(ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID)))
    assert top.bounds["eps"] == (5.0, 50.0)
    assert bvp.bounds["eps"] == rbp.PROVIDER_EPS_DOMAIN
    pinned = resolve_engine_job(_job(
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID),
        variables=(VariableRequest("eps", "fixed", 4.524),),
    ))
    assert pinned.fixed_variables["eps"] == 4.524


def test_execute_forwards_starts_provider_options_and_bvp_reevaluation(
    monkeypatch, fake_host,
):
    import lrekit.optimization.execute as execute_module
    import lrekit.optimization.nlp as nlp_module
    import lrekit.optimization.postprocess as post_module

    captured: dict = {}

    class _Stop(BaseException):
        """Escapes execute_engine_job's typed SOLVER_FAILED wrapper."""

    def spy_solve(mission, isp_min, **kwargs):
        captured["solve"] = kwargs
        raise _Stop

    monkeypatch.setattr(nlp_module, "solve_min_mass", spy_solve)
    models = ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                            contour_resolution="prod12",
                            optimizer_n_starts=4, optimizer_start_seed=2)
    with pytest.raises(_Stop):
        execute_module.execute_engine_job(_job(models))
    kw = captured["solve"]
    assert kw["n_starts"] == 4 and kw["start_seed"] == 2
    provider = kw["contour_provider"]
    assert provider.provider_id == RAO_BVP_PROVIDER_ID
    assert provider.resolution == "prod12"

    def spy_reevaluate(design, mission, **kwargs):
        captured["reevaluate"] = kwargs
        raise _Stop

    monkeypatch.setattr(post_module, "reevaluate", spy_reevaluate)
    point = (("Pc", "3 MPa"), ("eps", 4.6), ("dp_f_frac", 0.2), ("dp_o_frac", 0.2),
             ("D_pintle", "20 mm"), ("N_rpm", "30 krpm"),
             ("channel_width", "0.6 mm"), ("channel_height", "1.5 mm"),
             ("film_frac", 0.1), ("t_wall", "0.8 mm"))
    inproc_models = replace(models, optimizer_n_starts=1, optimizer_start_seed=0)
    monkeypatch.setattr(
        execute_module, "_selected_contour_provider",
        lambda models, resolve: replace(
            rbp.RaoBVPContourProvider(), worker="inprocess",
            resolution=models.contour_resolution,
        ),
    )
    with pytest.raises(_Stop):
        execute_module.execute_engine_job(_job(
            inproc_models, workflow="analyze", objective=None,
            variables=tuple(VariableRequest(n, "fixed", v) for n, v in point),
        ))
    kw = captured["reevaluate"]
    assert kw["contour_method"] == "rao_variational_moc"
    assert kw["host_rao_solver_options"]["n_control"] == 12
    assert kw["contour_provider_id"] == RAO_BVP_PROVIDER_ID
    contract = kw["resolved_input_contract"]
    assert contract.model_identities["contour_provider"] == RAO_BVP_PROVIDER_ID
    assert "prod12" in contract.model_identities["contour_provider_model_identity"]
    assert contract.contour.method == "rao_variational_moc"


def test_selected_provider_takes_the_m13_job_options(tmp_path):
    """IBR-53 M13: execute builds the Rao BVP provider from the job's BD
    interpolation, L_min node cache and gamma-derivative options; unset
    options keep the provider defaults (and the default identity)."""
    import lrekit.optimization.execute as execute_module

    cache = str(tmp_path / "lmin.json")
    models = ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                            contour_bd_interpolation="c1",
                            contour_lmin_cache_path=cache,
                            contour_gamma_derivative=True)
    provider = execute_module._selected_contour_provider(
        models, resolve_contour_provider)
    assert provider.bd_interpolation == "c1"
    assert provider.lmin_cache_path == cache
    assert provider.gamma_derivative is True
    default = execute_module._selected_contour_provider(
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID),
        resolve_contour_provider)
    assert default.bd_interpolation == "linear"
    assert default.lmin_cache_path is None and default.gamma_derivative is None
    assert default.model_identity == rbp.RaoBVPContourProvider().model_identity


@pytest.mark.parametrize("rule", [None, "linear", "c1"])
def test_job_interpolation_reaches_host_solver_config(monkeypatch, rule):
    """Stop at the host config boundary without running a solver."""
    import lrekit.application.design as design
    import lrekit.optimization.execute as execute
    from lrekit.components.nozzle.solvers import variational

    models = ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                            contour_bd_interpolation=rule)
    provider = execute._selected_contour_provider(models, resolve_contour_provider)
    handoff = execute._authoritative_contour_kwargs(provider)
    spec = design.HostRaoSolverSpec(**handoff["host_rao_solver_options"])
    request = design.DesignInput(thermo=design.ThermoSpec(), Pc=1.0,
                                 method=handoff["contour_method"],
                                 host_rao_solver=spec)

    class ConfigCaptured(Exception):
        pass

    def capture(config):
        assert config.bd_interpolation == (rule or "linear")
        raise ConfigCaptured

    monkeypatch.setattr(variational, "solve_rao_bvp", capture)
    with pytest.raises(ConfigCaptured):
        design._build_v2_contour(request, 1.0, 5.0, SimpleNamespace(gamma=1.24))


def test_model_identity_distinguishes_explicit_derivative_modes():
    identities = {rbp.RaoBVPContourProvider(gamma_derivative=mode).model_identity
                  for mode in (True, False, None)}
    assert len(identities) == 3


def test_default_job_execution_keeps_the_top_handoff():
    import lrekit.optimization.execute as execute_module

    provider = execute_module._selected_contour_provider(
        ModelSelection(), resolve_contour_provider
    )
    assert provider.provider_id == ANALYTIC_TOP_PROVIDER_ID
    assert execute_module._authoritative_contour_kwargs(provider) == {}


def test_job_result_carries_the_contour_provider_report(monkeypatch, fake_host):
    """IBR-53 M10: the final design's provider report reaches the job result
    (computed after the state solve, before the host re-evaluation; here the
    re-evaluation is stubbed to fail so the typed SOLVER_FAILED wrapper
    returns the report it had)."""
    import lrekit.optimization.execute as execute_module
    import lrekit.optimization.postprocess as post_module

    def failing_reevaluate(design, mission, **kwargs):
        raise RuntimeError("stub: host re-evaluation not run in a fast test")

    monkeypatch.setattr(post_module, "reevaluate", failing_reevaluate)
    monkeypatch.setattr(
        execute_module, "_selected_contour_provider",
        lambda models, resolve: rbp.RaoBVPContourProvider(worker="inprocess"),
    )
    point = (("Pc", "3 MPa"), ("eps", 4.6), ("dp_f_frac", 0.2), ("dp_o_frac", 0.2),
             ("D_pintle", "20 mm"), ("N_rpm", "30 krpm"),
             ("channel_width", "0.6 mm"), ("channel_height", "1.5 mm"),
             ("film_frac", 0.1), ("t_wall", "0.8 mm"))
    result = execute_module.execute_engine_job(_job(
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID),
        workflow="analyze", objective=None,
        variables=tuple(VariableRequest(n, "fixed", v) for n, v in point),
    ))
    assert result.verdict == "SOLVER_FAILED"
    report = result.contour_provider_report
    assert report["provider_id"] == RAO_BVP_PROVIDER_ID
    design = report["design"]
    assert design["status"] == "ok"
    assert design["epsilon"] == pytest.approx(4.6, rel=1e-10)
    assert design["gamma"] == pytest.approx(MissionSpec().gamma, rel=1e-10)
    assert report["statistics"]["primal_solves"] == 1      # no extra solve
    assert result.to_dict()["contour_provider"]["design"]["reliability"] == (
        "rao_variational_residual_solved")
    message = execute_module._contour_report_message(report)
    assert "final contour theta_B" in message and "promoted" in message
    assert "internal shock: none" in message
    outside = {**report, "design": {**design, "internal_shock": {
        "present": True, "inside_nozzle": False, "x_over_xe": 1.45,
        "basis": "bde_auxiliary_continuation_caustic"}}}
    assert "downstream of the exit plane" in (
        execute_module._contour_report_message(outside))


def test_top_job_has_no_contour_provider_report():
    import lrekit.optimization.execute as execute_module
    from lrekit.optimization.nozzle import DEFAULT_CONTOUR_PROVIDER

    report = execute_module._contour_provider_report(
        DEFAULT_CONTOUR_PROVIDER, MissionSpec(),
        design_vector=_design(), gamma=1.24,
    )
    assert report == {}
    assert execute_module._contour_report_message(report) is None


def test_def_policy_is_accepted_only_when_the_solver_offers_it(monkeypatch):
    """IBR-53 M11: 'def' is gated on the solver module's own constant
    (rbp.DEF_FAMILY_AVAILABLE = wall_stations.DEF_FAMILY_AVAILABLE, False
    until S8), never on an import attempt."""
    assert rbp.DEF_FAMILY_AVAILABLE is bool(ws.DEF_FAMILY_AVAILABLE)
    if not rbp.DEF_FAMILY_AVAILABLE:
        with pytest.raises(JobValidationError, match="not implemented"):
            ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                           short_nozzle_policy="def")
    monkeypatch.setattr(rbp, "DEF_FAMILY_AVAILABLE", True)
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", False)
    with pytest.raises(JobValidationError, match="not implemented"):
        ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                       short_nozzle_policy="def")
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    models = ModelSelection(contour_provider=RAO_BVP_PROVIDER_ID,
                            short_nozzle_policy="def")
    assert models.short_nozzle_policy == "def"


# --------------------------------------------------------------------------- #
# Per-design family selection under 'def' (IBR-53 M11)                         #
# --------------------------------------------------------------------------- #
_DEF_INPROC = rbp.RaoBVPContourProvider(worker="inprocess",
                                        short_nozzle_policy="def")
_L50 = MissionSpec(length_pct=50.0)


def test_def_policy_switches_family_at_the_minimum_length_both_ways(
        monkeypatch, fake_lmin, def_available):
    """Prediction from the L_min row, then the solver's verdict: a valid
    request answered 'minimum_length' becomes DEF, a DEF request answered
    'valid_region' becomes valid -- one switch each, counted."""
    # The solver's boundary (both families) is first 1 % above the table,
    # then 1 % below it: a design between the table and the solver boundary
    # is mispredicted and the solver's verdict switches it.
    fake = _install(monkeypatch, _FakeFamilySolver(valid_offset=1.0,
                                                   def_offset=1.0))
    assert rbp.def_family_available()
    service = _DEF_INPROC.host_service(_L50)
    assert service.key.def_available is True
    cases = {
        # eps: (solver boundary offset, predicted, final family, switch)
        4.0: (1.0, "valid", "valid", ""),            # table 48, solver 49
        6.0: (1.0, "def", "def", ""),                # table 52, solver 53
        4.75: (1.0, "valid", "def", "valid_to_def"),  # table 49.5, solver 50.5
        5.25: (-1.0, "def", "valid", "def_to_valid"),  # table 50.5, solver 49.5
    }
    for eps, (offset, predicted, family, switch) in cases.items():
        fake.valid_offset = fake.def_offset = offset
        entry = service.entry(eps, 1.24)
        assert entry.result["status"] == "ok", (eps, entry.result)
        assert (entry.predicted_family, entry.family, entry.family_switch) == (
            predicted, family, switch), eps
        expected_wall = ws.FAMILY_DEF if family == "def" else ws.FAMILY_VALID
        assert entry.result["family"] == expected_wall
    stats = service.statistics()
    assert stats["family_predictions"] == {"valid": 2, "def": 2}
    assert stats["family_counts"] == {"valid": 2, "def": 2}
    assert stats["family_switches"] == {"valid_to_def": 1, "def_to_valid": 1}
    by_design = {round(row[0], 6): row[2:] for row in stats["family_by_design"]}
    assert by_design[4.75] == ["def", "valid", "valid_to_def", "ok"]
    assert by_design[5.25] == ["valid", "def", "def_to_valid", "ok"]
    assert "family_by_design" not in _INPROC.statistics(_L50)
    # Each mispredicted request was warm (a same-family neighbour was
    # cached), failed, and was retried cold before the switch: two counts.
    assert stats["status_counts"]["minimum_length"] == 2
    assert stats["status_counts"]["valid_region"] == 2
    sequence = [(round(c[0], 6), c[3]) for c in fake.calls]
    assert (4.75, "valid") in sequence and (4.75, "def") in sequence
    assert (5.25, "def") in sequence and (5.25, "valid") in sequence
    report = _DEF_INPROC.contour_report(_L50, 4.75, 1.24)
    design = report["design"]
    assert design["family"] == "def" and design["predicted_family"] == "valid"
    assert design["family_switch"] == "valid_to_def"
    assert design["wall_family"] == ws.FAMILY_DEF
    # (the stand-in's Cf uses the table L_min, so this m is slightly > 1:
    # the value is the solver's ratio, whatever its sign of departure)
    assert design["cf_multiplier"] == pytest.approx(
        _fake_cf_def(4.75, 1.24, 50.0) / _fake_cf_boundary(4.75, 1.24), rel=1e-14)
    assert design["cf_vac_boundary"] == pytest.approx(
        _fake_cf_boundary(4.75, 1.24), rel=1e-14)
    assert design["def_jump"]["fan_rows"] == 3
    assert report["def_family_available"] is True
    json.dumps(report)


def test_def_policy_never_substitutes_one_family_for_the_other(
        monkeypatch, fake_lmin, def_available):
    """Only 'minimum_length'/'invalid_region' (valid) and 'valid_region'
    (DEF) switch the family; every other failure stays typed."""
    fake = _install(monkeypatch, _FakeFamilySolver(
        status={"valid": "seed_unresolved", "def": "solve_failed"}))
    service = _DEF_INPROC.host_service(_L50)
    above = service.entry(4.0, 1.24)        # predicted valid
    below = service.entry(6.0, 1.24)        # predicted def
    assert above.result["status"] == "seed_unresolved"
    assert below.result["status"] == "solve_failed"
    assert above.family == "valid" and below.family == "def"
    assert [(round(c[0], 6), c[3]) for c in fake.calls] == [
        (4.0, "valid"), (6.0, "def")]
    _, _, aux_above = service.primal(4.0, 1.24)
    _, _, aux_below = service.primal(6.0, 1.24)
    assert int(aux_above[0]) == int(ContourOutcomeReason.RAO_SEED_UNRESOLVED)
    assert int(aux_below[0]) == int(ContourOutcomeReason.RAO_SOLVE_FAILED)
    assert service.statistics()["family_switches"] == {}
    assert service.cf_multiplier(6.0, 1.24) == 1.0


def test_valid_region_and_family_disagreement_are_typed(
        monkeypatch, fake_lmin, def_available):
    """'valid_region' maps explicitly (not through the default); when the
    valid family says too short and the DEF family says no jump needed the
    design is a typed 'family_inconsistent' failure, never a contour."""
    assert rbp._STATUS_TO_REASON["valid_region"] == (
        ContourOutcomeReason.RAO_SOLVE_FAILED)
    assert rbp._STATUS_TO_REASON["family_inconsistent"] == (
        ContourOutcomeReason.RAO_SOLVE_FAILED)
    assert rbp._STATUS_TO_REASON["def_cf_unavailable"] == (
        ContourOutcomeReason.RAO_DEF_UNAVAILABLE)
    assert set(ws.STATUSES) <= set(rbp._STATUS_TO_REASON)
    # valid boundary +1 %, DEF boundary -1 % of the table: between them the
    # valid family is too short and the DEF family needs no jump.
    _install(monkeypatch, _FakeFamilySolver(valid_offset=1.0, def_offset=-1.0))
    service = _DEF_INPROC.host_service(_L50)
    entry = service.entry(4.9, 1.24)        # table 49.8: predicted valid
    assert entry.result["status"] == "family_inconsistent"
    assert entry.family_switch == "valid_to_def"
    assert "family boundary disagreement" in entry.result["message"]
    _, _, aux = service.primal(4.9, 1.24)
    assert int(aux[0]) == int(ContourOutcomeReason.RAO_SOLVE_FAILED)
    assert service.statistics()["status_counts"]["family_inconsistent"] == 1


def test_def_answer_without_a_boundary_cf_is_refused(monkeypatch, fake_lmin,
                                                     def_available):
    """A DEF contour whose thrust loss cannot be priced (no cf_vac_boundary)
    is refused (RAO_DEF_UNAVAILABLE), never accepted at multiplier 1."""
    monkeypatch.setattr(ws, "def_boundary_reference",
                        lambda request, **kw: (None, float("nan"), "forced"))
    _install(monkeypatch, _FakeFamilySolver())
    service = _DEF_INPROC.host_service(_L50)
    entry = service.entry(6.0, 1.24)
    assert entry.result["status"] == "def_cf_unavailable"
    _, _, aux = service.primal(6.0, 1.24)
    assert int(aux[0]) == int(ContourOutcomeReason.RAO_DEF_UNAVAILABLE)
    assert service.cf_multiplier(6.0, 1.24) == 1.0


def test_def_multiplier_is_continuous_and_one_at_the_minimum_length(
        monkeypatch, fake_lmin, def_available):
    """m = cf_vac_cde / cf_vac_boundary: exactly 1 on the valid side, -> 1
    as L -> L_min from the DEF side (m - 1 = O(L_min - L))."""
    _install(monkeypatch, _FakeFamilySolver())
    service = _DEF_INPROC.host_service(_L50)
    # L = 50 %: eps* = 5 is the boundary (L_min(5) = 50).
    assert service.cf_multiplier(5.0, 1.24) == 1.0          # L >= L_min: valid
    assert service.cf_multiplier(4.9, 1.24) == 1.0
    gaps = []
    for delta in (1e-1, 1e-2, 1e-3, 1e-4):
        m = service.cf_multiplier(5.0 + delta, 1.24)
        assert m == pytest.approx(_fake_multiplier(5.0 + delta, 1.24, 50.0),
                                  rel=1e-14)
        assert m < 1.0
        gaps.append(1.0 - m)
    # monotone approach, linear in the shortfall 2 delta (dm/dL ~ 1e-3/Cf)
    assert all(a > b for a, b in zip(gaps, gaps[1:]))
    assert gaps[-1] < 2e-7
    assert service.entry(5.0 + 1e-4, 1.24).family == "def"


@pytest.mark.parametrize("eps", [5.5, 6.5, 7.5])
@pytest.mark.parametrize("basis", ["provider", "solver"])
def test_def_multiplier_derivative_matches_central_fd(
        monkeypatch, fake_lmin, def_available, eps, basis):
    """d m / d eps against the analytic derivative of the stand-in and a
    central FD of the provider's own multiplier (step 1e-5 eps, relative
    tolerance 1e-6), at three DEF designs and for both bases: the provider's
    own difference of DEF re-solves (solver fields absent) and the quotient
    rule on the solver's d_cf_vac_cde_d_p / d_cf_vac_boundary_d_p (S12)."""
    _install(monkeypatch, _FakeFamilySolver())
    real_derivatives = rbp.host_derivatives

    def derivatives(answer, names):
        out = real_derivatives(answer, names)
        e, g = float(answer.request.epsilon), float(answer.request.gamma)
        length = float(answer.request.length_pct)
        if basis == "provider":
            out["cf_derivatives"] = {"d_cf_vac_cde_d_p": None,
                                     "d_cf_vac_boundary_d_p": None}
        else:
            h = 1e-6 * e
            d_cde = (_fake_cf_def(e + h, g, length)
                     - _fake_cf_def(e - h, g, length)) / (2 * h)
            d_cfb = 0.03 / e
            out["cf_derivatives"] = {
                "d_cf_vac_cde_d_p": np.asarray([d_cde] + [np.nan] * (len(names) - 1)),
                "d_cf_vac_boundary_d_p": np.asarray([d_cfb] + [np.nan] * (len(names) - 1)),
            }
        return out

    monkeypatch.setattr(rbp, "host_derivatives", derivatives)
    service = _DEF_INPROC.host_service(_L50)
    d = service.cf_multiplier_derivative(eps, 1.24)
    exact = _fake_multiplier_d_eps(eps, 1.24, 50.0)
    h = 1e-5 * eps
    fd = (service.cf_multiplier(eps + h, 1.24)
          - service.cf_multiplier(eps - h, 1.24)) / (2 * h)
    assert d[0] == pytest.approx(exact, rel=1e-6)
    assert d[0] == pytest.approx(fd, rel=1e-6)
    assert d[1] == 0.0                     # constant-property surfaces
    info = service.entry(eps, 1.24).cf_derivative_info
    expected = ("provider_central_difference" if basis == "provider"
                else "solver_fd_resolve_quotient")
    assert info["epsilon"] == expected
    # the component derivatives behind the multiplier are reported
    h_cde = 1e-6 * eps
    d_cde = (_fake_cf_def(eps + h_cde, 1.24, 50.0)
             - _fake_cf_def(eps - h_cde, 1.24, 50.0)) / (2 * h_cde)
    assert info["d_cf_vac_cde:epsilon"] == pytest.approx(d_cde, rel=1e-6)
    assert info["d_cf_vac_boundary:epsilon"] == pytest.approx(0.03 / eps, rel=1e-6)
    stats = service.statistics()
    assert stats["cf_multiplier_derivative_basis"] == {expected: 1}
    assert stats["cf_fd_solves"] == (2 if basis == "provider" else 0)


@pytest.mark.parametrize("eps,gamma", [(6.0, 1.22), (6.5, 1.26), (7.0, 1.30)])
def test_def_multiplier_gamma_column_matches_central_fd(
        monkeypatch, fake_lmin, def_available, eps, gamma):
    """With gamma_derivative the multiplier's gamma column against a
    central FD of the stand-in multiplier (step 1e-6, relative tolerance
    1e-5) at three DEF designs; L_min depends on gamma (10 %/unit).  The
    basis is whatever the real wall_stations derivative path yields on the
    stand-in points (the S12 cf fields when the solver forms them, else the
    provider's own difference with step FD_STEPS['gamma'])."""
    _install(monkeypatch, _FakeFamilySolver())
    provider = rbp.RaoBVPContourProvider(worker="inprocess",
                                         short_nozzle_policy="def",
                                         gamma_derivative=True)
    service = provider.host_service(_L50)
    d = service.cf_multiplier_derivative(eps, gamma)
    h = 1e-6
    fd_g = (_fake_multiplier(eps, gamma + h, 50.0)
            - _fake_multiplier(eps, gamma - h, 50.0)) / (2 * h)
    fd_e = (_fake_multiplier(eps * (1 + h), gamma, 50.0)
            - _fake_multiplier(eps * (1 - h), gamma, 50.0)) / (2 * h * eps)
    assert d[1] == pytest.approx(fd_g, rel=1e-5)
    assert d[0] == pytest.approx(fd_e, rel=1e-5)
    info = service.entry(eps, gamma).cf_derivative_info
    assert info["gamma"] in ("solver_fd_resolve_quotient",
                             "provider_central_difference")
    assert info["epsilon"] in ("solver_fd_resolve_quotient",
                               "provider_central_difference")


def test_def_multiplier_vjp_through_the_engine_seam(monkeypatch, fake_lmin,
                                                    def_available):
    """The traced multiplier from contour_cf_multiplier: its value is the
    host multiplier and jax.grad equals a central FD of it (step 1e-5 eps,
    relative tolerance 1e-6) at three DEF designs; at a valid design it is
    exactly 1.0 with a zero gradient."""
    from lrekit.optimization.nozzle import contour_cf_multiplier, is_unit_cf_multiplier

    _install(monkeypatch, _FakeFamilySolver())

    def m(e):
        return contour_cf_multiplier(_DEF_INPROC, eps=e,
                                     gamma=lambda: jnp.asarray(1.24),
                                     mission=_L50, topo=GridTopology())

    assert not is_unit_cf_multiplier(m(jnp.asarray(6.0)))
    grad = jax.grad(m)
    for eps in (5.5, 6.5, 7.5):
        value = float(m(jnp.asarray(eps)))
        assert value == pytest.approx(_fake_multiplier(eps, 1.24, 50.0), rel=1e-14)
        h = 1e-5 * eps
        fd = (float(m(jnp.asarray(eps + h))) - float(m(jnp.asarray(eps - h)))) / (2 * h)
        assert float(grad(jnp.asarray(eps))) == pytest.approx(fd, rel=1e-6)
    assert float(m(jnp.asarray(4.0))) == 1.0
    assert float(grad(jnp.asarray(4.0))) == 0.0


def test_engine_applies_the_def_multiplier_to_its_thrust_coefficient(
        monkeypatch, fake_lmin, def_available):
    """solve_engine under 'def' at a DEF design: the engine Cf is the
    'constrain' engine Cf at the same design times the host multiplier (the
    stand-in's valid family is made to solve there too, so both programs
    run; the quasi-1D Cf depends on eps, not on the stations)."""
    _install(monkeypatch, _FakeFamilySolver(valid_offset=-100.0,
                                            def_offset=100.0))
    constrain = rbp.RaoBVPContourProvider(worker="inprocess")
    x = _design(6.0)
    a = solve_engine(x, _L50, contour_provider=constrain)
    b = solve_engine(x, _L50, contour_provider=_DEF_INPROC)
    m = _DEF_INPROC.host_service(_L50).cf_multiplier(6.0, float(_L50.gamma))
    assert m == pytest.approx(_fake_multiplier(6.0, 1.24, 50.0), rel=1e-14)
    assert m < 1.0
    assert float(b.Cf) == pytest.approx(m * float(a.Cf), rel=1e-12)


def test_valid_family_designs_are_bitwise_unchanged_under_def(
        monkeypatch, fake_lmin, def_available):
    """A design at or above L_min gets the valid-family stations bit for bit
    (the 'constrain' answer) and a multiplier of exactly 1.0; the 'def'
    policy changes only the L_min row (relaxed) and the identity."""
    _install(monkeypatch, _FakeFamilySolver())
    constrain = rbp.RaoBVPContourProvider(worker="inprocess")
    topo = GridTopology()
    outs = {}
    for name, provider in (("constrain", constrain), ("def", _DEF_INPROC)):
        outs[name] = evaluate_contour(jnp.asarray(0.03), jnp.asarray(4.0), _L50,
                                      topo, gamma=jnp.asarray(1.24),
                                      provider=provider)
    a, b = outs["constrain"], outs["def"]
    np.testing.assert_array_equal(np.asarray(a.grid.x), np.asarray(b.grid.x))
    np.testing.assert_array_equal(np.asarray(a.grid.r), np.asarray(b.grid.r))
    assert int(a.reason_code) == int(b.reason_code) == 0
    assert float(a.grid.chart_domain_violation[2]) == pytest.approx(-2.0)
    assert float(b.grid.chart_domain_violation[2]) == -50.0      # relaxed row
    assert _DEF_INPROC.host_service(_L50).cf_multiplier(4.0, 1.24) == 1.0
    assert constrain.model_identity == rbp.RaoBVPContourProvider().model_identity
    assert constrain.model_identity.endswith(":constrain:b089a828f9a2aeff")


def test_def_policy_identity_and_memo_key_carry_the_family_gate(monkeypatch):
    """The 'def' identity and service key change with the DEF gate; the
    'constrain' identity does not."""
    rbp.reset_services()
    constrain_id = rbp.RaoBVPContourProvider().model_identity
    off = rbp.RaoBVPContourProvider(short_nozzle_policy="def")
    off_id, off_key = off.model_identity, off.service_key(_L50)
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    assert not rbp.def_family_available()          # both gates are needed
    monkeypatch.setattr(rbp, "DEF_FAMILY_AVAILABLE", True)
    assert rbp.def_family_available()
    assert off.model_identity != off_id
    assert off.service_key(_L50) != off_key
    assert off.service_key(_L50).def_available is True
    assert rbp.RaoBVPContourProvider().model_identity == constrain_id
    assert rbp.RaoBVPContourProvider().service_key(_L50).def_available is False
    assert ":def:" in off.model_identity and ":constrain:" in constrain_id


# --------------------------------------------------------------------------- #
# Failed-solve log (IBR-53 M14) and BD interpolation option (IBR-53 M13)       #
# --------------------------------------------------------------------------- #
def test_failed_solves_are_logged_bounded_and_typed(monkeypatch, fake_lmin):
    """Every non-ok primal solve is counted; the first FAILED_SOLVE_LOG_MAX
    are kept verbatim as plain, JSON-serialisable records."""
    assert rbp.FAILED_SOLVE_LOG_MAX == 20
    _install(monkeypatch, _FakeSolver(status="seed_unresolved"))
    service = _INPROC.host_service(MissionSpec())
    designs = [3.2 + 0.1 * k for k in range(25)]
    for eps in designs:
        service.entry(eps, 1.24)
    stats = service.statistics()
    log = stats["failed_solves"]
    assert stats["failed_solves_total"] == 25       # no warm retries: no ok neighbour
    assert len(log) == rbp.FAILED_SOLVE_LOG_MAX
    for record, eps in zip(log, designs):
        assert set(record) == {"eps", "gamma", "family", "status", "warm_used",
                               "detail"}
        assert record["eps"] == pytest.approx(eps, rel=1e-10)
        assert type(record["eps"]) is float and type(record["gamma"]) is float
        assert record["family"] == "valid" and record["status"] == "seed_unresolved"
        assert record["warm_used"] is False
        assert isinstance(record["detail"], str) and len(record["detail"]) <= 200
    json.dumps(stats)
    rbp.reset_services()


def test_failed_solve_log_records_the_policy_status(monkeypatch, fake_lmin):
    """The log carries the provider status (not_admissible, not_promoted),
    not only the wall status."""
    _install(monkeypatch, _FakeSolver(admissible=lambda eps, warm: False))
    service = _INPROC.host_service(MissionSpec())
    service.entry(5.0, 1.24)
    (record,) = service.statistics()["failed_solves"]
    assert record["status"] == "not_admissible"
    assert "admissibility" in record["detail"]
    rbp.reset_services()


def test_policy_rejection_reports_the_actual_reliability(monkeypatch, fake_lmin):
    _install(monkeypatch, _FakeSolver(reliability="moc_compatible"))
    provider = replace(_INPROC, reliability_policy="require_promoted")
    report = provider.contour_report(MissionSpec(), 5.0, 1.24)
    (record,) = report["statistics"]["failed_solves"]
    assert record["status"] == "not_promoted"
    assert "moc_compatible" in record["detail"]
    assert "require_promoted" in report["design"]["message"]
    assert report["design"]["wall_status"] == "ok"
    record["status"] = "edited"
    assert provider.statistics(MissionSpec())["failed_solves"][0]["status"] == "not_promoted"
    rbp.reset_services()


def test_bd_interpolation_option_is_validated_and_part_of_every_identity(
        monkeypatch, fake_lmin):
    assert rbp.BD_INTERPOLATIONS == ("linear", "c1")
    assert rbp.RaoBVPContourProvider().bd_interpolation == "linear"
    with pytest.raises(ValueError, match="bd_interpolation"):
        rbp.RaoBVPContourProvider(bd_interpolation="cubic")
    linear = rbp.RaoBVPContourProvider(worker="inprocess")
    c1 = rbp.RaoBVPContourProvider(worker="inprocess", bd_interpolation="c1")
    mission = MissionSpec()
    assert linear.model_identity == rbp.RaoBVPContourProvider().model_identity
    assert c1.model_identity != linear.model_identity
    assert c1.service_key(mission) != linear.service_key(mission)
    assert c1.service_key(mission).bd_interpolation == "c1"
    lin_service, c1_service = linear.host_service(mission), c1.host_service(mission)
    assert c1_service._lmin_identity() != lin_service._lmin_identity()
    # the request carries the rule to wall_stations
    seen = []

    class _Recording(_FakeSolver):
        def __call__(self, request, **kw):
            seen.append(request.bd_interpolation)
            return super().__call__(request, **kw)

    _install(monkeypatch, _Recording())
    c1.host_service(mission).entry(5.0, 1.24)
    linear.host_service(mission).entry(5.0, 1.24)
    assert seen == ["c1", "linear"]
    assert "bd_interpolation" not in linear.host_service(mission)._request(5.0, 1.24)
    assert c1.contour_report(mission, 5.0, 1.24)["bd_interpolation"] == "c1"
    rbp.reset_services()


# --------------------------------------------------------------------------- #
# Short-nozzle Cf multiplier seam (IBR-53 M11)                                 #
# --------------------------------------------------------------------------- #
def test_cf_multiplier_is_a_python_one_for_top_and_the_valid_family():
    from lrekit.optimization.nozzle import (
        DEFAULT_CONTOUR_PROVIDER,
        contour_cf_multiplier,
        is_unit_cf_multiplier,
    )

    def gamma_must_not_be_evaluated():
        raise AssertionError("gamma evaluated for a unit multiplier")

    mission = MissionSpec()
    for provider in (None, DEFAULT_CONTOUR_PROVIDER, ANALYTIC_TOP_PROVIDER_ID,
                     RAO_BVP_PROVIDER_ID, _INPROC,
                     rbp.RaoBVPContourProvider(short_nozzle_policy="def")):
        value = contour_cf_multiplier(provider, eps=jnp.asarray(5.0),
                                      gamma=gamma_must_not_be_evaluated,
                                      mission=mission)
        assert type(value) is float and value == 1.0
        assert is_unit_cf_multiplier(value)
    assert not is_unit_cf_multiplier(jnp.asarray(1.0))
    assert not is_unit_cf_multiplier(1)


def test_unit_cf_multiplier_leaves_the_traced_residual_unchanged():
    """jaxpr equality: the Python 1.0 adds no operation to the outer
    residual (the TOP and Rao-BVP-'constrain' programs are unchanged); a
    traced multiplier adds exactly the multiply and gives the same value."""
    from lrekit.optimization.assembly import StateScales
    from lrekit.optimization.engine import (
        chamber_surfaces_for,
        engine_residual,
    )

    mission = MissionSpec()
    surfaces = chamber_surfaces_for(mission)
    scales = StateScales.from_mission(mission)
    x = _design()
    y = jnp.asarray([1.0, 1.0])

    def default(y):
        return engine_residual(y, x, mission, surfaces, scales, False)

    def unit(y):
        return engine_residual(y, x, mission, surfaces, scales, False, 1.0)

    def traced(y, m):
        return engine_residual(y, x, mission, surfaces, scales, False, m)

    assert str(jax.make_jaxpr(default)(y)) == str(jax.make_jaxpr(unit)(y))
    one = jnp.asarray(1.0)
    assert str(jax.make_jaxpr(traced)(y, one)) != str(jax.make_jaxpr(unit)(y))
    np.testing.assert_array_equal(np.asarray(traced(y, one)),
                                  np.asarray(unit(y)))
    # solve_engine at the default TOP provider: identical results with and
    # without an explicit provider selection.
    a = solve_engine(x, mission)
    b = solve_engine(x, mission, contour_provider=ANALYTIC_TOP_PROVIDER_ID)
    assert float(a.Cf) == float(b.Cf) and float(a.Rt) == float(b.Rt)


# --------------------------------------------------------------------------- #
# 2-D L_min table and node cache (IBR-53 M9)                                   #
# --------------------------------------------------------------------------- #
def _separable_lmin(request):
    """L = 30 + 12 ln(eps) + 40 (gamma - 1.2)^2: exact zero twist."""
    e, g = float(request["epsilon"]), float(request["gamma"])
    return {"status": "ok",
            "length_pct": 30.0 + 12.0 * math.log(e) + 40.0 * (g - 1.2) ** 2,
            "d_eps": 12.0 / e, "d_gamma": 80.0 * (g - 1.2), "solve_s": 0.0,
            "model_identity": ws.minimum_length_model_identity(
                request["resolution"], request["ru_over_rt"], request["rd_over_rt"])}


def _lmin_service(monkeypatch, fake=_separable_lmin, **kw):
    rbp.reset_services()
    monkeypatch.setattr(rbp, "host_minimum_length", fake)
    provider = rbp.RaoBVPContourProvider(worker="inprocess",
                                         gamma_derivative=True, **kw)
    return provider.host_service(MissionSpec())


def test_2d_minimum_length_table_is_exact_at_nodes_and_c1(monkeypatch):
    """Exact at every (eps, gamma) node; within the bicubic Hermite bound
    between nodes (0.1 %); its derivatives are the interpolant's own
    (central FD, 1e-7) and continuous across eps and gamma node lines."""
    service = _lmin_service(monkeypatch)
    f = lambda e, g: 30.0 + 12.0 * math.log(e) + 40.0 * (g - 1.2) ** 2  # noqa: E731
    for e in (3.0, 5.0, 8.0, 50.0):
        for g in rbp.MINIMUM_LENGTH_GAMMA_NODES:
            v, de, dg, ok = service.minimum_length(e, g)
            assert ok == 1.0
            assert v == pytest.approx(f(e, g), rel=1e-14)
            assert de == pytest.approx(12.0 / e, rel=1e-12)
            assert dg == pytest.approx(80.0 * (g - 1.2), rel=1e-12, abs=1e-12)
    h = 1e-6
    for e, g in ((4.0, 1.22), (10.0, 1.32), (4.524, 1.24), (33.0, 1.38)):
        v, de, dg, _ = service.minimum_length(e, g)
        assert v == pytest.approx(f(e, g), rel=1e-3)
        fde = (service.minimum_length(e + h, g)[0]
               - service.minimum_length(e - h, g)[0]) / (2 * h)
        fdg = (service.minimum_length(e, g + h)[0]
               - service.minimum_length(e, g - h)[0]) / (2 * h)
        assert de == pytest.approx(fde, rel=1e-7)
        assert dg == pytest.approx(fdg, rel=1e-6, abs=1e-8)
    for e, g in ((5.0, 1.27), (8.0, 1.33)):        # across an eps node line
        left = service.minimum_length(e - 1e-9, g)
        right = service.minimum_length(e + 1e-9, g)
        np.testing.assert_allclose(left[:3], right[:3], rtol=1e-6)
    for e, g in ((4.2, 1.25), (9.0, 1.30)):        # across a gamma node line
        low = service.minimum_length(e, g - 1e-9)
        high = service.minimum_length(e, g + 1e-9)
        np.testing.assert_allclose(low[:3], high[:3], rtol=1e-6, atol=1e-7)
    assert rbp.MINIMUM_LENGTH_TWIST == 0.0
    rbp.reset_services()


def test_2d_table_is_inactive_when_a_corner_lacks_a_gamma_derivative(monkeypatch):
    def no_gamma(request):
        out = _separable_lmin(request)
        out["d_gamma"] = float("nan")
        return out

    service = _lmin_service(monkeypatch, fake=no_gamma)
    np.testing.assert_array_equal(service.minimum_length(4.0, 1.22), np.zeros(4))
    assert service.statistics()["lmin_status_counts"][
        "gamma_derivative_unavailable"] == 1
    rbp.reset_services()


def test_constant_gamma_minimum_length_path_is_bit_identical(monkeypatch):
    """gamma_derivative False keeps the round-1 1-D table: nodes at the
    design gamma only, and the value is the 1-D Hermite formula exactly."""
    rbp.reset_services()
    calls = []

    def curved(request):
        calls.append((float(request["epsilon"]), float(request["gamma"])))
        return _separable_lmin(request)

    monkeypatch.setattr(rbp, "host_minimum_length", curved)
    service = _INPROC.host_service(MissionSpec())
    assert service.key.gamma_derivative is False
    v = service.minimum_length(4.524, 1.24)
    a = service._minimum_length_node(3.0, 1.24)
    b = service._minimum_length_node(5.0, 1.24)
    h, t = 2.0, (4.524 - 3.0) / 2.0
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    assert v[0] == h00 * a[0] + h10 * h * a[1] + h01 * b[0] + h11 * h * b[1]
    assert v[2] == 0.0
    assert {g for _, g in calls} == {rbp._quantise(1.24)}
    rbp.reset_services()


def test_lmin_cache_invalidated_when_solver_changes_without_version_bump(
        monkeypatch, tmp_path):
    path = str(tmp_path / "lmin.json")
    before = _lmin_service(monkeypatch, lmin_cache_path=path)
    first = before.minimum_length(4.0, 1.22)
    monkeypatch.setattr(ws, "_LMIN_BISECTIONS", ws._LMIN_BISECTIONS + 1)
    after = _lmin_service(monkeypatch, lmin_cache_path=path)
    np.testing.assert_array_equal(after.minimum_length(4.0, 1.22), first)
    assert after.statistics()["lmin_cache_hits"] == 0
    assert after.statistics()["lmin_solves"] == 4


@pytest.mark.parametrize("issue", ["seed_failed", "missing_slope"])
def test_lmin_cache_retries_failed_or_nonfinite_nodes(monkeypatch, tmp_path, issue):
    path = str(tmp_path / "lmin.json")

    def interrupted(request):
        out = _separable_lmin(request)
        if request["epsilon"] == 3.0 and request["gamma"] == 1.25:
            if issue == "seed_failed":
                out["status"] = issue
            else:
                out["d_gamma"] = float("nan")
        return out

    before = _lmin_service(monkeypatch, fake=interrupted, lmin_cache_path=path)
    assert before.minimum_length(4.0, 1.22)[3] == 0
    assert before.statistics()["lmin_cache_writes"] == 3
    after = _lmin_service(monkeypatch, lmin_cache_path=path)
    assert after.minimum_length(4.0, 1.22)[3] == 1
    assert after.statistics()["lmin_cache_hits"] == 3
    assert after.statistics()["lmin_solves"] == 1


@pytest.mark.parametrize("damage", [
    {"status": "seed_failed"}, {"solver_model_identity": "stale"},
    {"value": [0.0]}, {"value": [1.0, 2.0, None, 1.0]},
    {"value": [10**400, 2.0, 3.0, 1.0]},
])
def test_lmin_cache_rejects_corrupt_records(monkeypatch, tmp_path, damage):
    path = tmp_path / "lmin.json"
    before = _lmin_service(monkeypatch, lmin_cache_path=str(path))
    expected = before.minimum_length(4.0, 1.22)
    doc = json.loads(path.read_text())
    (table,) = doc["tables"].values()
    table["nodes"]["3.0|1.25"].update(damage)
    path.write_text(json.dumps(doc))
    after = _lmin_service(monkeypatch, lmin_cache_path=str(path))
    np.testing.assert_array_equal(after.minimum_length(4.0, 1.22), expected)
    assert after.statistics()["lmin_cache_rejections"] == 1
    assert after.statistics()["lmin_cache_hits"] == 3
    assert after.statistics()["lmin_solves"] == 1


def test_lmin_cache_rejects_mistyped_table_identity(monkeypatch, tmp_path):
    path = tmp_path / "lmin.json"
    service = _lmin_service(monkeypatch, lmin_cache_path=str(path))
    service.minimum_length(4.0, 1.22)
    doc = json.loads(path.read_text())
    (table,) = doc["tables"].values()
    # Python compares 1 equal to True, but they hash differently in JSON.
    assert table["identity"]["gamma_derivative"] is True
    table["identity"]["gamma_derivative"] = 1
    damaged = json.dumps(doc)
    path.write_text(damaged)
    service = _lmin_service(monkeypatch, lmin_cache_path=str(path))
    with pytest.raises(RuntimeError, match="invalid table"):
        service.minimum_length(4.0, 1.22)
    assert path.read_text() == damaged


@pytest.mark.parametrize("second_resolution", ["prod24", "prod12"])
def test_lmin_cache_concurrent_writes_keep_both_nodes(monkeypatch, tmp_path,
                                                      second_resolution):
    path = tmp_path / "tables" / "lmin.json"
    first = _lmin_service(monkeypatch, lmin_cache_path=str(path))
    second = rbp.RaoHostService(replace(first.key, resolution=second_resolution))
    first._cache_table()
    loaded = Event()
    resume = Event()
    second_solving = Event()
    load_document = first._cache_document

    def pause_after_load():
        document = load_document()
        loaded.set()
        assert resume.wait(5)
        return document

    def fake_second_solve(request):
        second_solving.set()
        return _separable_lmin(request)

    monkeypatch.setattr(first, "_cache_document", pause_after_load)
    monkeypatch.setattr(second._worker, "minimum_length", fake_second_solve)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first_write = executor.submit(first._minimum_length_node, 3.0, 1.25)
        try:
            assert loaded.wait(5)
            second_write = executor.submit(second._minimum_length_node, 5.0, 1.25)
            assert second_solving.wait(5)
            # Without a merge lock, the second writer can finish and the
            # first will replace its work using the older snapshot.
            try:
                second_write.result(timeout=1)
            except FutureTimeoutError:
                pass
        finally:
            resume.set()
        first_write.result(timeout=5)
        second_write.result(timeout=5)

    doc = json.loads(path.read_text())
    assert {(table["identity"]["resolution"], node)
            for table in doc["tables"].values() for node in table["nodes"]} == {
        ("prod24", first._node_key(3.0, 1.25)),
        (second_resolution, second._node_key(5.0, 1.25)),
    }


def test_lmin_node_cache_is_reused_and_keyed_by_model_identity(monkeypatch, tmp_path):
    path = tmp_path / "lmin_cache.json"
    calls = []

    def counted(request):
        calls.append((float(request["epsilon"]), float(request["gamma"])))
        return _separable_lmin(request)

    service = _lmin_service(monkeypatch, fake=counted, lmin_cache_path=str(path))
    first = service.minimum_length(4.0, 1.22)
    assert len(calls) == 4 and path.exists()
    doc = json.loads(path.read_text())
    assert doc["format"] == rbp.LMIN_CACHE_FORMAT
    (table,) = doc["tables"].values()
    assert len(table["nodes"]) == 4
    assert table["identity"]["resolution"] == "prod24"
    assert table["identity"]["gamma_derivative"] is True
    # A fresh process-equivalent service reads the nodes: no new S4 call,
    # bit-identical row.
    service = _lmin_service(monkeypatch, fake=counted, lmin_cache_path=str(path))
    again = service.minimum_length(4.0, 1.22)
    np.testing.assert_array_equal(first, again)
    assert len(calls) == 4
    assert service.statistics()["lmin_cache_hits"] == 4
    assert service.statistics()["lmin_solves"] == 0
    # The path is storage, not model: the provider identity ignores it.
    assert (rbp.RaoBVPContourProvider(lmin_cache_path=str(path)).model_identity
            == rbp.RaoBVPContourProvider().model_identity)
    # Another model identity (resolution) does not reuse those nodes.
    service = _lmin_service(monkeypatch, fake=counted, lmin_cache_path=str(path),
                            resolution="prod12")
    service.minimum_length(4.0, 1.22)
    assert len(calls) == 8
    assert len(json.loads(path.read_text())["tables"]) == 2
    # A file of another format is refused, never silently overwritten.
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "something-else", "tables": {}}))
    service = _lmin_service(monkeypatch, fake=counted, lmin_cache_path=str(bad))
    with pytest.raises(RuntimeError, match="format"):
        service.minimum_length(4.0, 1.22)
    rbp.reset_services()


# --------------------------------------------------------------------------- #
# Real BVP (slow)                                                             #
# --------------------------------------------------------------------------- #
_REQ = {"length_pct": 80.0, "ru_over_rt": 1.5, "rd_over_rt": 0.382,
        "n_arc": 4, "n_bell": 10, "resolution": "prod24", "family": "valid"}


@pytest.mark.slow
@pytest.mark.parametrize("eps", [3.144, 4.524, 6.0])
def test_real_provider_stations_and_jacobian_equal_wall_stations(eps):
    """IBR-53 M7 gate: through the subprocess worker, the provider's
    stations and eps Jacobian equal the solver track's public answer
    (solve_rao_wall_stations + wall_station_derivatives in this process) to
    1e-12 Rt; both are deterministic cold-base solves with warm FD sides."""
    rbp.reset_services()
    q = rbp._quantise(eps)
    service = rbp.RaoBVPContourProvider().host_service(MissionSpec(gamma=1.24))
    x, r, aux = service.primal(q, 1.24)
    jx, jr = service.jacobian(q, 1.24)
    base = ws.solve_rao_wall_stations(ws.RaoWallRequest(
        epsilon=q, gamma=1.24, length_pct=80.0, derivatives=()))
    assert base.ok and base.admissible and int(aux[0]) == 0
    deriv = ws.wall_station_derivatives(base, ("epsilon",))
    np.testing.assert_allclose(x, base.x_over_rt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(r, base.r_over_rt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(jx[1:, 0], deriv.jac_x[1:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(jr[1:, 0], deriv.jac_r[1:, 0], rtol=0, atol=1e-12)
    assert service.entries()[0].jacobian_info["epsilon"] == deriv.stencils["epsilon"]
    rbp.reset_services()


@pytest.mark.slow
def test_real_def_multiplier_and_cf_derivative_at_the_k5b_design(monkeypatch):
    """IBR-53 M11 gate on the real solver, both DEF gates monkeypatched in
    this process (in-process worker: a subprocess worker imports the
    shipped gate, False).  (gamma, eps, L) = (1.24, 4.524, 50 %) is below
    L_min (about 52.4 %), so the L_min row predicts DEF; the multiplier
    cf_vac_cde / cf_vac_boundary must reproduce the round-3 review value
    0.99253 (builds/ibr53/r2/lead_r3/k5_fd.log: 0.9925336) to 1e-4, and
    d cf_vac_cde / d eps the review's central difference of cold DEF
    re-solves at 2h (0.035695) to 3 % (different step and warm sides)."""
    monkeypatch.setattr(ws, "DEF_FAMILY_AVAILABLE", True)
    monkeypatch.setattr(rbp, "DEF_FAMILY_AVAILABLE", True)
    rbp.reset_services()
    provider = rbp.RaoBVPContourProvider(worker="inprocess",
                                         short_nozzle_policy="def")
    mission = MissionSpec(length_pct=50.0, gamma=1.24)
    service = provider.host_service(mission)
    q = rbp._quantise(4.524)
    entry = service.entry(q, 1.24)
    assert entry.result["status"] == "ok", entry.result.get("message")
    assert entry.predicted_family == "def" and entry.family == "def"
    assert entry.result["family"] == ws.FAMILY_DEF
    m = service.cf_multiplier(q, 1.24)
    assert abs(m - 0.99253) <= 1e-4, m
    d = service.cf_multiplier_derivative(q, 1.24)
    info = entry.cf_derivative_info
    assert math.isfinite(d[0]), info
    assert info["d_cf_vac_cde:epsilon"] == pytest.approx(0.0357, rel=0.03), info
    report = provider.contour_report(mission, q, 1.24)
    assert report["design"]["family"] == "def"
    assert report["design"]["cf_multiplier"] == pytest.approx(m, rel=1e-14)
    json.dumps(report)
    rbp.reset_services()


@pytest.mark.slow
def test_real_minimum_length_case_is_a_typed_outcome():
    """L 40 % at eps 3, gamma 1.24 is below the measured S4 minimum length
    (50.49 %, builds/ibr53/r2/mdo/lmin_probe.json): a typed outcome, never a
    contour."""
    out = rbp.host_solve({**_REQ, "epsilon": 3.0, "gamma": 1.24,
                          "length_pct": 40.0})
    assert out["status"] in ("minimum_length", "invalid_region"), out
    assert rbp._STATUS_TO_REASON[out["status"]] == (
        ContourOutcomeReason.RAO_MINIMUM_LENGTH
    )


@pytest.mark.slow
@pytest.mark.parametrize("eps", [4.524, 5.0, 6.0])
def test_real_fd_resolve_jacobian_matches_wider_central_difference(eps):
    """fd_resolve d(r/Rt)/d eps (step FD_REL_STEP_EPS*eps = 3e-4 eps) vs an
    independent central difference at 1e-4 eps, both warm-started from the
    same centre (the solver track measured 3e-4 and 1e-4 to agree to 2e-7 of
    the column scale at eps 4.524).  Tolerance: 5e-3 relative on stations
    with |dr/deps| > 1e-2, else 1e-4 absolute (3e-8 Rt root scatter over the
    2e-4 eps reference span bounds the noise at ~3e-5)."""
    rbp.reset_services()
    service = rbp.RaoBVPContourProvider(worker="inprocess").host_service(
        MissionSpec(gamma=1.24)
    )
    jx, jr = service.jacobian(eps, 1.24)
    entry = service.entries()[0]
    warm = entry.result["answer"].warm_state
    h = 1e-4 * eps
    plus = rbp.host_solve({**_REQ, "epsilon": eps + h, "gamma": 1.24}, warm)
    minus = rbp.host_solve({**_REQ, "epsilon": eps - h, "gamma": 1.24}, warm)
    assert plus["status"] == minus["status"] == "ok"
    if (tuple(plus["topology_signature"]) != tuple(entry.result["topology_signature"])
            or tuple(minus["topology_signature"])
            != tuple(entry.result["topology_signature"])):
        pytest.skip("reference step crosses a topology change")
    if entry.jacobian_info.get("epsilon") != "central":
        pytest.skip("provider column is one-sided at this design")
    ref = (np.asarray(plus["r_over_rt"]) - np.asarray(minus["r_over_rt"])) / (2 * h)
    big = np.abs(ref) > 1e-2
    np.testing.assert_allclose(jr[1:-1][big[1:-1], 0], ref[1:-1][big[1:-1]], rtol=5e-3)
    np.testing.assert_allclose(jr[1:-1][~big[1:-1], 0], ref[1:-1][~big[1:-1]], atol=1e-4)
    rbp.reset_services()


@pytest.mark.slow
def test_real_minimum_length_table_tracks_the_solver_minimum():
    """Table nodes are the S4 minimum length itself; between nodes the
    Hermite value and slope track a direct S4 solve (gamma 1.24, prod24:
    measured L_min 50.49 / 52.43 / 55.44 % at eps 3 / 4.524 / 8, far below
    L 80).  Measured table error (builds/ibr53/r2/mdo/lmin_verify.json):
    value 1.3e-4 / 8.9e-5 relative and slope 5.3 % / 4.8 % at eps 4.524 /
    6.5 (cubic Hermite on brackets of width 2-3); tolerances 0.2 % in value
    and 8 % in slope."""
    rbp.reset_services()
    service = rbp.RaoBVPContourProvider(worker="inprocess").host_service(MissionSpec())
    node = service.minimum_length(3.0, 1.24)
    direct3 = ws.rao_minimum_length(3.0, 1.24, resolution="prod24",
                                    gamma_derivative=False)
    assert direct3.status == "ok"
    assert node[0] == direct3.length_pct and node[1] == direct3.d_length_pct_d_epsilon
    mid = service.minimum_length(4.524, 1.24)
    direct = ws.rao_minimum_length(4.524, 1.24, resolution="prod24",
                                   gamma_derivative=False)
    assert direct.status == "ok" and mid[3] == 1.0
    assert mid[0] == pytest.approx(direct.length_pct, rel=2e-3)
    assert mid[1] == pytest.approx(direct.d_length_pct_d_epsilon, rel=8e-2)
    assert mid[0] < 80.0
    rbp.reset_services()


@pytest.mark.slow
def test_real_2d_minimum_length_midpoint_tracks_the_solver_minimum(tmp_path):
    """IBR-53 M9: the 2-D table inside the cell eps [5, 8] x gamma
    [1.20, 1.25] (four S4 corner nodes with dL/dgamma, ~4 min) is within
    0.2 % of a direct S4 solve; the node cache then answers the same row
    with no S4 call.  (Cells with an eps-3 corner are inactive today: S4
    returned seed_failed at (3, 1.25) and no dL/dgamma at (3, 1.35),
    builds/ibr53/r2/mdo_r2/lmin2d_cache.json.)"""
    rbp.reset_services()
    path = str(tmp_path / "lmin.json")
    provider = rbp.RaoBVPContourProvider(worker="inprocess", gamma_derivative=True,
                                         lmin_cache_path=path)
    service = provider.host_service(MissionSpec())
    row = service.minimum_length(6.5, 1.22)
    direct = ws.rao_minimum_length(6.5, 1.22, resolution="prod24",
                                   gamma_derivative=False)
    assert direct.status == "ok" and row[3] == 1.0
    assert row[0] == pytest.approx(direct.length_pct, rel=2e-3)
    rbp.reset_services()
    service = provider.host_service(MissionSpec())
    np.testing.assert_array_equal(service.minimum_length(6.5, 1.22), row)
    assert service.statistics()["lmin_solves"] == 0
    rbp.reset_services()
