"""
Phase 7 — Rao TOP chart benchmark sweep.

Run :func:`lrekit.components.nozzle.solvers.variational.solve_rao_bvp` with
``angle_boundary_mode='free'`` across the (eps, length_pct) chart grid
(NASA SP-125 Figure 4-14, v2 reviewer digitization held in
:mod:`lrekit.components.nozzle.top_chart`: eps 5-50, length 60-100 %, no
extrapolation; owner decision D-02, 2026-12-12) and compare the BVP's
*reported* theta_N / theta_E against the chart tables in
:mod:`lrekit.components.nozzle.geometry` (``_THETA_N_TABLE`` / ``_THETA_E_TABLE``).

J5 DE-CIRCULARIZATION (2026-06-12) — what the columns mean now:

* ``solver_theta_n`` is the kernel arc-end angle theta_B the BVP
  closed on (seed secant fixed-end closure) and ``solver_theta_e`` is
  the solved CE exit flow angle.  Both are genuine solver outputs.
  Pre-J5 they were a chart echo (``_design_angles_rad`` lookup —
  err_n was circularly ~0) and the chart-N → exit straight chord
  (with ``evaluate_moc=False`` the export wall *is* that chord;
  pure geometry reproduces the old "solved theta_E" record table to
  ~0.1 deg) — neither contained solver information.
* The chart is the thrust-optimized-parabola (TOP) wall-angle chart,
  i.e. a parabola-approximation model, not the exact variational
  solution (the originating Rao 1960 chart paper is not held).  At
  eps=10/L80 the smooth stationary-DE root sits at theta_B = 25.57 deg
  / theta_E = 11.12 deg (test_smooth_existence_root_regression) vs the
  v2 chart knot 25.74 / 10.49 deg (lookup_angles(10, 80)); the
  superseded v1 table read 30 / 15.5 deg there.  Because the v2 chart
  sits within ~1 deg of the exact root at this corner, closeness to the
  chart is no longer evidence either way about a chart echo;
  de-circularization is shown by chart perturbation instead
  (test_reported_angles_are_solver_outputs_not_chart).  Deltas are the
  benchmark's documented FINDING; the right ground-truth question is
  "what does the exact variational solution say across the grid".

Gates, accordingly:

* the live full-grid test asserts sweep completion + physical-band
  sanity and RECORDS the deltas (numeric delta baselines get pinned
  from the de-circularized host record run of
  ``tests/experiments/nozzle/j5_chart_sweep.py``);
* the historical plan-target gate (RMS < 1.5 / max < 3 deg agreement
  with the chart) is tested as an explicit *negative applicability*
  regression: the exact solution must not be certified against a tolerance
  defined for the different parabola-fit model.

Marked ``@pytest.mark.slow`` -- the full sub-grid runs ~3 min.  CI
runs this nightly / on release candidates.
"""

from __future__ import annotations

import math
from functools import lru_cache

import pytest

from lrekit.verification.benchmarks import (
    DEFAULT_CHART_EPSILON_GRID,
    DEFAULT_CHART_LENGTH_PCT_GRID,
    format_chart_benchmark_report,
    rao_variational_chart_benchmark,
)
from lrekit.components.nozzle.geometry import lookup_angles
from lrekit.components.nozzle.solvers.variational import RaoSolverConfig, solve_rao_bvp


@lru_cache(maxsize=1)
def _full_chart_sweep():
    """Share the expensive deterministic sweep across the two slow gates."""
    return rao_variational_chart_benchmark()


# ---------------------------------------------------------------------
#  Spot-check (fast): a single chart corner under the documented gate.
# ---------------------------------------------------------------------


def test_chart_corner_e10_l80_within_tolerance():
    """Single representative case (eps=10, length_pct=80): the v2
    chart reads theta_N = 25.74 deg / theta_E = 10.49 deg (exact knot of
    lookup_angles); the exact smooth root sits at theta_B = 25.57 /
    theta_E = 11.12 deg, so the expected deltas are under 1 deg each
    (they were ~4.4 deg against the superseded v1 30 / 15.5 deg).  The
    8-deg band is a basin-escape catch, not a chart-agreement gate, so
    it is deliberately left unchanged by the chart re-baseline."""
    theta_n_chart, theta_e_chart = lookup_angles(10.0, 80.0)
    cfg = RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0,
        length_pct=80.0,
        n_control=10, n_kernel=10,
        max_nfev=300, residual_tol=5e-3,
        evaluate_moc=False,
        angle_boundary_mode="free",
    )
    sol = solve_rao_bvp(cfg)
    theta_n = math.degrees(sol.theta_N)
    theta_e = math.degrees(sol.theta_E)
    err_n = abs(theta_n - theta_n_chart)
    err_e = abs(theta_e - theta_e_chart)
    assert err_n < 8.0, (
        f"theta_N delta {err_n:.2f} deg "
        f"(chart {theta_n_chart:.2f}, solver {theta_n:.2f})"
    )
    assert err_e < 8.0, (
        f"theta_E delta {err_e:.2f} deg "
        f"(chart {theta_e_chart:.2f}, solver {theta_e:.2f})"
    )
    # De-circularization guard: the reported theta_N must be the
    # secant-solved kernel angle, not a chart echo or guess fallback.
    src = sol.construction_diagnostics["design_angles"]["theta_N_source"]
    assert src == "kernel_theta_B:fixed_end_secant", src


# ---------------------------------------------------------------------
#  J5 de-circularization unit gates (fast, no least-squares: the
#  max_nfev=0 path evaluates the seed + export only, so these run
#  without JAX and pin the *reporting* semantics).
# ---------------------------------------------------------------------


def _reporting_only_config(**overrides):
    base = dict(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0,
        length_pct=80.0,
        n_control=8, n_kernel=8,
        max_nfev=0, residual_tol=5e-3,
        evaluate_moc=False,
        angle_boundary_mode="free",
    )
    base.update(overrides)
    return RaoSolverConfig(**base)


def test_off_chart_wall_seed_reports_fallback_without_chart_values():
    sol = solve_rao_bvp(_reporting_only_config(epsilon=4.524, formulation="legacy"))
    diagnostic = sol.construction_diagnostics["design_angles"]
    assert diagnostic["theta_N_source"] == "chart_domain_seed_fallback"
    assert diagnostic["seed_angle_source"] == "chart_domain_seed_fallback"
    assert diagnostic["theta_N_chart_deg"] is None
    assert diagnostic["theta_E_chart_deg"] is None
    assert diagnostic["chart_provenance"] is None
    assert diagnostic["theta_N_seed_deg"] == pytest.approx(diagnostic["theta_N_reported_deg"])


def test_seed_angle_lookup_propagates_unexpected_errors(monkeypatch):
    from lrekit.components.nozzle import geometry
    from lrekit.components.nozzle.solvers.variational import _design_angles_rad

    def broken_lookup(*args):
        raise ValueError("could not read chart data")

    monkeypatch.setattr(geometry, "lookup_angles", broken_lookup)
    with pytest.raises(ValueError, match="could not read chart data"):
        _design_angles_rad(10.0, 80.0)


def test_reported_angles_are_solver_outputs_not_chart(monkeypatch):
    """Characteristic formulation: theta_N is the kernel theta_B (the
    fixed-end secant closure, ~24.7 deg at the reference, within 1 deg of
    the 25.57 deg smooth existence root) and theta_E is the CE exit flow
    angle (NOT the export-wall chord, which sits at ~18.6 deg here).

    The v2 chart knot at the reference (25.74 / 10.49 deg) lies close to
    the solver's answer, so distance from the chart cannot show
    de-circularization (the retired guard ``|theta_N - chart| > 1.5``
    only held against the superseded v1 value of 30 deg).  Instead the
    chart is perturbed to (35, 20) deg and the reported angles must not
    move while the chart diagnostics do."""
    import lrekit.components.nozzle.geometry as geometry

    sol = solve_rao_bvp(_reporting_only_config())
    theta_n_chart, theta_e_chart = lookup_angles(10.0, 80.0)

    assert sol.topology is not None
    # Exactly the kernel/topology angle, by identity not coincidence.
    assert sol.theta_N == pytest.approx(sol.topology.theta_B, abs=1e-12)
    # Near the solver-independent smooth existence root (the seed
    # secant localizes theta_B to ~0.2 deg in 8 bisections).
    assert math.degrees(sol.theta_N) == pytest.approx(25.5659, abs=1.0)

    # Demonstrably de-circularized: the solver reads the chart (the
    # perturbed values reach the diagnostics) but the reported angles
    # are independent of it.
    monkeypatch.setattr(
        geometry, "lookup_angles", lambda epsilon, length_pct: (35.0, 20.0)
    )
    perturbed = solve_rao_bvp(_reporting_only_config())
    perturbed_diag = perturbed.construction_diagnostics["design_angles"]
    assert perturbed_diag["theta_N_chart_deg"] == pytest.approx(35.0, abs=1e-9)
    assert perturbed_diag["theta_E_chart_deg"] == pytest.approx(20.0, abs=1e-9)
    assert perturbed.theta_N == pytest.approx(sol.theta_N, abs=1e-12)
    assert perturbed.theta_E == pytest.approx(sol.theta_E, abs=1e-12)
    monkeypatch.undo()

    # theta_E is the CE exit flow angle, exactly.
    ce_exit = float(sol.control_surface.theta[-1])
    assert sol.theta_E == pytest.approx(ce_exit, abs=1e-12)
    # ... and NOT the chart-N -> exit chord (~18.6 deg at eps=10/L80),
    # which is what the export wall degenerates to without MOC.
    chord = sol.construction_diagnostics["design_angles"][
        "theta_E_wall_export_deg"]
    assert abs(math.degrees(sol.theta_E) - chord) > 3.0

    diag = sol.construction_diagnostics["design_angles"]
    assert diag["theta_N_source"] == "kernel_theta_B:fixed_end_secant"
    assert diag["theta_E_source"] == "ce_exit_flow_angle"
    # Unperturbed chart diagnostics carry the v2 knot at (10, 80):
    # top_chart.THETA_N_DEG[3][2] / THETA_E_DEG[3][2] = 25.74 / 10.49.
    assert (theta_n_chart, theta_e_chart) == pytest.approx(
        (25.74, 10.49), abs=1e-9)
    assert diag["theta_N_chart_deg"] == pytest.approx(25.74, abs=1e-9)
    assert diag["theta_E_chart_deg"] == pytest.approx(10.49, abs=1e-9)
    assert "NASA SP-125 Figure 4-14" in diag["chart_provenance"]
    assert "sp125-fig4-14:v2" in diag["chart_provenance"]


def test_legacy_formulation_keeps_chart_reporting():
    """The legacy formulation's reported angles are unchanged: chart
    lookup for theta_N, export-wall slope for theta_E."""
    sol = solve_rao_bvp(_reporting_only_config(formulation="legacy"))
    theta_n_chart, _ = lookup_angles(10.0, 80.0)

    assert math.degrees(sol.theta_N) == pytest.approx(
        theta_n_chart, abs=1e-9)
    diag = sol.construction_diagnostics["design_angles"]
    assert diag["theta_N_source"] == "chart_lookup"
    assert diag["theta_E_source"] == "wall_export_slope"
    assert math.degrees(sol.theta_E) == pytest.approx(
        diag["theta_E_wall_export_deg"], abs=1e-9)


def test_frozen_theta_b_reports_frozen_provenance():
    """theta_b_freeze_deg bypasses the secant; the reported theta_N is
    exactly the commanded angle with 'frozen_override' provenance."""
    sol = solve_rao_bvp(_reporting_only_config(theta_b_freeze_deg=27.0))
    assert math.degrees(sol.theta_N) == pytest.approx(27.0, abs=1e-9)
    diag = sol.construction_diagnostics["design_angles"]
    assert diag["theta_N_source"] == "kernel_theta_B:frozen_override"


# ---------------------------------------------------------------------
#  Chart benchmark helper is importable + grid is sane (fast).
# ---------------------------------------------------------------------


def test_chart_benchmark_grid_is_non_empty():
    """Sanity: the default sweep grid is non-empty and inside the chart."""
    assert len(DEFAULT_CHART_EPSILON_GRID) > 0
    assert len(DEFAULT_CHART_LENGTH_PCT_GRID) > 0
    # All grid points must look up in the chart.
    for eps in DEFAULT_CHART_EPSILON_GRID:
        for lpct in DEFAULT_CHART_LENGTH_PCT_GRID:
            chart_n, chart_e = lookup_angles(eps, lpct)
            assert math.isfinite(chart_n)
            assert math.isfinite(chart_e)


def test_chart_benchmark_runs_single_point_via_helper():
    """Smoke test: rao_variational_chart_benchmark over a one-point grid."""
    result = rao_variational_chart_benchmark(
        epsilon_grid=(10.0,),
        length_pct_grid=(80.0,),
        n_control=8, n_kernel=8,
        max_nfev=200,
    )
    assert result.n_total == 1
    assert result.n_completed == 1
    row = result.rows[0]
    assert row.epsilon == 10.0
    assert row.length_pct == 80.0
    assert row.solver_theta_n_deg is not None
    assert row.solver_theta_e_deg is not None
    assert row.err_theta_n_deg is not None
    assert row.err_theta_e_deg is not None
    assert math.isfinite(result.rms_theta_n_deg)
    assert math.isfinite(result.rms_theta_e_deg)


def test_chart_benchmark_passes_method_returns_bool():
    """ChartBenchmarkResult.passes() returns False until aggregates exist."""
    from lrekit.verification.benchmarks import ChartBenchmarkResult

    empty = ChartBenchmarkResult()
    assert empty.passes() is False


# ---------------------------------------------------------------------
#  Full sweep (slow).
# ---------------------------------------------------------------------


@pytest.mark.slow
def test_rao_chart_benchmark_full_grid():
    """Full chart sweep against the SP-125 Fig. 4-14 v2 table
    (DEFAULT_CHART_EPSILON_GRID = the 12 eps knots >= 6, times lengths
    70/80/90 %: 36 cases, all inside the chart domain).

    Post-J5 the err columns are exact-variational vs parabola-fit
    deltas (see the module docstring), so this test asserts sweep
    COMPLETION and physical-band sanity and *records* the deltas.  The
    old 3/6-deg chart-agreement gate was half-vacuous (theta_N err was
    circularly 0; theta_E err measured a geometry chord) and is
    retired.  TODO(J5 record): once the de-circularized host record
    run of tests/experiments/nozzle/j5_chart_sweep.py lands in builds/, pin per-corner
    delta baselines here as a regression band (the finding becomes the
    reference)."""
    result = _full_chart_sweep()

    print()  # newline before pytest's captured output
    print(format_chart_benchmark_report(result))

    if result.n_completed == 0:
        pytest.fail("Chart sweep produced no successful runs")

    # Every grid case must complete (36 cases on the v2 grid; the
    # earlier J5 record's 33/33 predates the v2 chart).
    assert result.n_failed == 0, (
        f"{result.n_failed} grid cases raised: "
        + "; ".join(
            f"(eps={r.epsilon}, L={r.length_pct}): {r.exception}"
            for r in result.rows if r.exception is not None
        )
    )

    # Physical-band sanity on the *solved* angles (catch degenerate
    # kernels / basin escapes, not parabola-fit disagreement).  The
    # kernel secant bracket is [5, 44] deg; classic Rao TOP wall
    # corners sit ~18-35 deg and exit angles ~5-20 deg.
    for r in result.rows:
        assert r.solver_theta_n_deg is not None
        assert 10.0 < r.solver_theta_n_deg < 40.0, (
            f"(eps={r.epsilon}, L={r.length_pct}): solved theta_N "
            f"{r.solver_theta_n_deg:.2f} deg outside the physical band"
        )
        assert r.solver_theta_e_deg is not None
        assert 2.0 < r.solver_theta_e_deg < 25.0, (
            f"(eps={r.epsilon}, L={r.length_pct}): solved theta_E "
            f"{r.solver_theta_e_deg:.2f} deg outside the physical band"
        )

    # De-circularization must be non-vacuous: the secant-solved
    # provenance has to dominate the grid.  (Rows reporting
    # 'seed_guess' fell back to the chart-flavoured guess kernel —
    # surface them in the record rather than hiding them.)
    sources = [r.theta_n_source for r in result.rows]
    n_secant = sum(
        1 for s in sources if s == "kernel_theta_B:fixed_end_secant"
    )
    assert n_secant >= 0.8 * len(sources), (
        f"only {n_secant}/{len(sources)} rows report secant-solved "
        f"theta_N; sources: {sorted(set(sources))}"
    )

    # Deltas are finite and recorded (the printed report + the J5
    # script's JSON are the record artifacts).
    assert math.isfinite(result.rms_theta_n_deg)
    assert math.isfinite(result.rms_theta_e_deg)


@pytest.mark.slow
def test_parabola_fit_plan_target_is_inapplicable_to_exact_solution():
    """Do not certify the exact solution with the old parabola-fit target.

    D-02 note: the ``max > 3 deg`` premise below was measured against
    the superseded v1 table (30 / 15.5 deg at eps=10/L80).  The v2 knots
    sit within ~1 deg of the exact root there, and CI run 48998446876
    (main 391385c) measured RMS (1.16, 0.60) / max (1.55, 1.11) deg on
    the 16 of 36 rows that completed (``passes()`` aggregates completed
    rows only).  The remaining 20 rows stop with IncompleteKernelError at
    the set_theta_b 37-deg bisection probe, a solver robustness issue
    separate from D-02.  A v2 re-baseline of this gate needs a complete
    grid; until then the assertions are left as written (no new value
    can be justified from a partial sweep)."""
    result = _full_chart_sweep()
    assert not result.passes(rms_tol_deg=1.5, max_tol_deg=3.0), (
        "the exact-variational sweep unexpectedly became indistinguishable "
        "from the Rao-1960 parabola fit; investigate model/reporting "
        "semantics before changing applicability: "
        f"RMS=({result.rms_theta_n_deg:.2f}, {result.rms_theta_e_deg:.2f}) deg, "
        f"max=({result.max_theta_n_deg:.2f}, {result.max_theta_e_deg:.2f}) deg"
    )
    assert max(result.max_theta_n_deg, result.max_theta_e_deg) > 3.0


# ---------------------------------------------------------------------
#  BENCHMARK_VALIDATED reliability promotion scaffolding (Phase 7).
# ---------------------------------------------------------------------


def test_is_within_benchmarked_chart_grid_accepts_reference_case():
    """The (eps=10, length_pct=80) reference case is inside the
    benchmarked sub-grid."""
    from lrekit.components.nozzle.solvers.variational import is_within_benchmarked_chart_grid

    assert is_within_benchmarked_chart_grid(10.0, 80.0)


def test_is_within_benchmarked_chart_grid_rejects_outside_corners():
    """Outside the benchmarked sub-grid the helper returns False."""
    from lrekit.components.nozzle.solvers.variational import is_within_benchmarked_chart_grid

    # eps too low
    assert not is_within_benchmarked_chart_grid(4.0, 80.0)
    # length_pct too short (Phase 5 valid-region territory)
    assert not is_within_benchmarked_chart_grid(10.0, 60.0)
    # length_pct = 100: a chart knot, but outside the benchmarked 70-90 %
    # sub-grid (15-deg-cone limit)
    assert not is_within_benchmarked_chart_grid(10.0, 100.0)
    # eps off the chart upper edge
    assert not is_within_benchmarked_chart_grid(75.0, 80.0)


def test_benchmark_validation_diagnostic_block_is_populated():
    """``construction_diagnostics['benchmark_validation']`` carries the
    four scalar flags the gate uses, on every solve."""
    cfg = RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0,
        length_pct=80.0,
        n_control=8, n_kernel=8,
        max_nfev=80, residual_tol=5e-3,
        evaluate_moc=False,
        angle_boundary_mode="free",
    )
    sol = solve_rao_bvp(cfg)
    diag = sol.construction_diagnostics.get("benchmark_validation")
    assert diag is not None
    for key in ("at_release", "input_within_grid",
                "residuals_within_tol", "eligible"):
        assert key in diag


def test_benchmark_validation_does_not_promote_until_release_flag_set():
    """With ``BENCHMARK_VALIDATED_AT_RELEASE = False`` (current state),
    even a tight residual + in-grid input cannot reach
    BENCHMARK_VALIDATED."""
    import lrekit.components.nozzle.solvers.variational as rv
    from lrekit.components.nozzle.solvers.variational import ContourReliability

    assert rv.BENCHMARK_VALIDATED_AT_RELEASE is False, (
        "the release flag must remain false until exact-variational acceptance "
        "criteria replace the inapplicable parabola-fit agreement target."
    )

    cfg = RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0,
        length_pct=80.0,
        n_control=8, n_kernel=8,
        max_nfev=80, residual_tol=5e-3,
        evaluate_moc=False,
        angle_boundary_mode="free",
    )
    sol = solve_rao_bvp(cfg)
    assert sol.reliability != ContourReliability.BENCHMARK_VALIDATED


def test_benchmark_validation_promotion_simulation():
    """Simulate the future BENCHMARK_VALIDATED gate firing.

    Temporarily flip ``BENCHMARK_VALIDATED_AT_RELEASE`` and confirm that
    an in-grid solve whose per-run residuals would meet the tight tol
    is reported as eligible in the diagnostic block.  We do not assert
    on the reliability tier itself (the BVP at default PHYSICS_WEIGHT
    cannot yet reach 1e-4 residuals on the chart sub-grid); we only
    verify the wiring.
    """
    import lrekit.components.nozzle.solvers.variational as rv
    from lrekit.components.nozzle.solvers.variational import ContourReliability

    original = rv.BENCHMARK_VALIDATED_AT_RELEASE
    try:
        rv.BENCHMARK_VALIDATED_AT_RELEASE = True
        cfg = RaoSolverConfig(
            Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0,
            length_pct=80.0,
            n_control=8, n_kernel=8,
            max_nfev=80, residual_tol=5e-3,
            evaluate_moc=False,
            angle_boundary_mode="free",
        )
        sol = solve_rao_bvp(cfg)
    finally:
        rv.BENCHMARK_VALIDATED_AT_RELEASE = original

    diag = sol.construction_diagnostics["benchmark_validation"]
    assert diag["at_release"] is True
    assert diag["input_within_grid"] is True
    # ``residuals_within_tol`` is unlikely to be True at this loose
    # configuration; the gate eligibility flag should reflect that.
    if not diag["residuals_within_tol"]:
        assert diag["eligible"] is False
        assert sol.reliability != ContourReliability.BENCHMARK_VALIDATED
    else:
        # On the rare case where the BVP did hit 1e-4 residuals,
        # promotion is allowed -- verify the gate fired.
        assert diag["eligible"] is True
