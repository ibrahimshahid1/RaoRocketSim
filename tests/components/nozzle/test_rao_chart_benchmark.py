"""
Phase 7 — Rao TOP chart benchmark sweep.

Run :func:`lrekit.components.nozzle.solvers.variational.solve_rao_bvp` with
``angle_boundary_mode='free'`` across the published (eps, length_pct)
chart grid (NASA SP-8120 / Rao TOP) and compare the BVP's *reported*
theta_N / theta_E against the chart tables in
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
* The chart is the SP-125 Fig. 4-14 reviewer digitization
  (19710019929.pdf PDF p100; ``top_chart.EVIDENCE``) of Rao's
  *parabolic approximation*, whose optimum contours were computed for
  gamma = 1.23 (Rao 1961, RaoRecentDevinRockNozConfig.pdf PDF p3).  The
  exact variational solution is not expected to match it to plan-target
  precision: at eps=10/L80, gamma 1.4 the fixed-end root sits at
  theta_B = 24.70 deg / theta_E = 11.17 deg vs chart 25.74 / 10.49 deg.
  Deltas are the benchmark's documented FINDING; the right ground-truth
  question is "what does the exact variational solution say across the
  grid".

Gates, accordingly:

* the live full-grid test asserts sweep completion + physical-band
  sanity and RECORDS the deltas (numeric delta baselines get pinned
  from the de-circularized host record run of
  ``tests/experiments/nozzle/j5_chart_sweep.py``);
* the per-corner solver-minus-chart deltas are pinned as a regression
  band (IBR-53 R2-P2, see ``CHART_DELTA_BASELINE_G123``).  The former
  negative-applicability test (exact solution > 3 deg from the chart)
  encoded the pre-SP-125 chart; against the SP-125 Fig. 4-14 chart at the
  chart's gamma 1.23 the exact solution lies within 1.1 deg of the chart
  at every corner.  Whether that agreement certifies anything
  (``BENCHMARK_VALIDATED_AT_RELEASE``) remains an owner decision.

Gas model of the full-grid gates (IBR-53 R2-P1, owner decision pending
sign-off).  Rao 1961 (RaoRecentDevinRockNozConfig.pdf PDF p3, journal
p1490) says both "Several optimum thrust nozzles were computed for gamma =
1.23" and "Examination of contour calculations at different values of
gamma, given in (19), has shown that when the exit area ratio and length are
both prescribed, the differences in nozzle contours are negligible."  The
full grid is swept at the chart's gamma 1.23, where every cell has a
fixed-end root.  This discrete model is NOT gamma-insensitive near its
valid-region minimum length: at gamma 1.4 the short corners (L70 eps 15-50,
L80 eps 35-50) are infeasible in this discrete Rao model.  The fixed-end
length residual stays positive over the whole valid theta_B branch, and the
branch ends at Rao's physical boundary (b - c <= 0 at D; Rao 1999,
rao1999.pdf PDF p5: the boundary "indicates the minimum length limit of
optimum nozzles designed in the valid region").  The companion gamma-1.4
test asserts that typed RaoMinimumLengthError with positive evidence of the
physical branch end.  At pristine 391385c the same gamma-1.4 grid gave 20/36
IncompleteKernelError; this branch gives 23 roots and these 13 typed cells
(builds/ibr53/b4/grid_g1.4.json).

The minimum length at that boundary (rao_ift.solve_minimum_length,
builds/ibr53/b4/lmin*_e*.json) is resolved, not a mesh artefact: 15/L70
needs 70.970 % (kernel dtheta 0.5/0.25/0.125 deg: 70.9698/70.9693/70.9691;
n_kernel 20: 70.959; start line sauer_modified 70.967,
nasa_visible_kliegel_levine 70.945) and 35/L80 needs 81.802 % (dtheta
0.5/0.25/0.125 deg: 81.8016/81.8021/81.8024; n_kernel 20: 81.794; start
line sauer_modified 81.761, nasa_visible_kliegel_levine 81.761).  Every
variant stays above the requested length, by >= 0.94 pp.  It is not
Rao's free-exit optimum: the exit flow angle exceeds the pa = 0
transversality angle (NASA eq. 14, ``nasa._rao_theta_calc``) by +2.0 deg
(15/L70) and +0.74 to +0.76 deg (35/L80) in every variant.  Rice 2003 (20030067852.pdf PDF p12: "No
solution exists if the chosen length is less than the Rao nozzle length")
is therefore a qualitative precedent only; the limit here is the
valid-region boundary of this discrete model.  The marginal cells eps 14/L70
and 30/L80 (|min residual| < 1 % and DE-resolution sensitive:
builds/ibr53/r3/resstudy.log) are left out of the typed test.

MOC status of these walls: the chart benchmark runs ``evaluate_moc=False``,
so the 36 cells are BVP-solved, MOC compatibility unverified.  (The
``rao_region`` label "valid_shock_free_region" is Rao's valid-region test,
not an MOC shock check.)  A production-settings sample (n_control/n_kernel
12, bde wall, exact-D, gamma 1.24, L80; builds/ibr53/b4/moc*_e*.json) gave:
BDE topology audit with 0 crossings, positive cell orientation and wall
tangency at eps 3/4.524/6/10/30, but the C+ compatibility residual (max
0.0018/0.0041/0.0063/0.0111/0.0235 deg, limit 0.002 deg) passes only at
eps 3, and axial mass conservation also fails at eps 10 and 30.  The forward
bounded net on the solved wall, with its fold audit restricted to the
nozzle (x <= x_E), reaches the exit without a fold at eps 3/4.524/6/10, and
folds just inside the exit at eps 30 (x/x_E 0.91-0.94).  The TOP Bezier
wall of the same cells folds well inside the nozzle (x/x_E 0.66/0.46/0.25 at
eps 6/10/30), which matches the owner's CFD (TOP forms a compression shock,
the Rao bell does not).

Marked ``@pytest.mark.slow`` -- the full sub-grid runs ~10 min.  CI
runs this nightly / on release candidates.
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace

import pytest

from lrekit.verification.benchmarks import (
    ChartBenchmarkResult,
    ChartBenchmarkRow,
    DEFAULT_CHART_EPSILON_GRID,
    DEFAULT_CHART_LENGTH_PCT_GRID,
    format_chart_benchmark_report,
    rao_variational_chart_benchmark,
)
from lrekit.components.nozzle.geometry import lookup_angles
from lrekit.components.nozzle.solvers.variational import RaoSolverConfig, solve_rao_bvp


# Chart gas model (Rao 1961, RaoRecentDevinRockNozConfig.pdf PDF p3).
CHART_GAMMA = 1.23


@lru_cache(maxsize=1)
def _full_chart_sweep() -> ChartBenchmarkResult:
    """Share the expensive deterministic sweep across the two slow gates."""
    return rao_variational_chart_benchmark(gamma=CHART_GAMMA)


# ---------------------------------------------------------------------
#  Spot-check (fast): a single chart corner under the documented gate.
# ---------------------------------------------------------------------


def test_chart_corner_e10_l80_within_tolerance():
    """Single representative case (eps=10, length_pct=80, gamma 1.4): the
    SP-125 Fig. 4-14 chart says theta_N = 25.74 deg / theta_E = 10.49 deg;
    the fixed-end root sits at theta_B = 24.71 / theta_E = 10.82 deg (IBR-53
    round-3 grid, builds/ibr53/r3/grid_g1.4.json).  The 8-deg band only
    catches basin escapes (the pre-SP-125 chart said 30 / 15.5 deg)."""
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


# Pinned solver-minus-chart deltas at the reporting-only reference
# (eps 10 / L80, gamma 1.4, n_control = n_kernel = 8, max_nfev = 0) against
# the SP-125 Fig. 4-14 TOP chart (25.74 / 10.49 deg).  Measured in IBR-53
# round 3 (builds/ibr53/r3/report_probe.log): theta_N 24.7046 deg (two-level
# fixed-end shooting, n_de 48 scan / 192 polish), theta_E 11.1718 deg.  The
# former assertions encoded the pre-SP-125 chart (30 / 15.5 deg) and a
# |delta| > 1.5 deg distance that the SP-125 chart no longer has (IBR-53
# R2-P2).  Band: 0.1 deg, a regression band on the solver output (the seed
# theta_B is resolution-converged to ~1e-3 deg, builds/ibr53/r3/resstudy.log).
REPORTING_REFERENCE_DELTA_DEG = {"theta_N": 24.7046 - 25.74, "theta_E": 11.1718 - 10.49}
REPORTING_REFERENCE_BAND_DEG = 0.1


def test_reported_angles_are_solver_outputs_not_chart():
    """Characteristic formulation: theta_N is the kernel theta_B (the
    fixed-end shooting root) and theta_E is the CE exit flow angle (NOT the
    export-wall chord, ~18.7 deg here).  Both are pinned as deltas from the
    chart so a regression in either the solver or the chart shows up."""
    sol = solve_rao_bvp(_reporting_only_config())
    theta_n_chart, theta_e_chart = lookup_angles(10.0, 80.0)

    assert sol.topology is not None
    # Exactly the kernel/topology angle, by identity not coincidence.
    assert sol.theta_N == pytest.approx(sol.topology.theta_B, abs=1e-12)
    # theta_E is the CE exit flow angle, exactly.
    ce_exit = float(sol.control_surface.theta[-1])
    assert sol.theta_E == pytest.approx(ce_exit, abs=1e-12)

    diag = sol.construction_diagnostics["design_angles"]
    assert diag["theta_N_source"] == "kernel_theta_B:fixed_end_secant"
    assert diag["theta_E_source"] == "ce_exit_flow_angle"
    # The reported chart columns are the chart lookup, by identity.
    assert diag["theta_N_chart_deg"] == pytest.approx(theta_n_chart, abs=1e-9)
    assert diag["theta_E_chart_deg"] == pytest.approx(theta_e_chart, abs=1e-9)

    # Pinned solver-minus-chart deltas (R2-P2).
    assert math.degrees(sol.theta_N) - theta_n_chart == pytest.approx(
        REPORTING_REFERENCE_DELTA_DEG["theta_N"], abs=REPORTING_REFERENCE_BAND_DEG)
    assert math.degrees(sol.theta_E) - theta_e_chart == pytest.approx(
        REPORTING_REFERENCE_DELTA_DEG["theta_E"], abs=REPORTING_REFERENCE_BAND_DEG)

    # ... and theta_E is NOT the chart-N -> exit chord, which is what the
    # export wall degenerates to without MOC.
    chord = diag["theta_E_wall_export_deg"]
    assert abs(math.degrees(sol.theta_E) - chord) > 3.0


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
    empty = ChartBenchmarkResult()
    assert empty.passes() is False


@pytest.mark.parametrize("bvp_passes, shooting_passes", [
    (True, True), (True, False), (False, True), (None, None),
])
def test_chart_benchmark_preserves_solver_gates(monkeypatch, bvp_passes, shooting_passes):
    import lrekit.components.nozzle.solvers.variational as rv

    diagnostics = {
        "design_angles": {"theta_N_source": "kernel_theta_B:fixed_end_secant"},
        "rao_region": "valid_shock_free_region",
        "rao_region_basis": "rao1999_radial_increment_test_not_an_moc_shock_check",
    }
    if bvp_passes is not None:
        diagnostics["gate_report"] = {"promotion": {"bvp_passes": bvp_passes}}
    if shooting_passes is not None:
        diagnostics["theta_b_shooting"] = {
            "applicable": True,
            "passes": shooting_passes,
            "seed_termination_reason": (
                "tolerance_met" if shooting_passes else "iteration_budget_exhausted"
            ),
        }

    def fake_solve(config):
        assert config.gamma == CHART_GAMMA and config.evaluate_moc is False
        return SimpleNamespace(
            theta_N=math.radians(25), theta_E=math.radians(10),
            construction_diagnostics=diagnostics,
            residuals=SimpleNamespace(max_scaled=0., mass_residual_rel=0., length_residual_rel=0.),
            reliability=SimpleNamespace(value="geometric_approximation"),
            control_surface=SimpleNamespace(kernel_d_fraction=0.5),
        )

    monkeypatch.setattr(rv, "solve_rao_bvp", fake_solve)
    result = rao_variational_chart_benchmark(
        gamma=CHART_GAMMA, epsilon_grid=(10.0,), length_pct_grid=(80.0,),
    )
    assert (result.n_completed, result.n_failed) == (1, 0)
    record = result.to_dict()["rows"][0]
    assert record["theta_n_source"] == diagnostics["design_angles"]["theta_N_source"]
    assert record["bvp_passes"] is bvp_passes
    assert record["theta_b_shooting"] == diagnostics.get("theta_b_shooting")
    assert record["rao_region_basis"] == diagnostics["rao_region_basis"]

    report = format_chart_benchmark_report(result)
    assert f"= {CHART_GAMMA}" in report
    assert "MOC evaluation disabled" in report
    status = {True: "pass", False: "fail", None: "-"}
    assert report.splitlines()[-1].split()[-3:] == [
        status[bvp_passes], status[shooting_passes], "valid_shock_free_region",
    ]


# ---------------------------------------------------------------------
#  Full sweep (slow).
# ---------------------------------------------------------------------


@pytest.mark.slow
def test_rao_chart_benchmark_full_grid():
    """Verify all 36 chart cases meet the BVP and shooting gates."""
    result = _full_chart_sweep()

    print()  # newline before pytest's captured output
    print(format_chart_benchmark_report(result))

    _assert_converged_chart_grid(result)


def _assert_converged_chart_grid(result: ChartBenchmarkResult) -> None:
    """Require one successful BVP and fixed-end seed per published benchmark case."""
    assert result.n_failed == 0, (
        f"{result.n_failed} grid cases raised: "
        + "; ".join(
            f"(eps={r.epsilon}, L={r.length_pct}): {r.exception}"
            for r in result.rows if r.exception is not None
        )
    )
    expected = Counter(CHART_DELTA_BASELINE_G123.keys())
    observed = Counter((r.epsilon, r.length_pct) for r in result.rows)
    assert observed == expected, (
        f"Chart sweep coverage differs: missing {dict(expected - observed)}, "
        f"unexpected or repeated {dict(observed - expected)}"
    )
    assert result.n_completed == result.n_total == len(result.rows) == 36

    failed_bvp = [(r.epsilon, r.length_pct, r.bvp_passes)
                  for r in result.rows if r.bvp_passes is not True]
    assert not failed_bvp, f"Rows without a passing BVP gate: {failed_bvp}"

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

    # De-circularization must be non-vacuous: EVERY row's theta_N must come
    # from the fixed-end secant (bracketed shooting) root.  IBR-53 R3-P1: the
    # former ">= 80 %" quorum let a silent guess-angle fallback (30 deg,
    # 'seed_guess') pass inside the 10-40 deg band; since the typed seed path
    # (rounds 1-3) all 36 cells close on the secant root at gamma 1.23
    # (builds/ibr53/a3/grid_g1.23.json), so this is a strictly stronger gate.
    bad_sources = [
        (r.epsilon, r.length_pct, r.theta_n_source)
        for r in result.rows
        if r.theta_n_source != "kernel_theta_B:fixed_end_secant"
    ]
    assert not bad_sources, (
        f"{len(bad_sources)}/{len(result.rows)} rows did not report the "
        f"secant-solved theta_N: {bad_sources}"
    )

    # Round-4 review: the provenance says which solver chose theta_B, not
    # that it converged.  Every row's seed must also meet its own parameter
    # criterion (|x_E - L|/L <= kernel_seed_abs_tol), carry no
    # length-residual jump, and pass the F5 shooting gate.
    unconverged = []
    for r in result.rows:
        rec = r.theta_b_shooting
        if (rec is None or rec.get("seed_parameter_criterion_met") is not True
                or rec.get("meets_seed_tolerance") is not True
                or rec.get("seed_length_residual_discontinuity") is not False
                or rec.get("passes") is not True):
            unconverged.append((r.epsilon, r.length_pct, None if rec is None else {
                k: rec.get(k) for k in ("seed_parameter_criterion_met",
                                        "seed_termination_reason",
                                        "fixed_end_length_residual_rel",
                                        "seed_length_residual_discontinuity",
                                        "passes")}))
    assert not unconverged, (
        f"{len(unconverged)}/{len(result.rows)} rows lack a converged "
        f"fixed-end seed: {unconverged}"
    )

    # Deltas are finite and recorded (the printed report + the J5
    # script's JSON are the record artifacts).
    assert math.isfinite(result.rms_theta_n_deg)
    assert math.isfinite(result.rms_theta_e_deg)


# Pinned per-corner (solver - chart) deltas [deg] at gamma 1.23, as
# (theta_N, theta_E), against the SP-125 Fig. 4-14 TOP chart.  Source: IBR-53
# round-3 grid (builds/ibr53/r3/grid_g1.23.json; benchmark configuration,
# two-level fixed-end seed n_de 48/192).  Round 2 gave the same angles to
# <= 0.0023 deg (builds/ibr53/r2/grid_g123.json).  Band: 0.1 deg, a
# regression band on solver outputs, not an accuracy claim against the
# chart.
CHART_DELTA_BASELINE_G123 = {
    (6.0, 70.0): (-0.338, -1.063),
    (6.0, 80.0): (-0.765, -0.944),
    (6.0, 90.0): (-0.868, -0.673),
    (8.0, 70.0): (-0.530, -0.865),
    (8.0, 80.0): (-0.719, -0.748),
    (8.0, 90.0): (-0.802, -0.699),
    (10.0, 70.0): (-0.615, -0.623),
    (10.0, 80.0): (-0.741, -0.496),
    (10.0, 90.0): (-0.797, -0.533),
    (14.0, 70.0): (-0.856, -0.347),
    (14.0, 80.0): (-1.006, -0.511),
    (14.0, 90.0): (-0.946, -0.234),
    (15.0, 70.0): (-0.920, -0.322),
    (15.0, 80.0): (-1.025, -0.241),
    (15.0, 90.0): (-0.993, -0.180),
    (20.0, 70.0): (-0.865, -0.261),
    (20.0, 80.0): (-1.003, -0.178),
    (20.0, 90.0): (-0.988, +0.080),
    (25.0, 70.0): (-0.882, -0.209),
    (25.0, 80.0): (-1.044, -0.112),
    (25.0, 90.0): (-1.008, -0.002),
    (30.0, 70.0): (-0.750, -0.188),
    (30.0, 80.0): (-0.945, -0.063),
    (30.0, 90.0): (-0.913, -0.055),
    (35.0, 70.0): (-0.702, -0.160),
    (35.0, 80.0): (-0.914, -0.087),
    (35.0, 90.0): (-0.920, -0.140),
    (40.0, 70.0): (-0.595, -0.247),
    (40.0, 80.0): (-0.831, -0.090),
    (40.0, 90.0): (-0.956, -0.202),
    (45.0, 70.0): (-0.509, -0.422),
    (45.0, 80.0): (-0.754, -0.173),
    (45.0, 90.0): (-0.829, -0.248),
    (50.0, 70.0): (-0.311, -0.461),
    (50.0, 80.0): (-0.639, -0.212),
    (50.0, 90.0): (-0.906, -0.283),
}
CHART_DELTA_BAND_DEG = 0.1


@pytest.mark.parametrize("defect, message", [
    ("omitted", "Chart sweep coverage differs"),
    ("repeated", "Chart sweep coverage differs"),
    ("bvp_failed", "Rows without a passing BVP gate"),
    ("shooting_failed", "rows lack a converged fixed-end seed"),
])
def test_chart_grid_rejects_incomplete_or_unconverged_sweep(defect, message):
    rows = [
        ChartBenchmarkRow(
            epsilon, length_pct, 25.0, 10.0,
            solver_theta_n_deg=25.0,
            solver_theta_e_deg=10.0,
            theta_n_source="kernel_theta_B:fixed_end_secant",
            bvp_passes=True,
            theta_b_shooting={
                "seed_parameter_criterion_met": True,
                "meets_seed_tolerance": True,
                "seed_length_residual_discontinuity": False,
                "passes": True,
            },
        )
        for epsilon, length_pct in CHART_DELTA_BASELINE_G123
    ]
    result = ChartBenchmarkResult(
        rows=rows, n_total=len(rows), n_completed=len(rows),
        rms_theta_n_deg=0.0, rms_theta_e_deg=0.0,
    )
    _assert_converged_chart_grid(result)

    if defect == "omitted":
        rows.pop()
        result.n_total = result.n_completed = len(rows)
    elif defect == "repeated":
        rows[-1] = rows[0]
    elif defect == "bvp_failed":
        rows[-1].bvp_passes = False
    else:
        rows[-1].theta_b_shooting["seed_parameter_criterion_met"] = False

    with pytest.raises(AssertionError, match=message):
        _assert_converged_chart_grid(result)


@pytest.mark.slow
def test_chart_deltas_match_pinned_baselines():
    """Per-corner regression band on the exact solution's deltas from the
    chart (replaces the old-chart negative-applicability test, IBR-53
    R2-P2; module docstring)."""
    result = _full_chart_sweep()
    seen = set()
    for r in result.rows:
        key = (float(r.epsilon), float(r.length_pct))
        seen.add(key)
        base_n, base_e = CHART_DELTA_BASELINE_G123[key]
        assert r.solver_theta_n_deg is not None and r.solver_theta_e_deg is not None, key
        d_n = r.solver_theta_n_deg - r.chart_theta_n_deg
        d_e = r.solver_theta_e_deg - r.chart_theta_e_deg
        assert abs(d_n - base_n) <= CHART_DELTA_BAND_DEG, (key, d_n, base_n)
        assert abs(d_e - base_e) <= CHART_DELTA_BAND_DEG, (key, d_e, base_e)
    assert seen == set(CHART_DELTA_BASELINE_G123)


# gamma 1.4: cells below the valid-region minimum length.  Minimum valid
# length residual at the polish resolution n_de 192 (IBR-53 round-3 grid,
# builds/ibr53/r3/grid_g1.4.log): +0.0159 (15/L70) to +0.2485 (50/L70) at L70,
# +0.0242 (35/L80) to +0.0925 (50/L80) at L80; the smallest moves by < 0.001
# from n_de 192 to 384 (15/L70 +0.0159 -> +0.0151, 35/L80 +0.0242 -> +0.0235,
# builds/ibr53/r3/resstudy.log).  14/L70 (+0.0046 -> +0.0037) and 30/L80
# (infeasible at n_de 48/96, feasible from 192) are marginal and deliberately
# absent.
GAMMA14_BELOW_MINIMUM_LENGTH = (
    tuple((eps, 70.0) for eps in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0))
    + tuple((eps, 80.0) for eps in (35.0, 40.0, 45.0, 50.0))
)


@pytest.mark.slow
@pytest.mark.parametrize("eps,lpct", GAMMA14_BELOW_MINIMUM_LENGTH)
def test_gamma14_short_corners_are_typed_minimum_length_infeasibility(eps, lpct):
    """At gamma 1.4 these chart cells are shorter than the valid-region
    minimum length (module docstring): the BVP seed must refuse them with
    RaoMinimumLengthError and a positive minimum residual, never with an
    untyped kernel error and never with a root."""
    from lrekit.components.nozzle.solvers.variational import (
        RaoMinimumLengthError,
        _initial_ce_from_kernel,
    )

    cfg = RaoSolverConfig(
        Rt=0.020, epsilon=eps, gamma=1.4, pa_over_p0=0.0, length_pct=lpct,
        n_control=10, n_kernel=10, max_nfev=300, residual_tol=5e-3,
        evaluate_moc=False, starting_line_method="kliegel_levine",
        angle_boundary_mode="free",
    )
    with pytest.raises(RaoMinimumLengthError) as caught:
        _initial_ce_from_kernel(cfg)
    ev = caught.value.evidence
    assert ev["min_valid_length_residual"] > 0.0
    assert ev["termination_reason"] == "no_valid_sign_change"
    # Round-4 review: the typed verdict needs positive evidence that the
    # valid branch ends at Rao's physical boundary (dR <= 0 at D), not at a
    # numerically failed probe (that is FixedEndBranchEndUnresolved).
    assert ev["verdict"] == "valid_region_boundary"
    assert ev["valid_region_boundary"]["branch_end_physical"] is True
    assert ev["valid_region_boundary"]["boundary_limited"] is True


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
    # length_pct too long (chart extrapolation)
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
