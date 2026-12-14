"""IBR-53 F5: honest acceptance of the solved theta_B.

The LM closes the length and mass residuals at almost any frozen theta_B by
bending the control surface, so its residual cannot certify theta_N.  The
fixed-end shooting equation (Rice 2003, 20030067852.pdf PDF p10: one
(theta_B, D) pair satisfies all constraints) is the only thing that pins
theta_B, so ``solve_rao_bvp`` now reports the fixed-end length residual of
the seed topology on the kernel it used and refuses residual-solved
promotion when it is not closed.  It also reports the algebraic-
stationarity and C+ maxima without the ``physics_weight`` factor.
"""

from __future__ import annotations

import pytest

from lrekit.components.nozzle.solvers.variational import (
    PHYSICS_WEIGHT,
    ContourReliability,
    RaoSolverConfig,
    solve_rao_bvp,
)


def _bench_config(**over) -> RaoSolverConfig:
    # The rao_variational_chart_benchmark defaults (eps 10, L 80 %, gamma 1.4).
    base = dict(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0, length_pct=80.0,
        n_control=10, n_kernel=10, max_nfev=300, residual_tol=5e-3,
        evaluate_moc=False, starting_line_method="kliegel_levine",
        angle_boundary_mode="free", kernel_d_fraction_max=None,
    )
    base.update(over)
    return RaoSolverConfig(**base)


@pytest.fixture(scope="module")
def solved():
    return solve_rao_bvp(_bench_config())


@pytest.fixture(scope="module")
def frozen_off_root():
    # The fixed-end root is theta_B = 24.71 deg here; 29 deg is far off it.
    return solve_rao_bvp(_bench_config(theta_b_freeze_deg=29.0))


def test_solved_seed_passes_the_shooting_gate(solved):
    shoot = solved.construction_diagnostics["theta_b_shooting"]
    assert shoot["applicable"] is True
    assert shoot["theta_b_provenance"] == "fixed_end_secant"
    assert shoot["seed_parameter_criterion_met"] is True
    assert abs(shoot["fixed_end_length_residual_rel"]) <= 1e-5
    assert shoot["passes"] is True
    promotion = solved.construction_diagnostics["gate_report"]["promotion"]
    assert promotion["theta_b_shooting_passes"] is True
    assert not any("fixed-end shooting root" in w for w in solved.warnings)


def test_unweighted_physics_maxima_undo_the_physics_weight(solved):
    diag = solved.construction_diagnostics["unweighted_physics_residuals"]
    groups = {g["name"]: g["max"] for g in solved.residuals.group_summaries}
    pw = diag["physics_weight"]
    assert pw == pytest.approx(PHYSICS_WEIGHT)
    assert diag["algebraic_stationarity_max"] == pytest.approx(
        groups["algebraic_stationarity"] / pw)
    assert diag["moc_cplus_max"] == pytest.approx(groups["moc_cplus"] / pw)


def test_frozen_off_root_theta_b_fails_the_shooting_gate(frozen_off_root):
    sol = frozen_off_root
    shoot = sol.construction_diagnostics["theta_b_shooting"]
    assert shoot["theta_b_provenance"] == "frozen_override"
    assert shoot["applicable"] is True
    assert shoot["fixed_end_length_residual_rel"] is not None
    assert abs(shoot["fixed_end_length_residual_rel"]) > 5e-3
    assert shoot["passes"] is False
    assert sol.reliability not in (
        ContourReliability.RAO_VARIATIONAL_RESIDUAL_SOLVED,
        ContourReliability.BENCHMARK_VALIDATED,
    )
    promotion = sol.construction_diagnostics["gate_report"]["promotion"]
    assert promotion["theta_b_shooting_passes"] is False
    assert any("not the fixed-end shooting root" in w for w in sol.warnings)


# ---------------------------------------------------------------------
#  R2-P8: the gate refuses theta_B values that are not shooting roots
#  whatever residual they leave, and records both tolerances.
# ---------------------------------------------------------------------


def _reporting_config(**over) -> RaoSolverConfig:
    # max_nfev=0 evaluates the seed + gates only (no least squares).
    return _bench_config(max_nfev=0, n_control=8, n_kernel=8, **over)


def test_gate_records_both_tolerances():
    """Round-4 review: a fixed_end_secant seed is gated at its own seed
    tolerance (kernel_seed_abs_tol, 1e-6), not at the BVP residual_tol
    (5e-3, still recorded)."""
    sol = solve_rao_bvp(_reporting_config())
    shoot = sol.construction_diagnostics["theta_b_shooting"]
    assert shoot["limit"] == pytest.approx(1e-6)
    assert shoot["limit_source"] == "seed_tolerance"
    assert shoot["residual_tol"] == pytest.approx(5e-3)
    assert shoot["seed_tolerance"] == pytest.approx(1e-6)
    assert shoot["meets_seed_tolerance"] is True
    assert shoot["seed_parameter_criterion_met"] is True
    assert shoot["seed_fallback"] is None
    assert shoot["seed_length_residual_discontinuity"] is False
    assert shoot["passes"] is True


def test_guess_angle_fallback_never_passes_the_shooting_gate(monkeypatch):
    """Auto seed mode: a shooting failure falls back to the guess-angle
    kernel, but the fallback is recorded and never certified."""
    import lrekit.components.nozzle.solvers.nasa as nasa

    def no_bracket(*args, **kwargs):
        raise nasa.RaoKernelError("mock: no valid theta_B bracket")

    monkeypatch.setattr(nasa, "set_theta_b", no_bracket)
    sol = solve_rao_bvp(_reporting_config())
    shoot = sol.construction_diagnostics["theta_b_shooting"]
    assert shoot["theta_b_provenance"] == "seed_guess"
    assert shoot["seed_fallback"]["typed"] is True
    assert shoot["seed_fallback"]["exception_type"] == "RaoKernelError"
    assert shoot["passes"] is False
    assert any("fell back to the guess angle" in w for w in sol.warnings)


def test_bracket_collapsed_on_a_jump_never_passes_the_shooting_gate(monkeypatch):
    """A seed report flagged length_residual_discontinuity is a jump, not a
    root, even when the residual left behind is below residual_tol."""
    import lrekit.components.nozzle.solvers.nasa as nasa

    real = nasa.set_theta_b

    def flagged(*args, **kwargs):
        topo, kernel = real(*args, **kwargs)
        kernel.theta_b_seed_report = dict(
            kernel.theta_b_seed_report, length_residual_discontinuity=True)
        return topo, kernel

    monkeypatch.setattr(nasa, "set_theta_b", flagged)
    sol = solve_rao_bvp(_reporting_config())
    shoot = sol.construction_diagnostics["theta_b_shooting"]
    assert abs(shoot["fixed_end_length_residual_rel"]) <= 5e-3
    assert shoot["seed_length_residual_discontinuity"] is True
    assert shoot["passes"] is False


def test_unconverged_secant_seed_never_passes_the_shooting_gate(monkeypatch):
    """Round-4 review (eps 18 / L73.2 gamma 1.4): the seed polish ran out
    of budget with |x_E - L|/L = 3.3e-4 -- below residual_tol (5e-3) but
    330x the seed tolerance -- and was passed as a fixed_end_secant root.
    A seed whose own parameter criterion is unmet must fail the gate, with
    the reason in the warning, whatever residual_tol says."""
    import lrekit.components.nozzle.solvers.nasa as nasa

    real = nasa.set_theta_b

    def unconverged(*args, **kwargs):
        topo, kernel = real(*args, **kwargs)
        kernel.theta_b_seed_report = dict(
            kernel.theta_b_seed_report, parameter_criterion_met=False,
            termination_reason="iteration_budget_exhausted")
        return topo, kernel

    monkeypatch.setattr(nasa, "set_theta_b", unconverged)
    sol = solve_rao_bvp(_reporting_config())
    shoot = sol.construction_diagnostics["theta_b_shooting"]
    assert shoot["theta_b_provenance"] == "fixed_end_secant"
    assert abs(shoot["fixed_end_length_residual_rel"]) <= 5e-3
    assert shoot["seed_parameter_criterion_met"] is False
    assert shoot["passes"] is False
    promotion = sol.construction_diagnostics["gate_report"]["promotion"]
    assert promotion["theta_b_shooting_passes"] is False
    assert any("seed parameter criterion not met" in w for w in sol.warnings)

