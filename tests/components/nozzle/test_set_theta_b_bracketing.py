"""IBR-53 F1/F2: bracket-safe fixed-end theta_B solve and DE trial validity.

Root causes these tests pin (Opus A round-1 diagnosis, builds/ibr53):

* class A -- ``set_theta_b`` assumed a monotone length residual, started at
  30 deg and halved the bracket.  On the gamma-1.4 chart grid the valid-branch
  residual is U-shaped (two fixed-end roots that merge at the minimum-length
  fold), so the 30-deg start sat on the rising side, the next probe was
  37 deg, beyond the kernel-completion domain (~35.25-35.5 deg at gamma 1.4),
  and the incomplete kernel was re-raised as fatal although a smooth root
  existed below 30 deg (eps 15/L80 at 26.45 deg).
* class B -- the inner D walk accepted truncated / non-mass-matched DE
  integrations and DEs that stop advancing in radius, and bracketed across
  them (the spurious theta_E 33-39 deg branch).
* class C -- with those fixed, cells with no valid root are a typed
  minimum-length infeasibility (Rao 1999, rao1999.pdf PDF p5), not an
  ``IncompleteKernelError``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.nasa as nasa
from lrekit.components.nozzle.solvers.variational import (
    RaoInvalidRegionError,
    RaoMinimumLengthError,
    RaoSolverConfig,
    _initial_ce_from_kernel,
    _target_length,
)


# ---------------------------------------------------------------------------
#  Mocked outer solve: residual shape and kernel domain
# ---------------------------------------------------------------------------

_DOMAIN_END_DEG = 35.25  # gamma-1.4 kernel completion limit (kernel_map.json)


def _install_mock(monkeypatch, err_of_theta_deg, *, invalid=lambda t: False,
                  domain_end_deg=_DOMAIN_END_DEG, invalid_exc=None):
    """``invalid(t)`` marks Rao's invalid band: by default the mocked walk
    raises FixedEndInvalidRegion WITH dR <= 0 evidence (``physical=True``,
    round-4 review); ``invalid_exc(t)`` substitutes another failure."""
    probes: list[float] = []

    def build(Rt, Rd, theta_B, gamma, n_kernel=24, **kwargs):
        probes.append(math.degrees(theta_B))
        complete = math.degrees(theta_B) < domain_end_deg
        return SimpleNamespace(
            reached_wall=complete, fallback_used=False, theta_B=theta_B,
            rrcs=[[None]] * (10 if complete else 3),
        )

    def lrc(kernel, **kwargs):
        t = math.degrees(kernel.theta_B)
        if invalid(t):
            if invalid_exc is not None:
                raise invalid_exc(t)
            raise nasa.FixedEndInvalidRegion("mock invalid band", physical=True)
        return SimpleNamespace(
            E=SimpleNamespace(x=kwargs["x_E"] * (1.0 + err_of_theta_deg(t)),
                              r=kwargs["r_E"]),
            D=SimpleNamespace(x=0.0),
        )

    monkeypatch.setattr(nasa, "build_kernel", build)
    monkeypatch.setattr(nasa, "calc_lrc_de", lrc)
    return probes


def test_u_shaped_residual_returns_lowest_root_not_incomplete_kernel(monkeypatch):
    """The class-A trap: err > 0 at the old 30-deg start (rising side of a
    U), roots at 26.3 and 29.5 deg, kernel domain ends at 35.25 deg.  The old
    bisection probed 37 deg and died; the scan must return the LOWER root."""
    probes = _install_mock(
        monkeypatch, lambda t: 0.01 * (t - 26.3) * (t - 29.5))
    topo, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, theta_b_init_deg=30.0,
        max_iter=40, abs_tol=1e-10,
    )
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3, abs=1e-6)
    report = kernel.theta_b_seed_report
    assert report["parameter_criterion_met"] is True
    assert report["solver"] == "bracket_safe_scan_brent"
    assert report["bracket_deg"] == pytest.approx([26.0, 27.0])
    assert kernel.theta_b_provenance == "fixed_end_secant"
    # Never probed beyond the root bracket, never near the kernel domain end.
    assert max(probes) <= 27.0 + 1e-9


def test_kernel_domain_end_is_a_bracket_edge_not_a_fatal_error(monkeypatch):
    """A kernel that stops before the wall above ~35 deg ends the scan; when
    the only roots lie on a branch the scan never reaches, the outcome is
    the typed infeasibility with the domain end recorded -- never an
    IncompleteKernelError."""
    _install_mock(monkeypatch, lambda t: 0.05 + 0.001 * (t - 30.0) ** 2)
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        nasa.set_theta_b(1.0, 50.0, 70.0, 1.4, 0.0, max_iter=40)
    ev = caught.value.evidence
    assert ev["kernel_domain_end_deg"] == pytest.approx(36.0)
    assert ev["min_valid_length_residual"] == pytest.approx(0.05, abs=1e-3)
    assert ev["theta_B_deg_at_min"] == pytest.approx(30.0, abs=0.1)
    # The golden-section fold refinement ran around the minimum.
    assert len(ev["fold_refinement"]) >= nasa.FIXED_END_FOLD_REFINE_EVALS - 1


def test_boundary_limited_verdict_is_refined_toward_the_boundary(monkeypatch):
    """R3-P3 (3): the residual falls monotonically until Rao's invalid band
    starts at 30.3 deg (the boundary-limited minimum length seen in every
    gamma-1.4 typed cell).  The golden-section verdict stops short of the
    boundary; FIXED_END_BOUNDARY_BISECT_EVALS bisections between the last
    valid and the first invalid probe tighten that bracket, and the verdict
    records it.  The infeasibility itself is unchanged."""
    _install_mock(monkeypatch, lambda t: 0.01 + 0.02 * (30.3 - t),
                  invalid=lambda t: t >= 30.3)
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        nasa.set_theta_b(1.0, 30.0, 70.0, 1.4, 0.0, max_iter=40)
    ev = caught.value.evidence
    b = ev["valid_region_boundary"]
    assert b["boundary_limited"] is True
    assert b["theta_B_deg_last_valid"] < 30.3 <= b["theta_B_deg_first_invalid"]
    gap_before = min(r["theta_B_deg"] for r in ev["fold_refinement"] + ev["scan"]
                     if r["status"] != "valid" and r["theta_B_deg"] > 30.0) - max(
        r["theta_B_deg"] for r in ev["fold_refinement"] if r["status"] == "valid")
    gap_after = b["theta_B_deg_first_invalid"] - b["theta_B_deg_last_valid"]
    assert gap_after <= gap_before / 2 ** nasa.FIXED_END_BOUNDARY_BISECT_EVALS + 1e-12
    assert len(ev["boundary_refinement"]) == nasa.FIXED_END_BOUNDARY_BISECT_EVALS
    assert ev["min_valid_length_residual"] == pytest.approx(b["length_residual_last_valid"])
    assert ev["min_valid_length_residual"] > 0.01


@pytest.mark.parametrize("make_exc", [
    lambda t: nasa.FixedEndInnerNotConverged("mock: inner D not converged"),
    lambda t: nasa.FixedEndInvalidRegion("mock: truncated DE trials only", physical=False),
    lambda t: nasa.RaoKernelError("mock: other kernel/DE failure"),
], ids=["inner_not_converged", "invalid_without_dR_evidence", "other_kernel_error"])
def test_numerical_branch_end_is_unresolved_not_minimum_length(monkeypatch, make_exc):
    """Round-4 review: the residual falls monotonically until the branch
    ends at 30.3 deg, but the probe that ends it is a NUMERICAL failure (no
    b - c <= 0 evidence).  A root beyond it cannot be excluded, so the
    verdict is FixedEndBranchEndUnresolved -- never the typed physics
    verdict FixedEndLengthInfeasible ('below the valid-region minimum
    length')."""
    _install_mock(monkeypatch, lambda t: 0.01 + 0.02 * (30.3 - t),
                  invalid=lambda t: t >= 30.3, invalid_exc=make_exc)
    with pytest.raises(nasa.FixedEndBranchEndUnresolved) as caught:
        nasa.set_theta_b(1.0, 30.0, 70.0, 1.4, 0.0, max_iter=40)
    assert not isinstance(caught.value, nasa.FixedEndLengthInfeasible)
    ev = caught.value.evidence
    assert ev["verdict"] == "unresolved_numerical_branch_end"
    b = ev["valid_region_boundary"]
    assert b["minimum_at_branch_end"] is True
    assert b["branch_end_physical"] is False and b["boundary_limited"] is False
    assert ev["min_valid_length_residual"] > 0.01
    assert ev["valid_branch_end_physical"] is False
    assert "unresolved" in str(caught.value)


def test_physical_branch_end_keeps_the_typed_verdict(monkeypatch):
    """The same residual with a branch end that IS Rao's invalid region
    (FixedEndInvalidRegion with dR <= 0 evidence) stays the typed
    minimum-length verdict, tagged ``valid_region_boundary``."""
    _install_mock(monkeypatch, lambda t: 0.01 + 0.02 * (30.3 - t),
                  invalid=lambda t: t >= 30.3)
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        nasa.set_theta_b(1.0, 30.0, 70.0, 1.4, 0.0, max_iter=40)
    ev = caught.value.evidence
    assert ev["verdict"] == "valid_region_boundary"
    assert ev["valid_region_boundary"]["branch_end_physical"] is True
    assert ev["valid_branch_end_physical"] is True


def test_interior_minimum_keeps_the_typed_verdict(monkeypatch):
    """A positive interior minimum (valid probes on both sides) does not
    depend on how the branch ends: typed, tagged ``interior_minimum``."""
    _install_mock(monkeypatch, lambda t: 0.05 + 0.001 * (t - 30.0) ** 2,
                  invalid=lambda t: t >= 33.0,
                  invalid_exc=lambda t: nasa.FixedEndInnerNotConverged("mock"))
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        nasa.set_theta_b(1.0, 30.0, 70.0, 1.4, 0.0, max_iter=40)
    assert caught.value.evidence["verdict"] == "interior_minimum"


def test_root_next_to_the_boundary_is_found_by_the_boundary_refinement(monkeypatch):
    """The residual crosses zero 0.01 deg below the boundary (30.29 vs
    30.30 deg): the 1-deg scan and the golden-section fold search never
    see a negative residual there, but the boundary bisection does, and the
    root is polished instead of being declared infeasible."""
    _install_mock(monkeypatch, lambda t: 0.5 * (30.29 - t),
                  invalid=lambda t: t >= 30.3)
    _, kernel = nasa.set_theta_b(1.0, 30.0, 80.0, 1.4, 0.0, max_iter=60,
                                 abs_tol=1e-10)
    assert math.degrees(kernel.theta_B) == pytest.approx(30.29, abs=1e-6)
    report = kernel.theta_b_seed_report
    assert report["parameter_criterion_met"] is True
    assert report["boundary_refinement"]


def test_warm_start_steps_back_from_the_valid_region_boundary(monkeypatch):
    """The warm-start step (0.25 deg) from 30.166 deg overshoots Rao's
    boundary (invalid from 30.34 deg) while the root (30.175 deg) is just
    above the start: the local search bisects back from the invalid probe
    and brackets the root instead of falling back to the cold scan (the
    30/L80 gamma-1.4 MDO path, builds/ibr53/b3/mdo_path_bench.json)."""
    _install_mock(monkeypatch, lambda t: 0.02 * (30.175 - t),
                  invalid=lambda t: t >= 30.34)
    _, kernel = nasa.set_theta_b(1.0, 30.0, 80.0, 1.4, 0.0, max_iter=60,
                                 abs_tol=1e-10, theta_b_warm_start_deg=30.166)
    assert math.degrees(kernel.theta_B) == pytest.approx(30.175, abs=1e-6)
    report = kernel.theta_b_seed_report
    assert report["warm_start"]["status"] == "bracketed"
    assert report["scan"] == []
    statuses = [p["status"] for p in report["warm_start"]["probes"]]
    assert statuses[:3] == ["valid", "invalid", "valid"]


def test_fold_refinement_finds_a_root_pair_between_grid_points(monkeypatch):
    """Both roots inside one 1-deg cell (narrow dip just below zero at the
    minimum-length fold): the 1-deg scan sees only positive samples, the
    golden-section refinement must find the dip and the polish the lower
    root."""
    _install_mock(monkeypatch,
                  lambda t: 0.5 * (t - 27.45) * (t - 27.55))
    _, kernel = nasa.set_theta_b(1.0, 20.0, 80.0, 1.4, 0.0, max_iter=60,
                                 abs_tol=1e-12)
    assert math.degrees(kernel.theta_B) == pytest.approx(27.45, abs=1e-6)
    assert kernel.theta_b_seed_report["fold_refinement"]


def test_root_inside_invalid_band_is_never_bracketed(monkeypatch):
    """Positive residual below 26.5 deg, invalid (Rao 1999 PDF p4) band
    26.5-28.5 deg, negative above: there is no sign change between two
    ADJACENT valid probes, so no theta_B in the invalid band may be
    returned.  The negative residual above the band means the length is not
    infeasible either, so the result is an untyped RaoKernelError."""
    _install_mock(monkeypatch, lambda t: 0.02 * (27.5 - t),
                  invalid=lambda t: 26.5 < t < 28.5)
    with pytest.raises(nasa.RaoKernelError) as caught:
        nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, max_iter=40)
    assert not isinstance(caught.value, nasa.FixedEndLengthInfeasible)
    assert "brackets the root" in str(caught.value)


def test_isolated_invalid_probe_on_the_root_is_repaired(monkeypatch):
    """An isolated invalid D walk exactly on a scan grid point next to the
    root (seen at eps 6/L90, 21 deg, before the find_point_e closure fix)
    must not hide the sign change: the gap between the last positive and
    the first negative valid probe is sampled, and the bracket still joins
    two ADJACENT valid probes."""
    _install_mock(monkeypatch, lambda t: 0.01 * (27.3 - t),
                  invalid=lambda t: 26.9 < t < 27.1)
    _, kernel = nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, max_iter=60,
                                 abs_tol=1e-12)
    report = kernel.theta_b_seed_report
    assert math.degrees(kernel.theta_B) == pytest.approx(27.3, abs=1e-6)
    assert len(report["gap_repair"]) == 4
    assert report["parameter_criterion_met"] is True
    assert report["length_residual_discontinuity"] is False


def test_jump_in_the_length_residual_is_reported_not_accepted(monkeypatch):
    """A sign change that is a jump (D moved to another valid BD segment,
    or a kernel row was added) collapses the bracket to the angle floor
    with |err| above tolerance: the report flags the discontinuity and the
    parameter criterion stays unmet, so the BVP shooting gate refuses
    promotion."""
    _install_mock(monkeypatch, lambda t: 0.02 if t < 27.4 else -0.02)
    _, kernel = nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, max_iter=80,
                                 abs_tol=1e-8)
    report = kernel.theta_b_seed_report
    assert report["termination_reason"] == "angle_bracket_floor"
    assert report["length_residual_discontinuity"] is True
    assert report["parameter_criterion_met"] is False
    assert math.degrees(kernel.theta_B) == pytest.approx(27.4, abs=1e-5)
    assert report["topology_across_bracket"]["kernel_rows"] == [10]


def test_exhausted_polish_budget_on_a_jump_is_a_discontinuity(monkeypatch):
    """Round-4 review (eps 18 / L73.2 gamma 1.4): the Brent budget ran out
    on a collapsed bracket with |err| = 3.3e-4 >> abs_tol and the seed was
    reported as a plain budget exhaustion with secant provenance.  With a
    budget too small to reach the angle floor, the exhausted bracket is now
    bisected to the floor and the jump is flagged."""
    _install_mock(monkeypatch, lambda t: 0.02 if t < 27.4 else -0.02)
    _, kernel = nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, max_iter=3,
                                 abs_tol=1e-8)
    report = kernel.theta_b_seed_report
    assert report["polish_termination_reason"] == "iteration_budget_exhausted"
    assert report["polish_budget_exhausted"] is True
    assert report["polish_evaluations"] == 3
    assert report["classification_bisections"] > 0
    assert report["termination_reason"] == "angle_bracket_floor"
    assert report["length_residual_discontinuity"] is True
    assert report["parameter_criterion_met"] is False
    assert report["angle_bracket_width_rad"] <= nasa.FIXED_END_THETA_B_XTOL_RAD
    ends = report["length_residual_jump_ends"]
    assert [e["signed_residual"] for e in ends] == pytest.approx([0.02, -0.02])
    assert math.degrees(kernel.theta_B) == pytest.approx(27.4, abs=1e-5)


def test_exhausted_polish_budget_on_a_smooth_root_is_finished(monkeypatch):
    """The same budget on a smooth (curved) residual: the classification
    bisection reaches |err| <= abs_tol, so the root is reported as met,
    not as a discontinuity."""
    _install_mock(monkeypatch,
                  lambda t: 0.02 * (27.3 - t) + 0.002 * (27.3 - t) ** 2)
    _, kernel = nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, max_iter=1,
                                 abs_tol=1e-8)
    report = kernel.theta_b_seed_report
    assert report["polish_termination_reason"] == "iteration_budget_exhausted"
    assert report["classification_bisections"] > 0
    assert report["termination_reason"] == "parameter_tolerance_met"
    assert report["parameter_criterion_met"] is True
    assert report["length_residual_discontinuity"] is False
    assert report["length_residual_jump_ends"] is None
    assert abs(report["best_signed_relative_error"]) <= 1e-8
    assert math.degrees(kernel.theta_B) == pytest.approx(27.3, abs=1e-6)


def test_row_budget_kernel_stays_fatal(monkeypatch):
    """Only march_stopped_before_wall is a domain edge; an exhausted row
    budget is a configuration error and must still raise immediately."""
    def build(Rt, Rd, theta_B, gamma, n_kernel=24, **kwargs):
        return SimpleNamespace(reached_wall=False, fallback_used=False,
                               theta_B=theta_B, rrcs=[[None]] * 2)

    monkeypatch.setattr(nasa, "build_kernel", build)
    with pytest.raises(nasa.IncompleteKernelError) as caught:
        nasa.set_theta_b(1.0, 10.0, 80.0, 1.4, 0.0, max_rrcs=1)
    assert caught.value.reason == "row_budget_exhausted"


# ---------------------------------------------------------------------------
#  Two DE resolutions (R2-P4) and warm start (R2-P6), mocked
# ---------------------------------------------------------------------------


def _install_mock_n(monkeypatch, err_of_theta_deg_n, *, label=lambda t: 0,
                    invalid_nodes_before=lambda t: 0,
                    domain_end_deg=_DOMAIN_END_DEG):
    """Like ``_install_mock`` but the residual may depend on the DE
    resolution ``n_points`` and the topology carries a D-walk branch id
    (``label``, R3-P2 ``d_walk_branch_id``) and a raw count of invalid walk
    nodes upstream of D (``invalid_nodes_before``, diagnostic only)."""
    probes: list[tuple[float, int]] = []

    def build(Rt, Rd, theta_B, gamma, n_kernel=24, **kwargs):
        complete = math.degrees(theta_B) < domain_end_deg
        return SimpleNamespace(
            reached_wall=complete, fallback_used=False, theta_B=theta_B,
            rrcs=[[None]] * (10 if complete else 3),
        )

    def lrc(kernel, **kwargs):
        t = math.degrees(kernel.theta_B)
        n = int(kwargs["n_points"])
        probes.append((t, n))
        return SimpleNamespace(
            E=SimpleNamespace(x=kwargs["x_E"] * (1.0 + err_of_theta_deg_n(t, n)),
                              r=kwargs["r_E"]),
            D=SimpleNamespace(x=0.0), n_points=n,
            walk_diagnostics={"n_invalid_before_selected": invalid_nodes_before(t),
                              "d_walk_branch_id": label(t)},
        )

    monkeypatch.setattr(nasa, "build_kernel", build)
    monkeypatch.setattr(nasa, "calc_lrc_de", lrc)
    return probes


def test_two_level_solve_returns_the_polish_resolution_root(monkeypatch):
    """The root moves with the DE resolution (3/n deg here).  The scan runs
    at n_de_points, the returned theta_B, topology and residual belong to
    n_de_polish."""
    probes = _install_mock_n(
        monkeypatch, lambda t, n: 0.01 * (t - 26.3 - 3.0 / n) * (t - 29.5))
    topo, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3 + 3.0 / 192, abs=1e-6)
    assert report["parameter_criterion_met"] is True
    assert (report["n_de_scan"], report["n_de_polish"], report["n_de_final"]) == (48, 192, 192)
    assert topo.n_points == 192
    assert {r["n_de"] for r in report["scan"]} == {48}
    assert report["polish_level_refinement"]
    # The polish level only works locally around the scan-level root.
    assert all(abs(t - 26.34) < 1.0 for t, n in probes if n == 192)


def test_single_level_solve_never_uses_another_resolution(monkeypatch):
    probes = _install_mock_n(
        monkeypatch, lambda t, n: 0.01 * (t - 26.3 - 3.0 / n) * (t - 29.5))
    _, kernel = nasa.set_theta_b(1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48,
                                 max_iter=40, abs_tol=1e-8)
    assert {n for _, n in probes} == {48}
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3 + 3.0 / 48, abs=1e-6)
    assert kernel.theta_b_seed_report["n_de_polish"] == 48


def test_infeasibility_verdict_is_taken_at_the_polish_resolution(monkeypatch):
    """A marginal cell whose scan-level residual dips below zero next to the
    minimum-length fold (-8e-5 at 30 deg, n 48) while the polish-level
    residual stays positive (+1.5e-3): the verdict belongs to n_de_polish."""
    _install_mock_n(monkeypatch,
                    lambda t, n: 0.002 + 0.001 * (t - 30.0) ** 2 - 0.1 / n)
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        nasa.set_theta_b(1.0, 30.0, 80.0, 1.4, 0.0, n_de_points=48,
                         n_de_polish=192, max_iter=40)
    ev = caught.value.evidence
    assert ev["n_de_at_min"] == 192
    assert ev["min_valid_length_residual"] == pytest.approx(0.002 - 0.1 / 192, abs=1e-4)
    assert 29.0 <= ev["theta_B_deg_at_min"] <= 31.0


def test_warm_start_brackets_locally_and_skips_the_cold_scan(monkeypatch):
    probes = _install_mock_n(monkeypatch, lambda t, n: 0.01 * (t - 26.3) * (t - 29.5))
    _, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        theta_b_warm_start_deg=26.0, max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3, abs=1e-6)
    assert report["warm_start"]["status"] == "bracketed"
    assert report["scan"] == []
    assert {n for _, n in probes} == {192}
    assert min(t for t, _ in probes) >= 26.0 - 1e-9
    assert max(t for t, _ in probes) <= 26.75 + 1e-9
    assert report["bracket_deg"] == pytest.approx([26.25, 26.75])


def test_warm_start_without_local_sign_change_falls_back_to_the_cold_scan(monkeypatch):
    """Warm start on the rising side beyond the upper root: the expanding
    search meets the kernel domain end without a sign change, so the cold
    scan decides (and returns the lower root)."""
    _install_mock_n(monkeypatch, lambda t, n: 0.01 * (t - 26.3) * (t - 29.5))
    _, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        theta_b_warm_start_deg=33.0, max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    assert report["warm_start"]["status"] == "no_local_sign_change"
    assert report["scan"]
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3, abs=1e-6)


def test_warm_start_on_another_d_branch_falls_back_to_the_cold_path(monkeypatch):
    """Three roots (+ to - at 26.3 and 28.7).  The warm start converges on
    the upper one, whose D-walk branch label (3) differs from the previous
    design's (0): D moved to another BD segment, so the cold path decides
    and returns the lowest root on the previous branch."""
    _install_mock_n(monkeypatch,
                    lambda t, n: -0.01 * (t - 26.3) * (t - 27.5) * (t - 28.7),
                    label=lambda t: 0 if t < 28.0 else 3)
    _, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        theta_b_warm_start_deg=28.5, theta_b_warm_start_label=0,
        max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    warm = report["warm_start"]
    assert warm["status"] == "label_mismatch_cold_fallback"
    assert warm["warm_root_deg"] == pytest.approx(28.7, abs=1e-6)
    assert warm["warm_root_label"] == 3
    assert math.degrees(kernel.theta_B) == pytest.approx(26.3, abs=1e-6)
    assert report["d_walk_branch_label"] == 0
    assert report["scan"]


def test_warm_start_keeps_the_branch_while_the_invalid_band_widens(monkeypatch):
    """R3-P2: near the valid-region boundary Rao's invalid band between B
    and D widens by about one BD node per 0.02 deg (0 -> 32 nodes over 0.44
    deg at eps 30, gamma 1.4, with x_E monotone; builds/ibr53/a3/
    xesweep_e30.json).  The raw count changes between the warm design and
    the new root, the branch id does not: the warm root must be kept (no
    cold fallback)."""
    probes = _install_mock_n(
        monkeypatch, lambda t, n: 0.02 * (30.2 - t),
        label=lambda t: 1,
        invalid_nodes_before=lambda t: max(0, int(round((t - 29.88) / 0.02))))
    _, kernel = nasa.set_theta_b(
        1.0, 30.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        theta_b_warm_start_deg=29.85, theta_b_warm_start_label=1,
        max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    assert report["warm_start"]["status"] == "bracketed"
    assert report["scan"] == []
    assert math.degrees(kernel.theta_B) == pytest.approx(30.2, abs=1e-6)
    assert report["d_walk_branch_label"] == 1
    assert report["d_walk_invalid_nodes_before"] == 16
    assert {n for _, n in probes} == {192}


def test_warm_start_on_the_same_branch_is_kept(monkeypatch):
    _install_mock_n(monkeypatch,
                    lambda t, n: -0.01 * (t - 26.3) * (t - 27.5) * (t - 28.7),
                    label=lambda t: 0 if t < 28.0 else 3)
    _, kernel = nasa.set_theta_b(
        1.0, 15.0, 80.0, 1.4, 0.0, n_de_points=48, n_de_polish=192,
        theta_b_warm_start_deg=28.5, theta_b_warm_start_label=3,
        max_iter=40, abs_tol=1e-8,
    )
    report = kernel.theta_b_seed_report
    assert report["warm_start"]["status"] == "bracketed"
    assert math.degrees(kernel.theta_B) == pytest.approx(28.7, abs=1e-6)


# ---------------------------------------------------------------------------
#  Inner D walk (F2): only adjacent valid nodes bracket
# ---------------------------------------------------------------------------

GAMMA = 1.4


def _synthetic_bd(n=12):
    # Wall-first straight BD from B=(0.01, 1.05) to the axis.
    return [
        nasa.MOCNode(x=0.01 + 0.02 * i, r=1.05 * (1.0 - i / (n - 1)),
                     M=1.5 + 0.1 * i, theta=math.radians(20.0) * (1.0 - i / (n - 1)),
                     gamma=GAMMA)
        for i in range(n)
    ]


def _walk(errs_by_node, n=12):
    bd = _synthetic_bd(n)
    arcs = nasa._bd_arc_lengths(bd)
    fracs = arcs / arcs[-1]
    node_err = np.array(errs_by_node, dtype=float)

    def evaluate(frac):
        k = int(np.searchsorted(fracs, frac - 1e-15))
        k = min(max(k, 1), n - 1)
        if not np.isfinite(node_err[k]) or not np.isfinite(node_err[k - 1]):
            err = node_err[k] if abs(fracs[k] - frac) < 1e-12 else math.nan
        else:
            w = (frac - fracs[k - 1]) / (fracs[k] - fracs[k - 1])
            err = (1 - w) * node_err[k - 1] + w * node_err[k]
        D = bd[k]
        de = [nasa.MOCNode(D.x, D.r, D.M, D.theta, GAMMA),
              nasa.MOCNode(D.x + 0.1, D.r + 0.1, D.M + 0.1, D.theta, GAMMA)]
        return err, 1.0, D, de, 1.0, math.nan

    return nasa._calc_lrc_de_fixed_end(
        evaluate, bd, tuple(p.to_flow_node() for p in bd),
        np.linspace(1.0, 0.0, n), 0.3, 2.0, 1.0, GAMMA, 0.0,
    )


def test_walk_refuses_to_bracket_across_invalid_nodes():
    nan = math.nan
    # node 0 is B (err computed from r_B = 1.05 vs r_E = 2: negative).
    errs = [nan, -0.5, -0.4, -0.3, nan, nan, nan, 0.2, 0.3, 0.4, 0.5, 0.6]
    with pytest.raises(nasa.FixedEndInvalidRegion):
        _walk(errs)


def test_walk_brackets_adjacent_valid_nodes_beyond_an_invalid_gap():
    nan = math.nan
    errs = [nan, -0.5, nan, nan, -0.3, -0.1, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7]
    topo = _walk(errs)
    diag = topo.walk_diagnostics
    assert diag["n_invalid_walk_nodes"] == 2
    assert diag["n_brackets"] == 1
    # Both invalid nodes lie upstream of the selected bracket (raw count),
    # forming ONE run; a valid node (4) separates the run from the bracket.
    assert diag["n_invalid_before_selected"] == 2
    assert diag["n_invalid_runs_before_selected"] == 1
    assert diag["invalid_runs_before_selected"] == [(2, 3)]
    assert diag["selected_bracket_lo_index"] == 5
    assert diag["d_at_band_edge"] is False
    assert diag["d_walk_branch_id"] == 1
    assert abs(topo.rao_stationarity_residual) <= 1e-7


def _invariant(monkeypatch, codes, lo_index, bc_values):
    """R3-P2 helper on prescribed walk codes and b - c values per BD node."""
    bd = _synthetic_bd(len(codes))
    lookup = {id(node): float(v) for node, v in zip(bd, bc_values)}
    monkeypatch.setattr(nasa, "_nasa_deriv_denominator_factor",
                        lambda node, gamma: lookup[id(node)])
    return nasa._d_walk_topology_invariant(bd, list(codes), lo_index, GAMMA)


# b - c along BD: positive next to B, one interior minimum at node 5,
# rising toward the axis (the measured shape, builds/ibr53/b3/walk_band.log).
_BC_PROFILE = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def test_branch_id_is_invariant_while_the_band_nucleates_and_widens(monkeypatch):
    """No band, a 3-node band and a 7-node band between B and D (D axis-side
    of the b - c minimum in all three): the raw invalid count goes 0 -> 3 ->
    7, the branch id stays 1; at the widest band D is the first valid node
    after it (``d_at_band_edge``)."""
    bc = _BC_PROFILE
    none = _invariant(monkeypatch, "VVVVVVVVVVVVVV", 9, bc)
    mid = _invariant(monkeypatch, "VVVVPPPVVVVVVV", 9, bc)
    wide = _invariant(monkeypatch, "VVPPPPPPPVVVVV", 9, bc)
    assert [d["n_invalid_runs_before_selected"] for d in (none, mid, wide)] == [0, 1, 1]
    assert {d["d_walk_branch_id"] for d in (none, mid, wide)} == {1}
    assert all(d["d_axis_side_of_bc_minimum"] for d in (none, mid, wide))
    assert (none["d_at_band_edge"], mid["d_at_band_edge"], wide["d_at_band_edge"]) == (
        False, False, True)
    assert wide["bd_bc_min_index"] == 5


def test_branch_id_changes_when_d_moves_to_another_valid_run(monkeypatch):
    """D wall-side of the band (id 0), and D beyond a second band (id 2):
    both are real D-branch changes relative to the id-1 branch above.
    Numerically truncated trials ("N") neither start nor split a run."""
    bc = _BC_PROFILE
    wall = _invariant(monkeypatch, "VVVVVVPPPVVVVV", 2, bc)
    assert (wall["d_walk_branch_id"], wall["d_axis_side_of_bc_minimum"]) == (0, False)
    two = _invariant(monkeypatch, "VPPVVPPPVVVVVV", 9, bc)
    assert (two["n_invalid_runs_before_selected"], two["d_walk_branch_id"]) == (2, 2)
    split = _invariant(monkeypatch, "VVPPNPPVVVVVVV", 9, bc)
    assert split["n_invalid_runs_before_selected"] == 1
    assert split["invalid_runs_before_selected"] == [(2, 6)]


def _walk_with_validity(errs_by_node, physical_by_node, n=12):
    """``_walk`` with a trial-validity record for every invalid node:
    ``physical_by_node[k]`` True = dR <= 0 evidence, False = truncated."""
    bd = _synthetic_bd(n)
    arcs = nasa._bd_arc_lengths(bd)
    total = float(arcs[-1])
    validity = {}
    for k, err in enumerate(errs_by_node):
        if k > 0 and not np.isfinite(err):
            phys = bool(physical_by_node[k])
            validity[float(arcs[k] / total)] = {
                "valid": False, "physical": phys, "numerical": not phys,
                "denominator_factor_at_D": (-0.5 if phys else 3.0),
                "min_denominator_factor": (-0.5 if phys else 3.0),
                "mass_closure_rel": (0.0 if phys else 0.5),
            }
    fracs = arcs / arcs[-1]
    node_err = np.array(errs_by_node, dtype=float)

    def evaluate(frac):
        k = int(np.searchsorted(fracs, frac - 1e-15))
        k = min(max(k, 1), n - 1)
        err = node_err[k] if abs(fracs[k] - frac) < 1e-12 else math.nan
        D = bd[k]
        de = [nasa.MOCNode(D.x, D.r, D.M, D.theta, GAMMA),
              nasa.MOCNode(D.x + 0.1, D.r + 0.1, D.M + 0.1, D.theta, GAMMA)]
        return err, 1.0, D, de, 1.0, math.nan

    return nasa._calc_lrc_de_fixed_end(
        evaluate, bd, tuple(p.to_flow_node() for p in bd),
        np.linspace(1.0, 0.0, n), 0.3, 2.0, 1.0, GAMMA, 0.0,
        trial_validity=validity,
    )


def test_walk_gap_physical_flag_needs_dr_evidence():
    """Round-4 review: the crossing hidden in an invalid gap is Rao's
    invalid region (``physical``) only when a gap trial has dR <= 0
    evidence; a gap of truncated DE trials is not."""
    nan = math.nan
    errs = [nan, -0.5, -0.4, -0.3, nan, nan, nan, 0.2, 0.3, 0.4, 0.5, 0.6]
    with pytest.raises(nasa.FixedEndInvalidRegion) as phys:
        _walk_with_validity(errs, [False] * 4 + [True, False, False] + [False] * 5)
    assert phys.value.physical is True
    assert phys.value.evidence["n_physical_evidence_nodes"] == 1
    with pytest.raises(nasa.FixedEndInvalidRegion) as num:
        _walk_with_validity(errs, [False] * 12)
    assert num.value.physical is False
    assert num.value.evidence["n_numerical_invalid_walk_nodes"] == 3


def test_walk_with_every_node_invalid_is_not_theta_b_too_low():
    """Round-4 review: at theta_B 34-35 deg (gamma 1.4) every BD node beyond
    B is Rao-invalid ('last valid r_E error nan; 142 invalid node(s)').  With
    no valid trial there is no length-sign information, so it is an invalid
    sample (physical when every node has dR <= 0 evidence), never the
    ThetaBTooLow overlength surrogate."""
    nan = math.nan
    errs = [nan] * 12
    with pytest.raises(nasa.FixedEndInvalidRegion) as caught:
        _walk_with_validity(errs, [True] * 12)
    assert not isinstance(caught.value, nasa.ThetaBTooLow)
    assert caught.value.physical is True
    assert caught.value.evidence["all_nodes_invalid"] is True
    with pytest.raises(nasa.FixedEndInvalidRegion) as mixed:
        _walk_with_validity(errs, [True] * 6 + [False] * 6)
    assert mixed.value.physical is False


def test_walk_with_no_valid_crossing_is_theta_b_too_low():
    nan = math.nan
    errs = [nan, -0.9, -0.8, nan, -0.6, -0.5, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05]
    with pytest.raises(nasa.ThetaBTooLow):
        _walk(errs)


# ---------------------------------------------------------------------------
#  DE trial validity (F2) on the real integrator
# ---------------------------------------------------------------------------


def _reference_kernel():
    Rt = 0.02
    return nasa.build_kernel(Rt, 0.382 * Rt, math.radians(26.0), GAMMA, 10,
                             Ru=1.5 * Rt)


def test_complete_de_is_mass_matched_and_advances_in_radius():
    kernel = _reference_kernel()
    bd = kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, GAMMA)
    m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, 0.12)
    status: dict = {}
    de, m_de = nasa.find_point_e(D, m_bd, GAMMA, n_steps=48, status=status)
    assert status["termination"] == "mass_closed"
    v = nasa.fixed_end_de_trial_validity(m_bd, de, m_de, status["termination"], GAMMA)
    assert v["valid"], v
    assert v["mass_closure_rel"] <= nasa.FIXED_END_DE_MASS_CLOSURE_REL_TOL
    assert v["min_denominator_factor"] > 0.0


def test_truncated_de_is_rejected():
    kernel = _reference_kernel()
    bd = kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, GAMMA)
    m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, 0.12)
    status: dict = {}
    de, m_de = nasa.find_point_e(D, m_bd, GAMMA, n_steps=48, max_steps=3,
                                 status=status)
    assert status["termination"] == "max_steps"
    v = nasa.fixed_end_de_trial_validity(m_bd, de, m_de, status["termination"], GAMMA)
    assert not v["valid"]
    assert "mass_not_matched" in v["reasons"]


def test_find_point_e_default_step_limit_scales_with_resolution():
    """R2-P3: the mass cap forces >= n_steps accepted steps, so the former
    fixed max_steps=200 truncated every DE at n_steps 192."""
    kernel = _reference_kernel()
    bd = kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, GAMMA)
    m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, 0.12)
    status: dict = {}
    de, m_de = nasa.find_point_e(D, m_bd, GAMMA, n_steps=192, status=status)
    assert status["termination"] == "mass_closed"
    assert len(de) - 1 >= 192
    v = nasa.fixed_end_de_trial_validity(m_bd, de, m_de, status["termination"], GAMMA)
    assert v["valid"], v


def test_find_point_e_guard_keeps_a_healthy_node_out_of_the_singularity():
    """R2-P3: gamma 1.4, theta_B 29 deg, BD node 19 (b - c = 11.9 at D).  The
    unguarded RK4 step jumped across b - c = 0 and returned a mass-closed DE
    with b - c down to -2.8e3 inside it, which the fixed-end walk misread as
    an isolated Rao-invalid node (builds/ibr53/r3/fpe_compare.json).  The
    guarded integrator halves that step and stays on the physical side."""
    Rt = 0.02
    kernel = nasa.build_kernel(Rt, 0.382 * Rt, math.radians(29.0), GAMMA, 10,
                               Ru=1.5 * Rt)
    bd = kernel.bd
    mass = nasa.calc_massflow_along_rrc(bd, GAMMA)
    arcs = nasa._bd_arc_lengths(bd)
    x_e = {}
    for i in (18, 19, 20):
        m_bd, D, _, _ = nasa.calc_mdot_bd_grid(bd, mass, float(arcs[i] / arcs[-1]))
        status: dict = {}
        de, m_de = nasa.find_point_e(D, m_bd, GAMMA, n_steps=48, status=status)
        v = nasa.fixed_end_de_trial_validity(m_bd, de, m_de, status["termination"], GAMMA)
        assert status["termination"] == "mass_closed"
        assert v["valid"] and v["min_denominator_factor"] > 0.0, (i, v)
        assert all(b.r > a.r for a, b in zip(de[:-1], de[1:]))
        x_e[i] = de[-1].x
        if i == 19:
            assert status["guard_halvings"] >= 1
    # E moves smoothly across the formerly isolated node.
    assert min(x_e[18], x_e[20]) - 0.1 * Rt <= x_e[19] <= max(x_e[18], x_e[20]) + 0.1 * Rt


def test_physical_invalid_d_is_classified_physical_not_numerical():
    """b - c <= 0 already at D (Rao 1999 PDF p4 invalid region): with
    stop_on_invalid_d the DE is not integrated and the trial is physical."""
    steep = nasa.MOCNode(0.0, 0.01, 4.5, math.radians(35.0), GAMMA)
    status: dict = {}
    de, m_de = nasa.find_point_e(steep, 1.0, GAMMA, n_steps=48, status=status,
                                 stop_on_invalid_d=True)
    assert status["termination"] == "radial_increment_nonpositive_at_D"
    v = nasa.fixed_end_de_trial_validity(1.0, de, m_de, status["termination"], GAMMA)
    assert not v["valid"]
    assert v["physical"] is True


def test_denominator_factor_sign_marks_radial_increment_boundary():
    """b - c > 0 for a gentle near-axis state, < 0 for a steep high-Mach
    state (the spurious-branch DEs had theta_E 33-39 deg)."""
    calm = nasa.MOCNode(0.0, 0.01, 3.0, math.radians(5.0), GAMMA)
    steep = nasa.MOCNode(0.0, 0.01, 4.5, math.radians(35.0), GAMMA)
    assert nasa._nasa_deriv_denominator_factor(calm, GAMMA) > 0.0
    assert nasa._nasa_deriv_denominator_factor(steep, GAMMA) < 0.0


# ---------------------------------------------------------------------------
#  BVP seed: typed infeasibility is never masked by the guess-angle fallback
# ---------------------------------------------------------------------------


def test_seed_propagates_minimum_length_infeasibility(monkeypatch):
    def infeasible(*args, **kwargs):
        raise nasa.FixedEndLengthInfeasible("mock", {"min_valid_length_residual": 0.2})

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("a typed infeasibility must not fall back to the guess kernel")

    monkeypatch.setattr(nasa, "set_theta_b", infeasible)
    monkeypatch.setattr(nasa, "build_kernel", unexpected_fallback)
    with pytest.raises(RaoMinimumLengthError) as caught:
        _initial_ce_from_kernel(RaoSolverConfig(Rt=0.02, epsilon=50.0, length_pct=70.0))
    assert isinstance(caught.value, RaoInvalidRegionError)
    assert caught.value.evidence["min_valid_length_residual"] == 0.2


def test_seed_reports_an_unresolved_branch_end_as_unresolved(monkeypatch):
    """Round-4 review: an unresolved (numerical) branch end is neither a
    RaoMinimumLengthError (physics) nor masked by the guess-angle
    fallback."""
    from lrekit.components.nozzle.solvers.variational import RaoSeedUnresolvedError

    def unresolved(*args, **kwargs):
        raise nasa.FixedEndBranchEndUnresolved(
            "mock", {"verdict": "unresolved_numerical_branch_end"})

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("an unresolved seed must not fall back to the guess kernel")

    monkeypatch.setattr(nasa, "set_theta_b", unresolved)
    monkeypatch.setattr(nasa, "build_kernel", unexpected_fallback)
    with pytest.raises(RaoSeedUnresolvedError) as caught:
        _initial_ce_from_kernel(RaoSolverConfig(Rt=0.02, epsilon=50.0, length_pct=70.0))
    assert not isinstance(caught.value, RaoInvalidRegionError)
    assert caught.value.evidence["verdict"] == "unresolved_numerical_branch_end"


def test_seed_shooting_uses_resolution_converged_de(monkeypatch):
    seen = {}
    real = nasa.set_theta_b

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(nasa, "set_theta_b", capture)
    _initial_ce_from_kernel(RaoSolverConfig(
        Rt=0.02, epsilon=10.0, length_pct=80.0, n_control=10, n_kernel=10,
        ce_seed="topology",
    ))
    assert seen["n_de_points"] >= 48


# ---------------------------------------------------------------------------
#  Real-solver regressions on the gamma-1.4 chart grid (one per class)
# ---------------------------------------------------------------------------


def _real_set_theta_b(eps, lpct, gamma=1.4, **kw):
    Rt = 0.020
    return nasa.set_theta_b(
        Rt, eps, lpct, gamma, 0.0, n_kernel=10, n_de_points=48,
        L_target=_target_length(Rt, eps, lpct), Ru=1.5 * Rt, Rd=0.382 * Rt,
        end_condition="fixed_end", **kw,
    )


def test_class_a_cell_converges_at_its_smooth_root():
    """eps 15 / L80 / gamma 1.4 failed with IncompleteKernelError at the
    37-deg probe; its smooth fixed-end root is 26.45 deg (E3 frozen-theta_B
    solve converged there)."""
    topo, kernel = _real_set_theta_b(15.0, 80.0, max_iter=25, abs_tol=1e-6)
    report = kernel.theta_b_seed_report
    assert report["parameter_criterion_met"] is True
    assert math.degrees(topo.theta_B) == pytest.approx(26.45, abs=0.05)
    assert topo.walk_diagnostics["final_mass_closure_rel"] <= nasa.FIXED_END_DE_MASS_CLOSURE_REL_TOL
    assert topo.walk_diagnostics["final_min_denominator_factor"] > 0.0


def test_class_c_cell_is_typed_minimum_length_infeasibility():
    """eps 50 / L70 / gamma 1.4: the valid-branch length residual stays
    >= +0.26 (Opus A fine-DE sweep: +0.265); no solver may return a root."""
    with pytest.raises(nasa.FixedEndLengthInfeasible) as caught:
        _real_set_theta_b(50.0, 70.0, max_iter=25)
    ev = caught.value.evidence
    assert ev["min_valid_length_residual"] > 0.2
    assert 28.0 < ev["theta_B_deg_at_min"] < 32.0
    # Round-4 review: the typed error is either an interior minimum of the
    # valid branch (this single-level n_de 48 call) or a minimum at a branch
    # end with positive dR <= 0 evidence (the production 48/192 call:
    # builds/ibr53/b4/grid_g1.4.json); a numerically ended branch raises
    # FixedEndBranchEndUnresolved instead, which is not this type.
    assert ev["verdict"] in ("valid_region_boundary", "interior_minimum")
    if ev["verdict"] == "valid_region_boundary":
        assert ev["valid_region_boundary"]["branch_end_physical"] is True


def test_auto_seed_fallback_is_recorded_on_the_kernel(monkeypatch):
    """R2-P8: the auto-mode fallback to the guess-angle kernel is recorded
    (typed vs unexpected error) and its fallback DE uses the converged
    resolution, not n_control."""
    seen = {}
    real_lrc = nasa.calc_lrc_de

    def no_bracket(*args, **kwargs):
        raise nasa.RaoKernelError("mock: no valid theta_B bracket")

    def capture_lrc(kernel, **kwargs):
        seen["n_points"] = kwargs["n_points"]
        return real_lrc(kernel, **kwargs)

    import lrekit.components.nozzle.solvers.variational as rv

    monkeypatch.setattr(nasa, "set_theta_b", no_bracket)
    monkeypatch.setattr(rv, "calc_lrc_de", capture_lrc)
    _, _, _, kernel = _initial_ce_from_kernel(RaoSolverConfig(
        Rt=0.02, epsilon=10.0, length_pct=80.0, n_control=10, n_kernel=10,
    ))
    assert kernel.theta_b_provenance == "seed_guess"
    assert kernel.theta_b_seed_fallback["typed"] is True
    assert kernel.theta_b_seed_fallback["exception_type"] == "RaoKernelError"
    assert seen["n_points"] >= rv.FIXED_END_SHOOTING_MIN_DE_POINTS


def test_wall_seed_fallback_takes_the_exit_angle_from_the_control_surface(monkeypatch):
    """R2-P8: when the Bezier wall seed is unavailable (off the TOP chart
    domain), the fallback wall ends at the CE exit flow angle, not the chart
    or the 0.5 * thetaN_guess_deg = 15 deg default."""
    import lrekit.components.nozzle.geometry as geometry
    import lrekit.components.nozzle.solvers.variational as rv

    def unavailable(*args, **kwargs):
        raise ValueError("mock: outside the TOP chart domain")

    monkeypatch.setattr(geometry, "bell_nozzle_contour", unavailable)
    config = RaoSolverConfig(Rt=0.02, epsilon=4.0, length_pct=80.0, n_control=10)
    ce = SimpleNamespace(
        x=np.linspace(0.01, 0.05, 5), r=np.linspace(0.025, 0.04, 5),
        M=np.linspace(1.8, 2.6, 5), theta=np.radians([24.0, 20.0, 16.0, 13.0, 11.3]),
    )
    wall = rv._initial_wall_guess(config, ce, None)
    assert float(wall.theta[-1]) == pytest.approx(math.radians(11.3), abs=1e-12)
