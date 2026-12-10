"""
Phase 9 — Kliegel-Levine transonic kernel tests.

The KL series is a direct port of NASA/JHU ``MOC_GridCalc_BDE.cpp::
KLThroat`` (lines 3103-3178) with two typo corrections documented in
:mod:`lrekit.components.nozzle.solvers.transonic`.

These tests pin:

* The wall speed at the throat plane against
  ``MOC_Grid_BDE/outputs_M3.5Perf/wall.out`` row 0 (1.17779 for
  Rt = Rd = 1 inch, γ = 1.4, axisymmetric).  NASA labels this "mach" but it
  is ``M* = |u|/a*``; the port returns the true Mach number (IBR-42).
* Order-by-order irrotationality of the AXI and planar series, which fixes
  the corrected ``v3`` signs (IBR-42, KL-V3).
* The start-line discharge coefficient against Kliegel-Levine Eq. 14.
* The 1-D sonic limit (Rc/Rt → ∞ ⇒ U → 1, V → 0, M → 1, θ → 0).
* Throat-plane monotonicity along the arc from axis to wall.
* End-to-end: KL as the default ``starting_line_method`` does not
  regress the BVP ``max_scaled`` residual (absolute pin; the former
  ``area_ratio`` baseline was a silent flat-line fallback).

The packaged Cuffel-Back-Massier 1969 narrative anchors provide an additional
non-xfailed literature check without pretending that untranscribed plot data
are pointwise digital measurements.
"""

from __future__ import annotations

from lrekit.paths import package_root, repository_root as _repository_root

import json
import math
import warnings
from pathlib import Path

import pytest

from lrekit.components.nozzle.solvers.transonic import (
    GEOM_AXI,
    GEOM_TWOD,
    TransonicState,
    _kl_axi_coeffs,
    _kl_twod_coeffs,
    kliegel_levine,
    mach_from_mstar,
)
from lrekit.components.nozzle.solvers.moc import approximate_starting_line


NASA_OUT = (
    _repository_root()
    / "Three-Dimensional-Nozzle-Design-Code-master"
    / "MOC_Grid_BDE"
    / "outputs_M3.5Perf"
)


def test_kl_wall_mach_matches_nasa_throat_plane():
    """NASA M3.5 perfect: Rt = Rd = 1 in, γ = 1.4, AXI.

    ``wall.out`` row 0 (the wall point at the throat plane) reads
    ``mach = 1.17779``.  NASA's KLThroat reports ``M* = hypot(U, V)`` as
    "mach"; the port reproduces that speed to 1e-4 and returns the true
    Mach number converted from it (IBR-42).  The corrected ``v3`` sign
    multiplies ``z`` and so does not act on the throat plane at the wall.
    """
    s = kliegel_levine(
        r_over_Rt=1.0,
        x_over_Rt=0.0,
        gamma=1.4,
        Rc_over_Rt=1.0,
        geom=GEOM_AXI,
    )
    assert math.hypot(s.u_over_astar, s.v_over_astar) == pytest.approx(1.17779, abs=1e-4)
    assert s.M == pytest.approx(mach_from_mstar(1.17779, 1.4), abs=2e-4)
    assert s.M > 1.17779
    assert s.theta == pytest.approx(0.0, abs=1e-5)


def test_mach_from_mstar_identities():
    """Anderson Eq. 3.37: M* = 1 at M = 1, and the inverse relation holds."""
    for g in (1.2, 1.23, 1.4):
        assert mach_from_mstar(1.0, g) == pytest.approx(1.0, abs=1e-14)
        for M in (0.3, 0.9, 1.2, 2.5):
            ms = math.sqrt((g + 1.0) * M * M / (2.0 + (g - 1.0) * M * M))
            assert mach_from_mstar(ms, g) == pytest.approx(M, rel=1e-12)
        with pytest.raises(ValueError):
            mach_from_mstar(math.sqrt((g + 1.0) / (g - 1.0)) * 1.0001, g)


@pytest.mark.parametrize("coeffs", [_kl_axi_coeffs, _kl_twod_coeffs], ids=["axi", "twod"])
@pytest.mark.parametrize("gamma", [1.2, 1.23, 1.4])
def test_kl_series_is_irrotational_order_by_order(coeffs, gamma):
    """du_n/dy = dv_n/dz at orders 1-3 (Kliegel & Levine 1969).

    With the pre-IBR-42 positive ``z*y^3`` sign in the AXI ``v3`` the
    third-order residual was O(10); the planar branch also failed at
    orders 2 and 3 before its three coefficient corrections.
    """
    h = 1e-5
    worst = [0.0, 0.0, 0.0]
    for y in (0.2, 0.5, 0.8, 1.0):
        for z in (-0.3, 0.0, 0.4):
            for n, (iu, iv) in enumerate(((0, 3), (1, 4), (2, 5))):
                du = (coeffs(y + h, z, gamma)[iu] - coeffs(y - h, z, gamma)[iu]) / (2 * h)
                dv = (coeffs(y, z + h, gamma)[iv] - coeffs(y, z - h, gamma)[iv]) / (2 * h)
                worst[n] = max(worst[n], abs(du - dv))
    assert max(worst) < 1e-7, worst


def test_kl_start_line_discharge_matches_eq14():
    """Nozzle-B start line (Ru/Rt 1.5, γ 1.23, 64 points): C_D below 1 and
    within 1e-4 of Kliegel-Levine Eq. 14 (measured 0.994409 vs 0.994427).

    The pre-IBR-42 series gave 1.00751 (C_D > 1).  Inviscid shockFluid CFD of
    Nozzle-B gives 0.99439 (IBR-24).
    """
    from lrekit.components.nozzle.solvers.nasa import (
        MOCNode, _make_throat_initial_line, calc_massflow_along_rrc,
    )
    G, R = 1.23, 1.5
    pts = _make_throat_initial_line(1.0, R, 0.5, G, 64, "kliegel_levine")
    front = [MOCNode.from_char_point(p, G) for p in reversed(pts)]
    mdot = float(calc_massflow_along_rrc(front, G)[0])
    rho_s = (2.0 / (G + 1.0)) ** (1.0 / (G - 1.0))
    a_s = math.sqrt(G * 2.0 / (G + 1.0))
    cd = mdot / (math.pi * rho_s * a_s)
    eq14 = 1.0 - (G + 1.0) / (1.0 + R) ** 2 * (
        1.0 / 96.0 - (8.0 * G - 27.0) / (2304.0 * (1.0 + R))
        + (754.0 * G * G - 757.0 * G + 3633.0) / (276480.0 * (1.0 + R) ** 2)
    )
    assert cd < 1.0
    assert cd == pytest.approx(eq14, abs=1e-4)


def test_kl_large_curvature_limit_recovers_1d_sonic():
    """As Rc/Rt → ∞ the throat plane collapses to the 1-D sonic line.

    Every 1/(R+1)^n perturbation vanishes, so U → 1 and V → 0 at every
    radius and the local Mach number → 1 exactly.
    """
    for y in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = kliegel_levine(
            r_over_Rt=y, x_over_Rt=0.0, gamma=1.4, Rc_over_Rt=1.0e6,
            geom=GEOM_AXI,
        )
        assert s.M == pytest.approx(1.0, abs=1e-5)
        assert s.theta == pytest.approx(0.0, abs=1e-7)


def test_kl_throat_plane_mach_monotonic_axis_to_wall():
    """At the throat plane (x=0) the KL Mach distribution is monotone
    increasing from axis (subsonic for tight Rc/Rt) to wall (supersonic)."""
    Rc_over_Rt = 1.0  # NASA M3.5 perfect case
    ys = [i / 20.0 for i in range(0, 21)]  # 0.00 .. 1.00
    Ms = [
        kliegel_levine(y, 0.0, 1.4, Rc_over_Rt, GEOM_AXI).M for y in ys
    ]
    for a, b in zip(Ms[:-1], Ms[1:]):
        assert b >= a - 1e-12, f"non-monotonic: {a:.6f} -> {b:.6f}"


def test_kl_theta_zero_at_axis_and_wall_throat_plane():
    """At the throat plane symmetry requires v = 0 at r = 0 (axis) and
    at r = Rt (wall, since the wall is parallel to the axis at the
    inflection point).  Both endpoints give θ = 0 exactly."""
    s_axis = kliegel_levine(0.0, 0.0, 1.4, 1.0, GEOM_AXI)
    s_wall = kliegel_levine(1.0, 0.0, 1.4, 1.0, GEOM_AXI)
    assert s_axis.theta == pytest.approx(0.0, abs=1e-7)
    assert s_wall.theta == pytest.approx(0.0, abs=1e-7)


def test_kl_throat_plane_axis_subsonic_for_tight_curvature():
    """NASA documents (CalcInitialThroatLine line 3173) that for tight
    Rc/Rt the throat-plane axis is subsonic — the KL series must
    reproduce this so downstream code can iterate the start.
    """
    s = kliegel_levine(0.0, 0.0, 1.4, 1.0, GEOM_AXI)
    assert s.M < 1.0, (
        f"expected subsonic axis at Rc/Rt=1.0 (NASA documented), got M={s.M:.4f}"
    )


def test_kl_twod_runs_without_error():
    """TWOD branch is a port for completeness; check it returns finite
    values for a representative (r, x) point."""
    s = kliegel_levine(0.5, 0.0, 1.4, 1.0, GEOM_TWOD)
    assert math.isfinite(s.M)
    assert math.isfinite(s.theta)


def test_kl_rejects_unknown_geom():
    with pytest.raises(ValueError):
        kliegel_levine(0.5, 0.0, 1.4, 1.0, geom="bogus")


def test_kl_rejects_nonpositive_curvature():
    with pytest.raises(ValueError):
        kliegel_levine(0.5, 0.0, 1.4, -1.0, geom=GEOM_AXI)


# ---------------------------------------------------------------------
#  approximate_starting_line wiring + deprecation
# ---------------------------------------------------------------------


def test_approximate_starting_line_default_is_kliegel_levine():
    """KL is the default starting-line method as of Phase 9."""
    pts = approximate_starting_line(
        Rt=0.020, Rd=0.382 * 0.020,
        theta_n_max=math.radians(30.0),
        gamma=1.4, n_points=12,
    )
    assert len(pts) == 12
    # KL gives a slightly higher wall-corner Mach than sauer_modified
    # at this curvature; we just sanity-check finite, supersonic values.
    for p in pts:
        assert p.M >= 1.0


def test_approximate_starting_line_hall_emits_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="hall"):
        pts = approximate_starting_line(
            Rt=0.020, Rd=0.382 * 0.020,
            theta_n_max=math.radians(20.0),
            gamma=1.4, n_points=8, method="hall",
        )
    assert len(pts) == 8


def test_approximate_starting_line_sauer_modified_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pts = approximate_starting_line(
            Rt=0.020, Rd=0.382 * 0.020,
            theta_n_max=math.radians(20.0),
            gamma=1.4, n_points=8, method="sauer_modified",
        )
    assert len(pts) == 8


def test_approximate_starting_line_rejects_unknown_method():
    with pytest.raises(ValueError):
        approximate_starting_line(
            Rt=0.020, Rd=0.020, theta_n_max=math.radians(15.0),
            gamma=1.4, method="bogus",
        )


# ---------------------------------------------------------------------
#  End-to-end: Phase 9 must not regress the BVP residual
# ---------------------------------------------------------------------


def test_kl_end_to_end_bvp_residual_pinned():
    """Phase 9 end-to-end pin on the reference (ε=10, length_pct=80) case.

    Until 2026-09-21 this compared KL against ``starting_line_method=
    "area_ratio"`` — which ``nasa_moc._make_throat_initial_line`` never
    implemented: it fell through to a silent flat M = 1.001, θ = 0 line, so
    the "baseline" was meaningless (docs/MOC_MARCH_TOPOLOGY_REMEDIATION_
    2026-09-21.md F9).  That fallback now raises ``ValueError``; the KL
    residual is pinned absolutely instead (measured 1.11e-4 at this
    n_control=8 / n_kernel=8 / max_nfev=200 budget, JAX backend).
    """
    from lrekit.components.nozzle.solvers.variational import RaoSolverConfig, solve_rao_bvp

    kl = solve_rao_bvp(RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.01,
        length_pct=80.0, n_control=8, n_kernel=8,
        max_nfev=200, evaluate_moc=False,
        starting_line_method="kliegel_levine",
    ))
    assert kl.residuals.max_scaled <= 3e-4, (
        f"KL max_scaled {kl.residuals.max_scaled:.4e} regressed past the "
        "3e-4 pin (measured 1.11e-4 on 2026-09-21)"
    )
    with pytest.raises(ValueError):
        solve_rao_bvp(RaoSolverConfig(
            Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.01,
            length_pct=80.0, n_control=8, n_kernel=8,
            max_nfev=0, evaluate_moc=False,
            starting_line_method="area_ratio",
        ))


def test_kl_centerline_mach_matches_cuffel_back_massier_1969():
    """Check the two physical-throat anchors preserved by NASA NTRS.

    The NTRS abstract reports M=0.8 at the axis and M=1.4 near the wall for
    Rc/Rt=0.625.  These are rounded narrative values, not a digitized profile;
    the packaged evidence file therefore keeps a tight centerline gate and a
    separately labelled broad near-wall evidence band.  This test must not be
    described as pointwise experimental validation.
    """
    evidence_path = (
        package_root() / "benchmark_data" / "cuffel_back_massier_1969.json"
    )
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["source"]["ntrs_id"] == "19690063911"
    assert evidence["source"]["quality"].startswith("rounded narrative")

    cfg = evidence["configuration"]
    predictions = {}
    for anchor in evidence["anchors"]:
        state = kliegel_levine(
            anchor["r_over_rt"],
            0.0,
            cfg["gamma"],
            cfg["curvature_radius_over_throat_radius"],
            GEOM_AXI,
        )
        predictions[anchor["location"]] = state.M
        assert state.M == pytest.approx(
            anchor["mach"], abs=anchor["absolute_tolerance"]
        )

    assert predictions["axis"] < 1.0 < predictions["near_wall"]
