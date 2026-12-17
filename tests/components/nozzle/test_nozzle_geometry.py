"""
Tests for lrekit.components.nozzle.geometry

Verifies geometric correctness: continuity, dimensions, monotonicity.

Chart basis (D-02, owner decision 2026-12-12): the Rao/TOP angles are the
SP-125 Figure 4-14 v2 reviewer digitization in
``lrekit.components.nozzle.top_chart``, held over epsilon 5-50 and length
60-100 %.  Lookups outside that box are refused; nothing is extrapolated.
"""

import math
import pytest
import numpy as np
from lrekit.components.nozzle import top_chart
from lrekit.components.nozzle.geometry import (
    RaoChartDomainError,
    bell_nozzle_contour,
    lookup_angles,
    rao_chart_domain_status,
)

_CHART_DOMAIN_REFUSAL = "outside the held SP-125 chart domain"


class TestLookupAngles:
    def test_known_point(self):
        """At ε=10, L%=80 the v2 chart reads θ_n = 25.74°, θ_e = 10.49°.

        (10, 80) is an exact table knot (EPSILON[3], LENGTH_PERCENT[2]), so
        the lookup must return the stored reading with no interpolation.
        The superseded v1 table read 30 / 15.5 deg here.
        """
        assert top_chart.EPSILON[3] == 10.0
        assert top_chart.LENGTH_PERCENT[2] == 80.0
        tn, te = lookup_angles(10.0, 80.0)
        assert tn == pytest.approx(25.74, abs=1e-9)
        assert te == pytest.approx(10.49, abs=1e-9)
        assert (tn, te) == pytest.approx(
            (float(top_chart.THETA_N_DEG[3][2]),
             float(top_chart.THETA_E_DEG[3][2])),
            abs=1e-12,
        )

    def test_source_printed_worked_point(self):
        """SP-125 worked example (PDF p.107): ε=14, L%=80 gives 27.4 / 9.8 deg.

        This is the only source-printed point; top_chart.EVIDENCE['processing']
        states it overrides the reviewer's reading (27.36 / 9.64).
        """
        tn, te = lookup_angles(14.0, 80.0)
        assert tn == pytest.approx(27.4, abs=1e-9)
        assert te == pytest.approx(9.8, abs=1e-9)

    def test_interpolation_runs(self):
        """Interpolation should work for intermediate values."""
        tn, te = lookup_angles(7.0, 75.0)
        assert 20.0 < tn < 45.0
        assert 5.0 < te < 25.0

    @pytest.mark.parametrize(
        ("epsilon", "length_pct"),
        (
            (4.0, 80.0),     # below EPSILON[0] = 5
            (4.524, 80.0),   # retired 13 kN sea-level example point
            (60.0, 80.0),    # above EPSILON[-1] = 50
            (10.0, 59.0),    # below LENGTH_PERCENT[0] = 60
            (10.0, 101.0),   # above LENGTH_PERCENT[-1] = 100
        ),
    )
    def test_chart_lookup_refuses_out_of_domain(self, epsilon, length_pct):
        """D-02: no chart extrapolation.  Out-of-domain lookups raise the
        chart's domain error, both directly and through the Bezier contour."""
        status = rao_chart_domain_status(epsilon, length_pct)
        assert status["in_domain"] is False
        assert status["epsilon_range"] == [
            float(top_chart.EPSILON[0]), float(top_chart.EPSILON[-1])
        ]
        assert status["length_pct_range"] == [
            float(top_chart.LENGTH_PERCENT[0]),
            float(top_chart.LENGTH_PERCENT[-1]),
        ]
        with pytest.raises(RaoChartDomainError, match=_CHART_DOMAIN_REFUSAL):
            lookup_angles(epsilon, length_pct)
        with pytest.raises(RaoChartDomainError, match=_CHART_DOMAIN_REFUSAL):
            bell_nozzle_contour(
                Rt=0.020, epsilon=epsilon, length_pct=length_pct
            )

    def test_explicit_angles_do_not_claim_chart_extrapolation(self):
        contour = bell_nozzle_contour(
            Rt=0.020,
            epsilon=60.0,
            length_pct=80.0,
            theta_n_deg=36.0,
            theta_e_deg=20.0,
        )
        assert contour["rao_chart_domain"]["in_domain"] is False
        assert contour["rao_chart_extrapolated"] is False


class TestBellNozzleContour:

    @pytest.fixture
    def contour_default(self):
        """Default contour: Rt=20mm, ε=10, 80% bell."""
        return bell_nozzle_contour(Rt=0.020, epsilon=10.0, length_pct=80.0)

    def test_exit_radius(self, contour_default):
        """Exit point y should equal √ε · Rt."""
        c = contour_default
        Re_expected = math.sqrt(10.0) * 0.020
        assert c['y'][-1] == pytest.approx(Re_expected, rel=1e-3)

    def test_bell_length(self, contour_default):
        """Nozzle length is 80 % of the SP-125 Eq. 4-7 reference cone.

        Figure 4-14's percent-length axis is defined against a 15° cone with
        the same rounded throat (downstream radius Rd = 0.382 Rt), Eq. 4-7
        (PDF p.100, worked on p.107):
            L15 = (Re - Rt + Rd (sec 15° - 1)) / tan 15°.
        The superseded sharp-corner cone (Re - Rt) / tan 15° is 0.62 % shorter
        here and is not the length the chart's axis refers to.
        """
        c = contour_default
        Rt = 0.020
        Re = math.sqrt(10.0) * Rt
        Rd = 0.382 * Rt
        alpha = math.radians(15.0)
        L15 = (Re - Rt + Rd * (1.0 / math.cos(alpha) - 1.0)) / math.tan(alpha)
        expected_Ln = 0.80 * L15
        assert c['Ln'] == pytest.approx(expected_Ln, rel=1e-6)
        assert c['length_reference'] == (
            'SP-125 Eq.4-7 rounded-throat 15-degree cone'
        )

    def test_throat_radius(self, contour_default):
        """At x ≈ 0, y should be close to Rt."""
        x = contour_default['x']
        y = contour_default['y']
        # Find the point nearest x=0
        idx = np.argmin(np.abs(x))
        assert y[idx] == pytest.approx(0.020, rel=5e-2)

    def test_c0_continuity_arc_to_bell(self, contour_default):
        """The last downstream-arc point should match the first bell point."""
        c = contour_default
        x_thr, y_thr = c['x_throat'], c['y_throat']
        x_bell, y_bell = c['x_bell'], c['y_bell']
        assert x_thr[-1] == pytest.approx(x_bell[0], abs=1e-10)
        assert y_thr[-1] == pytest.approx(y_bell[0], abs=1e-10)

    def test_g1_continuity_slope(self, contour_default):
        """Slope at the arc→bell junction should be tan(θ_n)."""
        c = contour_default
        theta_n_rad = math.radians(c['theta_n'])
        expected_slope = math.tan(theta_n_rad)

        # Compute slope from the last two downstream-arc points
        x_thr, y_thr = c['x_throat'], c['y_throat']
        dx_arc = x_thr[-1] - x_thr[-2]
        dy_arc = y_thr[-1] - y_thr[-2]
        slope_arc = dy_arc / dx_arc if abs(dx_arc) > 1e-15 else float('inf')

        # Compute slope from the first two bell points
        x_bell, y_bell = c['x_bell'], c['y_bell']
        dx_bell = x_bell[1] - x_bell[0]
        dy_bell = y_bell[1] - y_bell[0]
        slope_bell = dy_bell / dx_bell if abs(dx_bell) > 1e-15 else float('inf')

        assert slope_arc == pytest.approx(expected_slope, rel=5e-2)
        assert slope_bell == pytest.approx(expected_slope, rel=5e-2)

    def test_bell_y_monotonically_increasing(self, contour_default):
        """y along the bell section should increase monotonically."""
        y_bell = contour_default['y_bell']
        diffs = np.diff(y_bell)
        assert np.all(diffs >= -1e-12), "Bell section y is not monotonically increasing"

    def test_various_expansion_ratios(self):
        """Contour should generate across the chart's ε range, edges included.

        The lowest and highest values are the chart's own end knots
        (EPSILON[0] = 5, EPSILON[-1] = 50); ε below 5 is refused, see
        TestLookupAngles.test_chart_lookup_refuses_out_of_domain.
        """
        eps_lo = float(top_chart.EPSILON[0])
        eps_hi = float(top_chart.EPSILON[-1])
        assert (eps_lo, eps_hi) == (5.0, 50.0)
        for eps in [eps_lo, 10.0, 25.0, eps_hi]:
            c = bell_nozzle_contour(Rt=0.020, epsilon=eps, length_pct=80.0)
            Re_expected = math.sqrt(eps) * 0.020
            assert c['y'][-1] == pytest.approx(Re_expected, rel=1e-3)

    def test_various_length_fractions(self):
        """Contour should generate for various L% without errors."""
        for lpct in [60.0, 70.0, 80.0, 90.0]:
            c = bell_nozzle_contour(Rt=0.020, epsilon=10.0, length_pct=lpct)
            assert c['length_pct'] == lpct
