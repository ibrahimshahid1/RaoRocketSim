"""
NASA/JHU-derived transonic starting-line approximation (Kliegel-Levine).

Corrected on 2026-12-09 (IBR-42, "KL-V3"), after the S06 audit (MOC-08/09,
plan section 04, experiments E09/E09c and R2-D3):

* Axisymmetric ``v3``: the ``z*y^3`` coefficient is
  ``-(388G^2+1161G+1881)/576``.  Kliegel & Levine (1969) Eq. A6, the
  Levine-Coats and Sivells tables, and third-order irrotationality
  (``du3/dy = dv3/dz``) all require the negative sign; the NASA/JHU port had
  the positive one.
* Normalisation: the series velocities are ``u/a*`` and ``v/a*``, so
  ``hypot(U, V)`` is ``M*``, not ``M``.  :func:`kliegel_levine` now returns the
  true Mach number via ``M^2 = 2 M*^2 / ((g+1) - (g-1) M*^2)`` (Anderson
  Eq. 3.37).  NASA's ``KLThroat`` reports ``M*`` as "mach".
* Planar branch: ``(y+6)`` in ``u2`` is ``(G+6)``; the ``v3`` ``z*y^3`` sign
  is negative; the second ``v3`` ``z^2`` term carries a factor ``y``.  Each
  restores order-by-order irrotationality.  The planar ``u3`` constant is
  still unverified; no production call site uses the planar branch.

Evidence for the corrected series: start-line Cd for Nozzle-B 0.99441 against
inviscid CFD 0.99439 (the uncorrected series gave 1.00751, i.e. Cd > 1)
(IBR-24); KL Eq. 14 for the default TOP bell gives 0.99449 against CFD 0.99445
(IBR-41).

The explicit source-visible compatibility path remains in ``nasa_moc``.
Evidence, proposed checks, and limitations are recorded in
``latex-report/RaoRocketSim_Repository_Guide/chapters/ch15_moc_iterations.tex``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


GEOM_AXI = "AXI"
GEOM_TWOD = "TWOD"


@dataclass(frozen=True)
class TransonicState:
    """Local transonic state returned by :func:`kliegel_levine`."""

    u_over_astar: float
    v_over_astar: float
    M: float
    theta: float
    p_over_p0: float


def _kl_axi_coeffs(y: float, z: float, G: float) -> tuple[float, float, float, float, float, float]:
    """Polynomial coefficients ``u1..u3, v1..v3`` for the axisymmetric KL series.

    NASA/JHU AXI branch with the ``v3`` ``z*y^3`` sign corrected 2026-12-09
    (IBR-42; Kliegel & Levine 1969 Eq. A6).
    """
    y2 = y * y
    y3 = y2 * y
    y4 = y3 * y
    y5 = y4 * y
    y6 = y5 * y
    y7 = y6 * y
    z2 = z * z
    z3 = z2 * z

    u1 = 0.5 * y2 - 0.25 + z
    v1 = y3 / 4.0 - y / 4.0 + y * z
    u2 = (
        (2 * G + 9) * y4 / 24.0
        - (4 * G + 15) * y2 / 24.0
        + (10 * G + 57) / 288.0
        + z * (y2 - 5.0 / 8.0)
        - (2 * G - 3) * z2 / 6.0
    )
    v2 = (
        (G + 3) * y5 / 9.0
        - (20 * G + 63) * y3 / 96.0
        + (28 * G + 93) * y / 288.0
        + z * ((2 * G + 9) * y3 / 6.0 - (4 * G + 15) * y / 12.0)
        + y * z2
    )
    u3 = (
        (556 * G * G + 1737 * G + 3069) * y6 / 10368.0
        - (388 * G * G + 1161 * G + 1881) * y4 / 2304.0
        + (304 * G * G + 831 * G + 1242) * y2 / 1728.0
        - (2708 * G * G + 7839 * G + 14211) / 82944.0
        + z * (
            (52 * G * G + 51 * G + 327) * y4 / 384.0
            - (52 * G * G + 75 * G + 279) * y2 / 192.0
            + (92 * G * G + 180 * G + 639) / 1152.0
        )
        + z2 * (-(7 * G - 3) * y2 / 8.0 + (13 * G - 27) / 48.0)
        + (4 * G * G - 57 * G + 27) * z3 / 144.0
    )
    # v3: z*y^3 coefficient negative (KL 1969 Eq. A6; irrotationality).
    v3 = (
        (6836 * G * G + 23031 * G + 30627) * y7 / 82944.0
        - (3380 * G * G + 11391 * G + 15291) * y5 / 13824.0
        + (3424 * G * G + 11271 * G + 15228) * y3 / 13824.0
        - (7100 * G * G + 22311 * G + 30249) * y / 82944.0
        + z * (
            (556 * G * G + 1737 * G + 3069) * y5 / 1728.0
            - (388 * G * G + 1161 * G + 1881) * y3 / 576.0
            + (304 * G * G + 831 * G + 1242) * y / 864.0
        )
        + z2 * (
            (52 * G * G + 51 * G + 327) * y3 / 192.0
            - (52 * G * G + 75 * G + 279) * y / 192.0
        )
        - z3 * (7 * G - 3) * y / 12.0
    )
    return u1, u2, u3, v1, v2, v3


def _kl_twod_coeffs(y: float, z: float, G: float) -> tuple[float, float, float, float, float, float]:
    """Polynomial coefficients for the 2D planar KL series.

    NASA/JHU TWOD branch.  Three coefficients corrected 2026-12-09 (IBR-42)
    so that every order is irrotational; the ``u3`` constant remains
    unverified.
    """
    y2 = y * y
    y3 = y2 * y
    y4 = y3 * y
    y5 = y4 * y
    y6 = y5 * y
    y7 = y6 * y
    z2 = z * z
    z3 = z2 * z

    u1 = 0.5 * y2 - 1.0 / 6.0 + z
    v1 = y3 / 6.0 - y / 6.0 + y * z
    u2 = (
        (G + 6) * y4 / 18.0
        - (2 * G + 9) * y2 / 18.0
        + (G + 30) / 270.0
        + z * (y2 - 0.5)
        - (2 * G - 3) * z2 / 6.0
    )
    v2 = (
        (22 * G + 75) * y5 / 360.0
        - (5 * G + 21) * y3 / 54.0
        + (34 * G + 195) * y / 1080.0
        + z / 9.0 * ((2 * G + 12) * y3 - (2 * G + 9) * y)
        + y * z2
    )
    u3 = (
        (362 * G * G + 1449 * G + 3177) * y6 / 12960.0
        - (194 * G * G + 837 * G + 1665) * y4 / 2592.0
        + (854 * G * G + 3687 * G + 6759) * y2 / 12960.0
        - (782 * G * G + 5774 * G + 5523) / 272160.0
        + z * (
            (26 * G * G + 27 * G + 237) * y4 / 288.0
            - (26 * G * G + 51 * G + 189) * y2 / 144.0
            + (134 * G * G + 429 * G + 1743) / 4320.0
        )
        + z2 * (-5 * G * y2 / 4.0 + (7 * G - 18) / 36.0)
        + z3 * (2 * G * G - 33 * G + 9) / 72.0
    )
    # v3: z*y^3 sign negative and a factor y on the second z^2 term.
    v3 = (
        (6574 * G * G + 26481 * G + 40059) * y7 / 181440.0
        - (2254 * G * G + 10113 * G + 16479) * y5 / 25920.0
        + (5026 * G * G + 25551 * G + 46377) * y3 / 77760.0
        - (7570 * G * G + 45927 * G + 98757) * y / 544320.0
        + z * (
            (362 * G * G + 1449 * G + 3177) * y5 / 2160.0
            - (194 * G * G + 837 * G + 1665) * y3 / 648.0
            + (854 * G * G + 3687 * G + 6759) * y / 6480.0
        )
        + z2 * (
            (26 * G * G + 27 * G + 237) * y3 / 144.0
            - (26 * G * G + 51 * G + 189) * y / 144.0
        )
        + z3 * (-5 * G * y / 6.0)
    )
    return u1, u2, u3, v1, v2, v3


def mach_from_mstar(m_star: float, gamma: float) -> float:
    """Mach number from the characteristic Mach number ``M* = |u|/a*``.

    ``M^2 = 2 M*^2 / ((g+1) - (g-1) M*^2)`` (Anderson, Modern Compressible
    Flow, Eq. 3.37).  ``M*`` is bounded by ``sqrt((g+1)/(g-1))``.
    """
    g = float(gamma)
    ms2 = float(m_star) ** 2
    den = (g + 1.0) - (g - 1.0) * ms2
    if den <= 0.0:
        raise ValueError(f"M* = {m_star} exceeds the limit sqrt((g+1)/(g-1)) for gamma = {g}")
    return math.sqrt(2.0 * ms2 / den)


def kliegel_levine(
    r_over_Rt: float,
    x_over_Rt: float,
    gamma: float,
    Rc_over_Rt: float,
    geom: str = GEOM_AXI,
) -> TransonicState:
    """Third-order Kliegel-Levine transonic state at ``(r, x)`` near the throat.

    Parameters
    ----------
    r_over_Rt : float
        Radial coordinate normalised by the throat radius.
    x_over_Rt : float
        Axial coordinate normalised by the throat radius.  ``x = 0`` is
        the throat plane; positive ``x`` is downstream.
    gamma : float
        Ratio of specific heats.
    Rc_over_Rt : float
        Throat curvature ratio supplied by the caller; the MOC starting-line
        builder passes its upstream throat radius ratio.
    geom : str
        ``"AXI"`` for axisymmetric flow, ``"TWOD"`` for planar.

    Returns
    -------
    TransonicState
        Local velocity components ``u/a*`` and ``v/a*``, the true Mach
        number (converted from ``M* = sqrt(U^2 + V^2)``; NASA's KLThroat
        reports ``M*`` itself as "mach", line 3168), the flow angle, and
        ``p/p0`` via the local isentropic relation.

    References
    ----------
    * Kliegel, J.R. and Levine, J.N., *Transonic Flow in Small Throat
      Radius of Curvature Nozzles*, AIAA J. 7(7) 1375-1378, 1969.
    * Zucrow & Hoffman, *Gas Dynamics* Vol. 2, Ch. 16 (coefficient table).
    * Östlund 2002, KTH thesis §3 (cross-check).

    Port reference
    --------------
    ``MOC_Grid_BDE/MOC_GridCalc_BDE.cpp::KLThroat`` lines 3103-3178
    (NASA/JHU Three-Dimensional-Nozzle-Design-Code, 2003).
    """
    if Rc_over_Rt <= 0.0:
        raise ValueError("Rc_over_Rt must be positive")
    G = float(gamma)
    y = float(r_over_Rt)

    if geom == GEOM_AXI:
        # NASA Eq. 12 toroidal coordinate (axisymmetric).
        z = float(x_over_Rt) * math.sqrt(2.0 * Rc_over_Rt / (G + 1.0))
        RSP = float(Rc_over_Rt) + 1.0
        u1, u2, u3, v1, v2, v3 = _kl_axi_coeffs(y, z, G)
        U = 1.0 + u1 / RSP + (u1 + u2) / (RSP ** 2) + (u1 + 2 * u2 + u3) / (RSP ** 3)
        V = math.sqrt((G + 1.0) / (2.0 * RSP)) * (
            v1 / RSP
            + (1.5 * v1 + v2) / (RSP ** 2)
            + (15.0 / 8.0 * v1 + 2.5 * v2 + v3) / (RSP ** 3)
        )
    elif geom == GEOM_TWOD:
        z = float(x_over_Rt) * math.sqrt(Rc_over_Rt / (G + 1.0))
        RS = float(Rc_over_Rt)
        u1, u2, u3, v1, v2, v3 = _kl_twod_coeffs(y, z, G)
        U = 1.0 + u1 / RS + u2 / (RS ** 2) + u3 / (RS ** 3)
        V = math.sqrt((G + 1.0) / RS) * (
            v1 / RS + v2 / (RS ** 2) + v3 / (RS ** 3)
        )
    else:
        raise ValueError(f"geom must be {GEOM_AXI!r} or {GEOM_TWOD!r}, got {geom!r}")

    if abs(V) < 1e-5:
        V = 0.0
    theta = math.atan2(V, U)
    if abs(theta) < 1e-5:
        theta = 0.0
    M = mach_from_mstar(math.hypot(U, V), G)

    from lrekit.core.gas_dynamics import isentropic_pressure_ratio

    if M > 1.0:
        p_over_p0 = isentropic_pressure_ratio(M, G)
    else:
        p_over_p0 = isentropic_pressure_ratio(max(M, 1.0 + 1e-9), G)

    return TransonicState(U, V, M, theta, p_over_p0)
