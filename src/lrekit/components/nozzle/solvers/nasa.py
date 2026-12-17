"""
NASA/JHU MOC_Grid_BDE port for Rao optimum-thrust topology.

This module is a stagnation-normalised Python port of the routines in
``Three-Dimensional-Nozzle-Design-Code-master/MOC_Grid_BDE/MOC_GridCalc_BDE.cpp``
that produce the Rao B-D-E topology:

* ``build_kernel`` -- TT' starting line + RRCs along the throat
  expansion arc up to wall angle ``theta_B`` (mirrors
  ``CalcInitialThroatLine`` + ``CalcRRCsAlongArc``).
* ``calc_massflow_along_rrc`` / ``calc_mdot_bd`` -- axisymmetric
  annular trapezoidal mass-flow integration (``CalcMassFlowAndThrustAlongMesh``
  / ``CalcMdotBD``).
* ``nasa_deriv`` / ``nasa_runge_kutta`` -- C++ ``Deriv`` + ``RungeKutta``
  derivative system in radius, used for forward integration of the
  left-running characteristic from point D.
* ``find_point_e`` -- ``FindPointE`` analogue: integrate the C+
  characteristic from D, accumulate annular mass flow, and secant on
  the final radial step so the cumulative mass equals ``mass_BD``.
* ``calc_lrc_de`` -- ``CalcLRCDE`` analogue: outer secant on the axial
  D-location, picking D so the Rao stationarity residual
  ``theta_E - theta_calc(p_E, rho_E, M_E)`` vanishes.
* ``set_theta_b`` -- ``SetThetaB`` analogue: outer secant on the
  initial wall expansion angle.

Units are stagnation-normalised throughout: lengths in metres, M
dimensionless, ``rho/rho0`` and ``V/a0`` for the mass-flux integrand,
``p/p0`` for the thrust integrand. Gas-dimensional factors (``GRAV``,
``144``, ``GASCON/molWt``) cancel from the residual definitions so we
drop them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from lrekit.core.gas_dynamics import (
    isentropic_density_ratio,
    isentropic_pressure_ratio,
    isentropic_temperature_ratio,
    mach_angle,
    mach_from_area_ratio,
    mach_from_prandtl_meyer,
    prandtl_meyer,
    thrust_coefficient,
)
from lrekit.components.nozzle.solvers.moc import (
    CharPoint,
    FlowNode,
    approximate_starting_line,
    solve_axis_point,
    solve_interior_point,
    solve_wall_point,
)


# Rice's JHU/NASA implementation exposes this as the user-controlled
# ``DTHETAB Max`` mesh policy and uses 0.5 degrees as its historical
# default.  Low-level marching APIs use radians; higher-level configuration
# should convert from its unit-explicit ``*_deg`` field exactly once.
DEFAULT_KERNEL_DTHETA_LIMIT_RAD = math.radians(0.5)
# Visible JHU/NASA ``CalcRRCsAlongArc`` terminates when an RRC differs
# from the throat-line mass flow by more than 2 %.  This is a numerical
# implementation diagnostic, not a conservation law or physical limit.
DEFAULT_KERNEL_MASSFLOW_REL_TOL = 0.02

# --- Fixed-end (L, epsilon) shooting: validity and bracket controls (IBR-53) ---
#
# Relative |mass(DE) - mass(BD)| / mass(BD) above which a fixed-end DE trial
# is rejected as not mass-matched.  Numerical-method choice: a complete
# ``find_point_e`` integration closes its final step by bisection to 1e-9
# relative; measured over 1268 complete integrations (gamma 1.4, theta_B
# 15/21/26/29/30.5/33 deg, every BD node and mid-node) the closure is at most
# 9.95e-10, while the 44 truncated ones (max_steps, rk_fail) are short by
# 3.2e-2..1.0 (builds/ibr53/optb/closure_stats.log).  1e-6 sits three decades
# above the first population and four below the second.
FIXED_END_DE_MASS_CLOSURE_REL_TOL = 1.0e-6
# Inner fixed-end D placement is accepted only when the polished exit-radius
# residual |r_E - Re| / Re is at most this.  Numerical-method choice: ten
# times the inner regula-falsi target (1e-7, the NASA C++ FIXEDEND secant
# tolerance kept by this port); a looser D leaves the outer length residual
# evaluated at a wrong E.
FIXED_END_INNER_ACCEPT_REL_TOL = 1.0e-6
# Coarse theta_B scan step [deg] of the bracket-safe fixed-end solve.
# Numerical-method choice: the valid-branch length residual changes by
# 0.01-0.05 per 0.25 deg (builds/ibr53/sweep_g14.json), so a 1-deg grid keeps
# at least two valid samples before the gamma-1.4 branch end (~30-30.75 deg)
# while costing about 25-30 kernel builds per cold solve.
FIXED_END_THETA_B_SCAN_STEP_DEG = 1.0
# Scan limits [deg]: the historical set_theta_b bracket [5, 44] deg.
FIXED_END_THETA_B_MIN_DEG = 5.0
FIXED_END_THETA_B_MAX_DEG = 44.0
# Angle bracket floor [rad] for the Brent polish.  Numerical-method choice:
# below the 1e-7-relative inner noise floor mapped through the measured slope
# d(err)/d(theta_B) ~ 10 per rad, so the floor never limits a tolerance the
# residual can actually reach.
FIXED_END_THETA_B_XTOL_RAD = 1.0e-9
# Golden-section evaluations used to search for a negative length residual
# around the scan minimum when the 1-deg grid shows no sign change (the
# two fixed-end roots merge at the minimum-length fold and can both fall
# between grid points).  Numerical-method choice: 8 steps shrink a 2-deg
# window to 2 * 0.618**8 = 0.043 deg, finer than one kernel row (0.25 deg).
FIXED_END_FOLD_REFINE_EVALS = 8
# Local bracket search (warm start, R2-P6; polish-level re-bracketing,
# R2-P4): first step [deg] and number of doublings.  Numerical-method choice:
# 0.25 deg is one kernel special-row step at the 0.5-deg default mesh, so the
# first probe pair usually straddles the root (the scan-level root moves by
# ~0.02 deg between n_de 48 and 192); 5 doublings reach 0.25 * (2**6 - 1) =
# 15.75 deg, more than the width of any valid branch seen on the chart grid.
FIXED_END_LOCAL_BRACKET_STEP_DEG = 0.25
FIXED_END_LOCAL_BRACKET_MAX_EXPAND = 5
# Valid-region boundary refinement of an infeasibility verdict (IBR-53
# R3-P3 (3)).  When the length residual is still decreasing at the last valid
# probe (the boundary-limited minimum length: Rao 1999, rao1999.pdf PDF p5,
# the boundary "indicates the minimum length limit of optimum nozzles designed
# in the valid region"), the interval between that probe and the first
# invalid probe above it is bisected this many times before the verdict.
# Numerical-method choice: the golden-section verdict leaves the last valid
# probe 0.026-0.043 deg short of the boundary (Opus A round-3 review); three
# halvings bring it within 1/8 of that interval (~0.005 deg), below the
# ~0.02-deg spacing at which the invalid band gains one BD node.
FIXED_END_BOUNDARY_BISECT_EVALS = 3


# ----------------------------------------------------------------------
#  Node / topology dataclasses
# ----------------------------------------------------------------------


@dataclass
class MOCNode:
    """Single MOC grid point in stagnation-normalised state."""

    x: float
    r: float
    M: float
    theta: float
    gamma: float = 1.4

    @property
    def mu(self) -> float:
        return math.asin(1.0 / max(self.M, 1.000001))

    @property
    def T(self) -> float:
        return isentropic_temperature_ratio(self.M, self.gamma)

    @property
    def rho(self) -> float:
        return isentropic_density_ratio(self.M, self.gamma)

    @property
    def p(self) -> float:
        return isentropic_pressure_ratio(self.M, self.gamma)

    @property
    def V(self) -> float:
        return self.M * math.sqrt(self.gamma * self.T)

    @property
    def u(self) -> float:
        return self.V * math.cos(self.theta)

    @property
    def v(self) -> float:
        return self.V * math.sin(self.theta)

    def to_flow_node(self) -> FlowNode:
        return FlowNode(x=float(self.x), r=float(self.r),
                        M=float(self.M), theta=float(self.theta))

    @classmethod
    def from_char_point(cls, cp: CharPoint, gamma: float) -> MOCNode:
        return cls(x=float(cp.x), r=float(cp.r),
                   M=float(cp.M), theta=float(cp.theta), gamma=float(gamma))


@dataclass
class MOCKernel:
    """Stack of RRCs from TT' through the expansion arc up to point B."""

    rrcs: list[list[MOCNode]]
    theta_B: float
    Rt: float
    Rd: float
    gamma: float
    massflow: list[np.ndarray] = field(default_factory=list)
    fallback_used: bool = False
    reached_wall: bool = False
    # How ``theta_B`` was chosen, for honest downstream reporting
    # (J5 de-circularization: ``RaoSolution.theta_N`` echoes this angle
    # under the characteristic formulation).  ``"fixed_end_secant"`` =
    # set_theta_b selected it; theta_b_seed_report records actual convergence;
    # ``"bvp_solved"`` = theta_B was a live unknown of the JAX BVP
    # (RaoSolverConfig.solve_theta_b, J3b-2) and the kernel was
    # re-frozen at the LM-solved angle; ``"frozen_override"`` =
    # RaoSolverConfig.theta_b_freeze_deg; ``"seed_guess"`` = the secant
    # failed/was skipped and the kernel was built at the raw guess
    # angle (chart-flavoured — treat the reported theta_N as
    # low-quality); ``"kernel_build_angle"`` = constructed directly via
    # build_kernel outside the seeding path.
    theta_b_provenance: str = "kernel_build_angle"
    # Appended so the historical positional layout through
    # ``theta_b_provenance`` remains intact. Numerical throat-arc mesh policy
    # used to build ``rrcs`` (radians); this is provenance, not a Rao
    # shock/smoothness criterion.
    dtheta_limit_rad: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD
    # Relative RRC/throat mass-flow diagnostic used during the march.
    massflow_rel_tol: float = DEFAULT_KERNEL_MASSFLOW_REL_TOL
    max_rrcs: int = 500
    theta_b_seed_report: dict | None = None

    @property
    def bd(self) -> list[MOCNode]:
        return self.rrcs[-1]

    @property
    def B(self) -> MOCNode:
        return self.bd[0]


@dataclass(frozen=True)
class RaoTopology:
    """Explicit B-D-E topology for a Rao optimum-thrust contour."""

    B: FlowNode
    BD: tuple[FlowNode, ...]
    D: FlowNode
    DE: tuple[FlowNode, ...]
    E: FlowNode
    d_fraction: float
    mass_BD: float
    mass_DE: float
    thrust_coefficient: float
    theta_control: float
    theta_B: float
    rao_stationarity_residual: float
    # IBR-53: fixed-end D-walk diagnostics (invalid-node count, bracket,
    # final DE mass closure and dR>0 margin).  Excluded from equality/hash.
    walk_diagnostics: dict | None = field(default=None, compare=False)


@dataclass(frozen=True)
class BDERegion:
    """Rows produced by the post-kernel BFE port slice.

    ``rows`` keeps the raw B-to-DE ``CalcBDERegion`` seed strip.
    ``grid_rows`` is the physical B-D-E strip after wall cropping and ends
    on DE; it deliberately excludes the auxiliary DE-to-axis continuation.
    ``full_grid_rows`` retains only the valid prefix of that auxiliary
    continuation for diagnostics.  If it approaches a downstream caustic,
    the prefix terminates before the first zero/reversed cell.
    """

    rows: tuple[tuple[FlowNode, ...], ...]
    iD: int
    grid_rows: tuple[tuple[FlowNode, ...], ...] = ()
    full_grid_rows: tuple[tuple[FlowNode, ...], ...] = ()
    wall_contour: tuple[FlowNode, ...] = ()
    # ``complete_remaining_mesh`` is True when every remaining-mesh row was
    # built and terminated on the axis (r == 0) — i.e. the march ran to
    # completion.  It is independent of negative-r truncation, which is a
    # normal near-axis event (see ``negative_r_truncated_rows``); a completed
    # mesh may still contain axis-truncated rows.
    complete_remaining_mesh: bool = False
    wall_contour_complete: bool = False
    # Number of CalcRemainingMesh rows that terminated early because the
    # interior unit process produced a negative-radius point.  NASA's source
    # closes such rows at the axis and continues, so this is a diagnostic
    # count, not a failure: it lets audits distinguish "ran to completion"
    # from "ran to completion but some rows were axis-truncated".
    negative_r_truncated_rows: int = 0
    # Rows whose downstream continuation approached a characteristic
    # caustic: the next quadrilateral would have zero or reversed
    # orientation.  The invalid point is discarded and the still-valid row
    # is closed with the regular axis unit process.  This protects the
    # construction mesh without changing the upstream B-D-E seed strip used
    # to locate the wall.
    topology_truncated_rows: int = 0
    # IBR-53 S8 stage 4: number of centred compression-fan rows inserted at
    # D' for a ``d_closure="def_rao1999"`` topology with a nonzero jump
    # (rows 0..def_fan_rows-1 of ``rows``/``grid_rows`` all start at D').
    # 0 for every valid-region topology.
    def_fan_rows: int = 0
    # IBR-53 round 3 (S12 a): the factor the D'-E cumulative masses of the
    # wall crop were scaled by to close on the BD mass (calc_bde_region
    # ``def_close_de_mass``); 1.0 when not applied.
    de_mass_closure_scale: float = 1.0


@dataclass(frozen=True)
class RaoSourceContour:
    """Visible-source NASA/JHU contour construction artifact.

    This is the source-port path through the stages currently available in
    this module: kernel march, D/DE construction, BDE remaining mesh, and wall
    contour extraction.  It intentionally reports length/exit closure as a
    diagnostic because ``SetThetaB``/``CropNozzleToLength`` are not yet
    canonical in Python.
    """

    kernel: MOCKernel
    topology: RaoTopology
    bfe: BDERegion
    wall: tuple[FlowNode, ...]
    wall_export: np.ndarray
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FullControlSurfaceResult:
    """Thrust audit for Rao's complete ``C-D-E`` control surface.

    ``DE`` alone carries only the mass selected between B and D.  Rao's
    momentum balance (1958, eqs. 1--2 and fig. 1) is written on the complete
    surface from the symmetry-axis point C, through D, to the wall point E.
    ``CD`` is recovered from the actual kernel connectivity; no mass-fraction
    scaling of an ideal thrust coefficient is used.
    """

    CD: tuple[FlowNode, ...]
    CDE: tuple[FlowNode, ...]
    cf_cd: float
    cf_de: float
    cf_cde: float
    mass_flux_cd: float
    mass_flux_de: float
    mass_flux_cde: float
    kernel_throat_mass_flux: float
    mass_residual_rel: float
    d_projection_distance: float
    d_state_mach_jump: float
    d_state_theta_jump: float
    d_projection_tol_over_rt: float
    d_mach_jump_tol: float
    d_theta_jump_tol: float
    mass_residual_rel_tol: float
    complete: bool


FULL_CONTROL_D_PROJECTION_TOL_OVER_RT = 5.0e-3
FULL_CONTROL_D_MACH_JUMP_TOL = 2.0e-2
FULL_CONTROL_D_THETA_JUMP_TOL = math.radians(0.5)
FULL_CONTROL_MASS_RESIDUAL_REL_TOL = 2.0e-2


# ----------------------------------------------------------------------
#  Throat-arc wall (downstream curvature)
# ----------------------------------------------------------------------


class ArcWall:
    """Downstream throat arc covering ``theta=0`` to ``theta_max``.

    Mirrors the wall used by NASA ``CalcArcWallPoint``: a circular arc
    centred at ``(0, Rt + Rd)`` with radius ``Rd``, parametrised so the
    flow angle ``theta`` equals the arc angle measured from the throat.
    """

    def __init__(self, Rt: float, Rd: float, theta_max: float):
        if Rt <= 0.0 or Rd <= 0.0:
            raise ValueError("Rt and Rd must be positive")
        if theta_max <= 0.0:
            raise ValueError("theta_max must be positive")
        self.Rt = float(Rt)
        self.Rd = float(Rd)
        self.theta_max = float(theta_max)
        self.x_start = 0.0
        self.x_end = float(Rd * math.sin(theta_max))
        self.r_start = float(Rt)
        self.r_end = float(Rt + Rd * (1.0 - math.cos(theta_max)))

    def r(self, x: float) -> float:
        x_clamped = max(min(float(x), self.x_end), -1e-12)
        inside = self.Rd * self.Rd - x_clamped * x_clamped
        return float((self.Rt + self.Rd) - math.sqrt(max(inside, 0.0)))

    def dr_dx(self, x: float) -> float:
        x_clamped = max(min(float(x), self.x_end), -1e-12)
        inside = self.Rd * self.Rd - x_clamped * x_clamped
        denom = math.sqrt(max(inside, 1e-24))
        return float(x_clamped / denom)

    def theta(self, x: float) -> float:
        return math.atan(self.dr_dx(x))

    def intersect_char(self, x0: float, r0: float, char_slope: float,
                       tol: float = 1e-12, max_iter: int = 40) -> tuple[float, float]:
        x_guess = float(x0) + 0.05 * max(self.x_end - x0, 1e-9)
        x_guess = min(max(x_guess, self.x_start), self.x_end)
        for _ in range(max_iter):
            r_char = r0 + char_slope * (x_guess - x0)
            r_wall = self.r(x_guess)
            f = r_char - r_wall
            df = char_slope - self.dr_dx(x_guess)
            if abs(df) < 1e-15:
                break
            dx = -f / df
            x_guess = min(max(x_guess + dx, self.x_start), self.x_end)
            if abs(dx) < tol:
                break
        return float(x_guess), float(self.r(x_guess))


# ----------------------------------------------------------------------
#  Kernel construction
# ----------------------------------------------------------------------


def _char_point_from_node(node: MOCNode, gamma: float) -> CharPoint:
    """Promote an MOCNode to a CharPoint with PM compatibilities populated."""
    nu = prandtl_meyer(max(node.M, 1.000001), gamma)
    mu = mach_angle(max(node.M, 1.000001))
    return CharPoint(
        x=float(node.x), r=float(node.r),
        theta=float(node.theta), M=float(max(node.M, 1.000001)),
        nu=float(nu), mu=float(mu),
        compat_plus=float(node.theta + nu),
        compat_minus=float(node.theta - nu),
    )


def _hall_throat_line(
    Rt: float, Rd: float, gamma: float, n_points: int,
) -> list[CharPoint]:
    """
    NASA ``CalcInitialThroatLine`` analogue (C++ line 2805).

    Vertical TT' at the throat plane (x = 0).  Axis at r = 0 with the
    Hall transonic Mach perturbation evaluated at z = x*sqrt((gamma+1)/(2*Rd))
    = 0.  Points are wall-first (``i = 0`` is the wall, ``i = n`` the axis)
    matching NASA's storage order.
    """
    rho_c = Rd / Rt
    rp1 = rho_c + 1.0
    g = gamma
    points: list[CharPoint] = []
    for i in range(n_points):
        # NASA distributes points sin(pi/2 (n-i)/n)^1.5 between wall (i=0) and
        # axis (i=n) for sharper resolution near the wall.
        r_over_rt = math.sin(0.5 * math.pi * (n_points - 1 - i) / max(n_points - 1, 1)) ** 1.5
        r = float(r_over_rt * Rt)
        # Hall series at z = 0, axisymmetric (type = 1 in NASA), keep terms
        # through third order in 1/(R+1).  See CalcHallLine (line 2905).
        y = float(r_over_rt)
        u1 = 0.5 * y * y - 0.25
        v1 = 0.25 * y * y * y - 0.25 * y
        u2 = ((2 * g + 9) / 24 * y ** 4
              - (4 * g + 15) / 24 * y * y
              + (10 * g + 57) / 288)
        v2 = ((g + 3) / 9 * y ** 5
              - (20 * g + 63) / 96 * y ** 3
              + (28 * g + 93) / 288 * y)
        u3 = ((556 * g * g + 1737 * g + 3069) / 10368 * y ** 6
              - (388 * g * g + 1161 * g + 1881) / 2304 * y ** 4
              + (304 * g * g + 831 * g + 1242) / 1728 * y * y
              - (2708 * g * g + 7839 * g + 14211) / 82944)
        v3 = ((6836 * g * g + 23031 * g + 30627) / 82944 * y ** 7
              - (3380 * g * g + 11391 * g + 15291) / 13824 * y ** 5
              + (3424 * g * g + 11271 * g + 15228) / 13824 * y ** 3
              - (7100 * g * g + 22311 * g + 30249) / 82944 * y)
        u = 1.0 + u1 / rp1 + (u2 + u1) / (rp1 * rp1) + (u3 + 2 * u2 + u1) / (rp1 ** 3)
        # axisymmetric multiplier on v (NASA uses (1+type) = 2 for AXI).
        v_pref = math.sqrt((g + 1.0) / (2.0 * rp1))
        v = v_pref * (v1 / rp1 + (v2 + 1.5 * v1) / (rp1 * rp1)
                      + (v3 + 2.5 * v2 + (15.0 / 8.0) * v1) / (rp1 ** 3))
        q = math.sqrt(u * u + v * v)
        radical = (g + 1.0) / 2.0 - (g - 1.0) / 2.0 * q * q
        if radical <= 0.0:
            radical = 1e-9
        M = q * math.sqrt(radical)
        if M < 1.0 + 1e-4:
            M = 1.0 + 1e-4
        theta = math.atan2(v, u)
        if abs(theta) < 1e-6:
            theta = 1e-6 if r > 0 else 0.0
        nu = prandtl_meyer(M, g)
        mu = mach_angle(M)
        pt = CharPoint(
            x=0.0, r=r, theta=theta, M=M,
            nu=nu, mu=mu,
            compat_plus=theta + nu,
            compat_minus=theta - nu,
        )
        points.append(pt)
    return points


class RaoKernelError(RuntimeError):
    """Raised when the NASA-style RRC march cannot build a valid kernel."""


class IncompleteKernelError(RaoKernelError):
    """A partial kernel cannot supply the prescribed B-D boundary."""

    def __init__(self, kernel: MOCKernel, max_rrcs: int, context: str):
        self.kernel = kernel
        self.max_rrcs = int(max_rrcs)
        self.row_count = len(kernel.rrcs)
        self.reason = (
            "fallback_kernel" if kernel.fallback_used else
            "row_budget_exhausted" if self.row_count >= max_rrcs + 1 else
            "march_stopped_before_wall"
        )
        super().__init__(
            f"{context}: incomplete kernel ({self.reason}; "
            f"rows={self.row_count}, max_rrcs={max_rrcs}, "
            f"requested theta_B={math.degrees(kernel.theta_B):.8g} deg)"
        )


def _validated_kernel_row_budget(value, *, name: str = "kernel_max_rrcs") -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive integer") from exc
    if not math.isfinite(numeric) or numeric <= 0.0 or not numeric.is_integer():
        raise ValueError(f"{name} must be a finite positive integer")
    return int(numeric)


def _require_complete_kernel(kernel: MOCKernel, max_rrcs: int, context: str) -> None:
    if not kernel.reached_wall or kernel.fallback_used:
        raise IncompleteKernelError(kernel, max_rrcs, context)


class ThetaBTooLow(RaoKernelError):
    """NASA ``SEC_FAIL_LOW``: the theta_B kernel cannot satisfy the inner
    D/E condition from below — the outer SetThetaB loop should raise
    theta_B (C++ MOC_GridCalc_BDE.cpp lines 359-420)."""


class ThetaBTooHigh(RaoKernelError):
    """NASA ``SEC_FAIL_HIGH``: the inner D/E condition overshoots even at
    the wall end of BD — the outer SetThetaB loop should lower theta_B."""


class FixedEndInvalidRegion(RaoKernelError):
    """The fixed-end exit radius is crossed only inside Rao's invalid band.

    The D walk found valid trials short of ``r_E`` near B and valid trials
    beyond ``r_E`` deeper along BD, but every BD node between them gives a
    DE that is not mass-matched or stops advancing in radius.  Rao, Beck and
    Booth (AIAA 99-2584, rao1999.pdf PDF page 4): "when the simultaneous
    solution of Eqs. (2) and (3) does not yield a positive radial increment
    dR further computations are not possible (i.e, point D is in the invalid
    region)."  The outer theta_B solve treats this as an invalid sample,
    never as a sign of the length residual.

    ``physical`` (round-4 review) is True only with positive evidence that
    the separating nodes are Rao-invalid -- at least one of them has a DE
    trial classified ``physical`` by :func:`fixed_end_de_trial_validity`
    (``b - c <= 0`` at D or along DE, or ``dR`` vanishing).  A gap made only
    of numerically truncated trials is not evidence of Rao's invalid region,
    and an infeasibility verdict must not rest on it.  The same class (with
    ``evidence["all_nodes_invalid"]``) is raised when no BD node at all gives
    a valid DE trial: that carries no length-sign information, unlike
    :class:`ThetaBTooLow` (valid trials that all fall short of ``r_E``).
    """

    def __init__(self, message: str = "", *, physical: bool = False,
                 evidence: dict | None = None):
        super().__init__(message)
        self.physical = bool(physical)
        self.evidence = dict(evidence or {})


class FixedEndInnerNotConverged(RaoKernelError):
    """The inner D placement did not close ``r_E`` to the accept tolerance."""


class FixedEndLengthInfeasible(RaoKernelError):
    """No theta_B on the validated smooth branch closes the target length.

    The fixed-end length residual ``(x_E - L)/L`` stays positive over every
    valid theta_B sample (and over a golden-section refinement around its
    minimum).  The requested length is below the minimum length reachable
    on the valid-region branch of this discrete kernel/DE model.  Rao, Beck
    and Booth (rao1999.pdf PDF page 5): the boundary of the valid region
    "indicates the minimum length limit of optimum nozzles designed in the
    valid region".  ``evidence`` carries the scan; ``evidence["verdict"]``
    is ``"valid_region_boundary"`` (the minimum sits where the branch ends
    at a :class:`FixedEndInvalidRegion` probe with ``b - c <= 0`` evidence)
    or ``"interior_minimum"`` (valid probes on both sides of the minimum).
    A minimum at a branch end without that physical evidence raises
    :class:`FixedEndBranchEndUnresolved` instead (round-4 review).
    """

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


class FixedEndBranchEndUnresolved(RaoKernelError):
    """The length residual is still falling where the valid theta_B branch
    ends, but the branch end is not Rao's valid-region boundary (round-4
    review).

    :class:`FixedEndLengthInfeasible` asserts physics (no fixed-end root on
    the valid branch); it is raised only when the probe ending the branch
    is :class:`FixedEndInvalidRegion` with physical evidence (``b - c <= 0``
    at D or along DE; rao1999.pdf PDF p4).  When the first non-valid probe
    above the minimum is a numerical failure instead (inner D placement not
    converged, kernel march stopped before the wall, D downstream of the
    exit, a gap of truncated DE trials, the scan limit), a root beyond it
    cannot be excluded, so the verdict is "unresolved (numerical)".
    ``evidence`` carries the same scan record as the infeasibility verdict.
    """

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


def _push_throat_point_to_supersonic(
    r_target: float,
    x_initial: float,
    Rt: float,
    Rd: float,
    gamma: float,
    M_min: float = 1.05,
    max_bracket_doublings: int = 50,
    max_bisect_iter: int = 40,
):
    """Walk a TT' point downstream in x at fixed r until M ≥ M_min.

    Implements the per-point downstream-step iteration NASA uses in
    ``CalcInitialThroatLine`` (C++ lines 2853-2864) — adapted for the
    tight-throat (``Rc/Rt < 1.5``) case where the throat plane has a
    substantial subsonic region near the axis.  NASA's original loop
    handles the *overshoot* case (``mach > 1.5``) by halving the
    x-step; this implementation also handles the *subsonic* case
    (``mach < M_min``) by extending the x-step.

    Algorithm:

    1. Evaluate KL at ``(x_initial, r_target)``.  If supersonic enough
       (``M >= M_min``), return immediately.
    2. Otherwise bracket the ``M = M_min`` crossing by walking x
       forward with a doubling step size.
    3. Bisect within the bracket to land on ``M_min`` within tolerance.

    Returns ``(x_final, kl_state_final)``.
    """
    from lrekit.components.nozzle.solvers.transonic import GEOM_AXI, kliegel_levine

    y = float(r_target / Rt)
    Rc_ratio = float(Rd / Rt)
    state0 = kliegel_levine(y, float(x_initial / Rt), gamma, Rc_ratio, GEOM_AXI)
    if state0.M >= M_min:
        return float(x_initial), state0

    # Bracket the M_min crossing.
    x_lo = float(x_initial)
    x_hi = x_lo + 0.005 * Rt
    state_hi = kliegel_levine(y, x_hi / Rt, gamma, Rc_ratio, GEOM_AXI)
    doublings = 0
    while state_hi.M < M_min and doublings < max_bracket_doublings:
        x_lo = x_hi
        dx = x_hi - x_lo if x_hi != x_lo else 0.005 * Rt
        x_hi = x_hi + max(dx, 0.005 * Rt) * 2.0
        state_hi = kliegel_levine(y, x_hi / Rt, gamma, Rc_ratio, GEOM_AXI)
        doublings += 1

    if state_hi.M < M_min:
        # Couldn't bracket; return the furthest-forward state we have.
        return float(x_hi), state_hi

    # Bisect the (x_lo, x_hi) bracket.
    for _ in range(max_bisect_iter):
        x_mid = 0.5 * (x_lo + x_hi)
        state_mid = kliegel_levine(y, x_mid / Rt, gamma, Rc_ratio, GEOM_AXI)
        if state_mid.M < M_min:
            x_lo = x_mid
        else:
            x_hi = x_mid
        if (x_hi - x_lo) < 1e-7 * Rt:
            break
    state_final = kliegel_levine(y, x_hi / Rt, gamma, Rc_ratio, GEOM_AXI)
    return float(x_hi), state_final


def _visible_source_kl_throat(
    r_over_Rt: float,
    x_over_Rt: float,
    gamma: float,
    Rc_over_Rt: float,
) -> tuple[float, float]:
    """Literal visible-source ``KLThroat`` AXI branch.

    This intentionally preserves the checked-in C++ coefficients and typos in
    ``MOC_GridCalc_BDE.cpp`` instead of using
    :mod:`raosim.transonic_kernel`'s mathematically corrected KL evaluator.
    It is used only by the explicit ``nasa_visible_kliegel_levine`` starting
    line mode so source-faithful row-march work can be separated from the
    corrected KL kernel.
    """
    y = float(r_over_Rt)
    x = float(x_over_Rt)
    G = float(gamma)
    RS = float(Rc_over_Rt)
    z = x * math.sqrt(2.0 * RS / (G + 1.0))
    RSP = RS + 1.0
    u1 = y * y / 2.0 - 0.25 + z
    v1 = y * y * y / 4.0 - y / 4.0 + y * z
    u2 = (
        (2 * G + 9) * y ** 4 / 24.0
        - (4 * G + 15) * y * y / 24.0
        + (10 * G + 57) / 288.0
        + z * (y * y - 0.0)  # C++ ``z*(y*y - 5/8)``: INTEGER division, 5/8 == 0.
        #                      The explicit compatibility mode reproduces the
        #                      checked-in outputs_M3.5Perf with the term dropped;
        #                      transcribing it as 0.625 made this source-visible
        #                      port diverge from the overlay (TT' axis M 1.293
        #                      vs the fixture's 1.500)
        #                      and broke the RRC march that consumes the line.
        #                      Hall/Kliegel-Levine theory *does* carry y^2-5/8
        #                      (Hall 1962 u2; Zucrow & Hoffman V2 Ch.16) — the
        #                      mathematically corrected term lives in
        #                      lrekit.components.nozzle.solvers.transonic.kliegel_levine.  This
        #                      function's contract is binary fidelity, not
        #                      theory fidelity.
        - (2 * G - 3) * z * z / 6.0
    )
    v2 = (
        (G + 3) * y ** 5 / 9.0
        - (20 * G + 63) * y ** 3 / 96.0
        + (28 * G + 93) * y / 288.0
        + z * ((2 * G + 9) * y ** 3 / 6.0 - (4 * G + 15) * y / 12.0)
        + y * z * z
    )
    u3 = (
        (556 * G * G + 1737 * G + 3069) * y ** 6 / 10368.0
        - (388 * G * G + 1161 * G + 1881) * y ** 4 / 2304.0
        + (304 * G * G + 831 * G + 1242) * y * y / 1728.0
        - (2708 * G * G + 7839 * G + 14211) / 82944.0
        + z * (
            (52 * G * G + 51 * G + 327) * y ** 4 / 34.0
            - (52 * G * G + 75 * G + 279) * y * y / 192.0
            + (92 * G * G + 180 * G + 639) / 1152.0
        )
        + z * z * (-(7 * G - 3) * y * y / 8.0 + (13 * G - 27) / 48.0)
        + (4 * G * G - 57 * G + 27) * z ** 3 / 144.0
    )
    v3 = (
        (6836 * G * G + 23031 * G + 30627) * y ** 7 / 82944.0
        - (3380 * G * G + 11391 * G + 15291) * y ** 5 / 13824.0
        + (3424 * G * G + 11271 * G + 15228) * y ** 3 / 13824.0
        - (7100 * G * G + 22311 * G + 30249) * y / 82944.0
        + z
        * (
            (556 * G * G + 1737 * G + 3069) * y ** 5 / 1728.0
            * (388 * G * G + 1161 * G + 1181) * y * y / 576.0
            + (304 * G * G + 831 * G + 1242) * y / 864.0
        )
        + z * z * (
            (52 * G * G + 51 * G + 327) * y ** 3 / 192.0
            - (52 * G * G + 75 * G + 279) * y / 192.0
        )
        - z ** 3 * (7 * G - 3) * y / 12.0
    )
    U = 1.0 + u1 / RSP + (u1 + u2) / (RSP * RSP) + (u1 + 2.0 * u2 + u3) / (RSP ** 3)
    V = math.sqrt((G + 1.0) / (2.0 * RSP)) * (
        v1 / RSP
        + (1.5 * v1 + v2) / (RSP * RSP)
        + (15.0 / 8.0 * v1 + 2.5 * v2 + v3) / (RSP ** 3)
    )
    if abs(V) < 1e-5:
        V = 0.0
    theta = math.atan2(V, U)
    if abs(theta) < 1e-5:
        theta = 0.0
    return math.hypot(U, V), theta


def _make_throat_initial_line(
    Rt: float, Rd: float, theta_B: float, gamma: float, n_points: int,
    starting_line_method: str,
    M_min: float = 1.05,
) -> list[CharPoint]:
    """TT' starting line with NASA per-point downstream-step iteration.

    .. important:: ``Rd`` here is the radius of curvature the transonic
       (Kliegel-Levine / Sauer) series is evaluated with.  Physically this
       is the **upstream** wall radius of curvature: the C++ original
       passes ``rUp`` ("rUp: upstream throat radius",
       ``CalcInitialThroatLine`` line 2805) into ``KLThroat``, and the
       Hall/Kliegel-Levine expansions are derived for the convergent-side
       curvature (Hall 1962; Kliegel & Levine 1969; Zucrow & Hoffman V2
       Ch.16).  Callers that march a *downstream* arc afterwards (e.g.
       :func:`build_kernel`) must pass the upstream radius here and keep
       the downstream radius for the arc — see ``build_kernel(Ru=...)``.

    Port of :func:`MOC_GridCalc::CalcInitialThroatLine`
    (NASA C++ lines 2805-2900) including the per-point Mach-control
    loop at lines 2853-2864.  NASA distributes radii by
    ``r/Rt = sin(pi/2 * (n-i)/n) ** 1.5`` (wall-first) and seeds each
    successive ``x[i]`` from the previous point's RRC slope
    (``dr/dx = tan(theta - mu)``).  For tight-throat geometries the
    naive ``x[i]`` puts the point in the throat's subsonic region; in
    that case :func:`_push_throat_point_to_supersonic` walks the point
    downstream at fixed ``r`` until KL gives ``M >= M_min``.  This
    guarantees the resulting TT' is everywhere-supersonic so the
    downstream MOC row march (``solve_interior_point`` /
    ``solve_wall_point``) can advance — closing the gap NASA's
    original algorithm leaves at very tight ``Rc/Rt``.

    Points are returned axis-first (index 0 = axis, index ``n_points-1``
    = wall) to match the rest of the codebase's MOC unit-process
    conventions.
    """
    from lrekit.components.nozzle.solvers.transonic import GEOM_AXI, kliegel_levine

    # Build wall-first, then reverse to axis-first at the end.
    n = max(n_points - 1, 1)
    wall_first: list[tuple[float, float, float, float]] = []  # (x, r, M, theta)

    for i in range(0, n_points):
        # NASA's sinusoidal radial distribution: r=Rt at i=0 (wall),
        # r→0 at i=n_points-1 (axis), bunched toward the wall.
        r_over_Rt = math.sin(0.5 * math.pi * (n - i) / n) ** 1.5
        r = float(r_over_Rt * Rt)

        # Initial x-guess from the previous point's RRC slope
        # (drdx = tan(theta - mu)).  i=0 is the throat-plane wall point
        # (x=0 by definition).
        if i == 0:
            x_init = 0.0
        else:
            x_prev, r_prev, M_prev, theta_prev = wall_first[i - 1]
            mu_prev = math.asin(1.0 / max(M_prev, 1.000001))
            slope_drdx = math.tan(theta_prev - mu_prev)
            if abs(slope_drdx) > 1e-12:
                x_init = x_prev + (r - r_prev) / slope_drdx
            else:
                x_init = x_prev
            x_init = max(x_init, x_prev)  # never step backward

        if starting_line_method in {
            "nasa_visible_kliegel_levine",
            "source_visible_kliegel_levine",
        }:
            mach_trial = 2.0
            x_final = x_init
            if i == 0:
                M, theta = _visible_source_kl_throat(
                    r_over_Rt, 0.0, gamma, Rd / Rt,
                )
            else:
                # Literal NASA loop: enter with mach=2 and double drdx until
                # the KL point is no longer above the arbitrary M=1.5 cap.
                x_prev, r_prev, M_prev, theta_prev = wall_first[i - 1]
                mu_prev = math.asin(1.0 / max(M_prev, 1.000001))
                drdx = math.tan(theta_prev - mu_prev)
                if abs(drdx) < 1e-14:
                    drdx = -1e-14
                M = mach_trial
                theta = 0.0
                while M > 1.5:
                    x_final = x_prev + (r - r_prev) / drdx
                    M, theta = _visible_source_kl_throat(
                        r_over_Rt, x_final / Rt, gamma, Rd / Rt,
                    )
                    drdx *= 2.0
        elif starting_line_method == "kliegel_levine":
            # Apply per-point downstream-step iteration so every TT'
            # point lands at M >= M_min.
            x_final, state = _push_throat_point_to_supersonic(
                r_target=r, x_initial=x_init, Rt=Rt, Rd=Rd,
                gamma=gamma, M_min=M_min,
            )
            M = max(state.M, 1.0 + 1e-4)
            theta = state.theta
        elif starting_line_method == "sauer_modified":
            # Legacy Sauer leading-order: subsonic-axis is not pushed.
            rho_c = Rd / Rt
            xi = r_over_Rt - 1.0
            a1 = math.sqrt(2.0 / ((gamma + 1.0) * rho_c))
            a2 = (gamma + 1.0) / (12.0 * rho_c)
            M = max(1.0 + a1 * xi + a2 * xi * xi, 1.0 + 1e-4)
            theta = 0.0
            x_final = x_init
        else:
            raise ValueError(
                "starting_line_method must be one of 'kliegel_levine', "
                "'nasa_visible_kliegel_levine', 'source_visible_kliegel_levine' "
                f"or 'sauer_modified'; got {starting_line_method!r} (the "
                "previous silent fallback produced a flat M=1.001 line)"
            )
        wall_first.append((x_final, r, M, theta))

    # Reverse to axis-first ordering for downstream solve_* unit processes.
    pts: list[CharPoint] = []
    for x_val, r_val, M_val, theta_val in reversed(wall_first):
        nu = prandtl_meyer(M_val, gamma)
        mu = mach_angle(M_val)
        pts.append(CharPoint(
            x=x_val, r=r_val, theta=theta_val, M=M_val,
            nu=nu, mu=mu,
            compat_plus=theta_val + nu,
            compat_minus=theta_val - nu,
        ))
    return pts


# ---------------------------------------------------------------------
#  NASA dθ-form helpers (C++ lines 2957-3050)
#  Used by calc_arc_wall_point and the unit-process row march.
# ---------------------------------------------------------------------


def _nasa_mm(mach: float) -> float:
    """``MM(mach) = sqrt(mach² − 1)`` (NASA C++ line 3046)."""
    return math.sqrt(max(mach * mach - 1.0, 0.0))


def _nasa_calc_A(mach: float, g: float) -> float:
    """First term of the dθ equation, Rao Eq. 15 (NASA C++ line 2966).

    ``A = MM(mach) / (mach * (1 + (γ−1)/2 · mach²))``
    """
    return _nasa_mm(mach) / (mach * (1.0 + (g - 1.0) / 2.0 * mach * mach))


def _nasa_calc_B(mach: float, theta: float, r: float) -> float:
    """Second term of the dθ LRC equation (z-form) — NASA C++ line 2975.

    ``B = 1 / (r · (MM(mach) / tan(theta) − 1))`` when r != 0; 0 otherwise.
    """
    if r == 0.0:
        return 0.0
    if abs(theta) < 1e-9:
        return 0.0
    denom = r * (_nasa_mm(mach) / math.tan(theta) - 1.0)
    if abs(denom) < 1e-12:
        return 0.0
    return 1.0 / denom


def _nasa_calc_R(mach: float, theta: float, r: float) -> float:
    """Second term of the dθ LRC equation (r-form) — NASA C++ line 2997.

    ``R = 1 / (r · (MM(mach) + 1/tan(theta)))`` when r != 0; 0 otherwise.
    """
    if r == 0.0:
        return 0.0
    if abs(theta) < 1e-9:
        return 0.0
    denom = r * (_nasa_mm(mach) + 1.0 / math.tan(theta))
    if abs(denom) < 1e-12:
        return 0.0
    return 1.0 / denom


def _nasa_calc_b(mach: float, theta: float, r: float) -> float:
    """Second term of the dθ RRC equation (z-form) — NASA C++ line 2986."""
    if r == 0.0:
        return 0.0
    if abs(theta) < 1e-9:
        return 0.0
    denom = r * (_nasa_mm(mach) / math.tan(theta) + 1.0)
    if abs(denom) < 1e-12:
        return 0.0
    return 1.0 / denom


def _nasa_calc_R_star(mach: float, theta: float, r: float) -> float:
    """Second term of the dθ RRC equation (r-form) — NASA C++ line 3008."""
    if r == 0.0:
        return 0.0
    if abs(theta) < 1e-9:
        return 0.0
    denom = r * (_nasa_mm(mach) - 1.0 / math.tan(theta))
    if abs(denom) < 1e-12:
        return 0.0
    return 1.0 / denom


def _nasa_l_dy_dx(theta: float, mu: float) -> float:
    """LRC slope ``tan(theta + mu)`` — NASA C++ line 3019."""
    return math.tan(theta + mu)


def _nasa_r_dy_dx(theta: float, mu: float) -> float:
    """RRC slope ``tan(theta - mu)`` — NASA C++ line 3028."""
    return math.tan(theta - mu)


def _nasa_tan_avg(x: float, y: float) -> float:
    """Tangent averaging — NASA C++ line 3037.

    ``TanAvg(x, y) = tan(0.5 · (atan(x) + atan(y)))``
    """
    return math.tan(0.5 * (math.atan(x) + math.atan(y)))


def _char_point_from_values(
    x: float,
    r: float,
    theta: float,
    mach: float,
    gamma: float,
) -> CharPoint:
    mach = float(max(mach, 1.000001))
    theta = float(theta)
    nu = prandtl_meyer(mach, gamma)
    mu = mach_angle(mach)
    return CharPoint(
        x=float(x),
        r=float(r),
        theta=theta,
        M=mach,
        nu=float(nu),
        mu=float(mu),
        compat_plus=float(theta + nu),
        compat_minus=float(theta - nu),
    )


def calc_arc_wall_point(
    prev_axis_first: list[CharPoint],
    arc: ArcWall,
    gamma: float,
    *,
    conv_tol: float = 1e-8,
    max_iter: int = 50,
) -> tuple[float, float, float, float] | None:
    """
    NASA ``CalcArcWallPoint`` port (C++ lines 835-948).

    Finds the next wall point on the downstream throat arc given the
    previous RRC (axis-first).  Returns ``(x, r, theta, mach)`` for the
    new wall point or ``None`` if the iteration fails / overruns.

    NASA's approach differs from :func:`moc.solve_wall_point`:

    * **Geometry is arc-locked**: ``r = Rt + Rd·(1 − cos(arctan(x/Rd_radius)))``
      and ``theta = arcsin(x/Rd_radius)`` are computed from arc geometry.
      The free variable is x.
    * **Mach is updated via the dθ-form compatibility** (Anderson
      Eq. 11, Rao Eq. 15) rather than the PM ``θ + ν`` invariant.  At
      a sharp arc turn the PM form can produce ``ν < 0`` (clipping
      M → 1); the dθ form computes the M increment directly via
      ``M = M_parent + (θ_new − θ_parent + 0.5·T) / (0.5·(A_parent + A_new))``,
      which stays well-conditioned for tight arcs.

    The "point of influence" for the new wall point is the previous
    RRC's *next-to-wall* node (``prev_axis_first[-2]`` — NASA's
    ``[1][j-1]``).  The previous wall point (``prev_axis_first[-1]``,
    NASA's ``[0][j-1]``) is used only as the starting (x, r) for the
    iteration.

    Notes
    -----
    The arc's centre is at ``(0, Rt + Rd_radius)`` and the wall radius
    measured from that centre is ``Rd_radius`` (= ``arc.Rd``).  NASA
    uses ``rad`` for that radius and ``1`` for ``Rt`` in their
    normalised-to-throat-radius units; this port keeps the actual
    metres values.
    """
    if len(prev_axis_first) < 2:
        return None
    Rt = arc.Rt
    Rd = arc.Rd
    # Point 1 — next-to-wall on previous RRC (NASA's [1][j-1]).
    p1 = prev_axis_first[-2]
    # Previous wall point (NASA's [0][j-1]) is the iteration starting (x, r).
    p_prev_wall = prev_axis_first[-1]

    M1 = max(float(p1.M), 1.000001)
    theta1 = float(p1.theta)
    r1 = float(p1.r)
    x1 = float(p1.x)
    mu1 = math.asin(1.0 / M1)

    slrc1 = _nasa_l_dy_dx(theta1, mu1)
    A1 = _nasa_calc_A(M1, gamma)
    B1 = _nasa_calc_B(M1, theta1, r1)
    R1 = _nasa_calc_R(M1, theta1, r1)

    # Start point 3 (new wall point) at the previous wall position, with
    # influence-point flow values as the iteration seed.
    x3 = float(p_prev_wall.x)
    r3 = float(p_prev_wall.r)
    M3 = M1
    theta3 = theta1
    slrc3 = slrc1
    A3 = A1
    B3 = B1
    R3 = R1

    x3_old = r3_old = M3_old = theta3_old = 9.9

    for _ in range(max_iter):
        # Tan-average the LRC slope between points 1 and 3.
        slrc13 = _nasa_tan_avg(slrc1, slrc3)
        if abs(slrc13) < 1e-12:
            return None
        x3 = (r3 - r1) / slrc13 + x1

        # Arc geometry: new r and theta are functions of x3.
        # r3 = Rt + Rd - sqrt(Rd² - x3²)    (NASA: rad replaces both
        # Rt and Rd because their R* = 1).
        inside = Rd * Rd - x3 * x3
        if inside < 0.0:
            # x3 has overshot the arc — clamp and report overrun.
            if x3 > arc.x_end + 1e-9:
                return None
            inside = 0.0
        r3 = Rt + Rd - math.sqrt(inside)
        # theta3 = arcsin(x3 / Rd)
        sin_arg = max(min(x3 / Rd, 1.0), -1.0)
        theta3 = math.asin(sin_arg)

        # dθ-form Mach update.  Choose z-form vs r-form per NASA:
        # if B1 <= R1, use the z-form (more accurate near vertical).
        if B1 <= R1:
            T1 = (x3 - x1) * (B3 + B1)
        else:
            T1 = (r3 - r1) * (R3 + R1)
        A_avg = 0.5 * (A1 + A3)
        if abs(A_avg) < 1e-12:
            return None
        M3_new = M1 + (theta3 - theta1 + 0.5 * T1) / A_avg
        if M3_new < 1.000001 or not math.isfinite(M3_new):
            return None
        M3 = M3_new

        # Refresh point-3 helpers for the next iteration.
        mu3 = math.asin(1.0 / M3)
        slrc3 = _nasa_l_dy_dx(theta3, mu3)
        A3 = _nasa_calc_A(M3, gamma)
        B3 = _nasa_calc_B(M3, theta3, r3)
        R3 = _nasa_calc_R(M3, theta3, r3)

        # Convergence: relative change in x, r, M, theta.
        r_err = (r3 - r3_old) / r3_old if r3_old != 0.0 else 9.9
        x_err = (x3 - x3_old) / x3_old if x3_old != 0.0 else 9.9
        M_err = (M3 - M3_old) / M3_old if M3_old != 0.0 else 9.9
        T_err = (
            (theta3 - theta3_old) / theta3_old if theta3_old != 0.0 else 9.9
        )

        x3_old = x3
        r3_old = r3
        M3_old = M3
        theta3_old = theta3

        if (
            abs(x_err) < conv_tol
            and abs(r_err) < conv_tol
            and abs(M_err) < conv_tol
            and abs(T_err) < conv_tol
        ):
            return (x3, r3, theta3, M3)

    # Did not converge within max_iter — return last state if reasonable.
    if M3 >= 1.000001 and 0.0 <= x3 <= arc.x_end + 1e-9:
        return (x3, r3, theta3, M3)
    return None


def _safe_rel_err(new: float, old: float) -> float:
    if old == 0.0:
        return 9.9
    return (new - old) / old


def _finite_iteration_change(new: float, old: float) -> float:
    """Relative update error with explicit finite and exact-zero handling."""
    if not math.isfinite(new) or not math.isfinite(old):
        return float("inf")
    if new == old:
        return 0.0
    if old == 0.0:
        return float("inf")
    return abs((new - old) / old)


def _calc_arc_wall_point_raw(
    prev_wall_first: list[CharPoint],
    arc: ArcWall,
    gamma: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 50,
) -> CharPoint | None:
    """Visible-source port of NASA ``CalcArcWallPoint`` before special clamp."""
    if len(prev_wall_first) < 2:
        return None
    p1 = prev_wall_first[1]
    p_prev_wall = prev_wall_first[0]
    if not all(math.isfinite(float(value)) for value in (
        p1.M, p1.theta, p1.r, p1.x, p_prev_wall.r, arc.Rt, arc.Rd,
    )):
        return None

    M1 = max(float(p1.M), 1.000001)
    theta1 = float(p1.theta)
    r1 = float(p1.r)
    x1 = float(p1.x)
    mu1 = math.asin(1.0 / M1)

    slrc1 = _nasa_l_dy_dx(theta1, mu1)
    A1 = _nasa_calc_A(M1, gamma)
    B1 = _nasa_calc_B(M1, theta1, r1)
    R1 = _nasa_calc_R(M1, theta1, r1)

    x3 = float(x1)
    r3 = float(p_prev_wall.r)
    M3 = M1
    theta3 = theta1
    slrc3 = slrc1
    A3 = A1
    B3 = B1
    R3 = R1

    x3_old = r3_old = M3_old = theta3_old = 9.9
    for _ in range(max_iter):
        slrc13 = _nasa_tan_avg(slrc1, slrc3)
        if abs(slrc13) < 1e-14:
            return None
        x3 = (r3 - r1) / slrc13 + x1
        inside = arc.Rd * arc.Rd - x3 * x3
        if inside < 0.0:
            return None
        r3 = arc.Rt + arc.Rd - math.sqrt(inside)
        theta3 = math.asin(max(min(x3 / arc.Rd, 1.0), -1.0))
        if not all(math.isfinite(value) for value in (x3, r3, theta3)):
            return None

        if B1 <= R1:
            T1 = (x3 - x1) * (B3 + B1)
        else:
            T1 = (r3 - r1) * (R3 + R1)
        denom = 0.5 * (A1 + A3)
        if abs(denom) < 1e-14:
            return None
        M3 = M1 + (theta3 - theta1 + 0.5 * T1) / denom
        if not math.isfinite(M3) or M3 < 1.0:
            return None

        slrc3 = _nasa_l_dy_dx(theta3, math.asin(1.0 / max(M3, 1.000001)))
        A3 = _nasa_calc_A(M3, gamma)
        B3 = _nasa_calc_B(M3, theta3, r3)
        R3 = _nasa_calc_R(M3, theta3, r3)

        x_err = _finite_iteration_change(x3, x3_old)
        r_err = _finite_iteration_change(r3, r3_old)
        M_err = _finite_iteration_change(M3, M3_old)
        T_err = _finite_iteration_change(theta3, theta3_old)
        x3_old = x3
        r3_old = r3
        M3_old = M3
        theta3_old = theta3
        if (
            abs(x_err) <= conv_tol
            and abs(r_err) <= conv_tol
            and abs(M_err) <= conv_tol
            and abs(T_err) <= conv_tol
        ):
            return _char_point_from_values(x3, r3, theta3, M3, gamma)
    return None


def _calc_special_wall_point(
    prev_wall_first: list[CharPoint],
    arc: ArcWall,
    gamma: float,
    alpha: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 50,
) -> CharPoint | None:
    """Port NASA ``CalcSpecialWallPoint`` for small arc-angle increments."""
    if len(prev_wall_first) < 2:
        return None
    theta3 = float(alpha)
    x3 = arc.Rd * math.sin(theta3)
    r3 = arc.Rt + arc.Rd * (1.0 - math.cos(theta3))
    return _calc_special_wall_point_at(
        prev_wall_first, x3, r3, theta3, gamma,
        conv_tol=conv_tol, max_iter=max_iter,
    )


def _calc_special_wall_point_at(
    prev_wall_first: list[CharPoint],
    x3: float,
    r3: float,
    theta3: float,
    gamma: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 50,
) -> CharPoint | None:
    """NASA ``CalcSpecialWallPoint`` algebra for a *prescribed* wall point.

    The C++ (MOC_GridCalc_BDE.cpp 2360-2454) fixes the new wall point's
    geometry first and solves only its state: the C- through ``(x3, r3)``
    is traced back to a foot point 4 interpolated on the previous RRC
    between the previous wall point ``p2`` and its first interior
    neighbour ``p1``, and the dθ-form C- compatibility gives ``M3`` at the
    prescribed wall angle ``theta3``.  Factoring the geometry out lets the
    same unit process serve the throat arc (:func:`_calc_special_wall_point`)
    and a general bell wall (:mod:`raosim.moc_bounded`), where the target
    is the point at which the wall turns by ``DTHETAB/2`` or the exit lip.
    """
    if len(prev_wall_first) < 2:
        return None
    p1 = prev_wall_first[1]
    p2 = prev_wall_first[0]
    x3 = float(x3)
    r3 = float(r3)
    theta3 = float(theta3)

    M1 = max(float(p1.M), 1.000001)
    M2 = max(float(p2.M), 1.000001)
    theta1 = float(p1.theta)
    theta2 = float(p2.theta)
    mu1 = math.asin(1.0 / M1)
    mu2 = math.asin(1.0 / M2)

    slrc1 = _nasa_l_dy_dx(theta1, mu1)
    slrc2 = _nasa_l_dy_dx(theta2, mu2)
    srrc1 = _nasa_r_dy_dx(theta1, mu1)
    srrc2 = _nasa_r_dy_dx(theta2, mu2)
    A1 = _nasa_calc_A(M1, gamma)
    A2 = _nasa_calc_A(M2, gamma)
    B1 = _nasa_calc_B(M1, theta1, p1.r)
    B2 = _nasa_calc_B(M2, theta2, p2.r)
    R1 = _nasa_calc_R(M1, theta1, p1.r)
    R2 = _nasa_calc_R(M2, theta2, p2.r)

    slrc3 = slrc1
    slrc4 = slrc2
    A3 = A1
    B3 = B1
    R3 = R1
    s4rrc = _nasa_tan_avg(srrc1, srrc2)
    A_err = B_err = R_err = K_err = 9.9
    M3 = M1

    for _ in range(max_iter):
        slope34 = _nasa_tan_avg(slrc3, slrc4)
        if abs(s4rrc - slope34) < 1e-14:
            x4 = x3
        elif abs(slope34) < 10000.0:
            x4 = (
                r3 - p2.r + s4rrc * p2.x - slope34 * x3
            ) / (s4rrc - slope34)
        else:
            x4 = x3
        denom = p2.x - p1.x
        if abs(denom) < 1e-14:
            ratio = 0.0
        else:
            ratio = (x4 - p1.x) / denom

        A4 = A1 + ratio * (A2 - A1)
        theta4 = theta1 + ratio * (theta2 - theta1)
        slrc4 = slrc1 + ratio * (slrc2 - slrc1)
        M4 = M1 + ratio * (M2 - M1)

        if abs(B2) <= abs(R2):
            B4 = B1 + ratio * (B2 - B1)
            T4 = (x3 - x4) * (B3 + B4)
        else:
            R4 = R1 + ratio * (R2 - R1)
            r4 = p1.r + ratio * (p2.r - p1.r)
            T4 = (r3 - r4) * (R3 + R4)

        denom_m = 0.5 * (A4 + A3)
        if abs(denom_m) < 1e-14:
            return None
        M3 = M4 + (theta3 - theta4 + 0.5 * T4) / denom_m
        if not math.isfinite(M3) or M3 < 1.0:
            return None

        K3_new = _nasa_l_dy_dx(theta3, math.asin(1.0 / max(M3, 1.000001)))
        A3_new = _nasa_calc_A(M3, gamma)
        B3_new = _nasa_calc_B(M3, theta3, r3)
        R3_new = _nasa_calc_R(M3, theta3, r3)

        K_err = _safe_rel_err(K3_new, slrc3)
        A_err = _safe_rel_err(A3_new, A3)
        B_err = _safe_rel_err(B3_new, B3)
        R_err = _safe_rel_err(R3_new, R3)
        slrc3 = K3_new
        A3 = A3_new
        B3 = B3_new
        R3 = R3_new

        if (
            abs(A_err) <= conv_tol
            and abs(B_err) <= conv_tol
            and abs(R_err) <= conv_tol
            and abs(K_err) <= conv_tol
        ):
            return _char_point_from_values(x3, r3, theta3, M3, gamma)
    return _char_point_from_values(x3, r3, theta3, M3, gamma)


def _calc_arc_wall_point_with_special(
    prev_wall_first: list[CharPoint],
    arc: ArcWall,
    gamma: float,
    dtheta_limit: float,
) -> tuple[CharPoint, bool] | None:
    raw = _calc_arc_wall_point_raw(prev_wall_first, arc, gamma)
    if raw is None:
        return None
    prev_wall = prev_wall_first[0]
    if (
        raw.theta - prev_wall.theta > dtheta_limit
        or raw.theta > arc.theta_max
    ):
        alpha = min(arc.theta_max, prev_wall.theta + 0.5 * dtheta_limit)
        special = _calc_special_wall_point(prev_wall_first, arc, gamma, alpha)
        if special is None:
            return None
        return special, True
    return raw, False


def _calc_interior_mesh_point(
    prev_wall_first: list[CharPoint],
    new_wall_first: list[CharPoint],
    i: int,
    special_flag: bool,
    gamma: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 1000,
) -> tuple[CharPoint | None, bool]:
    """Port one NASA ``CalcInteriorMeshPoints`` point.

    Returns ``(point, negative_r)``.  ``negative_r`` mirrors NASA's
    ``r[i][j] < 0`` branch: the caller should discard the point and close
    the row with an axial mesh point.
    """
    i_last_prev = len(prev_wall_first) - 1
    ii = i if special_flag else i + 1
    if ii > i_last_prev:
        ii = i_last_prev
    p1 = prev_wall_first[ii]
    p2 = new_wall_first[i - 1]

    M1 = max(float(p1.M), 1.000001)
    M2 = max(float(p2.M), 1.000001)
    TH1 = float(p1.theta)
    TH2 = float(p2.theta)
    s1 = _nasa_l_dy_dx(TH1, math.asin(1.0 / M1))
    s2 = _nasa_r_dy_dx(TH2, math.asin(1.0 / M2))
    A1 = _nasa_calc_A(M1, gamma)
    A2 = _nasa_calc_A(M2, gamma)

    if p1.r != 0.0:
        B1 = _nasa_calc_B(M1, TH1, p1.r)
        R1 = _nasa_calc_R(M1, TH1, p1.r)
    else:
        if ii > 0:
            p1_off_axis = prev_wall_first[ii - 1]
            M1o = max(float(p1_off_axis.M), 1.000001)
            TH1o = float(p1_off_axis.theta)
            B1 = _nasa_calc_B(M1o, TH1o, p1_off_axis.r)
            R1 = _nasa_calc_R(M1o, TH1o, p1_off_axis.r)
        else:
            B1 = 0.0
            R1 = 0.0

    B2 = _nasa_calc_B(M2, TH2, p2.r)
    b2 = _nasa_calc_b(M2, TH2, p2.r)
    R2 = _nasa_calc_R(M2, TH2, p2.r)
    RS2 = _nasa_calc_R_star(M2, TH2, p2.r)

    s3lrc = s1
    s3rrc = s2
    b3 = b2
    B3 = B1
    R3 = R1
    RS3 = RS2
    A3 = 0.5 * (A1 + A2)
    M3 = 9.9
    TH3 = TH1
    x3 = r3 = 9.9
    x3_old = r3_old = m3_old = 9.9
    x_err = r_err = M_err = 9.9

    min_m_err = float("inf")
    min_state: tuple[float, float, float, float] | None = None
    for _ in range(max_iter):
        if not (abs(x_err) > conv_tol or abs(r_err) > conv_tol or abs(M_err) > conv_tol):
            break
        if M3 < 1.0:
            break

        slope13 = _nasa_tan_avg(s1, s3lrc)
        slope23 = _nasa_tan_avg(s2, s3rrc)
        if slope13 > 10000.0:
            x3 = p2.x
        elif slope23 > 10000.0:
            x3 = p1.x
        else:
            denom = slope23 - slope13
            if abs(denom) < 1e-14:
                return None, False
            x3 = (
                p1.r - p2.r - slope13 * p1.x + slope23 * p2.x
            ) / denom

        if abs(s2) <= abs(s1):
            r3 = p2.r + slope23 * (x3 - p2.x)
        else:
            r3 = p1.r + slope13 * (x3 - p1.x)

        if abs(b2) <= abs(RS2):
            T2 = (x3 - p2.x) * (b2 + b3)
        else:
            T2 = (r3 - p2.r) * (RS3 + RS2)
        if abs(B1) <= abs(R1):
            T1 = (x3 - p1.x) * (B1 + B3)
        else:
            T1 = (r3 - p1.r) * (R3 + R1)

        denom_m = A1 + A2 + 2.0 * A3
        if abs(denom_m) < 1e-14:
            return None, False
        M3 = (
            2.0 * (TH2 - TH1)
            + M2 * (A2 + A3)
            + M1 * (A1 + A3)
            + T1
            + T2
        ) / denom_m
        if not math.isfinite(M3):
            return None, False
        if M3 <= 1.0:
            break

        A3 = _nasa_calc_A(M3, gamma)
        TH3 = 0.5 * (TH1 + TH2) + 0.25 * (
            M2 * (A3 + A2)
            - M1 * (A1 + A3)
            - M3 * (A2 - A1)
            + T2
            - T1
        )
        if TH3 < 0.0:
            TH3 = 0.0

        mu3 = math.asin(1.0 / max(M3, 1.000001))
        s3lrc = _nasa_l_dy_dx(TH3, mu3)
        s3rrc = _nasa_r_dy_dx(TH3, mu3)
        B3 = _nasa_calc_B(M3, TH3, r3)
        b3 = _nasa_calc_b(M3, TH3, r3)
        R3 = _nasa_calc_R(M3, TH3, r3)
        RS3 = _nasa_calc_R_star(M3, TH3, r3)

        x_err = _safe_rel_err(x3, x3_old)
        r_dif = r3 - r3_old
        if abs(r_dif) < 1e-5 and abs(r3) < 1e-4:
            r_err = 1e-3 * r_dif
        else:
            r_err = _safe_rel_err(r3, r3_old)
        M_err = _safe_rel_err(M3, m3_old)
        if abs(M_err) < min_m_err:
            min_m_err = abs(M_err)
            min_state = (x3, r3, M3, TH3)
        x3_old = x3
        r3_old = r3
        m3_old = M3
    else:
        if min_m_err <= 5e-4 and min_state is not None:
            x3, r3, M3, TH3 = min_state
        else:
            return None, False

    if M3 < 1.0:
        if min_m_err <= 5e-4 and min_state is not None:
            x3, r3, M3, TH3 = min_state
        else:
            return None, False
    if r3 < 0.0:
        return None, True
    if p2.theta != 0.0 and TH3 < 0.0:
        TH3 = 0.0
    return _char_point_from_values(x3, r3, TH3, M3, gamma), False


def _calc_axial_mesh_point(
    new_wall_first: list[CharPoint],
    gamma: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 500,
) -> CharPoint | None:
    """Port NASA ``CalcAxialMeshPoint`` for the row-closing axis point."""
    if not new_wall_first:
        return None
    p2 = new_wall_first[-1]
    M2 = max(float(p2.M), 1.000001)
    TH2 = float(p2.theta)
    s2 = _nasa_r_dy_dx(TH2, math.asin(1.0 / M2))
    A2 = _nasa_calc_A(M2, gamma)
    b2 = _nasa_calc_b(M2, TH2, p2.r)
    s3 = s2
    A3 = A2
    x3_old = m3_old = 9.9
    M_err = x_err = 9.9
    x3 = p2.x
    M3 = M2
    for _ in range(max_iter):
        if not (abs(M_err) > conv_tol or abs(x_err) > conv_tol):
            break
        slope23 = _nasa_tan_avg(s2, s3)
        if abs(slope23) < 1e-14:
            return None
        x3 = p2.x - p2.r / slope23
        denom = A2 + A3
        if abs(denom) < 1e-14:
            return None
        M3 = M2 + 2.0 * (TH2 + b2 * (x3 - p2.x)) / denom
        if not math.isfinite(M3) or M3 < 1.0:
            return None
        s3 = _nasa_r_dy_dx(0.0, math.asin(1.0 / max(M3, 1.000001)))
        A3 = _nasa_calc_A(M3, gamma)
        M_err = _safe_rel_err(M3, m3_old)
        x_err = _safe_rel_err(x3, x3_old)
        x3_old = x3
        m3_old = M3
    return _char_point_from_values(x3, 0.0, 0.0, M3, gamma)


def _rrc_march_step(
    prev_axis_first: list[CharPoint],
    arc: ArcWall,
    gamma: float,
    dtheta_limit: float,
) -> list[CharPoint] | None:
    """Build a new RRC by NASA-style wall-then-inward unit-process march.

    Mirrors NASA ``CalcArcWallPoint`` + ``CalcInteriorMeshPoints`` +
    ``CalcAxialMeshPoint`` (C++ lines 835, 2466, 2262):

    * wall point from the C+ leaving the next-to-wall parent of the
      previous RRC, intersected with the throat arc;
    * each interior point built from its just-completed RRC neighbour
      above (C- source) and the previous RRC's next-lower neighbour
      (C+ source);
    * axis point closes by symmetry.

    ``prev_axis_first`` and the returned new RRC are both axis-first
    (index 0 is the axis, index -1 is the wall) — the conversion to
    NASA's wall-first storage happens in :func:`build_kernel`.

    Returns ``None`` if any unit process produces a non-physical state
    (subsonic float clip, wall overrun, ``r < 0``) — the caller should
    treat this as "kernel boundary reached" and stop marching.
    """
    if len(prev_axis_first) < 3:
        return None
    prev_wall_first = list(reversed(prev_axis_first))
    try:
        wall_result = _calc_arc_wall_point_with_special(
            prev_wall_first, arc, gamma, dtheta_limit,
        )
        if wall_result is None:
            return None
        wall_pt, special_flag = wall_result
        if wall_pt.r < 0.0 or wall_pt.M < 1.0001:
            return None

        # NASA wall-first row assembly.  When a special wall point is
        # inserted, iLast[j] = iLast[j-1] + 1 and point-1 indexing shifts
        # from i+1 to i.
        new_wall_first: list[CharPoint] = [wall_pt]
        i_end = len(prev_wall_first) - 1 + (1 if special_flag else 0)
        for i in range(1, i_end):
            interior, negative_r = _calc_interior_mesh_point(
                prev_wall_first, new_wall_first, i, special_flag, gamma,
            )
            if negative_r:
                break
            if interior is None:
                return None
            if interior.M < 1.0001:
                return None
            new_wall_first.append(interior)

        axis_pt = _calc_axial_mesh_point(new_wall_first, gamma)
        if axis_pt is None:
            return None
        new_wall_first.append(axis_pt)
        return list(reversed(new_wall_first))
    except Exception:
        return None


def build_kernel(
    Rt: float,
    Rd: float,
    theta_B: float,
    gamma: float,
    n_kernel: int = 24,
    starting_line_method: str = "kliegel_levine",
    max_rrcs: int = 500,
    mdot_tol: float = DEFAULT_KERNEL_MASSFLOW_REL_TOL,
    dtheta_limit: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
    Ru: float | None = None,
) -> MOCKernel:
    """
    Build the Rao kernel by NASA-style RRC marching through the throat arc.

    Port summary
    ============
    Direct port of ``CalcInitialThroatLine`` (NASA C++ line 2805) +
    ``CalcRRCsAlongArc`` (line 1030).  The row march uses the visible
    source-shaped dθ unit processes: special arc-wall insertion
    (``CalcArcWallPoint`` / ``CalcSpecialWallPoint``), wall-to-axis
    interior points (``CalcInteriorMeshPoints``), and the symmetry-axis
    closure (``CalcAxialMeshPoint``):

    1. ``_make_throat_initial_line`` lays TT' from the throat-plane wall
       point (x = 0, r = Rt) down to the axis, each point stepped
       downstream along the previous point's RRC slope (the axis point
       lands at x/Rt ~ 0.5 for Ru/Rt = 1.5).  ``kliegel_levine`` uses the
       corrected KL evaluator;
       ``nasa_visible_kliegel_levine`` / ``source_visible_kliegel_levine``
       preserve the visible C++ expression, and ``sauer_modified`` uses
       the source-compatible Sauer starting line.
    2. ``_rrc_march_step`` builds each new RRC by computing the wall
       point on the throat arc, then marching interior points from wall
       to axis with NASA's dθ source terms, terminating at the axis by
       symmetry.
    3. The marching loop stops when the new wall point reaches
       ``theta_B`` (``wall.x >= xArcMax``) or when a unit process fails
       (kernel boundary reached).
    4. ``dtheta_limit`` is the maximum RAW wall-angle increment, in
       **radians**.  When it is exceeded, the source-shaped march inserts
       a SPECIAL row at half that increment.  The historical 0.5-degree
       default is a numerical mesh policy, not a physical smoothness or
       shock criterion.
    5. The visible JHU/NASA mass-flow sanity check (line 1085): each new RRC's
       wall-side mass flow must match TT''s wall-side mass flow to
       within ``mdot_tol`` (default 2 %).  This is a numerical
       implementation diagnostic, not a physical acceptance law.
       Violations stop the march and leave the kernel visibly partial
       instead of manufacturing a full NASA-reference claim.

    The last RRC in ``rrcs`` is the kernel's *final* characteristic.
    NASA's Rao construction (Rice 2003 §3.4) calls this curve BD when
    the kernel's wall has reached ``theta_B``.

    Each RRC is stored wall-first to match NASA's ``[i=0 ... iLast]``
    indexing: ``rrcs[-1][0]`` is point B (wall, x = Rd·sin(theta_B)),
    ``rrcs[-1][-1]`` is the axis end of BD (r = 0).
    """
    if n_kernel < 5:
        raise ValueError("n_kernel must be at least 5")
    max_rrcs = _validated_kernel_row_budget(max_rrcs)
    if theta_B <= 0.0:
        raise ValueError("theta_B must be positive")
    if Rd <= 0.0:
        raise ValueError("Rd must be positive")
    if isinstance(dtheta_limit, bool):
        raise ValueError("dtheta_limit must be numeric, not bool")
    dtheta_limit = float(dtheta_limit)
    if not math.isfinite(dtheta_limit) or dtheta_limit <= 0.0:
        raise ValueError("dtheta_limit must be finite and positive (radians)")
    if isinstance(mdot_tol, bool):
        raise ValueError("mdot_tol must be numeric, not bool")
    mdot_tol = float(mdot_tol)
    if not math.isfinite(mdot_tol) or not 0.0 < mdot_tol <= 1.0:
        raise ValueError("mdot_tol must be finite and lie in (0, 1]")

    arc = ArcWall(Rt, Rd, theta_B)

    # The transonic start line is governed by the *upstream* wall radius
    # of curvature (C++ ``CalcInitialThroatLine(rUp, ...)`` -> ``KLThroat``);
    # the downstream radius only shapes the arc the kernel marches along.
    # ``Ru=None`` preserves the legacy behaviour (Ru == Rd), which is exact
    # for the NASA M3.5Perf reference (Upstream/R* = Downstream/R* = 1).
    R_start_line = float(Ru) if Ru is not None else Rd
    if R_start_line <= 0.0:
        raise ValueError("Ru must be positive")

    tt_prime = _make_throat_initial_line(
        Rt, R_start_line, theta_B, gamma, n_kernel, starting_line_method,
    )
    # tt_prime is axis-first; store as wall-first (NASA convention).
    tt_wall_first = list(reversed(tt_prime))
    rrcs: list[list[MOCNode]] = [
        [MOCNode.from_char_point(cp, gamma) for cp in tt_wall_first]
    ]
    massflow: list[np.ndarray] = [
        calc_massflow_along_rrc(rrcs[0], gamma)
    ]
    mdot_throat = float(massflow[0][0])

    prev_axis_first: list[CharPoint] = list(tt_prime)
    reached_wall = False
    for _ in range(max_rrcs):
        new_axis_first = _rrc_march_step(
            prev_axis_first, arc, gamma, dtheta_limit,
        )
        if new_axis_first is None:
            break

        new_wall_first = list(reversed(new_axis_first))
        new_rrc = [MOCNode.from_char_point(cp, gamma) for cp in new_wall_first]
        new_mdot = calc_massflow_along_rrc(new_rrc, gamma)
        if mdot_throat > 0:
            mdot_err = (float(new_mdot[0]) - mdot_throat) / mdot_throat
            if abs(mdot_err) > mdot_tol:
                # NASA sanity check (line 1085) failed; stop here and
                # report the partial kernel.  The marching loop has
                # already drifted off the consistent TT' mass flow.
                break

        rrcs.append(new_rrc)
        massflow.append(new_mdot)

        wall_pt_axis_first = new_axis_first[-1]
        if wall_pt_axis_first.x >= arc.x_end - 1e-9 or wall_pt_axis_first.theta >= theta_B - 1e-6:
            reached_wall = True
            break
        prev_axis_first = new_axis_first

    if not reached_wall and len(rrcs) > 1:
        # Append a synthetic BD that closes the kernel from the last
        # successfully-marched RRC's wall point to the (theta_B, r_B)
        # corner.  This keeps downstream code working when the row
        # march halts before reaching the wall (small n_kernel cases).
        x_B = Rd * math.sin(theta_B)
        r_B = Rt + Rd * (1.0 - math.cos(theta_B))
        last_wall = rrcs[-1][0]
        if last_wall.x < x_B - 1e-9:
            # Extend the last RRC's wall point to the arc corner with a
            # PM-expanded Mach.  Mark the kernel as partial via a sentinel
            # in the diagnostics path (downstream consumers may inspect
            # ``len(rrcs)`` to detect this).
            M_B = mach_from_prandtl_meyer(theta_B, gamma)
            # Skip — the partial kernel is preferred over a synthetic
            # extension that would mask the wall-not-reached condition.
            _ = (x_B, r_B, M_B)

    fallback_used = False
    if len(rrcs) < 2:
        # Marching could not advance past TT'; fall back to the
        # arc-following polyline so calc_lrc_de can still run.
        fallback_used = True
        arc_nodes: list[MOCNode] = []
        x_B = Rd * math.sin(theta_B)
        r_B = Rt + Rd * (1.0 - math.cos(theta_B))
        M_B = mach_from_prandtl_meyer(theta_B, gamma)
        arc_nodes.append(MOCNode(
            x=float(x_B), r=float(r_B), M=float(max(M_B, 1.000001)),
            theta=float(theta_B), gamma=float(gamma),
        ))
        n_arc = max(n_kernel - 1, 6)
        for k in range(1, n_arc):
            theta_k = theta_B * (1.0 - k / float(n_arc))
            x_k = Rd * math.sin(theta_k)
            r_k = Rt + Rd * (1.0 - math.cos(theta_k))
            nu_k = theta_k
            M_k = (mach_from_prandtl_meyer(nu_k, gamma)
                   if nu_k > 1e-6 else 1.000001)
            arc_nodes.append(MOCNode(
                x=float(x_k), r=float(r_k),
                M=float(max(M_k, 1.000001)),
                theta=float(max(theta_k, 0.0)),
                gamma=float(gamma),
            ))
        arc_nodes.append(MOCNode(
            x=0.0, r=float(Rt), M=1.000001, theta=0.0, gamma=float(gamma),
        ))
        axis_extra = max(int(n_kernel // 3), 4)
        rho_c = Rd / Rt
        rp1 = rho_c + 1.0
        for k in range(1, axis_extra + 1):
            frac = 1.0 - k / float(axis_extra + 1)
            r_k = Rt * frac
            y = float(frac)
            u1 = 0.5 * y * y - 0.25
            u = 1.0 + u1 / rp1
            q = abs(u)
            radical = (gamma + 1.0) / 2.0 - (gamma - 1.0) / 2.0 * q * q
            if radical <= 0.0:
                radical = 1e-9
            M_k = max(q * math.sqrt(radical), 1.000001)
            arc_nodes.append(MOCNode(
                x=0.0, r=float(r_k), M=float(M_k), theta=0.0, gamma=float(gamma),
            ))
        arc_nodes.append(MOCNode(x=0.0, r=0.0, M=1.000001, theta=0.0,
                                 gamma=float(gamma)))
        rrcs = [arc_nodes]
        massflow = [calc_massflow_along_rrc(arc_nodes, gamma)]

    bd_rrc = rrcs[-1]
    kernel = MOCKernel(rrcs=rrcs, theta_B=float(theta_B),
                       Rt=float(Rt), Rd=float(Rd), gamma=float(gamma),
                       fallback_used=bool(fallback_used),
                       reached_wall=bool(reached_wall),
                       dtheta_limit_rad=dtheta_limit,
                       massflow_rel_tol=mdot_tol, max_rrcs=max_rrcs)
    kernel.massflow = massflow
    return kernel


# ----------------------------------------------------------------------
#  Mass flow / thrust along a kernel RRC
# ----------------------------------------------------------------------


def calc_massflow_along_rrc(rrc: list[MOCNode], gamma: float) -> np.ndarray:
    """
    Cumulative axis-to-wall mass flow along a single RRC.

    Port analogue of ``CalcMassFlowAndThrustAlongMesh`` (NASA C++ line 3183):
    integrate annular trapezoids from the axis (``i = iLast``, where
    ``massflow = 0``) to the wall (``i = 0``).

    Returns an array of shape ``(len(rrc),)`` with the cumulative mass flow
    starting from the wall (index 0) and ending at the axis (index ``-1``).
    The wall-side value equals the total RRC mass flow.

    Folded RRCs (Phase 12.4)
    ------------------------
    At sharp downstream radii (e.g. Rao's Rd = 0.382·Rt) the RRC slope
    ``tan(theta − mu)`` changes sign mid-row once the wall angle passes
    ~24°: ``theta`` crosses ``mu`` along the characteristic and the curve
    climbs in r before descending to the axis (verified non-crossing with
    its neighbours — a benign fold, not a limit line).  The C++ integrates
    straight through such segments — ``fabs(mdot_a) * fabs(da)`` with **no**
    monotonicity guard (MOC_GridCalc_BDE.cpp:3217-3228) — so the port must
    not zero them.  An earlier revision of this function skipped segments
    with ``dr <= 1e-15``, silently dropping ~13% of the row mass on the
    first folded RRC and tripping :func:`build_kernel`'s mass sanity check;
    that was the true cause of the apparent ~24.2° "march cap".  The folded
    branch below uses the algebraically identical product form
    ``0.5·pi·(r1+r2)·|rho_u_sum·dr + rho_v_sum·dx|`` (= ``fabs(mdot_a)·
    fabs(da)`` for any ``dr != 0``), which stays finite at ``dr == 0``
    where the raw C++ expression would produce ``inf · 0``.
    """
    if len(rrc) < 2:
        return np.zeros(len(rrc), dtype=float)
    massflow = np.zeros(len(rrc), dtype=float)
    # NASA's loop runs i from iLast-1 down to 0, accumulating from axis.
    for i in range(len(rrc) - 2, -1, -1):
        p_lower = rrc[i + 1]  # closer to axis
        p_upper = rrc[i]      # closer to wall
        dr = p_upper.r - p_lower.r
        u1 = p_upper.u
        u2 = p_lower.u
        v1 = p_upper.v
        v2 = p_lower.v
        rho1 = p_upper.rho
        rho2 = p_lower.rho
        if dr > 1e-15:
            # NASA C++ line 3213:
            # dxdr = (x[i+1][j] - x[i][j]) / (r[i][j] - r[i+1][j])
            # with i wall-side and i+1 axis-side.  Kept verbatim so
            # monotone rows remain bit-identical to the oracle-validated
            # behaviour.
            dxdr = (p_lower.x - p_upper.x) / dr
            # NASA Eq. 3218: rhoUAvg = 0.5(rho1 u1 + rho2 u2 + dxdr (rho1 v1 + rho2 v2))
            rho_u_avg = 0.5 * (rho1 * u1 + rho2 * u2
                               + dxdr * (rho1 * v1 + rho2 * v2))
            da = math.pi * (p_upper.r * p_upper.r - p_lower.r * p_lower.r)
            massflow[i] = massflow[i + 1] + abs(rho_u_avg) * da
        else:
            # Folded or level segment: C++ fabs(mdot_a)*fabs(da) in the
            # regularised product form (see docstring).
            ru_sum = rho1 * u1 + rho2 * u2
            rv_sum = rho1 * v1 + rho2 * v2
            dx = p_lower.x - p_upper.x
            massflow[i] = massflow[i + 1] + (
                0.5 * math.pi * (p_upper.r + p_lower.r)
                * abs(ru_sum * dr + rv_sum * dx)
            )
    return massflow


def _bd_arc_lengths(rrc: list[MOCNode]) -> np.ndarray:
    """Cumulative arc length along an RRC stored wall-first (i=0 is wall)."""
    cum = [0.0]
    for p0, p1 in zip(rrc[:-1], rrc[1:]):
        cum.append(cum[-1] + math.hypot(p1.x - p0.x, p1.r - p0.r))
    return np.asarray(cum, dtype=float)


def calc_mdot_bd_grid(rrc: list[MOCNode], massflow: np.ndarray,
                      arc_fraction: float) -> tuple[float, MOCNode, int, float]:
    """
    Wall-to-D mass flow along an RRC stored wall-first.

    Port of ``CalcMdotBD`` (NASA C++ line 1436).  The C++ version
    parametrises D by axial coordinate ``xD`` because NASA's RRC grids
    are monotonic in x.  The Python port allows D to also lie on a
    vertical throat-plane segment (where multiple nodes share the same
    x), so it uses fractional *arc length* along BD instead — ``arc_fraction``
    is 0 at the wall point (i=0) and 1 at the axis end (i=iLast).

    Returns ``(mdot, D_node, i_bracket, ratio)`` where ``i_bracket`` is
    the upper index of the bracket along the wall-first RRC and
    ``ratio`` is the distance-weighted interpolation factor.
    """
    if len(rrc) < 2:
        raise ValueError("rrc must contain at least two nodes")
    arc_lengths = _bd_arc_lengths(rrc)
    total = float(arc_lengths[-1])
    if total <= 1e-15:
        D = MOCNode(rrc[0].x, rrc[0].r, max(rrc[0].M, 1.000001),
                    rrc[0].theta, rrc[0].gamma)
        return float(massflow[0]), D, 1, 0.0
    s_target = float(max(0.0, min(arc_fraction, 1.0))) * total

    i = 0
    while i + 1 < len(rrc) and arc_lengths[i + 1] < s_target:
        i += 1
    i = max(min(i + 1, len(rrc) - 1), 1)  # bracket [i-1, i]
    p0 = rrc[i - 1]
    p1 = rrc[i]
    seg_len = arc_lengths[i] - arc_lengths[i - 1]
    if seg_len <= 1e-15:
        ratio = 0.0
    else:
        ratio = (s_target - arc_lengths[i - 1]) / seg_len
    ratio = max(0.0, min(1.0, ratio))
    xD = p0.x + ratio * (p1.x - p0.x)
    rD = p0.r + ratio * (p1.r - p0.r)
    massflow_D = massflow[i - 1] + ratio * (massflow[i] - massflow[i - 1])
    mdot = massflow[0] - massflow_D
    machD = p0.M + ratio * (p1.M - p0.M)
    thetaD = p0.theta + ratio * (p1.theta - p0.theta)
    D = MOCNode(x=float(xD), r=float(rD),
                M=float(max(machD, 1.000001)),
                theta=float(thetaD), gamma=float(p0.gamma))
    return float(mdot), D, int(i), float(ratio)


# IBR-53 W2: D-placement rules along BD for the fixed-end inner walk.
BD_INTERPOLATION_MODES = ("linear", "c1")
# IBR-53 W5 / S8: closures of the fixed-end D placement -- Rao's valid-region
# construction, or Rao, Beck and Booth 1999's discontinuous exit flow
# (def_branch.py).  Labels, no numbers.
D_CLOSURES = ("valid", "def_rao1999")
# IBR-53 S8 stage 4 (numerical-method choice): largest flow-angle step
# between consecutive rays of the centred compression fan inserted at D' in
# the B-D-E region of a DEF topology.  Equal to the production kernel
# expansion-fan step (wall_stations profiles, kernel_dtheta_limit_deg
# 0.25), so the fan is resolved like the kernel's own centred fan at B.
DEF_FAN_DTHETA_MAX_RAD = math.radians(0.25)


def bd_c1_node_slopes(s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Second-order node derivatives ``dy/ds`` on a non-uniform grid.

    Interior nodes: the non-uniform three-point centred difference
    ``-h1/(h0(h0+h1)) y[k-1] + (h1-h0)/(h0 h1) y[k] + h0/(h1(h0+h1)) y[k+1]``;
    end nodes: the one-sided three-point formula (two-point when only two
    nodes exist).  Nodes joined by a zero-length segment (``<= 1e-15``)
    share the slope of the nearest non-degenerate stencil, so the
    interpolant never divides by zero.  Numerical-method choice for the
    C1 BD interpolation (IBR-53 W2); no physical content.
    """
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    n = s.size
    out = np.zeros(n, dtype=float)
    if n < 2:
        return out
    keep = np.concatenate([[True], np.diff(s) > 1e-15])
    idx = np.flatnonzero(keep)
    su, yu = s[idx], y[idx]
    m = su.size
    mu = np.zeros(m, dtype=float)
    if m == 2:
        mu[:] = (yu[1] - yu[0]) / (su[1] - su[0])
    elif m >= 3:
        h = np.diff(su)
        h0, h1 = h[:-1], h[1:]
        mu[1:-1] = (-h1 / (h0 * (h0 + h1)) * yu[:-2]
                    + (h1 - h0) / (h0 * h1) * yu[1:-1]
                    + h0 / (h1 * (h0 + h1)) * yu[2:])
        a, b = h[0], h[1]
        mu[0] = (-(2.0 * a + b) / (a * (a + b)) * yu[0]
                 + (a + b) / (a * b) * yu[1] - a / (b * (a + b)) * yu[2])
        a, b = h[-1], h[-2]
        mu[-1] = ((2.0 * a + b) / (a * (a + b)) * yu[-1]
                  - (a + b) / (a * b) * yu[-2] + a / (b * (a + b)) * yu[-3])
    # Map back: every node takes the slope of the last kept node at or
    # before it (a zero-length segment's far node shares its partner's).
    owner = np.cumsum(keep) - 1
    out[:] = mu[owner]
    return out


def _hermite(t: float, h: float, y0: float, y1: float, m0: float, m1: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return ((2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * h * m0
            + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * h * m1)


def bd_c1_mass_density(rrc: list[MOCNode], dx_ds: np.ndarray,
                       dr_ds: np.ndarray) -> np.ndarray:
    """Wall-side BD mass-flow density ``d(mdot)/ds`` at each node.

    The continuous form of the annular increment of
    :func:`calc_massflow_along_rrc` (``|rho_u_avg| * pi (r_i^2 - r_{i+1}^2)``
    with ``rho_u_avg = (rho u + dx/dr_down rho v)``):
    ``2 pi r |rho u (-dr/ds) + rho v dx/ds|`` with the C1 tangent of BD.
    """
    out = np.empty(len(rrc), dtype=float)
    for k, p in enumerate(rrc):
        out[k] = 2.0 * math.pi * float(p.r) * abs(
            float(p.rho) * float(p.u) * (-float(dr_ds[k]))
            + float(p.rho) * float(p.v) * float(dx_ds[k]))
    return out


def calc_mdot_bd_c1(rrc: list[MOCNode], massflow: np.ndarray,
                    arc_fraction: float) -> tuple[float, MOCNode, int, float]:
    """C1 counterpart of :func:`calc_mdot_bd_grid` (IBR-53 W2).

    Same arguments, return shape and arc-fraction parametrisation as
    :func:`calc_mdot_bd_grid`, which stays the NASA-oracle-pinned linear
    rule for every existing caller (the ``rao_free`` path is untouched).
    Here D's state ``(x, r, M, theta)`` is a cubic Hermite in BD arc length
    with :func:`bd_c1_node_slopes` node derivatives, and the wall-side mass
    ``m(s) = massflow[0] - massflow(s)`` is a cubic Hermite through the
    exact node sums (the same trapezoid sums as the linear rule) with the
    node slopes :func:`bd_c1_mass_density`.  Values at BD nodes are
    identical to the linear rule; between nodes the map is C1 in
    ``arc_fraction``, so implicit derivatives of the fixed-end shooting do
    not jump when D crosses a node (the linear rule's dz/dp jumped
    0.4-2.8 %, IBR-53 handoff).  Interpolation order is a numerical-method
    choice.
    """
    if len(rrc) < 2:
        raise ValueError("rrc must contain at least two nodes")
    arc_lengths = _bd_arc_lengths(rrc)
    total = float(arc_lengths[-1])
    massflow = np.asarray(massflow, dtype=float)
    if total <= 1e-15:
        D = MOCNode(rrc[0].x, rrc[0].r, max(rrc[0].M, 1.000001),
                    rrc[0].theta, rrc[0].gamma)
        return float(massflow[0]), D, 1, 0.0
    s_target = float(max(0.0, min(arc_fraction, 1.0))) * total
    i = 0
    while i + 1 < len(rrc) and arc_lengths[i + 1] < s_target:
        i += 1
    i = max(min(i + 1, len(rrc) - 1), 1)
    seg_len = float(arc_lengths[i] - arc_lengths[i - 1])
    xs = np.array([float(p.x) for p in rrc])
    rs = np.array([float(p.r) for p in rrc])
    Ms = np.array([float(p.M) for p in rrc])
    ths = np.array([float(p.theta) for p in rrc])
    wall_side = float(massflow[0]) - massflow
    if seg_len <= 1e-15:
        ratio = 0.0
        p0 = rrc[i - 1]
        D = MOCNode(x=float(p0.x), r=float(p0.r), M=float(max(p0.M, 1.000001)),
                    theta=float(p0.theta), gamma=float(p0.gamma))
        return float(wall_side[i - 1]), D, int(i), 0.0
    ratio = max(0.0, min(1.0, (s_target - float(arc_lengths[i - 1])) / seg_len))
    slopes = {name: bd_c1_node_slopes(arc_lengths, arr)
              for name, arr in (("x", xs), ("r", rs), ("M", Ms), ("theta", ths))}
    dens = bd_c1_mass_density(rrc, slopes["x"], slopes["r"])
    k0, k1 = i - 1, i

    def interp(arr, slope):
        return _hermite(ratio, seg_len, float(arr[k0]), float(arr[k1]),
                        float(slope[k0]), float(slope[k1]))

    xD = interp(xs, slopes["x"])
    rD = interp(rs, slopes["r"])
    machD = interp(Ms, slopes["M"])
    thetaD = interp(ths, slopes["theta"])
    mdot = interp(wall_side, dens)
    D = MOCNode(x=float(xD), r=float(rD), M=float(max(machD, 1.000001)),
                theta=float(thetaD), gamma=float(rrc[k0].gamma))
    return float(mdot), D, int(i), float(ratio)


# ----------------------------------------------------------------------
#  NASA Deriv / RungeKutta (C+ characteristic in radius)
# ----------------------------------------------------------------------


def nasa_deriv(i: int, r0: float, mach0: float, theta0: float,
               gamma0: float) -> float:
    """
    NASA C++ ``Deriv`` (line 3514) ported verbatim.

    Returns the derivative w.r.t. ``r`` for variable ``i``:
        i=0 -> dM/dr
        i=1 -> dx/dr = 1/tan(theta+mu)  (left-running characteristic)
        i=2 -> dtheta/dr
        i=3 -> dr/dr = 1

    The closed form bakes the axisymmetric source terms into the
    derivative system so we can step the LRC by RK4/RKF45 in radius.
    """
    if mach0 <= 1.0:
        mach0 = 1.000001
    mu0 = math.asin(1.0 / mach0)
    if theta0 < 5e-6:
        # NASA special-case near the axis: dM/dr = dx/dr = 0, dtheta/dr = 1/tan(mu).
        if i == 2:
            return 1.0 / math.tan(mu0)
        if i == 3:
            return 1.0
        return 0.0
    if i == 1:
        return 1.0 / math.tan(theta0 + mu0)
    if i == 3:
        return 1.0
    tan_theta = math.tan(theta0)
    m32 = (mach0 * mach0 - 1.0) ** 1.5
    tt0 = 1.0 + (gamma0 - 1.0) / 2.0 * mach0 * mach0
    tan_max = m32 / (((gamma0 + 1.0) * mach0 * mach0 / 2.0 - 1.0) * mach0 * mach0 + 1.0)
    if abs(tan_theta - tan_max) < 1e-10:
        # Singular at theta = theta_max; signal caller to shrink step.
        return float("nan")
    a = r0 * math.sin(theta0 + mu0)
    b = 2.0 * m32 / tan_theta
    c = (((gamma0 + 1.0) / 2.0 * mach0 * mach0 - 2.0) * mach0 * mach0 + 2.0)
    D = a * (b - c)
    if abs(D) < 1e-20:
        return float("nan")
    if i == 0:
        return -math.sin(theta0 - mu0) * mach0 * (mach0 * mach0 - 1.0) * tt0 / D
    if i == 2:
        return (math.sin(theta0) * ((gamma0 - 1.0) / 2.0 * mach0 ** 4 + 1.0)
                - m32 * math.cos(theta0)) / (mach0 * D)
    return 0.0


def nasa_runge_kutta(h: float, r0: float, x0: float, mach0: float,
                     theta0: float, gamma0: float) -> tuple[float, float, float, float] | None:
    """
    Classical 4th-order Runge-Kutta step for ``(M, x, theta, r)`` along
    a left-running characteristic.

    Port of NASA ``RungeKutta`` (C++ line 3414).  Returns
    ``(M_new, x_new, theta_new, r_new)`` or ``None`` if any sub-derivative
    is non-finite (signals the caller to shrink the step).
    """
    ip = [mach0, x0, theta0, r0]
    k1 = [0.0, 0.0, 0.0, 0.0]
    k2 = [0.0, 0.0, 0.0, 0.0]
    k3 = [0.0, 0.0, 0.0, 0.0]
    k4 = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        k1[i] = h * nasa_deriv(i, r0, ip[0], ip[2], gamma0)
        if not math.isfinite(k1[i]):
            return None
    p = [ip[i] + k1[i] / 2.0 for i in range(4)]
    rmid = r0 + h / 2.0
    for i in range(4):
        k2[i] = h * nasa_deriv(i, rmid, p[0], p[2], gamma0)
        if not math.isfinite(k2[i]):
            return None
    p = [ip[i] + k2[i] / 2.0 for i in range(4)]
    for i in range(4):
        k3[i] = h * nasa_deriv(i, rmid, p[0], p[2], gamma0)
        if not math.isfinite(k3[i]):
            return None
    p = [ip[i] + k3[i] for i in range(4)]
    rend = r0 + h
    out = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        k4[i] = h * nasa_deriv(i, rend, p[0], p[2], gamma0)
        if not math.isfinite(k4[i]):
            return None
        out[i] = ip[i] + (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
    return float(out[0]), float(out[1]), float(out[2]), float(out[3])


def _nasa_deriv4(r0: float, mach0: float, theta0: float,
                 gamma0: float) -> tuple[float, float, float, float] | None:
    """All of :func:`nasa_deriv` in one call, plus the denominator factor.

    Returns ``(dM/dr, dx/dr, dtheta/dr, b - c)`` computed with exactly the
    arithmetic of ``nasa_deriv(i, ...)`` for ``i = 0, 1, 2`` (``dr/dr = 1``
    is implied), or ``None`` where ``nasa_deriv`` returns NaN for ``i = 0``
    or ``i = 2`` (its singular cases).  ``b - c`` is ``+inf`` in the
    near-axis special case.  IBR-53: one call per RK4 stage instead of four
    (the DE integration dominates the fixed-end shooting time), and the stage
    value of ``b - c`` feeds the step guard of :func:`find_point_e`.
    """
    if mach0 <= 1.0:
        mach0 = 1.000001
    mu0 = math.asin(1.0 / mach0)
    if theta0 < 5e-6:
        return 0.0, 0.0, 1.0 / math.tan(mu0), math.inf
    dx = 1.0 / math.tan(theta0 + mu0)
    tan_theta = math.tan(theta0)
    m32 = (mach0 * mach0 - 1.0) ** 1.5
    tt0 = 1.0 + (gamma0 - 1.0) / 2.0 * mach0 * mach0
    tan_max = m32 / (((gamma0 + 1.0) * mach0 * mach0 / 2.0 - 1.0) * mach0 * mach0 + 1.0)
    if abs(tan_theta - tan_max) < 1e-10:
        return None
    a = r0 * math.sin(theta0 + mu0)
    b = 2.0 * m32 / tan_theta
    c = (((gamma0 + 1.0) / 2.0 * mach0 * mach0 - 2.0) * mach0 * mach0 + 2.0)
    D = a * (b - c)
    if abs(D) < 1e-20:
        return None
    dM = -math.sin(theta0 - mu0) * mach0 * (mach0 * mach0 - 1.0) * tt0 / D
    dth = (math.sin(theta0) * ((gamma0 - 1.0) / 2.0 * mach0 ** 4 + 1.0)
           - m32 * math.cos(theta0)) / (mach0 * D)
    return dM, dx, dth, b - c


def _nasa_rk4(h: float, r0: float, x0: float, mach0: float, theta0: float,
              gamma0: float) -> tuple[float, float, float, float, float] | None:
    """:func:`nasa_runge_kutta` with identical arithmetic, plus the minimum
    of the denominator factor ``b - c`` over the four stage evaluations.

    Returns ``(M_new, x_new, theta_new, r_new, min_stage_b_minus_c)`` or
    ``None`` when a stage increment is non-finite (same rule as
    ``nasa_runge_kutta``).
    """
    isf = math.isfinite
    d1 = _nasa_deriv4(r0, mach0, theta0, gamma0)
    if d1 is None:
        return None
    k1M, k1x, k1t = h * d1[0], h * d1[1], h * d1[2]
    if not (isf(k1M) and isf(k1x) and isf(k1t)):
        return None
    rmid = r0 + h / 2.0
    d2 = _nasa_deriv4(rmid, mach0 + k1M / 2.0, theta0 + k1t / 2.0, gamma0)
    if d2 is None:
        return None
    k2M, k2x, k2t = h * d2[0], h * d2[1], h * d2[2]
    if not (isf(k2M) and isf(k2x) and isf(k2t)):
        return None
    d3 = _nasa_deriv4(rmid, mach0 + k2M / 2.0, theta0 + k2t / 2.0, gamma0)
    if d3 is None:
        return None
    k3M, k3x, k3t = h * d3[0], h * d3[1], h * d3[2]
    if not (isf(k3M) and isf(k3x) and isf(k3t)):
        return None
    d4 = _nasa_deriv4(r0 + h, mach0 + k3M, theta0 + k3t, gamma0)
    if d4 is None:
        return None
    k4M, k4x, k4t = h * d4[0], h * d4[1], h * d4[2]
    if not (isf(k4M) and isf(k4x) and isf(k4t)):
        return None
    kr = h * 1.0
    M_new = mach0 + (k1M + 2.0 * k2M + 2.0 * k3M + k4M) / 6.0
    x_new = x0 + (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
    t_new = theta0 + (k1t + 2.0 * k2t + 2.0 * k3t + k4t) / 6.0
    r_new = r0 + (kr + 2.0 * kr + 2.0 * kr + kr) / 6.0
    return (float(M_new), float(x_new), float(t_new), float(r_new),
            float(min(d1[3], d2[3], d3[3], d4[3])))


def _b_minus_c(mach: float, theta: float, gamma: float) -> float:
    """``b - c`` of :func:`nasa_deriv` at ``(M, theta)`` (``+inf`` near the
    axis, where ``nasa_deriv`` uses its regular special case)."""
    mach = max(float(mach), 1.000001)
    if theta < 5e-6:
        return math.inf
    m32 = (mach * mach - 1.0) ** 1.5
    return float(2.0 * m32 / math.tan(theta)
                 - (((gamma + 1.0) / 2.0 * mach * mach - 2.0) * mach * mach + 2.0))


# --- find_point_e step guard (IBR-53 R2-P3) ---------------------------------
#
# Relative Mach change above which one accepted DE step is rejected and
# halved.  Numerical-method choice (step control, not physics): resolved DE
# steps at n_de = 48 change M by about 1-3 % per step, so 5 % binds only on
# the runaway steps that jumped across the dR -> 0 singularity of the NASA
# derivative system (builds/ibr53/r2/walkat.log: isolated BD nodes with
# b - c = +3.6..+19.6 at D but -15..-1.2e5 inside DE).
FIND_POINT_E_MACH_STEP_REL_CAP = 0.05
# DE resolution at which the Mach cap takes its full value; above it the cap
# shrinks in proportion (cap = 0.05 * 48 / n_steps), so refining n_de also
# refines the steep start of a DE whose D lies close to the dR -> 0 boundary
# (with a fixed cap those steps never refine and an n_de study plateaus:
# builds/ibr53/r3/de_conv.log).  Numerical-method choice; 48 is
# variational.FIXED_END_SHOOTING_MIN_DE_POINTS, so the shooting default is
# unaffected.
FIND_POINT_E_MACH_CAP_REFERENCE_STEPS = 48
# Smallest step, relative to r_D, the guard may halve down to before it
# declares that DE cannot advance (b - c -> 0+: Rao's dR = 0, rao1999.pdf PDF
# page 4).  Numerical-method choice: seven decades above the float64
# resolution of r, and far below any resolved DE step (~1e-2 r_D).
FIND_POINT_E_GUARD_MIN_STEP_REL = 1.0e-9


def _find_point_e_guard(p0: MOCNode, bc0: float, rk, gamma: float,
                        mach_cap: float = FIND_POINT_E_MACH_STEP_REL_CAP) -> str | None:
    """Reason to reject an RK4 step from ``p0`` (``None`` = accept).

    Applied only while ``b - c > 0`` at ``p0`` (a DE that starts in Rao's
    invalid region keeps the legacy unguarded behaviour).  A step is rejected
    when ``b - c`` reaches zero at any RK4 stage or at the step end (the step
    jumped across the dR = 0 singularity), when it changes M by more than
    ``FIND_POINT_E_MACH_STEP_REL_CAP``, or when the flow angle changes sign.
    """
    M_new, _, t_new, _, min_stage_bc = rk
    if not (min_stage_bc > 0.0) or not (_b_minus_c(M_new, t_new, gamma) > 0.0):
        return "denominator_sign_change"
    if abs(M_new - p0.M) > mach_cap * p0.M:
        return "mach_jump"
    if p0.theta > 0.0 and t_new <= 0.0:
        return "theta_sign_change"
    return None


# ----------------------------------------------------------------------
#  FindPointE: C+ integration from D until mass(DE) == mass(BD)
# ----------------------------------------------------------------------


def _annular_mdot(p_lo: MOCNode, p_hi: MOCNode) -> float:
    """Trapezoidal annular mass flow between two adjacent DE nodes."""
    dr = p_hi.r - p_lo.r
    if abs(dr) <= 1e-15:
        return 0.0
    dxdr = (p_hi.x - p_lo.x) / dr
    rho_u_avg = 0.5 * (
        p_lo.rho * p_lo.u + p_hi.rho * p_hi.u
        - dxdr * (p_lo.rho * p_lo.v + p_hi.rho * p_hi.v)
    )
    da = math.pi * (p_hi.r * p_hi.r - p_lo.r * p_lo.r)
    return float(rho_u_avg * da)


def find_point_e(
    D: MOCNode,
    mdot_match: float,
    gamma: float,
    n_steps: int = 24,
    base_step_factor: float = 0.05,
    sub_step_factor: float = 0.5,
    max_steps: int | None = None,
    status: dict | None = None,
    stop_on_invalid_d: bool = False,
) -> tuple[list[MOCNode], float]:
    """
    NASA ``FindPointE`` analogue (C++ line 1764).

    Build a left-running characteristic starting at D by stepping the
    NASA derivative system in ``r``.  Accumulate annular mass flow until
    cumulative DE mass equals ``mdot_match``.  The final step is shrunk
    by bisection in ``h`` so the residual ``mass_DE - mass_BD`` is at most
    ``1e-9`` relative.

    Returns ``(de_nodes, mass_DE_total)``.  The first node is D itself.

    ``max_steps`` (IBR-53 R2-P3): defaults to ``max(200, 4 * n_steps)``.
    The mass cap forces at least ``n_steps`` accepted steps, so the former
    fixed 200 truncated every DE once ``n_steps`` approached 200 (n_de = 192
    made every theta_B probe ``too_low``: builds/ibr53/r2/hostconv_25_80.log).
    At the default ``n_steps`` <= 50 the limit is unchanged.

    Step guard (IBR-53 R2-P3): while ``b - c > 0`` at the current node (the
    NASA derivative denominator; Rao's dR > 0, rao1999.pdf PDF page 4), a
    step that reaches ``b - c <= 0`` at an RK4 stage or at its end, that
    changes M by more than ``FIND_POINT_E_MACH_STEP_REL_CAP``, or that flips
    the flow-angle sign is rejected and halved.  These halvings do not use
    the legacy 12-attempt budget; they stop at
    ``FIND_POINT_E_GUARD_MIN_STEP_REL * r_D``.  A DE that cannot advance at
    that step because ``b - c`` would reach zero ends with termination
    ``"radial_increment_vanishes"`` (physically: the control surface stops
    advancing in radius, Rao's invalid region).  Before the guard, a single
    RK4 step could jump across that singularity and return a mass-closed DE
    with ``b - c`` down to -1e5 inside it, which the fixed-end walk then
    misread as a Rao-invalid D (isolated invalid BD nodes with healthy
    neighbours, builds/ibr53/r2/walkat.log).  With ``b - c <= 0`` already at
    D the guard is off (legacy behaviour), unless ``stop_on_invalid_d``.

    ``stop_on_invalid_d`` (fixed-end walk): when ``b - c <= 0`` at D, return
    ``[D]`` at once with termination ``"radial_increment_nonpositive_at_D"``
    -- Rao 1999 PDF page 4: "To obtain positive values of dR along DE, it is
    necessary to have the left-hand side of Eq. (6) greater than zero at
    point D."

    ``status`` (optional, IBR-53): when a dict is passed, its
    ``"termination"`` key is set to how the integration ended --
    ``"mass_closed"`` (the final step was bisected onto ``mdot_match``),
    ``"zero_target"``, ``"max_steps"``, ``"rk_fail"`` (no RK4 step could
    be taken after the step shrinks), ``"radial_increment_vanishes"``,
    ``"radial_increment_nonpositive_at_D"``, ``"nonfinite"`` or ``"stall"``;
    ``"guard_halvings"`` counts the guard rejections.
    Every termination other than ``"mass_closed"``/``"zero_target"``
    returns a DE that is *truncated* (its mass is short of
    ``mdot_match``); callers must not treat its last node as point E.
    """
    def _mark(reason: str) -> None:
        if status is not None:
            status["termination"] = reason

    if max_steps is None:
        max_steps = max(200, 4 * max(int(n_steps), 1))

    if mdot_match <= 0.0:
        _mark("zero_target")
        return [D], 0.0

    nodes: list[MOCNode] = [MOCNode(D.x, D.r, max(D.M, 1.000001), D.theta, gamma)]
    mass_total = 0.0

    p0 = nodes[0]
    target_step = base_step_factor
    bc0 = _b_minus_c(p0.M, p0.theta, gamma)
    if stop_on_invalid_d and not bc0 > 0.0:
        _mark("radial_increment_nonpositive_at_D")
        return nodes, 0.0
    h_guard_min = FIND_POINT_E_GUARD_MIN_STEP_REL * max(abs(float(D.r)), 1e-12)
    mach_cap = FIND_POINT_E_MACH_STEP_REL_CAP * min(
        1.0, FIND_POINT_E_MACH_CAP_REFERENCE_STEPS / max(int(n_steps), 1))
    guard_halvings_total = 0

    # NASA's (commented) intent in FindPointE: accumulate DE in roughly
    # ``nRRCPlus`` equal mass increments (``dMdot = mdotMatch/nRRCPlus``,
    # C++ line ~1900).  Capping each accepted step's annular mass at
    # mdot_match/n_steps guarantees DE carries >= n_steps nodes, which the
    # downstream consumers (CE seeding, length estimate) need; the
    # uncapped path could jump D->E in one RK step on short nozzles.
    dmdot_cap = mdot_match / max(int(n_steps), 1)

    steps_taken = 0
    stalls = 0
    prev_level: int | None = None
    _mark("max_steps")
    while mass_total < mdot_match:
        steps_taken += 1
        if steps_taken > max_steps:
            _mark("max_steps")
            break
        guarded = bc0 > 0.0
        # Choose step length proportional to NASA's sqrt(M0)*sin(theta+mu0)
        # so the trajectory takes roughly equal arc-length jumps.
        mu0 = p0.mu
        ds_step = target_step * math.sqrt(max(p0.M, 1.0)) * abs(math.sin(p0.theta + mu0))
        h0 = max(ds_step, 1e-9)

        def _classify(h_try: float):
            """('ok' | 'cap' | 'basic' | 'guard', rk, guard_reason)."""
            rk_t = _nasa_rk4(h_try, p0.r, p0.x, p0.M, p0.theta, gamma)
            if not (rk_t is not None and rk_t[0] > 1.000001
                    and rk_t[3] > p0.r and math.isfinite(rk_t[0])):
                return "basic", None, None
            if guarded:
                reason = _find_point_e_guard(p0, bc0, rk_t, gamma, mach_cap)
                if reason is not None:
                    return "guard", None, reason
            # Mass-increment cap: shrink the step until this segment
            # carries at most dmdot_cap.
            p_t = MOCNode(float(rk_t[1]), float(rk_t[3]),
                          float(max(rk_t[0], 1.000001)), float(rk_t[2]), gamma)
            if _annular_mdot(p0, p_t) > dmdot_cap:
                return "cap", rk_t, None
            return "ok", rk_t, None

        # Halving scan h = h0 * sub_step_factor**level.  Legacy rule: take
        # the first level whose step passes; cap/basic rejections use the
        # 12-attempt budget (a cap rejection at the 11th attempt is accepted
        # anyway); guard rejections (IBR-53 R2-P3) are budgeted by the
        # minimum step instead.  Speed (IBR-53): the scan starts one level
        # above the previous step's accepted level and climbs while the
        # larger step also passes, instead of re-evaluating every level from
        # h0.  The mass increment grows with h, so for the cap -- the
        # binding rule on a resolved DE -- this selects the same level as
        # the full scan (identical steps; builds/ibr53/r3/fpe_compare.py).
        h_levels = [h0]

        def _h(level: int) -> float:
            while len(h_levels) <= level:
                h_levels.append(h_levels[-1] * sub_step_factor)
            return h_levels[level]

        rk = None
        guard_reason = None
        guard_exhausted = False
        start = 0 if prev_level is None else max(prev_level - 1, 0)
        level = start
        attempts = start
        accepted_level = None
        if start > 0:
            kind, rk_s, reason_s = _classify(_h(start))
            if kind == "ok":
                accepted_level, rk = start, rk_s
                while accepted_level > 0:
                    kind_u, rk_u, _ = _classify(_h(accepted_level - 1))
                    if kind_u != "ok":
                        break
                    accepted_level, rk = accepted_level - 1, rk_u
            else:
                level = start + 1
                if kind == "guard":
                    guard_reason = reason_s
                    if _h(start) * sub_step_factor < h_guard_min:
                        guard_exhausted = True
                    else:
                        guard_halvings_total += 1
                elif kind == "cap" and attempts >= 11:
                    accepted_level, rk = start, rk_s
                else:
                    attempts += 1
        while accepted_level is None and not guard_exhausted and attempts < 12:
            h = _h(level)
            kind, rk_t, reason = _classify(h)
            if kind == "ok":
                accepted_level, rk = level, rk_t
                break
            if kind == "guard":
                guard_reason = reason
                if h * sub_step_factor < h_guard_min:
                    guard_exhausted = True
                    break
                guard_halvings_total += 1
                level += 1
                continue
            if kind == "cap" and attempts >= 11:
                accepted_level, rk = level, rk_t
                break
            attempts += 1
            level += 1
        if accepted_level is None:
            rk = None
        else:
            prev_level = accepted_level
            h = _h(accepted_level)
        if status is not None:
            status["guard_halvings"] = guard_halvings_total
        if rk is None:
            if guard_exhausted and guard_reason in ("denominator_sign_change",
                                                    "mach_jump"):
                _mark("radial_increment_vanishes")
            else:
                _mark("rk_fail")
            break
        Mnew, xnew, theta_new, rnew = rk[:4]
        if not (math.isfinite(Mnew) and math.isfinite(xnew)
                and math.isfinite(theta_new) and math.isfinite(rnew)):
            _mark("nonfinite")
            break
        p_next = MOCNode(float(xnew), float(rnew),
                         float(max(Mnew, 1.000001)),
                         float(theta_new), gamma)
        dmdot = _annular_mdot(p0, p_next)
        if dmdot <= 0.0:
            stalls += 1
            if stalls > 5:
                _mark("stall")
                break
            nodes.append(p_next)
            p0 = p_next
            bc0 = _b_minus_c(p0.M, p0.theta, gamma)
            continue
        stalls = 0

        if mass_total + dmdot < mdot_match:
            nodes.append(p_next)
            mass_total += dmdot
            p0 = p_next
            bc0 = _b_minus_c(p0.M, p0.theta, gamma)
            continue

        # Final step: bisect h in [0, h] so that mass_total + dmdot = mdot_match.
        # Bisection is simpler than secant here and immune to the secant
        # corner case where err_new < 0 doesn't update p_hi.
        h_lo = 0.0
        h_hi = h
        best_p = p_next
        best_dmdot = dmdot
        for _ in range(40):
            h_mid = 0.5 * (h_lo + h_hi)
            rk_new = _nasa_rk4(h_mid, p0.r, p0.x, p0.M, p0.theta, gamma)
            if rk_new is None or (
                    guarded and _find_point_e_guard(p0, bc0, rk_new, gamma,
                                                    mach_cap) is not None):
                h_hi = h_mid
                continue
            Mn, xn, tn, rn = rk_new[:4]
            if not all(math.isfinite(v) for v in (Mn, xn, tn, rn)) or rn <= p0.r:
                h_hi = h_mid
                continue
            p_mid = MOCNode(float(xn), float(rn),
                            float(max(Mn, 1.000001)), float(tn), gamma)
            dmdot_mid = _annular_mdot(p0, p_mid)
            err_mid = (mass_total + dmdot_mid) - mdot_match
            if err_mid < 0:
                h_lo = h_mid
            else:
                h_hi = h_mid
                best_p = p_mid
                best_dmdot = dmdot_mid
            if (h_hi - h_lo) / max(h, 1e-12) < 1e-10:
                break
            if abs(err_mid) / max(mdot_match, 1e-12) < 1e-9:
                # IBR-53: accept the trial that met the 1e-9 closure on
                # EITHER side.  The former ``err_mid >= 0`` guard broke out
                # with best_p still at an earlier overshooting point (when
                # every trial so far had err < 0, the initial full step),
                # returning closures up to ~2e-6 (eps 6/L90, theta_B 21 deg,
                # gamma 1.4: builds/ibr53/optb/validity_probe2.log).
                best_p = p_mid
                best_dmdot = dmdot_mid
                break
        nodes.append(best_p)
        mass_total += best_dmdot
        _mark("mass_closed")
        break

    return nodes, float(mass_total)


def _nasa_deriv_denominator_factor(node: MOCNode, gamma: float) -> float:
    """Return ``b - c`` of :func:`nasa_deriv`'s denominator at ``node``.

    ``nasa_deriv`` divides by ``D = r sin(theta+mu) (b - c)`` with
    ``b = 2 (M^2-1)^1.5 / tan(theta)`` and
    ``c = ((gamma+1)/2 M^2 - 2) M^2 + 2``, so ``dr/dM`` and ``dr/dtheta``
    along DE are proportional to ``b - c``: the control surface stops
    advancing in radius where ``b - c`` reaches zero.  That is Rao's dR = 0
    boundary (rao1999.pdf PDF page 4, Eq. (5)).  Returns ``+inf`` at the
    near-axis special case (``theta < 5e-6``), where ``nasa_deriv`` uses its
    regular axis limit.
    """
    mach = max(float(node.M), 1.000001)
    theta = float(node.theta)
    if theta < 5e-6:
        return math.inf
    m32 = (mach * mach - 1.0) ** 1.5
    b = 2.0 * m32 / math.tan(theta)
    c = (((gamma + 1.0) / 2.0 * mach * mach - 2.0) * mach * mach + 2.0)
    return float(b - c)


# --- sigma-parametrised DE march (IBR-53 W5 / S8 stage 3) -------------------
#
# Per-step caps of the regular-parameter DE march (numerical-method choices,
# step control only): the flow-angle change per step mirrors the kernel's
# production row step (kernel_dtheta_limit_deg 0.25), the relative Mach
# change per step is FIND_POINT_E_MACH_STEP_REL_CAP, and the annular mass per
# step is capped at mdot/n_steps exactly as in find_point_e, so a resolved DE
# carries >= n_steps nodes.  The step is halved while the realised mass of a
# step exceeds 1.5x the cap (the mass rate grows from zero at a D on the
# b - c = 0 boundary).
DE_SIGMA_DTHETA_CAP_RAD = math.radians(0.25)
DE_SIGMA_MASS_CAP_SLACK = 1.5


def _de_sigma_rhs(r: float, M: float, theta: float, gamma: float):
    """Host form of ``rao_ift._de_sigma_rhs``: d(x, r, M, theta)/d sigma.

    NASA ``Deriv`` (:func:`nasa_deriv`) gives d(M, theta)/dr with the
    denominator ``r sin(theta+mu)(b - c)``, singular on Rao's dR = 0
    boundary (rao1999.pdf PDF p4, Eq. (5)).  Multiplying through by that
    denominator is a regular parametrisation of the same characteristic
    ODE (the same curve wherever ``b - c > 0``); at ``b - c = 0`` the state
    still moves (dM, dtheta finite) while dr = dx = 0.
    """
    M = max(float(M), 1.000001)
    mu = math.asin(1.0 / M)
    m2 = M * M
    m32 = (m2 - 1.0) ** 1.5
    tt0 = 1.0 + 0.5 * (gamma - 1.0) * m2
    bc = 2.0 * m32 / math.tan(theta) - ((0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0)
    dM = -math.sin(theta - mu) * M * (m2 - 1.0) * tt0
    dth = (math.sin(theta) * (0.5 * (gamma - 1.0) * m2 * m2 + 1.0)
           - m32 * math.cos(theta)) / M
    dr = r * math.sin(theta + mu) * bc
    dx = r * math.cos(theta + mu) * bc
    return dx, dr, dM, dth


def _de_sigma_rk4(h: float, x: float, r: float, M: float, th: float, gamma: float):
    k1 = _de_sigma_rhs(r, M, th, gamma)
    k2 = _de_sigma_rhs(r + 0.5 * h * k1[1], M + 0.5 * h * k1[2], th + 0.5 * h * k1[3], gamma)
    k3 = _de_sigma_rhs(r + 0.5 * h * k2[1], M + 0.5 * h * k2[2], th + 0.5 * h * k2[3], gamma)
    k4 = _de_sigma_rhs(r + h * k3[1], M + h * k3[2], th + h * k3[3], gamma)
    xn = x + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
    rn = r + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
    Mn = M + h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0
    thn = th + h * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]) / 6.0
    return xn, rn, Mn, thn


def _annular_mdot_regular(p_lo: MOCNode, p_hi: MOCNode) -> float:
    """:func:`_annular_mdot` without ``(x1 - x0)/(r1 - r0)``:
    ``pi (r0 + r1) [(ru0 + ru1)(r1 - r0) - (rv0 + rv1)(x1 - x0)] / 2``
    (algebraically identical; finite for a step that starts with dr = 0)."""
    ru0, rv0 = p_lo.rho * p_lo.u, p_lo.rho * p_lo.v
    ru1, rv1 = p_hi.rho * p_hi.u, p_hi.rho * p_hi.v
    return float(0.5 * math.pi * (p_lo.r + p_hi.r)
                 * ((ru0 + ru1) * (p_hi.r - p_lo.r) - (rv0 + rv1) * (p_hi.x - p_lo.x)))


def find_point_e_sigma(
    D: MOCNode,
    mdot_match: float,
    gamma: float,
    n_steps: int = 24,
    max_steps: int | None = None,
    status: dict | None = None,
) -> tuple[list[MOCNode], float]:
    """C+ line DE from ``D`` in the regular parameter sigma until the DE mass
    equals ``mdot_match`` (IBR-53 W5 / S8 stage 3: the Rao 1999 DEF branch).

    Same curve and the same trapezoidal mass as :func:`find_point_e` where
    ``b - c > 0``, but RK4 in sigma (``_de_sigma_rhs``) instead of r, so the
    march can start ON the valid-region boundary ``b - c = 0`` (dR = 0 at D,
    rao1999.pdf PDF p4) -- the post-jump state of the DEF closure (d)
    (``def_branch.def_jump``).  Step size: the smallest of the per-step caps
    ``DE_SIGMA_DTHETA_CAP_RAD``, ``FIND_POINT_E_MACH_STEP_REL_CAP`` (relative
    M) and ``mdot_match / n_steps`` (mass, with ``DE_SIGMA_MASS_CAP_SLACK``).
    The last step is bisected so ``|mass_DE - mdot_match| <= 1e-9 mdot``.

    ``status["termination"]``: ``"mass_closed"``, ``"zero_target"``,
    ``"radial_increment_vanishes"`` (``b - c <= 0`` at a node after D, i.e.
    dR <= 0: DE turns back toward the axis, a limiting line -- Rao's invalid
    region), ``"max_steps"``, ``"nonfinite"``.  ``status["min_bc_after_D"]``
    is the smallest ``b - c`` over the nodes after D.
    """
    def _mark(reason: str) -> None:
        if status is not None:
            status["termination"] = reason

    if max_steps is None:
        max_steps = max(400, 8 * max(int(n_steps), 1))
    if mdot_match <= 0.0:
        _mark("zero_target")
        return [D], 0.0
    p0 = MOCNode(float(D.x), float(D.r), max(float(D.M), 1.000001), float(D.theta), gamma)
    nodes = [p0]
    mass_total = 0.0
    dm_cap = mdot_match / max(int(n_steps), 1)
    min_bc = math.inf
    _mark("max_steps")
    for _ in range(max_steps):
        _, dr_s, dM_s, dth_s = _de_sigma_rhs(p0.r, p0.M, p0.theta, gamma)
        caps = [DE_SIGMA_DTHETA_CAP_RAD / max(abs(dth_s), 1e-300),
                FIND_POINT_E_MACH_STEP_REL_CAP * p0.M / max(abs(dM_s), 1e-300)]
        dx_s = dr_s / math.tan(p0.theta + p0.mu)
        dm_rate = abs(2.0 * math.pi * p0.r * (p0.rho * p0.u * dr_s - p0.rho * p0.v * dx_s))
        if dm_rate > 0.0:
            caps.append(dm_cap / dm_rate)
        h = min(caps)
        for _halve in range(40):
            xn, rn, Mn, thn = _de_sigma_rk4(h, p0.x, p0.r, p0.M, p0.theta, gamma)
            if not all(math.isfinite(v) for v in (xn, rn, Mn, thn)):
                h *= 0.5
                continue
            p_next = MOCNode(float(xn), float(rn), float(max(Mn, 1.000001)), float(thn), gamma)
            dm = _annular_mdot_regular(p0, p_next)
            if dm > DE_SIGMA_MASS_CAP_SLACK * dm_cap and mass_total + dm < mdot_match:
                h *= 0.5
                continue
            break
        else:
            _mark("nonfinite")
            break
        if not all(math.isfinite(v) for v in (xn, rn, Mn, thn)):
            _mark("nonfinite")
            break
        bc_next = _b_minus_c(p_next.M, p_next.theta, gamma)
        min_bc = min(min_bc, bc_next)
        if status is not None:
            status["min_bc_after_D"] = float(min_bc)
        if not bc_next > 0.0 or p_next.r < p0.r:
            nodes.append(p_next)
            _mark("radial_increment_vanishes")
            break
        if mass_total + dm < mdot_match:
            nodes.append(p_next)
            mass_total += dm
            p0 = p_next
            continue
        # Final step: bisect s in [0, h] onto the mass target.
        s_lo, s_hi = 0.0, h
        best_p, best_dm = p_next, dm
        for _ in range(60):
            s_mid = 0.5 * (s_lo + s_hi)
            xm, rm, Mm, thm = _de_sigma_rk4(s_mid, p0.x, p0.r, p0.M, p0.theta, gamma)
            p_mid = MOCNode(float(xm), float(rm), float(max(Mm, 1.000001)), float(thm), gamma)
            dm_mid = _annular_mdot_regular(p0, p_mid)
            err = mass_total + dm_mid - mdot_match
            if err < 0.0:
                s_lo = s_mid
            else:
                s_hi = s_mid
                best_p, best_dm = p_mid, dm_mid
            if abs(err) <= 1e-9 * mdot_match:
                best_p, best_dm = p_mid, dm_mid
                break
            if (s_hi - s_lo) <= 1e-14 * h:
                break
        nodes.append(best_p)
        mass_total += best_dm
        _mark("mass_closed")
        break
    return nodes, float(mass_total)


def fixed_end_de_trial_validity(
    mass_BD: float,
    de_nodes: list[MOCNode],
    mass_DE: float,
    termination: str | None,
    gamma: float,
    *,
    exclude_start_margin: bool = False,
) -> dict:
    """Classify one fixed-end DE trial (IBR-53 F2).

    A trial is *valid* only when (i) ``find_point_e`` closed the mass match
    (termination ``"mass_closed"``) with
    ``|mass_DE - mass_BD| / mass_BD <= FIXED_END_DE_MASS_CLOSURE_REL_TOL``
    -- Rao 1999 (PDF page 4) integrates DE "until the integrated mass flow
    matches that through BD" -- and (ii) the NASA derivative denominator
    factor ``b - c`` stays positive at every DE node, i.e. DE advances with
    positive radial increment (Rao 1999 PDF page 4: otherwise "point D is in
    the invalid region").  An invalid trial carries no information about the
    sign of the exit-radius residual.

    R2-P3: ``physical`` separates Rao's invalid region from numerical
    truncation.  It is True when ``b - c <= 0`` at D or at any DE node, or
    when ``find_point_e`` could not advance because ``b - c`` reached zero
    (termination ``"radial_increment_vanishes"``) -- Rao 1999 PDF page 4:
    "when the simultaneous solution of Eqs. (2) and (3) does not yield a
    positive radial increment dR further computations are not possible".
    Any other invalid trial (``max_steps``, ``rk_fail``, ``stall``, ...) is
    ``numerical``: it is still rejected, but it is not evidence that D lies in
    the invalid region and must not count in the D-branch label.
    """
    closure = (
        abs(mass_DE - mass_BD) / mass_BD if mass_BD > 0.0 else math.nan
    )
    margins = [_nasa_deriv_denominator_factor(n, gamma) for n in de_nodes]
    # IBR-53 S8 (DEF closure (d)): a DE that starts ON the valid-region
    # boundary (the post-jump state, b - c = 0 at D' by construction) is
    # judged on the nodes after D' only.
    judged = margins[1:] if exclude_start_margin else margins
    finite = [m for m in judged if math.isfinite(m)]
    min_margin = min(finite) if finite else math.inf
    margin_at_d = margins[0] if margins else math.nan
    reasons: list[str] = []
    if termination not in ("mass_closed",):
        reasons.append(f"de_truncated:{termination}")
    if not (math.isfinite(closure)
            and closure <= FIXED_END_DE_MASS_CLOSURE_REL_TOL):
        reasons.append("mass_not_matched")
    physical = bool(
        not min_margin > 0.0
        or termination in ("radial_increment_vanishes",
                           "radial_increment_nonpositive_at_D")
    )
    if physical:
        reasons.append("radial_increment_nonpositive")
    return {
        "valid": not reasons,
        "physical": physical,
        "numerical": bool(reasons) and not physical,
        "reasons": tuple(reasons),
        "mass_closure_rel": float(closure),
        "min_denominator_factor": float(min_margin),
        "denominator_factor_at_D": float(margin_at_d),
        "termination": termination,
    }


def _d_walk_topology_invariant(
    bd_rrc: list[MOCNode],
    walk_codes: list[str],
    selected_lo_index: int,
    gamma: float,
) -> dict:
    """Topology invariant of the fixed-end D walk (IBR-53 R3-P2).

    ``walk_codes[i]`` classifies BD node ``i`` as ``"V"`` (valid DE trial),
    ``"P"`` (Rao-invalid: ``b - c <= 0`` at D or along DE) or ``"N"``
    (numerically truncated DE, no information); node 0 is B.

    Measured structure (builds/ibr53/b3/walk_band.log, eps 30 and 14, gamma
    1.4, n_de 192): ``b - c`` at the BD nodes is positive next to B (low
    M), has one interior minimum, and grows again toward the axis (``b``
    scales as ``1/tan(theta)``).  The Rao-invalid D locations are the nodes
    where it is negative: ONE contiguous band that nucleates at that minimum
    when theta_B rises, widens, and ends the branch when its axis-side edge
    reaches the fixed-end root D (rao1999.pdf PDF p4: "Point D is on the
    boundary of the valid region").  The raw count of invalid nodes upstream
    of D is the band's width, a continuous function of the design, not a
    branch identity.

    Returned fields:

    * ``n_invalid_runs_before_selected`` -- maximal runs of ``"P"`` nodes
      (separated by at least one valid node; ``"N"`` nodes neither start
      nor split a run) upstream of the selected bracket's lower node.
    * ``bd_bc_min_index`` -- the BD node with the smallest ``b - c`` (B and
      the axis node excluded), where the band nucleates.
    * ``d_axis_side_of_bc_minimum`` -- the selected D lies axis-side of it.
    * ``d_at_band_edge`` -- no valid node lies between the last upstream run
      and the selected bracket (D is the first valid node after the band:
      the band is about to reach D).
    * ``d_walk_branch_id`` -- ``max(runs, 1 if axis-side else 0)``: the
      index of the valid run of BD that holds D, counting the band at the
      ``b - c`` minimum as present (possibly empty) whenever D is axis-side
      of it.  It is invariant while the band nucleates and widens between B
      and D, and changes only when D moves to another valid run (wall-side
      of the band, or beyond a second band).  This is the identity used by
      the warm-start acceptance in :func:`_set_theta_b_fixed_end_bracketed`.
    """
    s_lo = int(selected_lo_index)
    runs: list[list[int]] = []
    open_run: list[int] | None = None
    for i, code in enumerate(walk_codes):
        if code == "P":
            if open_run is None:
                open_run = [i, i]
                runs.append(open_run)
            else:
                open_run[1] = i
        elif code == "V":
            open_run = None
    runs_before = [r for r in runs if r[1] < s_lo]
    bc = [_nasa_deriv_denominator_factor(n, gamma) for n in bd_rrc]
    interior = [i for i in range(1, len(bd_rrc) - 1) if math.isfinite(bc[i])]
    i_min = min(interior, key=lambda i: bc[i]) if interior else None
    axis_side = bool(i_min is not None and i_min < s_lo)
    at_edge = bool(
        runs_before
        and all(walk_codes[j] != "V" for j in range(runs_before[-1][1] + 1, s_lo))
    )
    return {
        "n_invalid_runs_before_selected": len(runs_before),
        "invalid_runs_before_selected": [tuple(r) for r in runs_before],
        "selected_bracket_lo_index": s_lo,
        "bd_bc_min_index": i_min,
        "bd_bc_min_value": (None if i_min is None else float(bc[i_min])),
        "d_axis_side_of_bc_minimum": axis_side,
        "d_at_band_edge": at_edge,
        "d_walk_branch_id": int(max(len(runs_before), 1 if axis_side else 0)),
    }


# ----------------------------------------------------------------------
#  CalcLRCDE: outer secant on xD enforcing Rao stationarity
# ----------------------------------------------------------------------


def _calc_lrc_de_fixed_end(
    evaluate,
    bd_rrc: list[MOCNode],
    bd_flow_nodes: tuple,
    mass_along_bd: np.ndarray,
    theta_B_value: float,
    r_E: float,
    Rt: float,
    gamma: float,
    pa_over_p0: float,
    trial_validity: dict | None = None,
) -> RaoTopology:
    """NASA ``CalcLRCDE`` FIXEDEND branch (C++ lines 1560-1610).

    Walk D inward along the actual BD grid nodes until the inner residual
    ``(r_E_found - r_E)/r_E`` changes sign from negative to positive, then
    polish between the bracketing nodes (C++ tolerance 1e-7, 60 iters).

    IBR-53 F2: ``evaluate`` returns NaN for an *invalid* trial (a DE that is
    truncated, not mass-matched, or that stops advancing in radius -- Rao
    1999 PDF p4's invalid region).  An invalid node resets the walk, so a
    bracket only ever joins two ADJACENT valid nodes; the old walk skipped
    invalid nodes and could bracket straight across the invalid band, which
    produced the spurious theta_E 33-39 deg branch (builds/ibr53 inner
    profile at theta_B 30 deg).

    Fail semantics: if even D = B (zero BD mass, E = B) overshoots the
    target radius the kernel is over-expanded -> :class:`ThetaBTooHigh`
    (C++ ``SEC_FAIL_HIGH``).  If no valid node reaches the target radius
    the kernel carries too little expansion -> :class:`ThetaBTooLow`.  If
    valid nodes on both sides of the target exist but are separated only by
    invalid nodes -> :class:`FixedEndInvalidRegion`.  If the polish cannot
    close ``r_E`` to ``FIXED_END_INNER_ACCEPT_REL_TOL`` ->
    :class:`FixedEndInnerNotConverged`.
    """
    arcs = _bd_arc_lengths(bd_rrc)
    total = float(arcs[-1])
    if total <= 1e-15:
        raise RaoKernelError("BD has zero arc length")
    node_fracs = [float(a / total) for a in arcs]

    # Pre-check at D = B (C++: param_err[0] = r[0][j] - rMatch).
    err_b = (bd_rrc[0].r - r_E) / max(abs(r_E), 1e-12)
    if err_b > 0.0:
        raise ThetaBTooHigh(
            f"wall point B (r={bd_rrc[0].r:.6g}) already exceeds the target "
            f"exit radius {r_E:.6g}; lower theta_B"
        )

    # Walk D inward along grid nodes and retain every sign-changing
    # interval between ADJACENT valid nodes.  ``find_point_e`` is adaptive;
    # on coarse/folded BD rows an isolated trial can take a different
    # integration branch and produce a very large, non-physical radius
    # jump.  Select the interval whose endpoints are closest to zero, the
    # discrete analogue of NASA's local secant walk.
    prev_frac = node_fracs[0]
    prev_err = err_b
    prev_i = 0
    # (lo_frac, lo_err, hi_frac, hi_err, lo_index, hi_index)
    brackets: list[tuple[float, float, float, float, int, int]] = []
    n_invalid = 0
    seen_valid_negative = err_b < 0.0
    seen_valid_positive_after_gap = False
    gap_since_negative = False
    invalid_fracs: list[float] = []
    n_numerical_invalid = 0
    # Round-4 review: positive evidence of Rao's invalid region (a DE trial
    # classified ``physical``) among the invalid nodes that separate a valid
    # negative trial from the NEXT valid trial when that one is positive
    # (the crossing hidden in the gap), and over the whole walk.
    n_physical_evidence = 0
    gap_physical = False          # since the last valid node
    last_valid_err = err_b
    crossing_gap_physical = False
    min_bc_at_D_invalid = math.inf
    # R3-P2: per-node walk code -- "V" valid, "P" Rao-invalid (dR <= 0,
    # physical), "N" numerically invalid (truncated DE; carries no
    # information about the invalid region).
    walk_codes: list[str] = ["V"]  # node 0 is B itself (err_b, no DE)
    for i in range(1, len(bd_rrc)):
        frac_i = node_fracs[i]
        err_i, *_ = evaluate(frac_i)
        if not math.isfinite(err_i):
            n_invalid += 1
            # R2-P3: only Rao-invalid nodes (dR <= 0) define the D-branch
            # label; a numerically truncated DE is rejected but not counted.
            v_i = (trial_validity or {}).get(float(max(0.0, min(frac_i, 1.0))))
            if v_i is None or v_i.get("physical", True):
                invalid_fracs.append(float(frac_i))
                walk_codes.append("P")
            else:
                n_numerical_invalid += 1
                walk_codes.append("N")
            if v_i is not None and v_i.get("physical"):
                n_physical_evidence += 1
                gap_physical = True
                bc_d = v_i.get("denominator_factor_at_D")
                if bc_d is not None and math.isfinite(bc_d):
                    min_bc_at_D_invalid = min(min_bc_at_D_invalid, float(bc_d))
            prev_err = math.nan
            if seen_valid_negative:
                gap_since_negative = True
            continue
        walk_codes.append("V")
        if err_i >= 0.0 and last_valid_err < 0.0 and not math.isfinite(prev_err):
            # Valid negative, invalid gap, valid positive: the crossing lies
            # in the gap.
            crossing_gap_physical = crossing_gap_physical or gap_physical
        gap_physical = False
        last_valid_err = err_i
        if err_i < 0.0:
            seen_valid_negative = True
            gap_since_negative = False
        elif gap_since_negative:
            seen_valid_positive_after_gap = True
        if math.isfinite(prev_err) and prev_err * err_i <= 0.0:
            brackets.append((prev_frac, prev_err, frac_i, err_i, prev_i, i))
        prev_frac, prev_err, prev_i = frac_i, err_i, i
    if not brackets:
        walk_evidence = {
            "n_bd_nodes": len(bd_rrc),
            "n_invalid_walk_nodes": int(n_invalid),
            "n_numerical_invalid_walk_nodes": int(n_numerical_invalid),
            "n_physical_evidence_nodes": int(n_physical_evidence),
            "min_bc_at_D_of_physical_nodes": (
                None if not math.isfinite(min_bc_at_D_invalid)
                else float(min_bc_at_D_invalid)),
            "walk_codes": "".join(walk_codes),
        }
        if seen_valid_positive_after_gap:
            raise FixedEndInvalidRegion(
                f"the exit radius {r_E:.6g} is crossed only across "
                f"{n_invalid} invalid BD node(s) (DE not mass-matched or "
                "dR <= 0): no valid D for this theta_B (Rao 1999 PDF p4 "
                "invalid region)"
                + ("" if crossing_gap_physical else
                   "; no physical (dR <= 0) evidence in the gap: truncated "
                   "DE trials only"),
                physical=crossing_gap_physical,
                evidence=dict(walk_evidence, all_nodes_invalid=False),
            )
        if "V" not in walk_codes[1:]:
            # Round-4 review: every BD node beyond B is invalid (seen at
            # theta_B 34-35 deg, gamma 1.4, far above the valid branch).
            # There is no valid trial, hence no length-sign information; the
            # former ThetaBTooLow gave it the overlength (+) surrogate.
            all_physical = n_physical_evidence == len(bd_rrc) - 1
            raise FixedEndInvalidRegion(
                f"no BD node beyond B gives a valid DE trial ({n_invalid} "
                f"invalid node(s), {n_physical_evidence} with dR <= 0 "
                "evidence): no valid D for this theta_B"
                + (" (Rao 1999 PDF p4 invalid region)" if all_physical else ""),
                physical=all_physical,
                evidence=dict(walk_evidence, all_nodes_invalid=True),
            )
        raise ThetaBTooLow(
            f"no valid D along BD reaches the target exit radius {r_E:.6g} "
            f"(last valid r_E error {prev_err:.3g}; {n_invalid} invalid "
            "node(s)); raise theta_B"
        )
    bracket = min(
        brackets,
        key=lambda values: (
            max(abs(values[1]), abs(values[3])),
            abs(values[1]) + abs(values[3]),
            values[2] - values[0],
        ),
    )

    # Keep the sign-changing bracket.  The former unbracketed secant update
    # replaced the negative endpoint with the positive endpoint after the
    # first iteration; for the M3.5 reference it then returned an E radius
    # about 0.3 % short while reporting the result as the fixed-end solution.
    # A safeguarded regula-falsi/bisection is inexpensive relative to the DE
    # integration and preserves NASA's stated fixed-end contract.
    lo, err_lo, hi, err_hi, bracket_lo_index, _ = bracket
    packed_lo = evaluate(lo)
    packed_hi = evaluate(hi)
    err_lo = float(packed_lo[0])
    err_hi = float(packed_hi[0])
    last_frac = lo if abs(err_lo) <= abs(err_hi) else hi
    last_packed = packed_lo if abs(err_lo) <= abs(err_hi) else packed_hi
    n_polish_invalid = 0
    for _ in range(60):
        if abs(float(last_packed[0])) <= 1e-7:
            break
        if not (math.isfinite(err_lo) and math.isfinite(err_hi)):
            break
        denom = err_hi - err_lo
        frac = (
            hi - err_hi * (hi - lo) / denom
            if abs(denom) > 1e-15 else 0.5 * (lo + hi)
        )
        # Regula falsi can pin one endpoint on a strongly curved residual;
        # force a bisection whenever it hugs either edge of the bracket.
        width = hi - lo
        if (
            not math.isfinite(frac)
            or frac <= lo + 0.05 * width
            or frac >= hi - 0.05 * width
        ):
            frac = 0.5 * (lo + hi)
        packed = evaluate(frac)
        err = float(packed[0])
        if not math.isfinite(err):
            n_polish_invalid += 1
            frac = 0.5 * (lo + hi)
            packed = evaluate(frac)
            err = float(packed[0])
        if not math.isfinite(err):
            n_polish_invalid += 1
            break
        if abs(err) < abs(float(last_packed[0])):
            last_frac = frac
            last_packed = packed
        if err_lo * err <= 0.0:
            hi, err_hi, packed_hi = frac, err, packed
        else:
            lo, err_lo, packed_lo = frac, err, packed
        if hi - lo <= 1e-10:
            break

    residual_final, mass_BD_final, D_final, de_nodes, mass_DE_final, _ = last_packed
    if not (math.isfinite(residual_final)
            and abs(residual_final) <= FIXED_END_INNER_ACCEPT_REL_TOL):
        raise FixedEndInnerNotConverged(
            "fixed-end D placement did not close the exit radius: best "
            f"|r_E - Re|/Re = {abs(residual_final):.3g} > "
            f"{FIXED_END_INNER_ACCEPT_REL_TOL:.1e} "
            f"({n_polish_invalid} invalid polish trial(s))"
        )
    de_flow_nodes = tuple(node.to_flow_node() for node in de_nodes)
    cf = surface_thrust_coefficient(de_nodes, gamma, Rt, pa_over_p0)
    d_arc = float(last_frac)
    theta_control = float(np.mean([node.theta for node in de_nodes]))
    final_validity = (trial_validity or {}).get(float(max(0.0, min(d_arc, 1.0))))
    topology_invariant = _d_walk_topology_invariant(
        bd_rrc, walk_codes, bracket_lo_index, gamma)
    walk_diagnostics = {
        "n_bd_nodes": len(bd_rrc),
        "n_invalid_walk_nodes": int(n_invalid),
        "n_numerical_invalid_walk_nodes": int(n_numerical_invalid),
        "n_brackets": len(brackets),
        "n_polish_invalid": int(n_polish_invalid),
        "selected_bracket_fracs": (float(bracket[0]), float(bracket[2])),
        # Rao-invalid (dR <= 0) walk nodes upstream of the selected bracket.
        # Diagnostic only (R3-P3 review): after the R2-P3 step guard the
        # physical invalid nodes form one contiguous band whose WIDTH grows
        # continuously with theta_B (0 -> 32 nodes over 0.44 deg at eps 30,
        # gamma 1.4, with x_E monotone; builds/ibr53/a3/xesweep_e30.json), so
        # this count is not a branch identity.  Use ``d_walk_branch_id``.
        "n_invalid_before_selected": int(
            sum(1 for fr in invalid_fracs if fr < float(bracket[0]))
        ),
        **topology_invariant,
        "final_mass_closure_rel": (
            None if final_validity is None
            else final_validity["mass_closure_rel"]
        ),
        "final_min_denominator_factor": (
            None if final_validity is None
            else final_validity["min_denominator_factor"]
        ),
        # Boundary margin (R3-P2 (4)): b - c at the selected D.  Rao 1999
        # (rao1999.pdf PDF p4): the boundary function must be positive at D;
        # "When this function reaches zero, dR must be zero ... Point D is on
        # the boundary of the valid region".
        "final_denominator_factor_at_D": (
            None if final_validity is None
            else final_validity["denominator_factor_at_D"]
        ),
    }
    return RaoTopology(
        B=bd_rrc[0].to_flow_node(),
        BD=bd_flow_nodes,
        D=D_final.to_flow_node(),
        DE=de_flow_nodes,
        E=de_nodes[-1].to_flow_node(),
        d_fraction=float(d_arc),
        mass_BD=float(mass_BD_final),
        mass_DE=float(mass_DE_final),
        thrust_coefficient=float(cf),
        theta_control=float(theta_control),
        theta_B=float(theta_B_value),
        rao_stationarity_residual=float(
            residual_final if math.isfinite(residual_final) else math.nan
        ),
        walk_diagnostics=walk_diagnostics,
    )


def _rao_theta_calc(state: MOCNode, gamma: float, pa_over_p0: float) -> float:
    """Compute the Rao theta_E condition (NASA CalcLRCDE).

    NASA eq. 14:
        theta_E = 0.5 * asin( 2*(p_E - p_amb) / (rho_E * V_E^2 * tan(mu_E)) )

    In stagnation-normalised units we drop the unit conversions; the
    argument simplifies to ``2*(p_E - pa)/(rho_E*V_E^2*tan(mu_E))``.
    """
    if state.M <= 1.0:
        return float("nan")
    denom = state.rho * state.V * state.V * math.tan(state.mu)
    if denom <= 0.0:
        return float("nan")
    arg = 2.0 * (state.p - pa_over_p0) / denom
    if not (-1.0 <= arg <= 1.0):
        return float("nan")
    return 0.5 * math.asin(arg)


def calc_lrc_de(
    kernel: MOCKernel | list[MOCNode] | tuple,
    *,
    x_E: float,
    r_E: float,
    gamma: float,
    Rt: float,
    epsilon: float,
    pa_over_p0: float = 0.0,
    n_points: int = 24,
    end_condition: str = "rao_free",
    bd_interpolation: str = "linear",
    d_closure: str = "valid",
    def_max_turn_deg: float | None = None,
) -> RaoTopology:
    """
    NASA ``CalcLRCDE`` analogue (C++ line 1472).

    Secant-iterate on the location of D along the last RRC of the kernel.
    The inner residual depends on ``end_condition`` (NASA's ``nType``):

    ``"rao_free"`` (C++ ``nType == RAO``)
        Rao's free-exit stationarity: ``(theta_E - theta_calc)/theta_calc``
        with ``theta_calc`` from Rao eq. 14 evaluated at E.  Nozzle length
        is an *output*; ``x_E``/``r_E`` do not constrain the topology.
    ``"fixed_end"`` (C++ ``nType == FIXEDEND``)
        The DE endpoint must land on the prescribed exit radius:
        ``param_err = r_E_found - r_E``.  This is the branch a fixed
        (L, epsilon) design point needs; the *length* mismatch is then the
        outer ``set_theta_b`` parameter, mirroring NASA's SetThetaB /
        CalcLRCDE division of labour (C++ lines 294-470 and 1560-1610).
        Raises :class:`ThetaBTooHigh` when even D=B overshoots ``r_E``
        (C++ ``SEC_FAIL_HIGH``) and :class:`ThetaBTooLow` when no D along
        BD reaches it (the kernel carries too little expansion).

    The Mach-line geometry of DE is enforced by NASA's derivative system
    (``nasa_deriv``), and the mass closure ``mass_BD = mass_DE`` is
    enforced by ``find_point_e``.

    ``kernel`` may be a :class:`MOCKernel`, a wall-first list of
    :class:`MOCNode`, or a wall-first tuple/list of :class:`FlowNode`
    objects (legacy path).  When called with a non-kernel sequence the
    function falls back to a single-shot solve using the supplied curve
    as BD and skips the outer secant.

    ``bd_interpolation`` (IBR-53 W2): ``"linear"`` (default, the NASA rule
    :func:`calc_mdot_bd_grid`) or ``"c1"`` (:func:`calc_mdot_bd_c1`, cubic
    Hermite in BD arc length; ``fixed_end`` only -- the ``rao_free`` path
    stays pinned to the NASA oracle).

    ``d_closure`` (IBR-53 W5 / S8 stage 3): ``"valid"`` (default; Rao's
    valid-region construction, unchanged) or ``"def_rao1999"`` (Rao, Beck
    and Booth 1999 discontinuous exit flow, ``fixed_end`` only; see
    :mod:`def_branch` for the closure choices).  In DEF mode every D trial
    takes the pre-jump state D' from the BD rule and applies
    :func:`def_branch.def_jump` (no jump where ``b - c >= 0`` at D'; else the
    isentropic compression onto ``b - c = 0``, refused above
    ``def_max_turn_deg``, default ``def_branch.DEF_MAX_TURN_DEG``); DE is
    marched from the post-jump state with :func:`find_point_e_sigma` (the
    post-jump state sits on the dR = 0 boundary, where the r-stepped
    :func:`find_point_e` is singular) and must keep ``b - c > 0`` after D'.
    The BD mass runs from B to D' (closure (e)).  The returned topology's
    ``D`` is the pre-jump node on BD, ``DE[0]`` the post-jump node at the
    same position, and ``walk_diagnostics["def_jump"]`` records the jump.
    """
    if end_condition not in ("rao_free", "fixed_end"):
        raise ValueError(
            f"end_condition must be 'rao_free' or 'fixed_end', "
            f"got {end_condition!r}"
        )
    if bd_interpolation not in BD_INTERPOLATION_MODES:
        raise ValueError(
            f"bd_interpolation must be one of {BD_INTERPOLATION_MODES}, "
            f"got {bd_interpolation!r}")
    if bd_interpolation != "linear" and end_condition != "fixed_end":
        raise ValueError("bd_interpolation='c1' is implemented for "
                         "end_condition='fixed_end' only")
    if d_closure not in D_CLOSURES:
        raise ValueError(f"d_closure must be one of {D_CLOSURES}, got {d_closure!r}")
    if d_closure != "valid" and end_condition != "fixed_end":
        raise ValueError("d_closure='def_rao1999' is implemented for "
                         "end_condition='fixed_end' only")
    _bd_rule = calc_mdot_bd_c1 if bd_interpolation == "c1" else calc_mdot_bd_grid
    bd_rrc, mass_along_bd, theta_B_value = _resolve_bd_and_massflow(
        kernel, gamma, x_E, r_E,
    )
    if len(bd_rrc) < 2:
        raise ValueError("kernel BD must contain at least two nodes")

    bd_flow_nodes = tuple(node.to_flow_node() for node in bd_rrc)

    Me = mach_from_area_ratio(epsilon, gamma, supersonic=True)
    Pe_ideal = isentropic_pressure_ratio(Me, gamma)
    cf_target = thrust_coefficient(Me, gamma, Pe_ideal, pa_over_p0, epsilon)

    trial_validity: dict[float, dict] = {}
    trial_jumps: dict[float, object] = {}
    if d_closure == "def_rao1999":
        from lrekit.components.nozzle.solvers import def_branch as _def

        _max_turn = (_def.DEF_MAX_TURN_DEG if def_max_turn_deg is None
                     else float(def_max_turn_deg))

    def evaluate_def(frac: float):
        # Rao 1999 DEF trial (S8 stage 3): D' on BD, jump, sigma-marched DE.
        f_clamped = float(max(0.0, min(frac, 1.0)))
        mass_BD, D_pre, _, _ = _bd_rule(bd_rrc, mass_along_bd, f_clamped)
        nan = float("nan")
        try:
            jump = _def.def_jump(float(D_pre.M), float(D_pre.theta), gamma,
                                 max_turn_deg=_max_turn)
        except ValueError as exc:
            jump = None
            jump_detail = str(exc)
        else:
            jump_detail = jump.detail
        trial_jumps[f_clamped] = jump
        if jump is None or jump.status == "refused":
            trial_validity[f_clamped] = {
                "valid": False, "physical": True, "numerical": False,
                "reasons": ("def_jump_refused",), "mass_closure_rel": nan,
                "min_denominator_factor": nan,
                "denominator_factor_at_D": float(_b_minus_c(D_pre.M, D_pre.theta, gamma)),
                "termination": "def_jump_refused", "detail": jump_detail,
            }
            return nan, mass_BD, D_pre, [D_pre], 0.0, nan
        D_post = MOCNode(float(D_pre.x), float(D_pre.r), float(jump.M_post),
                         float(jump.theta_post), gamma)
        de_status: dict = {}
        de_nodes, mass_DE = find_point_e_sigma(
            D_post, mass_BD, gamma, n_steps=n_points, status=de_status)
        E = de_nodes[-1]
        residual = (E.r - r_E) / max(abs(r_E), 1e-12)
        validity = fixed_end_de_trial_validity(
            mass_BD, de_nodes, mass_DE, de_status.get("termination"), gamma,
            exclude_start_margin=True)
        trial_validity[f_clamped] = validity
        if not validity["valid"]:
            residual = nan
        return residual, mass_BD, D_pre, de_nodes, mass_DE, nan

    def evaluate(frac: float):
        if d_closure == "def_rao1999":
            return evaluate_def(frac)
        f_clamped = float(max(0.0, min(frac, 1.0)))
        mass_BD, D, _, _ = _bd_rule(bd_rrc, mass_along_bd, f_clamped)
        de_status: dict = {}
        de_nodes, mass_DE = find_point_e(
            D, mass_BD, gamma, n_steps=n_points, status=de_status,
            stop_on_invalid_d=(end_condition == "fixed_end"),
        )
        E = de_nodes[-1]
        if end_condition == "fixed_end":
            # NASA FIXEDEND: absolute exit-radius mismatch, normalised by
            # r_E so the 1e-7 tolerance below is scale-free.
            residual = (E.r - r_E) / max(abs(r_E), 1e-12)
            theta_calc = float("nan")
            # IBR-53 F2: a truncated / non-mass-matched DE, or one that
            # stops advancing in radius (Rao 1999 PDF p4 invalid region),
            # has no meaningful E.  Mark it NaN so the walk never brackets
            # across it.
            validity = fixed_end_de_trial_validity(
                mass_BD, de_nodes, mass_DE,
                de_status.get("termination"), gamma,
            )
            trial_validity[f_clamped] = validity
            if not validity["valid"]:
                residual = float("nan")
        else:
            theta_calc = _rao_theta_calc(E, gamma, pa_over_p0)
            if math.isnan(theta_calc) or theta_calc <= 0.0:
                residual = float("nan")
            else:
                residual = (E.theta - theta_calc) / theta_calc
        return residual, mass_BD, D, de_nodes, mass_DE, theta_calc

    if end_condition == "fixed_end":
        topo = _calc_lrc_de_fixed_end(
            evaluate, bd_rrc, bd_flow_nodes, mass_along_bd,
            theta_B_value, r_E, Rt, gamma, pa_over_p0,
            trial_validity=trial_validity,
        )
        if bd_interpolation != "linear" and topo.walk_diagnostics is not None:
            # Read by topology.build_bde_topology so its D matches this one.
            topo.walk_diagnostics["bd_interpolation"] = bd_interpolation
        if d_closure == "def_rao1999" and topo.walk_diagnostics is not None:
            jump = trial_jumps.get(float(max(0.0, min(topo.d_fraction, 1.0))))
            topo.walk_diagnostics["d_closure"] = d_closure
            topo.walk_diagnostics["de_integrator"] = "sigma_rk4"
            topo.walk_diagnostics["def_jump"] = (
                None if jump is None else {
                    "status": jump.status, "M_pre": jump.M_pre,
                    "theta_pre": jump.theta_pre, "M_post": jump.M_post,
                    "theta_post": jump.theta_post, "turn_rad": jump.turn_rad,
                    "nu_pre": jump.nu_pre, "nu_post": jump.nu_post,
                    "margin_pre": jump.margin_pre, "margin_post": jump.margin_post,
                    "oblique_shock_p0_ratio": jump.oblique_shock_p0_ratio,
                    "max_turn_deg": _max_turn,
                })
        return topo

    # NASA-style bracket: scan from next-to-wall to next-to-axis along
    # BD by arc-length fraction.  Skip points where DE integration
    # cannot yield a valid Rao theta_calc.
    n_scan = max(len(bd_rrc), 16)
    bracket_fracs: list[float] = []
    bracket_errs: list[float] = []
    bracket_packs: list[tuple] = []
    for frac in np.linspace(0.05, 0.98, n_scan):
        packed = evaluate(float(frac))
        residual = packed[0]
        if math.isnan(residual):
            continue
        bracket_fracs.append(float(frac))
        bracket_errs.append(float(residual))
        bracket_packs.append(packed)
    if len(bracket_errs) < 2:
        raise RuntimeError("calc_lrc_de: could not bracket Rao stationarity")

    # Find a sign change (positive to negative as we move inward).
    sign_idx = None
    for k in range(1, len(bracket_errs)):
        if bracket_errs[k - 1] * bracket_errs[k] < 0.0:
            sign_idx = k
            break
    if sign_idx is None:
        sign_idx = int(np.argmin(np.abs(bracket_errs)))
        x0 = bracket_fracs[max(sign_idx - 1, 0)]
        x1 = bracket_fracs[sign_idx]
    else:
        x0 = bracket_fracs[sign_idx - 1]
        x1 = bracket_fracs[sign_idx]

    e0_packed = evaluate(x0)
    e1_packed = evaluate(x1)
    err0 = e0_packed[0]
    err1 = e1_packed[0]
    last_packed = e1_packed
    for _ in range(60):
        if math.isnan(err0) or math.isnan(err1) or err0 == err1:
            break
        x2 = x1 - err1 * (x1 - x0) / (err1 - err0)
        x2 = max(0.0, min(x2, 1.0))
        packed = evaluate(x2)
        err2 = packed[0]
        if math.isnan(err2):
            x2 = 0.5 * (x0 + x1)
            packed = evaluate(x2)
            err2 = packed[0]
        last_packed = packed
        if abs(err2) < 1e-7:
            break
        x0, err0 = x1, err1
        x1, err1 = x2, err2

    residual_final, mass_BD_final, D_final, de_nodes, mass_DE_final, _ = last_packed
    de_flow_nodes = tuple(node.to_flow_node() for node in de_nodes)
    cf = surface_thrust_coefficient(de_nodes, gamma, Rt, pa_over_p0)
    d_arc = _arc_position_of_D(bd_rrc, D_final.x)
    theta_control = float(np.mean([node.theta for node in de_nodes]))

    return RaoTopology(
        B=bd_rrc[0].to_flow_node(),
        BD=bd_flow_nodes,
        D=D_final.to_flow_node(),
        DE=de_flow_nodes,
        E=de_nodes[-1].to_flow_node(),
        d_fraction=float(d_arc),
        mass_BD=float(mass_BD_final),
        mass_DE=float(mass_DE_final),
        thrust_coefficient=float(cf),
        theta_control=float(theta_control),
        theta_B=float(theta_B_value),
        rao_stationarity_residual=float(residual_final if math.isfinite(residual_final) else math.nan),
    )


def _arc_position_of_D(bd_rrc: list[MOCNode], xD: float) -> float:
    """Return fractional arc-length location of D along BD."""
    if len(bd_rrc) < 2:
        return 0.0
    seg_lengths = [
        math.hypot(p1.x - p0.x, p1.r - p0.r)
        for p0, p1 in zip(bd_rrc[:-1], bd_rrc[1:])
    ]
    total = float(sum(seg_lengths))
    if total <= 1e-15:
        return 0.0
    accum = 0.0
    for p0, p1, ds in zip(bd_rrc[:-1], bd_rrc[1:], seg_lengths):
        if ds <= 1e-15:
            continue
        bracket_low = min(p0.x, p1.x)
        bracket_high = max(p0.x, p1.x)
        if bracket_low - 1e-12 <= xD <= bracket_high + 1e-12:
            ratio = abs(xD - p0.x) / max(abs(p1.x - p0.x), 1e-15)
            return float(min(max((accum + ratio * ds) / total, 0.0), 1.0))
        accum += ds
    return 1.0


# ----------------------------------------------------------------------
#  CalcBDERegion: first post-kernel BFE slice
# ----------------------------------------------------------------------


def _insert_node_on_bd(
    bd_rrc: list[MOCNode],
    D: FlowNode,
) -> tuple[list[MOCNode], int]:
    """Return the full BD row containing D exactly, plus D's index."""
    if len(bd_rrc) < 2:
        raise ValueError("BD row must contain at least two nodes")
    best_i = 1
    best_dist = float("inf")
    d_xy = np.array([D.x, D.r], dtype=float)
    for i, (p0, p1) in enumerate(zip(bd_rrc[:-1], bd_rrc[1:]), start=1):
        a = np.array([p0.x, p0.r], dtype=float)
        b = np.array([p1.x, p1.r], dtype=float)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-24:
            t = 0.0
        else:
            t = float(np.clip(np.dot(d_xy - a, ab) / denom, 0.0, 1.0))
        proj = a + t * ab
        dist = float(np.linalg.norm(d_xy - proj))
        if dist < best_dist:
            best_dist = dist
            best_i = i
    tol = 1e-10
    if math.hypot(D.x - bd_rrc[best_i].x, D.r - bd_rrc[best_i].r) <= tol:
        return list(bd_rrc), best_i
    if math.hypot(D.x - bd_rrc[best_i - 1].x, D.r - bd_rrc[best_i - 1].r) <= tol:
        return list(bd_rrc), best_i - 1
    d_node = MOCNode(
        x=float(D.x), r=float(D.r), M=float(max(D.M, 1.000001)),
        theta=float(D.theta), gamma=float(bd_rrc[0].gamma),
    )
    row = list(bd_rrc[:best_i]) + [d_node] + list(bd_rrc[best_i:])
    return row, best_i


def _moc_to_char_point(node: MOCNode, gamma: float) -> CharPoint:
    """Convert a NASA-port node to the characteristic helper representation."""
    return _char_point_from_values(
        float(node.x), float(node.r), float(node.theta),
        float(max(node.M, 1.000001)), float(gamma),
    )


def _flow_to_moc_node(node: FlowNode, gamma: float) -> MOCNode:
    return MOCNode(
        float(node.x), float(node.r), float(max(node.M, 1.000001)),
        float(node.theta), float(gamma),
    )


def _calc_bde_back_point(
    previous_row: list[MOCNode],
    current_row: list[MOCNode | None],
    i: int,
    gamma: float,
    *,
    conv_tol: float = 1e-10,
    max_iter: int = 50,
) -> MOCNode | None:
    """Port one point from NASA ``CalcBDERegion`` (C++ line 3258)."""
    p1 = previous_row[i]
    p2 = current_row[i + 1]
    if p2 is None:
        return None
    if not all(math.isfinite(float(value)) for point in (p1, p2)
               for value in (point.x, point.r, point.M, point.theta)):
        return None

    M1 = max(float(p1.M), 1.000001)
    M2 = max(float(p2.M), 1.000001)
    TH1 = float(p1.theta)
    TH2 = float(p2.theta)
    s1 = _nasa_l_dy_dx(TH1, math.asin(1.0 / M1))
    s2 = _nasa_r_dy_dx(TH2, math.asin(1.0 / M2))
    A1 = _nasa_calc_A(M1, gamma)
    A2 = _nasa_calc_A(M2, gamma)
    B1 = _nasa_calc_B(M1, TH1, p1.r)
    R1 = _nasa_calc_R(M1, TH1, p1.r)
    B2 = _nasa_calc_B(M2, TH2, p2.r)
    b2 = _nasa_calc_b(M2, TH2, p2.r)
    R2 = _nasa_calc_R(M2, TH2, p2.r)
    RS2 = _nasa_calc_R_star(M2, TH2, p2.r)

    s3lrc = s1
    s3rrc = s2
    b3 = b2
    B3 = B1
    R3 = R1
    RS3 = _nasa_calc_R_star(M1, TH1, p1.r)
    A3 = 0.5 * (A1 + A2)
    x3_old = r3_old = m3_old = theta3_old = 9.9
    x3 = r3 = M3 = TH3 = 9.9

    for _ in range(max_iter):
        slope13 = _nasa_tan_avg(s1, s3lrc)
        slope23 = _nasa_tan_avg(s2, s3rrc)
        denom = slope23 - slope13
        if abs(denom) < 1e-14:
            return None
        x3 = (
            p1.r - p2.r - slope13 * p1.x + slope23 * p2.x
        ) / denom
        if abs(s2) <= abs(s1):
            r3 = p2.r + slope23 * (x3 - p2.x)
        else:
            r3 = p1.r + slope13 * (x3 - p1.x)

        if abs(b2) <= abs(RS2):
            T2 = (x3 - p2.x) * (b2 + b3)
        else:
            T2 = (r3 - p2.r) * (RS3 + RS2)
        if abs(B1) <= abs(R1):
            T1 = (x3 - p1.x) * (B1 + B3)
        else:
            T1 = (r3 - p1.r) * (R3 + R1)

        denom_m = A1 + A2 + 2.0 * A3
        if abs(denom_m) < 1e-14:
            return None
        M3 = (
            2.0 * (TH2 - TH1)
            + M2 * (A2 + A3)
            + M1 * (A1 + A3)
            + T1
            + T2
        ) / denom_m
        if not math.isfinite(M3) or M3 < 1.0:
            return None
        A3 = _nasa_calc_A(M3, gamma)
        TH3 = 0.5 * (TH1 + TH2) + 0.25 * (
            M2 * (A3 + A2)
            - M1 * (A1 + A3)
            - M3 * (A2 - A1)
            + T2
            - T1
        )
        if TH3 != 0.0:
            TH3 = max(TH3, 0.0)
        if not all(math.isfinite(value) for value in (x3, r3, M3, TH3)):
            return None

        mu3 = math.asin(1.0 / max(M3, 1.000001))
        s3lrc = _nasa_l_dy_dx(TH3, mu3)
        s3rrc = _nasa_r_dy_dx(TH3, mu3)
        B3 = _nasa_calc_B(M3, TH3, r3)
        b3 = _nasa_calc_b(M3, TH3, r3)
        R3 = _nasa_calc_R(M3, TH3, r3)
        RS3 = _nasa_calc_R_star(M3, TH3, r3)

        x_err = _finite_iteration_change(x3, x3_old)
        r_err = _finite_iteration_change(r3, r3_old)
        M_err = _finite_iteration_change(M3, m3_old)
        T_err = _finite_iteration_change(TH3, theta3_old)
        x3_old = x3
        r3_old = r3
        m3_old = M3
        theta3_old = TH3
        if max(x_err, r_err, M_err, T_err) <= conv_tol:
            return MOCNode(float(x3), float(r3), float(M3), float(TH3), float(gamma))

    return None


def _calc_remaining_mesh_row(
    previous_full_row: list[MOCNode],
    current_seed_row: list[MOCNode],
    iD: int,
    gamma: float,
) -> tuple[list[MOCNode] | None, bool, bool]:
    """Port one ``CalcRemainingMesh`` row below the known DE point.

    Returns ``(row, negative_r_truncated, topology_truncated)``.
    ``negative_r_truncated`` is
    True when the interior march stopped early because the unit process
    produced a negative-radius point; NASA's source then closes the row at
    the axis and continues, so the row is still usable but shorter than the
    nominal ``iLast[j-1] + 1`` length.  Callers must not treat such rows as
    fully marched.
    """
    if len(current_seed_row) != iD + 1:
        raise ValueError("current_seed_row must contain wall through DE")
    if len(previous_full_row) <= iD:
        return None, False, False

    current = list(current_seed_row)
    prev_chars = [_moc_to_char_point(node, gamma) for node in previous_full_row]
    previous_reached_axis = abs(float(previous_full_row[-1].r)) <= 1e-12

    # NASA sets iLast[j] = iLast[j-1] + 1 and computes interior points for
    # iD+1 <= i < iLast[j].  The final index is closed by CalcAxialMeshPoint.
    truncated = False
    topology_truncated = False

    def signed_cell_area(candidate: MOCNode, index: int) -> float:
        polygon = (
            previous_full_row[index - 1],
            previous_full_row[index],
            candidate,
            current[index - 1],
        )
        return 0.5 * sum(
            float(a.x) * float(b.r) - float(a.r) * float(b.x)
            for a, b in zip(polygon, polygon[1:] + polygon[:1])
        )

    seed_areas = [
        signed_cell_area(current[index], index)
        for index in range(1, min(len(current), len(previous_full_row)))
    ]
    nonzero_seed_areas = [area for area in seed_areas if abs(area) > 1e-24]
    orientation = (
        math.copysign(1.0, float(np.median(nonzero_seed_areas)))
        if nonzero_seed_areas else 1.0
    )

    while len(current) < len(previous_full_row):
        curr_chars = [_moc_to_char_point(node, gamma) for node in current]
        point = solve_interior_point(
            curr_chars[-1], prev_chars[len(current)], gamma,
            axisymmetric=True, tol=1e-10, max_iter=50,
        )
        # ``solve_interior_point`` regularizes a negative-radius predictor to
        # r=0.  Treat that as the same near-axis event as the NASA unit
        # process's explicit negative-r return, then close from the last
        # genuinely off-axis node.
        negative_r = float(point.r) <= 1e-12
        if negative_r:
            truncated = True
            break
        index = len(current)
        area = orientation * signed_cell_area(
            MOCNode.from_char_point(point, gamma), index
        )
        prev_edge = math.hypot(
            float(previous_full_row[index].x - previous_full_row[index - 1].x),
            float(previous_full_row[index].r - previous_full_row[index - 1].r),
        )
        cross_edge = math.hypot(
            float(current[index - 1].x - previous_full_row[index - 1].x),
            float(current[index - 1].r - previous_full_row[index - 1].r),
        )
        area_tol = 1e-12 * max(prev_edge * cross_edge, 1e-24)
        if area <= area_tol:
            topology_truncated = True
            break
        current.append(MOCNode.from_char_point(point, gamma))

    # A zero/reversed cell is a characteristic caustic, not an axis point.
    # Do not draw a synthetic C- segment through it.  Once a predecessor was
    # caustic-truncated, later rows inherit that finite valid frontier rather
    # than pretending the auxiliary continuation still reaches the axis.
    if topology_truncated or not previous_reached_axis:
        return current, truncated, topology_truncated

    curr_chars = [_moc_to_char_point(node, gamma) for node in current]
    axis = solve_axis_point(
        curr_chars[-1], gamma,
        axisymmetric=True, tol=1e-10, max_iter=50,
    )
    current.append(MOCNode.from_char_point(axis, gamma))
    return current, truncated, topology_truncated


def _de_cumulative_mass(de_nodes: list[MOCNode]) -> list[float]:
    """Mass accumulated along DE, matching ``FindPointE`` conventions."""
    masses = [0.0]
    for p0, p1 in zip(de_nodes[:-1], de_nodes[1:]):
        dmdot = _annular_mdot(p0, p1)
        masses.append(masses[-1] + max(0.0, float(dmdot)))
    return masses


def _wall_contour_segment_mdot(p0: MOCNode, p1: MOCNode) -> float:
    """Signed segment mass used by NASA ``CalcWallContour``.

    ``p0`` is the lower/axis-side point and ``p1`` is the upper/wall-side
    point.  This intentionally differs from ``calc_massflow_along_rrc``:
    the C++ wall crop uses a minus sign on the transverse flux term and
    does not wrap the segment integral in ``fabs``.
    """
    dr = p1.r - p0.r
    if abs(dr) <= 1e-15:
        return 0.0
    dxdr = (p1.x - p0.x) / dr
    rho_u_avg = 0.5 * (
        p0.rho * p0.u + p1.rho * p1.u
        - dxdr * (p0.rho * p0.v + p1.rho * p1.v)
    )
    da = math.pi * (p1.r * p1.r - p0.r * p0.r)
    return float(rho_u_avg * da)


def _interp_moc_node(p0: MOCNode, p1: MOCNode, ratio: float) -> MOCNode:
    """Linear interpolation from ``p0`` to ``p1`` in physical/state space."""
    t = float(max(0.0, min(1.0, ratio)))
    gamma = p0.gamma + t * (p1.gamma - p0.gamma)
    return MOCNode(
        x=float(p0.x + t * (p1.x - p0.x)),
        r=float(p0.r + t * (p1.r - p0.r)),
        M=float(max(p0.M + t * (p1.M - p0.M), 1.000001)),
        theta=float(p0.theta + t * (p1.theta - p0.theta)),
        gamma=float(gamma),
    )


def _wall_point_on_segment(
    lower: MOCNode,
    upper: MOCNode,
    mdot0: float,
    mdot_match: float,
) -> MOCNode | None:
    """Secant/bisection wall point between lower and upper row nodes."""
    scale = max(abs(float(mdot_match)), 1e-12)

    def err_for_ratio(ratio: float) -> float:
        candidate = _interp_moc_node(lower, upper, ratio)
        return (
            mdot0 + _wall_contour_segment_mdot(lower, candidate)
            - mdot_match
        ) / scale

    err_lo = err_for_ratio(0.0)
    err_hi = err_for_ratio(1.0)
    if not (math.isfinite(err_lo) and math.isfinite(err_hi)):
        return None
    if abs(err_lo) <= 1e-10:
        return lower
    if abs(err_hi) <= 1e-10:
        return upper
    if err_lo * err_hi > 0.0:
        seg = _wall_contour_segment_mdot(lower, upper)
        if abs(seg) <= 1e-15:
            return None
        return _interp_moc_node(lower, upper, (mdot_match - mdot0) / seg)

    lo = 0.0
    hi = 1.0
    r0 = lo
    r1 = hi
    e0 = err_lo
    e1 = err_hi
    best = 0.5
    for _ in range(50):
        if e0 != e1:
            r2 = r1 - e1 * (r1 - r0) / (e1 - e0)
        else:
            r2 = 0.5 * (lo + hi)
        if not math.isfinite(r2) or r2 <= lo or r2 >= hi:
            r2 = 0.5 * (lo + hi)
        e2 = err_for_ratio(r2)
        if not math.isfinite(e2):
            return None
        best = r2
        if abs(e2) <= 1e-10 or hi - lo <= 1e-10:
            break
        if err_lo * e2 <= 0.0:
            hi = r2
            err_hi = e2
        else:
            lo = r2
            err_lo = e2
        r0, e0 = r1, e1
        r1, e1 = r2, e2
    return _interp_moc_node(lower, upper, best)


def _calc_wall_contour_rows(
    bd_full_row: list[MOCNode],
    bfe_full_rows: list[list[MOCNode]],
    de_masses: list[float],
    iD: int,
    gamma: float,
    *,
    close_de_mass: bool = False,
    closure_out: dict | None = None,
) -> tuple[list[list[MOCNode]], list[MOCNode], bool]:
    """Port NASA ``CalcWallContour`` and retain only the physical B-D-E strip.

    The mass match uses indices ``0..iD``.  Nodes beyond ``iD`` are the
    auxiliary DE-to-axis continuation and are not part of the nozzle's
    B-D-E region, so they must not leak into ``grid_rows`` or field audits.

    ``close_de_mass`` (IBR-53 round 3, S12 a; numerical-method choice, used
    by the DEF wall only): the last row's wall node is E itself, while the
    other rows are matched against ``mass_bd_grid - de_masses[j + 1]``.  The
    two totals come from different quadratures (``calc_massflow_along_rrc``
    on the BD grid vs ``_de_cumulative_mass`` on the DE nodes), so their
    relative mismatch (eps 4.524, gamma 1.24, DEF L48: 7.2e-4 at prod24,
    3.1e-4 at prod36; independent of the DE resolution) is otherwise dumped
    into the final wall segment, whose tangency error grows as DE is
    refined (-3.98 deg at 192 DE points, -4.25 deg at 384).  With
    ``close_de_mass`` the cumulative DE masses are scaled by
    ``mass_bd_grid / de_masses[-1]`` so E and the mass-matched nodes lie on
    the same streamline.  ``closure_out["scale"]`` receives the factor.
    """
    if not bfe_full_rows:
        return [], [], False
    if len(de_masses) < len(bfe_full_rows) + 1:
        return bfe_full_rows, [row[0] for row in bfe_full_rows], False

    bd_massflow = calc_massflow_along_rrc(bd_full_row, gamma)
    if iD >= len(bd_massflow):
        return bfe_full_rows, [row[0] for row in bfe_full_rows], False
    mass_bd_grid = float(bd_massflow[0] - bd_massflow[iD])
    if close_de_mass and float(de_masses[-1]) > 0.0 and mass_bd_grid > 0.0:
        scale = mass_bd_grid / float(de_masses[-1])
        de_masses = [float(m) * scale for m in de_masses]
        if closure_out is not None:
            closure_out["scale"] = float(scale)

    cropped_rows: list[list[MOCNode]] = []
    wall_nodes: list[MOCNode] = []
    complete = True
    last_post = len(bfe_full_rows) - 1

    for j, row in enumerate(bfe_full_rows):
        if len(row) <= iD:
            complete = False
            cropped_rows.append(row)
            wall_nodes.append(row[0])
            continue
        if j == last_post:
            cropped = list(row[iD:iD + 1])
            cropped_rows.append(cropped)
            wall_nodes.append(cropped[0])
            continue

        mdot_match = mass_bd_grid - float(de_masses[j + 1])
        if mdot_match <= 1e-12:
            cropped = list(row[iD:iD + 1])
            cropped_rows.append(cropped)
            wall_nodes.append(cropped[0])
            continue

        mdot = 0.0
        mdot0 = 0.0
        lower_idx = iD
        lower = row[lower_idx]
        found: tuple[int, MOCNode] | None = None
        for upper_idx in range(iD - 1, -1, -1):
            upper = row[upper_idx]
            segment_mdot = _wall_contour_segment_mdot(lower, upper)
            mdot += segment_mdot
            if mdot < mdot_match:
                lower = upper
                lower_idx = upper_idx
                mdot0 = mdot
                continue
            wall = _wall_point_on_segment(
                lower, upper, mdot0, mdot_match,
            )
            if wall is None:
                complete = False
                break
            found = (upper_idx, wall)
            break

        if found is None:
            complete = False
            cropped_rows.append(row)
            wall_nodes.append(row[0])
            continue
        upper_idx, wall = found
        cropped = [wall] + list(row[upper_idx + 1:iD + 1])
        cropped_rows.append(cropped)
        wall_nodes.append(wall)

    return cropped_rows, wall_nodes, complete


def def_fan_nodes(D_pre, D_post, gamma: float, *,
                  dtheta_max_rad: float = DEF_FAN_DTHETA_MAX_RAD) -> list[MOCNode]:
    """Interior rays of the centred compression fan at D' (IBR-53 S8 stage 4).

    Rao, Beck and Booth 1999 (rao1999.pdf PDF p5): "a bundle of isentropic
    compression waves coalescing at point D'".  The waves are right-running
    and cross the left-running control surface DE, so ``theta - nu`` is
    conserved across them (def_branch closure (c)): ray ``k`` of ``n`` has
    ``theta_k = theta_pre + (k/n) turn`` and ``nu_k = nu_pre + (k/n) turn``,
    ``n = ceil(|turn| / dtheta_max_rad)``.  Returns rays ``1..n-1`` (the
    pre-jump state is the BD node at D', the post-jump state is ``DE[0]``),
    all at the position of D'.
    """
    turn = float(D_post.theta) - float(D_pre.theta)
    if not (math.isfinite(turn) and turn < 0.0):
        return []
    n = max(1, int(math.ceil(abs(turn) / float(dtheta_max_rad) - 1e-12)))
    nu_pre = float(prandtl_meyer(max(float(D_pre.M), 1.000001), gamma))
    nodes = []
    for k in range(1, n):
        frac = k / n
        nu_k = nu_pre + frac * turn
        M_k = float(mach_from_prandtl_meyer(nu_k, gamma))
        nodes.append(MOCNode(float(D_pre.x), float(D_pre.r), max(M_k, 1.000001),
                             float(D_pre.theta) + frac * turn, float(gamma)))
    return nodes


def calc_bde_region(kernel: MOCKernel, topology: RaoTopology, *,
                    def_fan_dtheta_max_rad: float = DEF_FAN_DTHETA_MAX_RAD,
                    def_close_de_mass: bool = False) -> BDERegion:
    """Port NASA ``CalcBDERegion`` for the wall-to-DE post-kernel rows.

    This back-calculates the region bounded by wall-B, BD, and DE, then
    runs the first source-shaped ports of ``CalcRemainingMesh`` and
    ``CalcWallContour`` so callers can compare a BFE-family artifact
    without claiming NASA-reference parity.

    IBR-53 S8 stage 4: for a ``d_closure="def_rao1999"`` topology whose
    D' jump is nonzero (``walk_diagnostics["def_jump"]["status"] ==
    "jump"``; ``topology.D`` pre-jump on BD, ``topology.DE[0]`` post-jump at
    the same position) the centred compression fan of :func:`def_fan_nodes`
    is inserted at D' as zero-mass rows between BD and the first DE row, so
    the wall turns through the compression (``def_fan_rows`` counts them,
    the post-jump ray ``DE[0]`` included).  Every other topology is
    unchanged.
    """
    bd_full_row, iD = _insert_node_on_bd(kernel.bd, topology.D)
    bd_seed_row = bd_full_row[:iD + 1]
    de_nodes = [
        MOCNode(float(node.x), float(node.r), float(max(node.M, 1.000001)),
                float(node.theta), float(kernel.gamma))
        for node in topology.DE
    ]
    if not de_nodes:
        return BDERegion(rows=(), iD=iD, complete_remaining_mesh=False)
    fan_rows = 0
    walk = getattr(topology, "walk_diagnostics", None) or {}
    jump = walk.get("def_jump") if walk.get("d_closure") == "def_rao1999" else None
    if (isinstance(jump, dict) and jump.get("status") == "jump"
            and math.hypot(de_nodes[0].x - topology.D.x,
                           de_nodes[0].r - topology.D.r) <= 1e-9):
        fan = def_fan_nodes(topology.D, de_nodes[0], float(kernel.gamma),
                            dtheta_max_rad=def_fan_dtheta_max_rad)
        D_pre_node = MOCNode(float(topology.D.x), float(topology.D.r),
                             float(max(topology.D.M, 1.000001)),
                             float(topology.D.theta), float(kernel.gamma))
        de_nodes = [D_pre_node] + fan + de_nodes
        fan_rows = len(fan) + 1
    elif math.hypot(de_nodes[0].x - topology.D.x, de_nodes[0].r - topology.D.r) > 1e-9:
        de_nodes.insert(0, MOCNode(
            float(topology.D.x), float(topology.D.r),
            float(max(topology.D.M, 1.000001)), float(topology.D.theta),
            float(kernel.gamma),
        ))

    rows: list[tuple[FlowNode, ...]] = []
    bfe_full_rows: list[list[MOCNode]] = []
    previous_seed = bd_seed_row
    previous_full = bd_full_row
    negative_r_truncations = 0
    topology_truncations = 0
    for de_node in de_nodes[1:]:
        current: list[MOCNode | None] = [None] * (iD + 1)
        current[iD] = de_node
        for i in range(iD - 1, -1, -1):
            point = _calc_bde_back_point(previous_seed, current, i, kernel.gamma)
            if point is None:
                return BDERegion(
                    rows=tuple(rows), iD=iD, complete_remaining_mesh=False,
                    negative_r_truncated_rows=negative_r_truncations,
                    topology_truncated_rows=topology_truncations,
                    def_fan_rows=fan_rows,
                )
            current[i] = point
        completed = [node for node in current if node is not None]
        rows.append(tuple(node.to_flow_node() for node in completed))
        remaining, row_truncated, row_topology_truncated = _calc_remaining_mesh_row(
            previous_full, completed, iD, kernel.gamma,
        )
        if row_truncated:
            negative_r_truncations += 1
        if row_topology_truncated:
            topology_truncations += 1
        if remaining is None:
            return BDERegion(
                rows=tuple(rows), iD=iD,
                grid_rows=tuple(
                    tuple(node.to_flow_node() for node in row)
                    for row in bfe_full_rows
                ),
                full_grid_rows=tuple(
                    tuple(node.to_flow_node() for node in row)
                    for row in bfe_full_rows
                ),
                complete_remaining_mesh=False,
                negative_r_truncated_rows=negative_r_truncations,
                topology_truncated_rows=topology_truncations,
                def_fan_rows=fan_rows,
            )
        bfe_full_rows.append(remaining)
        previous_seed = completed
        previous_full = remaining

    de_masses = _de_cumulative_mass(de_nodes)
    # IBR-53 round 3 (S12 a): ``def_close_de_mass`` closes the D'-E mass of
    # the wall crop on the BD mass (see _calc_wall_contour_rows); applied
    # only to a DEF topology with a jump (fan rows present), so every
    # valid-region construction is bit-identical.
    closure: dict = {}
    cropped_rows, wall_nodes, wall_complete = _calc_wall_contour_rows(
        bd_full_row, bfe_full_rows, de_masses, iD, kernel.gamma,
        close_de_mass=bool(def_close_de_mass and fan_rows > 0), closure_out=closure,
    )

    # ``complete_remaining_mesh`` certifies the mesh ran to completion — every
    # remaining-mesh row was built and terminated on the axis (r == 0).
    # Negative-r truncation is a NORMAL feature of axisymmetric MOC converging
    # onto the singular axis (NASA CalcRemainingMesh drops such points and
    # continues); it is reported separately via ``negative_r_truncated_rows``
    # and does not by itself make the mesh incomplete.
    axis_tol = 1e-6 * max(kernel.Rt, 1e-12)
    reached_axis = bool(bfe_full_rows) and all(
        row and abs(row[-1].r) <= axis_tol for row in bfe_full_rows
    )
    return BDERegion(
        rows=tuple(rows),
        iD=iD,
        grid_rows=tuple(
            tuple(node.to_flow_node() for node in row)
            for row in cropped_rows
        ),
        full_grid_rows=tuple(
            tuple(node.to_flow_node() for node in row)
            for row in bfe_full_rows
        ),
        wall_contour=tuple(node.to_flow_node() for node in wall_nodes),
        complete_remaining_mesh=reached_axis,
        wall_contour_complete=bool(wall_complete),
        negative_r_truncated_rows=negative_r_truncations,
        topology_truncated_rows=topology_truncations,
        def_fan_rows=fan_rows,
        de_mass_closure_scale=float(closure.get("scale", 1.0)),
    )


def build_source_contour_from_kernel(
    kernel: MOCKernel,
    *,
    x_E: float,
    r_E: float,
    epsilon: float,
    pa_over_p0: float = 0.0,
    n_de_points: int = 24,
    exit_rel_tol: float = 1e-3,
) -> RaoSourceContour:
    """Build the current visible-source NASA contour artifact from a kernel.

    This is the explicit source-port orchestration for the stages currently
    available in Python:

    ``build_kernel`` -> ``calc_lrc_de`` -> ``calc_bde_region`` (including
    remaining mesh and wall contour extraction).

    The returned diagnostics deliberately distinguish source-stage completion
    from final nozzle length closure.  ``CropNozzleToLength`` and the canonical
    outer ``CalcContouredNozzle``/``SetThetaB`` loop are not claimed here.
    """
    target_x = float(x_E)
    target_r = float(r_E)
    topology = calc_lrc_de(
        kernel,
        x_E=target_x,
        r_E=target_r,
        gamma=kernel.gamma,
        Rt=kernel.Rt,
        epsilon=float(epsilon),
        pa_over_p0=float(pa_over_p0),
        n_points=int(n_de_points),
        end_condition="fixed_end",
    )
    bfe = calc_bde_region(kernel, topology)
    kernel_wall = tuple(
        rrc[0].to_flow_node() for rrc in kernel.rrcs if rrc
    )
    wall = kernel_wall + tuple(bfe.wall_contour)
    wall_export = np.asarray([[node.x, node.r] for node in wall], dtype=float)

    exit_dx = float(topology.E.x - target_x)
    exit_dr = float(topology.E.r - target_r)
    x_scale = max(abs(target_x), kernel.Rt, 1e-12)
    r_scale = max(abs(target_r), kernel.Rt, 1e-12)
    exit_rel_error = max(abs(exit_dx) / x_scale, abs(exit_dr) / r_scale)
    length_closed = bool(exit_rel_error <= float(exit_rel_tol))
    physical_mesh_complete = bool(
        len(bfe.rows) == max(len(topology.DE) - 1, 0)
        and bfe.wall_contour_complete
    )
    # The source contour is only "complete" once length is also closed via
    # the (not-yet-ported) CropNozzleToLength stage.  The auxiliary post-DE
    # continuation is not part of this physical completion criterion.
    source_contour_complete = bool(
        not kernel.fallback_used
        and kernel.reached_wall
        and physical_mesh_complete
        and bfe.wall_contour_complete
        and length_closed
        and len(wall) > 0
    )
    diagnostics = {
        "canonical_reference_track": "visible_source_port",
        "stage": "kernel_fixed_end_lrc_de_bde_remaining_wall",
        "source_contour_complete": source_contour_complete,
        "kernel_fallback_used": bool(kernel.fallback_used),
        "kernel_reached_wall": bool(kernel.reached_wall),
        "kernel_rrcs": len(kernel.rrcs),
        "bfe_complete_remaining_mesh": bool(bfe.complete_remaining_mesh),
        "bfe_physical_mesh_complete": physical_mesh_complete,
        "bfe_wall_contour_complete": bool(bfe.wall_contour_complete),
        "bfe_negative_r_truncated_rows": int(bfe.negative_r_truncated_rows),
        "bfe_topology_truncated_rows": int(bfe.topology_truncated_rows),
        "bfe_grid_rows": len(bfe.grid_rows),
        "bfe_full_grid_rows": len(bfe.full_grid_rows),
        "wall_points": len(wall),
        "target_exit": {"x": target_x, "r": target_r},
        "source_exit": {"x": float(topology.E.x), "r": float(topology.E.r)},
        "exit_dx": exit_dx,
        "exit_dr": exit_dr,
        "exit_rel_error": float(exit_rel_error),
        "length_closed": length_closed,
        "exit_rel_tol": float(exit_rel_tol),
        "crop_nozzle_to_length": "not_ported",
        "outer_theta_b_driver": "fixed_kernel_input",
        "nasa_reference_matched_eligible": False,
    }
    return RaoSourceContour(
        kernel=kernel,
        topology=topology,
        bfe=bfe,
        wall=wall,
        wall_export=wall_export,
        diagnostics=diagnostics,
    )


# ----------------------------------------------------------------------
#  SetThetaB: outer secant on the initial expansion angle
# ----------------------------------------------------------------------


def set_theta_b(
    Rt: float,
    epsilon: float,
    length_pct: float,
    gamma: float,
    pa_over_p0: float,
    *,
    theta_b_init_deg: float = 30.0,
    n_kernel: int = 32,
    n_de_points: int = 24,
    max_iter: int = 25,
    abs_tol: float = 1e-6,
    starting_line_method: str = "kliegel_levine",
    L_target: float | None = None,
    Ru: float | None = None,
    end_condition: str = "fixed_end",
    dtheta_limit: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
    mdot_tol: float = DEFAULT_KERNEL_MASSFLOW_REL_TOL,
    Rd: float | None = None,
    max_rrcs: int = 500,
    n_de_polish: int | None = None,
    theta_b_warm_start_deg: float | None = None,
    theta_b_warm_start_label: int | None = None,
    bd_interpolation: str = "linear",
    d_closure: str = "valid",
    def_max_turn_deg: float | None = None,
) -> tuple[RaoTopology, MOCKernel]:
    """
    NASA ``SetThetaB`` outer loop on the initial wall expansion angle.

    Division of labour mirrors the C++ (MOC_GridCalc_BDE.cpp lines
    294-470): the *inner* loop (:func:`calc_lrc_de`) places D along BD so
    the DE endpoint satisfies the end condition; the *outer* loop here
    adjusts ``theta_B`` so the remaining exit parameter matches.

    With ``end_condition="fixed_end"`` (default — the fixed (L, epsilon)
    design point): inner residual is ``r_E - Re``; outer residual is
    ``(x_E - L_target)/L_target``.  :class:`ThetaBTooLow` /
    :class:`ThetaBTooHigh` from the inner loop move the bisection bracket
    directly (the C++ SEC_FAIL_LOW/HIGH handling at lines 359-430).

    With ``end_condition="rao_free"`` the legacy behaviour is kept:
    inner = Rao free-exit stationarity, outer = exit-radius mismatch.

    ``dtheta_limit`` is the throat-arc kernel step limit in **radians**.
    It is threaded unchanged through every kernel rebuilt by the outer
    solve.  ``mdot_tol`` is the relative RRC mass-flow implementation
    diagnostic (the visible-source default is 2 %, not a physical law).
    ``Rd`` overrides the downstream throat-arc radius; the default is
    ``0.382 * Rt``.  The existing target-length convention is unchanged.
    Returns the best completed ``(topology, kernel)`` found.  The kernel's
    ``theta_b_seed_report`` records whether the requested criterion was met.

    IBR-53 (fixed_end): the old loop assumed ``err(theta_B)`` monotone with
    one root in [5, 44] deg, always started at ``theta_b_init_deg`` and
    halved the bracket.  On the gamma-1.4 chart grid ``err`` is U-shaped on
    the valid branch (two roots that merge at the minimum-length fold, Rao
    1999 PDF p5), so a 30-deg start on the rising side pushed the probe to
    37 deg, past the kernel-completion domain (~35.25-35.5 deg at gamma
    1.4), and the incomplete kernel was re-raised as fatal.  The fixed-end
    path is now :func:`_set_theta_b_fixed_end_bracketed`: a validity-masked
    coarse scan from 5 deg, a fold refinement, and a Brent polish of the
    LOWEST + to - sign change; ``theta_b_init_deg`` is accepted for call
    compatibility but does not steer the fixed-end solve.  ``max_iter``
    budgets the Brent polish.  A kernel that stops before the wall
    (``march_stopped_before_wall``) marks the top of the theta_B domain; a
    row-budget or fallback kernel is still fatal.  No valid root raises
    :class:`FixedEndLengthInfeasible`.  The legacy bisection is kept only
    for ``end_condition="rao_free"``.

    IBR-53 R2-P4/R2-P6 (fixed_end only): ``n_de_polish`` (default: one level
    at ``n_de_points``) is the DE resolution of the fold refinement, the
    infeasibility verdict, the Brent polish and the returned topology; the
    coarse scan stays at ``n_de_points``.  ``theta_b_warm_start_deg`` (e.g.
    the previous MDO design's theta_B plus the implicit-derivative predictor)
    replaces the cold scan by a local expanding bracket search at
    ``n_de_polish``, falling back to the cold scan when that search meets a
    probe without sign information; ``theta_b_warm_start_label`` (the
    previous design's ``d_walk_branch_label`` = D-walk branch id, R3-P2)
    makes a branch change fall back to the cold path.  Both are ignored for ``end_condition="rao_free"``.

    ``d_closure`` / ``def_max_turn_deg`` (IBR-53 S8, fixed_end only) are
    passed to every :func:`calc_lrc_de` call: with ``"def_rao1999"`` the
    theta_B shooting runs on the Rao 1999 DEF family (see calc_lrc_de).
    """
    if d_closure not in D_CLOSURES:
        raise ValueError(f"d_closure must be one of {D_CLOSURES}, got {d_closure!r}")
    if d_closure != "valid" and end_condition != "fixed_end":
        raise ValueError("d_closure='def_rao1999' is implemented for "
                         "end_condition='fixed_end' only")
    if not 0.0 < length_pct <= 100.0:
        raise ValueError("length_pct must be in (0, 100]")
    max_rrcs = _validated_kernel_row_budget(max_rrcs)
    max_iter = _validated_kernel_row_budget(max_iter, name="kernel_seed_max_iter")
    if isinstance(abs_tol, (bool, np.bool_)):
        raise ValueError("kernel_seed_abs_tol must be numeric, not bool")
    abs_tol = float(abs_tol)
    if not math.isfinite(abs_tol) or abs_tol <= 0.0:
        raise ValueError("kernel_seed_abs_tol must be finite and positive")
    if isinstance(dtheta_limit, bool):
        raise ValueError("dtheta_limit must be numeric, not bool")
    dtheta_limit = float(dtheta_limit)
    if not math.isfinite(dtheta_limit) or dtheta_limit <= 0.0:
        raise ValueError("dtheta_limit must be finite and positive (radians)")
    if isinstance(mdot_tol, bool):
        raise ValueError("mdot_tol must be numeric, not bool")
    mdot_tol = float(mdot_tol)
    if not math.isfinite(mdot_tol) or not 0.0 < mdot_tol <= 1.0:
        raise ValueError("mdot_tol must be finite and lie in (0, 1]")
    if isinstance(Rd, bool):
        raise ValueError("Rd must be numeric, not bool")
    Rd = 0.382 * Rt if Rd is None else float(Rd)
    if not math.isfinite(Rd) or Rd <= 0.0:
        raise ValueError("Rd must be finite and positive")
    Re = math.sqrt(epsilon) * Rt
    if L_target is None:
        from lrekit.components.nozzle.solvers.variational import _target_length

        L_target = _target_length(Rt, epsilon, length_pct)
    L_target = float(L_target)

    kernels: dict[float, MOCKernel] = {}

    def run(theta_B_rad: float, n_de: int | None = None) -> tuple[RaoTopology, MOCKernel]:
        kernel = kernels.get(float(theta_B_rad))
        if kernel is None:
            kernel = build_kernel(
                Rt, Rd, theta_B_rad, gamma, n_kernel,
                starting_line_method=starting_line_method,
                Ru=Ru,
                dtheta_limit=dtheta_limit,
                mdot_tol=mdot_tol,
                max_rrcs=max_rrcs,
            )
            _require_complete_kernel(kernel, max_rrcs, "set_theta_b")
            kernels[float(theta_B_rad)] = kernel
        topology = calc_lrc_de(
            kernel,
            x_E=L_target,
            r_E=Re,
            gamma=gamma,
            Rt=Rt,
            epsilon=epsilon,
            pa_over_p0=pa_over_p0,
            n_points=(n_de_points if n_de is None else int(n_de)),
            end_condition=end_condition,
            **({} if bd_interpolation == "linear"
               else {"bd_interpolation": bd_interpolation}),
            **({} if d_closure == "valid"
               else {"d_closure": d_closure, "def_max_turn_deg": def_max_turn_deg}),
        )
        return topology, kernel

    def endpoint_error(t: RaoTopology) -> float:
        if end_condition == "fixed_end":
            # Outer parameter: nozzle length (inner already pinned r_E).
            return float((t.E.x - L_target) / max(L_target, 1e-12))
        return float((t.E.r - Re) / max(Re, 1e-12))

    if end_condition == "fixed_end":
        if n_de_polish is not None:
            n_de_polish = _validated_kernel_row_budget(n_de_polish, name="n_de_polish")
        return _set_theta_b_fixed_end_bracketed(
            run, endpoint_error,
            L_target=L_target, max_iter=max_iter, abs_tol=abs_tol,
            max_rrcs=max_rrcs, theta_b_init_deg=theta_b_init_deg,
            n_de=n_de_points, n_de_polish=n_de_polish,
            warm_start_deg=theta_b_warm_start_deg,
            warm_start_label=theta_b_warm_start_label,
        )

    theta_low = math.radians(5.0)
    theta_high = math.radians(44.0)
    theta_b = math.radians(theta_b_init_deg)

    best: tuple[RaoTopology, MOCKernel, float] | None = None
    err = None
    topo = kernel = None
    attempts = 0
    termination = "iteration_budget_exhausted"
    for _ in range(max_iter):
        attempts += 1
        try:
            topo, kernel = run(theta_b)
            err = endpoint_error(topo)
        except IncompleteKernelError:
            raise
        except ThetaBTooLow:
            theta_low = max(theta_low, theta_b)
            theta_b = 0.5 * (theta_b + theta_high)
            continue
        except ThetaBTooHigh:
            theta_high = min(theta_high, theta_b)
            theta_b = 0.5 * (theta_low + theta_b)
            continue
        except RaoKernelError:
            # Kernel build/march failure — treat like "too low" (weak
            # kernels fail earliest) but keep the bracket shrinking.
            theta_low = max(theta_low, theta_b)
            theta_b = 0.5 * (theta_b + theta_high)
            continue

        D_x = getattr(getattr(topo, "D", None), "x", None)
        if end_condition == "fixed_end" and D_x is not None and not (
            math.isfinite(D_x) and D_x < L_target
        ):
            # D (start of the DE characteristic) downstream of the target
            # exit is a spurious inner root: past a theta_B threshold the
            # inner loop places D far outside the nozzle (e.g. D.x ~ 89 Rt,
            # M_D ~ 16 for eps 10, gamma 1.4 at theta_B 31 deg) and returns
            # a huge E.x, which the length residual would read as "raise
            # theta_B".  It is the too-high side of the bracket (IBR-42).
            theta_high = min(theta_high, theta_b)
            theta_b = 0.5 * (theta_low + theta_b)
            continue

        if best is None or abs(err) < best[2]:
            best = (topo, kernel, abs(err))
        if abs(err) <= abs_tol:
            termination = "parameter_tolerance_met"
            break
        # err > 0: DE ends beyond the target length.  A gentler initial
        # expansion (lower theta_B) makes the nozzle *longer* for the same
        # exit radius, so overlength means theta_B must RISE; underlength
        # means it must fall.  (Same monotonicity NASA's SetThetaB trace
        # shows in outputs_M3.5Perf/ThetaB.out: paramErr falls as ThetaB
        # falls toward the converged value from above.)
        if err > 0.0:
            theta_low = max(theta_low, theta_b)
            theta_b = 0.5 * (theta_b + theta_high)
        else:
            theta_high = min(theta_high, theta_b)
            theta_b = 0.5 * (theta_low + theta_b)
        if theta_high - theta_low < 1e-7:
            termination = "angle_bracket_floor"
            break

    if best is None:
        raise RaoKernelError(
            "set_theta_b: no theta_B in "
            f"[{math.degrees(theta_low):.1f}, {math.degrees(theta_high):.1f}] deg "
            "produced a valid topology"
        )
    best[1].theta_b_provenance = "fixed_end_secant"
    best[1].theta_b_seed_report = {
        "max_iter": max_iter, "iterations": attempts,
        "termination_reason": termination,
        "requested_abs_relative_tolerance": abs_tol,
        "best_signed_relative_error": float(endpoint_error(best[0])),
        "best_abs_relative_error": float(best[2]),
        "parameter_criterion_met": bool(best[2] <= abs_tol),
        "angle_bracket_width_rad": float(theta_high - theta_low),
        "parameter": "exit_x" if end_condition == "fixed_end" else "exit_radius",
    }
    return best[0], best[1]


def _brent_root(f, a: float, fa: float, b: float, fb: float, *,
                ftol: float, xtol: float, max_iter: int):
    """Brent-Dekker root polish on a sign-changing bracket.

    ``f(x)`` returns a finite float or raises :class:`_BracketInteriorInvalid`.
    Returns ``(x_best, f_best, termination, n_evals)`` where ``termination``
    is ``"parameter_tolerance_met"`` (|f| <= ftol), ``"angle_bracket_floor"``
    (bracket width <= xtol without |f| <= ftol), or
    ``"iteration_budget_exhausted"``.  Standard algorithm (Brent 1973,
    "Algorithms for Minimization without Derivatives", ch. 4; numerical
    method, no physics).
    """
    eps_mach = 2.220446049250313e-16
    if abs(fa) <= ftol:
        return a, fa, "parameter_tolerance_met", 0
    if abs(fb) <= ftol:
        return b, fb, "parameter_tolerance_met", 0
    if fa * fb > 0.0:
        raise ValueError("_brent_root needs a sign-changing bracket")
    c, fc = b, fb
    d = e = b - a
    n_evals = 0
    while True:
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * eps_mach * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        # Brent keeps |f(b)| <= |f(c)| with [b, c] bracketing the sign
        # change, so b is the returned estimate in every termination.
        if abs(fb) <= ftol:
            return b, fb, "parameter_tolerance_met", n_evals
        if abs(xm) <= tol1:
            return b, fb, "angle_bracket_floor", n_evals
        if n_evals >= max_iter:
            return b, fb, "iteration_budget_exhausted", n_evals
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s_ = fb / fa
            if a == c:
                p = 2.0 * xm * s_
                q = 1.0 - s_
            else:
                q = fa / fc
                r_ = fb / fc
                p = s_ * (2.0 * xm * q * (q - r_) - (b - a) * (r_ - 1.0))
                q = (q - 1.0) * (r_ - 1.0) * (s_ - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if 2.0 * p < min(min1, min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b = b + d if abs(d) > tol1 else b + math.copysign(tol1, xm)
        fb = f(b)
        n_evals += 1


class _BracketInteriorInvalid(RuntimeError):
    """A polish trial inside a validated theta_B bracket was not valid."""


def _set_theta_b_fixed_end_bracketed(
    run,
    endpoint_error,
    *,
    L_target: float,
    max_iter: int,
    abs_tol: float,
    max_rrcs: int,
    theta_b_init_deg: float,
    n_de: int = 24,
    n_de_polish: int | None = None,
    warm_start_deg: float | None = None,
    warm_start_label: int | None = None,
    scan_step_deg: float = FIXED_END_THETA_B_SCAN_STEP_DEG,
    theta_min_deg: float = FIXED_END_THETA_B_MIN_DEG,
    theta_max_deg: float = FIXED_END_THETA_B_MAX_DEG,
    xtol_rad: float = FIXED_END_THETA_B_XTOL_RAD,
    fold_refine_evals: int = FIXED_END_FOLD_REFINE_EVALS,
) -> tuple[RaoTopology, MOCKernel]:
    """Bracket-safe fixed-end theta_B solve (IBR-53 F1, R2-P4, R2-P6).

    ``run(theta_B_rad, n_de)`` builds the kernel and the fixed-end topology
    with ``n_de`` DE mass increments.

    Cold path (``warm_start_deg`` is None, or the warm start failed):

    1. Probe ``theta_B`` on a coarse grid from ``theta_min_deg`` at the scan
       resolution ``n_de``.  Each probe gets a status: ``valid`` (finite length
       residual ``err = (x_E - L)/L``), ``too_low`` (no valid D reaches
       ``r_E``), ``too_high`` (B already beyond ``r_E``), ``invalid``
       (fixed-end root only inside Rao's invalid band, inner D not converged,
       or D downstream of the target exit), or ``kernel_domain`` (the kernel
       march stops before the wall).  Kernel rows below an angle are a prefix
       of every larger-angle march, so the first ``kernel_domain`` probe ends
       the scan.  A row-budget or fallback kernel is re-raised (configuration
       error, not a domain edge).
    2. The root is the LOWEST + to - sign change between two grid-adjacent
       VALID probes: err > 0 means overlength, which needs a larger
       theta_B.  Rao 1958 (rao1958.pdf PDF p4) treats the optimum family as
       a one-parameter scan with the length obtained a posteriori; Rice 2003
       (20030067852.pdf PDF p10) iterates D inside theta_B until E matches.
    3. Without a sign change, a golden-section search around the minimum
       valid err looks for a negative residual between grid points (the two
       roots merge at the minimum-length fold).  If none is found the
       request is below the valid-branch minimum length:
       :class:`FixedEndLengthInfeasible` (Rao 1999 PDF p5).
    3b. When the first valid negative probe is separated from the last
       overlength probe below it only by invalid probes, the gap is sampled
       (``GAP_REPAIR_SAMPLES``); the bracket must still join two adjacent
       signed probes.
    4. Brent polish to ``|err| <= abs_tol`` or a ``xtol_rad`` bracket,
       ``max_iter`` evaluations at most (``max_iter`` counts polish
       evaluations only; every other probe is reported in ``iterations``).
       When that budget runs out with ``|err| > abs_tol`` (round-4 review:
       eps 18 / L73.2 gamma 1.4 stopped at ``|err|`` = 3.3e-4 on a collapsed
       bracket and was reported as a secant root), the narrowest sign-
       changing pair is bisected to ``|err| <= abs_tol`` or to ``xtol_rad``
       (``classification_bisections``, at most
       ``ceil(log2(width / xtol_rad)) + 1``): the outcome is then either a
       root or a ``length_residual_discontinuity``, never an unclassified
       budget exhaustion with a converged-looking provenance.

    Two resolutions (R2-P4, ``n_de_polish`` > ``n_de``): steps 1-3b run at the
    cheap scan resolution and only locate the root (or the fold).  The root is
    then re-bracketed locally at ``n_de_polish`` (see warm path), and the
    fold refinement / infeasibility verdict and the Brent polish run at
    ``n_de_polish``, so the returned theta_B, topology and residual all belong
    to the resolution-converged DE.  ``n_de_polish=None`` keeps one level.

    Warm path (R2-P6, ``warm_start_deg``): probe at ``n_de_polish`` around the
    given angle with steps of ``FIXED_END_LOCAL_BRACKET_STEP_DEG`` doubling up
    to ``FIXED_END_LOCAL_BRACKET_MAX_EXPAND`` times, toward a sign change
    (+ below, - above).  An invalid / kernel_domain / too_high probe, or no
    sign change, abandons the warm start for the cold path.  With
    ``warm_start_label`` the converged root's D-walk branch id
    (``walk_diagnostics["d_walk_branch_id"]``, R3-P2: the valid run of BD
    holding D) must match; a different id means D moved to another valid run
    and the cold path decides.  The raw invalid-node count upstream of D is
    not compared: it is the width of Rao's invalid band, which grows
    continuously as the design approaches the valid-region boundary.

    The report is honest about which.  A bracket that collapses to the angle
    floor with ``|err| > abs_tol`` is a jump of the length residual (kernel
    row added, or D moved to another valid BD segment):
    ``length_residual_discontinuity`` is set, the row counts and D-walk branch
    labels across the bracket are reported, and ``parameter_criterion_met``
    stays False.
    """
    del theta_b_init_deg  # accepted for call compatibility only (see set_theta_b)
    n_lo = int(n_de)
    n_hi = int(n_lo if n_de_polish is None else n_de_polish)
    two_level = n_hi != n_lo
    cache: dict[tuple[float, int], dict] = {}

    def probe(theta_rad: float, n: int) -> dict:
        key = (float(theta_rad), int(n))
        if key in cache:
            return cache[key]
        rec: dict = {"theta_B_rad": key[0], "theta_B_deg": math.degrees(key[0]),
                     "n_de": key[1]}
        try:
            topo, kernel = run(key[0], key[1])
            err = endpoint_error(topo)
        except IncompleteKernelError as exc:
            if exc.reason != "march_stopped_before_wall":
                raise
            rec.update(status="kernel_domain", reason=str(exc)[:160])
            cache[key] = rec
            return rec
        except ThetaBTooLow as exc:
            rec.update(status="too_low", reason=str(exc)[:160])
            cache[key] = rec
            return rec
        except ThetaBTooHigh as exc:
            rec.update(status="too_high", reason=str(exc)[:160])
            cache[key] = rec
            return rec
        except RaoKernelError as exc:
            # FixedEndInvalidRegion, FixedEndInnerNotConverged, or another
            # kernel/DE failure: no length-residual sign information.
            # ``physical_invalid`` (round-4 review): only a
            # FixedEndInvalidRegion with dR <= 0 evidence marks Rao's
            # invalid region; every other failure is numerical.
            rec.update(status="invalid", reason=f"{type(exc).__name__}: {str(exc)[:140]}",
                       invalid_kind=type(exc).__name__,
                       physical_invalid=bool(isinstance(exc, FixedEndInvalidRegion)
                                             and exc.physical))
            cache[key] = rec
            return rec
        D_x = getattr(getattr(topo, "D", None), "x", None)
        if D_x is not None and not (math.isfinite(D_x) and D_x < L_target):
            # D downstream of the target exit is a spurious inner root
            # (IBR-42): it carries no length-sign information.
            rec.update(status="invalid", reason="D_downstream_of_target_exit")
            cache[key] = rec
            return rec
        if not math.isfinite(err):
            rec.update(status="invalid", reason="nonfinite_length_residual")
            cache[key] = rec
            return rec
        rows = getattr(kernel, "rrcs", None)
        walk = getattr(topo, "walk_diagnostics", None) or {}
        fracs = walk.get("selected_bracket_fracs")
        rec.update(status="valid", err=float(err), topo=topo, kernel=kernel,
                   rows=(len(rows) if rows is not None else None),
                   bd_nodes=(len(rows[-1]) if rows else None),
                   d_bracket_frac=(float(fracs[0]) if fracs else None),
                   d_invalid_before=walk.get("n_invalid_before_selected"),
                   d_branch=walk.get("d_walk_branch_id"),
                   d_at_band_edge=walk.get("d_at_band_edge"),
                   bc_at_D=walk.get("final_denominator_factor_at_D"))
        cache[key] = rec
        return rec

    def public(rec: dict) -> dict:
        return {k: v for k, v in rec.items() if k not in ("topo", "kernel")}

    # Just above the too_low threshold the only valid D sits next to the
    # axis and x_E is far downstream (err >> 0), so a too_low probe is the
    # overlength (+) side of a bracket.  This surrogate value only ever
    # supplies a sign to the bracketing polish.
    TOO_LOW_SURROGATE = 1.0

    def signed(rec: dict) -> float | None:
        if rec["status"] == "valid":
            return rec["err"]
        if rec["status"] == "too_low":
            return TOO_LOW_SURROGATE
        return None

    def converged(rec: dict) -> bool:
        return rec["status"] == "valid" and abs(rec["err"]) <= abs_tol

    # Interior samples used to repair a sign change hidden behind invalid
    # probes (numerical-method choice: 4 samples split a 1-deg gap into
    # 0.2-deg cells, below one kernel row of 0.25 deg).
    GAP_REPAIR_SAMPLES = 4

    def at_level(n: int) -> list[dict]:
        return sorted((r for (t, m), r in cache.items() if m == n),
                      key=lambda r: r["theta_B_rad"])

    def adjacent_bracket(n: int):
        """Lowest + to - pair of ADJACENT signed probes at resolution ``n``
        (or a probe that already meets the tolerance)."""
        probes_sorted = at_level(n)
        for j, r in enumerate(probes_sorted):
            if converged(r):
                return r, None
            if r["status"] == "valid" and r["err"] < 0.0 and j > 0:
                q_val = signed(probes_sorted[j - 1])
                if q_val is not None and q_val > 0.0:
                    return None, (probes_sorted[j - 1], r)
        return None, None

    step = math.radians(scan_step_deg)
    t_min = math.radians(theta_min_deg)
    t_max = math.radians(theta_max_deg)

    def local_bracket(theta0: float, n: int, log: list) -> tuple[dict | None, tuple | None]:
        """Sign change at resolution ``n`` near ``theta0`` (warm start and the
        polish-level re-bracketing).  Returns ``(converged_rec, bracket)``;
        both None when the search meets a probe without sign information or
        runs out of expansions."""
        r0 = probe(theta0, n)
        log.append(public(r0))
        if converged(r0):
            return r0, None
        s0 = signed(r0)
        if s0 is None:
            return None, None
        direction = 1.0 if s0 > 0.0 else -1.0
        h = math.radians(FIXED_END_LOCAL_BRACKET_STEP_DEG)
        prev = r0
        for _ in range(FIXED_END_LOCAL_BRACKET_MAX_EXPAND + 1):
            t = prev["theta_B_rad"] + direction * h
            if not t_min <= t <= t_max:
                return None, None
            r = probe(t, n)
            log.append(public(r))
            if converged(r):
                return r, None
            s = signed(r)
            if (s is None and direction > 0.0
                    and r["status"] in ("invalid", "kernel_domain")):
                # R3-P3 (3): the upward step crossed Rao's valid-region
                # boundary (the residual falls monotonically to it).  A root
                # just below the boundary lies between ``prev`` and this
                # probe: bisect FIXED_END_BOUNDARY_BISECT_EVALS times instead
                # of giving up (a 0.25-deg step overshoots the boundary when
                # the root is within 0.25 deg of it, e.g. 30/L80 gamma 1.4).
                u = r
                for _ in range(FIXED_END_BOUNDARY_BISECT_EVALS):
                    m = probe(0.5 * (prev["theta_B_rad"] + u["theta_B_rad"]), n)
                    log.append(public(m))
                    if converged(m):
                        return m, None
                    if m["status"] == "valid":
                        if m["err"] < 0.0:
                            return None, (prev, m)
                        prev = m
                    else:
                        u = m
                return None, None
            if s is None:
                return None, None
            if direction > 0.0 and r["status"] == "valid" and s < 0.0:
                return None, (prev, r)
            if direction < 0.0 and s > 0.0:
                return None, (r, prev)
            prev = r
            h *= 2.0
        return None, None

    def fold_search(a_t: float, b_t: float, n: int, log: list):
        """Golden-section search of [a_t, b_t] at resolution ``n`` for a
        negative length residual near the minimum-length fold."""
        for t in (a_t, b_t):
            log.append(public(probe(t, n)))

        def gval(t: float) -> float:
            r = probe(t, n)
            log.append(public(r))
            return r["err"] if r["status"] == "valid" else math.inf

        invphi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = b_t - invphi * (b_t - a_t)
        x2 = a_t + invphi * (b_t - a_t)
        f1, f2 = gval(x1), gval(x2)
        for _ in range(max(int(fold_refine_evals) - 2, 0)):
            if f1 < 0.0 or f2 < 0.0:
                break
            if f1 <= f2:
                b_t, x2, f2 = x2, x1, f1
                x1 = b_t - invphi * (b_t - a_t)
                f1 = gval(x1)
            else:
                a_t, x1, f1 = x1, x2, f2
                x2 = a_t + invphi * (b_t - a_t)
                f2 = gval(x2)
        conv, br = adjacent_bracket(n)
        if conv is None and br is None:
            negs = [r for r in at_level(n) if r["status"] == "valid" and r["err"] < 0.0]
            if negs:
                # A negative between non-adjacent samples: walk down from it.
                conv, br = local_bracket(negs[0]["theta_B_rad"], n, log)
        return conv, br

    def window_around(theta: float) -> tuple[float, float]:
        return max(theta - step, t_min), min(theta + step, t_max)

    # ------------------------------------------------------------------
    #  Warm start (R2-P6)
    # ------------------------------------------------------------------
    warm_log: list[dict] = []
    warm_status = None
    converged_rec: dict | None = None
    bracket: tuple[dict, dict] | None = None
    if warm_start_deg is not None:
        converged_rec, bracket = local_bracket(math.radians(float(warm_start_deg)), n_hi, warm_log)
        warm_status = ("bracketed" if (converged_rec is not None or bracket is not None)
                       else "no_local_sign_change")

    # ------------------------------------------------------------------
    #  Cold path at the scan resolution
    # ------------------------------------------------------------------
    scan: list[dict] = []
    fold_refinement: list[dict] = []
    gap_repair: list[dict] = []
    refinement: list[dict] = []
    domain_end_deg = None
    infeasible_level: int | None = None

    def cold_scan() -> tuple[dict | None, tuple | None]:
        nonlocal domain_end_deg
        n_grid = int(math.floor((t_max - t_min) / step + 1e-9)) + 1
        grid = [t_min + k * step for k in range(n_grid)]
        c_rec = None
        br = None
        for theta in grid:
            rec = probe(theta, n_lo)
            scan.append(rec)
            if rec["status"] == "kernel_domain":
                domain_end_deg = rec["theta_B_deg"]
                break
            if converged(rec):
                c_rec = rec
                break
            if rec["status"] == "valid" and rec["err"] < 0.0:
                # First valid underlength probe: the lowest sign change lies
                # below it.  Bracket directly when the previous grid probe is
                # signed positive; otherwise the gap repair below samples it.
                prev_val = signed(scan[-2]) if len(scan) >= 2 else None
                if prev_val is not None and prev_val > 0.0:
                    br = (scan[-2], rec)
                break
        return c_rec, br

    def fold_window_from_scan() -> tuple[float, float] | None:
        valid = [r for r in scan if r["status"] == "valid"]
        if not (valid and min(r["err"] for r in valid) > 0.0):
            return None
        k_min = min(range(len(scan)),
                    key=lambda k: (scan[k]["err"] if scan[k]["status"] == "valid"
                                   else math.inf))
        lo_k = max(k_min - 1, 0)
        hi_k = min(k_min + 1, len(scan) - 1)
        return scan[lo_k]["theta_B_rad"], scan[hi_k]["theta_B_rad"]

    def gap_repair_at(n: int) -> tuple[dict | None, tuple | None]:
        # A valid negative residual exists but every probe between it and
        # the nearest overlength probe below is invalid (an isolated invalid
        # D walk can sit on the root angle).  Sample that gap; a bracket is
        # still accepted only between two ADJACENT signed probes.
        probes_sorted = at_level(n)
        negs = [r for r in probes_sorted if r["status"] == "valid" and r["err"] < 0.0]
        if negs:
            r_neg = negs[0]
            lower = [r for r in probes_sorted
                     if r["theta_B_rad"] < r_neg["theta_B_rad"] and signed(r) is not None]
            if lower and (signed(lower[-1]) or 0.0) > 0.0:
                a_t, b_t = lower[-1]["theta_B_rad"], r_neg["theta_B_rad"]
                for j in range(1, GAP_REPAIR_SAMPLES + 1):
                    t = a_t + (b_t - a_t) * j / (GAP_REPAIR_SAMPLES + 1)
                    gap_repair.append(public(probe(t, n)))
                return adjacent_bracket(n)
        return None, None

    fold_center: float | None = None
    if converged_rec is None and bracket is None:
        converged_rec, bracket = cold_scan()
        if converged_rec is None and bracket is None:
            win = fold_window_from_scan()
            if win is not None:
                if two_level:
                    fold_center = 0.5 * (win[0] + win[1])
                else:
                    converged_rec, bracket = fold_search(win[0], win[1], n_lo,
                                                         fold_refinement)
        if converged_rec is None and bracket is None and fold_center is None:
            converged_rec, bracket = gap_repair_at(n_lo)

        if two_level and (converged_rec is not None or bracket is not None):
            # Root located at the scan resolution: re-bracket it locally at the
            # polish resolution.
            if converged_rec is not None:
                theta1 = converged_rec["theta_B_rad"]
            else:
                lo_r, hi_r = bracket
                f_lo, f_hi = signed(lo_r), signed(hi_r)
                if lo_r["status"] == "valid":
                    theta1 = lo_r["theta_B_rad"] + f_lo / (f_lo - f_hi) * (
                        hi_r["theta_B_rad"] - lo_r["theta_B_rad"])
                else:
                    theta1 = 0.5 * (lo_r["theta_B_rad"] + hi_r["theta_B_rad"])
            converged_rec, bracket = local_bracket(theta1, n_hi, refinement)
            if converged_rec is None and bracket is None:
                # The polish-level residual lost the sign change near theta1
                # (a marginal cell next to the fold): decide at n_hi.
                fold_center = theta1
        if two_level and fold_center is not None:
            a_t, b_t = window_around(fold_center)
            converged_rec, bracket = fold_search(a_t, b_t, n_hi, fold_refinement)
            if converged_rec is None and bracket is None:
                converged_rec, bracket = gap_repair_at(n_hi)
            infeasible_level = n_hi
        elif converged_rec is None and bracket is None:
            infeasible_level = n_lo

    base_report = {
        "solver": "bracket_safe_scan_brent",
        "scan_step_deg": float(scan_step_deg),
        "scan_range_deg": [float(theta_min_deg), float(theta_max_deg)],
        "scan": [public(r) for r in scan],
        "fold_refinement": fold_refinement,
        "gap_repair": gap_repair,
        "polish_level_refinement": refinement,
        "kernel_domain_end_deg": domain_end_deg,
        "max_iter": int(max_iter),
        "requested_abs_relative_tolerance": float(abs_tol),
        "angle_xtol_rad": float(xtol_rad),
        "parameter": "exit_x",
        "theta_b_init_deg_used": False,
        "n_de_scan": n_lo,
        "n_de_polish": n_hi,
        "warm_start": (None if warm_start_deg is None else {
            "theta_B_deg": float(warm_start_deg),
            "label": warm_start_label,
            "status": warm_status,
            "probes": warm_log,
        }),
    }

    boundary_refinement: list[dict] = []
    boundary_info: dict | None = None
    base_report["boundary_refinement"] = boundary_refinement

    def boundary_refine(n: int) -> tuple[dict | None, tuple | None, dict | None]:
        """R3-P3 (3): bisect toward Rao's valid-region boundary when the
        minimum valid residual sits at the branch end (boundary-limited).

        Returns ``(converged, bracket, info)``.  A valid negative residual
        found next to the boundary is a real root (the golden-section search
        does not probe that close to the boundary); otherwise ``info``
        records the boundary bracket and the length residual extrapolated to
        ``b - c = 0`` at D (linear in the boundary margin ``b - c`` at D of
        the last two valid probes; Rao 1999 PDF p4: the boundary is where the
        boundary function at D reaches zero).

        Round-4 review: ``info["boundary_limited"]`` is True only when the
        probe that ends the branch is a :class:`FixedEndInvalidRegion` with
        physical (``b - c <= 0``) evidence (``branch_end_physical``).  A
        minimum at a branch end of any other kind (numerical failure, kernel
        march end, scan limit) sets ``minimum_at_branch_end`` without
        ``branch_end_physical``: the caller then reports the verdict as
        unresolved, never as Rao's minimum length."""
        ordered = at_level(n)
        valid_n = [r for r in ordered if r["status"] == "valid"]
        if not valid_n:
            return None, None, None
        best_n = min(valid_n, key=lambda r: r["err"])
        k_best = ordered.index(best_n)
        above = ordered[k_best + 1:]
        if not above:
            at_scan_top = bool(best_n["theta_B_rad"] >= t_max - 1e-12)
            return None, None, {
                "boundary_limited": False,
                "minimum_at_branch_end": at_scan_top,
                "branch_end_physical": False if at_scan_top else None,
                "reason": ("minimum at the scan limit" if at_scan_top
                           else "minimum is not at the branch end")}
        if above[0]["status"] == "valid":
            return None, None, {"boundary_limited": False,
                                "minimum_at_branch_end": False,
                                "branch_end_physical": None,
                                "reason": "minimum is not at the branch end"}
        if above[0]["status"] not in ("invalid", "kernel_domain"):
            return None, None, {"boundary_limited": False,
                                "minimum_at_branch_end": True,
                                "branch_end_physical": False,
                                "first_invalid_status": above[0]["status"],
                                "reason": f"branch ends with status {above[0]['status']}"}
        v, u = best_n, above[0]
        for _ in range(FIXED_END_BOUNDARY_BISECT_EVALS):
            r = probe(0.5 * (v["theta_B_rad"] + u["theta_B_rad"]), n)
            boundary_refinement.append(public(r))
            if converged(r):
                return r, None, None
            if r["status"] == "valid":
                if r["err"] < 0.0:
                    return None, (v, r), None
                v = r
            else:
                u = r
        physical_end = bool(u["status"] == "invalid" and u.get("physical_invalid"))
        lower = [r for r in at_level(n)
                 if r["status"] == "valid" and r["theta_B_rad"] < v["theta_B_rad"]]
        w = lower[-1] if lower else None
        info = {
            "boundary_limited": physical_end,
            "minimum_at_branch_end": True,
            "branch_end_physical": physical_end,
            "theta_B_deg_last_valid": float(v["theta_B_deg"]),
            "theta_B_deg_first_invalid": float(u["theta_B_deg"]),
            "first_invalid_status": u["status"],
            "first_invalid_kind": u.get("invalid_kind"),
            "first_invalid_reason": u.get("reason"),
            "length_residual_last_valid": float(v["err"]),
            "bc_at_D_last_valid": v.get("bc_at_D"),
            "theta_B_deg_extrapolated": None,
            "length_residual_extrapolated": None,
            "n_de": int(n),
        }
        if not physical_end:
            info["reason"] = (
                f"branch ends with {u.get('invalid_kind') or u['status']} "
                "without dR <= 0 evidence (numerical)")
        bc_v = v.get("bc_at_D")
        bc_w = None if w is None else w.get("bc_at_D")
        if (bc_v is not None and bc_w is not None and math.isfinite(bc_v)
                and math.isfinite(bc_w) and bc_v != bc_w):
            lam = (0.0 - bc_v) / (bc_v - bc_w)
            info["theta_B_deg_extrapolated"] = float(
                v["theta_B_deg"] + lam * (v["theta_B_deg"] - w["theta_B_deg"]))
            info["length_residual_extrapolated"] = float(
                v["err"] + lam * (v["err"] - w["err"]))
            info["extrapolation_points_deg"] = [float(w["theta_B_deg"]),
                                                float(v["theta_B_deg"])]
        return None, None, info

    if converged_rec is None and bracket is None:
        level = n_lo if infeasible_level is None else infeasible_level
        conv_b, br_b, boundary_info = boundary_refine(level)
        if conv_b is not None or br_b is not None:
            converged_rec, bracket = conv_b, br_b

    if converged_rec is None and bracket is None:
        level = n_lo if infeasible_level is None else infeasible_level
        valid = sorted((r for r in at_level(level) if r["status"] == "valid"),
                       key=lambda r: r["err"])
        if not valid:
            raise RaoKernelError(
                "set_theta_b: no theta_B in "
                f"[{theta_min_deg:.1f}, {theta_max_deg:.1f}] deg produced a "
                "valid fixed-end topology; statuses: "
                + ", ".join(f"{r['theta_B_deg']:.2f}:{r['status']}"
                            for r in scan)
            )
        best = valid[0]
        if best["err"] <= 0.0:
            raise RaoKernelError(
                "set_theta_b: a valid theta_B gives a non-positive length "
                f"residual ({best['err']:+.4g} at {best['theta_B_deg']:.3f} "
                "deg) but no valid or too_low probe below it brackets the "
                "root; statuses: "
                + ", ".join(f"{r['theta_B_deg']:.2f}:{r['status']}"
                            for r in at_level(level))
            )
        above = [r for r in sorted((r for r in cache.values()),
                                   key=lambda r: r["theta_B_rad"])
                 if r["theta_B_rad"] > best["theta_B_rad"] and r["status"] != "valid"]
        # Round-4 review: the typed physics verdict needs a physical branch
        # end.  A minimum at a branch end without dR <= 0 evidence is
        # unresolved (a root beyond a numerical failure is not excluded).
        end_unresolved = bool(
            boundary_info is not None
            and boundary_info.get("minimum_at_branch_end")
            and not boundary_info.get("branch_end_physical"))
        verdict = ("unresolved_numerical_branch_end" if end_unresolved
                   else "valid_region_boundary"
                   if boundary_info is not None and boundary_info.get("boundary_limited")
                   else "interior_minimum")
        evidence = dict(base_report)
        evidence.update({
            "min_valid_length_residual": float(best["err"]),
            "theta_B_deg_at_min": float(best["theta_B_deg"]),
            "n_de_at_min": int(level),
            "valid_branch_end_deg": (float(above[0]["theta_B_deg"]) if above else None),
            "valid_branch_end_status": (above[0]["status"] if above else None),
            "valid_branch_end_kind": (above[0].get("invalid_kind") if above else None),
            "valid_branch_end_physical": (bool(above[0].get("physical_invalid"))
                                          if above else None),
            # R3-P3 (3): boundary-resolved margin.  min_valid_length_residual
            # stays the minimum over VALID probes (the verdict); the
            # extrapolated value is the residual at Rao's boundary itself.
            "valid_region_boundary": boundary_info,
            "verdict": verdict,
            "termination_reason": "no_valid_sign_change",
            "parameter_criterion_met": False,
        })
        if end_unresolved:
            raise FixedEndBranchEndUnresolved(
                "set_theta_b: the fixed-end length residual (x_E - L)/L is "
                f"still falling where the valid theta_B branch ends (minimum "
                f"{best['err']:+.4g} at theta_B {best['theta_B_deg']:.3f} deg, "
                f"n_de {level}), but the branch ends with "
                + str(boundary_info.get("reason", "an unknown status"))
                + ": whether a root exists beyond it is unresolved "
                "(numerical); this is NOT the valid-region minimum length",
                evidence,
            )
        raise FixedEndLengthInfeasible(
            "set_theta_b: the fixed-end length residual (x_E - L)/L stays "
            f"positive on the valid theta_B branch (minimum "
            f"{best['err']:+.4g} at theta_B {best['theta_B_deg']:.3f} deg, "
            f"n_de {level}; branch ends at "
            + (f"{above[0]['theta_B_deg']:.3f} deg ({above[0]['status']})"
               if above else "the scan limit")
            + (f"; {boundary_info['length_residual_extrapolated']:+.4g} "
               "extrapolated to b - c = 0 at D, theta_B "
               f"{boundary_info['theta_B_deg_extrapolated']:.3f} deg"
               if boundary_info
               and boundary_info.get("length_residual_extrapolated") is not None
               else "")
            + ("; minimum at the physical (dR <= 0) valid-region boundary"
               if verdict == "valid_region_boundary"
               else "; interior minimum of the valid branch")
            + "): the requested length is below the minimum length of the "
            "valid region in this discrete Rao model (Rao 1999 PDF p5)",
            evidence,
        )

    n_polish = 0
    polish_termination = "parameter_tolerance_met"
    classification_evals = 0
    if converged_rec is not None:
        final = converged_rec
        termination = "parameter_tolerance_met"
        bracket_width = 0.0
    else:
        lo_rec, hi_rec = bracket
        n_br = int(hi_rec["n_de"])

        def f(t: float) -> float:
            r = probe(t, n_br)
            val = signed(r)
            if val is None:
                raise _BracketInteriorInvalid(r["status"])
            return val

        def inside_valid() -> list[dict]:
            return sorted((r for r in at_level(n_br)
                           if r["status"] == "valid"
                           and lo_rec["theta_B_rad"] <= r["theta_B_rad"] <= hi_rec["theta_B_rad"]),
                          key=lambda r: r["theta_B_rad"])

        def tightest_sign_change() -> tuple[dict, dict] | None:
            """Narrowest pair of ADJACENT probes (all statuses, level
            ``n_br``) inside the polish bracket whose signed residuals
            differ in sign."""
            pts = sorted((r for r in at_level(n_br)
                          if lo_rec["theta_B_rad"] <= r["theta_B_rad"] <= hi_rec["theta_B_rad"]),
                         key=lambda r: r["theta_B_rad"])
            best_pair = None
            for a_r, b_r in zip(pts, pts[1:]):
                sa, sb = signed(a_r), signed(b_r)
                if sa is None or sb is None or sa * sb >= 0.0:
                    continue
                if (best_pair is None or b_r["theta_B_rad"] - a_r["theta_B_rad"]
                        < best_pair[1]["theta_B_rad"] - best_pair[0]["theta_B_rad"]):
                    best_pair = (a_r, b_r)
            return best_pair

        def classify_exhausted_bracket() -> tuple[str, int, dict | None]:
            """Round-4 review: the Brent budget (``max_iter``) ran out with
            ``|err| > abs_tol``.  Bisect the narrowest sign-changing pair
            until ``|err| <= abs_tol`` (a root the budget was too small for)
            or the bracket reaches ``xtol_rad`` (a jump of the residual, no
            root).  Bisection always terminates in
            ``ceil(log2(width / xtol_rad)) + 1`` evaluations (derived bound,
            no new tolerance), so an exhausted budget is never reported as a
            root or left unclassified.  Returns the outcome, the number of
            evaluations and the best valid end of the final pair."""
            pair = tightest_sign_change()
            if pair is None:
                return "iteration_budget_exhausted", 0, None
            a_r, b_r = pair
            width = b_r["theta_B_rad"] - a_r["theta_B_rad"]
            n_max = int(math.ceil(math.log2(max(width, xtol_rad) / xtol_rad))) + 1
            evals = 0

            def best_end() -> dict | None:
                ends = [r for r in (a_r, b_r) if r["status"] == "valid"]
                return min(ends, key=lambda r: abs(r["err"])) if ends else None

            for _ in range(n_max):
                if b_r["theta_B_rad"] - a_r["theta_B_rad"] <= xtol_rad:
                    break
                m_r = probe(0.5 * (a_r["theta_B_rad"] + b_r["theta_B_rad"]), n_br)
                evals += 1
                s_m = signed(m_r)
                if s_m is None:
                    return "bracket_interior_invalid", evals, best_end()
                if converged(m_r):
                    return "parameter_tolerance_met", evals, m_r
                if s_m * signed(a_r) > 0.0:
                    a_r = m_r
                else:
                    b_r = m_r
            if b_r["theta_B_rad"] - a_r["theta_B_rad"] <= xtol_rad:
                return "angle_bracket_floor", evals, best_end()
            return "iteration_budget_exhausted", evals, best_end()

        try:
            x_best, _, termination, n_polish = _brent_root(
                f, lo_rec["theta_B_rad"], signed(lo_rec),
                hi_rec["theta_B_rad"], signed(hi_rec),
                ftol=abs_tol, xtol=xtol_rad, max_iter=max_iter,
            )
            final = probe(x_best, n_br)
            if final["status"] != "valid":
                # The best point is a too_low surrogate: report the best
                # valid probe inside the bracket instead.
                final = min(inside_valid(), key=lambda r: abs(r["err"]))
        except _BracketInteriorInvalid:
            termination = "bracket_interior_invalid"
            final = min(inside_valid(), key=lambda r: abs(r["err"]))
        polish_termination = termination
        if termination == "iteration_budget_exhausted" and not converged(final):
            termination, classification_evals, end_rec = classify_exhausted_bracket()
            final = (end_rec if end_rec is not None
                     else min(inside_valid(), key=lambda r: abs(r["err"])))
        # Bracket width from the valid probes that bound the final point.
        inside = inside_valid()
        pos = [r["theta_B_rad"] for r in inside if r["err"] > 0.0]
        neg = [r["theta_B_rad"] for r in inside if r["err"] < 0.0]
        bracket_width = (min(neg) - max(pos)) if (pos and neg) else math.nan

    if (warm_start_deg is not None and warm_start_label is not None
            and final.get("d_branch") is not None
            and final.get("d_branch") != warm_start_label
            and warm_status == "bracketed"):
        # D moved to another valid run of BD relative to the previous design
        # (R3-P2 topology invariant ``d_walk_branch_id``; the raw count of
        # invalid nodes upstream of D is the width of Rao's invalid band and
        # grows continuously near the boundary, so it is NOT compared): the
        # warm bracket may sit on a different branch.  Let the cold path
        # decide (it never uses the warm start).
        topo_c, kernel_c = _set_theta_b_fixed_end_bracketed(
            run, endpoint_error, L_target=L_target, max_iter=max_iter,
            abs_tol=abs_tol, max_rrcs=max_rrcs, theta_b_init_deg=0.0,
            n_de=n_lo, n_de_polish=n_de_polish, scan_step_deg=scan_step_deg,
            theta_min_deg=theta_min_deg, theta_max_deg=theta_max_deg,
            xtol_rad=xtol_rad, fold_refine_evals=fold_refine_evals,
        )
        rep = kernel_c.theta_b_seed_report
        rep["warm_start"] = dict(base_report["warm_start"] or {},
                                 status="label_mismatch_cold_fallback",
                                 warm_root_deg=float(final["theta_B_deg"]),
                                 warm_root_label=final.get("d_branch"))
        return topo_c, kernel_c

    # Explicit topology bookkeeping.  A bracket collapsed to the angle floor
    # with |err| still above tolerance is a jump of the length residual, not
    # a root: report it as such (parameter_criterion_met stays False, so the
    # BVP shooting gate refuses promotion).  The kernel row count and the
    # D-walk branch label at the bracket ends show which change caused it.
    discontinuity = bool(
        converged_rec is None
        and termination in ("angle_bracket_floor", "bracket_interior_invalid")
        and abs(final["err"]) > abs_tol
    )
    jump_ends = tightest_sign_change() if (discontinuity and bracket is not None) else None
    if bracket is not None:
        n_br = int(bracket[1]["n_de"])
        ends = [r for r in at_level(n_br) if r["status"] == "valid"
                and bracket[0]["theta_B_rad"] <= r["theta_B_rad"]
                <= bracket[1]["theta_B_rad"]]
        topology_across_bracket = {
            "kernel_rows": sorted({r.get("rows") for r in ends
                                   if r.get("rows") is not None}),
            "d_walk_branch_labels": sorted({r.get("d_branch") for r in ends
                                            if r.get("d_branch") is not None}),
            "d_walk_invalid_nodes_before": sorted(
                {r.get("d_invalid_before") for r in ends
                 if r.get("d_invalid_before") is not None}),
        }
    else:
        topology_across_bracket = None

    topo, kernel = final["topo"], final["kernel"]
    kernel.theta_b_provenance = "fixed_end_secant"
    report = dict(base_report)
    report.update({
        "iterations": len(cache),
        "polish_evaluations": int(n_polish),
        "termination_reason": termination,
        "bracket_deg": (None if bracket is None else
                        [bracket[0]["theta_B_deg"], bracket[1]["theta_B_deg"]]),
        "best_signed_relative_error": float(final["err"]),
        "best_abs_relative_error": float(abs(final["err"])),
        "parameter_criterion_met": bool(abs(final["err"]) <= abs_tol),
        "angle_bracket_width_rad": float(bracket_width),
        "kernel_rows": final.get("rows"),
        "bd_nodes": final.get("bd_nodes"),
        # R3-P2: the branch identity is the D-walk topology invariant
        # ``d_walk_branch_id`` (valid run of BD holding D), not the raw
        # invalid-node count (kept as ``d_walk_invalid_nodes_before``).
        "d_walk_branch_label": final.get("d_branch"),
        "d_walk_invalid_nodes_before": final.get("d_invalid_before"),
        "d_at_band_edge": final.get("d_at_band_edge"),
        "boundary_margin_bc_at_D": final.get("bc_at_D"),
        "n_de_final": int(final["n_de"]),
        "length_residual_discontinuity": discontinuity,
        # Round-4 review: the Brent outcome before the classification of an
        # exhausted budget (``termination_reason`` is the final outcome).
        "polish_termination_reason": polish_termination,
        "polish_budget_exhausted": bool(polish_termination == "iteration_budget_exhausted"),
        "classification_bisections": int(classification_evals),
        # Residuals on both sides of the collapsed bracket of a jump.
        "length_residual_jump_ends": (None if jump_ends is None else [
            {"theta_B_deg": r["theta_B_deg"], "status": r["status"],
             "signed_residual": signed(r), "kernel_rows": r.get("rows"),
             "d_walk_invalid_nodes_before": r.get("d_invalid_before")}
            for r in jump_ends]),
        "topology_across_bracket": topology_across_bracket,
    })
    kernel.theta_b_seed_report = report
    return topo, kernel


# ----------------------------------------------------------------------
#  Convenience helpers retained for back-compat with rao_variational
# ----------------------------------------------------------------------


def _flow_node_seq(nodes: Iterable) -> list[FlowNode]:
    out: list[FlowNode] = []
    for n in nodes:
        if isinstance(n, FlowNode):
            out.append(n)
        elif isinstance(n, MOCNode):
            out.append(n.to_flow_node())
        elif hasattr(n, "to_flow_node"):
            out.append(n.to_flow_node())
        else:
            out.append(FlowNode(x=float(n.x), r=float(n.r),
                                M=max(float(n.M), 1.000001),
                                theta=float(n.theta)))
    return out


def _interpolate_kernel_row_index(
    row: list[MOCNode], fractional_index: float,
) -> MOCNode:
    """Interpolate one wall-first kernel row by fractional grid index."""
    if not row:
        raise ValueError("kernel row is empty")
    q = float(np.clip(fractional_index, 0.0, len(row) - 1.0))
    if q >= len(row) - 1:
        return row[-1]
    i = int(math.floor(q))
    t = q - i
    return _interp_moc_node(row[i], row[i + 1], t)


def _project_node_to_kernel_row(
    row: list[MOCNode], node: FlowNode,
) -> tuple[float, MOCNode, float]:
    """Project ``node`` onto a kernel row.

    Returns fractional wall-first index, interpolated kernel state, and the
    Euclidean x-r projection distance.
    """
    if len(row) < 2:
        raise ValueError("kernel row must contain at least two nodes")
    target = np.asarray([node.x, node.r], dtype=float)
    best_distance = float("inf")
    best_q = 0.0
    for i, (p0, p1) in enumerate(zip(row[:-1], row[1:])):
        a = np.asarray([p0.x, p0.r], dtype=float)
        b = np.asarray([p1.x, p1.r], dtype=float)
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom <= 1e-24 else float(
            np.clip(np.dot(target - a, ab) / denom, 0.0, 1.0)
        )
        distance = float(np.linalg.norm(target - (a + t * ab)))
        if distance < best_distance:
            best_distance = distance
            best_q = float(i + t)
    return (
        best_q,
        _interpolate_kernel_row_index(row, best_q),
        best_distance,
    )


def trace_kernel_cd(
    kernel: MOCKernel,
    D: FlowNode,
) -> tuple[tuple[FlowNode, ...], dict]:
    """Recover Rao's kernel-side C-D characteristic from row connectivity.

    During ``CalcRRCsAlongArc`` an interior point ``i`` receives its C+
    (left-running in the present naming convention) parent from index ``i``
    of the previous row when a special wall point enlarged the row, otherwise
    from index ``i+1``.  Reversing that connectivity from D therefore reaches
    the symmetry-axis point C without inventing a streamline or scaling the
    DE result by mass fraction.

    Start-line closure (IBR-53 round 2, S10a): when D sits close to B
    (short or low-area-ratio nozzles) the reversed C+ characteristic
    reaches the kernel's initial-value line ``rrcs[0]`` above the axis
    (measured at gamma 1.24 / L80 / n24: foot at r/Rt 0.005-0.082 for eps
    3.25-2.8, builds/ibr53/r2/solver2/q1_s10_admap.log), so it has no axis
    point.  The surface is then closed along the start line itself, from
    its axis node up to the foot: a curve from the axis to D lying in the
    computed, shock-free kernel flow, through which the integral mass and
    momentum balances hold (the kernel's throat mass flow is the start-line
    flux, ``kernel.massflow[0][0]``).  Recorded in the diagnostics
    (``start_line_closure_points``, ``start_line_closure_foot_r_over_rt``);
    a trace that reaches the axis inside the kernel is unchanged.
    """
    if not kernel.rrcs or len(kernel.rrcs[-1]) < 2:
        raise ValueError("kernel must contain a populated final BD row")
    q, projected_D, projection_distance = _project_node_to_kernel_row(
        kernel.rrcs[-1], D,
    )
    backwards: list[FlowNode] = [FlowNode(
        x=float(D.x), r=float(D.r), M=float(D.M), theta=float(D.theta),
    )]
    reached_axis = abs(float(D.r)) <= 1e-10 * max(kernel.Rt, 1.0)
    ended_on_start_line = False
    for j in range(len(kernel.rrcs) - 1, 0, -1):
        current = kernel.rrcs[j]
        previous = kernel.rrcs[j - 1]
        # A special wall insertion increases the row length by one and leaves
        # the C+ parent index unchanged.  Otherwise the parent is i+1.
        q = q if len(current) > len(previous) else q + 1.0
        q = min(q, len(previous) - 1.0)
        parent = _interpolate_kernel_row_index(previous, q)
        backwards.append(parent.to_flow_node())
        if q >= len(previous) - 1.0 - 1e-12:
            reached_axis = abs(parent.r) <= 1e-8 * max(kernel.Rt, 1.0)
            break
        if j == 1:
            ended_on_start_line = True
    closure_points = 0
    foot_r = float("nan")
    if not reached_axis and ended_on_start_line and len(kernel.rrcs[0]) >= 2:
        start_line = kernel.rrcs[0]
        foot_r = float(backwards[-1].r)
        if abs(float(start_line[-1].r)) <= 1e-8 * max(kernel.Rt, 1.0):
            k0 = int(math.floor(q + 1e-12)) + 1
            for k in range(k0, len(start_line)):
                backwards.append(start_line[k].to_flow_node())
                closure_points += 1
            reached_axis = closure_points > 0

    cd = tuple(reversed(backwards))
    radii = np.asarray([node.r for node in cd], dtype=float)
    monotone_radius = bool(
        radii.size >= 2
        and np.all(np.diff(radii) >= -1e-9 * max(kernel.Rt, 1.0))
    )
    diagnostics = {
        "method": ("nasa_kernel_row_connectivity+start_line_closure"
                   if closure_points else "nasa_kernel_row_connectivity"),
        "points": len(cd),
        "reached_axis": bool(reached_axis),
        "start_line_closure_points": int(closure_points),
        "start_line_closure_foot_r_over_rt": float(
            foot_r / max(kernel.Rt, 1e-12)) if closure_points else 0.0,
        "monotone_axis_to_d_radius": monotone_radius,
        "d_projection_distance": float(projection_distance),
        "d_projection_distance_over_rt": float(
            projection_distance / max(kernel.Rt, 1e-12)
        ),
        "d_state_mach_jump": float(D.M - projected_D.M),
        "d_state_theta_jump": float(D.theta - projected_D.theta),
    }
    return cd, diagnostics


def full_control_surface_thrust(
    kernel: MOCKernel,
    de_nodes: Iterable,
    *,
    gamma: float,
    Rt: float,
    pa_over_p0: float = 0.0,
    d_projection_tol_over_rt: float = FULL_CONTROL_D_PROJECTION_TOL_OVER_RT,
    d_mach_jump_tol: float = FULL_CONTROL_D_MACH_JUMP_TOL,
    d_theta_jump_tol: float = FULL_CONTROL_D_THETA_JUMP_TOL,
    mass_residual_rel_tol: float = FULL_CONTROL_MASS_RESIDUAL_REL_TOL,
) -> FullControlSurfaceResult:
    """Integrate thrust and mass on the complete Rao C-D-E surface.

    The four tolerances are implementation/repository reconstruction policy,
    not physical limits published by Rao or NASA.  Angular inputs are in
    radians, matching the low-level MOC state.
    """
    controls = {
        "d_projection_tol_over_rt": d_projection_tol_over_rt,
        "d_mach_jump_tol": d_mach_jump_tol,
        "d_theta_jump_tol": d_theta_jump_tol,
        "mass_residual_rel_tol": mass_residual_rel_tol,
    }
    for name, raw in controls.items():
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be numeric, not bool")
        value = float(raw)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
        controls[name] = value
    de = tuple(_flow_node_seq(de_nodes))
    if len(de) < 2:
        raise ValueError("DE must contain at least two nodes")
    cd, diag = trace_kernel_cd(kernel, de[0])
    cde = tuple(cd) + tuple(de[1:])
    cf_cd = surface_thrust_coefficient(cd, gamma, Rt, pa_over_p0)
    cf_de = surface_thrust_coefficient(de, gamma, Rt, pa_over_p0)
    cf_cde = surface_thrust_coefficient(cde, gamma, Rt, pa_over_p0)
    mass_cd = curve_mass_flux(cd, gamma)
    mass_de = curve_mass_flux(de, gamma)
    mass_cde = curve_mass_flux(cde, gamma)
    throat_mass = (
        float(kernel.massflow[0][0])
        if kernel.massflow and len(kernel.massflow[0]) else float("nan")
    )
    mass_residual_rel = (
        (mass_cde - throat_mass) / throat_mass
        if math.isfinite(throat_mass) and abs(throat_mass) > 1e-14
        else float("nan")
    )
    projection_rel = float(
        diag["d_projection_distance"] / max(abs(kernel.Rt), 1e-12)
    )
    complete = bool(
        diag["reached_axis"]
        and diag["monotone_axis_to_d_radius"]
        and math.isfinite(cf_cde)
        and cf_cde > 0.0
        and projection_rel <= controls["d_projection_tol_over_rt"]
        and abs(float(diag["d_state_mach_jump"]))
        <= controls["d_mach_jump_tol"]
        and abs(float(diag["d_state_theta_jump"]))
        <= controls["d_theta_jump_tol"]
        and math.isfinite(mass_residual_rel)
        and abs(mass_residual_rel) <= controls["mass_residual_rel_tol"]
    )
    return FullControlSurfaceResult(
        CD=tuple(cd), CDE=cde,
        cf_cd=float(cf_cd), cf_de=float(cf_de), cf_cde=float(cf_cde),
        mass_flux_cd=float(mass_cd), mass_flux_de=float(mass_de),
        mass_flux_cde=float(mass_cde),
        kernel_throat_mass_flux=float(throat_mass),
        mass_residual_rel=float(mass_residual_rel),
        d_projection_distance=float(diag["d_projection_distance"]),
        d_state_mach_jump=float(diag["d_state_mach_jump"]),
        d_state_theta_jump=float(diag["d_state_theta_jump"]),
        d_projection_tol_over_rt=controls["d_projection_tol_over_rt"],
        d_mach_jump_tol=controls["d_mach_jump_tol"],
        d_theta_jump_tol=controls["d_theta_jump_tol"],
        mass_residual_rel_tol=controls["mass_residual_rel_tol"],
        complete=complete,
    )


def curve_mass_flux(nodes, gamma: float) -> float:
    """Polyline-tangent surface mass flux (axi).  Retained for diagnostics."""
    pts = _flow_node_seq(nodes)
    total = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        dx = float(p1.x - p0.x)
        dr = float(p1.r - p0.r)
        ds = math.hypot(dx, dr)
        if ds <= 1e-12:
            continue
        beta = math.atan2(dr, dx)
        M = max(0.5 * (float(p0.M) + float(p1.M)), 1.000001)
        theta = 0.5 * (float(p0.theta) + float(p1.theta))
        r = max(0.5 * (float(p0.r) + float(p1.r)), 1e-12)
        rho = isentropic_density_ratio(M, gamma)
        T = isentropic_temperature_ratio(M, gamma)
        V = M * math.sqrt(gamma * T)
        total += 2.0 * math.pi * r * rho * V * abs(math.sin(beta - theta)) * ds
    return float(total)


def surface_thrust_coefficient(nodes, gamma: float, Rt: float,
                               pa_over_p0: float = 0.0) -> float:
    """Surface-integrated thrust coefficient on a DE polyline."""
    pts = _flow_node_seq(nodes)
    F_total = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        dx = float(p1.x - p0.x)
        dr = float(p1.r - p0.r)
        if abs(dr) <= 1e-14:
            continue
        beta = math.atan2(dr, dx)
        sin_beta = math.sin(beta)
        if abs(sin_beta) <= 1e-14:
            continue
        M = max(0.5 * (float(p0.M) + float(p1.M)), 1.000001)
        theta = 0.5 * (float(p0.theta) + float(p1.theta))
        r = max(0.5 * (float(p0.r) + float(p1.r)), 1e-12)
        p_ratio = isentropic_pressure_ratio(M, gamma)
        rho_ratio = isentropic_density_ratio(M, gamma)
        T_ratio = isentropic_temperature_ratio(M, gamma)
        V_sq = gamma * M * M * T_ratio
        momentum = (rho_ratio * V_sq * math.cos(theta)
                    * math.sin(beta - theta) / sin_beta)
        pressure = p_ratio - pa_over_p0
        F_total += 2.0 * math.pi * r * (momentum + pressure) * dr
    return float(F_total / max(math.pi * Rt * Rt, 1e-12))


# Back-compat wrappers used by existing rao_variational/tests --------------


def calc_mass_flow_along_mesh(kernel_bd, gamma: float) -> np.ndarray:
    """Cumulative wall-to-node polyline mass flux (legacy diagnostic)."""
    nodes = _flow_node_seq(kernel_bd)
    cumulative = [0.0]
    for i in range(1, len(nodes)):
        cumulative.append(cumulative[-1] + curve_mass_flux(nodes[i - 1:i + 1], gamma))
    return np.asarray(cumulative, dtype=float)


def bd_segment_at_fraction(kernel_bd, d_fraction: float) -> list[FlowNode]:
    """Wall-to-D polyline segment of BD at the given arc fraction."""
    nodes = _flow_node_seq(kernel_bd)
    if len(nodes) < 2:
        return nodes
    seg_lengths = [
        math.hypot(p1.x - p0.x, p1.r - p0.r)
        for p0, p1 in zip(nodes[:-1], nodes[1:])
    ]
    total = float(sum(seg_lengths))
    if total <= 1e-14:
        return [nodes[0]]
    target = float(np.clip(d_fraction, 0.0, 1.0)) * total
    out = [nodes[0]]
    accum = 0.0
    for p0, p1, ds in zip(nodes[:-1], nodes[1:], seg_lengths):
        if accum + ds < target:
            out.append(p1)
            accum += ds
            continue
        ratio = (target - accum) / max(ds, 1e-14)
        out.append(FlowNode(
            x=float(p0.x + ratio * (p1.x - p0.x)),
            r=float(p0.r + ratio * (p1.r - p0.r)),
            M=max(float(p0.M + ratio * (p1.M - p0.M)), 1.000001),
            theta=float(p0.theta + ratio * (p1.theta - p0.theta)),
        ))
        break
    return out


def calc_mdot_bd(kernel_bd, d_fraction: float, gamma: float) -> tuple[float, list[FlowNode]]:
    """Legacy polyline mdot up to the D fractional arc position."""
    segment = bd_segment_at_fraction(kernel_bd, d_fraction)
    return curve_mass_flux(segment, gamma), segment


def bd_lm_c1_tables(kernel_bd, gamma: float) -> dict:
    """Node tables of :func:`calc_mdot_bd_lm_c1` (one source for the host
    rule and its JAX port ``numerics.jax.assembly``, which precomputes them
    once per solve because the kernel BD is static during the LM).

    Keys: ``seg`` (segment arc lengths), ``acc`` (running arc length at each
    node, summed sequentially as the host segment search does), ``total``,
    ``x, r, M, theta`` (node values), ``sx, sr, sM, stheta``
    (:func:`bd_c1_node_slopes` in arc length), ``cum`` (cumulative polyline
    mass ``curve_mass_flux`` from the wall to each node) and ``dens``
    (``2 pi r rho V |sin(beta - theta)|`` with the C1 tangent ``beta``)."""
    nodes = _flow_node_seq(kernel_bd)
    seg = [math.hypot(p1.x - p0.x, p1.r - p0.r) for p0, p1 in zip(nodes[:-1], nodes[1:])]
    acc = [0.0]
    for ds in seg:
        acc.append(acc[-1] + ds)
    s = np.concatenate([[0.0], np.cumsum(seg)]) if seg else np.zeros(1)
    xs = np.array([float(p.x) for p in nodes])
    rs = np.array([float(p.r) for p in nodes])
    Ms = np.array([float(p.M) for p in nodes])
    ths = np.array([float(p.theta) for p in nodes])
    sx, sr, sM, sth = (bd_c1_node_slopes(s, arr) for arr in (xs, rs, Ms, ths))
    cum = np.zeros(len(nodes))
    for j in range(len(nodes) - 1):
        cum[j + 1] = cum[j] + curve_mass_flux([nodes[j], nodes[j + 1]], gamma)
    dens = np.empty(len(nodes))
    for j, p in enumerate(nodes):
        M = max(float(p.M), 1.000001)
        rho = isentropic_density_ratio(M, gamma)
        V = M * math.sqrt(gamma * isentropic_temperature_ratio(M, gamma))
        beta = math.atan2(float(sr[j]), float(sx[j]))
        dens[j] = 2.0 * math.pi * max(float(p.r), 1e-12) * rho * V * abs(
            math.sin(beta - float(p.theta)))
    return {"nodes": nodes, "seg": np.asarray(seg, dtype=float),
            "acc": np.asarray(acc, dtype=float), "total": float(sum(seg)),
            "x": xs, "r": rs, "M": Ms, "theta": ths,
            "sx": sx, "sr": sr, "sM": sM, "stheta": sth, "cum": cum, "dens": dens}


def calc_mdot_bd_lm_c1(kernel_bd, d_fraction: float,
                       gamma: float) -> tuple[float, list[FlowNode]]:
    """C1 counterpart of :func:`calc_mdot_bd` (IBR-53 W2 / S9 (a)).

    The variational LM exact-D attachment locates D with :func:`calc_mdot_bd`:
    a polyline cut at the arc fraction (D linear between BD nodes) and the
    polyline mass :func:`curve_mass_flux` up to it.  Here D's
    ``(x, r, M, theta)`` are cubic Hermites in BD arc length with the
    :func:`bd_c1_node_slopes` node derivatives (the shooting rule
    :func:`calc_mdot_bd_c1` uses the same), and the mass is a cubic Hermite
    through the exact cumulative polyline masses at the nodes with node
    slopes ``2 pi r rho V |sin(beta - theta)|`` -- the integrand of
    :func:`curve_mass_flux` with the C1 BD tangent ``beta``
    (:func:`bd_lm_c1_tables`).  Node values equal the linear rule (the same
    segment list up to the node); between nodes the map is C1 in
    ``d_fraction``.  Same return shape as :func:`calc_mdot_bd`: ``(mass,
    wall-to-D segment)`` with D last.  Interpolation order is a
    numerical-method choice.
    """
    tab = bd_lm_c1_tables(kernel_bd, gamma)
    nodes, seg = tab["nodes"], tab["seg"]
    if len(nodes) < 2:
        return curve_mass_flux(nodes, gamma), nodes
    total = tab["total"]
    if total <= 1e-14:
        return curve_mass_flux([nodes[0]], gamma), [nodes[0]]
    target = float(np.clip(d_fraction, 0.0, 1.0)) * total
    # Same segment search as bd_segment_at_fraction (acc = running sums).
    acc = tab["acc"]
    k = len(seg) - 1
    for j in range(len(seg)):
        if acc[j + 1] < target:
            continue
        k = j
        break
    ds = float(seg[k])
    if ds <= 1e-14:
        D = FlowNode(x=float(nodes[k].x), r=float(nodes[k].r),
                     M=max(float(nodes[k].M), 1.000001), theta=float(nodes[k].theta))
        return float(tab["cum"][k]), list(nodes[:k + 1]) + [D]
    ratio = float(min(max((target - float(acc[k])) / ds, 0.0), 1.0))

    def interp(name, slope):
        return _hermite(ratio, ds, float(tab[name][k]), float(tab[name][k + 1]),
                        float(tab[slope][k]), float(tab[slope][k + 1]))

    D = FlowNode(x=float(interp("x", "sx")), r=float(interp("r", "sr")),
                 M=max(float(interp("M", "sM")), 1.000001),
                 theta=float(interp("theta", "stheta")))
    return float(interp("cum", "dens")), list(nodes[:k + 1]) + [D]


def calc_mdot_bd_rule(kernel_bd, d_fraction: float, gamma: float,
                      bd_interpolation: str = "linear") -> tuple[float, list[FlowNode]]:
    """The LM exact-D attachment rule selected by ``bd_interpolation``:
    :func:`calc_mdot_bd` (``"linear"``, bit-identical default) or
    :func:`calc_mdot_bd_lm_c1` (``"c1"``)."""
    if bd_interpolation == "linear":
        return calc_mdot_bd(kernel_bd, d_fraction, gamma)
    if bd_interpolation == "c1":
        return calc_mdot_bd_lm_c1(kernel_bd, d_fraction, gamma)
    raise ValueError(f"bd_interpolation must be one of {BD_INTERPOLATION_MODES}")


def _resolve_bd_and_massflow(
    kernel: MOCKernel | list[MOCNode] | tuple,
    gamma: float,
    x_E: float,
    r_E: float,
) -> tuple[list[MOCNode], np.ndarray, float]:
    """Normalise the various kernel-style inputs into wall-first BD + massflow."""
    if isinstance(kernel, MOCKernel):
        bd = list(kernel.bd)
        mass = (kernel.massflow[-1] if kernel.massflow
                else calc_massflow_along_rrc(bd, gamma))
        return bd, np.asarray(mass, dtype=float), float(kernel.theta_B)

    # Legacy path: a wall-first sequence of FlowNode-ish objects.
    nodes: list[MOCNode] = []
    for n in kernel:
        if isinstance(n, MOCNode):
            nodes.append(n)
        else:
            nodes.append(MOCNode(
                x=float(n.x), r=float(n.r),
                M=max(float(n.M), 1.000001),
                theta=float(n.theta), gamma=float(gamma),
            ))
    mass = calc_massflow_along_rrc(nodes, gamma)
    theta_b = float(max(node.theta for node in nodes)) if nodes else 0.0
    return nodes, mass, theta_b
