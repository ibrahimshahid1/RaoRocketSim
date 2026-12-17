"""
def_branch -- Rao, Beck and Booth (1999) discontinuous-exit-flow (DEF)
construction (IBR-53 W5, solver track S6/S8, stages 1-5).

Status (round 2): stages 1-2 (the closed-form valid-region boundary and the
D' jump closure) are here.  Stage 3, the DEF fixed-end shooting, is
``nasa.calc_lrc_de`` / ``nasa.set_theta_b`` with
``d_closure="def_rao1999"`` (fixed_end only); :func:`def_control_surface_thrust`
integrates thrust and mass on C-D'-E.  Stage 4, the centred compression fan
at D' in the B-D-E march, is ``nasa.calc_bde_region`` /
``nasa.def_fan_nodes``; stage 5, the DEF wall audit, is
:func:`def_bde_audit`.  :func:`solve_def_wall` chains them into a DEF wall
(fixed-end characteristic construction; the valid family's variational LM
polish is not applied), and ``wall_stations`` serves it as
``family="def"`` (``DEF_FAMILY_AVAILABLE``).  The family label is
:data:`DEF_FAMILY`; it is never an automatic fallback for a valid-region
failure.

Source and what it specifies
----------------------------
G. V. R. Rao, J. E. Beck, T. Booth, "Nozzle Optimization for Space-Based
Vehicles", AIAA 99-2584 (``propulsion_texts/rao1999.pdf``, 6 PDF pages).
The construction the paper builds on (Rao and Beck, AIAA 94-3264, its Ref. 2)
is not in the corpus, so every closure below that the paper does not state
is an IMPLEMENTER CHOICE and is labelled as such.

* Valid-region boundary, perfect gas (PDF p3, read from the page image):
  "resulting in the following relation between alpha and theta at point D"
  ``(gamma - cos 2a)/sin 2a * sin(theta)/(cos(theta - a) cos a)
  + tan(theta - a)/tan(a) = 1`` with ``a`` the Mach angle
  (:func:`rao1999_boundary_residual`).  It is algebraically the zero of the
  NASA ``Deriv`` denominator ``b - c`` (``nasa.nasa_deriv``,
  ``rao_ift._b_minus_c``): the tests check the two agree to round-off for
  gamma 1.14-1.4, M 2.5-6, which ties the repository's valid-region test to
  the paper's own boundary.
* The jump (PDF p5): "Discontinuities in both M* and theta at the point D'
  are introduced by considering a bundle of isentropic compression waves
  coalescing at point D'.  The Prandtl-Meyer relation controls the amount of
  flow compression at the point such that Eq. (6) is satisfied."  And: "The
  isentropic compression coalesces into an induced shock wave at point D'
  but the flow process upstream of the control surface and point D' is
  still shock-free and isentropic."  (PDF p3: "By introducing a
  discontinuity in the flow parameters M* and theta at point D', one can
  overcome the limitation of the method of Ref. 1".)
* The rest of the construction is the valid-region one started from the
  modified D' state (PDF p5: "Nozzle optimization is performed using the
  modified flow parameters at point D' to compute the DEF nozzle contour").

Closure choices (implementer choices, owner confirmation pending)
-----------------------------------------------------------------
(a) D' lies on the right Mach line BD, closer to the throat than the
    valid-region boundary point (PDF p3: "All locations of point D closer
    to the throat are denoted to be in the invalid region since
    computation of the control surface cannot be accomplished").
(b) The pre-jump state is the kernel state at D' (on BD).
(c) The jump is a right-running (C-) simple-wave compression: the waves
    cross the control surface DE, which is a left-running (C+) line (Eq. 4,
    ``dR/dX = tan(theta + alpha)``), so the C+ invariant ``theta - nu`` is
    conserved across them, ``d theta = d nu < 0`` (derivation in the
    Anderson MCF sign convention; not stated in the paper).  Prandtl-Meyer
    is exact here only because the bundle has zero thickness (the
    axisymmetric source term does not act across it).
(d) "Such that Eq. (6) is satisfied" is read as EQUALITY at the post-jump
    state: the turn is the smallest compression that puts the post-jump
    state on the valid-region boundary (``b - c = 0``).  A positive margin
    would be an extra free parameter the paper does not mention.
(e) The BD mass runs from B to D' unchanged (the jump has zero thickness).
(f) DE is marched from the post-jump state; the two residuals (mass, length)
    are solved in (theta_B, D' position) by the existing fixed-end shooting
    (``nasa.calc_lrc_de``, ``d_closure="def_rao1999"``).  The post-jump
    state lies ON ``b - c = 0`` (choice (d)), where the r-parametrised NASA
    ``Deriv`` divides by zero, so every DEF trial marches DE with the
    sigma-parametrised RK4 ``nasa.find_point_e_sigma`` (the host form of
    ``rao_ift.integrate_de_sigma``: ``dr/dsigma = r sin(theta+mu)(b-c)``,
    regular at the boundary).  The validity judgement skips D' itself
    (margin exactly 0 there by construction).  [stage 3, round 2]
(g) The B-D-E region gets a centred compression fan at D' (stage 4,
    ``nasa.def_fan_nodes``): the right-running compression waves come off
    the wall just downstream of B and coalesce at D' (PDF p5).  In the
    B-D-E march they are zero-mass rows inserted between BD and the first
    DE row, all starting at D', with ``theta - nu`` conserved (closure (c))
    and equal turn steps of at most ``nasa.DEF_FAN_DTHETA_MAX_RAD``
    (0.25 deg, a numerical-method choice equal to the production kernel
    angle step); each ray is marched to the wall like any BD-to-DE row, so
    the wall turns through the compression.  The crossing audit
    (:func:`def_bde_audit`, stage 5) excludes only the zero-length links
    at D' (the fan's coalescence point by construction) and requires zero
    crossings everywhere else.  Round 3 (S12 a), numerical-method choice
    :data:`DEF_CLOSE_DE_MASS`: the wall crop closes the D'-E mass on the
    BD mass (``nasa.calc_bde_region(def_close_de_mass=True)``), so the
    BD-grid vs DE-node quadrature mismatch is spread along DE instead of
    being dumped into the last wall segment into E.
(h) Thrust on C-D'-E uses the isentropic jump (:func:`def_control_surface_thrust`:
    C-D' on the kernel side with the pre-jump state, D'-E with the
    post-jump state, summed); an oblique-shock total
    pressure ratio for the same turn is reported as a cross-check
    (:attr:`DEFJump.oblique_shock_p0_ratio`; the isentropic and shock jumps
    agree to third order in the turn).
(i) A refusal limit on the jump turn, :data:`DEF_MAX_TURN_DEG`, is a
    numerical-method choice (the paper gives no bound); exceeding it gives
    a typed refusal, never a clipped jump.
(j) Family label :data:`DEF_FAMILY`, selectable only explicitly (MDO
    ``short_nozzle_policy="def"``), never a fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

from lrekit.core.gas_dynamics import mach_from_prandtl_meyer, prandtl_meyer

DEF_FAMILY = "rao_def_rao1999"
# Numerical-method choice (closure (i)): the largest D' jump turn accepted.
# The paper states no bound.  10 deg is above every turn met in the tests
# here (<= 6.6 deg) and keeps the oblique-shock cross-check on its weak,
# attached branch at the Mach numbers of D (M 2.5-6).  Exceeding it refuses
# the request (typed) instead of clipping the jump.
DEF_MAX_TURN_DEG = 10.0
# IBR-53 round 3 (S12 a), numerical-method choice: the DEF wall crop closes
# the D'-E mass on the BD mass (nasa.calc_bde_region def_close_de_mass;
# reason in nasa._calc_wall_contour_rows: without it the BD-grid vs DE-node
# quadrature mismatch is dumped into the final wall segment into E).
DEF_CLOSE_DE_MASS = True
# Root-bracket floor above the Mach angle [rad] for the boundary-angle root
# (numerical-method choice: keeps tan(theta - alpha) finite).
_ANGLE_FLOOR_RAD = 1e-9


def nasa_boundary_margin(M: float, theta: float, gamma: float) -> float:
    """``b - c`` of NASA ``Deriv`` (the repository's valid-region margin).

    ``b = 2 (M^2 - 1)^1.5 / tan(theta)``,
    ``c = ((gamma + 1)/2 M^2 - 2) M^2 + 2``; positive inside the valid
    region (``nasa.nasa_deriv``; rao1999.pdf PDF p4 Eq. 6).
    """
    m2 = float(M) * float(M)
    b = 2.0 * (m2 - 1.0) ** 1.5 / math.tan(float(theta))
    c = (0.5 * (float(gamma) + 1.0) * m2 - 2.0) * m2 + 2.0
    return float(b - c)


def rao1999_boundary_residual(M: float, theta: float, gamma: float) -> float:
    """Left-hand side minus one of Rao 1999's perfect-gas boundary relation.

    ``(gamma - cos 2a)/sin 2a * sin(theta)/(cos(theta - a) cos a)
    + tan(theta - a)/tan(a) - 1`` with ``a = asin(1/M)`` (rao1999.pdf PDF
    p3, equation read from the rendered page image).  Zero on the boundary
    of the valid region.
    """
    a = math.asin(1.0 / float(M))
    th = float(theta)
    g = float(gamma)
    return float((g - math.cos(2.0 * a)) / math.sin(2.0 * a)
                 * math.sin(th) / (math.cos(th - a) * math.cos(a))
                 + math.tan(th - a) / math.tan(a) - 1.0)


def rao1999_boundary_theta(M: float, gamma: float) -> float | None:
    """Flow angle [rad] on the valid-region boundary at Mach ``M``.

    Root of :func:`rao1999_boundary_residual` in ``(a, pi/2)``; ``None``
    when the relation has no root there (low M, where the whole interval
    lies on one side).
    """
    a = math.asin(1.0 / float(M))
    lo, hi = a + _ANGLE_FLOOR_RAD, 0.5 * math.pi - _ANGLE_FLOOR_RAD
    f_lo = rao1999_boundary_residual(M, lo, gamma)
    f_hi = rao1999_boundary_residual(M, hi, gamma)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0.0:
        return None
    return float(brentq(lambda th: rao1999_boundary_residual(M, th, gamma), lo, hi,
                        xtol=1e-15, rtol=1e-15, maxiter=200))


@dataclass(frozen=True)
class DEFJump:
    """The D' compression jump of closure choices (c), (d), (h), (i)."""

    status: str                 # "no_jump" | "jump" | "refused"
    M_pre: float
    theta_pre: float
    M_post: float
    theta_post: float
    turn_rad: float             # theta_post - theta_pre (<= 0)
    nu_pre: float
    nu_post: float
    margin_pre: float           # nasa_boundary_margin before the jump
    margin_post: float          # ... after (0 to round-off for "jump")
    oblique_shock_p0_ratio: float   # cross-check: p02/p01 of a weak oblique
                                    # shock with the same flow deflection
    detail: str = ""


def oblique_shock_p0_ratio(M1: float, deflection: float, gamma: float) -> float:
    """Total-pressure ratio of the weak oblique shock turning ``deflection``.

    theta-beta-M relation (Anderson MCF, standard) solved for the weak
    wave angle; normal-shock total-pressure ratio at ``M1 sin(beta)``.
    Returns NaN when the deflection exceeds the attached-shock maximum.
    """
    d = abs(float(deflection))
    g = float(gamma)
    M1 = float(M1)
    if d == 0.0:
        return 1.0
    mu = math.asin(1.0 / M1)

    def f(beta):
        return (math.atan(2.0 / math.tan(beta) * (M1 * M1 * math.sin(beta) ** 2 - 1.0)
                          / (M1 * M1 * (g + math.cos(2.0 * beta)) + 2.0)) - d)

    # Weak branch: bracket from the Mach angle up to the max-deflection
    # angle, located by a coarse scan.
    betas = [mu + (0.5 * math.pi - mu) * k / 400.0 for k in range(1, 400)]
    vals = [f(b) for b in betas]
    k_max = max(range(len(vals)), key=lambda k: vals[k])
    if vals[k_max] < 0.0:
        return float("nan")
    lo, hi = mu + 1e-12, betas[k_max]
    if f(lo) * f(hi) > 0.0:
        return float("nan")
    beta = brentq(f, lo, hi, xtol=1e-15, maxiter=200)
    mn1 = M1 * math.sin(beta)
    a = ((g + 1.0) * mn1 * mn1 / ((g - 1.0) * mn1 * mn1 + 2.0)) ** (g / (g - 1.0))
    b = ((g + 1.0) / (2.0 * g * mn1 * mn1 - (g - 1.0))) ** (1.0 / (g - 1.0))
    return float(a * b)


def def_jump(M_pre: float, theta_pre: float, gamma: float, *,
             max_turn_deg: float = DEF_MAX_TURN_DEG) -> DEFJump:
    """Post-jump state at D' (closure choices (c), (d), (h), (i)).

    A pre-jump state inside the valid region (``b - c > 0``) needs no jump.
    Otherwise the turn ``delta < 0`` solves ``b - c = 0`` at
    ``(M(nu_pre + delta), theta_pre + delta)`` (``theta - nu`` conserved).
    Refused (typed) when no root lies within ``max_turn_deg`` or the
    post-jump state is not supersonic.
    """
    g = float(gamma)
    M1, th1 = float(M_pre), float(theta_pre)
    if not (M1 > 1.0 and math.isfinite(th1) and 0.0 < th1 < 0.5 * math.pi):
        raise ValueError("pre-jump state must be supersonic with 0 < theta < 90 deg")
    nu1 = float(prandtl_meyer(M1, g))
    m_pre = nasa_boundary_margin(M1, th1, g)
    nan = float("nan")
    if m_pre >= 0.0:
        return DEFJump("no_jump", M1, th1, M1, th1, 0.0, nu1, nu1, m_pre, m_pre, 1.0)

    def post(delta):
        nu2 = nu1 + delta
        if nu2 <= 0.0:
            return None
        M2 = float(mach_from_prandtl_meyer(nu2, g))
        return M2, th1 + delta

    def resid(delta):
        st = post(delta)
        return nasa_boundary_margin(st[0], st[1], g)

    d_max = -math.radians(float(max_turn_deg))
    d_floor = max(d_max, -(nu1 - 1e-9), -(th1 - 1e-9))
    st_floor = post(d_floor)
    if st_floor is None or st_floor[0] <= 1.0 or resid(d_floor) < 0.0:
        return DEFJump("refused", M1, th1, nan, nan, nan, nu1, nan, m_pre, nan, nan,
                       detail=(f"no boundary-restoring compression within "
                               f"{max_turn_deg:g} deg (closure (i) refusal)"))
    delta = float(brentq(resid, d_floor, 0.0, xtol=1e-15, maxiter=200))
    M2, th2 = post(delta)
    return DEFJump(
        "jump", M1, th1, M2, th2, delta, nu1, nu1 + delta, m_pre,
        nasa_boundary_margin(M2, th2, g),
        oblique_shock_p0_ratio(M1, delta, g),
    )


@dataclass(frozen=True)
class DEFControlSurface:
    """Thrust and mass on the DEF control surface C-D'-E (closure (h)).

    ``cf_*`` are vacuum thrust coefficients when ``pa_over_p0 = 0``
    (``nasa.surface_thrust_coefficient``).  C-D' is traced on the kernel
    from the PRE-jump D' state (``nasa.trace_kernel_cd``); D'-E carries the
    POST-jump state at its first node.  The two parts are integrated
    separately and summed, so no polyline segment averages across the jump
    (the zero-thickness fan at D' contributes no area).  ``complete`` is
    True when C was reached on the axis, C-D' is monotone in r, D' projects
    onto the kernel BD within ``nasa.FULL_CONTROL_D_PROJECTION_TOL_OVER_RT``
    and the C-D'-E mass matches the throat mass within
    ``nasa.FULL_CONTROL_MASS_RESIDUAL_REL_TOL`` (the valid family's
    ``full_control_surface_thrust`` gates, without its D-state-jump gates,
    which a DEF jump violates by construction).

    Measured caveat (IBR-53 round 2, builds/ibr53/r2/solver2/v1_s8_e4.524.log):
    at eps 4.524 / gamma 1.24 / n_kernel 24 the row-connectivity trace of
    C-D' ends on the kernel start line before the axis (``reached_axis``
    False, the same for the valid family's ``full_control_surface_thrust``
    at L 53 %), so ``complete`` is False and the C-D'-E mass misses the
    start-line share (-1.0 % valid, growing to -3.8 % as D' moves toward B
    at an 8.8-deg jump).  :attr:`cf_cde_mass_normalized` divides that
    accounting deficit out (thrust per unit C-D'-E mass flow times the
    throat mass flow) for comparisons across lengths."""

    cf_cd: float
    cf_de: float
    cf_cde: float
    mass_cd: float
    mass_de: float
    throat_mass: float
    mass_residual_rel: float
    d_projection_distance_over_rt: float
    reached_axis: bool
    monotone_cd: bool
    jump_turn_rad: float
    complete: bool

    @property
    def cf_cde_mass_normalized(self) -> float:
        """``cf_cde * throat_mass / (mass_cd + mass_de)``."""
        m = self.mass_cd + self.mass_de
        return float(self.cf_cde * self.throat_mass / m) if m > 0.0 else float("nan")


def def_control_surface_thrust(kernel, topology, *, gamma: float, Rt: float,
                               pa_over_p0: float = 0.0) -> DEFControlSurface:
    """C-D'-E thrust and mass of a ``d_closure="def_rao1999"`` topology
    (``topology.D`` = pre-jump D' on BD, ``topology.DE[0]`` = post-jump D').

    Also valid for a zero-jump (valid-region) topology, where it equals the
    split form of ``nasa.full_control_surface_thrust``."""
    from lrekit.components.nozzle.solvers import nasa

    de = tuple(nasa._flow_node_seq(topology.DE))
    if len(de) < 2:
        raise ValueError("DE must contain at least two nodes")
    D_pre = topology.D
    D_post = de[0]
    if math.hypot(float(D_post.x) - float(D_pre.x), float(D_post.r) - float(D_pre.r)) > 1e-12 * max(Rt, 1.0):
        raise ValueError("DE[0] must sit at D' (same x, r as topology.D)")
    cd, diag = nasa.trace_kernel_cd(kernel, D_pre)
    cf_cd = nasa.surface_thrust_coefficient(cd, gamma, Rt, pa_over_p0)
    cf_de = nasa.surface_thrust_coefficient(de, gamma, Rt, pa_over_p0)
    mass_cd = nasa.curve_mass_flux(cd, gamma)
    mass_de = nasa.curve_mass_flux(de, gamma)
    throat = (float(kernel.massflow[0][0])
              if kernel.massflow and len(kernel.massflow[0]) else float("nan"))
    resid = ((mass_cd + mass_de - throat) / throat
             if math.isfinite(throat) and abs(throat) > 1e-14 else float("nan"))
    proj = float(diag["d_projection_distance"]) / max(abs(float(kernel.Rt)), 1e-12)
    complete = bool(
        diag["reached_axis"] and diag["monotone_axis_to_d_radius"]
        and math.isfinite(cf_cd + cf_de) and cf_cd + cf_de > 0.0
        and proj <= nasa.FULL_CONTROL_D_PROJECTION_TOL_OVER_RT
        and math.isfinite(resid)
        and abs(resid) <= nasa.FULL_CONTROL_MASS_RESIDUAL_REL_TOL)
    return DEFControlSurface(
        cf_cd=float(cf_cd), cf_de=float(cf_de), cf_cde=float(cf_cd + cf_de),
        mass_cd=float(mass_cd), mass_de=float(mass_de), throat_mass=throat,
        mass_residual_rel=float(resid), d_projection_distance_over_rt=proj,
        reached_axis=bool(diag["reached_axis"]),
        monotone_cd=bool(diag["monotone_axis_to_d_radius"]),
        jump_turn_rad=float(D_post.theta) - float(D_pre.theta),
        complete=complete,
    )


# ----------------------------------------------------------------------
#  Stage 4-5: the DEF wall (B-D-E region with the compression fan at D')
#  and its audit (IBR-53 round 2, S8)
# ----------------------------------------------------------------------

DEF_WALL_STATUSES = ("ok", "valid_region", "def_refused")
# Construction label of the DEF wall: NASA fixed-end shooting with the DEF
# D' closure, then the B-D-E march with the centred fan (no variational LM
# polish of the control surface; the valid family's LM refines a control
# surface that is a characteristic DE already, and the DEF jump is not in
# the LM residual).
DEF_WALL_BASIS = "nasa_fixed_end_def_shooting+bde_fan_march"


@dataclass(frozen=True)
class DEFWallSolution:
    """One DEF wall (closure choice (g)) or a typed reason why there is none.

    ``status``: ``"ok"`` (a DEF wall with a nonzero jump), ``"valid_region"``
    (the converged D' needs no jump, i.e. the design is not shorter than
    Rao's valid-region minimum length of this discrete model: use the
    valid family; never switched silently) or ``"def_refused"`` (any DEF
    stage failed; ``detail`` says which).  ``construction_diagnostics``
    mirrors the valid family's ``bde_artifacts`` keys so the wall-station
    sampler (``variational.solved_bell_wall``) reads both families alike.
    """

    status: str
    detail: str = ""
    kernel: object | None = None
    topology: object | None = None
    bde_region: object | None = None
    jump: dict | None = None
    control_surface: DEFControlSurface | None = None
    audit: dict | None = None
    timings_s: dict | None = None

    @property
    def construction_diagnostics(self) -> dict:
        return {"bde_artifacts": {"kernel": self.kernel,
                                  "nasa_topology": self.topology,
                                  "bde_region": self.bde_region},
                "def_audit": self.audit or {}}

    @property
    def theta_B(self) -> float:
        return float(self.kernel.theta_B) if self.kernel is not None else float("nan")

    @property
    def theta_E(self) -> float:
        return (float(self.topology.E.theta) if self.topology is not None
                else float("nan"))


def def_bde_audit(bfe, topology, *, gamma: float, Rt: float, policy,
                  compatibility_tol: float) -> dict:
    """Stage-5 audit of a DEF B-D-E net (closure (g)).

    The valid family's measured B-D-E report
    (``variational._bde_measured_topology_report``) with the zero-length
    links of the fan at D' excluded (``drop_degenerate_links``): the fan
    rays share D' and coalesce only there, so every remaining link must
    show zero characteristic crossings.  ``mesh_complete`` mirrors the
    valid family's ``bde_physical_mesh_complete`` with the fan rows counted
    (``len(rows) == len(DE) - 1 + def_fan_rows``).  ``wall_monotone_x``: the
    wall nodes beyond B advance in x (the station sampler needs it).

    Wall tangency (``measured_wall_tangency_passes``, every segment, the
    valid family's 0.25 deg tolerance) is a DEF admissibility criterion
    since round 3 (``wall_stations.DEF_ADMISSIBILITY_CRITERIA``).  Before
    the D'-E mass closure of the crop (:data:`DEF_CLOSE_DE_MASS`) the final
    segment into E carried the BD-grid vs DE-node quadrature mismatch
    (eps 4.524 / gamma 1.24 / L48: -3.98 deg at prod24, -1.88 at prod36,
    -4.25 with 384 DE points; the unpolished valid construction shows the
    same, L53 -1.02 deg); with it, <= 0.009 deg there and <= 0.014 deg on
    every segment (builds/ibr53/r2/solver4/b2_tangency.json).
    ``wall_tangency_interior_max_deg`` (all but the last segment) and
    ``wall_tangency_last_deg`` (signed) are reported apart.
    """
    from lrekit.components.nozzle.solvers import variational as rv

    fan = int(getattr(bfe, "def_fan_rows", 0))
    report = rv._bde_measured_topology_report(
        bfe, gamma, Rt=Rt, policy=policy, compatibility_tol=compatibility_tol,
        drop_degenerate_links=True)
    expected_rows = max(len(topology.DE) - 1, 0) + fan
    wall_x = [float(p.x) for p in bfe.wall_contour]
    keys = ("crossings", "crossing_samples", "measured_crossing_passes",
            "measured_degenerate_links_excluded", "measured_mesh_link_count",
            "cplus_max", "cminus_max", "measured_compatibility_passes",
            "wall_tangency_max_deg", "measured_wall_tangency_passes")
    out = {k: report.get(k) for k in keys}
    tangency = rv._bde_wall_tangency_errors(bfe.wall_contour)
    out["wall_tangency_interior_max_deg"] = (
        float(math.degrees(max(abs(float(v)) for v in tangency[:-1])))
        if len(tangency) >= 2 else float("nan"))
    out["wall_tangency_last_deg"] = (float(math.degrees(float(tangency[-1])))
                                     if len(tangency) else float("nan"))
    out.update({
        "def_fan_rows": fan,
        "de_mass_closure_scale": float(getattr(bfe, "de_mass_closure_scale", 1.0)),
        "rows": len(bfe.rows), "expected_rows": expected_rows,
        "wall_contour_complete": bool(bfe.wall_contour_complete),
        "mesh_complete": bool(len(bfe.rows) == expected_rows
                              and bfe.wall_contour_complete),
        "wall_monotone_x": bool(len(wall_x) >= 2 and all(
            b > a for a, b in zip(wall_x[:-1], wall_x[1:]))),
        "basis": "adjacent_row_all_family_crossings_excluding_zero_length_fan_links",
    })
    return out


def def_shooting(config, *, max_turn_deg: float = DEF_MAX_TURN_DEG):
    """Stage 3 alone: the DEF fixed-end shooting of one design.

    ``(topology, kernel)`` from ``nasa.set_theta_b`` with
    ``d_closure="def_rao1999"`` and the kernel / shooting settings of the
    ``variational.RaoSolverConfig`` (exactly as :func:`solve_def_wall` and
    ``variational.solve_rao_bvp`` pass them).  Raises the solver's exception
    on failure (callers map it to a typed status).  Used on its own where
    only the control surface is needed (the boundary reference of
    ``wall_stations.def_boundary_reference``: no B-D-E march).
    """
    from lrekit.components.nozzle.solvers import nasa
    from lrekit.components.nozzle.solvers import variational as rv

    Rt = float(config.Rt)
    topology, kernel = nasa.set_theta_b(
        Rt, config.epsilon, config.length_pct, config.gamma, config.pa_over_p0,
        theta_b_init_deg=config.thetaN_guess_deg,
        n_kernel=config.n_kernel,
        n_de_points=max(config.n_control, rv.FIXED_END_SHOOTING_MIN_DE_POINTS),
        n_de_polish=max(config.n_control, rv.FIXED_END_SHOOTING_POLISH_DE_POINTS),
        theta_b_warm_start_deg=config.kernel_seed_warm_start_deg,
        theta_b_warm_start_label=config.kernel_seed_warm_start_label,
        starting_line_method=config.starting_line_method,
        L_target=rv._target_length(Rt, config.epsilon, config.length_pct),
        Ru=config.throat_upstream_radius_factor * Rt,
        Rd=config.throat_downstream_radius_factor * Rt,
        dtheta_limit=config.kernel_dtheta_limit_rad,
        mdot_tol=config.kernel_massflow_rel_tol,
        max_rrcs=config.kernel_max_rrcs,
        end_condition="fixed_end",
        max_iter=config.kernel_seed_max_iter,
        abs_tol=config.kernel_seed_abs_tol,
        d_closure="def_rao1999", def_max_turn_deg=float(max_turn_deg),
        **({} if config.bd_interpolation == "linear"
           else {"bd_interpolation": config.bd_interpolation}),
    )
    nasa._require_complete_kernel(kernel, config.kernel_max_rrcs, "DEF shooting")
    return topology, kernel


def solve_def_wall(config, *, max_turn_deg: float = DEF_MAX_TURN_DEG,
                   fan_dtheta_max_rad: float | None = None) -> DEFWallSolution:
    """Rao 1999 DEF wall of one design (closure choices (a)-(j)); host only.

    ``config`` is a ``variational.RaoSolverConfig``; its kernel and
    shooting settings are passed to ``nasa.set_theta_b`` exactly as
    ``variational.solve_rao_bvp`` passes them for the valid family, with
    ``d_closure="def_rao1999"`` (stage 3).  The B-D-E region is then
    marched with the centred compression fan at D' (``nasa.calc_bde_region``,
    stage 4) and audited (:func:`def_bde_audit`, stage 5).  Never raises
    for a design or numerical outcome: a failure is ``"def_refused"`` with
    the stage and the exception in ``detail``.
    """
    import time

    from lrekit.components.nozzle.solvers import nasa
    from lrekit.components.nozzle.solvers import variational as rv

    t0 = time.perf_counter()
    timings: dict = {}
    fan_step = (nasa.DEF_FAN_DTHETA_MAX_RAD if fan_dtheta_max_rad is None
                else float(fan_dtheta_max_rad))
    Rt = float(config.Rt)
    try:
        topology, kernel = def_shooting(config, max_turn_deg=max_turn_deg)
    except Exception as exc:  # noqa: BLE001 -- typed status, never raise
        timings["shooting"] = time.perf_counter() - t0
        return DEFWallSolution(
            status="def_refused",
            detail=f"stage 3 (DEF shooting) failed: {type(exc).__name__}: {str(exc)[:400]}",
            timings_s=timings)
    timings["shooting"] = time.perf_counter() - t0
    walk = topology.walk_diagnostics or {}
    jump = dict(walk.get("def_jump") or {})
    if jump.get("status") == "no_jump":
        return DEFWallSolution(
            status="valid_region",
            detail=("the converged D' needs no jump (b - c >= 0 at D'): the "
                    "design is in Rao's valid region; use family 'valid'"),
            kernel=kernel, topology=topology, jump=jump, timings_s=timings)
    if jump.get("status") != "jump":
        return DEFWallSolution(status="def_refused",
                               detail=f"stage 3 returned no D' jump record ({jump!r:.200})",
                               kernel=kernel, topology=topology, jump=jump,
                               timings_s=timings)
    t1 = time.perf_counter()
    try:
        bfe = nasa.calc_bde_region(kernel, topology, def_fan_dtheta_max_rad=fan_step,
                                   def_close_de_mass=DEF_CLOSE_DE_MASS)
    except Exception as exc:  # noqa: BLE001
        return DEFWallSolution(
            status="def_refused",
            detail=f"stage 4 (B-D-E fan march) failed: {type(exc).__name__}: {str(exc)[:400]}",
            kernel=kernel, topology=topology, jump=jump, timings_s=timings)
    timings["bde"] = time.perf_counter() - t1
    try:
        audit = def_bde_audit(bfe, topology, gamma=config.gamma, Rt=Rt,
                              policy=config.moc_numerical_policy,
                              compatibility_tol=config.residual_tol)
    except Exception as exc:  # noqa: BLE001
        audit = {"error": f"{type(exc).__name__}: {str(exc)[:300]}",
                 "mesh_complete": False, "measured_crossing_passes": False,
                 "wall_monotone_x": False}
    try:
        cs = def_control_surface_thrust(kernel, topology, gamma=config.gamma, Rt=Rt,
                                        pa_over_p0=config.pa_over_p0)
    except Exception as exc:  # noqa: BLE001
        cs = None
        audit["control_surface_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    timings["total"] = time.perf_counter() - t0
    failures = [name for name, ok in (
        ("mesh_complete", audit.get("mesh_complete")),
        ("bde_crossings", audit.get("measured_crossing_passes")),
        ("wall_monotone_x", audit.get("wall_monotone_x")),
    ) if not ok]
    if not bfe.wall_contour or len(bfe.wall_contour) < 2:
        return DEFWallSolution(
            status="def_refused", detail="stage 4 produced no DEF wall nodes",
            kernel=kernel, topology=topology, bde_region=bfe, jump=jump,
            control_surface=cs, audit=audit, timings_s=timings)
    audit["failures"] = tuple(failures)
    return DEFWallSolution(
        status="ok", detail="", kernel=kernel, topology=topology, bde_region=bfe,
        jump=jump, control_surface=cs, audit=audit, timings_s=timings)
