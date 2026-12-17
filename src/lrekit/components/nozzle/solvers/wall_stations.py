"""
wall_stations -- fixed-shape Rao BVP wall stations with design derivatives
(IBR-53 W3/W4, solver track S3/S4).

This is the host-side contract the MDO contour provider codes against
(``lrekit.optimization`` never calls :func:`variational.solve_rao_bvp`
directly).  One request describes one nozzle in Rt-normalised form; the
answer is a fixed number of wall stations plus their derivatives with
respect to the design parameters, or a typed status that says why there is
no contour.  Nothing here raises for a design infeasibility or for a
numerical non-convergence of a valid request; ``ValueError`` is reserved for
malformed requests.

Geometry (all lengths over Rt)
------------------------------
* Throat arc T->B of radius ``rd = Rd/Rt`` (SP-125 downstream circle), at
  ``theta = k/n_arc * theta_B`` for ``k = 0..n_arc-1``:
  ``x = rd sin(theta)``, ``r = 1 + rd (1 - cos(theta))``.  Index 0 is the
  throat (0, 1).
* Bell B->E: ``n_bell`` stations uniform in x from ``x_B = rd sin(theta_B)``
  to ``x_E = L/Rt`` with ``L = (length_pct/100)(sqrt(eps) - 1) Rt /
  tan(15 deg)`` (the definition of ``variational._target_length``).  The
  interior radii are sampled from the solved B-D-E wall nodes with the
  solved flow angles as Hermite slopes (``variational.solved_bell_wall``;
  IBR-53 W1: this interpolant reproduces the BVP's own caustic best).  The
  first bell station is B on the arc; the last is exactly
  ``(L/Rt, sqrt(eps))``.

Scale invariance: the BVP is solved at the canonical throat radius
``RT_CANONICAL``; measured invariance of the wall in Rt is 3e-10 Rt between
Rt 0.02 and 0.05 m (IBR-53 round 1, builds/ibr53/r2/w1/scale_warm.json), so
the stations and their derivatives are returned per unit Rt and d/dRt is
analytic for the caller.

Derivative bases
----------------
* ``"fd_resolve"`` (this round): central differences of warm-started full
  re-solves at ``p +- h`` (steps in ``FD_STEPS``).  The solved topology
  signature -- kernel row count, the BD segment holding D, the B-D-E row
  count and the wall node count -- must match the base solve, because the
  station map has a C0 kink where it changes (IBR-53 handoff: dz/dp jumps
  0.4-2.8 % when D crosses a BD node).  When exactly one side changes, the
  derivative of the base branch is taken with the second-order one-sided
  stencil on the clean side (one extra solve at ``p +- 2h``, which must
  keep the signature); ``fd_stencils`` records which.  Otherwise the
  derivative is refused (``derivatives_valid`` False, reason
  ``"<param>:topology_change"``); ``detail`` names the changed signature.
  Round 2 (S7): the derivatives are a separate public step,
  :func:`wall_station_derivatives` (no base re-solve; the MDO computes its
  Jacobian lazily), and :func:`solve_rao_wall_stations` with derivatives is
  exactly the base solve merged with it.  A failed warm side (or one that
  is not admissible against an admissible base) is retried cold once; a
  side outside the provider domain, or still failing, is treated like a
  topology change (dirty), so a design at a domain edge gets a one-sided
  derivative instead of a refusal.

Admissibility (S7): ``status == "ok"`` says a contour exists;
``admissible`` / ``admissibility_failures`` apply ``ADMISSIBILITY_CRITERIA``
(Rao validity, complete B-D-E mesh, no measured crossing, LM success within
the residual tolerance).  Endpoint checks (``EXIT_SPAN_REL_TOL``,
``EXIT_RADIUS_TOL_OVER_RT``) give status ``endpoint_mismatch``.
* ``"ift_lm_directional_fd"`` (planned, S3 step 2) is not implemented; it is
  never selected silently.

Families (S8)
-------------
``family="valid"`` is Rao's valid-region fixed-end construction.
``family="def"`` is Rao, Beck and Booth 1999's discontinuous exit flow
(``def_branch``; closure choices (a)-(j) are implementer choices pending
owner confirmation): the DEF fixed-end shooting
(``nasa.set_theta_b(..., d_closure="def_rao1999")``, stage 3), the B-D-E
march with the centred compression fan at D' (``nasa.calc_bde_region``,
stage 4) and its crossing audit (``def_branch.def_bde_audit``, stage 5),
built by ``def_branch.solve_def_wall`` (no variational LM polish), served
when :data:`DEF_FAMILY_AVAILABLE` is True (False this round, see there:
``"def_refused"`` until the owner confirms the closures).  A design
whose converged D' needs no jump is in the valid region: the typed status
``"valid_region"`` tells the caller to use ``family="valid"``.  Any DEF
stage failure is ``"def_refused"``.  The DEF family is selected only by the
request, never substituted for a valid-region failure, and the valid family
never becomes DEF.  DEF answers carry ``def_jump`` (the D' jump),
``cf_vac_cde`` (C-D'-E vacuum Cf) and ``cf_vac_boundary`` (C-D-E vacuum Cf
of the valid boundary nozzle at the same eps and gamma, L = L_min from
:func:`rao_minimum_length`; base answer only).

Minimum length (W4)
-------------------
:func:`rao_minimum_length` returns Rao's valid-region minimum length
``L_min(eps; gamma)`` of the fixed-end discrete model (rao1999.pdf PDF p5:
the boundary of the valid region "indicates the minimum length limit of
optimum nozzles designed in the valid region"; SP-8120, 19770009165.pdf PDF
p30: "The design method fails for nozzle lengths less than some minimum
value, and this minimum length increases with increasing area ratio").  It
seeds :func:`lrekit.numerics.jax.rao_ift.solve_minimum_length` from the last
valid theta_B below the end of the valid fixed-end branch (a theta_B scan of
the host fixed-end D placement, bisected against the first
``FixedEndInvalidRegion(physical=True)`` probe) and returns the implicit
derivative in epsilon; d/d(gamma) is a labelled central difference of two
re-converged boundary roots.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

import lrekit.components.nozzle.solvers.nasa as nasa
import lrekit.components.nozzle.solvers.variational as rv

# ----------------------------------------------------------------------
#  Constants (each classed per the IBR-53 invariants)
# ----------------------------------------------------------------------

# Numerical-method choice: canonical throat radius of the normalised solve
# (the round-1 production audits ran at 0.02 m; scale invariance 3e-10 Rt).
RT_CANONICAL = 0.02
_TAN15 = math.tan(math.radians(15.0))  # derived: 15-deg conical reference

# Production profile (IBR-53 round-1 W1 decision: n_control = n_kernel = 24
# promotes eps 4.524 to rao_variational_residual_solved; 36 for eps > ~15).
# Every value is the runner's existing Rao-BVP handoff setting
# (application/runner.py _mdo_authoritative_contour_handoff) except
# n_control/n_kernel and the theta_B shooting tolerance; these are
# numerical-method choices, not physics.
#
# kernel_seed_abs_tol 1e-8 (default 1e-6): the warm-started shooting stops
# as soon as |x_E/L - 1| <= abs_tol, so with 1e-6 a warm root sat 2.5-3.2e-7
# rad from the cold root (eps 4.524, gamma 1.24, L80, n24; slope of the
# length residual ~3.1 per rad), i.e. ~3 % of a 1e-3 FD step's theta_B
# change, one-sided -- a kink at the warm-start point
# (builds/ibr53/r2/solver/s3_thb_bias.log, s3_kink2.log).  1e-8 bounds the
# warm/cold difference by ~3e-9 rad and stays above the xtol floor
# (FIXED_END_THETA_B_XTOL_RAD 1e-9 rad x slope ~3 = 3e-9); cold roots already
# reach 2e-10-1e-9.  kernel_seed_max_iter 16 (default 8) gives the polish
# room for the tighter tolerance.
_PRODUCTION_SETTINGS = {
    "pa_over_p0": 0.0,
    "max_nfev": 4000,
    "residual_tol": 2e-3,
    "evaluate_moc": True,
    "wall_method": "bde",
    "exact_d_attachment": True,
    "kernel_d_fraction_max": 0.7,
    "physics_weight": 1.0,
    "kernel_dtheta_limit_deg": 0.25,
    "starting_line_method": "kliegel_levine",
    "angle_boundary_mode": "free",
    "kernel_seed_abs_tol": 1.0e-8,
    "kernel_seed_max_iter": 16,
}
RESOLUTION_PROFILES: dict[str, dict] = {
    f"prod{n}": {**_PRODUCTION_SETTINGS, "n_control": n, "n_kernel": n}
    for n in (12, 24, 36)
}

# Provider domain (numerical-method choice, evidence-based; widened only by
# measured sweeps).  eps 3.0 is the lowest area ratio with converged
# round-1 evidence (builds/ibr53/r2/w1/w1_e3_n24.json); eps 50 is the top of
# the gamma-1.23 grid with 36/36 solved (builds/ibr53/r2/grid_g123.json).
# Round 2 S10 (b), admissibility map eps 2.8-3.6 step 0.05 at gamma 1.24 /
# L80 / prod24 (builds/ibr53/r2/solver2/s10_admap.json, and
# s10_admap_post.json after the S10 (a) C-D start-line closure): every eps
# solves; with the closure eps 2.8-3.3 are rao_variational_residual_solved
# (C-D-E mass residual <= 1e-4) except eps 2.9, where the LM ends
# unsuccessful (lm_success fails; moc_compatible).  The floor stays 3.0:
# below it the map is not uniformly admissible and only one (gamma, L)
# cell is measured.  (The W7 eps 3.0009 'not_admissible' side is not
# reproduced: eps 3.0009 is admissible in both maps.)
# gamma: the S3 sweep (L80, prod24, eps 3 / 4.524 / 10 at gamma 1.14, 1.18,
# 1.20, 1.24; builds/ibr53/r2/solver/gamma_sweep.json) solved eps 4.524 and
# 10 to rao_variational_residual_solved at gamma 1.20 and 1.24, but at
# gamma 1.14 and 1.18 eps 4.524 ended with the LM optimizer unsuccessful
# (moc_compatible), so the lower gamma bound is 1.20.  At eps 3 / L80 every
# gamma returned all topology gates passing with reliability
# geometric_approximation (reported in the answer; not a domain refusal);
# that label came from the C-D trace ending on the kernel start line, which
# S10 (a) closes (eps 3 / gamma 1.24 is now promoted).
# Round 2 S10 (c) (builds/ibr53/r2/solver2/s10_gamma.json, L80): at gamma
# 1.14 and 1.18, eps 3 and 10 solve admissible and promoted at prod24; eps
# 4.524 is not admissible at prod24 (lm_success: optimistix LM stops without
# meeting its rtol/atol after 5539-5545 steps, and again with an 8000-step
# budget, while the weighted residual is already 8.9e-5-9.1e-5 against the
# 2e-3 gate), and solves admissible and promoted at prod36.  The prod24
# failure is an LM termination stall, not a budget or model failure; the
# bound stays 1.20 for the prod24 provider (widening needs a per-resolution
# domain or an LM stopping-rule change; listed for the owner / MDO track).
PROVIDER_EPSILON_DOMAIN = (3.0, 50.0)
PROVIDER_GAMMA_DOMAIN = (1.20, 1.40)
GAMMA_DOMAIN_EVIDENCE = (
    "IBR-53 round-1 cells: gamma 1.23 (chart grid 36/36), 1.24 (W1 audit "
    "eps 3-30), 1.4 (grid 23 solved + 13 typed minimum length); round-2 S3 "
    "sweep builds/ibr53/r2/solver/gamma_sweep.json: gamma 1.20/1.24 eps "
    "4.524/10 solved, gamma 1.14/1.18 eps 4.524 LM unsuccessful; S10 (c) "
    "builds/ibr53/r2/solver2/s10_gamma.json: gamma 1.14/1.18 eps 3/10 "
    "admissible at prod24, eps 4.524 LM stall at prod24 (also with 8000 "
    "steps), admissible at prod36"
)

# Central-difference steps for the fd_resolve basis (numerical-method
# choice): ("relative", h) means h * |p|.  Measured at eps 4.524 / gamma
# 1.24 / L80 / prod24 (builds/ibr53/r2/solver/s3_kink_e4.524.log): eps
# 1e-3 relative and gamma 1e-3 absolute crossed a kernel row-count change
# (176 -> 175 rows, a C0 kink, refused as topology_change); at 3e-4 the
# topology is constant and central differences at 3e-4 and 1e-4 agree to
# 2e-7 (eps) and 6e-5 (gamma) of the column scale.  length_pct: 0.05
# points as in test_rao_ift (not re-measured this round).
FD_STEPS: dict[str, tuple[str, float]] = {
    "epsilon": ("relative", 3.0e-4),
    "gamma": ("absolute", 3.0e-4),
    "length_pct": ("absolute", 0.05),
}
DERIVATIVE_PARAMETERS = ("epsilon", "gamma", "length_pct")

# Endpoint checks of a solved wall (numerical-method choices, moved here
# from the MDO provider in round 2 / S7 so there is one definition):
# * EXIT_SPAN_REL_TOL: the solved B-D-E wall may end short of the exit plane
#   x_E by at most this fraction of the B-E span.  The solver's one-sided
#   length floor places the solved end ~1e-5 L past the target
#   (RaoSolverConfig.length_floor_margin_rel); anything shorter than 1e-3
#   means the wall does not reach the exit plane.
# * EXIT_RADIUS_TOL_OVER_RT: largest accepted |r_wall(x_E) - sqrt(eps)| [Rt]
#   of the solved-slope Hermite at x_E.  The fixed-end solve pins r_E; the
#   measured closure is 1.3e-8-1.7e-8 Rt (IBR-53 round-1 MDO track), so
#   1e-3 Rt only refuses walls that miss the exit.  The exit station is then
#   set to exactly (x_E, sqrt(eps)).
EXIT_SPAN_REL_TOL = 1.0e-3
EXIT_RADIUS_TOL_OVER_RT = 1.0e-3

# Admissibility of a solved contour (round 2 / S7; the MDO provider's
# round-1 definition, now owned here).  ``status == "ok"`` only says a
# contour exists; ``admissible`` says it is fit to be used:
#   rao_valid          Rao 1999 Eq. (5)/(6) radial-increment validity
#                      (rao1999.pdf PDF p4) holds along DE;
#   bde_mesh_complete  net_report["bde_physical_mesh_complete"];
#   bde_crossings      net_report["measured_crossing_passes"] (no
#                      characteristic crossing in the B-D-E net: a crossing
#                      of like characteristics is a shock, Young_Thesis.pdf
#                      PDF p50);
#   lm_success         the LM optimizer reported success AND the mass and
#                      length residuals are within the profile residual_tol.
# Compatibility and axial-mass gates are resolution-limited (IBR-53 W1:
# h^3 under-resolution) and stay informative (``gates``), not blocking.
ADMISSIBILITY_CRITERIA = ("rao_valid", "bde_mesh_complete", "bde_crossings",
                          "lm_success")

# Stencil labels of the fd_resolve basis.
FD_STENCILS = ("central", "one_sided_plus", "one_sided_minus", "unavailable")

STATUSES = (
    "ok", "minimum_length", "seed_unresolved", "endpoint_mismatch",
    "solve_failed", "invalid_region", "outside_domain", "def_refused",
    "valid_region",
)
FAMILY_VALID = "rao_valid_fixed_end"
FAMILY_DEF = "rao_def_rao1999"
# IBR-53 S8.  ``DEF_WALL_IMPLEMENTED``: the DEF wall exists -- round 2
# landed stages 3-5 (DEF shooting, B-D-E compression fan at D', crossing
# audit; def_branch.solve_def_wall), evidence in tests/components/nozzle/
# test_rao_def_branch.py and builds/ibr53/r2/solver3/.
# ``DEF_FAMILY_AVAILABLE`` is the published gate the consumers mirror (the
# MDO provider copies it at import, rao_bvp_provider.DEF_FAMILY_AVAILABLE):
# it stays False, so ``family="def"`` answers ``"def_refused"``, until
# (1) the owner confirms def_branch closure choices (a)-(j) (AIAA 94-3264,
# the construction Rao 1999 builds on, is not in the corpus) and (2) the
# provider maps the new ``"valid_region"`` status and the DEF outputs
# (``def_jump``, ``cf_vac_cde`` / ``cf_vac_boundary``).  Setting it True
# serves the DEF answers below unchanged.  The DEF family is never
# substituted for a valid-region failure.
DEF_WALL_IMPLEMENTED = True
DEF_FAMILY_AVAILABLE = False
# Admissibility of a DEF answer (S8 stage 5; replaces the valid family's
# LM / Rao-validity criteria, which do not apply to the DEF construction):
#   mesh_complete             every B-D-E row (fan rows included) was built
#                             and the wall contour is complete;
#   bde_crossings             zero characteristic crossings outside the
#                             zero-length fan links at D' (a crossing of
#                             like characteristics is a shock,
#                             Young_Thesis.pdf PDF p50; the fan coalesces
#                             only at D' by construction);
#   wall_monotone_x           the wall nodes advance in x;
#   control_surface_complete  the C-D'-E surface closes (cf_vac_cde usable);
#   wall_tangency             round 3 (S12 a): every wall segment, the final
#                             one into E included, within the valid family's
#                             wall_tangency_tol_deg (0.25 deg,
#                             def_bde_audit measured_wall_tangency_passes).
#                             Possible only since the DEF crop closes the
#                             D'-E mass (def_branch.DEF_CLOSE_DE_MASS):
#                             before, the last segment carried -3.98 deg
#                             (eps 4.524 / gamma 1.24 / L48, prod24); after,
#                             <= 0.009 deg there and <= 0.014 deg on every
#                             segment at the five round-3 h-refinement designs
#                             (builds/ibr53/r2/solver4/b2_tangency.json).
DEF_ADMISSIBILITY_CRITERIA = ("mesh_complete", "bde_crossings", "wall_monotone_x",
                              "control_surface_complete", "wall_tangency")
# Reliability label of a DEF answer (not a ContourReliability value: the
# DEF wall is a fixed-end characteristic construction without the
# variational LM, so the valid family's promotion ladder does not apply).
DEF_RELIABILITY = "def_characteristic_construction"
BACKEND = "variational.solve_rao_bvp+solved_bell_wall"
MODEL_VERSION = "wall_stations.v1"

# Minimum-length seed scan (numerical-method choice): theta_B grid
# [lo, hi, step] in degrees for the valid-branch end, then bisections of the
# first valid -> invalid_physical step (2 deg / 2**6 = 0.03 deg, inside the
# 0.05-deg seed distance of the verified rao_ift boundary tests).  The
# grid's lower end is below every theta_B of the round-1 grids (>= ~20 deg)
# and kernel_domain ends the scan from above.  The valid branch spans
# >~10 deg in theta_B (gamma 1.4 scans: too_low below ~17 deg, boundary
# ~30 deg), so a 2-deg grid cannot step over it.
_LMIN_SCAN_DEG = (10.0, 44.0, 2.0)
_LMIN_BISECTIONS = 6
# Reseed margin below the boundary [deg] for d/d(gamma) re-solves
# (numerical-method choice: half of rao_ift.BOUNDARY_MIN_DISTANCE_RAD).
_LMIN_RESEED_MARGIN_DEG = 0.125
# Numerical-method choice: gamma step of the d L_min / d gamma central
# difference (two boundary roots re-solved from a seed 0.125 deg below the
# boundary; not re-measured this round).
LMIN_GAMMA_STEP = 1.0e-3

# IBR-53 round 3 / S13 (numerical-method choices, see
# _boundary_seed_theta_deg and rao_minimum_length):
# * a numerically failed probe inside the boundary bracket ends the seed
#   bisection (seed = last valid probe) once at least this many halvings
#   were done (bracket <= 2 deg / 2**3 = 0.25 deg, well inside the
#   0.125-0.25 deg distances the boundary root closes from at every ok node
#   of builds/ibr53/r2/mdo_r2/lmin2d_cache.json); earlier it stays
#   seed_failed;
# * a gamma side of d L_min / d gamma whose warm-seeded boundary root fails
#   is re-seeded from its own host scan (_boundary_seed_theta_deg at that
#   gamma) before it counts as failed; if one side still fails, the
#   second-order one-sided difference on the other side is used
#   (gamma_derivative_basis "fd_resolve_one_sided_plus|minus"), never a
#   first-order one.
_LMIN_SEED_MIN_BISECTIONS = 3

# IBR-53 round 3 (S12 b), numerical-method choice: the seed DE closure
# of the single retry of a valid-family solve whose r-stepped seed shooting
# returned seed_unresolved (variational.RaoSolverConfig.seed_de_closure;
# evidence: eps 4.524, gamma 1.24, prod24, L_min + 0.02 % -- r-step
# seed_unresolved, retry ok and admissible; at L_min + 0.1 / 0.5 % both
# closures solve, |dCf| <= 1.9e-7, wall max|dr| <= 1.6e-4 Rt).
VALID_SEED_RETRY_CLOSURE = "def_rao1999_no_jump"

# IBR-53 round 3 (S12 d): in-process memos of the DEF boundary reference.
# Numerical-method choice (memory bound, not physics): at most this many
# entries per memo, least recently used evicted first.  An entry holds a few
# floats and strings; 64 covers the distinct (eps, gamma) designs of an MDO
# line search plus their fd_resolve sides several times over.
DEF_BOUNDARY_MEMO_MAX = 64


# ----------------------------------------------------------------------
#  Request / answer dataclasses (shapes fixed by the round-1 API contract)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RaoWallRequest:
    """One normalised Rao wall request (see module docstring)."""

    epsilon: float
    gamma: float
    length_pct: float
    ru_over_rt: float = 1.5
    rd_over_rt: float = 0.382
    n_arc: int = 4
    n_bell: int = 10
    resolution: str = "prod24"
    derivatives: tuple[str, ...] = ("epsilon", "gamma")
    bd_interpolation: str = "linear"
    family: str = "valid"

    def __post_init__(self) -> None:
        for name in ("epsilon", "gamma", "length_pct", "ru_over_rt", "rd_over_rt"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                raise ValueError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if float(self.epsilon) <= 1.0:
            raise ValueError("epsilon must exceed 1")
        if float(self.gamma) <= 1.0:
            raise ValueError("gamma must exceed 1")
        if not 0.0 < float(self.length_pct) <= 200.0:
            raise ValueError("length_pct must lie in (0, 200]")
        if float(self.ru_over_rt) <= 0.0 or float(self.rd_over_rt) <= 0.0:
            raise ValueError("throat radius factors must be positive")
        if int(self.n_arc) != self.n_arc or int(self.n_arc) < 1:
            raise ValueError("n_arc must be a positive integer")
        if int(self.n_bell) != self.n_bell or int(self.n_bell) < 2:
            raise ValueError("n_bell must be an integer >= 2")
        if self.resolution not in RESOLUTION_PROFILES:
            raise ValueError(
                f"resolution must be one of {sorted(RESOLUTION_PROFILES)}")
        derivs = tuple(self.derivatives)
        bad = [d for d in derivs if d not in DERIVATIVE_PARAMETERS]
        if bad or len(set(derivs)) != len(derivs):
            raise ValueError(
                f"derivatives must be distinct members of {DERIVATIVE_PARAMETERS}")
        object.__setattr__(self, "derivatives", derivs)
        if self.bd_interpolation not in rv.BD_INTERPOLATION_MODES:
            raise ValueError(
                f"bd_interpolation must be one of {rv.BD_INTERPOLATION_MODES}")
        if self.family not in ("valid", "def"):
            raise ValueError("family must be 'valid' or 'def'")

    def parameter(self, name: str) -> float:
        return float(getattr(self, name))

    @property
    def x_exit_over_rt(self) -> float:
        return (float(self.length_pct) / 100.0) * (math.sqrt(float(self.epsilon)) - 1.0) / _TAN15


@dataclass(frozen=True)
class RaoWarmState:
    """Continuation state from a previous solve.

    ``d_theta_B_d_p`` is in radians per unit parameter (same units as
    :attr:`RaoWallStations.d_theta_B_d_p`); ``theta_B_deg`` is degrees.
    """

    epsilon: float
    gamma: float
    length_pct: float
    theta_B_deg: float
    d_walk_branch_label: int | None
    d_theta_B_d_p: dict[str, float]
    resolution: str

    def predict_theta_b_deg(self, request: RaoWallRequest) -> float:
        dtheta = 0.0
        for name, slope in self.d_theta_B_d_p.items():
            if name in DERIVATIVE_PARAMETERS and math.isfinite(float(slope)):
                dtheta += float(slope) * (request.parameter(name) - float(getattr(self, name)))
        return float(self.theta_B_deg + math.degrees(dtheta))


@dataclass(frozen=True)
class RaoWallStations:
    """Answer of :func:`solve_rao_wall_stations` (round-1 API contract)."""

    request: RaoWallRequest
    status: str
    family: str
    x_over_rt: np.ndarray
    r_over_rt: np.ndarray
    theta_B_rad: float
    theta_E_rad: float
    theta_max_rad: float
    jac_x: np.ndarray
    jac_r: np.ndarray
    d_theta_B_d_p: np.ndarray
    derivative_basis: str
    derivatives_valid: bool
    derivative_refusal_reasons: tuple[str, ...]
    topology_margin: dict[str, tuple[float, float]]
    rao_valid: bool
    b_minus_c_D: float
    reliability: str
    gates: dict[str, bool]
    internal_shock: dict
    cf_vac_cde: float | None
    warm_state: RaoWarmState | None
    model_identity: str
    timings_s: dict
    n_host_solves: int
    # Additive fields (round 1, not in the round-1 contract): the typed
    # reason of a non-ok status, and the solved-wall end mismatch to the
    # exact exit station (|dx|/Rt, |dr|/Rt) the last station overrides.
    detail: str = ""
    end_mismatch_over_rt: tuple[float, float] = (float("nan"), float("nan"))
    # Round 2: FD stencil per derivative parameter ("central",
    # "one_sided_plus", "one_sided_minus", "unavailable"; see
    # wall_station_derivatives).
    fd_stencils: dict = field(default_factory=dict)
    # Round 2 / S7 (API contract): the solved topology signature (kernel RRC
    # rows, BD segment holding D -- -1 under bd_interpolation 'c1', B-D-E
    # rows, wall nodes; see topology_signature), and the admissibility
    # verdict (ADMISSIBILITY_CRITERIA; failing criteria by name).  Empty /
    # False for a non-ok status.
    topology_signature: tuple = ()
    admissible: bool = False
    admissibility_failures: tuple = ()
    # Round 2 / S8 (family "def" only; empty / None for the valid family):
    # the D' jump {turn_deg, M_pre, theta_pre_deg, M_post, theta_post_deg,
    # x_Dp_over_rt, r_Dp_over_rt, oblique_shock_p0_ratio, fan_rows} and the
    # C-D-E vacuum Cf of the valid boundary nozzle at the same eps and gamma
    # (L = L_min), with its length in ``def_jump["boundary_length_pct"]``.
    def_jump: dict = field(default_factory=dict)
    cf_vac_boundary: float | None = None
    # Round 3 / S12 (c), additive: derivatives of the C-D-E vacuum Cf per
    # unit parameter, shape (len(request.derivatives),), from the same
    # fd_resolve re-solves and stencils as ``jac_r`` (both families).  The
    # Cf of a point is used only when its full C-D-E control surface is
    # complete (valid family: thrust_sanity cde_reconstruction_complete;
    # DEF: the C-D'-E surface ``complete``); otherwise the entry is NaN and
    # a reason prefixed ``"cf_vac_cde:"`` is in derivative_refusal_reasons.
    # ``d_cf_vac_boundary_d_p`` (DEF only, None for the valid family): the
    # total derivative of ``cf_vac_boundary`` along the boundary L = L_min(p)
    # (central differences of boundary references at p +- h with
    # L_min(p +- h) = L_min +- (dL_min/dp) h, the slopes of
    # ``def_jump["boundary_d_length_pct_d_p"]``; refusals prefixed
    # ``"cf_vac_boundary:"``).  ``derivatives_valid`` still describes the
    # station Jacobian only.
    d_cf_vac_cde_d_p: np.ndarray | None = None
    d_cf_vac_boundary_d_p: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True)
class RaoWallStationDerivatives:
    """Answer of :func:`wall_station_derivatives` (round-2 API contract).

    ``jac_x``/``jac_r`` are (n_stations, len(names)) derivatives of x/Rt and
    r/Rt per unit parameter, ``d_theta_B_d_p`` in radians per unit
    parameter; columns that could not be formed are NaN, their stencil is
    ``"unavailable"`` and a reason is in ``refusal_reasons``.
    ``topology_margin[name]`` is the (minus, plus) half-width over which the
    base topology was verified constant.
    """

    names: tuple[str, ...]
    jac_x: np.ndarray
    jac_r: np.ndarray
    d_theta_B_d_p: np.ndarray
    stencils: dict
    refusal_reasons: tuple[str, ...]
    topology_notes: tuple[str, ...]
    cold_retries: int
    n_host_solves: int
    timings_s: dict
    topology_margin: dict = field(default_factory=dict)
    derivative_basis: str = "fd_resolve"
    # Round 3 / S12 (c): Cf derivatives (see RaoWallStations); their
    # refusals are kept apart from the station refusals so that
    # ``derivatives_valid`` keeps describing the station Jacobian.
    d_cf_vac_cde_d_p: np.ndarray | None = None
    d_cf_vac_boundary_d_p: np.ndarray | None = None
    cf_refusal_reasons: tuple = ()

    @property
    def derivatives_valid(self) -> bool:
        return bool(self.names) and not self.refusal_reasons


# ----------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------


def model_identity(request: RaoWallRequest, basis: str) -> str:
    """Stable identity of the model behind an answer (no request values)."""
    payload = {
        "version": MODEL_VERSION,
        "backend": BACKEND,
        "family": FAMILY_VALID if request.family == "valid" else FAMILY_DEF,
        "resolution": request.resolution,
        "profile": RESOLUTION_PROFILES[request.resolution],
        "rt_canonical": RT_CANONICAL,
        "bd_interpolation": request.bd_interpolation,
        "stations": {"n_arc": int(request.n_arc), "n_bell": int(request.n_bell),
                     "bell_sampler": "solved_slope_hermite"},
        "derivative_basis": basis,
        "fd_steps": FD_STEPS,
    }
    if request.family == "def":
        from lrekit.components.nozzle.solvers import def_branch as _dfb

        payload["def"] = {"basis": _dfb.DEF_WALL_BASIS,
                          "max_turn_deg": _dfb.DEF_MAX_TURN_DEG,
                          "fan_dtheta_max_rad": nasa.DEF_FAN_DTHETA_MAX_RAD,
                          "admissibility": DEF_ADMISSIBILITY_CRITERIA}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return (f"{MODEL_VERSION}:{payload['family']}:{request.resolution}:"
            f"{request.bd_interpolation}:{basis}:{digest}")


def rao_wall_config(request: RaoWallRequest, *, Rt: float = RT_CANONICAL,
                    warm_theta_b_deg: float | None = None,
                    warm_label: int | None = None, **overrides) -> rv.RaoSolverConfig:
    """The :class:`RaoSolverConfig` of a request at throat radius ``Rt``."""
    settings = dict(RESOLUTION_PROFILES[request.resolution])
    settings.update(overrides)
    extra = {}
    if request.bd_interpolation != "linear":
        extra["bd_interpolation"] = request.bd_interpolation
    return rv.RaoSolverConfig(
        Rt=float(Rt), epsilon=float(request.epsilon), gamma=float(request.gamma),
        length_pct=float(request.length_pct),
        throat_upstream_radius_factor=float(request.ru_over_rt),
        throat_downstream_radius_factor=float(request.rd_over_rt),
        kernel_seed_warm_start_deg=warm_theta_b_deg,
        kernel_seed_warm_start_label=warm_label,
        **settings, **extra,
    )


def classify_solver_exception(exc: BaseException) -> tuple[str, str]:
    """Map a solver exception to ``(status, detail)``.

    Typed design infeasibilities and numerical failures of the Rao BVP
    become statuses; anything else is ``solve_failed`` with the exception
    type recorded (the MDO's ``RAO_SOLVE_FAILED``).
    """
    name = type(exc).__name__
    text = f"{name}: {str(exc)[:400]}"
    if isinstance(exc, rv.RaoMinimumLengthError):
        return "minimum_length", text
    if isinstance(exc, nasa.FixedEndLengthInfeasible):
        return "minimum_length", text
    if isinstance(exc, (rv.RaoInvalidRegionError, nasa.FixedEndInvalidRegion)):
        return "invalid_region", text
    if isinstance(exc, (rv.RaoSeedUnresolvedError, nasa.FixedEndBranchEndUnresolved)):
        return "seed_unresolved", text
    if isinstance(exc, rv.RaoEndpointMismatchError):
        return "endpoint_mismatch", text
    return "solve_failed", text


def _solve(config: rv.RaoSolverConfig):
    """``(status, solution | None, detail)`` -- never raises for solver failures."""
    try:
        sol = rv.solve_rao_bvp(config)
    except Exception as exc:  # noqa: BLE001 -- contract: typed status, never raise
        # The request (and hence the config) was validated before this call,
        # so an exception here is a solver outcome: typed infeasibilities map
        # to their statuses, everything else to "solve_failed" with the
        # exception type and message kept in ``detail``.
        status, detail = classify_solver_exception(exc)
        return status, None, detail
    art = sol.construction_diagnostics.get("bde_artifacts") or {}
    if art.get("bde_region") is None or art.get("kernel") is None:
        return "solve_failed", None, "solution carries no B-D-E wall artifacts"
    return "ok", sol, ""


def topology_signature(sol, *, bd_interpolation: str | None = None) -> tuple[int, int, int, int]:
    """Integer topology of a solved design: the fd_resolve guard.

    ``(kernel RRC rows, BD segment holding D, B-D-E rows, wall nodes)``.
    The station map has a C0 kink where any of these changes (IBR-53
    handoff and round-2 lead measurement: d(theta_B)/dp jumps 0.4-6 % when
    D crosses a BD node under the linear D rule).  Under
    ``bd_interpolation='c1'`` (read from the solved topology's walk
    diagnostics unless given) D is a C1 function of its BD arc fraction, so a
    node crossing is no longer a kink and the segment entry is ``-1``.
    """
    from lrekit.numerics.jax.rao_ift import _bd_segment_from_fraction

    art = sol.construction_diagnostics["bde_artifacts"]
    kernel, topo, bfe = art["kernel"], art["nasa_topology"], art["bde_region"]
    if bd_interpolation is None:
        walk = getattr(topo, "walk_diagnostics", None) or {}
        bd_interpolation = walk.get("bd_interpolation", "linear")
    if bd_interpolation == "c1":
        seg = -1
    else:
        seg, _ = _bd_segment_from_fraction(topo.BD, float(topo.d_fraction))
    return (len(kernel.rrcs), int(seg), len(bfe.rows), len(bfe.wall_contour))


# Round-1 private name (the MDO provider imported it before S7); kept as an
# alias of the public function.
_topology_signature = topology_signature


def _b_minus_c(M: float, theta: float, gamma: float) -> float:
    """b - c of NASA ``Deriv``'s denominator (rao_ift._b_minus_c, host form):
    Rao's valid-region boundary margin at D (rao1999.pdf PDF p4, Eq. 6)."""
    M = max(float(M), 1.000001)
    m2 = M * M
    b = 2.0 * (m2 - 1.0) ** 1.5 / math.tan(float(theta))
    c = (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0
    return float(b - c)


class StationEndpointMismatch(ValueError):
    """A solved wall does not reach / close at the exit plane
    (EXIT_SPAN_REL_TOL, EXIT_RADIUS_TOL_OVER_RT): status ``endpoint_mismatch``."""


def _stations_from_solution(sol, request: RaoWallRequest, *,
                            Rt: float = RT_CANONICAL) -> dict:
    """Station layout of the module docstring from a solved B-D-E wall.

    Raises :class:`StationEndpointMismatch` when the solved wall is unusable
    (non-monotone nodes), ends short of the exit plane by more than
    ``EXIT_SPAN_REL_TOL`` of the B-E span, or misses ``sqrt(eps)`` at the
    exit plane by more than ``EXIT_RADIUS_TOL_OVER_RT``.
    """
    art = sol.construction_diagnostics["bde_artifacts"]
    kernel, bfe, topo = art["kernel"], art["bde_region"], art["nasa_topology"]
    theta_b = float(kernel.theta_B)
    rd = float(request.rd_over_rt)
    n_arc, n_bell = int(request.n_arc), int(request.n_bell)
    k = np.arange(n_arc, dtype=float)
    th_arc = k / n_arc * theta_b
    x_arc = rd * np.sin(th_arc)
    r_arc = 1.0 + rd * (1.0 - np.cos(th_arc))
    x_b = rd * math.sin(theta_b)
    r_b = 1.0 + rd * (1.0 - math.cos(theta_b))
    x_e = request.x_exit_over_rt
    r_e = math.sqrt(float(request.epsilon))
    try:
        wall = rv.solved_bell_wall(sol, Rt=Rt, rd_over_rt=rd)
    except ValueError as exc:
        raise StationEndpointMismatch(f"solved B-D-E wall unusable: {exc}") from exc
    x_end = wall.x_end / Rt
    span = x_e - x_b
    if x_end < x_e - EXIT_SPAN_REL_TOL * span:
        raise StationEndpointMismatch(
            f"solved wall ends at x/Rt={x_end:.6g}, short of the exit plane "
            f"x/Rt={x_e:.6g} by more than {EXIT_SPAN_REL_TOL:g} of the B-E span")
    r_exit = wall.r(x_e * Rt) / Rt
    if abs(r_exit - r_e) > EXIT_RADIUS_TOL_OVER_RT:
        raise StationEndpointMismatch(
            f"solved wall radius at the exit plane misses sqrt(eps) by "
            f"{r_exit - r_e:.3e} Rt (tolerance {EXIT_RADIUS_TOL_OVER_RT:g})")
    x_bell = np.linspace(x_b, x_e, n_bell)
    r_bell = np.empty(n_bell)
    r_bell[0] = r_b
    r_bell[-1] = r_e
    for i in range(1, n_bell - 1):
        r_bell[i] = wall.r(float(x_bell[i]) * Rt) / Rt
    r_end = wall.r(wall.x_end) / Rt
    thetas = [theta_b] + [float(p.theta) for p in bfe.wall_contour]
    return {
        "x": np.concatenate([x_arc, x_bell]),
        "r": np.concatenate([r_arc, r_bell]),
        "theta_B": theta_b,
        "theta_max": float(max(thetas)),
        "end_mismatch": (abs(x_end - x_e), abs(r_end - r_e)),
        "exit_radius_error": float(r_exit - r_e),
        "b_minus_c_D": _b_minus_c(topo.D.M, topo.D.theta, float(request.gamma)),
    }


def admissibility(sol, request: RaoWallRequest) -> tuple[bool, tuple[str, ...]]:
    """``(admissible, failing criteria)`` of a solved contour
    (``ADMISSIBILITY_CRITERIA``; the round-1 MDO provider definition)."""
    cd = sol.construction_diagnostics
    report = cd.get("net_report") or {}
    tol = float(RESOLUTION_PROFILES[request.resolution]["residual_tol"])
    residuals = sol.residuals
    verdicts = {
        "rao_valid": bool(sol.rao_validity is not None and sol.rao_validity.valid),
        "bde_mesh_complete": bool(report.get("bde_physical_mesh_complete", False)),
        "bde_crossings": bool(report.get("measured_crossing_passes", False)),
        "lm_success": bool(
            getattr(sol.control_surface, "optimizer_success", False)
            and abs(float(residuals.mass_residual_rel)) <= tol
            and abs(float(residuals.length_residual_rel)) <= tol),
    }
    failures = tuple(name for name in ADMISSIBILITY_CRITERIA if not verdicts[name])
    return (not failures), failures


def _gates(sol) -> dict[str, bool]:
    cd = sol.construction_diagnostics
    nr = cd.get("net_report") or {}
    gate_report = cd.get("gate_report") or {}
    gates = {name: bool(nr.get(name, False)) for name in rv._BDE_PHYSICAL_TOPOLOGY_GATE_KEYS}
    gates.update({
        # Round 3 (S12 c): the full C-D-E surface behind thrust_coefficient
        # (cf_vac_cde) is complete; otherwise cf_vac_cde is the partial D-E
        # integral and is never differentiated.
        "cde_reconstruction_complete": bool(
            (cd.get("thrust_sanity") or {}).get("cde_reconstruction_complete", False)),
        "bde_topology_passes": bool(nr.get("passes", False)),
        "bde_physical_mesh_complete": bool(nr.get("bde_physical_mesh_complete", False)),
        "bde_zero_crossings": int(nr.get("crossings", 1) or 0) == 0,
        "lm_success": bool((gate_report.get("optimizer") or {}).get("success", False)),
        "rao_valid": bool(sol.rao_validity is not None and sol.rao_validity.valid),
        "theta_b_shooting_passes": bool(
            (cd.get("theta_b_shooting") or {}).get("passes", False)),
        "converged": bool(sol.converged),
    })
    # The solver's own promotion flags behind ``reliability`` (bvp, moc,
    # thrust sanity), so a consumer sees why a solved wall is not
    # ``rao_variational_residual_solved``.
    promotion = gate_report.get("promotion") or {}
    for key in ("bvp_passes", "moc_passes", "thrust_passes"):
        gates[f"promotion_{key}"] = bool(promotion.get(key, False))
    return gates


def _empty_answer(request: RaoWallRequest, status: str, detail: str, *,
                  t0: float, n_solves: int, basis: str = "unavailable") -> RaoWallStations:
    n = int(request.n_arc) + int(request.n_bell)
    nd = len(request.derivatives)
    nan_n = np.full(n, np.nan)
    return RaoWallStations(
        request=request, status=status,
        family=FAMILY_VALID if request.family == "valid" else FAMILY_DEF,
        x_over_rt=nan_n.copy(), r_over_rt=nan_n.copy(),
        theta_B_rad=float("nan"), theta_E_rad=float("nan"), theta_max_rad=float("nan"),
        jac_x=np.full((n, nd), np.nan), jac_r=np.full((n, nd), np.nan),
        d_theta_B_d_p=np.full(nd, np.nan), derivative_basis="unavailable",
        derivatives_valid=False, derivative_refusal_reasons=(f"status:{status}",),
        topology_margin={}, rao_valid=False, b_minus_c_D=float("nan"),
        reliability="unavailable", gates={}, internal_shock={},
        cf_vac_cde=None, warm_state=None,
        model_identity=model_identity(request, basis),
        timings_s={"total": time.perf_counter() - t0}, n_host_solves=n_solves,
        detail=detail,
        d_cf_vac_cde_d_p=np.full(nd, np.nan),
        d_cf_vac_boundary_d_p=(np.full(nd, np.nan) if request.family == "def" else None),
    )


def _step(name: str, value: float) -> float:
    kind, h = FD_STEPS[name]
    return float(h * abs(value)) if kind == "relative" else float(h)


def _replace_param(request: RaoWallRequest, name: str, value: float) -> RaoWallRequest:
    fields = {f: getattr(request, f) for f in RaoWallRequest.__dataclass_fields__}
    fields[name] = float(value)
    return RaoWallRequest(**fields)


def _domain_refusal(request: RaoWallRequest) -> str:
    """Empty string inside the provider domain, else the typed detail."""
    eps, gam = float(request.epsilon), float(request.gamma)
    if (PROVIDER_EPSILON_DOMAIN[0] <= eps <= PROVIDER_EPSILON_DOMAIN[1]
            and PROVIDER_GAMMA_DOMAIN[0] <= gam <= PROVIDER_GAMMA_DOMAIN[1]):
        return ""
    return (f"(epsilon, gamma) = ({eps:g}, {gam:g}) outside the provider domain "
            f"eps {PROVIDER_EPSILON_DOMAIN}, gamma {PROVIDER_GAMMA_DOMAIN}")


@dataclass
class _Point:
    """One host solve, post-processed (internal)."""

    status: str
    detail: str = ""
    sol: object | None = None
    stations: dict | None = None
    signature: tuple | None = None
    admissible: bool = False
    failures: tuple = ()
    label: int | None = None
    # Round 3 / S12 (c): C-D-E vacuum Cf usable for a derivative (None
    # unless the full control surface is complete; see _usable_cf).
    cf: float | None = None
    # Round 3 / S12 (b): DE closure of the valid seed shooting that solved
    # this point ("valid", or VALID_SEED_RETRY_CLOSURE after a
    # seed_unresolved r-stepped seed; see _solve_point).
    seed_de_closure: str = "valid"


def _usable_cf(sol) -> float | None:
    """C-D-E vacuum Cf of a solved point if its full control surface is
    complete, else None (a partial D-E value is never differentiated).

    Valid family: ``thrust_coefficient`` with
    ``construction_diagnostics["thrust_sanity"]["cde_reconstruction_complete"]``
    (``variational`` falls back to the partial D-E integral otherwise).
    DEF: ``control_surface.cf_cde`` with ``control_surface.complete``."""
    cs = getattr(sol, "control_surface", None)
    if hasattr(sol, "jump"):  # DEFWallSolution
        if cs is None or not cs.complete or not math.isfinite(float(cs.cf_cde)):
            return None
        return float(cs.cf_cde)
    cd = getattr(sol, "construction_diagnostics", None) or {}
    ts = cd.get("thrust_sanity") or {}
    cf = getattr(sol, "thrust_coefficient", None)
    if not ts.get("cde_reconstruction_complete") or cf is None or not math.isfinite(float(cf)):
        return None
    return float(cf)


def _def_admissibility(sol) -> tuple[bool, tuple[str, ...]]:
    """``(admissible, failing criteria)`` of a DEF wall
    (``DEF_ADMISSIBILITY_CRITERIA``)."""
    audit = sol.audit or {}
    cs = sol.control_surface
    verdicts = {
        "mesh_complete": bool(audit.get("mesh_complete", False)),
        "bde_crossings": bool(audit.get("measured_crossing_passes", False)),
        "wall_monotone_x": bool(audit.get("wall_monotone_x", False)),
        "control_surface_complete": bool(cs is not None and cs.complete),
        "wall_tangency": bool(audit.get("measured_wall_tangency_passes", False)),
    }
    failures = tuple(n for n in DEF_ADMISSIBILITY_CRITERIA if not verdicts[n])
    return (not failures), failures


def _solve_point_def(request: RaoWallRequest, *, warm_theta_b_deg: float | None = None,
                     warm_label: int | None = None) -> _Point:
    """DEF counterpart of :func:`_solve_point` (``def_branch.solve_def_wall``)."""
    from lrekit.components.nozzle.solvers import def_branch as dfb

    sol = dfb.solve_def_wall(rao_wall_config(
        request, warm_theta_b_deg=warm_theta_b_deg, warm_label=warm_label))
    if sol.status != "ok":
        return _Point(status=sol.status, detail=sol.detail)
    try:
        stations = _stations_from_solution(sol, request)
    except StationEndpointMismatch as exc:
        return _Point(status="endpoint_mismatch", detail=str(exc), sol=sol)
    admissible, failures = _def_admissibility(sol)
    label = (getattr(sol.kernel, "theta_b_seed_report", None) or {}).get(
        "d_walk_branch_label")
    return _Point(status="ok", sol=sol, stations=stations,
                  signature=topology_signature(sol, bd_interpolation=request.bd_interpolation),
                  admissible=admissible, failures=failures,
                  label=(None if label is None else int(label)), cf=_usable_cf(sol))


def _solve_point(request: RaoWallRequest, *, warm_theta_b_deg: float | None = None,
                 warm_label: int | None = None,
                 seed_de_closure: str | None = None) -> _Point:
    """Solve + stations + signature + admissibility; never raises for a
    solver outcome.  (Test seam: fast tests replace this function.)

    Valid family, round 3 (S12 b): ``seed_de_closure=None`` (default) solves
    with the r-stepped seed shooting and, only if that returns
    ``seed_unresolved``, re-solves once with
    ``RaoSolverConfig.seed_de_closure = VALID_SEED_RETRY_CLOSURE`` (the
    sigma-RK4 DE march, accepted only without a D' jump); the point records
    the closure used (``_Point.seed_de_closure``) and the answer reports it
    (gate ``valid_seed_def_closure_retry``, detail).  An explicit closure
    solves with that closure only (the fd_resolve sides of a retried base).
    """
    if request.family == "def":
        return _solve_point_def(request, warm_theta_b_deg=warm_theta_b_deg,
                                warm_label=warm_label)
    closure = "valid" if seed_de_closure is None else seed_de_closure
    point = _solve_point_valid(request, warm_theta_b_deg=warm_theta_b_deg,
                               warm_label=warm_label, seed_de_closure=closure)
    if seed_de_closure is None and point.status == "seed_unresolved":
        retry = _solve_point_valid(request, warm_theta_b_deg=warm_theta_b_deg,
                                   warm_label=warm_label,
                                   seed_de_closure=VALID_SEED_RETRY_CLOSURE)
        if retry.status == "ok":
            retry.detail = (f"valid seed re-solved with seed_de_closure="
                            f"{VALID_SEED_RETRY_CLOSURE!r} after the r-stepped seed "
                            f"shooting returned seed_unresolved ({point.detail[:160]})")
            return retry
        point.detail = (f"{point.detail}; retry with seed_de_closure="
                        f"{VALID_SEED_RETRY_CLOSURE!r}: {retry.status}: {retry.detail[:200]}")
    return point


def _solve_point_valid(request: RaoWallRequest, *, warm_theta_b_deg: float | None,
                       warm_label: int | None, seed_de_closure: str) -> _Point:
    overrides = {} if seed_de_closure == "valid" else {"seed_de_closure": seed_de_closure}
    status, sol, detail = _solve(rao_wall_config(
        request, warm_theta_b_deg=warm_theta_b_deg, warm_label=warm_label, **overrides))
    if status != "ok":
        return _Point(status=status, detail=detail, seed_de_closure=seed_de_closure)
    try:
        stations = _stations_from_solution(sol, request)
    except StationEndpointMismatch as exc:
        return _Point(status="endpoint_mismatch", detail=str(exc), sol=sol,
                      seed_de_closure=seed_de_closure)
    admissible, failures = admissibility(sol, request)
    label = (sol.construction_diagnostics.get("theta_b_shooting") or {}).get(
        "seed_d_walk_branch_label")
    return _Point(status="ok", sol=sol, stations=stations,
                  signature=topology_signature(sol, bd_interpolation=request.bd_interpolation),
                  admissible=admissible, failures=failures,
                  label=(None if label is None else int(label)), cf=_usable_cf(sol),
                  seed_de_closure=seed_de_closure)


def _base_answer(request: RaoWallRequest, point: _Point, *, t0: float,
                 timings: dict, n_solves: int) -> RaoWallStations:
    """The ok answer of a solved point, without derivatives."""
    sol, base = point.sol, point.stations
    n = base["x"].size
    nd = len(request.derivatives)
    eps, gam = float(request.epsilon), float(request.gamma)
    theta_b_deg = math.degrees(base["theta_B"])
    warm_out = RaoWarmState(
        epsilon=eps, gamma=gam, length_pct=float(request.length_pct),
        theta_B_deg=theta_b_deg, d_walk_branch_label=point.label,
        d_theta_B_d_p={}, resolution=request.resolution,
    )
    timings = dict(timings)
    timings["total"] = time.perf_counter() - t0
    return RaoWallStations(
        request=request, status="ok", family=FAMILY_VALID,
        x_over_rt=base["x"], r_over_rt=base["r"],
        theta_B_rad=base["theta_B"], theta_E_rad=float(sol.theta_E),
        theta_max_rad=base["theta_max"],
        jac_x=np.full((n, nd), np.nan), jac_r=np.full((n, nd), np.nan),
        d_theta_B_d_p=np.full(nd, np.nan),
        derivative_basis="unavailable", derivatives_valid=False,
        derivative_refusal_reasons=(), topology_margin={},
        rao_valid=bool(sol.rao_validity is not None and sol.rao_validity.valid),
        b_minus_c_D=base["b_minus_c_D"],
        reliability=str(sol.reliability.value),
        gates={**_gates(sol),
               "valid_seed_def_closure_retry": point.seed_de_closure != "valid"},
        internal_shock=dict(sol.construction_diagnostics.get("internal_shock") or {}),
        cf_vac_cde=(float(sol.thrust_coefficient)
                    if sol.thrust_coefficient is not None
                    and math.isfinite(float(sol.thrust_coefficient)) else None),
        warm_state=warm_out,
        model_identity=model_identity(request, "unavailable"),
        timings_s=timings, n_host_solves=n_solves,
        end_mismatch_over_rt=tuple(float(v) for v in base["end_mismatch"]),
        fd_stencils={},
        detail=(point.detail if point.seed_de_closure != "valid" else ""),
        topology_signature=tuple(int(v) for v in point.signature),
        admissible=bool(point.admissible),
        admissibility_failures=tuple(point.failures),
        d_cf_vac_cde_d_p=np.full(nd, np.nan),
    )


_LMIN_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()
_BOUNDARY_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()


def _memo_get(memo: OrderedDict, key: tuple):
    if key in memo:
        memo.move_to_end(key)
        return memo[key]
    return None


def _memo_put(memo: OrderedDict, key: tuple, value) -> None:
    memo[key] = value
    memo.move_to_end(key)
    while len(memo) > DEF_BOUNDARY_MEMO_MAX:
        memo.popitem(last=False)


def clear_def_boundary_memo() -> None:
    """Empty the in-process DEF boundary memos (tests, long runs)."""
    _LMIN_MEMO.clear()
    _BOUNDARY_MEMO.clear()


def _lmin_key(request: RaoWallRequest) -> tuple:
    # L_min depends on (eps, gamma, resolution, Ru, Rd) only: not on the
    # request's length, and not on the BD rule (rao_minimum_length always
    # uses the linear rule of its profile).
    return (float(request.epsilon), float(request.gamma), request.resolution,
            float(request.ru_over_rt), float(request.rd_over_rt))


def _memo_minimum_length(request: RaoWallRequest) -> RaoMinimumLength:
    """:func:`rao_minimum_length` (no gamma derivative) of the request's
    (eps, gamma), memoised on (eps, gamma, resolution, ru, rd)."""
    key = _lmin_key(request)
    hit = _memo_get(_LMIN_MEMO, key)
    if hit is not None:
        return hit
    lm = rao_minimum_length(request.epsilon, request.gamma,
                            ru_over_rt=request.ru_over_rt, rd_over_rt=request.rd_over_rt,
                            resolution=request.resolution, gamma_derivative=False)
    _memo_put(_LMIN_MEMO, key, lm)
    return lm


def _boundary_record(request: RaoWallRequest, length_pct: float) -> dict:
    """C-D-E vacuum Cf of the DEF construction at ``length_pct`` (the valid
    boundary nozzle when ``length_pct`` is L_min: no jump there), memoised
    on (eps, gamma, resolution, ru, rd, bd_interpolation, length_pct).
    Only the DEF shooting (always cold, so a memo hit equals a fresh
    solve) and the control surface are built, no B-D-E march.
    ``{"cf": float | None, "theta_B_deg", "jump_status", "detail",
    "seconds"}``; never raises for a solver outcome."""
    from dataclasses import replace

    from lrekit.components.nozzle.solvers import def_branch as dfb

    key = _lmin_key(request) + (request.bd_interpolation, float(length_pct))
    hit = _memo_get(_BOUNDARY_MEMO, key)
    if hit is not None:
        return hit
    req_b = replace(request, length_pct=float(length_pct), derivatives=(), family="def")
    t0 = time.perf_counter()
    rec = {"cf": None, "theta_B_deg": float("nan"), "jump_status": None, "detail": ""}
    try:
        topo, kernel = dfb.def_shooting(rao_wall_config(req_b))
    except Exception as exc:  # noqa: BLE001 -- typed outcome, never raise
        rec["detail"] = f"boundary construction failed: {type(exc).__name__}: {str(exc)[:200]}"
    else:
        rec["theta_B_deg"] = math.degrees(float(kernel.theta_B))
        jump = (topo.walk_diagnostics or {}).get("def_jump") or {}
        rec["jump_status"] = jump.get("status")
        try:
            cs = dfb.def_control_surface_thrust(kernel, topo, gamma=float(request.gamma),
                                                Rt=RT_CANONICAL)
        except ValueError as exc:
            rec["detail"] = f"boundary control surface failed: {exc}"
        else:
            if cs.complete:
                rec["cf"] = float(cs.cf_cde)
                rec["detail"] = f"boundary jump status {rec['jump_status']}"
            else:
                rec["detail"] = (f"boundary C-D-E surface incomplete (mass residual "
                                 f"{cs.mass_residual_rel:.3g})")
    rec["seconds"] = time.perf_counter() - t0
    _memo_put(_BOUNDARY_MEMO, key, rec)
    return rec


def def_boundary_reference(request: RaoWallRequest, *,
                           l_min_pct: float | None = None) -> tuple[float | None, float, str]:
    """``(cf_vac_boundary, L_min, detail)`` for a DEF request.

    The valid boundary nozzle at the request's (eps, gamma): ``L_min`` from
    :func:`rao_minimum_length` (rao1999.pdf PDF p6: "The nozzle that
    delivers maximum vacuum thrust for a given length is obtained by
    selecting the area ratio on the boundary of the valid region"), then
    the DEF construction at ``L_min`` (no jump there) and its C-D-E vacuum
    Cf (``def_branch.def_control_surface_thrust``).  ``None`` with a reason
    when either step fails.

    Round 3 (S12 d): with ``l_min_pct`` given (e.g. the MDO's own L_min
    table), :func:`rao_minimum_length` is skipped and the reference is
    built at that length.  Both steps are memoised in-process (bounded LRU
    of ``DEF_BOUNDARY_MEMO_MAX`` entries each): L_min on (eps, gamma,
    resolution, ru, rd), the boundary Cf on (eps, gamma, resolution, ru,
    rd, bd_interpolation, length), so neither a resolution, a BD rule nor
    a supplied length can alias another entry.
    """
    if l_min_pct is None:
        lm = _memo_minimum_length(request)
        if lm.status != "ok" or not math.isfinite(lm.length_pct):
            return None, float("nan"), f"L_min unavailable ({lm.status}: {lm.detail[:200]})"
        length = float(lm.length_pct)
    else:
        length = float(l_min_pct)
        if not (math.isfinite(length) and 0.0 < length <= 200.0):
            raise ValueError("l_min_pct must be finite and lie in (0, 200]")
    rec = _boundary_record(request, length)
    return rec["cf"], length, rec["detail"]


def _peek_eps_slope(request: RaoWallRequest) -> float:
    """dL_min/deps of a memoised :func:`rao_minimum_length` record (implicit
    derivative), NaN if none is memoised.  Never solves."""
    lm = _LMIN_MEMO.get(_lmin_key(request))
    if lm is None or lm.status != "ok":
        return float("nan")
    return float(lm.d_length_pct_d_epsilon)


def _def_base_answer(request: RaoWallRequest, point: _Point, *, t0: float,
                     timings: dict, n_solves: int, boundary: bool = True,
                     boundary_length_pct: float | None = None,
                     boundary_length_slopes: dict | None = None) -> RaoWallStations:
    """The ok answer of a solved DEF point, without derivatives."""
    sol, base = point.sol, point.stations
    n = base["x"].size
    nd = len(request.derivatives)
    jump = sol.jump or {}
    topo = sol.topology
    bfe = sol.bde_region
    audit = dict(sol.audit or {})
    cs = sol.control_surface
    x_e = request.x_exit_over_rt * RT_CANONICAL
    r_e = math.sqrt(float(request.epsilon)) * RT_CANONICAL
    timings = dict(timings)
    cf_boundary, l_min, boundary_detail = (None, float("nan"), "not computed")
    b_source, b_slopes = None, {}
    if boundary:
        t_b = time.perf_counter()
        if boundary_length_pct is None:
            # The solver's own L_min (memoised rao_minimum_length).
            cf_boundary, l_min, boundary_detail = def_boundary_reference(request)
            b_source = "rao_minimum_length"
            b_slopes = {"length_pct": 0.0, "epsilon": _peek_eps_slope(request)}
        else:
            cf_boundary, l_min, boundary_detail = def_boundary_reference(
                request, l_min_pct=float(boundary_length_pct))
            b_source = "supplied"
            b_slopes = {"length_pct": 0.0}
            b_slopes.update({str(k): float(v)
                             for k, v in dict(boundary_length_slopes or {}).items()})
        timings["boundary_reference"] = time.perf_counter() - t_b
    def_jump = {
        "turn_deg": math.degrees(float(jump.get("turn_rad", float("nan")))),
        "M_pre": float(jump.get("M_pre", float("nan"))),
        "theta_pre_deg": math.degrees(float(jump.get("theta_pre", float("nan")))),
        "M_post": float(jump.get("M_post", float("nan"))),
        "theta_post_deg": math.degrees(float(jump.get("theta_post", float("nan")))),
        "x_Dp_over_rt": float(topo.D.x) / RT_CANONICAL,
        "r_Dp_over_rt": float(topo.D.r) / RT_CANONICAL,
        "oblique_shock_p0_ratio": float(jump.get("oblique_shock_p0_ratio", float("nan"))),
        "margin_post": float(jump.get("margin_post", float("nan"))),
        "fan_rows": int(getattr(bfe, "def_fan_rows", 0)),
        "boundary_length_pct": float(l_min),
        "boundary_detail": boundary_detail,
        # Round 3 (S12 c/d): where L_min came from ("rao_minimum_length" or
        # "supplied" by the caller) and dL_min/dp per unit parameter as
        # known (supplied slopes; for the solver's L_min the implicit
        # d/d(epsilon) when memoised, NaN otherwise).
        "boundary_length_source": b_source,
        "boundary_d_length_pct_d_p": dict(b_slopes),
    }
    gates = {
        "def_mesh_complete": bool(audit.get("mesh_complete", False)),
        "def_bde_zero_crossings": bool(audit.get("measured_crossing_passes", False)),
        "def_wall_monotone_x": bool(audit.get("wall_monotone_x", False)),
        "def_control_surface_complete": bool(cs is not None and cs.complete),
        "def_compatibility_passes": bool(audit.get("measured_compatibility_passes", False)),
        "def_wall_tangency_passes": bool(audit.get("measured_wall_tangency_passes", False)),
    }
    warm_out = RaoWarmState(
        epsilon=float(request.epsilon), gamma=float(request.gamma),
        length_pct=float(request.length_pct),
        theta_B_deg=math.degrees(base["theta_B"]), d_walk_branch_label=point.label,
        d_theta_B_d_p={}, resolution=request.resolution,
    )
    timings["total"] = time.perf_counter() - t0
    return RaoWallStations(
        request=request, status="ok", family=FAMILY_DEF,
        x_over_rt=base["x"], r_over_rt=base["r"],
        theta_B_rad=base["theta_B"], theta_E_rad=float(sol.theta_E),
        theta_max_rad=base["theta_max"],
        jac_x=np.full((n, nd), np.nan), jac_r=np.full((n, nd), np.nan),
        d_theta_B_d_p=np.full(nd, np.nan),
        derivative_basis="unavailable", derivatives_valid=False,
        derivative_refusal_reasons=(), topology_margin={},
        # The DEF design is outside Rao's valid region by definition (the
        # pre-jump D' has b - c < 0); validity after D' is enforced by the
        # DEF shooting (def_branch closure (f)).
        rao_valid=False,
        b_minus_c_D=float(jump.get("margin_post", float("nan"))),
        reliability=DEF_RELIABILITY, gates=gates,
        # Rao 1999 PDF p5: "The isentropic compression coalesces into an
        # induced shock wave at point D'" -- D' is on the control surface,
        # upstream of the exit plane.
        internal_shock={"present": True,
                        "x_over_xe": float(topo.D.x) / x_e,
                        "r_over_re": float(topo.D.r) / r_e,
                        "inside_nozzle": True,
                        "basis": "def_induced_shock_at_D_prime"},
        cf_vac_cde=(float(cs.cf_cde) if cs is not None and math.isfinite(cs.cf_cde) else None),
        warm_state=warm_out,
        model_identity=model_identity(request, "unavailable"),
        timings_s=timings, n_host_solves=n_solves,
        end_mismatch_over_rt=tuple(float(v) for v in base["end_mismatch"]),
        fd_stencils={}, detail="",
        topology_signature=tuple(int(v) for v in point.signature),
        admissible=bool(point.admissible),
        admissibility_failures=tuple(point.failures),
        def_jump=def_jump, cf_vac_boundary=cf_boundary,
        d_cf_vac_cde_d_p=np.full(nd, np.nan), d_cf_vac_boundary_d_p=np.full(nd, np.nan),
    )


def merge_wall_station_derivatives(base: RaoWallStations,
                                   deriv: RaoWallStationDerivatives) -> RaoWallStations:
    """``base`` with the derivative block of ``deriv`` (columns in
    ``deriv.names`` order); also refreshes ``warm_state.d_theta_B_d_p`` (the
    IFT-style predictor of the next warm start).  The request's
    ``derivatives`` become ``deriv.names``."""
    from dataclasses import replace

    names = tuple(deriv.names)
    request = base.request if tuple(base.request.derivatives) == names else replace(
        base.request, derivatives=names)
    basis = deriv.derivative_basis if names else "unavailable"
    warm = base.warm_state
    if warm is not None:
        warm = replace(warm, d_theta_B_d_p={
            name: float(deriv.d_theta_B_d_p[i]) for i, name in enumerate(names)
            if math.isfinite(float(deriv.d_theta_B_d_p[i]))})
    timings = dict(base.timings_s)
    timings["derivatives"] = float(deriv.timings_s.get("total", float("nan")))
    timings["total"] = float(base.timings_s.get("total", 0.0)) + timings["derivatives"]
    nd = len(names)
    d_cf = (np.full(nd, np.nan) if deriv.d_cf_vac_cde_d_p is None
            else np.asarray(deriv.d_cf_vac_cde_d_p, dtype=float))
    if base.family == FAMILY_DEF:
        d_cfb = (np.full(nd, np.nan) if deriv.d_cf_vac_boundary_d_p is None
                 else np.asarray(deriv.d_cf_vac_boundary_d_p, dtype=float))
    else:
        d_cfb = None
    return replace(
        base, request=request,
        jac_x=deriv.jac_x, jac_r=deriv.jac_r, d_theta_B_d_p=deriv.d_theta_B_d_p,
        derivative_basis=basis, derivatives_valid=bool(deriv.derivatives_valid),
        derivative_refusal_reasons=(tuple(deriv.refusal_reasons)
                                    + tuple(deriv.cf_refusal_reasons)),
        topology_margin=dict(deriv.topology_margin), warm_state=warm,
        model_identity=model_identity(request, basis),
        timings_s=timings, n_host_solves=int(base.n_host_solves) + int(deriv.n_host_solves),
        fd_stencils=dict(deriv.stencils),
        detail="; ".join(([base.detail] if base.detail else [])
                         + list(deriv.topology_notes)),
        d_cf_vac_cde_d_p=d_cf, d_cf_vac_boundary_d_p=d_cfb,
    )


# ----------------------------------------------------------------------
#  Public API
# ----------------------------------------------------------------------


def solve_rao_wall_stations(request: RaoWallRequest, *,
                            warm: RaoWarmState | None = None,
                            boundary_length_pct: float | None = None,
                            boundary_length_slopes: dict | None = None) -> RaoWallStations:
    """Solve one normalised Rao wall and its station derivatives.

    Host NumPy (JAX may run inside the solver); never call under a JAX
    trace.  Returns a typed status instead of raising for design
    infeasibility or solver non-convergence.  Deterministic for an
    identical (request, warm) pair.  With ``request.derivatives`` non-empty
    the answer is exactly the base solve merged with
    :func:`wall_station_derivatives` (one code path).

    Round 3 (S12 d), DEF requests only (ignored for the valid family):
    ``boundary_length_pct`` supplies L_min for the boundary reference
    (``def_boundary_reference(request, l_min_pct=...)``; skips
    :func:`rao_minimum_length`), and ``boundary_length_slopes`` its
    derivatives {parameter: dL_min/dp} for ``d_cf_vac_boundary_d_p``
    (without them that derivative is refused for the parameters missing).
    """
    t0 = time.perf_counter()
    if not isinstance(request, RaoWallRequest):
        raise ValueError("request must be a RaoWallRequest")
    if warm is not None and not isinstance(warm, RaoWarmState):
        raise ValueError("warm must be a RaoWarmState or None")
    if boundary_length_slopes is not None and not isinstance(boundary_length_slopes, dict):
        raise ValueError("boundary_length_slopes must be a dict or None")
    if request.family == "def" and not DEF_FAMILY_AVAILABLE:
        return _empty_answer(
            request, "def_refused",
            "the Rao 1999 DEF family is not published (DEF_FAMILY_AVAILABLE is "
            "False pending owner confirmation of the DEF closure choices and the "
            "provider's mapping of the DEF outputs; the wall itself is "
            "implemented, DEF_WALL_IMPLEMENTED); it is never substituted",
            t0=t0, n_solves=0)
    refusal = _domain_refusal(request)
    if refusal:
        return _empty_answer(request, "outside_domain", refusal, t0=t0, n_solves=0)

    warm_deg = warm_label = None
    if warm is not None and warm.resolution == request.resolution:
        warm_deg = warm.predict_theta_b_deg(request)
        warm_label = warm.d_walk_branch_label
        if not 0.0 < warm_deg < 90.0:
            warm_deg = warm_label = None
    timings: dict[str, float] = {}
    t_base = time.perf_counter()
    point = _solve_point(request, warm_theta_b_deg=warm_deg, warm_label=warm_label)
    timings["base"] = time.perf_counter() - t_base
    if point.status != "ok":
        return _empty_answer(request, point.status, point.detail, t0=t0, n_solves=1)
    if request.family == "def":
        base = _def_base_answer(request, point, t0=t0, timings=timings, n_solves=1,
                                boundary_length_pct=boundary_length_pct,
                                boundary_length_slopes=boundary_length_slopes)
    else:
        base = _base_answer(request, point, t0=t0, timings=timings, n_solves=1)
    if not request.derivatives:
        return base
    deriv = wall_station_derivatives(base, request.derivatives)
    return merge_wall_station_derivatives(base, deriv)


def wall_station_derivatives(base: RaoWallStations,
                             names: tuple[str, ...]) -> RaoWallStationDerivatives:
    """fd_resolve derivatives of an ok answer's stations, without re-solving it.

    For each parameter p in ``names`` (step ``FD_STEPS``): warm re-solves at
    ``p +- h`` from the base theta_B and D-walk branch label.  A side is
    *clean* when it solves (``ok``), keeps ``base.topology_signature`` and --
    if the base is admissible -- is admissible.  A side that fails (non-ok,
    or not admissible against an admissible base) is retried cold once
    (``cold_retries``).  A side outside the provider domain is not solved
    and is dirty.  Both sides clean: central difference.  One side clean:
    the second-order one-sided stencil ``(-3 f0 + 4 f1 - f2) / (2 s h)`` on
    that side (one more solve at ``p +- 2h``, which must be clean too).
    Otherwise the column is refused (NaN, stencil ``"unavailable"``).
    Host-only; never call under a JAX trace.
    """
    t0 = time.perf_counter()
    if not isinstance(base, RaoWallStations):
        raise ValueError("base must be a RaoWallStations")
    names = tuple(names)
    bad = [d for d in names if d not in DERIVATIVE_PARAMETERS]
    if bad or len(set(names)) != len(names):
        raise ValueError(f"names must be distinct members of {DERIVATIVE_PARAMETERS}")
    n = int(np.asarray(base.x_over_rt).size)
    nd = len(names)
    jac_x = np.full((n, nd), np.nan)
    jac_r = np.full((n, nd), np.nan)
    dtheta = np.full(nd, np.nan)
    d_cf = np.full(nd, np.nan)
    is_def = base.family == FAMILY_DEF
    d_cfb = np.full(nd, np.nan) if is_def else None
    stencils = {name: "unavailable" for name in names}
    if base.status != "ok" or base.warm_state is None or not base.topology_signature:
        return RaoWallStationDerivatives(
            names=names, jac_x=jac_x, jac_r=jac_r, d_theta_B_d_p=dtheta,
            stencils=stencils,
            refusal_reasons=tuple(f"{name}:status:{base.status}" for name in names),
            topology_notes=(), cold_retries=0, n_host_solves=0,
            timings_s={"total": time.perf_counter() - t0},
            topology_margin={name: (float("nan"), float("nan")) for name in names},
            derivative_basis="unavailable" if not nd else "fd_resolve",
            d_cf_vac_cde_d_p=d_cf, d_cf_vac_boundary_d_p=d_cfb)

    request = base.request
    signature = tuple(base.topology_signature)
    theta_b_deg = float(base.warm_state.theta_B_deg)
    label = base.warm_state.d_walk_branch_label
    f0 = {"x": np.asarray(base.x_over_rt), "r": np.asarray(base.r_over_rt),
          "theta_B": float(base.theta_B_rad)}
    counters = {"solves": 0, "cold": 0}
    refusals: list[str] = []
    cf_refusals: list[str] = []
    notes: list[str] = []
    margins: dict[str, tuple[float, float]] = {}
    # Usable base Cf (complete C-D-E surface only; see _usable_cf).
    gates = base.gates or {}
    cf0 = (float(base.cf_vac_cde)
           if base.cf_vac_cde is not None and math.isfinite(float(base.cf_vac_cde))
           and (gates.get("cde_reconstruction_complete")
                or gates.get("def_control_surface_complete")) else None)

    # S12 (b): the sides of a base solved with the retried seed closure use
    # that closure directly (one integrator per stencil); for other bases
    # a side that needed the retry is dirty (seed_closure_change).
    base_closure = (VALID_SEED_RETRY_CLOSURE if gates.get("valid_seed_def_closure_retry")
                    else "valid")
    side_kw = ({} if base_closure == "valid" else {"seed_de_closure": base_closure})

    def side(name: str, value: float) -> _Point:
        req_k = _replace_param(request, name, value)
        why = _domain_refusal(req_k)
        if why:
            return _Point(status="outside_domain", detail=why)
        p = _solve_point(req_k, warm_theta_b_deg=theta_b_deg, warm_label=label, **side_kw)
        counters["solves"] += 1
        if p.status != "ok" or (base.admissible and not p.admissible):
            counters["cold"] += 1
            p_cold = _solve_point(req_k, **side_kw)
            counters["solves"] += 1
            if p_cold.status == "ok" and (p_cold.admissible or not base.admissible):
                p = p_cold
            elif p.status == "ok" and p_cold.status != "ok":
                pass  # keep the warm (ok, not admissible) point for the verdict
            else:
                p = p_cold
        return p

    def dirty_reason(p: _Point) -> str:
        if p.status != "ok":
            return f"fd_solve_{p.status}"
        if p.signature != signature:
            return "topology_change"
        if not is_def and p.seed_de_closure != base_closure:
            return "seed_closure_change"
        if base.admissible and not p.admissible:
            return "fd_side_not_admissible"
        return ""

    for col, name in enumerate(names):
        value = request.parameter(name)
        h = _step(name, value)
        pts = {sg: side(name, value + sg * h) for sg in (+1.0, -1.0)}
        why = {sg: dirty_reason(pts[sg]) for sg in (+1.0, -1.0)}
        if not why[+1.0] and not why[-1.0]:
            stencils[name] = "central"
            for key, jac in (("x", jac_x), ("r", jac_r)):
                jac[:, col] = (pts[1.0].stations[key] - pts[-1.0].stations[key]) / (2.0 * h)
            dtheta[col] = (pts[1.0].stations["theta_B"]
                           - pts[-1.0].stations["theta_B"]) / (2.0 * h)
            margins[name] = (h, h)  # verified topology-constant half-width
            if pts[1.0].cf is not None and pts[-1.0].cf is not None:
                d_cf[col] = (pts[1.0].cf - pts[-1.0].cf) / (2.0 * h)
            else:
                cf_refusals.append(f"cf_vac_cde:{name}:surface_incomplete")
            continue
        for sg in (+1.0, -1.0):
            if why[sg]:
                p = pts[sg]
                extra = (f" {signature} -> {p.signature}" if why[sg] == "topology_change"
                         else (f" ({p.failures})" if why[sg] == "fd_side_not_admissible"
                               else (f": {p.detail[:160]}" if p.detail else "")))
                notes.append(f"{name} {'+' if sg > 0 else '-'}h: {why[sg]}{extra}")
        if why[+1.0] and why[-1.0]:
            refusals.append(f"{name}:{why[+1.0]}" if why[+1.0] == why[-1.0]
                            else f"{name}:{why[+1.0]}|{why[-1.0]}")
            margins[name] = (float("nan"), float("nan"))
            continue
        # One side crosses a C0 kink or fails: differentiate the base branch
        # with the second-order one-sided stencil on the clean side.
        sg = +1.0 if not why[+1.0] else -1.0
        p2 = side(name, value + 2.0 * sg * h)
        why2 = dirty_reason(p2)
        if why2:
            refusals.append(f"{name}:{why2}")
            notes.append(f"{name} {'+' if sg > 0 else '-'}2h: {why2}"
                         + (f" {signature} -> {p2.signature}" if why2 == "topology_change"
                            else ""))
            margins[name] = (float("nan"), float("nan"))
            continue
        stencils[name] = "one_sided_plus" if sg > 0 else "one_sided_minus"
        f1, f2 = pts[sg].stations, p2.stations
        for key, jac in (("x", jac_x), ("r", jac_r)):
            jac[:, col] = (-3.0 * f0[key] + 4.0 * f1[key] - f2[key]) / (2.0 * sg * h)
        dtheta[col] = (-3.0 * f0["theta_B"] + 4.0 * f1["theta_B"]
                       - f2["theta_B"]) / (2.0 * sg * h)
        margins[name] = (0.0, 2.0 * h) if sg > 0 else (2.0 * h, 0.0)
        if cf0 is not None and pts[sg].cf is not None and p2.cf is not None:
            d_cf[col] = (-3.0 * cf0 + 4.0 * pts[sg].cf - p2.cf) / (2.0 * sg * h)
        else:
            cf_refusals.append(f"cf_vac_cde:{name}:surface_incomplete")
    t_cfb = time.perf_counter()
    if is_def:
        _def_boundary_derivatives(base, names, d_cfb, cf_refusals)
    timings = {"total": time.perf_counter() - t0}
    if is_def:
        timings["boundary_derivatives"] = time.perf_counter() - t_cfb
    return RaoWallStationDerivatives(
        names=names, jac_x=jac_x, jac_r=jac_r, d_theta_B_d_p=dtheta,
        stencils=stencils, refusal_reasons=tuple(refusals),
        topology_notes=tuple(notes), cold_retries=counters["cold"],
        n_host_solves=counters["solves"],
        timings_s=timings,
        topology_margin=margins,
        derivative_basis="fd_resolve" if nd else "unavailable",
        d_cf_vac_cde_d_p=d_cf, d_cf_vac_boundary_d_p=d_cfb,
        cf_refusal_reasons=tuple(cf_refusals))


def _def_boundary_derivatives(base: RaoWallStations, names: tuple[str, ...],
                              out: np.ndarray, refusals: list[str]) -> None:
    """Fill ``out`` with d(cf_vac_boundary)/dp along the boundary L = L_min(p).

    Central difference (steps ``FD_STEPS``) of :func:`def_boundary_reference`
    at ``p +- h``:

    * with a slope dL_min/dp in ``def_jump["boundary_d_length_pct_d_p"]``
      (supplied by the caller, or for the solver's own L_min the memoised
      implicit d/d(epsilon)), each side is built at ``L_min + slope (+-h)``;
      the linear predictor's O(h^2) length error cancels to O(h^2) in the
      central difference;
    * the solver's own L_min without a slope (gamma: rao_minimum_length has
      no implicit gamma derivative): each side re-solves L_min(p +- h)
      (memoised), the total derivative with no predictor error;
    * a supplied L_min without a supplied slope refuses the column
      (``cf_vac_boundary:<p>:no_l_min_slope``).

    A side outside the provider domain or without a boundary Cf gives the
    second-order one-sided stencil on the other side; otherwise NaN with a
    ``cf_vac_boundary:`` reason.  d/d(length_pct) = 0 (the boundary nozzle
    does not depend on the request's length).
    """
    request = base.request
    jump = base.def_jump or {}
    length = float(jump.get("boundary_length_pct", float("nan")))
    slopes = dict(jump.get("boundary_d_length_pct_d_p") or {})
    supplied = jump.get("boundary_length_source") == "supplied"
    cfb0 = base.cf_vac_boundary
    for col, name in enumerate(names):
        if name == "length_pct":
            out[col] = 0.0
            continue
        if cfb0 is None or not math.isfinite(float(cfb0)) or not math.isfinite(length):
            refusals.append(f"cf_vac_boundary:{name}:no_boundary_reference")
            continue
        slope = float(slopes.get(name, float("nan")))
        if supplied and not math.isfinite(slope):
            refusals.append(f"cf_vac_boundary:{name}:no_l_min_slope")
            continue
        value = request.parameter(name)
        h = _step(name, value)

        predictor = math.isfinite(slope)

        def cf_at(k: float, name=name, value=value, h=h, slope=slope, predictor=predictor):
            req_k = _replace_param(request, name, value + k * h)
            if _domain_refusal(req_k):
                return None
            if predictor:
                cf, _, _ = def_boundary_reference(req_k, l_min_pct=length + slope * k * h)
            else:
                cf, _, _ = def_boundary_reference(req_k)
            return None if cf is None or not math.isfinite(float(cf)) else float(cf)

        cp, cm = cf_at(+1.0), cf_at(-1.0)
        if cp is not None and cm is not None:
            out[col] = (cp - cm) / (2.0 * h)
            continue
        sg = +1.0 if cp is not None else (-1.0 if cm is not None else 0.0)
        c2 = cf_at(2.0 * sg) if sg else None
        if sg and c2 is not None:
            c1 = cp if sg > 0 else cm
            out[col] = (-3.0 * float(cfb0) + 4.0 * c1 - c2) / (2.0 * sg * h)
        else:
            refusals.append(f"cf_vac_boundary:{name}:fd_side_unavailable")


# ----------------------------------------------------------------------
#  Minimum length (W4)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RaoMinimumLength:
    """Valid-region minimum length of the fixed-end model at (eps, gamma)."""

    status: str              # "ok" | "not_boundary_limited" | "seed_failed" | "not_converged"
    epsilon: float
    gamma: float
    length_pct: float
    d_length_pct_d_epsilon: float
    d_length_pct_d_gamma: float
    derivative_basis: str    # epsilon: "ift_custom_root"; gamma: see gamma_basis
    gamma_derivative_basis: str
    boundary_limited: bool
    converged: bool
    theta_B_rad: float
    model_identity: str
    detail: str = ""
    timings_s: dict = field(default_factory=dict)
    # The valid theta_B [deg] that seeded the boundary root, and the
    # boundary root's linear epsilon margins to its topology edges
    # (rao_ift.MinimumLengthSolution.topology_margin_epsilon): the implicit
    # d/d(epsilon) describes one branch; a step beyond the margin crosses a
    # C0 kink.
    seed_theta_B_deg: float = float("nan")
    topology_margin_epsilon: dict | None = None


def minimum_length_model_identity(resolution: str, ru: float, rd: float) -> str:
    """Identity used by the host and disk cache, including the seed policy."""
    payload = {"version": MODEL_VERSION, "kind": "rao_minimum_length",
               "resolution": resolution, "profile": RESOLUTION_PROFILES[resolution],
               "ru_over_rt": ru, "rd_over_rt": rd,
               "seed_scan_deg": _LMIN_SCAN_DEG, "seed_bisections": _LMIN_BISECTIONS,
               "gamma_step": LMIN_GAMMA_STEP,
               # Round 3 / S13 fallbacks (they change only nodes that failed
               # before; ok nodes keep their values).
               "seed_min_bisections": _LMIN_SEED_MIN_BISECTIONS,
               "gamma_side_fallback": "host_rescan+second_order_one_sided"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return f"{MODEL_VERSION}:rao_minimum_length:{resolution}:{digest}"


# The BVP seed's own shooting settings (RaoSolverConfig defaults).
_SEED_DEFAULTS = rv.RaoSolverConfig(Rt=RT_CANONICAL, epsilon=10.0)


def _branch_probe(theta_deg: float, eps: float, gamma: float, profile: dict,
                  Rt: float, Ru: float, Rd: float) -> str:
    """Status of the fixed-end topology at one theta_B (no length target).

    ``valid`` | ``too_low`` | ``too_high`` | ``invalid_physical`` (Rao's
    invalid region: b - c <= 0 at D or along DE, rao1999.pdf PDF p4) |
    ``invalid_numerical`` | ``kernel_domain``.
    """
    try:
        kernel = nasa.build_kernel(
            Rt, Rd, math.radians(theta_deg), gamma, int(profile["n_kernel"]),
            starting_line_method=profile["starting_line_method"], Ru=Ru,
            dtheta_limit=math.radians(profile["kernel_dtheta_limit_deg"]),
            mdot_tol=_SEED_DEFAULTS.kernel_massflow_rel_tol,
            max_rrcs=_SEED_DEFAULTS.kernel_max_rrcs)
        nasa._require_complete_kernel(kernel, _SEED_DEFAULTS.kernel_max_rrcs,
                                      "rao_minimum_length")
    except nasa.IncompleteKernelError:
        return "kernel_domain"
    try:
        nasa.calc_lrc_de(
            kernel, x_E=1.0, r_E=math.sqrt(eps) * Rt, gamma=gamma, Rt=Rt,
            epsilon=eps, pa_over_p0=0.0,
            n_points=rv.FIXED_END_SHOOTING_POLISH_DE_POINTS, end_condition="fixed_end")
    except nasa.ThetaBTooLow:
        return "too_low"
    except nasa.ThetaBTooHigh:
        return "too_high"
    except nasa.FixedEndInvalidRegion as exc:
        return "invalid_physical" if exc.physical else "invalid_numerical"
    except (nasa.FixedEndInnerNotConverged, nasa.RaoKernelError, RuntimeError,
            ArithmeticError):
        return "invalid_numerical"
    return "valid"


def _boundary_seed_theta_deg(eps: float, gamma: float, profile: dict, Rt: float,
                             Ru: float, Rd: float) -> tuple[float | None, str]:
    """Last valid theta_B below the end of the valid fixed-end branch.

    Scans theta_B upward on ``_LMIN_SCAN_DEG`` and bisects the first
    valid -> ``invalid_physical`` transition ``_LMIN_BISECTIONS`` times; the
    returned angle is valid and within ``_LMIN_SCAN_DEG[2] / 2**n`` of the
    boundary.  The fixed-end D placement does not use the target length,
    so no probe length is needed.  (A first version probed
    ``nasa.set_theta_b`` at a short target length; at 20 % that scan found
    no valid probe at all -- D downstream of the target exit -- and gave no
    boundary verdict.)
    """
    lo, hi, step = _LMIN_SCAN_DEG
    seen_valid = None
    th = lo
    while th <= hi + 1e-12:
        status = _branch_probe(th, eps, gamma, profile, Rt, Ru, Rd)
        if status == "valid":
            seen_valid = th
        elif seen_valid is not None:
            if status != "invalid_physical":
                return None, (f"not_boundary_limited: the valid branch ends at "
                              f"{th:g} deg with status {status}")
            a, b = seen_valid, th
            for k in range(_LMIN_BISECTIONS):
                mid = 0.5 * (a + b)
                st_mid = _branch_probe(mid, eps, gamma, profile, Rt, Ru, Rd)
                if st_mid == "valid":
                    a = mid
                elif st_mid == "invalid_physical":
                    b = mid
                elif k >= _LMIN_SEED_MIN_BISECTIONS:
                    # IBR-53 round 3 / S13 (numerical-method choice): a
                    # numerically failed probe (no physical verdict) after at
                    # least _LMIN_SEED_MIN_BISECTIONS halvings ends the
                    # bisection; the seed is the last VALID probe ``a``,
                    # within (b - a) of the boundary.  The seed only starts
                    # the boundary root, whose own converged and
                    # boundary_limited flags are the verdict.  (eps 3,
                    # gamma 1.25 prod24: invalid_numerical at 34.59375 deg
                    # between valid 34.5625 and invalid_physical 34.625.)
                    return float(a), (f"seed_note: bisection stopped at a {st_mid} "
                                      f"probe {mid:g} deg after {k} halvings; seed is "
                                      f"the last valid probe, bracket "
                                      f"[{a:g}, {b:g}] deg")
                else:
                    return None, (f"seed_failed: {st_mid} probe at {mid:g} deg "
                                  f"inside the boundary bracket")
            return float(a), ""
        elif status in ("kernel_domain", "too_high"):
            break
        th += step
    if seen_valid is None:
        return None, "seed_failed: no valid fixed-end theta_B on the scan"
    return None, ("not_boundary_limited: the valid branch reaches the scan end "
                  f"({seen_valid:g} deg) without an invalid-region probe")


def _boundary_root(eps: float, gamma: float, theta_seed_deg: float, profile: dict,
                   Rt: float, Ru: float, Rd: float):
    from lrekit.numerics.jax import rao_ift

    dtheta_limit = math.radians(profile["kernel_dtheta_limit_deg"])
    kernel = nasa.build_kernel(
        Rt, Rd, math.radians(theta_seed_deg), gamma, int(profile["n_kernel"]),
        starting_line_method=profile["starting_line_method"], Ru=Ru,
        dtheta_limit=dtheta_limit, mdot_tol=_SEED_DEFAULTS.kernel_massflow_rel_tol,
        max_rrcs=_SEED_DEFAULTS.kernel_max_rrcs)
    topo = nasa.calc_lrc_de(
        kernel, x_E=1.0, r_E=math.sqrt(eps) * Rt, gamma=gamma, Rt=Rt,
        epsilon=eps, pa_over_p0=0.0,
        n_points=rv.FIXED_END_SHOOTING_POLISH_DE_POINTS, end_condition="fixed_end")
    return rao_ift.solve_minimum_length(
        kernel, topo, epsilon=eps, Rt=Rt, Rd=Rd, gamma=gamma,
        dtheta_limit=dtheta_limit)


def rao_minimum_length(epsilon: float, gamma: float, *, ru_over_rt: float = 1.5,
                       rd_over_rt: float = 0.382,
                       resolution: str = "prod24",
                       gamma_derivative: bool = True) -> RaoMinimumLength:
    """Rao's valid-region minimum length L_min(eps; gamma) [% of the 15-deg cone].

    Seeds the differentiable boundary root (``rao_ift.solve_minimum_length``)
    from the host fixed-end scan; returns the implicit d/d(epsilon) and a
    labelled central difference in gamma (``"fd_resolve"``, two boundary
    roots at gamma +- ``LMIN_GAMMA_STEP``), or NaN with basis
    ``"unavailable"`` when that fails.  Never raises for a design or
    numerical failure; ``status`` says what happened.
    """
    t0 = time.perf_counter()
    if resolution not in RESOLUTION_PROFILES:
        raise ValueError(f"resolution must be one of {sorted(RESOLUTION_PROFILES)}")
    eps, gam = float(epsilon), float(gamma)
    if not (math.isfinite(eps) and eps > 1.0 and math.isfinite(gam) and gam > 1.0):
        raise ValueError("epsilon and gamma must be finite and > 1")
    profile = RESOLUTION_PROFILES[resolution]
    Rt = RT_CANONICAL
    Ru, Rd = float(ru_over_rt) * Rt, float(rd_over_rt) * Rt
    identity = minimum_length_model_identity(resolution, float(ru_over_rt), float(rd_over_rt))
    nan = float("nan")

    def answer(status, sol=None, detail="", d_gamma=nan, gamma_basis="unavailable"):
        return RaoMinimumLength(
            status=status, epsilon=eps, gamma=gam,
            length_pct=(float(sol.length_pct) if sol is not None else nan),
            d_length_pct_d_epsilon=(float(sol.d_outputs_d_epsilon["length_pct"])
                                    if sol is not None and sol.derivatives_valid else nan),
            d_length_pct_d_gamma=float(d_gamma),
            derivative_basis=("ift_custom_root" if sol is not None and sol.derivatives_valid
                              else "unavailable"),
            gamma_derivative_basis=gamma_basis,
            boundary_limited=bool(sol is not None and sol.boundary_limited),
            converged=bool(sol is not None and sol.converged),
            theta_B_rad=(float(sol.z[0]) if sol is not None else nan),
            model_identity=identity, detail=detail,
            timings_s={"total": time.perf_counter() - t0},
            seed_theta_B_deg=(nan if seed is None else float(seed)),
            topology_margin_epsilon=(None if sol is None else
                                     dict(sol.topology_margin_epsilon or {})),
        )

    seed = None
    seed, why = _boundary_seed_theta_deg(eps, gam, profile, Rt, Ru, Rd)
    if seed is None:
        status = "not_boundary_limited" if why.startswith("not_boundary") else "seed_failed"
        return answer(status, detail=why)
    try:
        sol = _boundary_root(eps, gam, seed, profile, Rt, Ru, Rd)
    except (nasa.RaoKernelError, RuntimeError, ValueError, ArithmeticError) as exc:
        return answer("seed_failed", detail=f"{type(exc).__name__}: {str(exc)[:300]}")
    if not sol.converged:
        return answer("not_converged", sol, detail="boundary root not converged")
    if not sol.boundary_limited:
        return answer("not_boundary_limited", sol,
                      detail="interior fold: length_pct is only a sufficient bound")
    d_gamma, gamma_basis = nan, "unavailable"
    notes = [why] if why else []
    if gamma_derivative:
        seed2 = math.degrees(float(sol.z[0])) - _LMIN_RESEED_MARGIN_DEG
        side_cache: dict[float, float | None] = {}

        def side(k: float) -> float | None:
            """Boundary L_min at gamma + k * step: warm seed, then (S13) a
            re-seed from the side's own host scan; None if both fail."""
            if k in side_cache:
                return side_cache[k]
            g_k = gam + k * LMIN_GAMMA_STEP
            out = None
            seeds = [("warm", seed2)]
            for label, th in seeds:
                try:
                    s_k = _boundary_root(eps, g_k, th, profile, Rt, Ru, Rd)
                except (nasa.RaoKernelError, RuntimeError, ValueError, ArithmeticError):
                    s_k = None
                if s_k is not None and s_k.converged and s_k.boundary_limited:
                    out = float(s_k.length_pct)
                    if label != "warm":
                        notes.append(f"gamma side {k:+g}: warm seed failed, "
                                     f"re-seeded from its host scan at {th:g} deg")
                    break
                if label == "warm":
                    th_scan, _why = _boundary_seed_theta_deg(eps, g_k, profile, Rt, Ru, Rd)
                    if th_scan is not None:
                        seeds.append(("scan", th_scan))
            side_cache[k] = out
            return out

        lp, lm_ = side(+1.0), side(-1.0)
        if lp is not None and lm_ is not None:
            d_gamma = (lp - lm_) / (2.0 * LMIN_GAMMA_STEP)
            gamma_basis = "fd_resolve"
        else:
            sg = +1.0 if lp is not None else (-1.0 if lm_ is not None else 0.0)
            l2 = side(2.0 * sg) if sg else None
            if sg and l2 is not None:
                l1 = lp if sg > 0 else lm_
                d_gamma = ((-3.0 * float(sol.length_pct) + 4.0 * l1 - l2)
                           / (2.0 * sg * LMIN_GAMMA_STEP))
                gamma_basis = ("fd_resolve_one_sided_plus" if sg > 0
                               else "fd_resolve_one_sided_minus")
                notes.append(f"gamma side {-sg:+g} failed after re-seeding; "
                             f"second-order one-sided difference")
            else:
                notes.append("gamma derivative unavailable: boundary roots failed on "
                             "both sides (or one side and its 2-step neighbour)")
    return answer("ok", sol, d_gamma=d_gamma, gamma_basis=gamma_basis,
                  detail="; ".join(notes))


def minimum_length_curve(gamma: float, eps_grid, **kw) -> list[RaoMinimumLength]:
    """:func:`rao_minimum_length` at every area ratio of ``eps_grid``."""
    return [rao_minimum_length(float(e), gamma, **kw) for e in eps_grid]
