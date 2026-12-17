"""
lrekit.numerics.jax.rao_ift -- implicit derivatives of the fixed-end Rao
shooting (IBR-53 F7).

What is differentiated
----------------------
The fixed-end NASA/Rao topology (Rice 2003, 20030067852.pdf PDF p10: D and
theta_B are iterated "until they do match.  There exists only one
combination of thetaB and D that satisfies all of the equations and
constraints") is the root of two residuals in two unknowns
``z = (theta_B, t_D)``::

    R_mass(z; p)   = (mass_DE(D -> r = Re) - mass_BD(B -> D)) / mass_BD
    R_length(z; p) = (x_E - L) / L

with design parameters ``p = (epsilon, length_pct)``:

* BD is the last right-running characteristic of the throat-arc kernel,
  marched in-graph by :func:`lrekit.numerics.jax.moc_kernel.march_kernel`
  (bit parity with the NumPy ``build_kernel`` BD; the transonic start line
  is frozen from the host kernel, which is exact for d/d(theta_B) because
  the start line does not depend on theta_B).
* D lies on BD segment ``[seg - 1, seg]`` (wall-first) at linear ratio
  ``t_D`` -- the same interpolation as ``nasa.calc_mdot_bd_grid``.
* DE is the left-running control surface integrated from D with NASA
  ``Deriv`` (``nasa.nasa_deriv``) by classical RK4 in r on a STATIC number
  of steps uniform in r from r_D to Re = sqrt(epsilon) Rt.  Ending the
  integration at Re and asking for mass balance is equivalent to the host's
  "integrate until mass closes, then require r_E = Re".
* L = (length_pct / 100) (Re - Rt) / tan(15 deg) -- the same definition as
  ``variational._target_length`` (percent of the 15-deg conical length).

Implicit derivatives
--------------------
``dz/dp = -(dR/dz)^-1 dR/dp`` at the converged root, through
:func:`jax.lax.custom_root` (Newton on the converged residual system; the
iterations are NOT unrolled into the derivative).

Topology (explicit, never silenced)
-----------------------------------
The residual is smooth only while (a) the kernel keeps the same active row
sequence -- the pre-clamp wall grid is theta_B-independent and only the
final clamped row moves (``moc_kernel`` module docstring) -- and (b) D stays
inside the same BD segment.  :func:`theta_b_row_window` computes the exact
theta_B interval of (a) from the march (previous wall angle, the raw C+
landing, and the half-step special limit); :func:`solve_shooting` reports
both windows and whether the root lies inside them.  Outside a window the
derivative is one-sided and the caller must re-centre (re-seed the kernel),
exactly as for ``kernel_bd`` re-seeding.

Round 3 (IBR-53 R2-P5)
----------------------
* Parity: the residual depends only on BD nodes ``0..seg`` (D lies on
  segment ``[seg-1, seg]``; the BD mass is the wall-side sum of the annular
  increments up to D).  The in-graph/host parity gate therefore covers those
  nodes only; the near-axis treatment of the final clamped row (where the
  in-graph march and the host differ by ~1e-3 in M at gamma 1.24) cannot
  change the residual or its derivatives.  The full-row difference is still
  reported (``bd_parity_full_row``).
* Fold: at the minimum-length fold ``dR/dz`` is singular and
  ``d theta_B/dp ~ 1/s`` with the reduced slope
  ``s = dR_L/dtheta_B - dR_L/dt_D (dR_m/dtheta_B)/(dR_m/dt_D)`` (the slope of
  the length residual along the mass-matched manifold).  ``solve_shooting``
  reports ``s``, its derivative along the manifold and the implied distance
  to the fold ``|s / s'|``; ``derivatives_valid`` requires that distance to
  exceed ``FOLD_MIN_DISTANCE_RAD``.
* Compile reuse: the jitted functions are module level, keyed on the static
  ``(n_rows, n_de, dtheta_limit)`` and the start-line length only;
  ``n_rows`` is the allocation for ``ROW_ALLOCATION_THETA_B_MAX_DEG`` (R3-P5;
  frozen rows are exact no-ops in ``march_kernel``), and ``seg``, ``Rt``,
  ``Rd``, ``gamma`` and the start line are traced arguments.

Round 4 (IBR-53 R3-P3)
----------------------
* Valid-region boundary: the minimum fixed-end length is boundary-limited
  (Rao 1999, rao1999.pdf PDF p4-p5), not a quadratic fold.
  ``solve_shooting`` reports b - c at D, its slope along the mass-matched
  manifold and the linear distance to the boundary;
  ``derivatives_valid`` requires it to exceed ``BOUNDARY_MIN_DISTANCE_RAD``
  and ``topology_margin_p`` includes the boundary.
* :func:`solve_minimum_length` returns the boundary point itself -- the
  root of ``[R_mass, b - c at D, r_E - Re]`` -- with the DE integrated in a
  parameter that is regular at ``b - c = 0`` (see ``integrate_de_sigma``),
  and the implicit derivative of the minimum length in epsilon.  Measured
  (gamma 1.4, n_de 256): eps 14 -> x_E 7.183 Rt (70.20 %), eps 30 ->
  13.303 Rt (79.62 %), both within 0.1 % of the host fine-sweep boundary;
  central-difference agreement of d/d(epsilon) <= 1.2e-5 relative.  It
  is the analytic form of the ``FixedEndLengthInfeasible`` verdict: a
  fixed-end (eps, L) on the boundary-limited branch exists only for
  ``L >= length_pct`` (14/L70 infeasible, 30/L80 feasible).
* Convergence gate (round-4 review): ``lax.custom_root`` does not check
  that Newton converged -- it differentiates wherever the loop stopped
  (``NEWTON_MAX_ITER``).  ``solve_shooting`` therefore refuses the
  derivatives (reason ``not_converged``) unless the residual at the
  returned root is finite with max-abs <= ``ROOT_RESIDUAL_TOL``, the same
  gate ``solve_minimum_length`` applies to ``converged``.

IBR-53 round 2 (S9 (b))
-----------------------
* ``ShootingStatic.bd_interpolation`` (static; default ``"linear"``, every
  existing path bit-identical): ``"c1"`` solves for ``z = (theta_B, f_D)``
  with ``f_D`` the global BD arc fraction and D placed by
  :func:`bd_c1_locate`, the port of ``nasa.calc_mdot_bd_c1`` (cubic
  Hermites in arc length, bracket found in-graph).  D crossing a BD node is
  then smooth, so the segment window is replaced by the ends of BD
  (``topology_margin_p`` binding ``"bd_end"``).  The C1 D state depends on
  nodes ``0..seg+1`` and, through the arc fraction, on x, r of the whole
  valid row; the parity gate of :func:`solve_shooting` covers those.  The
  minimum-length boundary system stays linear (refuses ``"c1"``).  The
  parity gate covers nodes ``0..seg+1`` and the displacement of D along BD
  caused by the total-arc difference, ``f_D * |total_graph - total_host|``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import numpy as np

import lrekit.numerics.jax  # noqa: F401  -- enables x64
import jax
import jax.numpy as jnp
from jax import lax

from lrekit.numerics.jax.moc_kernel import (
    DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
    KernelRow,
    _sweep_row_padded,
    arc_wall_point_raw_nasa,
    march_kernel,
    special_wall_point_nasa,
)
from lrekit.numerics.jax.theta_b_solve import _n_rows_bound, start_line_from_kernel

# Same 15-deg conical reference as variational._target_length.
_TAN15 = math.tan(math.radians(15.0))

# Numerical-method choices (not physical coefficients):
# * DEFAULT_DE_STEPS: RK4 steps uniform in r for DE.  Measured at eps 6/
#   L70, 15/L80 and 45/L90 (gamma 1.4): theta_B of the JAX root moves by at
#   most 3.6e-7 rad between 256 and 512 steps (1.7e-6 rad between 128 and
#   512; builds/ibr53/optb/ift_multi.json), well below the 8e-6..1.7e-5 rad
#   offset of the host root, whose adaptive DE is coarser (48 points).
# * NEWTON_RESIDUAL_TOL / NEWTON_MAX_ITER: quadratic Newton from the host
#   root reaches |R| ~ 1e-15 in 3-4 steps; 1e-13 is two decades above
#   float64 round-off of the O(1) residuals.
DEFAULT_DE_STEPS = 256
NEWTON_RESIDUAL_TOL = 1.0e-13
NEWTON_MAX_ITER = 12
# Row allocation bucket (numerical-method choice): march_kernel freezes once
# the wall reaches theta_B, so extra rows do not change any value; rounding
# the theta_B-dependent bound up to a multiple of 32 rows (8 deg of special
# steps at the 0.5-deg mesh) lets one compiled function serve every design
# within the bucket at <= 32 rows (~25 %) of extra scan work.
N_ROWS_BUCKET = 32
# R3-P5 (2): every design is allocated the row count of the largest theta_B
# the host fixed-end shooting can return (its bracket top,
# ``nasa.FIXED_END_THETA_B_MAX_DEG`` = 44 deg; derived, pinned equal by
# tests/numerics/test_rao_ift.py), so one compile serves every design with
# the same (dtheta_limit, n_de, start-line length).  Round 3 bucketed the
# theta_B-dependent bound by 32 rows; each new bucket recompiled in ~19-20 s
# and added ~1.2 GB to the process (Opus A round 3, builds/ibr53/a3/
# mdo_path_bench.log).  Frozen rows are exact no-ops in ``march_kernel``.
ROW_ALLOCATION_THETA_B_MAX_DEG = 44.0
# S9 (b), IBR-53 round 2: gate [m] on the displacement of the C1 D along BD
# caused by in-graph vs host differences of the far (near-axis) BD nodes,
# ``f_D * |total_graph - total_host|`` (numerical-method choice).  Those
# nodes differ by ~5e-7 m at gamma 1.24 (near-axis treatment of the final
# clamped row, module docstring Round 3), and they enter the C1 D only
# through the total arc length; the gate admits a D displacement up to that
# per-node difference and no more.  Measured 1.18e-7 m at eps 4.524 /
# gamma 1.24 / L80 (5.9e-6 Rt), where the per-node gate's 1e-7 m refused
# it; the root and FD-derivative parity checks of tests/numerics/
# test_rao_ift_c1.py bound its consequences.
C1_ARC_PARITY_TOL_M = 5.0e-7
# Minimum distance [rad] from the root to the minimum-length fold for the
# implicit derivatives to be reported as valid (numerical-method choice):
# one kernel special-row step at the default 0.5-deg mesh (0.25 deg).  Closer
# to the fold, d theta_B/dp ~ 1/s is dominated by the singularity and a
# first-order step of that size already reaches the fold; it is also the
# scale on which the row topology changes, which the row window bounds.
FOLD_MIN_DISTANCE_RAD = math.radians(0.25)
# Minimum distance [rad] in theta_B from the root to Rao's valid-region
# boundary (b - c = 0 at D, linear extrapolation along the mass-matched
# manifold) for the derivatives to be reported as valid (IBR-53 R3-P3 (1)).
# Numerical-method choice, same value as the fold distance: within ~0.1-0.15
# deg of the boundary the r-parametrised DE is singular at D (NASA Deriv
# divides by r sin(theta+mu)(b-c)) and the host x_E carries second
# differences of 5e-3..9e-3 Rt against 2.5e-5..6e-5 elsewhere (Opus A
# round-3 sweeps, builds/ibr53/a3/xesweep_e14.json, xesweep_e30.json);
# 0.25 deg keeps every reported derivative >= 1.7x outside that band.
# Rao 1999 (rao1999.pdf PDF p4): "When this function reaches zero, dR must
# be zero ... Point D is on the boundary of the valid region".
BOUNDARY_MIN_DISTANCE_RAD = math.radians(0.25)
# Max-abs residual of the converged root system for the root (and hence the
# implicit derivatives) to count as converged (numerical-method choice).
# ``lax.custom_root`` does not check convergence: it differentiates wherever
# the Newton loop stopped (NEWTON_MAX_ITER), so ``solve_shooting`` and
# ``solve_minimum_length`` both gate on the residual at the returned root.
# 1e-10 on the dimensionless residuals is three decades above
# NEWTON_RESIDUAL_TOL; measured converged roots sit at <= 5e-14 (IBR-53
# round 4, builds/ibr53/b3/lmin_probe2.json, a3/ift.json).
ROOT_RESIDUAL_TOL = 1.0e-10
# Agreement required between the final-row model and the full march at the
# host root before the former is used (numerical-method choice): the two
# evaluate the same floating-point operations on the same inputs, so any
# difference above round-off means the model does not apply there.
FINAL_ROW_PARITY_TOL = 1.0e-12

# March "done" tolerance used inside march_kernel (wall_theta >= theta_B - 1e-9).
_MARCH_DONE_TOL = 1.0e-9


class ShootingStatic(NamedTuple):
    """Static (non-differentiated) data of one shooting block."""

    start_line: KernelRow
    Rt: float
    Rd: float
    gamma: float
    n_rows: int
    dtheta_limit: float
    seg: int          # upper index of the BD segment holding D (wall-first)
    n_de: int
    # Final-row model (R2-P5 cost): inside the theta_B row window every
    # pre-clamp row is theta_B independent (``march_kernel`` docstring), so
    # the BD is the special row clamped at theta_B swept from the frozen row
    # ``prev_row`` (axis index ``prev_axis_idx``).  None = re-march the whole
    # kernel in every residual evaluation (exact everywhere, ~100x slower).
    prev_row: KernelRow | None = None
    prev_axis_idx: int = -1
    # IBR-53 S9 (b): D-placement rule.  "linear": z = (theta_B, t_D) with D
    # linear on the static segment ``seg`` (nasa.calc_mdot_bd_grid).  "c1":
    # z = (theta_B, f_D) with f_D the global BD arc fraction and D's state
    # and the wall-side mass cubic Hermites in arc length
    # (nasa.calc_mdot_bd_c1); the segment is found in-graph, so ``seg`` is
    # only the bracket at the host root (reporting).
    bd_interpolation: str = "linear"


# ----------------------------------------------------------------------
#  Gas-dynamic pieces (ports of the host NumPy definitions)
# ----------------------------------------------------------------------


def _rho_uv(M, theta, gamma):
    """rho u, rho v in the host MOCNode normalisation (T0 = rho0 = 1)."""
    T = 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M * M)
    rho = T ** (1.0 / (gamma - 1.0))
    V = M * jnp.sqrt(gamma * T)
    return rho * V * jnp.cos(theta), rho * V * jnp.sin(theta)


def bd_cumulative_massflow(bd: KernelRow, gamma) -> jax.Array:
    """Port of ``nasa.calc_massflow_along_rrc`` on a padded wall-first row.

    ``mf[k]`` is the mass flow between the axis and node ``k`` (``mf[0]``
    is the whole row).  Axis-state padding beyond the valid prefix gives
    segments with dr = dx = 0, which contribute exactly zero.
    """
    x, r = bd.x, bd.r
    ru, rv = _rho_uv(jnp.maximum(bd.M, 1.000001), bd.theta, gamma)
    dr = r[:-1] - r[1:]                       # upper (wall side) - lower
    dx = x[1:] - x[:-1]                       # lower - upper, as in the host
    mono = dr > 1e-15
    dr_safe = jnp.where(mono, dr, 1.0)
    dxdr = dx / dr_safe
    ru_sum = ru[:-1] + ru[1:]
    rv_sum = rv[:-1] + rv[1:]
    rho_u_avg = 0.5 * (ru_sum + dxdr * rv_sum)
    da = jnp.pi * (r[:-1] ** 2 - r[1:] ** 2)
    inc_mono = jnp.abs(rho_u_avg) * da
    inc_fold = 0.5 * jnp.pi * (r[:-1] + r[1:]) * jnp.abs(ru_sum * dr + rv_sum * dx)
    inc = jnp.where(mono, inc_mono, inc_fold)
    tail = jnp.cumsum(inc[::-1])[::-1]
    return jnp.concatenate([tail, jnp.zeros((1,), dtype=tail.dtype)])


def _nasa_deriv(r, M, theta, gamma):
    """Port of ``nasa.nasa_deriv`` (theta >= 5e-6 branch): d(M, x, theta)/dr.

    The DE control surface stays far from the axis (theta_E of order 10 deg),
    so the near-axis special case is not needed; ``solve_shooting`` reports
    the minimum DE angle so a violation is visible.
    """
    M = jnp.maximum(M, 1.000001)
    mu = jnp.arcsin(1.0 / M)
    m2 = M * M
    m32 = (m2 - 1.0) ** 1.5
    tt0 = 1.0 + 0.5 * (gamma - 1.0) * m2
    a = r * jnp.sin(theta + mu)
    b = 2.0 * m32 / jnp.tan(theta)
    c = ((0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0)
    den = a * (b - c)
    dM = -jnp.sin(theta - mu) * M * (m2 - 1.0) * tt0 / den
    dx = 1.0 / jnp.tan(theta + mu)
    dth = (jnp.sin(theta) * (0.5 * (gamma - 1.0) * m2 * m2 + 1.0)
           - m32 * jnp.cos(theta)) / (M * den)
    return dM, dx, dth, b - c


def _annular_mdot(r0, x0, M0, th0, r1, x1, M1, th1, gamma):
    """Port of ``nasa._annular_mdot`` (trapezoid between two DE nodes)."""
    ru0, rv0 = _rho_uv(M0, th0, gamma)
    ru1, rv1 = _rho_uv(M1, th1, gamma)
    dr = r1 - r0
    dxdr = (x1 - x0) / dr
    rho_u_avg = 0.5 * (ru0 + ru1 - dxdr * (rv0 + rv1))
    return rho_u_avg * jnp.pi * (r1 * r1 - r0 * r0)


def integrate_de(xD, rD, MD, thD, r_end, gamma, n_steps: int):
    """RK4 in r from D to ``r_end`` on ``n_steps`` uniform steps.

    Returns ``(x_E, M_E, theta_E, mass_DE, min_b_minus_c, min_theta)``.
    """
    h = (r_end - rD) / n_steps

    def f(r, M, th):
        dM, dx, dth, _ = _nasa_deriv(r, M, th, gamma)
        return dM, dx, dth

    def body(carry, k):
        x, M, th, mass, min_bc, min_th = carry
        r = rD + h * k
        k1 = f(r, M, th)
        k2 = f(r + 0.5 * h, M + 0.5 * h * k1[0], th + 0.5 * h * k1[2])
        k3 = f(r + 0.5 * h, M + 0.5 * h * k2[0], th + 0.5 * h * k2[2])
        k4 = f(r + h, M + h * k3[0], th + h * k3[2])
        Mn = M + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        xn = x + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        thn = th + h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0
        Mn = jnp.maximum(Mn, 1.000001)
        mass = mass + _annular_mdot(r, x, M, th, r + h, xn, Mn, thn, gamma)
        bc = _nasa_deriv(r + h, Mn, thn, gamma)[3]
        return (xn, Mn, thn, mass, jnp.minimum(min_bc, bc),
                jnp.minimum(min_th, thn)), None

    bc0 = _nasa_deriv(rD, MD, thD, gamma)[3]
    init = (xD, MD, thD, jnp.zeros_like(xD), bc0, thD)
    (xE, ME, thE, mass, min_bc, min_th), _ = lax.scan(
        body, init, jnp.arange(n_steps, dtype=jnp.float64))
    return xE, ME, thE, mass, min_bc, min_th


# ----------------------------------------------------------------------
#  Residual system
# ----------------------------------------------------------------------


def target_length(Rt, epsilon, length_pct):
    """``variational._target_length`` in JAX form."""
    Re = jnp.sqrt(epsilon) * Rt
    return (length_pct / 100.0) * (Re - Rt) / _TAN15


def bd_wall_side_massflow(bd: KernelRow, gamma) -> jax.Array:
    """Mass flow between the wall node and node ``k`` (``out[0] = 0``).

    Same annular increments as :func:`bd_cumulative_massflow` (the port of
    ``nasa.calc_massflow_along_rrc``), summed from the wall, so ``out[k]``
    depends on nodes ``0..k`` only.  The host's ``mass_BD = mf[0] - mf(D)``
    is the same sum (the axis-side tails cancel), so the two agree to
    round-off.
    """
    x, r = bd.x, bd.r
    ru, rv = _rho_uv(jnp.maximum(bd.M, 1.000001), bd.theta, gamma)
    dr = r[:-1] - r[1:]
    dx = x[1:] - x[:-1]
    mono = dr > 1e-15
    dr_safe = jnp.where(mono, dr, 1.0)
    dxdr = dx / dr_safe
    ru_sum = ru[:-1] + ru[1:]
    rv_sum = rv[:-1] + rv[1:]
    rho_u_avg = 0.5 * (ru_sum + dxdr * rv_sum)
    da = jnp.pi * (r[:-1] ** 2 - r[1:] ** 2)
    inc_mono = jnp.abs(rho_u_avg) * da
    inc_fold = 0.5 * jnp.pi * (r[:-1] + r[1:]) * jnp.abs(ru_sum * dr + rv_sum * dx)
    inc = jnp.where(mono, inc_mono, inc_fold)
    return jnp.concatenate([jnp.zeros((1,), dtype=inc.dtype), jnp.cumsum(inc)])


_STATIC = ("n_rows", "n_de", "dtheta_limit", "final_row_only")
# The shooting functions also take the static D-placement rule (S9 (b)); the
# minimum-length boundary system stays linear (solve_minimum_length refuses
# "c1").
_STATIC_SHOOT = _STATIC + ("bd_interpolation",)
BD_INTERPOLATION_MODES = ("linear", "c1")


def _c1_node_slope(s, y, k, n_valid):
    """``nasa.bd_c1_node_slopes`` at node ``k`` of the valid prefix
    ``0..n_valid-1`` (same formulas: non-uniform three-point centred
    difference inside, one-sided three-point at the ends, two-point when
    only two nodes exist).  The host bridge requires the valid prefix to
    have no zero-length segment (the host's shared-slope rule for them is
    not ported).  Every branch is evaluated with safe denominators so the
    unselected ones cannot put NaN into the derivatives."""
    last = n_valid - 1

    def at(j):
        return jnp.take(y, jnp.clip(j, 0, y.shape[0] - 1)), jnp.take(s, jnp.clip(j, 0, s.shape[0] - 1))

    def safe(h):
        return jnp.where(h > 0.0, h, 1.0)

    ym, sm = at(k - 1)
    y0, s0 = at(k)
    yp, sp = at(k + 1)
    h0, h1 = safe(s0 - sm), safe(sp - s0)
    interior = (-h1 / (h0 * (h0 + h1)) * ym + (h1 - h0) / (h0 * h1) * y0
                + h0 / (h1 * (h0 + h1)) * yp)
    ya, sa = at(0)
    yb, sb = at(1)
    yc, sc = at(2)
    a, b = safe(sb - sa), safe(sc - sb)
    first = (-(2.0 * a + b) / (a * (a + b)) * ya + (a + b) / (a * b) * yb
             - a / (b * (a + b)) * yc)
    yl, sl = at(last)
    yl1, sl1 = at(last - 1)
    yl2, sl2 = at(last - 2)
    a2, b2 = safe(sl - sl1), safe(sl1 - sl2)
    end = ((2.0 * a2 + b2) / (a2 * (a2 + b2)) * yl - (a2 + b2) / (a2 * b2) * yl1
           + a2 / (b2 * (a2 + b2)) * yl2)
    two = (yb - ya) / a
    three_plus = jnp.where(k <= 0, first, jnp.where(k >= last, end, interior))
    return jnp.where(n_valid <= 2, two, three_plus)


def _hermite(t, h, y0, y1, m0, m1):
    """``nasa._hermite`` (cubic Hermite on [0, 1] with slopes per unit arc)."""
    t2 = t * t
    t3 = t2 * t
    return ((2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * h * m0
            + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * h * m1)


def bd_c1_locate(bd: KernelRow, head, f, n_valid, gamma):
    """Port of ``nasa.calc_mdot_bd_c1`` on a padded wall-first row.

    ``f`` is the global BD arc fraction (0 at the wall, 1 at the axis node
    ``n_valid - 1``), ``head`` the wall-side cumulative mass
    (:func:`bd_wall_side_massflow`).  Returns ``(x_D, r_D, M_D, theta_D,
    mass_BD, i, ratio)`` with ``i`` the upper index of D's bracket.  The
    bracket is found in-graph, so the map is C1 in ``f`` across BD nodes
    (the reason for the rule; IBR-53 W2)."""
    x, r = bd.x, bd.r
    ds = jnp.hypot(x[1:] - x[:-1], r[1:] - r[:-1])
    arc = jnp.concatenate([jnp.zeros((1,), dtype=ds.dtype), jnp.cumsum(ds)])
    total = jnp.take(arc, n_valid - 1)
    s_t = jnp.clip(f, 0.0, 1.0) * total
    idx = jnp.arange(1, arc.shape[0])
    count = jnp.sum((arc[1:] < s_t) & (idx < n_valid))
    i = jnp.clip(count + 1, 1, n_valid - 1)
    k0, k1 = i - 1, i
    s0, s1 = jnp.take(arc, k0), jnp.take(arc, k1)
    seg_len = s1 - s0
    ratio = jnp.clip((s_t - s0) / jnp.where(seg_len > 1e-15, seg_len, 1.0), 0.0, 1.0)
    M = jnp.maximum(bd.M, 1.000001)
    out = []
    slopes = {}
    for name, arr in (("x", x), ("r", r), ("M", bd.M), ("theta", bd.theta)):
        m0 = _c1_node_slope(arc, arr, k0, n_valid)
        m1 = _c1_node_slope(arc, arr, k1, n_valid)
        slopes[name] = (m0, m1)
        out.append(_hermite(ratio, seg_len, jnp.take(arr, k0), jnp.take(arr, k1), m0, m1))
    ru, rv = _rho_uv(M, bd.theta, gamma)

    def dens(k, j):
        return 2.0 * jnp.pi * jnp.take(r, k) * jnp.abs(
            jnp.take(ru, k) * (-slopes["r"][j]) + jnp.take(rv, k) * slopes["x"][j])

    mass = _hermite(ratio, seg_len, jnp.take(head, k0), jnp.take(head, k1),
                    dens(k0, 0), dens(k1, 1))
    xD, rD, MD, thD = out
    return xD, rD, jnp.maximum(MD, 1.000001), thD, mass, i, ratio


def _bd_core(theta_b, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, *,
             n_rows: int, dtheta_limit: float, final_row_only: bool):
    """BD row at ``theta_b``: the clamped special row from ``prev_row``
    (final-row model, valid inside the row window) or the full march."""
    if final_row_only:
        spc = special_wall_point_nasa(prev_row, theta_b, Rt, Rd, gamma, n_corr=40)
        axis_idx = prev_axis_idx + 1
        bd = _sweep_row_padded(spc, prev_row, axis_idx, 0, gamma, n_corr=40)
        return bd, axis_idx, jnp.bool_(True)
    m = march_kernel(start_line, theta_b, Rt, Rd, gamma, n_rows=n_rows,
                     n_corr=40, dtheta_limit=dtheta_limit)
    return m.bd, m.bd_axis_idx, m.reached_wall


def _state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                n_rows: int, n_de: int, dtheta_limit: float, final_row_only: bool,
                bd_interpolation: str = "linear"):
    if bd_interpolation not in BD_INTERPOLATION_MODES:
        raise ValueError(f"bd_interpolation must be one of {BD_INTERPOLATION_MODES}")
    theta_b, t = z[0], z[1]
    eps, lpct = p[0], p[1]
    bd, bd_axis_idx, reached = _bd_core(
        theta_b, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma,
        n_rows=n_rows, dtheta_limit=dtheta_limit, final_row_only=final_row_only)
    head = bd_wall_side_massflow(bd, gamma)
    if bd_interpolation == "c1":
        xD, rD, MD, thD, mass_bd, seg_d, _ = bd_c1_locate(
            bd, head, t, bd_axis_idx + 1, gamma)
    else:
        i = seg
        seg_d = seg
        lerp = lambda a: a[i - 1] + t * (a[i] - a[i - 1])  # noqa: E731
        xD, rD = lerp(bd.x), lerp(bd.r)
        MD = jnp.maximum(lerp(bd.M), 1.000001)
        thD = lerp(bd.theta)
        mass_bd = lerp(head)
    Re = jnp.sqrt(eps) * Rt
    L = target_length(Rt, eps, lpct)
    xE, ME, thE, mass_de, min_bc, min_th = integrate_de(
        xD, rD, MD, thD, Re, gamma, n_de)
    return {
        "theta_B": theta_b, "t_D": t, "x_D": xD, "r_D": rD, "M_D": MD,
        "theta_D": thD, "mass_BD": mass_bd, "mass_DE": mass_de,
        "x_E": xE, "r_E": Re, "M_E": ME, "theta_E": thE, "L": L,
        "min_b_minus_c": min_bc, "min_theta_DE": min_th,
        # Rao's boundary margin at D (R3-P3): b - c of NASA Deriv's
        # denominator at the interpolated D state.
        "b_minus_c_D": _nasa_deriv(rD, MD, thD, gamma)[3],
        "bd_axis_idx": bd_axis_idx, "reached_wall": reached,
        "seg_D": seg_d,
    }


def _residual_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *, n_rows, n_de,
                dtheta_limit, final_row_only, bd_interpolation="linear"):
    s = _state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg,
                    n_rows=n_rows, n_de=n_de, dtheta_limit=dtheta_limit,
                    final_row_only=final_row_only, bd_interpolation=bd_interpolation)
    return jnp.stack([
        (s["mass_DE"] - s["mass_BD"]) / s["mass_BD"],
        (s["x_E"] - s["L"]) / s["L"],
    ])


def _dyn(static: "ShootingStatic"):
    prev = static.prev_row if static.prev_row is not None else static.start_line
    if static.prev_row is not None and prev.x.shape[0] != static.start_line.x.shape[0] + static.n_rows:
        raise ValueError("prev_row must have the padded march width n0 + n_rows")
    if static.prev_row is None:
        # Shape-compatible placeholder (unused by the full-march path).
        prev = KernelRow(*[jnp.concatenate([f, jnp.full((static.n_rows,), f[-1])])
                           for f in static.start_line])
    return (static.start_line, prev, jnp.int64(static.prev_axis_idx),
            jnp.float64(static.Rt), jnp.float64(static.Rd),
            jnp.float64(static.gamma), jnp.int32(static.seg))


def _kw(static: "ShootingStatic") -> dict:
    return {"n_rows": int(static.n_rows), "n_de": int(static.n_de),
            "dtheta_limit": float(static.dtheta_limit),
            "final_row_only": static.prev_row is not None}


def _kw_shoot(static: "ShootingStatic") -> dict:
    """:func:`_kw` plus the static D-placement rule (shooting functions)."""
    return {**_kw(static), "bd_interpolation": str(static.bd_interpolation)}


def _shooting_state(z, p, static: ShootingStatic):
    return _state_core(z, p, *_dyn(static), **_kw_shoot(static))


def shooting_residual(z, p, static: ShootingStatic):
    """``[R_mass, R_length]`` (both relative) at ``z = (theta_B, t_D)``
    (``"linear"``) or ``z = (theta_B, f_D)`` (``"c1"``)."""
    return _residual_core(z, p, *_dyn(static), **_kw_shoot(static))


def _value_and_jacfwd(f, z):
    """``(f(z), df/dz)`` from one batched forward pass (the primal is not
    re-evaluated separately, as ``f(z)`` + ``jacfwd(f)(z)`` would)."""
    basis = jnp.eye(z.shape[0], dtype=z.dtype)
    y, jt = jax.vmap(lambda v: jax.jvp(f, (z,), (v,)), out_axes=(None, -1))(basis)
    return y, jt


def _newton(f, z_init):
    def cond(carry):
        _, k, res = carry
        return (k < NEWTON_MAX_ITER) & (res > NEWTON_RESIDUAL_TOL)

    def body(carry):
        z, k, _ = carry
        r, J = _value_and_jacfwd(f, z)
        return z - jnp.linalg.solve(J, r), k + 1, jnp.max(jnp.abs(r))

    z, _, _ = lax.while_loop(cond, body, (z_init, 0, jnp.inf))
    return z


def _tangent_solve(g, y):
    return jnp.linalg.solve(jax.jacfwd(g)(y), y)


def _root_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *, n_rows, n_de,
                dtheta_limit, final_row_only, bd_interpolation="linear"):
    p = jnp.asarray(p, dtype=jnp.float64)
    f = lambda z: _residual_core(  # noqa: E731
        z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, n_rows=n_rows, n_de=n_de,
        dtheta_limit=dtheta_limit, final_row_only=final_row_only,
        bd_interpolation=bd_interpolation)
    return lax.custom_root(f, jnp.asarray(z0, dtype=jnp.float64), _newton, _tangent_solve)


def _outputs_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *, n_rows, n_de,
                dtheta_limit, final_row_only, bd_interpolation="linear"):
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only, "bd_interpolation": bd_interpolation}
    p = jnp.asarray(p, dtype=jnp.float64)
    z = _root_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    s = _state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    return jnp.stack([s["theta_B"], s["t_D"], s["x_D"], s["theta_E"], s["M_E"],
                      s["b_minus_c_D"]])


_root_jit = jax.jit(_root_core, static_argnames=_STATIC_SHOOT)
_outputs_jit = jax.jit(_outputs_core, static_argnames=_STATIC_SHOOT)


@partial(jax.jit, static_argnames=_STATIC_SHOOT)
def _outputs_and_jacobian_jit(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                              n_rows, n_de, dtheta_limit, final_row_only,
                              bd_interpolation="linear"):
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only, "bd_interpolation": bd_interpolation}
    fn = lambda pp: _outputs_core(pp, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)  # noqa: E731
    return fn(p), jax.jacfwd(fn)(p)


@partial(jax.jit, static_argnames=_STATIC_SHOOT)
def _fold_metrics_jit(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *, n_rows, n_de,
                dtheta_limit, final_row_only, bd_interpolation="linear"):
    """Reduced slope ``s`` of the length residual along the mass-matched
    manifold, its derivative along that manifold, the residual Jacobian and
    the in-graph state at ``z``."""
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only, "bd_interpolation": bd_interpolation}
    f = lambda zz: _residual_core(zz, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)  # noqa: E731

    def s_of(zz):
        J = jax.jacfwd(f)(zz)          # rows (R_mass, R_length), cols (theta_B, t_D)
        return J[1, 0] - J[1, 1] * J[0, 0] / J[0, 1], J

    s, J = s_of(z)
    ds = jax.jacfwd(lambda zz: s_of(zz)[0])(z)
    tangent = jnp.stack([jnp.ones_like(J[0, 0]), -J[0, 0] / J[0, 1]])
    state = _state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    # R3-P3: slope of Rao's boundary margin b - c at D along the same
    # mass-matched manifold (per rad of theta_B).
    dbc = jax.jacfwd(lambda zz: _state_core(
        zz, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)["b_minus_c_D"])(z)
    return s, jnp.dot(ds, tangent), J, f(z), state, jnp.dot(dbc, tangent)


def make_root_fn(static: ShootingStatic):
    """``root(p, z0) -> z*`` with implicit (custom_root) derivatives in p.

    Backed by the module-level jitted root: designs that share
    ``(n_rows, n_de, dtheta_limit)`` and the start-line length reuse one
    compile."""
    dyn, kw = _dyn(static), _kw_shoot(static)

    def root(p, z0):
        return _root_jit(p, z0, *dyn, **kw)

    return root


def make_outputs_fn(static: ShootingStatic):
    """``outputs(p, z0) -> [theta_B, t_D, x_D, theta_E, M_E]`` at the root.

    Total derivatives in p chain the implicit dz/dp with the explicit
    output partials.
    """
    dyn, kw = _dyn(static), _kw_shoot(static)

    def outputs(p, z0):
        return _outputs_jit(p, z0, *dyn, **kw)

    return outputs


OUTPUT_NAMES = ("theta_B", "t_D", "x_D", "theta_E", "M_E", "b_minus_c_D")


# ----------------------------------------------------------------------
#  Topology windows (explicit)
# ----------------------------------------------------------------------

_march_jit = jax.jit(march_kernel, static_argnames=("n_rows", "n_corr", "dtheta_limit"))


def theta_b_row_window(static: ShootingStatic, theta_b: float) -> dict:
    """Exact theta_B interval over which the march keeps its row sequence.

    Inside ``(lower, upper]`` the final row is the special point clamped at
    theta_B on top of the same theta_B-independent pre-clamp rows, so the
    BD (and every residual) is smooth.  ``lower`` is the previous row's wall
    angle (+ the march's done tolerance); ``upper`` is the smaller of the
    half-step special limit and the raw C+ landing from the previous row
    when that landing is an admissible raw step (``march_kernel``'s
    raw/special rule).
    """
    m = _march_jit(static.start_line, jnp.float64(theta_b), jnp.float64(static.Rt),
                   jnp.float64(static.Rd), jnp.float64(static.gamma),
                   n_rows=int(static.n_rows), n_corr=40,
                   dtheta_limit=float(static.dtheta_limit))
    wall = np.asarray(m.wall_theta, dtype=float)
    done = np.nonzero(wall >= theta_b - _MARCH_DONE_TOL)[0]
    if done.size == 0 or not bool(np.asarray(m.reached_wall)):
        return {"available": False, "reason": "march_did_not_reach_theta_B"}
    k_final = int(done[0])
    if k_final < 1:
        return {"available": False, "reason": "final_row_is_start_line"}
    theta_prev = float(wall[k_final - 1])
    prev = KernelRow(*[f[k_final - 1] for f in m.rows])
    raw = arc_wall_point_raw_nasa(prev, static.Rt, static.Rd, static.gamma, n_corr=40)
    theta_raw = float(raw["theta"])
    upper = theta_prev + 0.5 * static.dtheta_limit
    raw_admissible = (theta_raw - theta_prev) <= static.dtheta_limit
    if raw_admissible:
        upper = min(upper, theta_raw)
    return {
        "available": True,
        "lower_rad": theta_prev + _MARCH_DONE_TOL,
        "upper_rad": upper,
        "final_row_index": k_final,
        "bd_axis_idx": int(np.asarray(m.bd_axis_idx)),
        "raw_landing_rad": theta_raw,
        "raw_landing_admissible": bool(raw_admissible),
    }


# ----------------------------------------------------------------------
#  Host bridge
# ----------------------------------------------------------------------


def _bd_segment_from_fraction(bd_nodes, d_fraction: float) -> tuple[int, float]:
    """Same bracket/ratio rule as ``nasa.calc_mdot_bd_grid``."""
    xs = np.array([float(n.x) for n in bd_nodes])
    rs = np.array([float(n.r) for n in bd_nodes])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(rs)))])
    s_target = float(max(0.0, min(d_fraction, 1.0))) * float(arc[-1])
    i = 0
    while i + 1 < len(bd_nodes) and arc[i + 1] < s_target:
        i += 1
    i = max(min(i + 1, len(bd_nodes) - 1), 1)
    seg_len = arc[i] - arc[i - 1]
    ratio = 0.0 if seg_len <= 1e-15 else (s_target - arc[i - 1]) / seg_len
    return int(i), float(max(0.0, min(1.0, ratio)))


@dataclass
class ShootingSensitivity:
    """Converged shooting root and its implicit design derivatives."""

    p: np.ndarray                       # (epsilon, length_pct)
    z: np.ndarray                       # (theta_B [rad], t_D)
    outputs: dict[str, float]
    d_outputs_d_p: dict[str, tuple[float, float]]
    residual: np.ndarray
    host_root: np.ndarray               # (theta_B, t_D) from the NumPy shooting
    theta_b_window: dict
    segment: int
    inside_theta_b_window: bool
    inside_segment: bool
    min_b_minus_c: float
    min_theta_DE: float
    bd_parity_max_abs: float
    static: Any = None
    bd_parity_full_row: float = math.nan
    bd_c1_arc_displacement: float = math.nan    # [m], c1 only (S9 (b))
    reduced_slope: float = math.nan             # s = d R_L / d theta_B on R_m = 0
    reduced_slope_derivative: float = math.nan  # d s / d theta_B on R_m = 0
    fold_distance_rad: float = math.nan         # |s / s'|
    jacobian_condition: float = math.nan
    final_row_model: bool = False
    # Linear prediction of the parameter step that leaves the current
    # topology (D's BD segment or the kernel row window), per parameter and
    # direction: {"epsilon": {"plus": .., "minus": .., "binding_plus": ..,
    # "binding_minus": ..}, "length_pct": {...}}.  The derivatives describe
    # one smooth branch; a step (or an FD stencil) beyond the margin crosses
    # a C0 kink of the outputs (builds/ibr53/r3/host_fd.log: host FD vs IFT
    # 5e-4 inside one topology, up to 3e-2 across a D-segment change).
    topology_margin_p: dict | None = None
    timings_s: dict | None = None
    # S9 (b): D-placement rule of this root ("linear": z[1] = t_D on segment
    # ``segment``; "c1": z[1] = f_D, the global BD arc fraction, and
    # ``segment`` is the bracket at the root, reporting only).
    bd_interpolation: str = "linear"
    # R3-P3 (1): Rao's valid-region boundary.  ``b_minus_c_D`` is b - c at D
    # (Rao 1999 PDF p4 boundary function sign), ``b_minus_c_D_slope`` its
    # derivative along the mass-matched manifold per rad of theta_B, and
    # ``boundary_distance_rad = b_minus_c_D / |slope|`` the linear distance
    # in theta_B to the boundary.  The minimum fixed-end length is
    # boundary-limited (the length residual is monotone up to b - c(D) = 0 in
    # all 13 gamma-1.4 typed cells, Opus A round 3), so this -- not the
    # quadratic fold model -- is the singularity that bounds the derivatives.
    b_minus_c_D: float = math.nan
    b_minus_c_D_slope: float = math.nan
    boundary_distance_rad: float = math.nan
    # Convergence gate of the root system (IBR-53 round-4 review):
    # ``residual`` is evaluated at the returned ``z``.
    residual_tol: float = ROOT_RESIDUAL_TOL

    @property
    def converged(self) -> bool:
        """True when the residual at the returned root is finite and its
        max-abs value is at most ``residual_tol``.  ``lax.custom_root``
        evaluates the implicit-function tangent wherever Newton stopped, so
        an unconverged root would otherwise carry finite but meaningless
        derivatives."""
        res = np.asarray(self.residual, dtype=float)
        return bool(res.size > 0 and np.all(np.isfinite(res))
                    and float(np.max(np.abs(res))) <= float(self.residual_tol))

    @property
    def away_from_boundary(self) -> bool:
        """True when b - c at D is positive and the linearly extrapolated
        valid-region boundary is at least ``BOUNDARY_MIN_DISTANCE_RAD`` away
        in theta_B (an infinite distance, zero slope, also passes)."""
        if not (math.isfinite(self.b_minus_c_D) and self.b_minus_c_D > 0.0):
            return False
        if math.isnan(self.boundary_distance_rad):
            return False
        return bool(self.boundary_distance_rad >= BOUNDARY_MIN_DISTANCE_RAD)

    @property
    def derivative_refusal_reasons(self) -> tuple[str, ...]:
        """Every reason the derivatives are refused (empty when valid):
        ``not_converged``, ``row_window``, ``segment``,
        ``de_radial_increment``, ``fold``, ``boundary``."""
        out = []
        if not self.converged:
            out.append("not_converged")
        if not self.inside_theta_b_window:
            out.append("row_window")
        if not self.inside_segment:
            out.append("segment")
        if not self.min_b_minus_c > 0.0:
            out.append("de_radial_increment")
        if not self.away_from_fold:
            out.append("fold")
        if not self.away_from_boundary:
            out.append("boundary")
        return tuple(out)

    @property
    def away_from_fold(self) -> bool:
        """True unless the minimum-length fold is closer than
        ``FOLD_MIN_DISTANCE_RAD`` (a quadratic model of the length residual
        along the mass-matched manifold) or the slope vanishes."""
        if not (math.isfinite(self.reduced_slope) and self.reduced_slope != 0.0):
            return False
        if not math.isfinite(self.fold_distance_rad):
            return True  # s' = 0: no curvature toward a fold
        return bool(self.fold_distance_rad >= FOLD_MIN_DISTANCE_RAD)

    @property
    def derivatives_valid(self) -> bool:
        """True when the root system converged (``converged``), the root
        sits inside both smoothness windows, the DE advances in radius
        everywhere, and neither the fold nor Rao's valid-region boundary is
        too close (``derivative_refusal_reasons`` lists the failures)."""
        return not self.derivative_refusal_reasons


def static_from_host(kernel, topology, *, Rt: float, Rd: float, gamma: float,
                     dtheta_limit: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
                     n_de: int = DEFAULT_DE_STEPS,
                     theta_b_margin: float | None = None,
                     final_row_only: bool = True,
                     march: Any = None,
                     bd_interpolation: str = "linear") -> tuple[ShootingStatic, np.ndarray]:
    """Build the static block and the host root ``(theta_B, t_D)``
    (``bd_interpolation="c1"``: ``(theta_B, f_D)`` with the host's global
    BD arc fraction ``topology.d_fraction``; the host shooting must have
    used the same rule, ``nasa.set_theta_b(..., bd_interpolation="c1")``).

    With ``final_row_only`` (default) the block carries the frozen row
    before the clamped final row at the host theta_B, so every residual
    evaluation sweeps one row instead of re-marching the kernel; it falls
    back to the full march when that model does not reproduce the full
    march at the host root to ``FINAL_ROW_PARITY_TOL``."""
    theta_b = float(kernel.theta_B)
    margin = float(theta_b_margin if theta_b_margin is not None else 0.5 * dtheta_limit)
    n_rows = _n_rows_bound(
        max(theta_b + margin, math.radians(ROW_ALLOCATION_THETA_B_MAX_DEG)), dtheta_limit)
    n_rows = int(math.ceil(n_rows / N_ROWS_BUCKET) * N_ROWS_BUCKET)
    if bd_interpolation not in BD_INTERPOLATION_MODES:
        raise ValueError(f"bd_interpolation must be one of {BD_INTERPOLATION_MODES}")
    seg, t = _bd_segment_from_fraction(kernel.bd, float(topology.d_fraction))
    if bd_interpolation == "c1":
        xs = np.array([float(n.x) for n in kernel.bd])
        rs = np.array([float(n.r) for n in kernel.bd])
        if np.any(np.hypot(np.diff(xs), np.diff(rs)) <= 1e-15):
            raise ValueError(
                "bd_interpolation='c1': the host BD has a zero-length segment; "
                "the in-graph C1 slopes do not port the host's shared-slope rule")
        t = float(topology.d_fraction)
    static = ShootingStatic(
        start_line=start_line_from_kernel(kernel), Rt=float(Rt), Rd=float(Rd),
        gamma=float(gamma), n_rows=int(n_rows), dtheta_limit=float(dtheta_limit),
        seg=int(seg), n_de=int(n_de), bd_interpolation=str(bd_interpolation),
    )
    if final_row_only:
        prev = _final_row_parent(static, theta_b, march=march)
        if prev is not None:
            static = static._replace(prev_row=prev[0], prev_axis_idx=int(prev[1]))
    return static, np.array([theta_b, t], dtype=float)


def _full_march(static: ShootingStatic, theta_b: float):
    return _march_jit(static.start_line, jnp.float64(theta_b), jnp.float64(static.Rt),
                      jnp.float64(static.Rd), jnp.float64(static.gamma),
                      n_rows=int(static.n_rows), n_corr=40,
                      dtheta_limit=float(static.dtheta_limit))


def _final_row_parent(static: ShootingStatic, theta_b: float, march: Any = None):
    """``(row, axis_idx)`` of the row before the clamped final row at
    ``theta_b``, or None when the final-row model would not reproduce the
    full march there (final row not special, or march incomplete).
    ``march`` may pass a full march at ``theta_b`` with ``static.n_rows``."""
    m = march if march is not None else _full_march(static, theta_b)
    if not bool(np.asarray(m.reached_wall)):
        return None
    wall = np.asarray(m.wall_theta, dtype=float)
    done = np.nonzero(wall >= theta_b - _MARCH_DONE_TOL)[0]
    if done.size == 0 or int(done[0]) < 1:
        return None
    k = int(done[0])
    prev = KernelRow(*[f[k - 1] for f in m.rows])
    prev_axis = int(np.asarray(m.row_axis_idx)[k - 1])
    if int(np.asarray(m.row_axis_idx)[k]) != prev_axis + 1:
        return None  # final row was a raw row (theta_B on the raw landing)
    bd, _, _ = _bd_final_row_jit(jnp.float64(theta_b), prev, jnp.int64(prev_axis),
                                 jnp.float64(static.Rt), jnp.float64(static.Rd),
                                 jnp.float64(static.gamma))
    n_valid = prev_axis + 2
    diff = max(float(np.max(np.abs(np.asarray(getattr(bd, f))[:n_valid]
                                   - np.asarray(getattr(m.bd, f))[:n_valid])))
               for f in ("x", "r", "M", "theta"))
    if not diff <= FINAL_ROW_PARITY_TOL:
        return None
    return prev, prev_axis


@jax.jit
def _bd_final_row_jit(theta_b, prev_row, prev_axis_idx, Rt, Rd, gamma):
    return _bd_core(theta_b, None, prev_row, prev_axis_idx, Rt, Rd, gamma,
                    n_rows=0, dtheta_limit=0.0, final_row_only=True)


def _topology_margins(z: np.ndarray, jac: np.ndarray, window: dict,
                      b_minus_c_D: float = math.nan,
                      bd_interpolation: str = "linear") -> dict:
    """Linear parameter-step margins to the edges of D's BD segment
    (t_D in (0, 1)), of the kernel row window (theta_B in (lower,
    upper]) and (R3-P3) to Rao's valid-region boundary (b - c at D = 0)
    from the implicit derivatives (rows of ``jac``: OUTPUT_NAMES;
    columns: epsilon, length_pct).  Under ``"c1"`` (S9 (b)) D crossing a
    BD node is smooth, so the segment edge is replaced by the ends of BD
    (f_D in (0, 1), binding name ``bd_end``)."""
    seg_key = "bd_end" if bd_interpolation == "c1" else "segment"
    theta, t = float(z[0]), float(z[1])
    i_bc = OUTPUT_NAMES.index("b_minus_c_D")
    lo = window.get("lower_rad", math.nan) if window.get("available") else math.nan
    hi = window.get("upper_rad", math.nan) if window.get("available") else math.nan
    out = {}
    for j, name in enumerate(("epsilon", "length_pct")):
        dth, dt = float(jac[0, j]), float(jac[1, j])
        rec = {}
        for sign, key in ((1.0, "plus"), (-1.0, "minus")):
            cands = {}
            if dt * sign > 0.0:
                cands[seg_key] = (1.0 - t) / abs(dt)
            elif dt * sign < 0.0:
                cands[seg_key] = t / abs(dt)
            if math.isfinite(lo) and math.isfinite(hi):
                if dth * sign > 0.0:
                    cands["row_window"] = (hi - theta) / abs(dth)
                elif dth * sign < 0.0:
                    cands["row_window"] = (theta - lo) / abs(dth)
            dbc = float(jac[i_bc, j]) if jac.shape[0] > i_bc else math.nan
            if math.isfinite(b_minus_c_D) and b_minus_c_D > 0.0 and dbc * sign < 0.0:
                cands["boundary"] = b_minus_c_D / abs(dbc)
            if cands:
                binding = min(cands, key=cands.get)
                rec[key], rec["binding_" + key] = float(cands[binding]), binding
            else:
                rec[key], rec["binding_" + key] = math.inf, None
        out[name] = rec
    return out


def solve_shooting(kernel, topology, *, epsilon: float, length_pct: float,
                   Rt: float, Rd: float, gamma: float,
                   dtheta_limit: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
                   n_de: int = DEFAULT_DE_STEPS,
                   bd_parity_tol: float = 1.0e-7,
                   residual_tol: float = ROOT_RESIDUAL_TOL,
                   bd_interpolation: str = "linear",
                   c1_arc_parity_tol: float = C1_ARC_PARITY_TOL_M) -> ShootingSensitivity:
    """Polish the host fixed-end root in JAX and return IFT derivatives.

    ``kernel``/``topology`` come from ``nasa.set_theta_b`` (fixed_end).  The
    in-graph BD nodes the residual depends on (wall side up to and including
    D's segment end ``seg``) must reproduce the host BD (``bd_parity_tol``,
    absolute on x, r [m], M, theta [rad]); otherwise the derivative would
    belong to a different discretisation and a ``ValueError`` is raised.
    The residual at the returned root must not exceed ``residual_tol``
    (max-abs) for ``derivatives_valid``; otherwise the refusal reasons
    include ``not_converged`` (the same gate as ``solve_minimum_length``).

    ``bd_interpolation="c1"`` (S9 (b)) solves for ``z = (theta_B, f_D)``
    with the C1 D placement (:func:`bd_c1_locate`, port of
    ``nasa.calc_mdot_bd_c1``); the host topology must come from the same
    rule.  The C1 D state depends on the BD nodes ``0..seg+1`` (slope
    stencils) and, through the global arc fraction, on the total arc length
    of the valid row; the parity gate covers those nodes
    (``bd_parity_tol``) and, separately, the resulting displacement of D
    along BD, ``f_D * |total_graph - total_host|`` (``c1_arc_parity_tol``,
    :data:`C1_ARC_PARITY_TOL_M`; reported as ``bd_c1_arc_displacement``).
    """
    import time

    t0 = time.perf_counter()
    static0, z_host = static_from_host(kernel, topology, Rt=Rt, Rd=Rd, gamma=gamma,
                                       dtheta_limit=dtheta_limit, n_de=n_de,
                                       final_row_only=False,
                                       bd_interpolation=bd_interpolation)
    m = _full_march(static0, float(z_host[0]))
    static, _ = static_from_host(kernel, topology, Rt=Rt, Rd=Rd, gamma=gamma,
                                 dtheta_limit=dtheta_limit, n_de=n_de, march=m,
                                 bd_interpolation=bd_interpolation)
    dyn, kw = _dyn(static), _kw_shoot(static)
    n_valid = int(np.asarray(m.bd_axis_idx)) + 1
    host_bd = kernel.bd
    seg = int(static.seg)
    if n_valid <= seg or len(host_bd) <= seg:
        raise ValueError(
            f"in-graph BD has {n_valid} nodes, host BD {len(host_bd)}: D's "
            f"segment end {seg} is not covered by both")
    parity = 0.0
    parity_full = 0.0
    n_common = min(n_valid, len(host_bd))
    c1 = bd_interpolation == "c1"
    for field in ("x", "r", "M", "theta"):
        got = np.asarray(getattr(m.bd, field), dtype=float)
        ref = np.array([float(getattr(n, field)) for n in host_bd])
        diff = np.abs(got[:n_common] - ref[:n_common])
        parity = max(parity, float(np.max(diff[:seg + (2 if c1 else 1)])))
        parity_full = max(parity_full, float(np.max(diff)))
    if n_valid != len(host_bd):
        parity_full = math.inf
        if c1:
            raise ValueError(
                f"bd_interpolation='c1': in-graph BD has {n_valid} nodes, host BD "
                f"{len(host_bd)}; the global arc fraction needs the same row")
    if c1:
        # Far nodes enter the C1 D only through the total BD arc length
        # (s_D = f_D * total), so their x, r differences move D along BD by
        # f_D * |total_graph - total_host| [m]; that displacement is gated
        # with the same tolerance as the node coordinates.  (At gamma 1.24
        # the near-axis nodes of the final clamped row differ by ~5e-7 m,
        # module docstring Round 3, which a per-node gate would refuse.)
        def _arc(xs, rs):
            return float(np.sum(np.hypot(np.diff(xs), np.diff(rs))))
        tot_g = _arc(np.asarray(m.bd.x, dtype=float)[:n_valid],
                     np.asarray(m.bd.r, dtype=float)[:n_valid])
        tot_h = _arc(np.array([float(n.x) for n in host_bd]),
                     np.array([float(n.r) for n in host_bd]))
        arc_displacement = float(z_host[1]) * abs(tot_g - tot_h)
        if arc_displacement > c1_arc_parity_tol:
            raise ValueError(
                f"bd_interpolation='c1': the in-graph total BD arc length moves D "
                f"by {arc_displacement:.3g} m along BD (gate {c1_arc_parity_tol:.3g} m)")
    else:
        arc_displacement = math.nan
    if parity > bd_parity_tol:
        raise ValueError(
            f"in-graph BD nodes 0..{seg + (1 if c1 else 0)} "
            f"differ from host BD by {parity:.3g}")

    p = jnp.asarray([float(epsilon), float(length_pct)], dtype=jnp.float64)
    z0 = jnp.asarray(z_host)
    t1 = time.perf_counter()
    z = np.asarray(_root_jit(p, z0, *dyn, **kw), dtype=float)
    t2 = time.perf_counter()
    out, jac = _outputs_and_jacobian_jit(p, jnp.asarray(z), *dyn, **kw)
    out = np.asarray(out, dtype=float)
    jac = np.asarray(jac, dtype=float)
    t3 = time.perf_counter()
    s, s_prime, J, res, state, bc_slope = _fold_metrics_jit(jnp.asarray(z), p, *dyn, **kw)
    s, s_prime, bc_slope = float(s), float(s_prime), float(bc_slope)
    bc_D = float(state["b_minus_c_D"])
    J = np.asarray(J, dtype=float)
    res = np.asarray(res, dtype=float)
    t4 = time.perf_counter()
    window = theta_b_row_window(static, float(z[0]))
    inside_w = bool(window.get("available")
                    and window["lower_rad"] < z[0] <= window["upper_rad"])
    inside_s = bool(0.0 < z[1] < 1.0)
    fold_distance = abs(s / s_prime) if s_prime != 0.0 else math.inf
    boundary_distance = (abs(bc_D / bc_slope) if bc_slope != 0.0 else math.inf)
    margins = _topology_margins(z, jac, window, bc_D, bd_interpolation=bd_interpolation)
    try:
        cond = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        cond = math.inf
    return ShootingSensitivity(
        p=np.asarray(p, dtype=float), z=z,
        outputs={k: float(v) for k, v in zip(OUTPUT_NAMES, out)},
        d_outputs_d_p={k: (float(jac[j, 0]), float(jac[j, 1]))
                       for j, k in enumerate(OUTPUT_NAMES)},
        residual=res, host_root=z_host, theta_b_window=window,
        segment=(int(np.asarray(state["seg_D"])) if c1 else static.seg),
        inside_theta_b_window=inside_w, bd_interpolation=str(bd_interpolation),
        inside_segment=inside_s,
        min_b_minus_c=float(state["min_b_minus_c"]),
        min_theta_DE=float(state["min_theta_DE"]),
        bd_parity_max_abs=parity, static=static,
        bd_parity_full_row=parity_full,
        bd_c1_arc_displacement=float(arc_displacement),
        reduced_slope=s, reduced_slope_derivative=s_prime,
        fold_distance_rad=float(fold_distance), jacobian_condition=cond,
        final_row_model=bool(static.prev_row is not None),
        topology_margin_p=margins,
        b_minus_c_D=bc_D, b_minus_c_D_slope=bc_slope, residual_tol=float(residual_tol),
        boundary_distance_rad=float(boundary_distance),
        timings_s={"setup_and_parity": t1 - t0, "root": t2 - t1,
                   "outputs_and_jacobian": t3 - t2, "fold_metrics": t4 - t3,
                   "row_window": time.perf_counter() - t4},
    )


# ----------------------------------------------------------------------
#  Valid-region boundary: the minimum fixed-end length (IBR-53 R3-P3 (2))
# ----------------------------------------------------------------------


def _b_minus_c(M, theta, gamma):
    """``b - c`` of NASA Deriv's denominator (``nasa._b_minus_c``)."""
    M = jnp.maximum(M, 1.000001)
    m2 = M * M
    b = 2.0 * (m2 - 1.0) ** 1.5 / jnp.tan(theta)
    c = (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0
    return b - c


def _de_sigma_rhs(x, r, M, theta, gamma):
    """d(x, r, M, theta)/d sigma along DE with ``dr/dsigma = r sin(theta+mu)
    (b - c)``.

    NASA Deriv (``nasa.nasa_deriv``) gives d(M, theta)/dr with the
    denominator ``r sin(theta+mu)(b - c)``, singular where ``b - c`` = 0 --
    Rao's dR = 0 boundary (rao1999.pdf PDF p4).  Multiplying through by
    that denominator (numerical-method choice: a regular parametrisation of
    the same characteristic ODE, the same curve wherever ``b - c`` > 0)
    removes the singularity:

        dM/dsigma     = -sin(theta - mu) M (M^2 - 1) (1 + (gamma-1)/2 M^2)
        dtheta/dsigma = (sin(theta) ((gamma-1)/2 M^4 + 1)
                         - (M^2 - 1)^1.5 cos(theta)) / M
        dr/dsigma     = r sin(theta + mu) (b - c)
        dx/dsigma     = cot(theta + mu) dr/dsigma = r cos(theta + mu) (b - c)
    """
    del x
    M = jnp.maximum(M, 1.000001)
    mu = jnp.arcsin(1.0 / M)
    m2 = M * M
    m32 = (m2 - 1.0) ** 1.5
    tt0 = 1.0 + 0.5 * (gamma - 1.0) * m2
    bc = 2.0 * m32 / jnp.tan(theta) - ((0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0)
    dM = -jnp.sin(theta - mu) * M * (m2 - 1.0) * tt0
    dth = (jnp.sin(theta) * (0.5 * (gamma - 1.0) * m2 * m2 + 1.0)
           - m32 * jnp.cos(theta)) / M
    dr = r * jnp.sin(theta + mu) * bc
    dx = r * jnp.cos(theta + mu) * bc
    return dx, dr, dM, dth


def _annular_mdot_regular(r0, x0, M0, th0, r1, x1, M1, th1, gamma):
    """``_annular_mdot`` rewritten without ``(x1 - x0)/(r1 - r0)``:
    ``pi (r0 + r1) [ (ru0 + ru1)(r1 - r0) - (rv0 + rv1)(x1 - x0) ] / 2``.
    Algebraically identical; finite where a DE step starts with dr = 0."""
    ru0, rv0 = _rho_uv(M0, th0, gamma)
    ru1, rv1 = _rho_uv(M1, th1, gamma)
    return 0.5 * jnp.pi * (r0 + r1) * ((ru0 + ru1) * (r1 - r0) - (rv0 + rv1) * (x1 - x0))


def integrate_de_sigma(xD, rD, MD, thD, sigma_end, gamma, n_steps: int):
    """RK4 in the regular parameter sigma (``_de_sigma_rhs``) from D over
    ``[0, sigma_end]`` on ``n_steps`` uniform steps.

    Returns ``(x_E, r_E, M_E, theta_E, mass_DE, min_b_minus_c_after_D,
    min_dr)`` where the minima run over the nodes after D (``b - c`` at D may
    be zero on the boundary) and ``min_dr`` is the smallest radial step (a
    negative value means DE turned back toward the axis: a limiting line,
    rao1958.pdf PDF p3)."""
    h = sigma_end / n_steps

    def f(x, r, M, th):
        return _de_sigma_rhs(x, r, M, th, gamma)

    def body(carry, _):
        x, r, M, th, mass, min_bc, min_dr = carry
        k1 = f(x, r, M, th)
        k2 = f(x + 0.5 * h * k1[0], r + 0.5 * h * k1[1], M + 0.5 * h * k1[2], th + 0.5 * h * k1[3])
        k3 = f(x + 0.5 * h * k2[0], r + 0.5 * h * k2[1], M + 0.5 * h * k2[2], th + 0.5 * h * k2[3])
        k4 = f(x + h * k3[0], r + h * k3[1], M + h * k3[2], th + h * k3[3])
        xn = x + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        rn = r + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        Mn = jnp.maximum(M + h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0, 1.000001)
        thn = th + h * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]) / 6.0
        mass = mass + _annular_mdot_regular(r, x, M, th, rn, xn, Mn, thn, gamma)
        return (xn, rn, Mn, thn, mass, jnp.minimum(min_bc, _b_minus_c(Mn, thn, gamma)),
                jnp.minimum(min_dr, rn - r)), None

    big = jnp.asarray(jnp.inf, dtype=jnp.float64)
    init = (xD, rD, MD, thD, jnp.zeros_like(xD), big, big)
    (xE, rE, ME, thE, mass, min_bc, min_dr), _ = lax.scan(
        body, init, None, length=n_steps)
    return xE, rE, ME, thE, mass, min_bc, min_dr


def _boundary_state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                         n_rows: int, n_de: int, dtheta_limit: float, final_row_only: bool):
    theta_b, t, sig = z[0], z[1], z[2]
    eps = p[0]
    bd, _, reached = _bd_core(
        theta_b, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma,
        n_rows=n_rows, dtheta_limit=dtheta_limit, final_row_only=final_row_only)
    head = bd_wall_side_massflow(bd, gamma)
    i = seg
    lerp = lambda a: a[i - 1] + t * (a[i] - a[i - 1])  # noqa: E731
    xD, rD = lerp(bd.x), lerp(bd.r)
    MD = jnp.maximum(lerp(bd.M), 1.000001)
    thD = lerp(bd.theta)
    mass_bd = lerp(head)
    Re = jnp.sqrt(eps) * Rt
    xE, rE, ME, thE, mass_de, min_bc, min_dr = integrate_de_sigma(
        xD, rD, MD, thD, sig, gamma, n_de)
    L100 = target_length(Rt, eps, 100.0)
    return {
        "theta_B": theta_b, "t_D": t, "sigma_E": sig, "x_D": xD, "r_D": rD,
        "M_D": MD, "theta_D": thD, "mass_BD": mass_bd, "mass_DE": mass_de,
        "x_E": xE, "r_E": rE, "Re": Re, "M_E": ME, "theta_E": thE,
        "b_minus_c_D": _b_minus_c(MD, thD, gamma),
        "min_b_minus_c_after_D": min_bc, "min_dr": min_dr,
        "length_pct": 100.0 * xE / L100, "reached_wall": reached,
    }


def _boundary_residual_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg,
                            **kw):
    s = _boundary_state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg,
                             **kw)
    m2 = s["M_D"] * s["M_D"]
    c_D = (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0
    # b - c is scaled by c (numerical-method choice: b and c are O(10-100)
    # at nozzle Mach numbers; the scaled form has the same root and makes
    # the three residuals dimensionless, so one tolerance means the same
    # thing for each).
    return jnp.stack([
        (s["mass_DE"] - s["mass_BD"]) / s["mass_BD"],
        s["b_minus_c_D"] / c_D,
        (s["r_E"] - s["Re"]) / s["Re"],
    ])


def _boundary_root_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                        n_rows, n_de, dtheta_limit, final_row_only):
    p = jnp.asarray(p, dtype=jnp.float64)
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only}
    f = lambda z: _boundary_residual_core(  # noqa: E731
        z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    return lax.custom_root(f, jnp.asarray(z0, dtype=jnp.float64), _newton, _tangent_solve)


MINIMUM_LENGTH_OUTPUT_NAMES = ("length_pct", "x_E", "theta_B", "t_D", "x_D",
                               "theta_E", "M_E", "sigma_E")


def _boundary_outputs_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                           n_rows, n_de, dtheta_limit, final_row_only):
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only}
    p = jnp.asarray(p, dtype=jnp.float64)
    z = _boundary_root_core(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    s = _boundary_state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    return jnp.stack([s[k] for k in MINIMUM_LENGTH_OUTPUT_NAMES])


_boundary_root_jit = jax.jit(_boundary_root_core, static_argnames=_STATIC)
_boundary_outputs_jit = jax.jit(_boundary_outputs_core, static_argnames=_STATIC)


@partial(jax.jit, static_argnames=_STATIC)
def _boundary_outputs_and_jacobian_jit(p, z0, start_line, prev_row, prev_axis_idx, Rt, Rd,
                                       gamma, seg, *, n_rows, n_de, dtheta_limit,
                                       final_row_only):
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only}
    fn = lambda pp: _boundary_outputs_core(  # noqa: E731
        pp, z0, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    return fn(p), jax.jacfwd(fn)(p)


@partial(jax.jit, static_argnames=_STATIC)
def _boundary_check_jit(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, *,
                        n_rows, n_de, dtheta_limit, final_row_only):
    kw = {"n_rows": n_rows, "n_de": n_de, "dtheta_limit": dtheta_limit,
          "final_row_only": final_row_only}
    f = lambda zz: _boundary_residual_core(  # noqa: E731
        zz, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)
    state = _boundary_state_core(z, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma,
                                 seg, **kw)
    # Gradient of x_E in z, for the slope of x_E along the mass- and
    # radius-matched curve through the boundary point (boundary_limited).
    gx = jax.jacfwd(lambda zz: _boundary_state_core(
        zz, p, start_line, prev_row, prev_axis_idx, Rt, Rd, gamma, seg, **kw)["x_E"])(z)
    return f(z), jax.jacfwd(f)(z), state, gx


def make_minimum_length_fn(static: ShootingStatic):
    """``outputs(p, z0) -> MINIMUM_LENGTH_OUTPUT_NAMES`` at the boundary
    root, ``p = (epsilon,)``, with implicit (custom_root) derivatives."""
    if static.bd_interpolation != "linear":
        raise ValueError("the minimum-length boundary system implements "
                         "bd_interpolation='linear' only")
    dyn, kw = _dyn(static), _kw(static)

    def outputs(p, z0):
        return _boundary_outputs_jit(p, z0, *dyn, **kw)

    return outputs


def _sigma_from_host_de(de_nodes, gamma: float) -> float:
    """Initial guess of ``sigma_E``: trapezoidal integral of
    ``dr / (r sin(theta+mu)(b - c))`` along a host DE (valid trial, b - c >
    0 at every node)."""
    total = 0.0
    prev = None
    for n in de_nodes:
        M = max(float(n.M), 1.000001)
        mu = math.asin(1.0 / M)
        m2 = M * M
        bc = 2.0 * (m2 - 1.0) ** 1.5 / math.tan(float(n.theta)) - (
            (0.5 * (gamma + 1.0) * m2 - 2.0) * m2 + 2.0)
        g = float(n.r) * math.sin(float(n.theta) + mu) * bc
        cur = (float(n.r), 1.0 / g if g > 0.0 else math.nan)
        if prev is not None and math.isfinite(prev[1]) and math.isfinite(cur[1]):
            total += 0.5 * (prev[1] + cur[1]) * (cur[0] - prev[0])
        prev = cur
    return float(total)


@dataclass
class MinimumLengthSolution:
    """Rao's valid-region boundary point for one (epsilon, gamma): the
    shortest fixed-end nozzle whose D is still in the valid region.

    ``length_pct`` is the minimum length in percent of the 15-deg conical
    length (``variational._target_length`` convention); a fixed-end design
    exists (on the boundary-limited branch) only for ``length_pct >=``
    this value (Rao 1999, rao1999.pdf PDF p5: the boundary "indicates the
    minimum length limit of optimum nozzles designed in the valid region").
    This boundary is NOT Rao's free-exit optimum: at 15/gamma 1.4 the exit
    angle exceeds the pa = 0 transversality angle (NASA eq. 14,
    ``nasa._rao_theta_calc``) by theta_E - theta_Rao(E) = +2.0 deg (not the
    DE arc parameter ``sigma_E``; round-4 review run,
    builds/ibr53/b4/lmin_*.json), so Rice 2003 (20030067852.pdf PDF p12: no
    set-end-point solution "if the chosen length is less than the Rao nozzle
    length") is only a qualitative precedent, not this limit.
    ``d_outputs_d_epsilon`` are implicit derivatives of the converged
    boundary system."""

    epsilon: float
    converged: bool
    z: np.ndarray                       # (theta_B [rad], t_D, sigma_E)
    residual: np.ndarray
    outputs: dict[str, float]
    d_outputs_d_epsilon: dict[str, float]
    segment: int
    inside_theta_b_window: bool
    inside_segment: bool
    min_b_minus_c_after_D: float
    min_dr: float
    jacobian_condition: float
    final_row_model: bool
    reseeds: int
    seed_theta_B: float
    theta_b_window: dict
    static: Any = None
    # Slopes along the 1-D curve {R_mass = 0, r_E = Re} through the boundary
    # point, per rad of theta_B: x_E (``x_E_slope``) and b - c at D
    # (``b_minus_c_D_slope``).  ``b_minus_c_D_slope < 0`` puts the valid
    # side (b - c > 0) at smaller theta_B; ``x_E_slope < 0`` means x_E is
    # still decreasing when the branch reaches the boundary, i.e. the
    # minimum length is boundary-limited (measured in all 13 gamma-1.4
    # typed cells, Opus A round 3), so ``length_pct`` is the minimum.
    # Otherwise the minimum is an interior fold below this value and
    # ``length_pct`` is only a sufficient bound.
    x_E_slope: float = math.nan
    b_minus_c_D_slope: float = math.nan
    # Linear epsilon step to the edge of D's BD segment or of the kernel row
    # window (same rule as ``ShootingSensitivity.topology_margin_p``): the
    # derivatives describe one smooth branch of the discrete model.
    topology_margin_epsilon: dict | None = None

    @property
    def boundary_limited(self) -> bool:
        return bool(self.x_E_slope < 0.0 and self.b_minus_c_D_slope < 0.0)

    @property
    def length_pct(self) -> float:
        return self.outputs["length_pct"]

    @property
    def derivatives_valid(self) -> bool:
        """Converged boundary root inside the kernel row window and D's BD
        segment, with DE advancing in radius after D (no limiting line)."""
        return bool(self.converged and self.inside_theta_b_window
                    and self.inside_segment and self.min_b_minus_c_after_D > 0.0
                    and self.min_dr > 0.0)


def solve_minimum_length(kernel, topology, *, epsilon: float, Rt: float, Rd: float,
                         gamma: float,
                         dtheta_limit: float = DEFAULT_KERNEL_DTHETA_LIMIT_RAD,
                         n_de: int = DEFAULT_DE_STEPS,
                         max_reseed: int = 4,
                         residual_tol: float = ROOT_RESIDUAL_TOL) -> MinimumLengthSolution:
    """Solve ``[R_mass, b - c at D, (r_E - Re)/Re] = 0`` for
    ``z = (theta_B, t_D, sigma_E)`` (R3-P3 (2)).

    ``kernel``/``topology`` are any valid host fixed-end topology near the
    boundary (e.g. the last valid probe of a ``FixedEndLengthInfeasible``
    verdict); they seed theta_B, D's BD segment and ``sigma_E``.  The DE is
    integrated in the regular parameter sigma (``integrate_de_sigma``), so
    the boundary point, where the r-parametrised DE is singular at D, is a
    regular root.  When the root leaves the kernel row window or D's
    segment, the final-row model and/or the segment are re-seeded at the
    current iterate (at most ``max_reseed`` times).  ``residual_tol``
    (numerical-method choice) is the max-abs residual for ``converged``; the
    Newton iteration itself stops at ``NEWTON_RESIDUAL_TOL``.
    """
    static, z_host = static_from_host(kernel, topology, Rt=Rt, Rd=Rd, gamma=gamma,
                                      dtheta_limit=dtheta_limit, n_de=n_de)
    sigma0 = _sigma_from_host_de(list(getattr(topology, "DE", ()) or ()), gamma)
    if not (math.isfinite(sigma0) and sigma0 > 0.0):
        raise ValueError("could not seed sigma_E from the host DE")
    p = jnp.asarray([float(epsilon)], dtype=jnp.float64)
    z = np.array([z_host[0], z_host[1], sigma0], dtype=float)
    reseeds = 0
    window = {}
    while True:
        dyn, kw = _dyn(static), _kw(static)
        # np.array (a writable copy): np.asarray of a JAX array is a
        # read-only view, and the segment re-seed below writes z[1] in place
        # (round-4 review run: nasa_visible_kliegel_levine at 15/L70 failed
        # with "assignment destination is read-only").
        z = np.array(_boundary_root_jit(p, jnp.asarray(z), *dyn, **kw), dtype=float)
        window = theta_b_row_window(static, float(z[0]))
        inside_w = bool(window.get("available")
                        and window["lower_rad"] < z[0] <= window["upper_rad"])
        inside_s = bool(0.0 < z[1] < 1.0)
        if (inside_w and inside_s) or reseeds >= max_reseed or not np.all(np.isfinite(z)):
            break
        reseeds += 1
        if not inside_s:
            step = 1 if z[1] >= 1.0 else -1
            seg = int(static.seg) + step
            if not 1 <= seg < static.start_line.x.shape[0] + static.n_rows:
                break
            static = static._replace(seg=seg)
            z[1] = z[1] - step
        if not inside_w:
            full = static._replace(prev_row=None, prev_axis_idx=-1)
            prev = _final_row_parent(full, float(z[0]))
            static = (full if prev is None else
                      full._replace(prev_row=prev[0], prev_axis_idx=int(prev[1])))
    dyn, kw = _dyn(static), _kw(static)
    res, J, state, gx = _boundary_check_jit(jnp.asarray(z), p, *dyn, **kw)
    res = np.asarray(res, dtype=float)
    J = np.asarray(J, dtype=float)
    gx = np.asarray(gx, dtype=float)
    # Tangent of {R_mass = 0, R_r = 0} (rows 0 and 2 of J), oriented to
    # increasing theta_B.
    tangent = np.cross(J[0], J[2])
    if tangent[0] != 0.0 and np.all(np.isfinite(tangent)):
        tangent = tangent / tangent[0]
        x_slope = float(gx @ tangent)
        bc_slope = float(J[1] @ tangent)
    else:
        x_slope = bc_slope = math.nan
    out, jac = _boundary_outputs_and_jacobian_jit(p, jnp.asarray(z), *dyn, **kw)
    out = np.asarray(out, dtype=float)
    jac = np.asarray(jac, dtype=float)
    try:
        cond = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        cond = math.inf
    window = theta_b_row_window(static, float(z[0]))
    inside_w = bool(window.get("available")
                    and window["lower_rad"] < z[0] <= window["upper_rad"])
    i_th = MINIMUM_LENGTH_OUTPUT_NAMES.index("theta_B")
    i_t = MINIMUM_LENGTH_OUTPUT_NAMES.index("t_D")
    margin = _topology_margins(
        z[:2], np.array([[jac[i_th, 0], 0.0], [jac[i_t, 0], 0.0]]), window)["epsilon"]
    return MinimumLengthSolution(
        epsilon=float(epsilon),
        converged=bool(np.all(np.isfinite(res)) and np.max(np.abs(res)) <= residual_tol),
        z=z, residual=res,
        outputs={k: float(v) for k, v in zip(MINIMUM_LENGTH_OUTPUT_NAMES, out)},
        d_outputs_d_epsilon={k: float(jac[j, 0])
                             for j, k in enumerate(MINIMUM_LENGTH_OUTPUT_NAMES)},
        segment=int(static.seg), inside_theta_b_window=inside_w,
        inside_segment=bool(0.0 < z[1] < 1.0),
        min_b_minus_c_after_D=float(state["min_b_minus_c_after_D"]),
        min_dr=float(state["min_dr"]), jacobian_condition=cond,
        final_row_model=bool(static.prev_row is not None), reseeds=reseeds,
        seed_theta_B=float(z_host[0]), theta_b_window=window, static=static,
        x_E_slope=x_slope, b_minus_c_D_slope=bc_slope,
        topology_margin_epsilon=margin,
    )


__all__ = [
    "DEFAULT_DE_STEPS",
    "OUTPUT_NAMES",
    "ShootingSensitivity",
    "ShootingStatic",
    "BOUNDARY_MIN_DISTANCE_RAD",
    "FINAL_ROW_PARITY_TOL",
    "FOLD_MIN_DISTANCE_RAD",
    "N_ROWS_BUCKET",
    "ROOT_RESIDUAL_TOL",
    "bd_cumulative_massflow",
    "bd_wall_side_massflow",
    "integrate_de",
    "MINIMUM_LENGTH_OUTPUT_NAMES",
    "MinimumLengthSolution",
    "integrate_de_sigma",
    "make_minimum_length_fn",
    "make_outputs_fn",
    "make_root_fn",
    "solve_minimum_length",
    "shooting_residual",
    "solve_shooting",
    "static_from_host",
    "target_length",
    "theta_b_row_window",
]
