"""
raosim.jax.api — public entry points for the JAX backend.

Two layers, one boundary (JAX_DIFFERENTIABLE_PLAN.md §2): the NumPy shell
in ``rao_variational.solve_rao_bvp`` keeps owning seeding, kernel
construction, reliability gating, diagnostics, and output assembly.  This
module owns only the *inner least-squares solve* — Optimistix
Levenberg–Marquardt with the exact autodiff Jacobian of the assembled
residual (``raosim.jax.assembly``), replacing scipy's finite-difference
``least_squares``.

Bound handling: scipy's trust-region-reflective supports box bounds
natively; Optimistix LM does not.  We reparametrise through a smooth
bijection ``u = lo + (hi - lo) * sigmoid(z)`` so every iterate is strictly
inside the box (this matters: ``kernel_d_fraction``'s 0.7 cap is the
Option-2 valid-region workaround and must hold during iteration, not just
at the end).  The seed is nudged a relative ``SEED_NUDGE`` into the
interior so no ``z`` starts at ±inf; convergence is judged on the
*residual*, which is reparametrisation-invariant.

``solve_rao_bvp_jax(config)`` is sugar for
``solve_rao_bvp(replace(config, solver_backend="jax"))`` and returns the
identical ``RaoSolution`` structure (same reliability ladder, same
diagnostics), so export/plotting/CLI consumers are unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import lrekit.numerics.jax  # noqa: F401  -- enables x64
import jax
import jax.numpy as jnp
import optimistix as optx

from lrekit.numerics.jax import assembly

#: Relative interior nudge applied to seed components sitting on a bound.
SEED_NUDGE = 1e-3

#: LM tolerances (JAX_DIFFERENTIABLE_PLAN.md §4.4).
LM_RTOL = 1e-8
LM_ATOL = 1e-10


def _logit(p):
    return jnp.log(p) - jnp.log1p(-p)


def least_squares_jax(
    config,
    u0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_steps: int | None = None,
    physics_weight: float | None = None,
):
    """
    Solve the assembled Rao BVP residual with Optimistix LM + exact Jacobian.

    Drop-in for the scipy ``least_squares`` call inside ``solve_rao_bvp``:
    returns an object with ``x`` (np.ndarray, strictly inside the bounds),
    ``success``, ``message``, ``cost``, ``nfev`` (LM steps), and
    ``max_abs_residual``.

    ``config`` must already carry ``kernel_bd`` (the solve-time config).
    """
    sp = assembly.params_from_config(config, physics_weight=physics_weight)
    residual = assembly.make_residual(sp)
    full_u0 = np.asarray(u0, dtype=float)
    if getattr(config, "exact_d_attachment", False):
        from lrekit.components.nozzle.solvers.variational import _exact_d_free_indices

        free = _exact_d_free_indices(config, full_u0.size)
        free_jax = jnp.asarray(free)
        full_residual = residual

        def expand(reduced):
            return assembly.expand_exact_d_unknowns(
                reduced, full_u0, sp, free_jax,
            )

        def residual(reduced):
            return full_residual(expand(reduced))

        u0 = full_u0[free]
        lower = np.asarray(lower)[free]
        upper = np.asarray(upper)[free]
    else:
        expand = lambda vector: vector

    lo = jnp.asarray(np.asarray(lower, dtype=float))
    hi = jnp.asarray(np.asarray(upper, dtype=float))
    span = hi - lo

    frac0 = (jnp.asarray(np.asarray(u0, dtype=float)) - lo) / span
    frac0 = jnp.clip(frac0, SEED_NUDGE, 1.0 - SEED_NUDGE)
    z0 = _logit(frac0)

    # Constraint-weight continuation (RaoSolverConfig.jax_constraint_weight_
    # ladder): mass/length and the endpoint pins are single residual
    # elements vs O(n) physics elements; plain LM sacrifices them at a
    # stall.  Re-solve with those elements up-weighted along the ladder,
    # reusing each solution as the next seed.  The returned/reported
    # residual is always the UNWEIGHTED one, so max_scaled and the
    # reliability gates stay directly comparable across backends.
    ladder = getattr(config, "jax_constraint_weight_ladder", None) or (1.0,)
    n_res = int(np.asarray(residual(jnp.asarray(np.asarray(u0, dtype=float)))).size)
    cids = assembly.constraint_indices(sp)

    steps = int(max_steps if max_steps is not None else max(config.max_nfev, 256))
    solver = optx.LevenbergMarquardt(rtol=LM_RTOL, atol=LM_ATOL)

    # IBR-53 F6: ONE objective object per solve, with the rung weights
    # passed as the dynamic ``args``.  ``optx.least_squares`` is an
    # ``eqx.filter_jit`` keyed on ``fn`` (static), so the former per-rung
    # closure (weights baked in as constants) recompiled the whole LM once
    # per ladder rung -- four compiles per solve with the default ladder.
    # Now the rungs reuse the first compile.
    def fn(zz, wj):
        u = lo + span * jax.nn.sigmoid(zz)
        return wj * residual(u)

    z = z0
    converged = False
    n_steps = 0
    for W in ladder:
        wvec = np.ones(n_res)
        if cids:
            wvec[cids] = float(W)
        wj = jnp.asarray(wvec)

        sol = optx.least_squares(
            fn, solver, z, args=wj, max_steps=steps, throw=False,
        )
        z = sol.value
        converged = bool(sol.result == optx.RESULTS.successful)
        n_steps += int(sol.stats.get("num_steps", 0))

    u_star = np.asarray(lo + span * jax.nn.sigmoid(z), dtype=float)
    r_star = np.asarray(residual(jnp.asarray(u_star)), dtype=float)
    full_star = np.asarray(expand(jnp.asarray(u_star)), dtype=float)
    if getattr(config, "exact_exit_attachment", False):
        from lrekit.components.nozzle.solvers.variational import _require_exact_exit_domain

        _require_exact_exit_domain(full_star, config)
    return SimpleNamespace(
        x=full_star,
        success=converged,
        message=(
            f"optimistix LevenbergMarquardt converged in {n_steps} steps"
            if converged else
            f"optimistix LevenbergMarquardt stopped without meeting "
            f"rtol/atol after {n_steps} steps (max_steps={steps})"
        ),
        cost=float(0.5 * float(np.dot(r_star, r_star))),
        nfev=n_steps,
        max_abs_residual=float(np.max(np.abs(r_star))) if r_star.size else 0.0,
        backend="jax",
    )


def solve_rao_bvp_jax(config):
    """Differentiable-backend Rao BVP solve; returns a ``RaoSolution``.

    Identical shell to the NumPy path — only the inner least-squares step
    runs under JAX (exact ``jacfwd`` Jacobians inside Optimistix LM).
    """
    from lrekit.components.nozzle.solvers.variational import solve_rao_bvp

    return solve_rao_bvp(replace(config, solver_backend="jax"))


# --------------------------------------------------------------------------- #
# J6 — gradient API                                                            #
# --------------------------------------------------------------------------- #
def rao_sensitivities(config, *, solution=None):
    """Exact gradients of Cf w.r.t. the solved unknowns (J6 v1).

    Thin re-export of :func:`raosim.jax.sensitivities.rao_sensitivities`
    — see that module's docstring for the v1 scope (node tolerance
    fields, explicit design partials at fixed u*, Jacobian
    conditioning) and the v2 deferrals (IFT design totals, wall-node
    map, Hessian).
    """
    from lrekit.numerics.jax.sensitivities import rao_sensitivities as _impl

    return _impl(config, solution=solution)


__all__ = ["least_squares_jax", "solve_rao_bvp_jax", "rao_sensitivities",
           "SEED_NUDGE", "LM_RTOL", "LM_ATOL"]
