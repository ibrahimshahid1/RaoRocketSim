"""Rao/MOC variational BVP contour provider for the engine MDO (IBR-53 W6).

Owner direction (2026-12-13): the fixed-end Rao/MOC variational BVP
(``lrekit.components.nozzle.solvers.variational.solve_rao_bvp``) becomes the
nozzle design authority inside the MDO, replacing the SP-125 TOP chart plus
quadratic Bezier.  The chart covers only eps 5-50, so this provider is what
makes eps < 5 reachable.

How the host solver reaches the JAX engine
------------------------------------------
``solve_engine`` evaluates the contour once, after the outer (Rt, mdot) root
(engine.py), and the NLP jit-compiles four programs around it: objective,
constraints, ``grad`` and ``jacrev``.  The host BVP is wrapped as follows.

* The primal is a ``jax.pure_callback`` that returns the NONDIMENSIONAL
  divergent stations ``(x/Rt, r/Rt)`` for one ``(eps, gamma)``.  The solved
  wall is Rt scale-invariant (measured 3.0e-10 Rt between Rt 0.02 and 0.05,
  builds/ibr53/r2/w1/scale_warm.json), so the host always solves at
  ``RT_CANONICAL`` and the JAX side multiplies by the traced ``Rt``; d/dRt is
  therefore exact and needs no solver call.
* The derivative is a ``jax.custom_vjp``.  Its backward pass makes a second
  callback that returns the station Jacobian with respect to ``(eps, gamma)``
  and contracts it with the cotangent.  The Jacobian is computed LAZILY, only
  when a derivative is requested, so rejected SLSQP trial points cost one
  solve and no derivative solves.
* A host memo keyed on the quantised ``(eps, gamma)`` plus the static request
  gives one BVP solve per distinct design across the four compiled programs
  and the post-solve re-evaluation.  Warm starts use the nearest cached
  design's theta_B (plus the first-order predictor once its Jacobian exists)
  and its D-walk branch label.
* Solves run in a recycled subprocess worker by default, so the solver's
  memory growth (handoff: 1.6 -> 3.5 GB over a solve sequence) cannot
  accumulate in the long-running MDO process.

No silent fallback
------------------
A request that cannot produce an admissible Rao contour returns a TYPED
infeasible outcome (``ContourOutcomeReason``) with a finite straight-cone
shape carrier.  The TOP chart is never substituted.  A derivative that cannot
be formed (topology change on both FD sides, failed FD solve) is returned as
NaN, so the NLP's existing guarded derivative path (central differences of
the primal) takes over and counts it; it is also counted in the provider
statistics under ``RAO_DERIVATIVE_UNAVAILABLE``.

Backend
-------
``WALL_STATIONS_BACKEND`` names the station backend by an explicit module
constant, never by a try/except import.  Since IBR-53 round 2 (M7, after the
solver track's S7) the only backend is the solver track's public
``wall_stations`` API: the primal is
``solve_rao_wall_stations(request(derivatives=()), warm=RaoWarmState)``
(stations, topology signature, admissibility verdict and diagnostics), and
the lazy Jacobian is ``wall_station_derivatives(base, names)`` (central
differences of warm-started re-solves, the second-order one-sided stencil
across a topology change, cold retries; ``derivative_basis =
"fd_resolve"``).  The provider keeps only the memo, the warm continuation,
the worker and the JAX boundary; it has no sampler, topology guard or
stencil of its own.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Mapping

import numpy as np

import lrekit.numerics.jax  # noqa: F401 -- configure JAX x64 before array creation
import jax
import jax.numpy as jnp

from lrekit.components.nozzle.solvers import wall_stations as _ws
from lrekit.components.nozzle.solvers.variational import (
    BD_INTERPOLATION_MODES,
    ContourReliability,
)
from lrekit.optimization.grid import GridTopology, assemble_station_grid
from lrekit.optimization.nozzle import (
    RAO_BVP_MODEL_CODE,
    RAO_BVP_PROVIDER_ID,
    ContourOutcome,
    ContourOutcomeReason,
)
from lrekit.optimization.schema import MissionSpec, VariableSpec

Array = jnp.ndarray

# --------------------------------------------------------------------------- #
# Constants (class stated for each)                                           #
# --------------------------------------------------------------------------- #
#: Numerical-method choice: the station backend.  "wall_stations" is the
#: solver track's public API (IBR-53 S7): solve_rao_wall_stations for the
#: primal, wall_station_derivatives for the lazy Jacobian.  The round-1
#: interim backend (a direct solve_rao_bvp call with the provider's own
#: sampler and FD) was removed in round 2 (M7); its stations were
#: bit-identical to this backend's (max |dr|/Rt 4.4e-16 at eps 4.524, 5, 6,
#: builds/ibr53/r2/mdo/ws_probe.json).  Switched only by editing this
#: constant, never by a try/except import.
WALL_STATIONS_BACKENDS = ("wall_stations",)
WALL_STATIONS_BACKEND = "wall_stations"
if WALL_STATIONS_BACKEND not in WALL_STATIONS_BACKENDS:
    raise RuntimeError(f"unknown WALL_STATIONS_BACKEND {WALL_STATIONS_BACKEND!r}")

#: Single source of truth (IBR-53 M7): the canonical throat radius, the
#: resolution profiles, the provider domain and the fd_resolve steps are the
#: solver track's wall_stations constants, imported, never copied.  Round 1
#: kept a local profile copy that lacked kernel_seed_abs_tol 1e-8 /
#: kernel_seed_max_iter 16, which biased the warm-started d(theta_B)/deps by
#: 0.19 % at eps 4.524 (IBR-53 round-2 lead check,
#: builds/ibr53/r2/lead_r2/prov_tol_check.json).  Classes and evidence are
#: recorded at the definitions in wall_stations.py:
#:   RT_CANONICAL (numerical-method choice; wall Rt-invariant to 3e-10 Rt),
#:   RESOLUTION_PROFILES prod12/24/36 (numerical-method choice; pa_over_p0 0,
#:   i.e. the vacuum-optimum Rao contour, so the wall does not depend on Pc),
#:   PROVIDER_EPSILON_DOMAIN / PROVIDER_GAMMA_DOMAIN (evidence-bounded
#:   numerical-method choices), FD_STEPS (numerical-method choice, measured).
RT_CANONICAL = _ws.RT_CANONICAL
RESOLUTION_PROFILES: Mapping[str, Mapping[str, Any]] = _ws.RESOLUTION_PROFILES
PROVIDER_EPS_DOMAIN = _ws.PROVIDER_EPSILON_DOMAIN
PROVIDER_GAMMA_DOMAIN = _ws.PROVIDER_GAMMA_DOMAIN
FD_STEPS = _ws.FD_STEPS
#: Derived from FD_STEPS (kept as names for the statistics and reports).
FD_REL_STEP_EPS = float(FD_STEPS["epsilon"][1])
FD_STEP_GAMMA = float(FD_STEPS["gamma"][1])
if FD_STEPS["epsilon"][0] != "relative" or FD_STEPS["gamma"][0] != "absolute":
    raise RuntimeError("wall_stations.FD_STEPS kinds changed; update the provider")
#: Numerical-method choice: relative quantum of the memo key.  Far below any
#: step the NLP derivative fallback takes (>= ~1e-6 relative) and far above
#: the float64 roundoff of the unit-box affine map (~1e-15), so the jitted
#: programs and the eager post-solve evaluation hit the same entry.
KEY_REL_QUANTUM = 1.0e-11
#: Numerical-method choice: host memo size (LRU).
MEMO_MAX_ENTRIES = 256
#: Numerical-method choice: worker recycling.  Bounds the solver's in-process
#: memory growth (handoff: 1.6 -> 3.5 GB over a sequence of solves).
WORKER_MAX_SOLVES = 25
WORKER_MAX_RSS_GB = 3.0

#: Numerical-method choice: source of the L >= L_min(eps; gamma) row (slot 2
#: of chart_domain_violation, IBR-53 W4/M3).  "wall_stations.rao_minimum_length"
#: is the solver track's S4 valid-region minimum length (rao1999.pdf PDF p5;
#: SP-8120 19770009165.pdf PDF p30) with its implicit d/d(eps); "placeholder"
#: is the inactive row -L%.  Switched only by editing this constant.
MINIMUM_LENGTH_SOURCES = ("placeholder", "wall_stations.rao_minimum_length")
MINIMUM_LENGTH_SOURCE = "wall_stations.rao_minimum_length"
if MINIMUM_LENGTH_SOURCE not in MINIMUM_LENGTH_SOURCES:
    raise RuntimeError(f"unknown MINIMUM_LENGTH_SOURCE {MINIMUM_LENGTH_SOURCE!r}")
#: Numerical-method choice: eps nodes of the L_min table.  One S4 call costs
#: ~61 s on the reference Mac (builds/ibr53/r2/mdo/lmin_probe.json), 5-10x a
#: warm BVP primal, so the row is the cubic Hermite interpolant of L_min
#: through these nodes with the solver's implicit slopes dL_min/deps at each
#: node (C1, exact at the nodes; its eps derivative is the interpolant's
#: own).  Nodes are computed lazily, two per bracket; spacing ratio ~1.5
#: over the provider domain.  Measured against direct S4 solves at gamma
#: 1.24 (builds/ibr53/r2/mdo/lmin_verify.json): value error 1.3e-4 / 8.9e-5
#: relative, slope error 5.3 % / 4.8 % at eps 4.524 / 6.5.
MINIMUM_LENGTH_EPS_NODES = (3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0, 50.0)
#: Numerical-method choice (IBR-53 M9): gamma nodes of the 2-D L_min table
#: used when gamma is a design-dependent property (gamma_derivative True).
#: They span the provider gamma domain at a uniform 0.05 spacing; L_min is
#: smooth in gamma over it (S4 boundary roots exist at every node).  The
#: table is the tensor-product cubic Hermite in (eps, gamma) with node
#: values, the solver's implicit dL/deps and its central-difference dL/dgamma
#: (wall_stations.LMIN_GAMMA_STEP).
MINIMUM_LENGTH_GAMMA_NODES = (1.20, 1.25, 1.30, 1.35, 1.40)
#: Numerical-method choice (IBR-53 M9): the cross derivative d2L/(deps
#: dgamma) at every 2-D node is ZERO ("zero twist").  Bicubic Hermite
#: patches are C1 across shared edges whenever adjacent patches use the same
#: node data, which a globally fixed twist (here 0) guarantees; an FD twist
#: would cost four more S4 boundary roots per node for a second-order term.
MINIMUM_LENGTH_TWIST = 0.0
#: Format tag of the optional L_min node cache file (lmin_cache_path).
LMIN_CACHE_FORMAT = "lrekit.rao_bvp_provider.lmin_cache.v1"

#: Derived from the solver's ContourReliability ladder (variational.py, the
#: reliability assignment after the gate report): a contour is PROMOTED when
#: its reliability is rao_variational_residual_solved or any level above it
#: (bvp, moc, valid-region, thrust-sanity and shooting gates all pass).
#: geometric_approximation and moc_compatible are not promoted.
_RELIABILITY_LADDER = tuple(level.value for level in ContourReliability)
PROMOTED_RELIABILITIES = _RELIABILITY_LADDER[
    _RELIABILITY_LADDER.index(
        ContourReliability.RAO_VARIATIONAL_RESIDUAL_SOLVED.value
    ):
]
#: IBR-53 M10: 'report' (default) records the final contour's reliability;
#: 'require_promoted' makes an unpromoted contour a typed infeasible outcome
#: (RAO_NOT_PROMOTED).
RELIABILITY_POLICIES = ("report", "require_promoted")

#: IBR-53 M11: whether the solver offers the Rao 1999 DEF family through
#: wall_stations: a mirror of the solver module's own published gate
#: (False until the owner confirms the DEF closures); never inferred from a
#: try/except import.  The provider reads it AT CALL TIME together with
#: wall_stations.DEF_FAMILY_AVAILABLE (:func:`def_family_available`), so a
#: test or a scratch demonstration must set both.
DEF_FAMILY_AVAILABLE = bool(_ws.DEF_FAMILY_AVAILABLE)

#: Reason codes carried in the host result (aliases of ContourOutcomeReason).
_STATUS_TO_REASON = {
    "ok": ContourOutcomeReason.AVAILABLE,
    "minimum_length": ContourOutcomeReason.RAO_MINIMUM_LENGTH,
    "invalid_region": ContourOutcomeReason.RAO_MINIMUM_LENGTH,
    "seed_unresolved": ContourOutcomeReason.RAO_SEED_UNRESOLVED,
    "endpoint_mismatch": ContourOutcomeReason.RAO_SOLVE_FAILED,
    "solve_failed": ContourOutcomeReason.RAO_SOLVE_FAILED,
    "not_admissible": ContourOutcomeReason.RAO_SOLVE_FAILED,
    "outside_domain": ContourOutcomeReason.OUTSIDE_PROVIDER_DOMAIN,
    "def_refused": ContourOutcomeReason.RAO_DEF_UNAVAILABLE,
    "not_promoted": ContourOutcomeReason.RAO_NOT_PROMOTED,
    # IBR-53 M11.  'valid_region' is the solver's answer to a DEF request
    # whose design needs no jump ("use family valid"); the 'def' policy
    # always re-requests such a design as 'valid', so it is final only when
    # the solver contradicts itself (see 'family_inconsistent').  It is
    # typed as a solver failure explicitly, never through a default.
    "valid_region": ContourOutcomeReason.RAO_SOLVE_FAILED,
    # The valid family answered below-minimum-length and the DEF family
    # answered valid-region for the same design (or the reverse): the two
    # boundaries disagree, so neither contour is accepted.
    "family_inconsistent": ContourOutcomeReason.RAO_SOLVE_FAILED,
    # A DEF contour whose short-nozzle Cf multiplier cannot be formed
    # (cf_vac_cde or cf_vac_boundary missing): the DEF thrust loss cannot
    # be priced, so the contour is refused rather than accepted at
    # multiplier 1 (that would overstate thrust).
    "def_cf_unavailable": ContourOutcomeReason.RAO_DEF_UNAVAILABLE,
}

SHORT_NOZZLE_POLICIES = ("constrain", "def")
WORKER_MODES = ("subprocess", "inprocess")
#: IBR-53 M13: the solver's BD interpolation rules for the D placement
#: (variational.BD_INTERPOLATION_MODES; 'linear' is the solver default and
#: the provider default; 'c1' is the cubic Hermite in BD arc length, S5/S9).
#: Imported, not copied.
BD_INTERPOLATIONS = tuple(BD_INTERPOLATION_MODES)
#: Numerical-method choice (IBR-53 M14): at most this many non-ok primal
#: solves are recorded verbatim in the provider statistics
#: (``failed_solves``: eps, gamma, family, status, detail); further failures
#: are only counted (``failed_solves_total``).  Bounds the report size of a
#: long run; 20 covers every failure of the round-2 W7 runs (F4s1: 2).
FAILED_SOLVE_LOG_MAX = 20


def def_family_available() -> bool:
    """True when BOTH the provider mirror and the solver's published gate
    (wall_stations.DEF_FAMILY_AVAILABLE) are set, read at call time.

    In subprocess-worker mode the worker process imports wall_stations
    afresh, so the solver verdict for a DEF request is the worker's own
    gate; a parent-only override yields typed 'def_refused' answers, never a
    silent substitution.
    """

    return bool(DEF_FAMILY_AVAILABLE) and bool(_ws.DEF_FAMILY_AVAILABLE)


# --------------------------------------------------------------------------- #
# Host side (runs in the worker or in-process)                                #
# --------------------------------------------------------------------------- #
def _in_domain(eps: float, gamma: float) -> bool:
    return (PROVIDER_EPS_DOMAIN[0] <= eps <= PROVIDER_EPS_DOMAIN[1]
            and PROVIDER_GAMMA_DOMAIN[0] <= gamma <= PROVIDER_GAMMA_DOMAIN[1])


def _wall_request(request: Mapping[str, Any]) -> "_ws.RaoWallRequest":
    """The wall_stations request of a provider request (no derivatives:
    the provider forms its Jacobian lazily with wall_station_derivatives)."""

    return _ws.RaoWallRequest(
        epsilon=float(request["epsilon"]),
        gamma=float(request["gamma"]),
        length_pct=float(request["length_pct"]),
        ru_over_rt=float(request["ru_over_rt"]),
        rd_over_rt=float(request["rd_over_rt"]),
        n_arc=int(request["n_arc"]),
        n_bell=int(request["n_bell"]),
        resolution=str(request["resolution"]),
        derivatives=(),
        bd_interpolation=str(request.get("bd_interpolation", "linear")),
        family=str(request.get("family", "valid")),
    )


def _finite_positive(value: Any) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0.0


def _plain(mapping: Mapping[str, Any] | None) -> dict:
    """JSON/pickle-friendly copy of a diagnostics mapping (scalars kept)."""

    out: dict[str, Any] = {}
    for key, value in dict(mapping or {}).items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            out[str(key)] = value
        elif isinstance(value, (np.floating, np.integer, np.bool_)):
            out[str(key)] = value.item()
        else:
            out[str(key)] = str(value)
    return out


def _summarise_answer(answer: "_ws.RaoWallStations") -> dict:
    """Plain dict of a wall_stations answer, with the provider status.

    ``status`` is the answer's status except that an ok but NOT admissible
    answer (wall_stations.ADMISSIBILITY_CRITERIA) becomes ``not_admissible``
    (RAO_SOLVE_FAILED).  The answer object itself is kept under ``answer``
    for the lazy Jacobian (wall_station_derivatives needs the base answer).
    """

    status = str(answer.status)
    message = str(answer.detail or "")
    is_def = str(answer.family) == _ws.FAMILY_DEF
    if status == "ok" and not answer.admissible:
        status = "not_admissible"
        message = ("solved contour failed admissibility: "
                   + ", ".join(answer.admissibility_failures))
    if status == "ok" and is_def and not (
        _finite_positive(answer.cf_vac_cde)
        and _finite_positive(answer.cf_vac_boundary)
    ):
        # IBR-53 M11: a DEF contour is accepted only with its Cf multiplier
        # cf_vac_cde / cf_vac_boundary (Rao 1999 PDF p5-6: the DEF nozzle
        # carries a thrust loss against the boundary nozzle).
        status = "def_cf_unavailable"
        message = (f"DEF contour without a Cf multiplier: cf_vac_cde "
                   f"{answer.cf_vac_cde!r}, cf_vac_boundary "
                   f"{answer.cf_vac_boundary!r} "
                   f"({dict(answer.def_jump).get('boundary_detail', '')})")
    out: dict[str, Any] = {
        "status": status,
        "wall_status": str(answer.status),
        "message": message[:400],
        "model_identity": str(answer.model_identity),
        "n_host_solves": int(answer.n_host_solves),
        "answer": answer if answer.ok else None,
        "family": str(answer.family),
    }
    if answer.ok and is_def:
        out["cf_vac_boundary"] = (None if answer.cf_vac_boundary is None
                                  else float(answer.cf_vac_boundary))
        out["def_jump"] = _plain(answer.def_jump)
    if answer.ok:
        warm = answer.warm_state
        out.update(
            x_over_rt=np.asarray(answer.x_over_rt, dtype=np.float64),
            r_over_rt=np.asarray(answer.r_over_rt, dtype=np.float64),
            theta_B_rad=float(answer.theta_B_rad),
            theta_E_rad=float(answer.theta_E_rad),
            theta_max_rad=float(answer.theta_max_rad),
            label=(None if warm is None or warm.d_walk_branch_label is None
                   else int(warm.d_walk_branch_label)),
            topology_signature=tuple(int(v) for v in answer.topology_signature),
            admissible=bool(answer.admissible),
            admissibility_failures=tuple(answer.admissibility_failures),
            rao_valid=bool(answer.rao_valid),
            reliability=str(answer.reliability),
            gates={str(k): bool(v) for k, v in dict(answer.gates).items()},
            internal_shock=_plain(answer.internal_shock),
            cf_vac_cde=(None if answer.cf_vac_cde is None
                        else float(answer.cf_vac_cde)),
            b_minus_c_D=float(answer.b_minus_c_D),
            end_mismatch_over_rt=tuple(
                float(v) for v in answer.end_mismatch_over_rt
            ),
        )
    return out


def host_solve(request: Mapping[str, Any],
               warm: "_ws.RaoWarmState | None" = None) -> dict:
    """One wall_stations primal solve -> plain picklable dict.

    ``status`` is a wall_stations status (ok, minimum_length,
    invalid_region, seed_unresolved, endpoint_mismatch, solve_failed,
    outside_domain, def_refused) or ``not_admissible``; only ``ok`` stations
    are accepted.  A request outside the provider domain is refused before
    a RaoWallRequest is built (that constructor rejects eps <= 1).
    """

    t0 = time.perf_counter()
    eps = float(request["epsilon"])
    gamma = float(request["gamma"])
    out: dict[str, Any] = {"status": "solve_failed", "message": "",
                           "solve_s": 0.0, "warm_used": warm is not None,
                           "answer": None}
    if not _in_domain(eps, gamma):
        out.update(status="outside_domain", message=(
            f"(eps={eps:.6g}, gamma={gamma:.6g}) is outside the provider "
            f"domain eps {PROVIDER_EPS_DOMAIN}, gamma {PROVIDER_GAMMA_DOMAIN}"
        ))
        return out
    answer = _ws.solve_rao_wall_stations(_wall_request(request), warm=warm)
    out.update(_summarise_answer(answer))
    out["solve_s"] = time.perf_counter() - t0
    return out


def host_derivatives(answer: "_ws.RaoWallStations",
                     names: tuple[str, ...]) -> dict:
    """wall_station_derivatives of a solved base answer -> plain dict.

    Also returns the merged warm state (its d_theta_B_d_p is the first-order
    predictor of the next warm start).
    """

    t0 = time.perf_counter()
    deriv = _ws.wall_station_derivatives(answer, tuple(names))
    merged = _ws.merge_wall_station_derivatives(answer, deriv)
    # IBR-53 M11 / S12 (additive solver fields, read with getattr): the
    # fd_resolve derivatives of the 2-D vacuum Cf (both families) and of the
    # boundary-nozzle Cf (DEF only), per unit parameter in ``names`` order.
    # Absent (older solver) or NaN columns make the provider form the DEF
    # multiplier derivative itself (RaoHostService.cf_multiplier_derivative).
    cf_derivatives: dict[str, Any] = {}
    for field_name in ("d_cf_vac_cde_d_p", "d_cf_vac_boundary_d_p"):
        value = getattr(deriv, field_name, None)
        if value is None:
            value = getattr(merged, field_name, None)
        cf_derivatives[field_name] = (
            None if value is None else np.asarray(value, dtype=np.float64)
        )
    return {
        "cf_derivatives": cf_derivatives,
        "status": "ok",
        "names": tuple(deriv.names),
        "jac_x": np.asarray(deriv.jac_x, dtype=np.float64),
        "jac_r": np.asarray(deriv.jac_r, dtype=np.float64),
        "d_theta_B_d_p": np.asarray(deriv.d_theta_B_d_p, dtype=np.float64),
        "stencils": dict(deriv.stencils),
        "refusal_reasons": tuple(deriv.refusal_reasons),
        "topology_notes": tuple(deriv.topology_notes),
        "cold_retries": int(deriv.cold_retries),
        "n_host_solves": int(deriv.n_host_solves),
        "topology_margin": {k: tuple(float(x) for x in v)
                            for k, v in dict(deriv.topology_margin).items()},
        "derivative_basis": str(deriv.derivative_basis),
        "warm_state": merged.warm_state,
        "solve_s": time.perf_counter() - t0,
    }


def host_minimum_length(request: Mapping[str, Any]) -> dict:
    """Rao's valid-region minimum length at (eps, gamma), host side.

    Never raises for a design or numerical failure: the solver track's
    status ('ok', 'not_boundary_limited', 'seed_failed', 'not_converged') is
    returned, plus 'outside_domain' without a solve.
    """

    t0 = time.perf_counter()
    eps, gamma = float(request["epsilon"]), float(request["gamma"])
    out: dict[str, Any] = {"status": "outside_domain", "length_pct": float("nan"),
                           "d_eps": float("nan"), "d_gamma": float("nan"),
                           "detail": "", "solve_s": 0.0}
    if not _in_domain(eps, gamma):
        return out
    ans = _ws.rao_minimum_length(
        eps, gamma, ru_over_rt=float(request["ru_over_rt"]),
        rd_over_rt=float(request["rd_over_rt"]),
        resolution=str(request["resolution"]),
        gamma_derivative=bool(request["gamma_derivative"]),
    )
    out.update(
        status=str(ans.status), length_pct=float(ans.length_pct),
        d_eps=float(ans.d_length_pct_d_epsilon),
        d_gamma=float(ans.d_length_pct_d_gamma),
        basis=str(ans.derivative_basis),
        gamma_basis=str(ans.gamma_derivative_basis),
        boundary_limited=bool(ans.boundary_limited),
        model_identity=str(ans.model_identity), detail=str(ans.detail)[:400],
        solve_s=time.perf_counter() - t0,
    )
    return out


# Module-level lookups at call time, so a test can replace host_solve,
# host_derivatives or host_minimum_length on the module.
_HOST_OPS = {
    "solve": lambda a, b: host_solve(a, b),
    "derivatives": lambda a, b: host_derivatives(a, b),
    "lmin": lambda a, b: host_minimum_length(a),
}


# --------------------------------------------------------------------------- #
# Workers                                                                     #
# --------------------------------------------------------------------------- #
def _worker_failure(exc: BaseException) -> dict:
    return {"status": "solve_failed",
            "message": f"worker failure: {type(exc).__name__}: {exc}",
            "solve_s": 0.0, "warm_used": False, "answer": None}


class _InprocessWorker:
    mode = "inprocess"

    def __init__(self) -> None:
        self.solves = 0
        self.restarts = 0

    def solve(self, request: dict, warm: Any) -> dict:
        self.solves += 1
        return _HOST_OPS["solve"](request, warm)

    def derivatives(self, answer: Any, names: tuple[str, ...]) -> dict:
        out = _HOST_OPS["derivatives"](answer, names)
        self.solves += int(out.get("n_host_solves", 0) or 0)
        return out

    def minimum_length(self, request: dict) -> dict:
        return _HOST_OPS["lmin"](request, None)

    def close(self) -> None:
        pass


def _send(stream, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv(stream):
    head = stream.read(8)
    if len(head) < 8:
        raise EOFError("Rao BVP worker closed its pipe")
    (size,) = struct.unpack("<Q", head)
    payload = stream.read(size)
    if len(payload) < size:
        raise EOFError("Rao BVP worker closed its pipe mid-message")
    return pickle.loads(payload)


class _SubprocessWorker:
    """One host-solver subprocess, recycled to bound its memory.

    ``python -m lrekit.optimization.rao_bvp_provider --worker`` speaks a
    length-prefixed pickle protocol on a private copy of its stdout; its own
    fd 1 is redirected to stderr so a stray print cannot corrupt the stream.
    A subprocess (not multiprocessing/spawn) is used so the parent's
    ``__main__`` is never re-imported.
    """

    mode = "subprocess"

    def __init__(self, *, max_solves: int = WORKER_MAX_SOLVES,
                 max_rss_gb: float = WORKER_MAX_RSS_GB) -> None:
        self.max_solves = int(max_solves)
        self.max_rss_bytes = float(max_rss_gb) * 1024 ** 3
        self._proc: subprocess.Popen | None = None
        self._since_start = 0
        self.solves = 0
        self.restarts = 0
        self.peak_rss_bytes = 0

    def _start(self) -> None:
        import lrekit

        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(
            lrekit.__file__
        )))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [pkg_root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                          if p]
        )
        env.setdefault("MPLCONFIGDIR", "/tmp/raosim-mpl")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "lrekit.optimization.rao_bvp_provider",
             "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )
        self._since_start = 0

    def solve(self, request: dict, warm: Any) -> dict:
        return self._call("solve", request, warm)

    def derivatives(self, answer: Any, names: tuple[str, ...]) -> dict:
        return self._call("derivatives", answer, tuple(names))

    def minimum_length(self, request: dict) -> dict:
        return self._call("lmin", request, None)

    def _call(self, op: str, a: Any, b: Any) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            if self._proc is not None:
                self.restarts += 1
            self._start()
        try:
            _send(self._proc.stdin, (op, a, b))
            out = _recv(self._proc.stdout)
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.close()
            self.restarts += 1
            return _worker_failure(exc)
        # A derivative call runs several host solves; count them all toward
        # the recycling budget.
        n = int(out.get("n_host_solves", 1) or 1) if op == "derivatives" else 1
        self.solves += n
        self._since_start += n
        rss = float(out.get("worker_maxrss_bytes", 0.0) or 0.0)
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        if self._since_start >= self.max_solves or rss >= self.max_rss_bytes:
            self.close()
        return out

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                _send(proc.stdin, None)
                proc.wait(timeout=30)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=30)
        finally:
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass


def _worker_main() -> int:
    import resource
    import warnings

    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    proto_in = sys.stdin.buffer
    warnings.simplefilter("ignore")
    while True:
        try:
            message = _recv(proto_in)
        except EOFError:
            return 0
        if message is None:
            return 0
        op, a, b = message
        try:
            out = _HOST_OPS[op](a, b)
        except Exception as exc:  # noqa: BLE001 -- reported as a typed failure
            out = {"status": "solve_failed",
                   "message": f"worker exception {type(exc).__name__}: {exc}",
                   "solve_s": 0.0, "warm_used": False, "answer": None}
        # macOS reports ru_maxrss in bytes.
        out["worker_maxrss_bytes"] = float(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        _send(proto_out, out)


# --------------------------------------------------------------------------- #
# Host service: memo, warm continuation, lazy fd_resolve Jacobian              #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _ServiceKey:
    """Static request of one host service (one memo).

    ``short_nozzle_policy`` 'constrain' requests only the valid family;
    'def' selects the family per design (RaoHostService.entry).
    ``def_available`` is :func:`def_family_available` at service creation
    for the 'def' policy (always False for 'constrain'), so services built
    before and after a gate change never share a memo.
    """

    length_pct: float
    ru_over_rt: float
    rd_over_rt: float
    n_arc: int
    n_bell: int
    resolution: str
    short_nozzle_policy: str
    gamma_derivative: bool
    worker: str
    reliability_policy: str = "report"
    lmin_cache_path: str | None = None
    def_available: bool = False
    bd_interpolation: str = "linear"


def _quantise(value: float) -> float:
    if value == 0.0 or not math.isfinite(value):
        return float(value)
    exponent = math.floor(math.log10(abs(value)))
    quantum = KEY_REL_QUANTUM * 10.0 ** exponent
    return float(round(value / quantum) * quantum)


@dataclass
class _Entry:
    eps: float
    gamma: float
    result: dict
    jacobian: tuple[np.ndarray, np.ndarray] | None = None
    jacobian_info: dict = field(default_factory=dict)
    d_theta_b: np.ndarray | None = None
    #: Warm state for continuation; refreshed with the predictor slopes
    #: once this entry's Jacobian has been formed.
    warm_state: Any = None
    #: IBR-53 M11: the wall_stations family that produced ``result``
    #: ('valid' or 'def'), the family the L_min row predicted, and the
    #: family switch the solver's verdict forced ('' when none).
    family: str = "valid"
    predicted_family: str = "valid"
    family_switch: str = ""
    #: Solver cf derivative fields from the lazy Jacobian (S12, optional).
    cf_fields: dict = field(default_factory=dict)
    #: d(cf multiplier)/d(eps, gamma) once formed, and how.
    cf_derivative: np.ndarray | None = None
    cf_derivative_info: dict = field(default_factory=dict)


def _hermite_basis(t: float, h: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Cubic Hermite basis (h00, h10*h, h01, h11*h) and its x-derivative."""

    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    d00, d10 = (6 * t**2 - 6 * t) / h, 3 * t**2 - 4 * t + 1
    d01, d11 = (-6 * t**2 + 6 * t) / h, 3 * t**2 - 2 * t
    return (h00, h10 * h, h01, h11 * h), (d00, d10, d01, d11)


def _bracket(nodes: tuple[float, ...], value: float) -> tuple[float, int]:
    """(value clamped to the node span, index of its bracket's left node)."""

    v = min(max(float(value), nodes[0]), nodes[-1])
    if v >= nodes[-1]:
        return v, len(nodes) - 2
    return v, max(j for j in range(len(nodes) - 1) if nodes[j] <= v)


@contextmanager
def _lmin_cache_write_lock(path: str) -> Iterator[None]:
    # Keep the sidecar in place so waiting writers always lock the same file,
    # even when a cache write replaces the JSON file or a process exits.
    with open(f"{path}.lock", "a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class RaoHostService:
    """Host state for one static request (length, radii, stations, profile)."""

    def __init__(self, key: _ServiceKey) -> None:
        self.key = key
        self._lock = threading.RLock()
        self._memo: OrderedDict[tuple[float, float], _Entry] = OrderedDict()
        self._worker = (
            _SubprocessWorker() if key.worker == "subprocess"
            else _InprocessWorker()
        )
        self.stats: dict[str, Any] = {
            "primal_requests": 0, "primal_hits": 0, "primal_solves": 0,
            "cold_solves": 0, "warm_solves": 0, "fd_solves": 0,
            "jacobian_requests": 0, "jacobian_hits": 0,
            "jacobian_central": 0, "jacobian_one_sided": 0,
            "jacobian_unavailable": 0, "solve_seconds": [],
            "fd_seconds": [], "status_counts": {}, "reason_counts": {},
            "derivative_refusals": [],
            "fd_cold_retries": 0,
            "lmin_requests": 0, "lmin_hits": 0, "lmin_solves": 0,
            "lmin_cache_hits": 0, "lmin_cache_writes": 0,
            "lmin_cache_rejections": 0,
            "lmin_seconds": [], "lmin_status_counts": {},
            # IBR-53 M14: the first FAILED_SOLVE_LOG_MAX non-ok primal
            # solves verbatim, and the total count.
            "failed_solves": [], "failed_solves_total": 0,
            # IBR-53 M11: per-design family selection (policy 'def').
            "family_predictions": {}, "family_counts": {},
            "family_switches": {},
            "cf_multiplier_requests": 0,
            "cf_multiplier_derivative_basis": {}, "cf_fd_solves": 0,
            "cf_fd_seconds": [],
        }
        self._lmin_memo: OrderedDict[tuple[float, float], np.ndarray] = OrderedDict()
        self._lmin_cache: dict[str, Any] | None = None

    # -- requests ----------------------------------------------------------- #
    def _request(self, eps: float, gamma: float, family: str = "valid") -> dict:
        k = self.key
        request = {
            "epsilon": eps, "gamma": gamma, "length_pct": k.length_pct,
            "ru_over_rt": k.ru_over_rt, "rd_over_rt": k.rd_over_rt,
            "n_arc": k.n_arc, "n_bell": k.n_bell,
            "resolution": k.resolution, "family": family,
        }
        # Sent only when not the solver default, so the default request
        # (and every worker message of a default run) is unchanged.
        if k.bd_interpolation != "linear":
            request["bd_interpolation"] = k.bd_interpolation
        return request

    def _status(self, result: Mapping[str, Any]) -> str:
        """Provider status of a host result under the reliability policy."""

        status = str(result.get("status"))
        if (status == "ok" and self.key.reliability_policy == "require_promoted"
                and result.get("reliability") not in PROMOTED_RELIABILITIES):
            # The promotion ladder is the valid family's (variational LM
            # gates).  A DEF answer carries wall_stations.DEF_RELIABILITY,
            # which is not on it, so 'require_promoted' refuses DEF contours
            # too: explicit, never a silent acceptance (owner decision
            # pending, see the provider docstring).
            return "not_promoted"
        return status

    def _nearest_warm(self, eps: float, gamma: float, family: str = "valid") -> Any:
        """Warm state (wall_stations.RaoWarmState) of the nearest admissible
        cached design of the same family, or None.  wall_stations applies
        the predictor."""

        best = None
        for entry in self._memo.values():
            if entry.result.get("status") != "ok" or entry.family != family:
                continue
            distance = (abs(entry.eps - eps) / max(eps, 1.0)
                        + abs(entry.gamma - gamma))
            if best is None or distance < best[0]:
                best = (distance, entry)
        if best is None:
            return None
        entry = best[1]
        if entry.warm_state is not None:
            return entry.warm_state
        answer = entry.result.get("answer")
        return None if answer is None else answer.warm_state

    def _solve(self, eps: float, gamma: float, warm: Any,
               family: str = "valid") -> dict:
        result = self._worker.solve(self._request(eps, gamma, family), warm)
        result["family_requested"] = family
        s = self.stats
        s["primal_solves"] += 1
        s["warm_solves" if result.get("warm_used") else "cold_solves"] += 1
        s["solve_seconds"].append(float(result.get("solve_s", 0.0)))
        status = self._status(result)
        if status == "not_promoted":
            result["message"] = (
                f"require_promoted rejected reliability {result.get('reliability')!r}. "
                f"{result.get('message', '')}"
            ).strip()
        s["status_counts"][status] = s["status_counts"].get(status, 0) + 1
        reason = _STATUS_TO_REASON.get(
            status, ContourOutcomeReason.RAO_SOLVE_FAILED
        ).name
        s["reason_counts"][reason] = s["reason_counts"].get(reason, 0) + 1
        if status != "ok":
            # IBR-53 M14: bounded record of the failing solves.
            s["failed_solves_total"] += 1
            if len(s["failed_solves"]) < FAILED_SOLVE_LOG_MAX:
                s["failed_solves"].append({
                    "eps": float(eps), "gamma": float(gamma),
                    "family": family, "status": status,
                    "warm_used": bool(result.get("warm_used", False)),
                    "detail": str(result.get("message", ""))[:200],
                })
        return result

    def _solve_with_retry(self, key: tuple[float, float], family: str) -> dict:
        """Warm solve from the nearest same-family design, retried cold."""

        warm = self._nearest_warm(*key, family=family)
        result = self._solve(key[0], key[1], warm, family)
        if warm is not None and result.get("status") != "ok":
            # A warm root that fails is retried cold: a design verdict
            # must not depend on which neighbour happened to be cached.
            cold = self._solve(key[0], key[1], None, family)
            if cold.get("status") == "ok" or result.get("status") in (
                "solve_failed", "seed_unresolved", "not_admissible",
                "endpoint_mismatch",
            ):
                result = cold
        return result

    def _predict_family(self, eps: float, gamma: float) -> str:
        """Family the L >= L_min(eps; gamma) row predicts (policy 'def').

        'valid' when L% >= L_min, 'def' below it.  When the minimum length
        is unknown (an L_min node not ok: the row is inactive there) the
        prediction is 'valid' -- the valid-family solve is the authority
        and its verdict ('minimum_length' / 'invalid_region') switches the
        design to 'def'.
        """

        lm = self.minimum_length(eps, gamma)
        if lm[3] and math.isfinite(float(lm[0])):
            return "valid" if self.key.length_pct >= float(lm[0]) else "def"
        return "valid"

    def entry(self, eps: float, gamma: float) -> _Entry:
        with self._lock:
            key = (_quantise(float(eps)), _quantise(float(gamma)))
            self.stats["primal_requests"] += 1
            hit = self._memo.get(key)
            if hit is not None:
                self._memo.move_to_end(key)
                self.stats["primal_hits"] += 1
                return hit
            if self.key.short_nozzle_policy == "def":
                entry = self._entry_def_policy(key)
            else:
                result = self._solve_with_retry(key, "valid")
                entry = _Entry(eps=key[0], gamma=key[1], result=result)
            s = self.stats
            s["family_counts"][entry.family] = (
                s["family_counts"].get(entry.family, 0) + 1)
            self._memo[key] = entry
            while len(self._memo) > MEMO_MAX_ENTRIES:
                self._memo.popitem(last=False)
            return entry

    def _entry_def_policy(self, key: tuple[float, float]) -> _Entry:
        """Per-design family selection of the 'def' short-nozzle policy.

        1. Predict the family from the L_min row (``_predict_family``).
        2. Follow the solver's verdict, at most one switch: a valid request
           answered 'minimum_length' or 'invalid_region' (below Rao's
           valid-region minimum length, rao1999.pdf PDF p5) is re-requested
           as 'def'; a DEF request answered 'valid_region' (no jump needed)
           is re-requested as 'valid'.
        3. A second switch request means the two families' boundaries
           disagree: typed 'family_inconsistent', no contour.
        Any other failure (seed_unresolved, solve_failed, endpoint_mismatch,
        not_admissible, def_refused, ...) stays the typed failure of the
        family that produced it: DEF is never a substitute for a valid-family
        failure, and the valid family never substitutes for a DEF failure.
        """

        s = self.stats
        predicted = self._predict_family(*key)
        s["family_predictions"][predicted] = (
            s["family_predictions"].get(predicted, 0) + 1)
        family = predicted
        result = self._solve_with_retry(key, family)
        switch = ""
        first_status = str(result.get("status"))
        if family == "valid" and first_status in ("minimum_length", "invalid_region"):
            switch = "valid_to_def"
        elif family == "def" and first_status == "valid_region":
            switch = "def_to_valid"
        if switch:
            s["family_switches"][switch] = s["family_switches"].get(switch, 0) + 1
            family = "def" if family == "valid" else "valid"
            second = self._solve_with_retry(key, family)
            second_status = str(second.get("status"))
            if (family == "def" and second_status == "valid_region") or (
                family == "valid"
                and second_status in ("minimum_length", "invalid_region")
            ):
                second = {
                    **second, "status": "family_inconsistent",
                    "answer": None,
                    "message": (
                        f"family boundary disagreement: {predicted} answered "
                        f"{first_status!r}, {family} answered "
                        f"{second_status!r} ({str(second.get('message', ''))[:200]})"
                    ),
                }
                s["status_counts"]["family_inconsistent"] = (
                    s["status_counts"].get("family_inconsistent", 0) + 1)
            result = second
        return _Entry(eps=key[0], gamma=key[1], result=result, family=family,
                      predicted_family=predicted, family_switch=switch)

    def primal(self, eps: float, gamma: float) -> tuple[np.ndarray, ...]:
        entry = self.entry(eps, gamma)
        n = self.key.n_arc + self.key.n_bell
        res = entry.result
        status = self._status(res)
        code = float(int(_STATUS_TO_REASON.get(
            status, ContourOutcomeReason.RAO_SOLVE_FAILED
        )))
        if status == "ok":
            x = np.asarray(res["x_over_rt"], dtype=np.float64)
            r = np.asarray(res["r_over_rt"], dtype=np.float64)
            theta_b = float(res["theta_B_rad"])
        else:
            x = np.zeros(n)
            r = np.ones(n)
            theta_b = float("nan")
        aux = np.asarray([code, theta_b], dtype=np.float64)
        return x, r, aux

    def jacobian(self, eps: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
        """(d(x/Rt)/d(eps, gamma), d(r/Rt)/d(eps, gamma)), each (n, 2).

        wall_station_derivatives of the memoised base answer: central
        differences of warm re-solves, the second-order one-sided stencil
        when one side crosses a topology change or fails, NaN (refused)
        otherwise.  The gamma column is formed only with gamma_derivative.
        """

        with self._lock:
            entry = self.entry(eps, gamma)
            n = self.key.n_arc + self.key.n_bell
            self.stats["jacobian_requests"] += 1
            if entry.jacobian is not None:
                self.stats["jacobian_hits"] += 1
                return entry.jacobian
            if self._status(entry.result) != "ok":
                # The carrier is assembled in JAX from Rt and eps alone.
                entry.jacobian = (np.zeros((n, 2)), np.zeros((n, 2)))
                entry.jacobian_info = {"basis": "carrier"}
                return entry.jacobian
            names: tuple[str, ...] = ("epsilon",)
            jx = np.full((n, 2), np.nan)
            jr = np.full((n, 2), np.nan)
            d_theta = np.full(2, np.nan)
            info: dict[str, Any] = {}
            if self.key.gamma_derivative:
                names = ("epsilon", "gamma")
            else:
                jx[:, 1] = 0.0
                jr[:, 1] = 0.0
                d_theta[1] = 0.0
                info["gamma"] = "not_requested_constant_property_surfaces"
            res = self._worker.derivatives(entry.result["answer"], names)
            s = self.stats
            if res.get("status") != "ok":
                stencils = {name: "unavailable" for name in names}
                notes = [f"derivative call failed: {res.get('message', '')}"]
                info["basis"] = "unavailable"
            else:
                stencils = dict(res["stencils"])
                notes = list(res["topology_notes"])
                info["basis"] = str(res["derivative_basis"])
                for j, name in enumerate(names):
                    jx[:, j] = np.asarray(res["jac_x"])[:, j]
                    jr[:, j] = np.asarray(res["jac_r"])[:, j]
                    d_theta[j] = float(np.asarray(res["d_theta_B_d_p"])[j])
                entry.warm_state = res.get("warm_state")
                s["fd_cold_retries"] += int(res["cold_retries"])
                info["topology_margin"] = dict(res["topology_margin"])
                entry.cf_fields = {
                    "names": tuple(names),
                    **dict(res.get("cf_derivatives") or {}),
                }
            s["fd_solves"] += int(res.get("n_host_solves", 0) or 0)
            s["fd_seconds"].append(float(res.get("solve_s", 0.0)))
            if notes:
                info["topology_notes"] = notes
            for j, name in enumerate(names):
                stencil = stencils.get(name, "unavailable")
                info[name] = stencil
                if stencil == "central":
                    s["jacobian_central"] += 1
                elif stencil.startswith("one_sided"):
                    s["jacobian_one_sided"] += 1
                else:
                    jx[:, j] = np.nan
                    jr[:, j] = np.nan
                    d_theta[j] = np.nan
                    s["jacobian_unavailable"] += 1
                    refusals = s["derivative_refusals"]
                    if len(refusals) < 50:
                        refusals.append({
                            "eps": entry.eps, "gamma": entry.gamma,
                            "column": name,
                            "reasons": list(res.get("refusal_reasons", ())),
                            "notes": notes[:4],
                        })
                    reason = ContourOutcomeReason.RAO_DERIVATIVE_UNAVAILABLE.name
                    rc = s["reason_counts"]
                    rc[reason] = rc.get(reason, 0) + 1
            # The throat station is exactly (0, Rt) for every design and the
            # exit station is overwritten in JAX by exact functions of eps.
            jx[0, :] = 0.0
            jr[0, :] = 0.0
            entry.jacobian = (jx, jr)
            entry.jacobian_info = info
            entry.d_theta_b = d_theta
            return entry.jacobian

    # -- short-nozzle Cf multiplier (IBR-53 M11) ---------------------------- #
    @staticmethod
    def _multiplier_of(result: Mapping[str, Any]) -> float | None:
        """``cf_vac_cde / cf_vac_boundary`` of an ok DEF result, else None.

        Rao, Beck & Booth 1999 (rao1999.pdf PDF p6): "The nozzle that
        delivers maximum vacuum thrust for a given length is obtained by
        selecting the area ratio on the boundary of the valid region"; a
        shorter DEF nozzle "is accompanied by a decrease in thrust" (Fig. 6
        discussion, PDF p5).  The ratio of the DEF contour's C-D'-E vacuum
        Cf to the valid boundary nozzle's C-D-E vacuum Cf (both inviscid,
        same solver and surface integral) is that loss as a multiplier on
        the engine's quasi-1D thrust closure; it tends to 1 as L -> L_min
        (the D' jump vanishes).  Class: derived (a ratio of two solver
        outputs), no new coefficient.
        """

        if str(result.get("status")) != "ok" or (
            result.get("family") != _ws.FAMILY_DEF
        ):
            return None
        cde, cfb = result.get("cf_vac_cde"), result.get("cf_vac_boundary")
        if not (_finite_positive(cde) and _finite_positive(cfb)):
            return None
        return float(cde) / float(cfb)

    def cf_multiplier(self, eps: float, gamma: float) -> float:
        """The engine's short-nozzle Cf multiplier at (eps, gamma).

        Exactly 1.0 for a valid-family contour (the quasi-1D thrust closure
        already describes it) and for a refused contour (the availability
        gate rejects the design; the carrier needs no thrust correction);
        ``cf_vac_cde / cf_vac_boundary`` for an accepted DEF contour.
        """

        with self._lock:
            entry = self.entry(eps, gamma)
            self.stats["cf_multiplier_requests"] += 1
            if self._status(entry.result) != "ok":
                return 1.0
            m = self._multiplier_of(entry.result)
            return 1.0 if m is None else m

    @staticmethod
    def _field_column(fields: Mapping[str, Any], field_name: str,
                      name: str) -> float:
        names = tuple(fields.get("names") or ())
        values = fields.get(field_name)
        if values is None or name not in names:
            return float("nan")
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        j = names.index(name)
        return float(values[j]) if j < values.size else float("nan")

    def _multiplier_fd(self, entry: _Entry, name: str,
                       m0: float) -> tuple[float, str, float, float]:
        """Provider-side difference of the DEF multiplier in one parameter.

        Used when the solver answer carries no finite cf derivative fields
        (S12 not landed, or NaN).  DEF re-solves at p +- h (h from
        wall_stations.FD_STEPS, warm from the base design), each a full
        wall_stations DEF answer with its own boundary reference.  A side
        is clean when it is an ok DEF answer with a multiplier and the base
        topology signature.  Both clean: central difference; one clean: the
        second-order one-sided stencil (-3 f0 + 4 f1 - f2) / (2 s h) with one
        more solve at p +- 2h; otherwise NaN (the NLP's guarded finite-
        difference fallback takes over, counted as a refusal).

        Returns (dm/dp, basis, d cf_vac_cde/dp, d cf_vac_boundary/dp); the
        last two come from the same side solves (reported, not used).
        """

        nan = float("nan")
        p0 = entry.eps if name == "epsilon" else entry.gamma
        kind, step = FD_STEPS[name]
        h = float(step) * (abs(p0) if kind == "relative" else 1.0)
        answer = entry.result.get("answer")
        warm = entry.warm_state if entry.warm_state is not None else (
            None if answer is None else answer.warm_state)
        signature = tuple(entry.result.get("topology_signature", ()))
        f0 = np.asarray([m0, float(entry.result["cf_vac_cde"]),
                         float(entry.result["cf_vac_boundary"])])

        def side(value: float) -> tuple[np.ndarray, str]:
            e, g = ((value, entry.gamma) if name == "epsilon"
                    else (entry.eps, value))
            res = self._worker.solve(self._request(e, g, "def"), warm)
            self.stats["cf_fd_solves"] += 1
            self.stats["cf_fd_seconds"].append(float(res.get("solve_s", 0.0)))
            m = self._multiplier_of(res)
            if m is None:
                return np.full(3, nan), f"fd_side_{res.get('status')}"
            if tuple(res.get("topology_signature", ())) != signature:
                return np.full(3, nan), "topology_change"
            return np.asarray([m, float(res["cf_vac_cde"]),
                               float(res["cf_vac_boundary"])]), ""

        fp, why_p = side(p0 + h)
        fm, why_m = side(p0 - h)
        if not why_p and not why_m:
            d = (fp - fm) / (2.0 * h)
            return float(d[0]), "provider_central_difference", float(d[1]), float(d[2])
        if why_p and why_m:
            return nan, f"unavailable:{why_p}|{why_m}", nan, nan
        sg = 1.0 if not why_p else -1.0
        f1 = fp if sg > 0 else fm
        f2, why_2 = side(p0 + 2.0 * sg * h)
        if why_2:
            return nan, f"unavailable:{why_2}", nan, nan
        d = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * sg * h)
        stencil = "plus" if sg > 0 else "minus"
        return (float(d[0]), f"provider_one_sided_{stencil}", float(d[1]),
                float(d[2]))

    def cf_multiplier_derivative(self, eps: float, gamma: float) -> np.ndarray:
        """[dm/deps, dm/dgamma] of the Cf multiplier (lazy, memoised).

        Zero where the multiplier is identically 1 on the design's branch
        (valid family, refused contour).  For a DEF contour each column
        comes from the solver's fd_resolve cf derivative fields by the
        quotient rule when present and finite (S12: ``d_cf_vac_cde_d_p``,
        ``d_cf_vac_boundary_d_p``), otherwise from
        :meth:`_multiplier_fd`; the basis per column is recorded.  The
        gamma column is formed only with gamma_derivative.
        """

        with self._lock:
            entry = self.entry(eps, gamma)
            if entry.cf_derivative is not None:
                return entry.cf_derivative
            d = np.zeros(2)
            info: dict[str, Any] = {}
            m0 = (self._multiplier_of(entry.result)
                  if self._status(entry.result) == "ok" else None)
            basis_counts = self.stats["cf_multiplier_derivative_basis"]
            if m0 is None:
                info["basis"] = "unit_multiplier"
                basis_counts["unit_multiplier"] = (
                    basis_counts.get("unit_multiplier", 0) + 1)
                entry.cf_derivative, entry.cf_derivative_info = d, info
                return d
            names: tuple[str, ...] = ("epsilon",)
            if self.key.gamma_derivative:
                names = ("epsilon", "gamma")
            else:
                info["gamma"] = "not_requested_constant_property_surfaces"
            # The station Jacobian is needed by the NLP anyway; forming it
            # here also captures the solver's cf derivative fields.
            self.jacobian(eps, gamma)
            cde = float(entry.result["cf_vac_cde"])
            cfb = float(entry.result["cf_vac_boundary"])
            for j, name in enumerate(names):
                dcde = self._field_column(entry.cf_fields, "d_cf_vac_cde_d_p", name)
                dcfb = self._field_column(entry.cf_fields,
                                          "d_cf_vac_boundary_d_p", name)
                if math.isfinite(dcde) and math.isfinite(dcfb):
                    d[j] = (dcde * cfb - cde * dcfb) / (cfb * cfb)
                    basis = "solver_fd_resolve_quotient"
                else:
                    d[j], basis, dcde, dcfb = self._multiplier_fd(entry, name, m0)
                info[name] = basis
                info[f"d_cf_vac_cde:{name}"] = float(dcde)
                info[f"d_cf_vac_boundary:{name}"] = float(dcfb)
                key = basis.split(":")[0]
                basis_counts[key] = basis_counts.get(key, 0) + 1
                if not math.isfinite(d[j]):
                    refusals = self.stats["derivative_refusals"]
                    if len(refusals) < 50:
                        refusals.append({
                            "eps": entry.eps, "gamma": entry.gamma,
                            "column": f"cf_multiplier:{name}",
                            "reasons": [basis], "notes": [],
                        })
                    reason = ContourOutcomeReason.RAO_DERIVATIVE_UNAVAILABLE.name
                    rc = self.stats["reason_counts"]
                    rc[reason] = rc.get(reason, 0) + 1
            entry.cf_derivative, entry.cf_derivative_info = d, info
            return d

    # -- reporting ---------------------------------------------------------- #
    def statistics(self) -> dict:
        with self._lock:
            # Reports must not expose the service's mutable failure records.
            s = deepcopy(self.stats)
        for name in ("solve_seconds", "fd_seconds", "lmin_seconds",
                     "cf_fd_seconds"):
            values = np.asarray(s.pop(name), dtype=float)
            s[name.replace("seconds", "s_summary")] = (
                {"n": int(values.size), "median": float(np.median(values)),
                 "p90": float(np.percentile(values, 90)),
                 "total": float(values.sum())}
                if values.size else {"n": 0}
            )
        s["memo_entries"] = len(self._memo)
        if self.key.short_nozzle_policy == "def":
            # IBR-53 M11: the family of every memoised design
            # [eps, gamma, final family, predicted family, switch, status].
            with self._lock:
                s["family_by_design"] = [
                    [e.eps, e.gamma, e.family, e.predicted_family,
                     e.family_switch, self._status(e.result)]
                    for e in self._memo.values()
                ]
        s["worker_mode"] = self._worker.mode
        s["worker_solves"] = int(self._worker.solves)
        s["worker_restarts"] = int(self._worker.restarts)
        s["worker_peak_rss_gb"] = float(
            getattr(self._worker, "peak_rss_bytes", 0.0)
        ) / 1024 ** 3
        return s

    def contour_report(self, eps: float, gamma: float) -> dict:
        """Diagnostics of the memoised contour at (eps, gamma) (IBR-53 M10).

        Solves only if the design is not memoised (the final design of a
        run always is).  Angles in degrees; ``failing_gates`` lists the
        solver gates (wall_stations ``gates``) that did not pass.
        """

        entry = self.entry(eps, gamma)
        res = entry.result
        status = self._status(res)
        reason = _STATUS_TO_REASON.get(
            status, ContourOutcomeReason.RAO_SOLVE_FAILED
        )
        report: dict[str, Any] = {
            "epsilon": entry.eps, "gamma": entry.gamma,
            "status": status, "wall_status": res.get("wall_status"),
            "reason": reason.name, "reason_code": int(reason),
            "message": str(res.get("message", "")),
            "solve_s": float(res.get("solve_s", 0.0)),
            "warm_used": bool(res.get("warm_used", False)),
            "wall_model_identity": res.get("model_identity"),
            # IBR-53 M11: which family produced the contour and why.
            "family": entry.family,
            "wall_family": res.get("family"),
            "predicted_family": entry.predicted_family,
            "family_switch": entry.family_switch,
        }
        if entry.family == "def" and status == "ok":
            report["cf_vac_boundary"] = res.get("cf_vac_boundary")
            report["def_jump"] = dict(res.get("def_jump") or {})
            report["cf_multiplier"] = self._multiplier_of(res)
        else:
            report["cf_multiplier"] = 1.0
        if entry.cf_derivative is not None:
            report["cf_multiplier_derivative"] = {
                "d_epsilon": float(entry.cf_derivative[0]),
                "d_gamma": float(entry.cf_derivative[1]),
                **dict(entry.cf_derivative_info),
            }
        if res.get("x_over_rt") is not None:
            reliability = str(res.get("reliability"))
            gates = dict(res.get("gates") or {})
            report.update(
                theta_B_deg=math.degrees(float(res["theta_B_rad"])),
                theta_max_deg=math.degrees(float(res["theta_max_rad"])),
                theta_E_deg=math.degrees(float(res["theta_E_rad"])),
                reliability=reliability,
                promoted=reliability in PROMOTED_RELIABILITIES,
                admissible=bool(res.get("admissible")),
                admissibility_failures=list(res.get("admissibility_failures", ())),
                failing_gates=sorted(k for k, v in gates.items() if not v),
                internal_shock=dict(res.get("internal_shock") or {}),
                cf_vac_cde=res.get("cf_vac_cde"),
                b_minus_c_D=res.get("b_minus_c_D"),
                topology_signature=list(res.get("topology_signature", ())),
                end_mismatch_over_rt=list(res.get("end_mismatch_over_rt", ())),
            )
        if entry.jacobian_info:
            report["jacobian"] = {
                k: v for k, v in entry.jacobian_info.items()
                if k != "topology_margin"
            }
        return report

    # -- minimum length (slot 2) ------------------------------------------- #
    def minimum_length(self, eps: float, gamma: float) -> np.ndarray:
        """[L_min %, dL_min/deps, dL_min/dgamma, ok] for the slot-2 row.

        Constant-property missions (gamma_derivative False): the 1-D cubic
        Hermite in eps through the two bracketing MINIMUM_LENGTH_EPS_NODES
        at the requested gamma (round-1 path, unchanged).  With
        gamma_derivative: the 2-D tensor-product table (IBR-53 M9).  If any
        node used is not 'ok' the row is inactive (value 0, so the row is
        -L%, zero derivatives) and the node status is counted in
        ``lmin_status_counts``: the valid region does not limit the length
        there or the minimum is unknown, and in both cases the BVP solve
        remains the authority (a design below the minimum length returns
        RAO_MINIMUM_LENGTH).
        """

        if self.key.gamma_derivative:
            return self._minimum_length_2d(eps, gamma)
        return self._minimum_length_1d(eps, gamma)

    def _minimum_length_1d(self, eps: float, gamma: float) -> np.ndarray:
        nodes = MINIMUM_LENGTH_EPS_NODES
        e = min(max(float(eps), nodes[0]), nodes[-1])
        i = max(j for j in range(len(nodes) - 1) if nodes[j] <= e) if e < nodes[-1] \
            else len(nodes) - 2
        e0, e1 = nodes[i], nodes[i + 1]
        if e == e0 or e == e1:
            return self._minimum_length_node(e, gamma).copy()
        a = self._minimum_length_node(e0, gamma)
        b = self._minimum_length_node(e1, gamma)
        if not (a[3] and b[3]):
            return np.zeros(4)
        h = e1 - e0
        t = (e - e0) / h
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        d00, d10 = (6 * t**2 - 6 * t) / h, 3 * t**2 - 4 * t + 1
        d01, d11 = (-6 * t**2 + 6 * t) / h, 3 * t**2 - 2 * t
        value = h00 * a[0] + h10 * h * a[1] + h01 * b[0] + h11 * h * b[1]
        d_eps = d00 * a[0] + d10 * a[1] + d01 * b[0] + d11 * b[1]
        # Value-basis blend of the node gamma derivatives (the slope terms'
        # gamma dependence is not available from the solver).
        d_gamma = h00 * a[2] + h01 * b[2]
        return np.asarray([value, d_eps, d_gamma, 1.0])

    def _minimum_length_2d(self, eps: float, gamma: float) -> np.ndarray:
        """Tensor-product cubic Hermite L_min(eps, gamma) (IBR-53 M9).

        Node data f, f_eps (implicit), f_gamma (central difference) from the
        solver; twist MINIMUM_LENGTH_TWIST (0).  Exact at the nodes, C1
        everywhere on the node span; its derivatives are the interpolant's
        own.  Only the four corner nodes of the bracket are solved (lazy).
        """

        e, i = _bracket(MINIMUM_LENGTH_EPS_NODES, eps)
        g, j = _bracket(MINIMUM_LENGTH_GAMMA_NODES, gamma)
        e0, e1 = MINIMUM_LENGTH_EPS_NODES[i], MINIMUM_LENGTH_EPS_NODES[i + 1]
        g0, g1 = MINIMUM_LENGTH_GAMMA_NODES[j], MINIMUM_LENGTH_GAMMA_NODES[j + 1]
        corners = {
            (a, b): self._minimum_length_node(ea, gb, quantise_gamma=False)
            for a, ea in ((0, e0), (1, e1)) for b, gb in ((0, g0), (1, g1))
        }
        if not all(c[3] and math.isfinite(c[2]) for c in corners.values()):
            if any(c[3] and not math.isfinite(c[2]) for c in corners.values()):
                counts = self.stats["lmin_status_counts"]
                counts["gamma_derivative_unavailable"] = counts.get(
                    "gamma_derivative_unavailable", 0) + 1
            return np.zeros(4)
        he, hg = e1 - e0, g1 - g0
        (pe, dpe) = _hermite_basis((e - e0) / he, he)
        (pg, dpg) = _hermite_basis((g - g0) / hg, hg)
        value = d_e = d_g = 0.0
        for (a, b), c in corners.items():
            f, fe, fg, feg = c[0], c[1], c[2], MINIMUM_LENGTH_TWIST
            # Value basis index 2*a, slope basis index 2*a+1 (see
            # _hermite_basis ordering: h00, h10*h, h01, h11*h).
            Ve, Se = pe[2 * a], pe[2 * a + 1]
            Vg, Sg = pg[2 * b], pg[2 * b + 1]
            dVe, dSe = dpe[2 * a], dpe[2 * a + 1]
            dVg, dSg = dpg[2 * b], dpg[2 * b + 1]
            value += Ve * Vg * f + Se * Vg * fe + Ve * Sg * fg + Se * Sg * feg
            d_e += dVe * Vg * f + dSe * Vg * fe + dVe * Sg * fg + dSe * Sg * feg
            d_g += Ve * dVg * f + Se * dVg * fe + Ve * dSg * fg + Se * dSg * feg
        return np.asarray([value, d_e, d_g, 1.0])

    # -- optional on-disk node cache (lmin_cache_path) ---------------------- #
    def _lmin_identity(self) -> tuple[str, dict]:
        """Identity of the L_min node model behind this service.

        Everything that changes a node value: the source, the solver's
        model version and resolution profile, the throat radii, the gamma
        step of dL/dgamma and whether that derivative is requested.  The
        storage path is not part of the identity.
        """

        k = self.key
        payload = {
            "format": LMIN_CACHE_FORMAT,
            "source": MINIMUM_LENGTH_SOURCE,
            "solver_model_version": _ws.MODEL_VERSION,
            "solver_model_identity": _ws.minimum_length_model_identity(
                k.resolution, float(k.ru_over_rt), float(k.rd_over_rt)),
            "resolution": k.resolution,
            "profile": dict(RESOLUTION_PROFILES[k.resolution]),
            "ru_over_rt": float(k.ru_over_rt),
            "rd_over_rt": float(k.rd_over_rt),
            "gamma_step": float(_ws.LMIN_GAMMA_STEP),
            "gamma_derivative": bool(k.gamma_derivative),
        }
        # The solver digest above also changes on seed-policy revisions
        # within a version. Old tables remain intact in a separate namespace.
        # wall_stations.rao_minimum_length takes no bd_interpolation option
        # (its boundary root is the linear-rule model), so a 'c1' service
        # keeps its own node table rather than reusing the linear one.
        if k.bd_interpolation != "linear":
            payload["wall_bd_interpolation"] = k.bd_interpolation
        return self._lmin_digest(payload), payload

    @staticmethod
    def _lmin_digest(payload: dict) -> str:
        # JSON distinguishes true from 1, unlike Python dictionary equality.
        return hashlib.sha256(json.dumps(
            payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @staticmethod
    def _node_key(eps: float, gamma: float) -> str:
        return f"{float(eps)!r}|{float(gamma)!r}"

    @staticmethod
    def _reusable_node(node: Any, identity: str) -> bool:
        """Only a complete, finite result from this solver may be replayed."""
        if (not isinstance(node, dict) or node.get("status") != "ok"
                or node.get("solver_model_identity") != identity):
            return False
        values = node.get("value")
        try:
            return (isinstance(values, list) and len(values) == 4
                    and all(type(v) in (int, float) and math.isfinite(v) for v in values)
                    and values[3] == 1.0)
        except OverflowError:  # JSON integers may exceed float64 range.
            return False

    def _cache_document(self) -> tuple[dict, dict]:
        """Read and check the namespace before either a lookup or a merge."""
        path = self.key.lmin_cache_path
        digest, payload = self._lmin_identity()
        doc = {"format": LMIN_CACHE_FORMAT, "tables": {}}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            if not isinstance(doc, dict) or doc.get("format") != LMIN_CACHE_FORMAT:
                raise RuntimeError(f"L_min cache {path!r} has an incompatible format")
        if not isinstance(doc.get("tables"), dict):
            raise RuntimeError(f"L_min cache {path!r} has invalid tables")
        table = doc["tables"].setdefault(digest, {"identity": payload, "nodes": {}})
        if (not isinstance(table, dict) or not isinstance(table.get("identity"), dict)
                or self._lmin_digest(table["identity"]) != digest
                or not isinstance(table.get("nodes"), dict)):
            raise RuntimeError(f"L_min cache {path!r} has an invalid table {digest[:12]}")
        return doc, table

    def _cache_table(self) -> dict:
        """This identity's node table from lmin_cache_path ({} without one)."""

        if self.key.lmin_cache_path is None:
            return {}
        if self._lmin_cache is None:
            _, table = self._cache_document()
            identity = table["identity"]["solver_model_identity"]
            self._lmin_cache = {
                key: node for key, node in table["nodes"].items()
                if self._reusable_node(node, identity)
            }
            self.stats["lmin_cache_rejections"] += (
                len(table["nodes"]) - len(self._lmin_cache))
        return self._lmin_cache

    def _cache_write(self, eps: float, gamma: float, value: np.ndarray,
                     res: Mapping[str, Any]) -> None:
        """Serialize node merges and publish each document with os.replace."""

        path = self.key.lmin_cache_path
        if path is None:
            return
        node = {
            "value": [float(v) for v in value],
            "status": str(res.get("status")),
            "solver_model_identity": res.get("model_identity"),
            "solve_s": float(res.get("solve_s", 0.0)),
        }
        key = self._node_key(eps, gamma)
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with _lmin_cache_write_lock(path):
            doc, table = self._cache_document()
            expected = table["identity"]["solver_model_identity"]
            if node["solver_model_identity"] != expected:
                raise RuntimeError(
                    f"L_min cache {path!r} expects solver identity {expected!r}, "
                    f"but the worker reports {node['solver_model_identity']!r}"
                )
            table["nodes"][key] = node
            fd, tmp = tempfile.mkstemp(prefix=".lmin_cache.", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh, indent=1, sort_keys=True)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        self._cache_table()[key] = node
        self.stats["lmin_cache_writes"] += 1

    def _minimum_length_node(self, eps: float, gamma: float, *,
                             quantise_gamma: bool = True) -> np.ndarray:
        """[L_min, dL/deps, dL/dgamma, ok] at one table node (memoised).

        1-D path: node eps values are exact table constants and gamma (a
        traced value) is quantised.  2-D path: both are table constants.
        """

        with self._lock:
            key = (float(eps),
                   _quantise(float(gamma)) if quantise_gamma else float(gamma))
            self.stats["lmin_requests"] += 1
            hit = self._lmin_memo.get(key)
            if hit is not None:
                self._lmin_memo.move_to_end(key)
                self.stats["lmin_hits"] += 1
                return hit
            k = self.key
            cached = self._cache_table().get(self._node_key(*key))
            if cached is not None:
                value = np.asarray(cached["value"], dtype=np.float64)
                self.stats["lmin_cache_hits"] += 1
                status = str(cached.get("status"))
                counts = self.stats["lmin_status_counts"]
                counts[status] = counts.get(status, 0) + 1
            else:
                res = self._worker.minimum_length({
                    "epsilon": key[0], "gamma": key[1],
                    "ru_over_rt": k.ru_over_rt, "rd_over_rt": k.rd_over_rt,
                    "resolution": k.resolution,
                    "gamma_derivative": k.gamma_derivative,
                })
                self.stats["lmin_solves"] += 1
                self.stats["lmin_seconds"].append(float(res.get("solve_s", 0.0)))
                status = str(res.get("status"))
                counts = self.stats["lmin_status_counts"]
                counts[status] = counts.get(status, 0) + 1
                value = np.zeros(4)
                if (status == "ok" and math.isfinite(float(res["length_pct"]))
                        and math.isfinite(float(res["d_eps"]))):
                    value[0] = float(res["length_pct"])
                    value[1] = float(res["d_eps"])
                    # A missing gamma derivative is NaN: the 1-D row answers
                    # it with the NLP's finite-difference fallback, the 2-D
                    # table makes the row inactive; never a silent zero.
                    value[2] = (float(res["d_gamma"]) if k.gamma_derivative
                                else 0.0)
                    value[3] = 1.0
                # Persist only reusable nodes. A failed solve or missing
                # slope must be retried by a fresh service.
                if value[3] and np.isfinite(value).all():
                    self._cache_write(key[0], key[1], value, res)
            self._lmin_memo[key] = value
            while len(self._lmin_memo) > MEMO_MAX_ENTRIES:
                self._lmin_memo.popitem(last=False)
            return value

    def entries(self) -> list[_Entry]:
        with self._lock:
            return list(self._memo.values())

    def close(self) -> None:
        self._worker.close()


_SERVICES: dict[_ServiceKey, RaoHostService] = {}
_SERVICES_LOCK = threading.Lock()


def _service(key: _ServiceKey) -> RaoHostService:
    with _SERVICES_LOCK:
        service = _SERVICES.get(key)
        if service is None:
            service = RaoHostService(key)
            _SERVICES[key] = service
        return service


def close_all_services() -> None:
    """Stop every worker subprocess (registered with atexit)."""

    with _SERVICES_LOCK:
        for service in _SERVICES.values():
            service.close()


def reset_services() -> None:
    """Drop all host state (tests and fresh runs)."""

    with _SERVICES_LOCK:
        for service in _SERVICES.values():
            service.close()
        _SERVICES.clear()


atexit.register(close_all_services)


# --------------------------------------------------------------------------- #
# JAX boundary                                                                #
# --------------------------------------------------------------------------- #
def _primal_callback(key: _ServiceKey, eps: Array, gamma: Array):
    n = key.n_arc + key.n_bell
    shapes = (
        jax.ShapeDtypeStruct((n,), jnp.float64),
        jax.ShapeDtypeStruct((n,), jnp.float64),
        jax.ShapeDtypeStruct((2,), jnp.float64),
    )

    def host(e, g):
        return _service(key).primal(float(e), float(g))

    return jax.pure_callback(host, shapes, eps, gamma,
                             vmap_method="sequential")


def _jacobian_callback(key: _ServiceKey, eps: Array, gamma: Array):
    n = key.n_arc + key.n_bell
    shapes = (
        jax.ShapeDtypeStruct((n, 2), jnp.float64),
        jax.ShapeDtypeStruct((n, 2), jnp.float64),
    )

    def host(e, g):
        jx, jr = _service(key).jacobian(float(e), float(g))
        return np.asarray(jx, np.float64), np.asarray(jr, np.float64)

    return jax.pure_callback(host, shapes, eps, gamma,
                             vmap_method="sequential")


def _stations_impl(key, eps, gamma):
    return _primal_callback(key, eps, gamma)


_stations = jax.custom_vjp(_stations_impl, nondiff_argnums=(0,))


def _stations_fwd(key, eps, gamma):
    out = _primal_callback(key, eps, gamma)
    return out, (eps, gamma)


def _stations_bwd(key, residual, cotangent):
    eps, gamma = residual
    gx, gr, _gaux = cotangent
    jx, jr = _jacobian_callback(key, eps, gamma)
    d_eps = jnp.sum(gx * jx[:, 0]) + jnp.sum(gr * jr[:, 0])
    d_gamma = jnp.sum(gx * jx[:, 1]) + jnp.sum(gr * jr[:, 1])
    return (d_eps.astype(eps.dtype), d_gamma.astype(gamma.dtype))


_stations.defvjp(_stations_fwd, _stations_bwd)


def _lmin_callback(key: _ServiceKey, eps: Array, gamma: Array):
    def host(e, g):
        return np.asarray(_service(key).minimum_length(float(e), float(g))[:3],
                          np.float64)

    return jax.pure_callback(host, jax.ShapeDtypeStruct((3,), jnp.float64),
                             eps, gamma, vmap_method="sequential")


def _lmin_impl(key, eps, gamma):
    return _lmin_callback(key, eps, gamma)[0]


_minimum_length = jax.custom_vjp(_lmin_impl, nondiff_argnums=(0,))


def _lmin_fwd(key, eps, gamma):
    out = _lmin_callback(key, eps, gamma)
    return out[0], (out[1], out[2])


def _lmin_bwd(key, residual, cotangent):
    d_eps, d_gamma = residual
    return (cotangent * d_eps, cotangent * d_gamma)


_minimum_length.defvjp(_lmin_fwd, _lmin_bwd)


def _cf_multiplier_callback(key: _ServiceKey, eps: Array, gamma: Array):
    def host(e, g):
        return np.asarray(_service(key).cf_multiplier(float(e), float(g)),
                          np.float64)

    return jax.pure_callback(host, jax.ShapeDtypeStruct((), jnp.float64),
                             eps, gamma, vmap_method="sequential")


def _cf_multiplier_derivative_callback(key: _ServiceKey, eps: Array, gamma: Array):
    def host(e, g):
        return np.asarray(
            _service(key).cf_multiplier_derivative(float(e), float(g)),
            np.float64,
        )

    return jax.pure_callback(host, jax.ShapeDtypeStruct((2,), jnp.float64),
                             eps, gamma, vmap_method="sequential")


def _cf_multiplier_impl(key, eps, gamma):
    return _cf_multiplier_callback(key, eps, gamma)


#: IBR-53 M11: the DEF short-nozzle Cf multiplier as a JAX value.  Its
#: derivative is formed lazily in the backward pass (rejected trial points
#: cost no derivative solves), like the station Jacobian.
_cf_multiplier_value = jax.custom_vjp(_cf_multiplier_impl, nondiff_argnums=(0,))


def _cf_multiplier_fwd(key, eps, gamma):
    return _cf_multiplier_callback(key, eps, gamma), (eps, gamma)


def _cf_multiplier_bwd(key, residual, cotangent):
    eps, gamma = residual
    d = _cf_multiplier_derivative_callback(key, eps, gamma)
    return ((cotangent * d[0]).astype(eps.dtype),
            (cotangent * d[1]).astype(gamma.dtype))


_cf_multiplier_value.defvjp(_cf_multiplier_fwd, _cf_multiplier_bwd)


# --------------------------------------------------------------------------- #
# Provider                                                                    #
# --------------------------------------------------------------------------- #
def _model_identity(provider: "RaoBVPContourProvider") -> str:
    payload = {
        "provider_id": provider.provider_id,
        "model_code": provider.model_code,
        "backend": WALL_STATIONS_BACKEND,
        "wall_stations_model_version": _ws.MODEL_VERSION,
        "wall_stations_backend": _ws.BACKEND,
        "resolution": provider.resolution,
        "profile": RESOLUTION_PROFILES[provider.resolution],
        "rt_canonical": RT_CANONICAL,
        "short_nozzle_policy": provider.short_nozzle_policy,
        "derivative_basis": "fd_resolve",
        "fd_steps": FD_STEPS,
        "eps_domain": PROVIDER_EPS_DOMAIN,
        "gamma_domain": PROVIDER_GAMMA_DOMAIN,
        "admissibility": _ws.ADMISSIBILITY_CRITERIA,
        "minimum_length_slot": MINIMUM_LENGTH_SOURCE,
        "minimum_length_eps_nodes": MINIMUM_LENGTH_EPS_NODES,
        "minimum_length_gamma_nodes": MINIMUM_LENGTH_GAMMA_NODES,
        "minimum_length_twist": MINIMUM_LENGTH_TWIST,
    }
    # Appended only when not the default, so default identities do not move
    # with an option the run does not use.
    if provider.reliability_policy != "report":
        payload["reliability_policy"] = provider.reliability_policy
    if provider.bd_interpolation != "linear":
        payload["bd_interpolation"] = provider.bd_interpolation
    if provider.gamma_derivative is not None:
        payload["gamma_derivative"] = provider.gamma_derivative
    if provider.short_nozzle_policy == "def":
        # IBR-53 M11: the 'def' policy's model is per-design family
        # selection; whether the solver serves the DEF family (read at call
        # time) changes every design below L_min, so it is part of the
        # identity, as is the multiplier definition.
        payload["def_family_available"] = def_family_available()
        payload["def_family_selection"] = "predict_lmin_then_solver_verdict"
        payload["def_cf_multiplier"] = "cf_vac_cde/cf_vac_boundary"
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    return (f"{provider.provider_id}:{WALL_STATIONS_BACKEND}:"
            f"{provider.resolution}:{provider.short_nozzle_policy}:{digest}")


@dataclass(frozen=True)
class RaoBVPContourProvider:
    """Fixed-end Rao/MOC variational BVP as the MDO divergent contour.

    ``gamma_derivative``: None (default) resolves per mission: True when the
    mission carries a CEA property table (gamma then varies with Pc and O/F
    and its derivative is a real gradient path), False for the constant
    property fallback (gamma is a constant, so its derivative would cost two
    solves per design and multiply zero).  A caller that passes non-constant
    ``surfaces=`` to ``solve_engine`` with a table-less mission must set it
    to True explicitly.  With it, the L >= L_min row uses the 2-D
    (eps, gamma) table (MINIMUM_LENGTH_GAMMA_NODES).

    ``short_nozzle_policy``: 'constrain' (default) requests only valid-region
    contours; designs shorter than Rao's minimum length return the typed
    RAO_MINIMUM_LENGTH outcome, and the hard L >= L_min(eps; gamma) row
    (slot 2 of chart_domain_violation) gives the NLP its gradient.  'def'
    (IBR-53 M11) selects the family PER DESIGN: the L_min row predicts it
    (L% >= L_min -> valid, below -> the Rao, Beck & Booth 1999 discontinuous-
    exit-flow family), then the solver's verdict decides (a valid request
    answered minimum_length/invalid_region is re-requested as DEF; a DEF
    request answered valid_region is re-requested as valid; never any other
    substitution).  A DEF contour carries the Cf multiplier
    cf_vac_cde / cf_vac_boundary (:meth:`cf_multiplier`).  While the solver
    does not serve the DEF family (:func:`def_family_available` False) the
    'def' policy answers designs below L_min with the typed
    RAO_DEF_UNAVAILABLE outcome, keeps the L_min row active, routes the
    others to the valid family and its multiplier is the Python 1.0; once
    available, the L_min row is relaxed (DEF extends the design space below
    it, rao1999.pdf PDF p5).

    ``reliability_policy``: 'report' (default) records the solved contour's
    reliability; 'require_promoted' refuses a contour whose reliability is
    below PROMOTED_RELIABILITIES with the typed RAO_NOT_PROMOTED outcome.
    The ladder is the valid family's; a DEF contour (reliability
    wall_stations.DEF_RELIABILITY, not on the ladder) is therefore refused
    under 'require_promoted' -- an explicit outcome pending the owner's
    decision on a DEF promotion rule.

    ``lmin_cache_path``: optional JSON file of solved L_min table nodes,
    keyed by the L_min model identity and written atomically, so later runs
    (or split runs) reuse nodes instead of re-solving them.  Storage only;
    not part of the model identity.

    ``bd_interpolation`` (IBR-53 M13): the solver's D-placement rule on BD,
    'linear' (default, the solver default) or 'c1' (cubic Hermite in BD arc
    length, which removes the d(theta_B)/dp kink when D crosses a BD node).
    Part of the memo key, the L_min node identity (when not 'linear') and
    the model identity.
    """

    resolution: str = "prod24"
    short_nozzle_policy: str = "constrain"
    gamma_derivative: bool | None = None
    worker: str = "subprocess"
    provider_id: str = RAO_BVP_PROVIDER_ID
    model_code: int = RAO_BVP_MODEL_CODE
    reliability_policy: str = "report"
    lmin_cache_path: str | None = None
    bd_interpolation: str = "linear"

    def __post_init__(self) -> None:
        if not isinstance(self.resolution, str) or self.resolution not in RESOLUTION_PROFILES:
            raise ValueError(
                f"unknown Rao BVP resolution {self.resolution!r}; available: "
                f"{tuple(RESOLUTION_PROFILES)}"
            )
        if self.short_nozzle_policy not in SHORT_NOZZLE_POLICIES:
            raise ValueError(
                f"short_nozzle_policy must be one of {SHORT_NOZZLE_POLICIES}; "
                f"got {self.short_nozzle_policy!r}"
            )
        if self.worker not in WORKER_MODES:
            raise ValueError(
                f"worker must be one of {WORKER_MODES}; got {self.worker!r}"
            )
        if self.gamma_derivative is not None and not isinstance(
            self.gamma_derivative, bool
        ):
            raise ValueError("gamma_derivative must be None or a bool")
        if self.reliability_policy not in RELIABILITY_POLICIES:
            raise ValueError(
                f"reliability_policy must be one of {RELIABILITY_POLICIES}; "
                f"got {self.reliability_policy!r}"
            )
        if self.lmin_cache_path is not None and (
            not isinstance(self.lmin_cache_path, str) or not self.lmin_cache_path.strip()
        ):
            raise ValueError("lmin_cache_path must be None or a non-empty path")
        if self.bd_interpolation not in BD_INTERPOLATIONS:
            raise ValueError(
                f"bd_interpolation must be one of {BD_INTERPOLATIONS}; got "
                f"{self.bd_interpolation!r}"
            )
        if self.provider_id != RAO_BVP_PROVIDER_ID or (
            self.model_code != RAO_BVP_MODEL_CODE
        ):
            raise ValueError("RaoBVPContourProvider identity is fixed")

    @property
    def model_identity(self) -> str:
        return _model_identity(self)

    def service_key(self, mission: MissionSpec,
                    topo: GridTopology = GridTopology()) -> _ServiceKey:
        n_arc = max(topo.n_div // 3, 2)
        n_bell = topo.n_div + 1 - n_arc
        gamma_derivative = (
            bool(mission.cea_table_path) if self.gamma_derivative is None
            else bool(self.gamma_derivative)
        )
        return _ServiceKey(
            length_pct=float(mission.length_pct),
            ru_over_rt=float(mission.throat_ru_factor),
            rd_over_rt=float(mission.throat_rd_factor),
            n_arc=int(n_arc), n_bell=int(n_bell),
            resolution=self.resolution,
            short_nozzle_policy=self.short_nozzle_policy,
            gamma_derivative=gamma_derivative,
            worker=self.worker,
            reliability_policy=self.reliability_policy,
            lmin_cache_path=(None if self.lmin_cache_path is None
                             else os.path.abspath(self.lmin_cache_path)),
            def_available=(self.short_nozzle_policy == "def"
                           and def_family_available()),
            bd_interpolation=self.bd_interpolation,
        )

    def host_service(self, mission: MissionSpec,
                     topo: GridTopology = GridTopology()) -> RaoHostService:
        return _service(self.service_key(mission, topo))

    def statistics(self, mission: MissionSpec,
                   topo: GridTopology = GridTopology()) -> dict:
        stats = self.host_service(mission, topo).statistics()
        stats["model_identity"] = self.model_identity
        return stats

    def contour_report(self, mission: MissionSpec, eps: float, gamma: float,
                       topo: GridTopology = GridTopology()) -> dict:
        """The 'contour_provider' report of one design (IBR-53 M10).

        Provider identity and options, the design's contour diagnostics
        (theta_B, theta_max, theta_E, reliability, admissibility, failing
        gates, internal shock, 2-D CDE vacuum Cf, wall model identity) and
        the run's provider statistics (memo hits, solve times, worker peak
        RSS -- 0 in in-process mode, where no worker process exists).
        """

        service = self.host_service(mission, topo)
        design = service.contour_report(float(eps), float(gamma))
        return {
            "provider_id": self.provider_id,
            "model_identity": self.model_identity,
            "backend": WALL_STATIONS_BACKEND,
            "resolution": self.resolution,
            "short_nozzle_policy": self.short_nozzle_policy,
            "reliability_policy": self.reliability_policy,
            "bd_interpolation": self.bd_interpolation,
            "def_family_available": service.key.def_available,
            "gamma_derivative": service.key.gamma_derivative,
            "design": design,
            "statistics": service.statistics(),
        }

    def cf_multiplier(self, *, eps: Array, gamma: Any,
                      mission: MissionSpec,
                      topo: GridTopology = GridTopology()) -> "float | Array":
        """Short-nozzle thrust-coefficient multiplier (IBR-53 M11).

        ``gamma`` is a zero-argument callable (nozzle.contour_cf_multiplier)
        or a value.

        The PYTHON float 1.0 for 'constrain' and for 'def' while the solver
        does not serve the DEF family: no design can then carry a DEF
        contour, the valid-region contour is the one the quasi-1D thrust
        closure already describes, and a Python 1.0 leaves the engine's
        traced program unchanged (bitwise).  For 'def' with the DEF family
        available, a traced value from the host service: exactly 1.0 at a
        valid-family (or refused) design and cf_vac_cde / cf_vac_boundary
        at a DEF design, with its derivative formed lazily (custom_vjp).
        The host solve it triggers is the same memo entry the contour
        evaluation after the outer root hits (same eps and gamma).
        """

        if self.short_nozzle_policy != "def" or not def_family_available():
            return 1.0
        key = self.service_key(mission, topo)
        g = gamma() if callable(gamma) else gamma
        return _cf_multiplier_value(
            key, jnp.asarray(eps, dtype=jnp.float64),
            jnp.asarray(mission.gamma if g is None else g, dtype=jnp.float64),
        )

    def design_space(self, mission: MissionSpec,
                     base: tuple[VariableSpec, ...]) -> tuple[VariableSpec, ...]:
        """Replace the chart-box eps window with the provider domain."""

        lo, hi = PROVIDER_EPS_DOMAIN
        out = []
        for spec in base:
            if spec.name == "eps":
                ref = spec.ref()
                out.append(VariableSpec("eps", lo, hi, min(max(ref, lo), hi)))
            else:
                out.append(spec)
        return tuple(out)

    def evaluate(
        self,
        *,
        Rt: Array,
        eps: Array,
        mission: MissionSpec,
        topo: GridTopology,
        gamma: Array | None,
    ) -> ContourOutcome:
        Rt = jnp.asarray(Rt, dtype=jnp.float64)
        eps = jnp.asarray(eps, dtype=jnp.float64)
        gamma = jnp.asarray(
            mission.gamma if gamma is None else gamma, dtype=jnp.float64
        )
        key = self.service_key(mission, topo)
        xw, rw, aux = _stations(key, eps, gamma)
        code = jnp.round(aux[0]).astype(jnp.int32)
        host_ok = code == int(ContourOutcomeReason.AVAILABLE)

        Re = Rt * jnp.sqrt(eps)
        L_div = (mission.length_pct / 100.0) * (Re - Rt) / jnp.tan(
            jnp.deg2rad(15.0)
        )
        n = key.n_arc + key.n_bell
        # Exact throat and exit stations (the same expressions as TOP).
        x_bvp = (Rt * xw).at[0].set(0.0).at[-1].set(L_div)
        r_bvp = (Rt * rw).at[0].set(Rt).at[-1].set(Re)
        # Finite straight-cone shape carrier for a typed failure (never TOP).
        s = jnp.linspace(0.0, 1.0, n)
        x_car = s * L_div
        r_car = Rt + s * (Re - Rt)
        x_dv = jnp.where(host_ok, x_bvp, x_car)
        r_dv = jnp.where(host_ok, r_bvp, r_car)

        lo, hi = PROVIDER_EPS_DOMAIN
        length_pct = jnp.asarray(mission.length_pct, dtype=jnp.float64)
        # Slot 2 is the L >= L_min(eps; gamma) row (IBR-53 W4/M3), in
        # percent of the 15-deg cone like the other length slots.  With the
        # placeholder source it is the inactive -L%; designs below the minimum
        # length are refused by the typed RAO_MINIMUM_LENGTH outcome in
        # either case.
        # Under the 'def' policy with the DEF family served, DEF contours
        # exist below the minimum length (rao1999.pdf PDF p5), so the row is
        # relaxed; while DEF is not served the row stays active, so designs
        # below L_min are cut by a gradient and not only by the typed
        # RAO_DEF_UNAVAILABLE outcome.
        if (MINIMUM_LENGTH_SOURCE == "wall_stations.rao_minimum_length"
                and not key.def_available):
            l_min = _minimum_length(key, eps, gamma)
        else:
            l_min = jnp.zeros((), dtype=jnp.float64)
        domain = jnp.stack([
            lo - eps,
            eps - hi,
            l_min - length_pct,
            length_pct - 100.0,
        ])
        grid = assemble_station_grid(
            Rt, eps, mission, topo, x_dv, r_dv,
            chart_domain_violation=domain, gamma=gamma,
        )
        finite = jnp.all(jnp.stack([
            jnp.all(jnp.isfinite(grid.x)), jnp.all(jnp.isfinite(grid.r)),
            jnp.all(jnp.isfinite(grid.area_ratio)),
            jnp.all(jnp.isfinite(grid.mach)), jnp.all(jnp.isfinite(grid.dseg)),
            jnp.isfinite(grid.wall_monotonic_margin),
        ]))
        available = host_ok & finite
        reason = jnp.where(
            host_ok & ~finite,
            int(ContourOutcomeReason.NONFINITE_GEOMETRY),
            code,
        ).astype(jnp.int32)
        return ContourOutcome(
            grid=grid,
            available=available,
            infeasible=~available,
            reason_code=reason,
            provider_model_code=jnp.asarray(self.model_code, dtype=jnp.int32),
        )


def provider_for_mission(provider: RaoBVPContourProvider,
                         mission: MissionSpec) -> RaoBVPContourProvider:
    """Resolve ``gamma_derivative=None`` against a mission (for reports)."""

    if provider.gamma_derivative is not None:
        return provider
    return replace(provider, gamma_derivative=bool(mission.cea_table_path))


def host_solver_options(provider: RaoBVPContourProvider) -> dict[str, Any]:
    """Options for the authoritative host re-evaluation of the BVP nozzle.

    Forwarded to ``postprocess.reevaluate(contour_method=
    'rao_variational_moc', host_rao_solver_options=...)`` so reports and CAD
    describe the same Rao profile the optimizer used, not a Bezier.
    """

    profile = RESOLUTION_PROFILES[provider.resolution]
    return {
        "n_control": int(profile["n_control"]),
        "n_kernel": int(profile["n_kernel"]),
        "max_nfev": int(profile["max_nfev"]),
        "evaluate_moc": True,
        "starting_line_method": profile["starting_line_method"],
        "wall_method": profile["wall_method"],
        "kernel_d_fraction_max": float(profile["kernel_d_fraction_max"]),
        "physics_weight": float(profile["physics_weight"]),
        "kernel_dtheta_limit_deg": float(profile["kernel_dtheta_limit_deg"]),
        "exact_d_attachment": bool(profile["exact_d_attachment"]),
        "bd_interpolation": provider.bd_interpolation,
    }


__all__ = [
    "BD_INTERPOLATIONS",
    "DEF_FAMILY_AVAILABLE",
    "FAILED_SOLVE_LOG_MAX",
    "FD_REL_STEP_EPS",
    "FD_STEP_GAMMA",
    "FD_STEPS",
    "KEY_REL_QUANTUM",
    "LMIN_CACHE_FORMAT",
    "MEMO_MAX_ENTRIES",
    "MINIMUM_LENGTH_EPS_NODES",
    "MINIMUM_LENGTH_GAMMA_NODES",
    "MINIMUM_LENGTH_SOURCE",
    "MINIMUM_LENGTH_SOURCES",
    "MINIMUM_LENGTH_TWIST",
    "PROMOTED_RELIABILITIES",
    "PROVIDER_EPS_DOMAIN",
    "PROVIDER_GAMMA_DOMAIN",
    "RELIABILITY_POLICIES",
    "RESOLUTION_PROFILES",
    "RT_CANONICAL",
    "RaoBVPContourProvider",
    "RaoHostService",
    "SHORT_NOZZLE_POLICIES",
    "WALL_STATIONS_BACKEND",
    "WALL_STATIONS_BACKENDS",
    "WORKER_MAX_RSS_GB",
    "WORKER_MAX_SOLVES",
    "close_all_services",
    "def_family_available",
    "host_derivatives",
    "host_minimum_length",
    "host_solve",
    "host_solver_options",
    "provider_for_mission",
    "reset_services",
]


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        raise SystemExit(_worker_main())
    raise SystemExit("usage: python -m lrekit.optimization.rao_bvp_provider --worker")
