"""Typed contour-provider seam for the differentiable engine MDO.

Two providers are registered.  The default is the fixed-topology analytic
TOP/Bézier construction implemented in :mod:`raosim.mdo.grid` (chart domain
eps 5-50).  ``rao_bvp_fixed_end`` (IBR-53 W6, owner direction 2026-12-13) is
the fixed-end Rao/MOC variational BVP wrapped as a host callback whose
derivatives are central differences of warm-started re-solves (interim
basis 'fd_resolve'); it lives in
:mod:`lrekit.optimization.rao_bvp_provider` and is selected explicitly, never
as a fallback.  This module gives both a stable provider boundary and an
explicit outcome contract so a provider can report failure without being
silently replaced by the analytic contour.

Provider failures still carry a finite, fixed-shape ``StationGrid`` supplied by
the provider.  That grid is a shape carrier which lets the coupled evaluation
finish and report the candidate.  ``available`` and ``infeasible`` decide
whether the geometry may be accepted; consumers must never infer availability
from finite coordinates or from NaN sentinels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, NamedTuple, Protocol, runtime_checkable

import lrekit.numerics.jax  # noqa: F401 -- configure JAX x64 before array creation
import jax.numpy as jnp

from lrekit.optimization.grid import GridTopology, StationGrid, build_station_grid
from lrekit.optimization.schema import (
    MissionSpec,
    VariableSpec,
    default_design_space,
)

Array = jnp.ndarray

ANALYTIC_TOP_PROVIDER_ID = "rao_top_bezier_fixed_topology"
ANALYTIC_TOP_MODEL_CODE = 1
#: Fixed-end Rao/MOC variational BVP provider (IBR-53 W6).
RAO_BVP_PROVIDER_ID = "rao_bvp_fixed_end"
RAO_BVP_MODEL_CODE = 2
REGISTERED_CONTOUR_PROVIDER_IDS = (ANALYTIC_TOP_PROVIDER_ID, RAO_BVP_PROVIDER_ID)


class ContourOutcomeReason(IntEnum):
    """JAX-safe reason codes returned by a contour provider.

    Codes 3-9 belong to the Rao BVP provider.  ``RAO_DERIVATIVE_UNAVAILABLE``
    is never a primal outcome (derivatives are formed lazily, after the
    primal); it labels refused Jacobian columns in the provider statistics.
    """

    AVAILABLE = 0
    PROVIDER_REPORTED_INFEASIBLE = 1
    NONFINITE_GEOMETRY = 2
    #: Requested length below Rao's valid-region minimum (rao1999.pdf PDF p5).
    RAO_MINIMUM_LENGTH = 3
    #: Fixed-end theta_B seed neither found a root nor proved none exists.
    RAO_SEED_UNRESOLVED = 4
    #: Any other solver or admissibility failure (incl. endpoint mismatch).
    RAO_SOLVE_FAILED = 5
    RAO_DERIVATIVE_UNAVAILABLE = 6
    #: (eps, gamma) outside the provider's evidence-backed domain.
    OUTSIDE_PROVIDER_DOMAIN = 7
    #: Short-nozzle policy 'def' and the design is below Rao's minimum
    #: length, but the Rao 1999 DEF family is not served by the solver
    #: (wall_stations.DEF_FAMILY_AVAILABLE False), a DEF stage failed, or
    #: the DEF contour's Cf multiplier could not be formed (IBR-53 M11).
    RAO_DEF_UNAVAILABLE = 8
    #: Reliability policy 'require_promoted' and the solved contour's
    #: reliability is below rao_variational_residual_solved (IBR-53 M10).
    RAO_NOT_PROMOTED = 9


class ContourOutcome(NamedTuple):
    """Fixed-shape numerical result from one contour-provider evaluation.

    ``grid`` remains present when the provider reports failure so downstream
    arrays keep their static topology.  Such a grid is not an accepted contour:
    the scalar boolean leaves and ``reason_code`` are authoritative.
    """

    grid: StationGrid
    available: Array
    infeasible: Array
    reason_code: Array
    provider_model_code: Array


@runtime_checkable
class ContourProvider(Protocol):
    """Seam for a future fixed-topology contour implementation.

    The variational contour is intentionally not registered here yet.  A
    provider must return a :class:`ContourOutcome`, including its own failure
    shape carrier; the adapter never catches failure and substitutes TOP.
    """

    provider_id: str
    model_code: int

    def evaluate(
        self,
        *,
        Rt: Array,
        eps: Array,
        mission: MissionSpec,
        topo: GridTopology,
        gamma: Array | None,
    ) -> ContourOutcome:
        ...


ContourProviderSelection = ContourProvider | str | None


def _grid_is_finite(grid: StationGrid) -> Array:
    return jnp.all(jnp.stack([
        jnp.all(jnp.isfinite(grid.x)),
        jnp.all(jnp.isfinite(grid.r)),
        jnp.all(jnp.isfinite(grid.area_ratio)),
        jnp.all(jnp.isfinite(grid.mach)),
        jnp.all(jnp.isfinite(grid.dseg)),
        jnp.all(jnp.isfinite(grid.chart_domain_violation)),
        jnp.isfinite(grid.wall_monotonic_margin),
    ]))


@dataclass(frozen=True)
class AnalyticTOPContourProvider:
    """Adapter for the existing analytic TOP fixed-topology path."""

    provider_id: str = ANALYTIC_TOP_PROVIDER_ID
    model_code: int = ANALYTIC_TOP_MODEL_CODE

    def evaluate(
        self,
        *,
        Rt: Array,
        eps: Array,
        mission: MissionSpec,
        topo: GridTopology,
        gamma: Array | None,
    ) -> ContourOutcome:
        # This exact call is the pre-adapter implementation.  Keeping contour
        # construction in grid.py makes the default path bit-identical.
        grid = build_station_grid(Rt, eps, mission, topo, gamma=gamma)
        finite = _grid_is_finite(grid)
        return ContourOutcome(
            grid=grid,
            available=finite,
            infeasible=~finite,
            reason_code=jnp.where(
                finite,
                int(ContourOutcomeReason.AVAILABLE),
                int(ContourOutcomeReason.NONFINITE_GEOMETRY),
            ).astype(jnp.int32),
            provider_model_code=jnp.asarray(self.model_code, dtype=jnp.int32),
        )


DEFAULT_CONTOUR_PROVIDER = AnalyticTOPContourProvider()


def resolve_contour_provider(
    provider: ContourProviderSelection = None,
) -> ContourProvider:
    """Resolve a registered provider without any fallback substitution."""

    if provider is None:
        return DEFAULT_CONTOUR_PROVIDER
    if isinstance(provider, str):
        if provider == ANALYTIC_TOP_PROVIDER_ID:
            return DEFAULT_CONTOUR_PROVIDER
        if provider == RAO_BVP_PROVIDER_ID:
            from lrekit.optimization.rao_bvp_provider import (
                RaoBVPContourProvider,
            )

            return RaoBVPContourProvider()
        raise ValueError(
            f"unknown MDO contour provider {provider!r}; the registered "
            f"providers are {REGISTERED_CONTOUR_PROVIDER_IDS!r}"
        )
    if not isinstance(provider, ContourProvider):
        raise TypeError(
            "contour provider must implement provider_id, model_code, and "
            "evaluate(...) -> ContourOutcome"
        )
    return provider


def provider_design_space(
    mission: MissionSpec | None,
    provider: ContourProviderSelection = None,
    *,
    base: tuple[VariableSpec, ...] | None = None,
) -> tuple[VariableSpec, ...]:
    """Mission design space with the provider's own model-validity windows.

    ``base`` defaults to ``default_design_space(mission)``; callers that own
    their base space (``nlp._OptimizationSpace``) pass it.  The default (TOP)
    provider returns the base unchanged, so its eps box stays the chart box.
    A provider exposing ``design_space(mission, base)`` (the Rao BVP provider
    widens eps to its evidence-backed domain) replaces only the entries it
    owns; schema.py is not edited.
    """

    if base is None:
        base = default_design_space(mission)
    if provider is None:
        return base
    selected = resolve_contour_provider(provider)
    adjust = getattr(selected, "design_space", None)
    if adjust is None or mission is None:
        return base
    return tuple(adjust(mission, base))


def evaluate_contour(
    Rt: Array,
    eps: Array,
    mission: MissionSpec,
    topo: GridTopology = GridTopology(),
    *,
    gamma: Array | None = None,
    provider: ContourProviderSelection = None,
) -> ContourOutcome:
    """Evaluate one provider and normalize its scalar outcome leaves.

    Provider exceptions and malformed results propagate.  Treating either as
    a request for the analytic contour would be an unauthorized model switch.
    A provider that cannot construct an admissible contour must return a typed
    infeasible outcome with its own fixed-shape carrier grid.
    """

    selected = resolve_contour_provider(provider)
    outcome = selected.evaluate(
        Rt=Rt, eps=eps, mission=mission, topo=topo, gamma=gamma
    )
    if not isinstance(outcome, ContourOutcome):
        raise TypeError(
            f"contour provider {selected.provider_id!r} returned "
            f"{type(outcome).__name__}, not ContourOutcome"
        )
    return ContourOutcome(
        grid=outcome.grid,
        available=jnp.asarray(outcome.available, dtype=jnp.bool_),
        infeasible=jnp.asarray(outcome.infeasible, dtype=jnp.bool_),
        reason_code=jnp.asarray(outcome.reason_code, dtype=jnp.int32),
        provider_model_code=jnp.asarray(
            outcome.provider_model_code, dtype=jnp.int32
        ),
    )


def contour_cf_multiplier(
    provider: ContourProviderSelection,
    *,
    eps: Array,
    gamma: "Callable[[], Array]",
    mission: MissionSpec,
    topo: GridTopology = GridTopology(),
) -> "float | Array":
    """Thrust-coefficient multiplier of the selected provider (IBR-53 M11).

    ``Cf = eta_CF * Cf_ideal * multiplier`` in the engine's thrust closure.
    ``gamma`` is a zero-argument callable returning the chamber gamma, so a
    provider that does not need it adds no operation to the traced program.
    A provider without a ``cf_multiplier`` hook (the analytic TOP provider)
    returns the PYTHON float 1.0, which the engine elides, so its traced
    program is unchanged.  The Rao BVP provider returns the Python 1.0 for
    'constrain' (and for 'def' while the solver does not serve the DEF
    family); under 'def' with the DEF family served it returns a traced
    multiplier: 1.0 at valid-family designs, cf_vac_cde(DEF) /
    cf_vac_boundary at DEF designs (IBR-53 M11).  ``topo`` is the engine's
    station topology, so the multiplier shares the contour's host memo.
    """

    selected = resolve_contour_provider(provider)
    hook = getattr(selected, "cf_multiplier", None)
    if hook is None:
        return 1.0
    return hook(eps=eps, gamma=gamma, mission=mission, topo=topo)


def is_unit_cf_multiplier(value: object) -> bool:
    """True for the Python float 1.0 the engine elides (no traced multiply)."""

    return type(value) is float and value == 1.0


__all__ = [
    "ANALYTIC_TOP_MODEL_CODE",
    "ANALYTIC_TOP_PROVIDER_ID",
    "RAO_BVP_MODEL_CODE",
    "RAO_BVP_PROVIDER_ID",
    "REGISTERED_CONTOUR_PROVIDER_IDS",
    "provider_design_space",
    "AnalyticTOPContourProvider",
    "ContourOutcome",
    "ContourOutcomeReason",
    "ContourProvider",
    "ContourProviderSelection",
    "DEFAULT_CONTOUR_PROVIDER",
    "contour_cf_multiplier",
    "evaluate_contour",
    "is_unit_cf_multiplier",
    "resolve_contour_provider",
]
