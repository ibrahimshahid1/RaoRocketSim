"""
raosim.mdo — multidisciplinary-feasible (MDF) differentiable engine MDO layer.

Implements docs/subsystems/S13-engine-mdo-and-requirements/DIFFERENTIABLE_ENGINE_MDO_PLAN.md (§10 architecture, §12 build
order).  This package is a *pure-numerical* layer: no CAD, no file I/O in the
differentiated path, no host callbacks inside jitted code (plan rule 10 and
Phase-1 gate).  CAD/reporting stays downstream in the existing LREKit workflow.

Build state (see the plan's §11 tracker):

* Phase 1 — ``schema.py`` + ``scaling.py``: design-variable pytrees, bounds,
  affine scaling, jit/jacfwd-clean evaluate.                      [this commit]
* Phase 2 — ``properties.py``: chamber-property surfaces on the C2
  not-a-knot ``spline_table.TensorSpline2D`` (ln Pc x O/F) over the packaged
  NASA CEA 3.3.4 frozen-chamber v2 tables from the offline generator
  ``scripts/generate_chamber_tables.py`` (IBR-54; replaced the C1 PCHIP
  surfaces and the RocketCEA sampler).
* Phases 3–7 — ``assembly.py``: the walking-skeleton coupled residual
  R(y, x) = 0 (analytic nozzle + throat thermal + injector/pump/battery
  algebra) solved with a square Newton root-find and differentiated via the
  implicit function theorem.
* Phase 4a — ``grid.py`` + ``cooling.py``: fixed-topology station grid and the
  1-D+fin regen residual (Bartz/Sieder-Tate/land-fin, counterflow upwind march)
  solved for the stationwise wall temperatures; exposes the channel-fit and
  SP-8087 RP-1 coking (T_wc ≤ 728 K) constraints.
* Phase 5 — ``injector.py``: closed-form pintle block (orifice/TMR/blockage/
  spray) with the Son-2017 movable-pintle two-branch minimum area and the chug
  screen.
* Phase 6 — ``pump.py``: pump/electric-feed block with a C¹ efficiency-vs-
  specific-speed surrogate (replacing the binned ``pumps.py`` estimator),
  meanline duty/NPSH/tip-speed screens, and the Lee-2021 battery epigraph.
* Phase 7 — ``engine.py``: the coupled whole-engine solve ``solve_engine`` —
  all four blocks in one differentiable evaluation with the cooling Δp → pump
  hydraulic edge closed and an optional spray→η_c* fixed point (default frozen +
  ablation).  Surfaced via the ``--engine-mdo`` CLI flag.
* Phase 8/9 — ``nlp.py``: the ε-constraint hard-constrained NLP ``solve_min_mass``
  / ``pareto_frontier`` — min smooth electric-feed objective mass s.t. Isp ≥
  floor and every enforced margin ≥ 0, over the 10-variable unit-box design
  vector, exact JAX Jacobians → SLSQP.  Results also retain the exact installed
  electric-package mass as a distinct reporting quantity.
  Surfaced via ``--engine-mdo-optimize``.
* Output contracts — ``state.py`` provides a fixed-shape pure-JAX
  ``EngineState``; ``snapshot.py`` and ``postprocess.py`` map MDO and
  traditional results into one versioned host contract, run the authoritative
  nozzle/electric-pump re-evaluation, and compare common scalars/profiles.

Hard rules inherited from the plan (§0.1): discrete choices are enumerated
outside the traced core; converged implicit states are differentiated by the
IFT rather than by unrolling solver iterations; non-smooth reporting branches
remain explicit while conservative smooth envelopes are used where the NLP
requires derivatives; authoritative re-evaluation stays host-side.
"""

from lrekit.optimization.schema import (  # noqa: F401
    DesignLayout,
    DesignVector,
    MissionSpec,
    VariableSpec,
    default_design_space,
    validate_mixture_ratio,
)
from lrekit.optimization.scaling import ScaledSpace  # noqa: F401
from lrekit.optimization.grid import build_station_grid, GridTopology  # noqa: F401
from lrekit.optimization.nozzle import (  # noqa: F401
    ANALYTIC_TOP_PROVIDER_ID,
    AnalyticTOPContourProvider,
    ContourOutcome,
    ContourOutcomeReason,
    ContourProvider,
    evaluate_contour,
    resolve_contour_provider,
)
from lrekit.optimization.contour_validation import (  # noqa: F401
    ContourDiscrepancy,
    ContourDiscrepancyTolerances,
    CONTOUR_COMPARISON_POLICY_ID,
    RaoDomainEvidence,
    VARIATIONAL_CONTOUR_MODEL_ID,
    VARIATIONAL_FORMULATION,
    VARIATIONAL_GAMMA_MODEL_ID,
    VARIATIONAL_SOLVER_SOURCE_ID,
    VARIATIONAL_VALIDATOR_MODEL_ID,
    VARIATIONAL_VALIDATOR_SOURCE_ID,
    VariationalContourValidationOutcome,
    VariationalPostSolveConfig,
    VariationalValidationReason,
    VariationalValidationStatus,
    compare_top_and_variational_contours,
    validate_optimized_top_contour,
)
from lrekit.optimization.cooling import cooling_march, solve_cooling  # noqa: F401
from lrekit.optimization.injector import injector_readouts  # noqa: F401
from lrekit.optimization.pump import (  # noqa: F401
    pump_stream,
    pump_efficiency,
    electric_feed,
    battery_masses,
)
from lrekit.optimization.engine import (  # noqa: F401
    solve_engine,
    engine_outputs,
    ablation_delta,
    EngineResult,
)
from lrekit.optimization.state import (  # noqa: F401
    ENGINE_STATE_SCHEMA_VERSION,
    EngineState,
    InputConventionState,
    engine_state_from_result,
    solve_engine_state,
)
from lrekit.optimization.snapshot import (  # noqa: F401
    CONTRACT_NAME as SNAPSHOT_CONTRACT_NAME,
    CONTRACT_VERSION as SNAPSHOT_CONTRACT_VERSION,
    SNAPSHOT_FIELD_MANIFEST,
    EngineAnalysisSnapshot,
    FieldComparison,
    NormalizedProfile,
    SnapshotComparison,
    SnapshotSection,
    SnapshotValue,
    compare_snapshots,
    snapshot_from_mdo,
    snapshot_from_traditional,
)
from lrekit.optimization.postprocess import (  # noqa: F401
    ReEvaluation,
    reevaluate,
    summarise,
    to_design_input,
)
from lrekit.optimization.nlp import (  # noqa: F401
    solve_min_mass,
    pareto_frontier,
    kkt_check,
    KKTReport,
    NLPResult,
    DEFAULT_ENFORCED,
)
from lrekit.optimization.convergence import (  # noqa: F401
    ReoptimizedRefinementStudy,
    StationRefinementStudy,
    reoptimized_refinement_study,
    station_refinement_study,
)
