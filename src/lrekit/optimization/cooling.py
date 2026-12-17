"""
raosim.mdo.cooling — Phase 4a: 1-D + fin regenerative-cooling residual block.

Physics (plan §6.2, all corpus-anchored, mirroring the audited NumPy oracle in
``raosim.physics``):

* gas side — full Bartz (1957) h_g with the σ property-variation factor
  (``jax.thermal.bartz_hg`` / ``bartz_sigma``, exponents 0.68/0.12 at ω=0.6),
  station Mach/area from ``mdo.grid``; turbulent recovery T_aw with r = Pr^(1/3)
  (``jax.thermal.recovery_temperature``);
* series thermal circuit per station through the hot wall (SP-8087 regen
  framing: coolant, Δp, wall temperature and geometry as one coupled
  allocation), with the rib/land **fin efficiency** η_f = tanh(mH)/(mH),
  m = √(2 h_c/(k_w t_land)), carrying the aspect-ratio (HARCC) trend
  (Huzel & Huang SP-125 §4; Pizzarelli 2011 / Carlile 1992 resolve the same
  first-order mechanism in full 2-D — that is the 4b deepening, not 4a);
* coolant side — Sieder–Tate-form h_c, Nu = C1·Re^0.8·Pr^n·(μ_b/μ_w)^0.14
  (``coolant_side_hc``; registry ``lrekit.core.coolants.COOLANT_CORRELATIONS``).
  Table-backed RP-1 uses NASA SP-125 eq. 4-23 with the RP-1 constant
  (C1 = 0.0214, n = 0.4; PDF p.115 and p.119, id ``sp125_eq4_23_rp1``); the
  constant-property path and other coolants keep the audited
  ``jax.thermal.sieder_tate_hc`` primitive (C1 = 0.027, n = 1/3; Sieder & Tate
  1936; id ``sieder_tate_generic``), selectable for A/B.  The id used is
  recorded in ``CoolingMarch.coolant_correlation_id``; its validity (wall
  below the coolant's pseudo-critical temperature, SP-125 PDF p.115) is the
  hard ``coolant_wall_subcritical`` row.  For a coolant with a sampled property
  table (RP-1: ``lrekit.optimization.coolant_properties``, packaged table
  ``rp1_coolant_interim_v1``) ρ, c_p, μ_b and k are evaluated at the local bulk
  temperature and μ_w at the coolant-side wall temperature, so the property
  ratio is real; for constant-property coolants (``coolant_property_table =
  "constant"`` or a coolant with no packaged table) μ_w = μ_b and the old
  uniform-property path is kept bit-for-bit;
* hydraulics — Darcy Δp with 64/Re laminar and Blasius/Swamee–Jain turbulent
  (explicit, smooth — deliberately not the implicit Colebrook; White §6);
* energy march — ṁ_cool·c_p(T_c)·dT_c/dσ = q″(σ, T_c)·2πr(σ) along the
  coolant path σ, **counterflow** (coolant enters at the nozzle-exit
  manifold, exits at the injector end).  Each of the n−1 wall segments is
  crossed exactly once by one explicit **Heun (trapezoidal
  predictor-corrector, second-order) step** (IBR-54 round 4, scheme id
  ``heun_trapezoidal_v1``): the predictor evaluates the station circuit at
  the upwind node j+1 with the incoming T_c and heated perimeter 2πr_{j+1};
  the corrector evaluates the circuit at node j with the predicted
  temperature and 2πr_j; T_c,j = T_c,j+1 + ½(s₁ + s₂)·Δσ_j.  This replaced
  the first-order upwind step (q and c_p at node j+1 times the segment area
  2πr_j Δσ_j), which on the 23-segment grid charged the large convergent
  segment with the throat-peak flux: +14 % marched heat and a 38-42 K hotter
  jacket outlet than the traditional 645-station march at the two E1 job
  points (IBR-54 round 3, builds/ibr54/arch/r3/march_probe_{upwind,heun}.json);
  with Heun the outlet gap is 6-8 K and halving the segment length moves the
  outlet by < 0.5 K (round 4, builds/ibr54/coolant/r4/).
  The old step remains selectable as ``energy_march_scheme =
  "upwind_first_order_v0"`` for A/B and grid-refinement evidence only.  A
  numerical-method choice: no physical coefficient.  The march is explicit
  algebra given the stationwise wall temperatures — nothing is unrolled
  through solver iterations (plan rule 3): the T_wg array lives in the state
  vector and is driven to R = 0 by the outer Newton/IFT (``solve_cooling``).
  The jacket Darcy loss is still taken per segment at the upwind node j+1
  (unchanged in round 4).

Variable properties (IBR-54).  With static channel count/section (N, w, h) the
mass flux G and D_h are uniform; with a property table the bulk state is not:
at each march evaluation the circuit takes ρ, c_p, μ_b, k at (T_c, p_ref) and
μ_w at (T_wc*, p_ref) of that node, so Re, h_c, η_f, the Darcy factor, the velocity G/ρ and the
coolant Mach number vary station-to-station.  ``p_ref`` is the jacket OUTLET
pressure (``coolant_outlet_pressure``): one property pressure for the whole
jacket keeps the energy march free of the hydraulic march (the Δp/p_ref spread
is returned as ``property_pressure_spread``).  T_wc* = T_wg − h_g(T_aw − T_wg)
t_w/k_w is the coolant-side wall temperature implied by the current T_wg
iterate; at the converged root it equals the reported T_wc.  The bulk-state
queries must stay inside the table box (``coolant_property_margin`` ≥ 0, a hard
model-validity row); wall queries beyond the box are clamped and counted
(``mu_wall_clamped_count``).  A width-tapered (constant-aspect) channel is the
4b deepening.

Channel-fit constraint (plan §9 — never ``clip()`` invalid geometry): the land
between channels, t_land = 2πr_cool/N − w, must stay positive.  ``cooling_march``
still floors it for numerical safety in η_f, but ALSO returns the *true* minimum
land ``land_min`` so the NLP layer can carry ``land_min ≥ land_floor`` as an
explicit inequality instead of silently absorbing an infeasible packing.

Coolant coking constraint (SP-8087 recommended practice): RP-1 cokes on the
liquid side of the heated wall above ~850°F (728 K) liquid-wall temperature
(onset 800–900°F, 700–756 K; Sellers, ARS J. 31(5), 1961).  The block therefore
computes the coolant-side wall temperature T_wc = T_wg − q″·t_wall/k_wall and
returns the stationwise ``coking_margin`` = T_coke_limit − T_wc (≥0 feasible),
a differentiable inequality for the NLP.  With the *screening* (non-optimised)
channel geometry this margin is strongly negative near the throat — the finding
that the fixed-geometry jacket is thermally infeasible at P_c = 3 MPa; the
optimiser is meant to size N/w/h/t_wall (or lower P_c, add film cooling) to
recover it, which is precisely why the constraint must be visible rather than
absorbed.

Residual block:  R_i = T_wg,i − [T_aw,i − q″_i / h_g,i]   (i = 1..n),
with q″_i from the series circuit at the *marched* local coolant temperature.

Gas transport (IBR-54): the Bartz/recovery inputs ``gas_cp, gas_Pr, gas_mu,
gas_R`` are REQUIRED keyword arguments (no MissionSpec defaults); the engine
passes the chamber-table values at (Pc, O/F).

NumPy twin: ``tests/optimization/test_mdo_cooling.py`` carries plain-Python
re-implementations of both property paths (same discretisation, same
primitives, the spline's host twin) proving ~1e-9 parity — the §12.1 rule-1
oracle for this block.  Cross-validation against the richer
``physics.regenerative_cooling_analysis`` (curvature correction, variable
properties, 2-D wall options) is a host-side follow-up and the 4b ladder.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import lrekit.numerics.jax  # noqa: F401  -- enables float64
import jax.numpy as jnp
import jax.scipy.special as jsp_special
import optimistix as optx
from jax import lax

from lrekit.core.coolants import (
    SIEDER_TATE_GENERIC, coolant_correlation, default_coolant_correlation,
)
from lrekit.numerics.jax import thermal as jt
from lrekit.optimization.coolant_properties import (
    CoolantSurfaces, coolant_surfaces_for, mission_coolant_name,
)
from lrekit.optimization.grid import StationGrid
from lrekit.optimization.schema import MissionSpec
from lrekit.optimization.resolved_inputs import resolve_channel_roughness_input

Array = jnp.ndarray


# --------------------------------------------------------------------------- #
# Small smooth primitives (jnp mirrors of lrekit.components.cooling.screens pieces)               #
# --------------------------------------------------------------------------- #
def fin_efficiency(h_c: Array, k_wall: float, land_width: Array,
                   channel_height: float) -> Array:
    """η_f = tanh(mH)/(mH), m = √(2 h_c/(k_w t_land)) — jnp mirror of
    ``physics.fin_efficiency`` (Huzel & Huang SP-125 §4)."""
    m = jnp.sqrt(2.0 * h_c / (k_wall * jnp.maximum(land_width, 1e-9)))
    mH = jnp.maximum(m * channel_height, 1e-12)
    return jnp.tanh(mH) / mH


#: Area-ratio tolerance below which a station is the sonic (throat) node
#: [-].  Numerical-method choice, not physics: the fixed-topology throat node
#: is r = (Rt + Rd) - Rd cos 0 = Rt exactly in exact arithmetic, so its
#: A/A* - 1 is pure float64 rounding -- 0 in eager evaluation and 4.4e-16
#: under XLA jit at a sampled design (IBR-54 round 3, builds/ibr54/coolant/r3/
#: diag2.log) -- while the nearest geometric station has A/A* - 1 >= 4e-3 on
#: 300 sampled designs (Rt 5-80 mm, eps 5-50, gamma 1.12-1.30; checked
#: >= 1e-4 by tests/optimization/test_mdo_cooling_gate.py).  1e-12 is ~4500
#: ulp above the rounding level and >= 8 decades below the geometric spacing,
#: so it selects exactly the throat node.
SONIC_NODE_AREA_RATIO_TOL = 1.0e-12

#: Coolant energy-march schemes (static ids; module docstring).  Numerical-
#: method choice, no physical coefficient.  ``heun_trapezoidal_v1`` is the
#: default (IBR-54 round 4); ``upwind_first_order_v0`` is the pre-round-4
#: step, kept bit-for-bit for A/B and grid-refinement evidence only.
ENERGY_MARCH_HEUN = "heun_trapezoidal_v1"
ENERGY_MARCH_UPWIND = "upwind_first_order_v0"
ENERGY_MARCH_SCHEMES = (ENERGY_MARCH_HEUN, ENERGY_MARCH_UPWIND)


def resolve_energy_march_scheme(scheme: str | None) -> str:
    """Validated static energy-march scheme id (``None`` -> default Heun)."""
    key = ENERGY_MARCH_HEUN if scheme is None else str(scheme).strip().lower()
    if key not in ENERGY_MARCH_SCHEMES:
        raise ValueError(
            f"energy_march_scheme must be one of {ENERGY_MARCH_SCHEMES}, "
            f"got {scheme!r}")
    return key


def sonic_safe_mach(grid: StationGrid) -> Array:
    """Station Mach with the sonic (throat) node pinned to M = 1.

    ``grid.mach`` comes from the fixed-count Newton inversion of the area-Mach
    relation (``numerics.jax.primitives.mach_from_area_ratio``, 80 unrolled
    steps).  At A/A* = 1 the relation has a double root: the iteration stalls
    with dA/dM ~ 1e-16, so its *unrolled derivative* is singular even though
    its value is fine (M - 1 ~ -2.5e-9).  At the IBR-54 single-start optimum
    (builds/ibr54/arch/r2/nlp2_wt_catalog.json) dM/d(A/A*) ~ 4e42 and
    dM/dgamma ~ 1e28 at the throat node; reverse mode carried that into
    d(coking)/dPc ~ -4.5e24 while forward mode (whose throat tangent is
    exactly zero) gave -2.30.  Under jit the throat node can instead come out
    at A/A* = 1 + 4.4e-16 (rounding), where M - 1 ~ sqrt(A/A* - 1) amplifies
    the rounding-level tangent of (r/Rt)^2 by ~1e8 and reverse mode again
    disagreed with forward mode and FD (d(T_wg)/d(eps) -5.4e4 vs +80).  The
    exact value and derivative at the throat node are M = 1 and 0 (M = 1 at
    A/A* = 1 for every gamma, Rt and epsilon, and the node is r = Rt by
    construction), so pinning every node with A/A* - 1 <=
    ``SONIC_NODE_AREA_RATIO_TOL`` is exact; every other station is
    bit-for-bit ``grid.mach``.  Local workaround (IBR-54 C3-1): the source
    fix belongs in ``mach_from_area_ratio`` / ``build_station_grid``
    (IBR-53-owned files).
    """
    sonic = grid.area_ratio <= 1.0 + SONIC_NODE_AREA_RATIO_TOL
    return jnp.where(sonic, 1.0, grid.mach)


def coolant_side_hc(G: Array, Dh: Array, *, k: Array, cp: Array,
                    mu_bulk: Array, mu_wall: Array,
                    correlation_id: str = SIEDER_TATE_GENERIC.correlation_id) -> Array:
    """Coolant-side film coefficient h_c [W/(m² K)] of a registered
    Sieder-Tate-form correlation (``lrekit.core.coolants.COOLANT_CORRELATIONS``)::

        Nu = h_c D_h / k = C1 Re^0.8 Pr^n (mu_b/mu_w)^0.14,
        Re = G D_h / mu_b,  Pr = mu_b cp / k.

    ``"sieder_tate_generic"`` is the audited ``jax.thermal.sieder_tate_hc``
    primitive (C1 0.027, n 1/3) bit-for-bit; ``"sp125_eq4_23_rp1"`` is NASA
    SP-125 eq. 4-23 with the RP-1 constant (C1 0.0214, n 0.4; PDF p.115 and
    p.119).  jnp mirror of ``screens.sieder_tate_coefficient`` (turbulent
    branch; the MDO jacket is turbulent by construction -- see the
    ``coolant_reynolds_min_vs_sieder_tate_range`` diagnostic).
    """
    if correlation_id == SIEDER_TATE_GENERIC.correlation_id:
        return jt.sieder_tate_hc(G, Dh, k=k, cp=cp, mu_bulk=mu_bulk,
                                 mu_wall=mu_wall)
    corr = coolant_correlation(correlation_id)
    Re = G * Dh / mu_bulk
    Pr = mu_bulk * cp / k
    Nu = (corr.C1 * Re ** corr.re_exponent * Pr ** corr.pr_exponent
          * (mu_bulk / mu_wall) ** corr.wall_exponent)
    return Nu * k / Dh


def resolve_coolant_correlation(mission: MissionSpec, *,
                                table_backed: bool,
                                requested: str | None = None) -> str:
    """Static correlation id for a mission's coolant (host side).

    ``requested`` (or ``mission.coolant_correlation`` when present) may be
    ``None``/``"sieder_tate"`` (default rule), ``"sieder_tate_generic"`` or
    ``"sp125_eq4_23_rp1"``.  The default is the coolant's sourced constant
    when its properties come from a sampled table (RP-1 ->
    ``"sp125_eq4_23_rp1"``) and the generic form in constant-property mode
    (the screening path is kept bit-for-bit); the traditional pipeline uses
    the same rule (``screens.resolve_liquid_coolant_correlation``).
    """
    req = requested
    if req is None:
        req = getattr(mission, "coolant_correlation", None)
    key = str(req or "sieder_tate").strip().lower()
    coolant = mission_coolant_name(mission)
    if key == "sieder_tate":
        return (default_coolant_correlation(coolant) if table_backed
                else SIEDER_TATE_GENERIC.correlation_id)
    corr = coolant_correlation(key)          # KeyError names the known ids
    if corr.correlation_id == "sp125_eq4_23_rp1" and coolant != "rp1":
        raise ValueError(
            "coolant correlation 'sp125_eq4_23_rp1' is the SP-125 RP-1 constant; "
            f"it does not apply to coolant {coolant!r}")
    return corr.correlation_id


def film_slot_state(mdot_film: Array, slot_height: Array, grid: StationGrid,
                    mission: MissionSpec, *, v_core: Array,
                    rho_liquid: Array | None = None,
                    mu_liquid: Array | None = None) -> tuple:
    """Film-slot velocity, velocity ratio and Reynolds number from **continuity**.

    Hatch & Papell (NASA TN D-130) size the tangential slot by continuity,
    S = Ẇ_c/(ρ_c V_c π D) (their sample calculation); inverted for a known slot
    height on an annular slot of chamber diameter D:

        A_slot = π D S,   V_c = ṁ_film/(ρ_c A_slot),
        VR = V_c/V_g,     Re_c = ρ_c V_c S / μ_c     (slot height is the
                                                      characteristic length)

    Returns ``(v_film, VR, Re_c, A_slot)``.  Pure jnp; the film injector is now
    real geometry rather than a scale factor.  ``rho_liquid``/``mu_liquid`` are
    the film-inlet liquid properties (table value at the slot state); ``None``
    means the constant-mode ``mission.rho_cool``/``mission.mu_cool``.
    """
    rho_l = mission.rho_cool if rho_liquid is None else rho_liquid
    mu_l = mission.mu_cool if mu_liquid is None else mu_liquid
    D_ch = 2.0 * grid.r[0]
    A_slot = jnp.pi * D_ch * jnp.maximum(slot_height, 1e-9)
    v_film = mdot_film / (rho_l * A_slot)
    VR = v_film / jnp.maximum(v_core, 1e-9)
    Re_c = rho_l * v_film * slot_height / mu_l
    return v_film, VR, Re_c, A_slot


def film_cooling_efficiency(mdot_film: Array, grid: StationGrid,
                            mission: MissionSpec, *,
                            mu_liquid: Array | None = None) -> Array:
    """η_fc — Stechman's "dimensionless liquid coolant efficiency factor",
    derived from the local film state rather than assumed.

    Stechman, Oberstone & Howell (AIAA J. Spacecraft 6(2), 1969) correct the
    liquid coolant flow by an efficiency factor "that is a function of coolant
    Reynolds number", Re_L = W_L/(π D μ_L).  Grisson (AEDC-TR-91-1 §2.1)
    supplies the mechanism and the numbers: below **Knuth's critical
    flow-per-circumference**

        Γ_cr = 1.01e5 · μ_v² / μ_ℓ

    the film is smooth and nearly all the coolant is used; above it large waves
    shear droplets from their crests and the mass-loss rate becomes "2 to 4
    times the normal evaporation rate", so the effective efficiency drops to
    ≈1/2–1/4.  This returns a C¹ blend between those two literature limits.

    ``mu_liquid`` is the film liquid viscosity μ_ℓ; ``None`` means the
    constant-mode ``mission.mu_cool``.  The cooling march passes the table
    value at the slot state and reports the result as
    ``CoolingMarch.eta_film_cooling``.
    """
    mu_l = mission.mu_cool if mu_liquid is None else mu_liquid
    D_ch = 2.0 * grid.r[0]
    gamma_film = mdot_film / (jnp.pi * D_ch)                 # kg/(m s)
    gamma_cr = (mission.film_knuth_coeff * mission.film_mu_vapor ** 2
                / mu_l)
    # smooth logistic in log(Γ/Γ_cr): stable below, wavy above
    z = jnp.log(jnp.maximum(gamma_film, 1e-12) / gamma_cr) \
        / mission.film_transition_width
    s = 0.5 * (1.0 + jnp.tanh(z))
    return (1.0 - s) * mission.film_eta_smooth + s * mission.film_eta_wavy


def film_effectiveness(film_frac: Array, grid: StationGrid,
                       mission: MissionSpec, *, mdot_film: Array,
                       slot_height: Array, gamma: Array, Tc: Array,
                       h_g: Array, T_aw: Array,
                       cp_liquid: Array | None = None,
                       mu_liquid: Array | None = None) -> Array:
    """Film effectiveness for a **LIQUID** film, from a phase-change energy
    balance and a film-cooled length — *not* a gaseous velocity-ratio correlation.

    Why not the classical ε = C(X/VR)^(−0.8)Re_c^(0.2) family (Stollery,
    Hartnett, Tribus; Hatch & Papell NASA TN D-130)?  Those are fitted to
    **gaseous** coolants (air, helium) at velocity ratios 0.45–33.3.  An RP-1
    film is a *liquid*: at ρ ≈ 810 kg/m³ the continuity velocity through any
    sane annular slot gives VR ≈ 10⁻³ — three orders below the validated band,
    so applying them here is extrapolation, not validation.  (``film_slot_state``
    computes that VR explicitly and ``film_slot_validity`` reports it.)

    The literature-correct liquid model (Shine & Nidhi 2018 §4.3: Kinney,
    Graham, Sellers and Emmons all "equated the convective energy transfer on
    the surface of the liquid film from the hot gas stream to the energy
    utilized for the phase change of the liquid coolant"; Huzel & Huang
    SP-125 Eq. 4-34 / Shine Eq. 12) is:

    1. the film absorbs, per unit mass, the enthalpy
       ``H = c_p,l (T_wg − T_co) + ΔH_vap + c_p,v (T_aw − T_wg)``
       (sensible liquid heating + latent heat + vapour superheat);
    2. the hot-gas convective load per unit wall area is ``q = h_g (T_aw − T_wg)``;
    3. so the film survives a **film-cooled length** whose wetted area is
       ``A_FCL = η_fc · ṁ_film · H / q`` — the classic heat balance;
    4. within that length the wall is protected; beyond it the film is spent.
       A smooth (C¹) axial decay ``ε = ε₀ / (1 + (A/A_FCL)^p)`` replaces the
       hard on/off cut so the model stays differentiable while reproducing the
       physical picture of a finite, flow-rate-proportional protected length.

    ``η_fc`` (film-cooling efficiency, SP-125) is the fraction of coolant that
    cools rather than being entrained into the core — the one empirical constant,
    and the same quantity Mirzamoghadam's Aerojet entrainment fraction encodes.

    ``cp_liquid``/``mu_liquid``: film-inlet liquid c_p and μ (table values at
    the slot state); ``None`` means the constant-mode mission values.
    """
    cp_l = mission.cp_cool if cp_liquid is None else cp_liquid
    ff = jnp.maximum(film_frac, 0.0)
    n = grid.r.shape[0]

    # (1) per-mass enthalpy absorption of the liquid film (SP-125 Eq. 4-34)
    T_wall_ref = jnp.asarray(mission.rp1_coking_wall_temp_K, dtype=jnp.float64)
    T_co = jnp.asarray(mission.coolant_temperature, dtype=jnp.float64)
    H = (cp_l * jnp.maximum(T_wall_ref - T_co, 0.0)
         + mission.film_latent_heat
         + mission.cp_cool_vapor * jnp.maximum(T_aw - T_wall_ref, 0.0))

    # (2)-(3) heat balance -> protected wetted area (film-cooled length).
    # η_fc is Stechman's coolant efficiency factor, derived from the film state
    # via Knuth's wave-transition criterion (see ``film_cooling_efficiency``).
    q = jnp.maximum(h_g * jnp.maximum(T_aw - T_wall_ref, 0.0), 1.0)
    eta_fc = film_cooling_efficiency(mdot_film, grid, mission,
                                     mu_liquid=mu_liquid)
    A_fcl = jnp.maximum(eta_fc * mdot_film * H / q[0], 1e-9)

    # cumulative wetted area from the injection plane
    dA = 2.0 * jnp.pi * grid.r[:-1] * grid.dseg
    A_cum = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(dA)])

    # (4) smooth decay over the protected length (C¹ stand-in for the cut-off)
    p = mission.film_decay_exponent
    eps = mission.film_effectiveness_max / (1.0 + (A_cum / A_fcl) ** p)
    return jnp.where(ff > 0.0, eps, 0.0)


def film_slot_validity(film_frac: Array, slot_height: Array, grid: StationGrid,
                       mission: MissionSpec, *, mdot_film: Array,
                       gamma: Array, Tc: Array, gas_R: Array,
                       coolant_pressure: Array | None = None) -> dict:
    """Report the slot state and whether a *gaseous* correlation would apply.

    Kept as an explicit diagnostic: it is what showed that the classical
    velocity-ratio family cannot be used for a liquid RP-1 film (VR ≪ 0.45).
    ``gas_R`` is the chamber specific gas constant [J/(kg K)] (required; no
    MissionSpec default).  ``coolant_pressure`` selects the table liquid state
    at (coolant_temperature, p) for a table-backed coolant; it is required in
    that case.
    """
    a_core = jnp.sqrt(gamma * gas_R * Tc)
    v_core = jnp.maximum(grid.mach[0] * a_core, 1e-9)
    rho_l, mu_l, _ = film_liquid_properties(mission, coolant_pressure)
    v_film, VR, Re_c, A_slot = film_slot_state(mdot_film, slot_height, grid,
                                               mission, v_core=v_core,
                                               rho_liquid=rho_l, mu_liquid=mu_l)
    return {"v_film": v_film, "v_core": v_core, "velocity_ratio": VR,
            "Re_film": Re_c, "slot_area": A_slot,
            "gaseous_correlation_applicable": VR >= 0.45}


def film_liquid_properties(mission: MissionSpec,
                           coolant_pressure: Array | None) -> tuple:
    """Film-inlet liquid ``(rho, mu, cp)`` at (coolant_temperature, p).

    ``(None, None, None)`` for a constant-property coolant (the film helpers
    then use the mission constants).  A table-backed coolant needs the
    pressure: no silent constant fallback.
    """
    surfaces = coolant_surfaces_for(mission)
    if surfaces is None:
        return None, None, None
    if coolant_pressure is None:
        raise ValueError(
            "film liquid properties for a table-backed coolant "
            f"({surfaces.backend_id}) need coolant_pressure")
    T_co = jnp.asarray(mission.coolant_temperature, dtype=jnp.float64)
    st = surfaces.state(T_co, jnp.asarray(coolant_pressure, dtype=jnp.float64))
    return st["rho"], st["mu"], st["cp"]


def darcy_friction_factor(Re: Array, rel_roughness: Array | float = 0.0) -> Array:
    """64/Re laminar + smooth Blasius (or rough Swamee–Jain) turbulent, blended
    across Re≈2300 with a narrow smoothstep so the residual stays C¹ (the NumPy
    original switches discretely; the blend width is far below any physical
    fidelity claim).  White, *Fluid Mechanics* §6."""
    Re = jnp.maximum(Re, 1.0)
    f_lam = 64.0 / Re
    # Elementwise selection also permits k_s / D_h to depend on traced channel
    # dimensions. A Python ``if`` on that ratio would fail under JAX AD/JIT.
    rel_roughness = jnp.asarray(rel_roughness)
    f_rough = 0.25 / (jnp.log10(rel_roughness / 3.7
                              + 5.74 / Re ** 0.9)) ** 2
    f_turb = jnp.where(rel_roughness > 0.0, f_rough, 0.3164 / Re ** 0.25)
    w = jnp.clip((Re - 2100.0) / 400.0, 0.0, 1.0)
    s = w * w * (3.0 - 2.0 * w)  # smoothstep
    return (1.0 - s) * f_lam + s * f_turb


# --------------------------------------------------------------------------- #
# Explicit outputs of the coolant march at fixed T_wg                          #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoolingMarch:
    """Explicit outputs of the coolant march at fixed T_wg (all (n,) unless
    noted as scalar)."""

    T_coolant: Array          # (n,) bulk coolant temperature at each station
    q_flux: Array             # (n,) W/m² hot-side heat flux
    h_g: Array                # (n,) gas-side film coefficient
    h_c: Array                # (n,) coolant-side film coefficient (varies by
    #                           station with a property table; uniform in
    #                           constant-property mode)
    T_aw: Array               # (n,) adiabatic-wall (recovery) temperature
    T_wc: Array               # (n,) coolant-side ("liquid") wall temp [K]
    area_enh: Array           # (n,) fin area-augmentation (coolant/hot area)
    coking_margin: Array      # (n,) T_coke_limit − T_wc  [K]  (≥0 feasible)
    coolant_pressure: Array   # (n,) absolute jacket pressure [Pa]
    gas_pressure: Array       # (n,) static gas pressure [Pa]
    liner_pressure_differential: Array  # (n,) p_coolant - p_gas [Pa]
    dp_total: Array           # scalar, jacket pressure drop [Pa]
    T_coolant_exit: Array     # scalar, jacket outlet (injector-end) temp [K]
    land_min: Array           # scalar, minimum inter-channel land width [m]
    residual: Array           # (n,) stationwise T_wg residuals [K]
    # --- structural + diagnostic outputs (§10.2 / §10.4) --------------------
    sigma_thermal: Array      # (n,) constrained-expansion thermal stress [Pa]
    sigma_pressure: Array     # scalar maximum |pressure stress| [Pa]
    sigma_pressure_profile: Array  # (n,) SP-125 channel half-span stress [Pa]
    coolant_mach: Array       # scalar, max_i v_cool/a_liquid (Mirzamoghadam ≤ 0.35)
    coolant_velocity: Array   # scalar, max_i G/ρ_i [m/s]
    hydraulic_diameter: Array  # (n,) actual channel D_h [m]
    hydraulic_roughness_m: Array  # (n,) effective hydraulic k_s [m], not Ra
    relative_roughness: Array  # (n,) k_s / D_h
    darcy_factor: Array        # (n,) dimensionless Darcy friction factor
    # --- coolant state (IBR-54 variable properties) --------------------------
    mu_bulk: Array             # (n,) bulk viscosity μ_b(T_c, p_ref) [Pa s]
    mu_wall: Array             # (n,) wall viscosity μ_w(T_wc*, p_ref) [Pa s]
    reynolds: Array            # (n,) G D_h / μ_b
    coolant_density: Array     # (n,) ρ(T_c, p_ref) [kg/m³]
    coolant_cp: Array          # (n,) c_p(T_c, p_ref) [J/(kg K)]
    coolant_property_margin: Array  # scalar, min table-box margin of the bulk
    #                                 queries -- station AND Heun-predictor
    #                                 states (≥0 valid; inert 1.0 for constants)
    mu_wall_clamped_count: Array    # scalar (float), μ_w queries outside the box
    property_pressure_spread: Array  # scalar, Δp_total / p_ref (properties use
    #                                  the single reference pressure p_ref)
    eta_film_cooling: Array    # scalar, Stechman/Knuth film efficiency at the
    #                            slot liquid state
    # --- film + correlation validity (IBR-54 round 3, contract items 1/3/4) --
    eta_film: Array            # (n,) adiabatic film effectiveness applied to
    #                            T_aw (0 everywhere when film_frac = 0)
    T_film_in: Array           # scalar, film inlet temperature [K] used in
    #                            T_aw_eff = T_aw - eta (T_aw - T_film_in)
    T_pc_ref: Array            # scalar, coolant-wall reference temperature [K]
    #                            (pseudo-critical T at p_ref, or literature Tc;
    #                            NaN-free 0.0 placeholder in constant mode)
    coolant_wall_subcritical_margin: Array  # scalar, (T_ref - smax T_wc)/100 K
    #                            (>= 0 valid; inert 1.0 in constant mode)
    coolant_wall_Tc_literature_margin: Array  # scalar, Tc_lit - max T_wc [K]
    #                            (report-only; 0.0 placeholder in constant mode)
    # Root status is part of the discipline output, not an out-of-band log.
    # This lets the NLP reject a numerically unconverged thermal state.
    solver_residual_max: Array = field(default_factory=lambda: jnp.asarray(jnp.inf))
    solver_status_ok: Array = field(default_factory=lambda: jnp.asarray(False))
    solver_converged: Array = field(default_factory=lambda: jnp.asarray(False))
    finite: Array = field(default_factory=lambda: jnp.asarray(False))
    # Static (host) identity of the coolant-side correlation actually used
    # (``lrekit.core.coolants.COOLANT_CORRELATIONS`` id; contract item 5) and
    # whether the coolant properties are table-backed.
    coolant_correlation_id: str = SIEDER_TATE_GENERIC.correlation_id
    coolant_table_backed: bool = False
    coolant_wall_reference: str = "pseudo_critical"
    coolant_table_file_sha256: str | None = None
    # Static id of the coolant energy-march discretisation (IBR-54 round 4;
    # ``ENERGY_MARCH_SCHEMES``).  T_coolant, T_coolant_exit, q_flux,
    # coolant_mach and coolant_velocity come from this march.
    energy_march_scheme: str = ENERGY_MARCH_HEUN


#: Coolant-wall reference temperatures for ``coolant_wall_subcritical``.
COOLANT_WALL_REFERENCES = ("pseudo_critical", "critical_literature")
#: Sharpness of the log-sum-exp upper envelope of T_wc in the
#: ``coolant_wall_subcritical`` margin [1/K].  Numerical-method choice: the
#: envelope is never below max T_wc and exceeds it by at most ln(n)/beta
#: (< 6 K for n <= 400 stations; ~1 K in practice, the peak spans a few
#: stations), i.e. conservative, while keeping the row C-infinity.
COOLANT_WALL_SMOOTH_MAX_SHARPNESS = 1.0
#: Normalisation of the ``coolant_wall_subcritical`` margin [K]
#: (conditioning reference, the wall_temp row's scale; not a limit).
COOLANT_WALL_MARGIN_SCALE_K = 100.0


def resolve_coolant_wall_reference(mission: MissionSpec) -> str:
    """``mission.coolant_wall_reference`` (default ``"pseudo_critical"``)."""
    ref = str(getattr(mission, "coolant_wall_reference", "pseudo_critical")
              or "pseudo_critical").strip().lower()
    if ref not in COOLANT_WALL_REFERENCES:
        raise ValueError(
            f"coolant_wall_reference must be one of {COOLANT_WALL_REFERENCES}, "
            f"got {ref!r}")
    return ref


def cooling_march(T_wg: Array, grid: StationGrid, *, Pc: Array, gamma: Array,
                  Tc: Array, c_star_del: Array, mdot_cool: Array,
                  mission: MissionSpec, gas_cp: Array, gas_Pr: Array,
                  gas_mu: Array, gas_R: Array,
                  channel_width: Array | None = None,
                  channel_height: Array | None = None,
                  film_frac: Array | None = None,
                  mdot_film: Array | None = None,
                  film_slot_height: Array | None = None,
                  t_wall: Array | None = None,
                  coolant_outlet_pressure: Array | None = None,
                  mu_wall_correction: bool = True,
                  coolant_correlation: str | None = None,
                  energy_march_scheme: str | None = None) -> CoolingMarch:
    """March the coolant along the jacket (counterflow; one Heun/trapezoidal
    step per wall segment by default) at fixed wall temperatures; return the
    circuit fields and the stationwise residual.

    ``gas_cp`` [J/(kg K)], ``gas_Pr`` [-], ``gas_mu`` [Pa s] and ``gas_R``
    [J/(kg K)] are the chamber gas transport inputs (required: there are no
    MissionSpec defaults).  ``channel_width``/``channel_height`` override the
    mission channel geometry (they are Phase-7b design variables); ``film_frac``
    diverts that fraction of fuel to a wall film that reduces the gas-side
    driving temperature over the chamber→throat region (§6.2b).  The coolant
    property surfaces come from ``coolant_surfaces_for(mission)``; ``None``
    keeps the constant-property path.  ``mu_wall_correction=False`` (static,
    A/B evaluation only) sets μ_w = μ_b in the table path.
    ``coolant_correlation`` (static) overrides the coolant-side correlation
    rule of :func:`resolve_coolant_correlation` (table-backed RP-1 default:
    SP-125 eq. 4-23, C1 0.0214, Pr^0.4).  ``energy_march_scheme`` (static;
    ``None`` = ``"heun_trapezoidal_v1"``) selects the energy-march step; the
    same scheme is used in the constant-property and table paths (the old
    ``"upwind_first_order_v0"`` step is an A/B option only).  Everything is a
    smooth function of its inputs; sequencing is a ``lax.scan`` over the STATIC
    station order.
    """
    scheme = resolve_energy_march_scheme(energy_march_scheme)
    heun = scheme == ENERGY_MARCH_HEUN
    surfaces = coolant_surfaces_for(mission)
    corr_id = resolve_coolant_correlation(
        mission, table_backed=surfaces is not None, requested=coolant_correlation)
    wall_reference = resolve_coolant_wall_reference(mission)
    n = grid.r.shape[0]
    Rt = grid.r[grid.throat_index]
    w = mission.channel_width if channel_width is None else channel_width
    h = mission.channel_height if channel_height is None else channel_height
    ff = 0.0 if film_frac is None else film_frac
    sh = (mission.film_slot_height_default if film_slot_height is None
          else film_slot_height)
    # Design margins (§10.3; both 1.0 by default ⇒ nominal, bit-identical).
    # Mirzamoghadam's "hot channel": +10 % heat flux for injector streaking and
    # −10 % channel flow for maldistribution.
    f_q = mission.heat_flux_margin
    mdot_cool = mdot_cool * mission.channel_flow_margin
    tw = mission.t_wall if t_wall is None else t_wall
    p_coolant_out = (
        Pc if coolant_outlet_pressure is None else coolant_outlet_pressure
    )
    # One property reference pressure for the whole jacket (module docstring).
    p_ref = jnp.asarray(p_coolant_out, dtype=jnp.float64)
    T_in = jnp.asarray(mission.coolant_temperature, dtype=jnp.float64)

    # Film-inlet liquid state (slot at the coolant inlet temperature).
    if surfaces is None:
        rho_film = mu_film = cp_film = None
    else:
        st_film = surfaces.state(T_in, p_ref)
        rho_film, mu_film, cp_film = st_film["rho"], st_film["mu"], st_film["cp"]

    # --- gas side (vectorised over stations) -------------------------------- #
    # Sonic throat node pinned (exact; see ``sonic_safe_mach``, IBR-54 C3-1).
    mach = sonic_safe_mach(grid)
    T_aw = jt.recovery_temperature(mach, gamma, Tc, gas_Pr)
    # film cooling: an adiabatic-film effectiveness (saturating in the film
    # fraction) lowers the driving temperature over the protected chamber→throat
    # region; the film is entrained/consumed in the divergent (SP-8087/Papell
    # conservative screening surrogate, plan §6.2b).
    # Liquid-film protection.  The film-cooled length follows from the
    # phase-change energy balance (see ``film_effectiveness``), so the decay is
    # physical rather than an on/off coverage mask (an earlier mask produced a
    # non-physical wall-temperature cliff at the first unfilmed station).
    # The coupled MDO architecture supplies the diverted film branch explicitly
    # so it cannot also appear in the regenerative jacket.  The inferred split
    # below is retained solely for standalone/backward-compatible callers.
    mdot_film = (mdot_cool * ff / jnp.maximum(1.0 - ff, 1e-6)
                 if mdot_film is None else mdot_film)
    # h_g for the film balance is evaluated at the *unfilmed* recovery state
    # (the load the film has to absorb).
    h_g_bare = f_q * jt.bartz_hg(
        mach, 1.0 / grid.area_ratio, Dt=2.0 * Rt, Pc=Pc,
        c_star=c_star_del, cp=gas_cp, Pr=gas_Pr,
        mu=gas_mu, gamma=gamma, Tc=Tc, wall_temperature=T_wg,
        throat_curvature_radius=mission.throat_rd_factor * Rt,
    )
    eta_film = film_effectiveness(ff, grid, mission, mdot_film=mdot_film,
                                  slot_height=sh, gamma=gamma, Tc=Tc,
                                  h_g=h_g_bare, T_aw=T_aw,
                                  cp_liquid=cp_film, mu_liquid=mu_film)
    eta_film_cooling = film_cooling_efficiency(mdot_film, grid, mission,
                                               mu_liquid=mu_film)
    T_film_in = T_in
    T_aw = T_aw - eta_film * (T_aw - T_film_in)
    # streaking margin multiplies the gas-side coefficient (Mirzamoghadam's
    # "+10 % increase in chamber heat flux" for the hot-channel scenario)
    h_g = f_q * jt.bartz_hg(
        mach, 1.0 / grid.area_ratio, Dt=2.0 * Rt, Pc=Pc,
        c_star=c_star_del, cp=gas_cp, Pr=gas_Pr,
        mu=gas_mu, gamma=gamma, Tc=Tc, wall_temperature=T_wg,
        throat_curvature_radius=mission.throat_rd_factor * Rt,
    )

    # --- channel geometry (N fixed/discrete; w, h are design variables) ------ #
    N = mission.n_channels
    r_cool = grid.r + tw
    pitch = 2.0 * jnp.pi * r_cool / N
    land_raw = pitch - w
    land_min = jnp.min(land_raw)                     # channel-fit constraint
    land = jnp.maximum(land_raw, 1e-5)               # numerical floor for η_f
    A_chan = N * w * h
    Dh = 2.0 * w * h / (w + h)
    G = mdot_cool / A_chan                            # uniform mass flux

    # Segment j (dseg[j]) joins stations j and j+1; coolant flows from the
    # nozzle exit (station n-1) to the injector (station 0), crossing each
    # segment once.  Heun: predictor at node j+1 (incoming T_c, perimeter
    # P_heat[j+1]), corrector at node j (predicted T_c, P_heat[j]), average
    # of the two slopes.  Legacy upwind: q at node j+1 times dA[j].
    P_heat = 2.0 * jnp.pi * grid.r                    # (n,) heated perimeter
    dA = P_heat[:-1] * grid.dseg                      # (n-1,) legacy upwind areas
    js = jnp.arange(n - 2, -1, -1)                    # target nodes n-2 .. 0

    roughness_basis, roughness_input = resolve_channel_roughness_input(mission)
    hydraulic_roughness_m = (
        roughness_input * Dh
        if roughness_basis == "legacy_relative" else jnp.asarray(roughness_input)
    )
    # D_h currently is uniform for each MDO design, but is recomputed from the
    # evaluated width/height (including design-variable overrides). Preserve a
    # legacy relative input as relative; an absolute input varies as 1 / D_h.
    relative_roughness = (
        jnp.asarray(roughness_input)
        if roughness_basis == "legacy_relative" else hydraulic_roughness_m / Dh
    )

    if surfaces is None:
        # ===== constant-property path (unchanged arithmetic) ================ #
        u_cool = G / mission.rho_cool
        Re = G * Dh / mission.mu_cool
        # coolant-side h_c via the audited Sieder–Tate primitive (μ_wall =
        # μ_bulk ⇒ property ratio unity); uniform along the jacket.
        h_c = coolant_side_hc(G, Dh, k=mission.k_cool, cp=mission.cp_cool,
                              mu_bulk=mission.mu_cool, mu_wall=mission.mu_cool,
                              correlation_id=corr_id)
        eta_f = fin_efficiency(h_c, mission.k_wall, land, h)
        area_enh = (w + 2.0 * eta_f * h) / pitch          # (n,) coolant/hot area
        R_tot = 1.0 / h_g + tw / mission.k_wall + 1.0 / (h_c * area_enh)

        heat_cap = mdot_cool * mission.cp_cool

        if heun:
            def step(Tc_prev, j):                         # Tc_prev = T_c[j+1]
                s1 = ((T_aw[j + 1] - Tc_prev) / R_tot[j + 1]
                      * P_heat[j + 1] / heat_cap)
                Tp = Tc_prev + s1 * grid.dseg[j]
                s2 = (T_aw[j] - Tp) / R_tot[j] * P_heat[j] / heat_cap
                Tc_j = Tc_prev + 0.5 * (s1 + s2) * grid.dseg[j]
                return Tc_j, Tc_j
        else:
            def step(Tc_prev, j):                         # Tc_prev = T_c[j+1]
                q_up = (T_aw[j + 1] - Tc_prev) / R_tot[j + 1]
                Tc_j = Tc_prev + q_up * dA[j] / heat_cap
                return Tc_j, Tc_j

        _, Tc_desc = lax.scan(step, T_in, js)             # in order j = n-2 .. 0
        T_coolant = jnp.concatenate([Tc_desc[::-1], T_in[None]])

        f_darcy = darcy_friction_factor(Re, relative_roughness)
        dynamic_pressure = 0.5 * mission.rho_cool * u_cool ** 2
        dp_segment = f_darcy * grid.dseg / Dh * dynamic_pressure
        coolant_mach = u_cool / mission.coolant_sound_speed
        coolant_velocity = u_cool
        ones = jnp.ones((n,), dtype=jnp.float64)
        mu_bulk = mission.mu_cool * ones
        mu_wall = mission.mu_cool * ones
        reynolds = Re * ones
        rho_st = mission.rho_cool * ones
        cp_st = mission.cp_cool * ones
        h_c_st = jnp.broadcast_to(h_c, (n,))
        f_darcy_st = jnp.broadcast_to(f_darcy, (n,))
        property_margin = jnp.asarray(1.0, dtype=jnp.float64)
        mu_wall_clamped = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        # ===== sampled-property path (IBR-54) =============================== #
        # Coolant-side wall temperature implied by the current T_wg iterate
        # (gas-side flux h_g (T_aw − T_wg) conducted through the wall).
        T_wc_star = T_wg - h_g * (T_aw - T_wg) * (tw / mission.k_wall)
        p_wall = jnp.broadcast_to(p_ref, T_wc_star.shape)
        mu_w_all = surfaces.mu(T_wc_star, p_wall)
        mu_wall_clamped = surfaces.outside_count(T_wc_star, p_wall)

        def circuit(T_bulk, mu_w, h_g_i, land_i, pitch_i):
            """Station circuit at bulk T (scalar or vector)."""
            st = surfaces.state(T_bulk, jnp.broadcast_to(p_ref, jnp.shape(T_bulk)))
            mu_b = st["mu"]
            mu_w_eff = mu_w if mu_wall_correction else mu_b
            h_c_i = coolant_side_hc(G, Dh, k=st["k"], cp=st["cp"],
                                    mu_bulk=mu_b, mu_wall=mu_w_eff,
                                    correlation_id=corr_id)
            eta_f_i = fin_efficiency(h_c_i, mission.k_wall, land_i, h)
            area_i = (w + 2.0 * eta_f_i * h) / pitch_i
            R_i = 1.0 / h_g_i + tw / mission.k_wall + 1.0 / (h_c_i * area_i)
            return st, mu_w_eff, h_c_i, area_i, R_i

        if heun:
            def step(Tc_prev, j):                         # Tc_prev = T_c[j+1]
                st1, _, _, _, R1 = circuit(Tc_prev, mu_w_all[j + 1], h_g[j + 1],
                                           land[j + 1], pitch[j + 1])
                s1 = ((T_aw[j + 1] - Tc_prev) / R1 * P_heat[j + 1]
                      / (mdot_cool * st1["cp"]))
                Tp = Tc_prev + s1 * grid.dseg[j]
                st2, _, _, _, R2 = circuit(Tp, mu_w_all[j], h_g[j],
                                           land[j], pitch[j])
                s2 = (T_aw[j] - Tp) / R2 * P_heat[j] / (mdot_cool * st2["cp"])
                Tc_j = Tc_prev + 0.5 * (s1 + s2) * grid.dseg[j]
                return Tc_j, (Tc_j, Tp)
        else:
            def step(Tc_prev, j):                         # Tc_prev = T_c[j+1]
                st, _, _, _, R_up = circuit(Tc_prev, mu_w_all[j + 1],
                                            h_g[j + 1], land[j + 1],
                                            pitch[j + 1])
                q_up = (T_aw[j + 1] - Tc_prev) / R_up
                Tc_j = Tc_prev + q_up * dA[j] / (mdot_cool * st["cp"])
                return Tc_j, (Tc_j, Tc_j)

        _, (Tc_desc, Tp_desc) = lax.scan(step, T_in, js)
        T_coolant = jnp.concatenate([Tc_desc[::-1], T_in[None]])

        # Station circuit recomputed at the marched bulk temperatures.  For
        # nodes 1..n-1 these are exactly the predictor (upwind-node) circuits
        # used in the scan.
        st, mu_wall, h_c_st, area_enh, R_tot = circuit(
            T_coolant, mu_w_all, h_g, land, pitch)
        mu_bulk = st["mu"]
        rho_st = st["rho"]
        cp_st = st["cp"]
        reynolds = G * Dh / mu_bulk
        f_darcy_st = darcy_friction_factor(reynolds, relative_roughness)
        u_st = G / rho_st
        # Upwind-node Darcy loss for segment j (node j+1), as in the march.
        dyn_st = 0.5 * rho_st * u_st ** 2
        dp_segment = f_darcy_st[1:] * grid.dseg / Dh * dyn_st[1:]
        coolant_velocity = jnp.max(u_st)
        coolant_mach = jnp.max(u_st / st["w"])
        # Bulk-state table queries: the marched station states AND the Heun
        # predictor states (the corrector evaluates the bulk properties at
        # T_p, so T_p must be inside the box too -- no silent clamp).  For the
        # legacy upwind step T_p = T_c[j] and the margin is unchanged.
        T_bulk_queries = jnp.concatenate([T_coolant, Tp_desc])
        property_margin = jnp.min(surfaces.domain_margin(
            T_bulk_queries, jnp.broadcast_to(p_ref, T_bulk_queries.shape)))

    # stationwise heat flux + wall-temp residual (gas-side film closure)
    q_flux = (T_aw - T_coolant) / R_tot
    residual = T_wg - (T_aw - q_flux / h_g)

    # coolant-side ("liquid") wall temperature: drop the wall conduction from
    # the gas-side wall (equivalently T_coolant + q/(h_c·area_enh)).  This is
    # the temperature the RP-1 coking limit acts on (SP-8087: liquid-wall
    # ≤ 728 K).  Exposed as a stationwise margin — never clamped (plan §9).
    T_wc = T_wg - q_flux * (tw / mission.k_wall)
    coking_margin = mission.rp1_coking_wall_temp_K - T_wc

    # Validity of the Sieder-Tate coolant correlation (SP-125 PDF p.115: the
    # nonboiling relation holds while the wall is below the coolant critical
    # temperature; a vapor-film regime, eq. 4-25, begins above it).  The
    # reference is the table's pseudo-critical temperature at the single
    # property pressure p_ref (default) or the literature Tc.
    if surfaces is None:
        T_pc_ref = jnp.asarray(0.0, dtype=jnp.float64)
        subcritical_margin = jnp.asarray(1.0, dtype=jnp.float64)
        Tc_lit_margin = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        Tc_lit = surfaces.Tc_literature()
        if wall_reference == "pseudo_critical":
            T_pc_ref = surfaces.pseudo_critical_temperature(p_ref)
        else:
            if Tc_lit is None:
                raise ValueError(
                    "coolant_wall_reference='critical_literature' but the coolant "
                    f"table {surfaces.backend_id!r} records no literature Tc")
            T_pc_ref = jnp.asarray(Tc_lit, dtype=jnp.float64)
        beta = COOLANT_WALL_SMOOTH_MAX_SHARPNESS
        T_wc_envelope = jsp_special.logsumexp(beta * T_wc) / beta
        subcritical_margin = (T_pc_ref - T_wc_envelope) / COOLANT_WALL_MARGIN_SCALE_K
        Tc_lit_margin = (jnp.asarray(Tc_lit, dtype=jnp.float64) - jnp.max(T_wc)
                         if Tc_lit is not None
                         else jnp.asarray(0.0, dtype=jnp.float64))

    # --- structural (§10.2) -------------------------------------------------- #
    # Constrained-thermal-expansion stress from the through-wall gradient — the
    # BINDING criterion for this regen-liner screen (the pressure term below is
    # materially smaller).  SP-8087; the basis of the CR-134627 / Porowski LCF
    # screens.
    dT_wall = jnp.maximum(T_wg - T_wc, 0.0)
    sigma_thermal = (mission.liner_E * mission.liner_alpha * dT_wall
                     / (2.0 * (1.0 - mission.liner_poisson)))

    # --- jacket Δp and absolute pressure profile ----------------------------- #
    dp_total = jnp.sum(dp_segment)

    # Coolant flows from station n-1 toward station 0.  Station 0 is therefore
    # the low-pressure jacket outlet feeding the injector; the absolute
    # pressure rises toward the nozzle exit/inlet by accumulated friction.
    # SP-125 eqs. 4-27/4-31 use the local coolant-to-gas differential, not the
    # jacket friction loss itself.
    coolant_pressure = p_coolant_out + jnp.concatenate((
        jnp.zeros((1,), dtype=jnp.float64),
        jnp.cumsum(dp_segment),
    ))
    gas_pressure = Pc * jt.isentropic_pressure_ratio(mach, gamma)
    liner_pressure_differential = coolant_pressure - gas_pressure
    sigma_pressure_profile = (
        liner_pressure_differential * (0.5 * w) / tw
    )
    sigma_pressure = jnp.max(jnp.abs(sigma_pressure_profile))
    property_pressure_spread = dp_total / p_ref

    return CoolingMarch(
        T_coolant=T_coolant, q_flux=q_flux, h_g=h_g,
        h_c=h_c_st, T_aw=T_aw, T_wc=T_wc,
        area_enh=area_enh, coking_margin=coking_margin,
        coolant_pressure=coolant_pressure, gas_pressure=gas_pressure,
        liner_pressure_differential=liner_pressure_differential,
        dp_total=dp_total,
        T_coolant_exit=T_coolant[0], land_min=land_min, residual=residual,
        sigma_thermal=sigma_thermal, sigma_pressure=sigma_pressure,
        sigma_pressure_profile=sigma_pressure_profile,
        coolant_mach=coolant_mach, coolant_velocity=coolant_velocity,
        hydraulic_diameter=jnp.broadcast_to(Dh, (n,)),
        hydraulic_roughness_m=jnp.broadcast_to(hydraulic_roughness_m, (n,)),
        relative_roughness=jnp.broadcast_to(relative_roughness, (n,)),
        darcy_factor=f_darcy_st,
        mu_bulk=mu_bulk, mu_wall=mu_wall, reynolds=reynolds,
        coolant_density=rho_st, coolant_cp=cp_st,
        coolant_property_margin=property_margin,
        mu_wall_clamped_count=mu_wall_clamped,
        property_pressure_spread=property_pressure_spread,
        eta_film_cooling=eta_film_cooling,
        eta_film=jnp.broadcast_to(eta_film, (n,)),
        T_film_in=T_film_in,
        T_pc_ref=T_pc_ref,
        coolant_wall_subcritical_margin=subcritical_margin,
        coolant_wall_Tc_literature_margin=Tc_lit_margin,
        coolant_correlation_id=corr_id,
        coolant_table_backed=surfaces is not None,
        coolant_wall_reference=wall_reference,
        coolant_table_file_sha256=None if surfaces is None else surfaces.table.file_sha256,
        energy_march_scheme=scheme,
    )


# --------------------------------------------------------------------------- #
# Solvable block: root-find the stationwise wall temperatures (square Newton)  #
# --------------------------------------------------------------------------- #
def solve_cooling(grid: StationGrid, *, Pc: Array, gamma: Array, Tc: Array,
                  c_star_del: Array, mdot_cool: Array, mission: MissionSpec,
                  gas_cp: Array, gas_Pr: Array, gas_mu: Array, gas_R: Array,
                  channel_width: Array | None = None,
                  channel_height: Array | None = None,
                  film_frac: Array | None = None,
                  mdot_film: Array | None = None,
                  film_slot_height: Array | None = None,
                  t_wall: Array | None = None,
                  coolant_outlet_pressure: Array | None = None,
                  mu_wall_correction: bool = True,
                  coolant_correlation: str | None = None,
                  energy_march_scheme: str | None = None,
                  rtol: float = 1e-12, atol: float = 1e-12,
                  max_steps: int = 64) -> tuple[Array, CoolingMarch]:
    """Solve R(T_wg) = 0 for the (n,) hot-gas-side wall-temperature vector.

    The differentiable seam (plan §12.1 rule 3, §4.3): the converged state is
    differentiated by Optimistix's implicit differentiation of the Newton root —
    never through the iterations.  Inner tolerances are set ≥100× tighter than
    any optimizer feasibility tolerance this block will see (plan rule 6).  The
    differentiable inputs — including the channel-geometry and film-fraction
    design variables and the gas transport inputs ``gas_cp, gas_Pr, gas_mu,
    gas_R`` (required, no MissionSpec defaults) — are passed as solver ``args``
    so total derivatives flow through the converged wall temperatures.
    Returns (T_wg*, CoolingMarch).
    """
    w = mission.channel_width if channel_width is None else channel_width
    h = mission.channel_height if channel_height is None else channel_height
    ff = 0.0 if film_frac is None else film_frac
    mf = (mdot_cool * ff / jnp.maximum(1.0 - ff, 1e-6)
          if mdot_film is None else mdot_film)
    sh = (mission.film_slot_height_default if film_slot_height is None
          else film_slot_height)
    tw = mission.t_wall if t_wall is None else t_wall
    p_out = Pc if coolant_outlet_pressure is None else coolant_outlet_pressure
    T_aw0 = jt.recovery_temperature(sonic_safe_mach(grid), gamma, Tc, gas_Pr)
    T_wg_init = 0.35 * T_aw0            # cool-wall seed (regen wall ≪ T_aw)

    def fn(T_wg, args):
        (
            Pc_, gamma_, Tc_, cstar_, mdot_, w_, h_, ff_, mf_, sh_, tw_,
            p_out_, cp_g_, Pr_g_, mu_g_, R_g_,
        ) = args
        return cooling_march(T_wg, grid, Pc=Pc_, gamma=gamma_, Tc=Tc_,
                             c_star_del=cstar_, mdot_cool=mdot_, mission=mission,
                             gas_cp=cp_g_, gas_Pr=Pr_g_, gas_mu=mu_g_,
                             gas_R=R_g_,
                             channel_width=w_, channel_height=h_,
                             film_frac=ff_, mdot_film=mf_, film_slot_height=sh_,
                             t_wall=tw_,
                             coolant_outlet_pressure=p_out_,
                             mu_wall_correction=mu_wall_correction,
                             coolant_correlation=coolant_correlation,
                             energy_march_scheme=energy_march_scheme).residual

    args = (
        Pc, gamma, Tc, c_star_del, mdot_cool, w, h, ff, mf, sh, tw, p_out,
        gas_cp, gas_Pr, gas_mu, gas_R,
    )
    solver = optx.Newton(rtol=rtol, atol=atol)
    sol = optx.root_find(fn, solver, T_wg_init, args=args,
                         max_steps=max_steps, throw=False)
    T_wg = sol.value
    march = cooling_march(T_wg, grid, Pc=Pc, gamma=gamma, Tc=Tc,
                          c_star_del=c_star_del, mdot_cool=mdot_cool,
                          mission=mission, gas_cp=gas_cp, gas_Pr=gas_Pr,
                          gas_mu=gas_mu, gas_R=gas_R,
                          channel_width=w, channel_height=h,
                          film_frac=ff, mdot_film=mf, film_slot_height=sh,
                          t_wall=tw, coolant_outlet_pressure=p_out,
                          mu_wall_correction=mu_wall_correction,
                          coolant_correlation=coolant_correlation,
                          energy_march_scheme=energy_march_scheme)
    residual_max = jnp.max(jnp.abs(march.residual))
    status_ok = sol.result == optx.RESULTS.successful
    finite = (jnp.all(jnp.isfinite(T_wg))
              & jnp.all(jnp.isfinite(march.residual))
              & jnp.all(jnp.isfinite(march.q_flux))
              & jnp.isfinite(march.dp_total)
              & jnp.isfinite(march.coolant_property_margin))
    # Status, residual closure, and finiteness are each required.  This is
    # JIT-safe even though ``throw=False`` is needed for feasibility probes.
    tol = jnp.asarray(max(rtol, atol), dtype=jnp.float64) * 10.0
    march = replace(march, solver_residual_max=residual_max,
                    solver_status_ok=status_ok,
                    solver_converged=status_ok & finite & (residual_max <= tol),
                    finite=finite)
    return T_wg, march
