"""
raosim.mdo.engine — Phase 7: the coupled whole-engine solve.

Integrates the four discipline blocks (nozzle performance, regen cooling,
pintle injector, electric pump feed) into ONE differentiable evaluation, so a
single gradient of any objective/constraint flows from the design vector x
through every block and both implicit-function-theorem solves (plan §12.3, gate
"all residual blocks converge without manual sequential iteration").

Coupling honesty (plan §4.1: "do not enlarge the nonlinear system merely to
appear coupled").  At the current physics fidelity the data flow is:

    outer state (Rt, mdot)  ──►  grid ──►  cooling  ─┐  (inner IFT: T_wg vector)
                                          injector   ├─►  Δp_regen, Δp_inj
                                                     ▼
             pump feed  ◄───  Δp_rise = Pc(1+χ) + Δp_regen + Δp_line − P_tank
                                                     ▼
                          P_electric, battery, drive masses, §3 ledger

So the §5 **hydraulic edge is now genuinely closed** — the cooling jacket Δp and
the injector Δp feed the pump rise (previously ``regen_dp_allowance = 0``
placeholders).  The wall-temperature vector is a real inner implicit solve.
Everything else is the explicit chain the physics actually is: the heat load and
feed pressures do not change the throat area or chamber mass flow, so (Rt, mdot)
stay a small outer root — kept implicit as the seam where the ONE genuine
two-way feedback lives.

The **combustion/mass-flow loop** (spray → η_c* → mdot → spray, plan §5) is the
only genuine 2-way coupling.  It is *off by default* (``couple_eta_cstar=False``
⇒ frozen ``mission.eta_cstar``): the plan flags it as the strongest edge but the
weakest physics and asks for the ablation.  With it on, R2's η_c* depends on the
injector TMR(mdot), so the outer Newton solves a real fixed point and the
``ablation_delta`` (coupled − frozen) is directly measurable (RQ1).

Nothing here touches CAD or the reporting workflow (plan rule 10).
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import lrekit.numerics.jax  # noqa: F401  -- float64
import jax.numpy as jnp
import jax.scipy as jsp
import optimistix as optx

from lrekit.numerics.jax import thermal as jt
from lrekit.numerics.jax.primitives import isentropic_pressure_ratio, mach_from_area_ratio
from lrekit.optimization.assembly import StateScales
from lrekit.optimization.properties import ChamberSurfaces
from lrekit.optimization.schema import DesignVector, MissionSpec
from lrekit.optimization.grid import chamber_barrel_length, GridTopology
from lrekit.optimization.nozzle import (
    ContourOutcome,
    ContourProviderSelection,
    evaluate_contour,
)
from lrekit.optimization.cooling import (
    COOLANT_WALL_MARGIN_SCALE_K, solve_cooling, CoolingMarch,
    film_cooling_efficiency,
)
from lrekit.optimization.injector import injector_readouts, InjectorReadout
from lrekit.optimization.coolant_properties import coolant_surfaces_for
from lrekit.optimization.pintle import (
    INERT_MARGIN,
    PintleComponent,
    is_movable,
    pintle_component,
)
from lrekit.optimization.mass import chamber_mass, ChamberMassBreakdown
from lrekit.optimization.envelope import (
    chamber_envelope, envelope_margins, fractional_margin, ChamberEnvelope,
)
from lrekit.optimization.pump import electric_feed, ElectricFeed
from lrekit.optimization.structures import (
    nozzle_collapse_screen,
    rib_supported_liner_buckling_screen,
)
from lrekit.optimization.coolant_htd import htd_is_applicable
from lrekit.core.coolants import SIEDER_TATE_RE_MIN
from lrekit.optimization.propellants import get_propellant

Array = jnp.ndarray


def _smooth_min(values: Array, sharpness: float) -> Array:
    """Conservative differentiable lower envelope (never above ``min``)."""
    v = jnp.asarray(values, dtype=jnp.float64)
    return -jsp.special.logsumexp(-sharpness * v) / sharpness


def _smooth_max(values: Array, sharpness: float) -> Array:
    """Conservative differentiable upper envelope (never below ``max``)."""
    v = jnp.asarray(values, dtype=jnp.float64)
    return jsp.special.logsumexp(sharpness * v) / sharpness


# --------------------------------------------------------------------------- #
# Optional spray → c* feedback surrogate (default OFF — see module doc)         #
# --------------------------------------------------------------------------- #
def eta_cstar_coupled(TMR: Array, mission: MissionSpec) -> Array:
    """Screening c*-efficiency vs total momentum ratio, peaked at TMR_opt
    (smooth log-Gaussian).  A *screening knob*, not validated physics — the
    corpus (Sakaki 2016/2017, Hwang s42405) shows η_c* varies with TMR with a
    config-dependent optimum near TMR≈1; used only when the coupling is on."""
    z = jnp.log(jnp.maximum(TMR, 1e-9) / mission.eta_cstar_tmr_opt) \
        / mission.eta_cstar_tmr_width
    return mission.eta_cstar_max * jnp.exp(-0.5 * z * z)


def _resolve_of(x: DesignVector, mission: MissionSpec) -> Array:
    """Effective mixture ratio for this solve.

    ``x.layout`` is static pytree aux, so its branch is resolved at trace time;
    design intent is never encoded in the physical O/F scalar.  A fixed layout
    reads the mission value and a variable layout reads the design value.
    """

    return x.layout.resolve_of(x.OF, mission.OF)


def _split(mdot: Array, mission: MissionSpec,
           OF: Array | None = None) -> tuple[Array, Array]:
    """Propellant mass-flow split at the effective mixture ratio."""

    of = jnp.asarray(mission.OF if OF is None else OF, dtype=jnp.float64)
    mdot_f = mdot / (1.0 + of)
    mdot_o = mdot * of / (1.0 + of)
    return mdot_f, mdot_o


def _eta_cstar(mdot: Array, x: DesignVector, mission: MissionSpec,
               surfaces: ChamberSurfaces, couple: bool) -> Array:
    if not couple:
        base = jnp.asarray(mission.eta_cstar, dtype=jnp.float64)
    else:
        mdot_f, mdot_o = _split(mdot, mission, _resolve_of(x, mission))
        inj = injector_readouts(Pc=x.Pc, chi_f=x.dp_f_frac, chi_o=x.dp_o_frac,
                                D_pintle=x.D_pintle, mdot_fuel=mdot_f,
                                mdot_ox=mdot_o, mission=mission,
                                t_post=x.t_post, D_cg=x.D_cg)
        base = eta_cstar_coupled(inj.momentum_ratio, mission)
    # film-cooling c* penalty: the wall-film fuel burns fuel-rich and does not
    # fully contribute to core combustion (§6.2b; the film's performance cost).
    return base * (1.0 - mission.film_cstar_penalty * x.film_frac)


# --------------------------------------------------------------------------- #
# Outer coupled residual on (Rt, mdot)                                          #
# --------------------------------------------------------------------------- #
def engine_residual(y: Array, x: DesignVector, mission: MissionSpec,
                    surfaces: ChamberSurfaces, scales: StateScales,
                    couple: bool) -> Array:
    """R(y, x) on the 2-vector y = [Rt_hat, mdot_hat] (scaled).

    R1 thrust closure; R2 c*-mass-flow closure.  When ``couple`` the η_c* in R2
    depends on TMR(mdot) → a genuine fixed point; otherwise triangular."""
    Rt = y[0] * scales.Rt_ref
    mdot = y[1] * scales.mdot_ref
    Pc, eps = x.Pc, x.eps
    of = _resolve_of(x, mission)

    gamma = surfaces.gamma(Pc, of)
    cstar_ideal = surfaces.c_star_ideal(Pc, of)
    eta_cs = _eta_cstar(mdot, x, mission, surfaces, couple)
    cstar_del = eta_cs * cstar_ideal

    Cf_ideal = jt.ambient_thrust_coefficient(eps, gamma, Pc, mission.Pa)
    Cf = mission.eta_CF * Cf_ideal
    At = jnp.pi * Rt * Rt
    R1 = (mission.thrust - Cf * Pc * At) / mission.thrust
    R2 = (mdot - Pc * At / cstar_del) / scales.mdot_ref
    return jnp.stack([R1, R2])


def _initial_state(x: DesignVector, mission: MissionSpec,
                   surfaces: ChamberSurfaces, scales: StateScales) -> Array:
    of = _resolve_of(x, mission)
    gamma = surfaces.gamma(x.Pc, of)
    Cf = mission.eta_CF * jt.ambient_thrust_coefficient(
        x.eps, gamma, x.Pc, mission.Pa)
    Rt = jnp.sqrt(mission.thrust / (Cf * x.Pc * jnp.pi))
    cstar_del = mission.eta_cstar * surfaces.c_star_ideal(x.Pc, of)
    mdot = x.Pc * jnp.pi * Rt * Rt / cstar_del
    return jnp.stack([Rt / scales.Rt_ref, mdot / scales.mdot_ref])


# --------------------------------------------------------------------------- #
# Full engine result                                                           #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EngineResult:
    # converged state + performance
    Rt: Array
    mdot: Array
    T_wg: Array           # (n,) solved gas-side wall temperatures [K]
    eta_cstar: Array
    Cf_ideal: Array
    Cf: Array
    Isp: Array
    #: Mixture ratio this solve actually used.  When O/F is a design variable
    #: this is the optimiser's value, NOT ``mission.OF`` -- the host bridge must
    #: read it from here or it will re-derive a stale split.
    OF: Array
    Me: Array
    Pe: Array
    thrust_residual: Array
    # Typed provider outcome.  A failed provider retains a fixed-shape carrier
    # grid but cannot be accepted merely because that carrier is finite.
    contour_outcome: ContourOutcome
    # blocks
    cooling: CoolingMarch
    injector: InjectorReadout
    # Pintle hardware, structure and valve readouts (mdo/pintle.py).
    pintle: PintleComponent
    feed: ElectricFeed
    # routed hydraulic edge (closed §5 loop)
    dp_regen: Array
    dp_rise_fuel: Array
    dp_rise_ox: Array
    # Explicit smooth objective branches.  The electric branch is not a
    # physical package total: its battery choice is a log-sum-exp surrogate.
    # The partial-dry branch adds liner, channel lands, closeout and the
    # pintle post (plus the valve's centre rod), but still excludes the
    # injector body, faceplate, orifice plate, manifolds, valves, lines,
    # gimbal, and mounts.
    electric_package_objective_mass: Array
    dry_mass_partial_objective_mass: Array
    electric_package_exact_mass: Array
    dry_mass_partial_exact_mass: Array
    # Thrust-chamber structural metal integrated on the resolved station grid.
    # This is the differentiable optimizer proxy, not as-built/CAD-linked mass;
    # the host withholds that claim until a matching geometry_id part is built.
    chamber_mass: ChamberMassBreakdown
    # Smallest enclosing cylinder of the cooled chamber (SP-125 §2.1 item 6).
    # A lower bound on the installed envelope -- no flange, injector body or
    # feed hardware.  See lrekit.optimization.envelope.
    envelope: ChamberEnvelope
    mass_ledger: dict
    # constraint margins (reporting scalars; ≥0 feasible)
    constraints: dict
    # reported diagnostics (not constraints)
    diagnostics: dict
    # Explicit numerical status: feasibility must not be inferred from a
    # partially converged root merely because its reported physics is finite.
    solver_residual_max: Array
    solver_status_ok: Array
    solver_converged: Array
    finite: Array

    @property
    def objective_mass(self) -> Array:
        """Deprecated electric-objective alias; optimizers select explicitly."""

        return self.electric_package_objective_mass

    @property
    def package_mass(self) -> Array:
        """Deprecated compatibility alias for the electric objective."""

        return self.electric_package_objective_mass


def chamber_surfaces_for(mission: MissionSpec) -> ChamberSurfaces:
    """Resolve the chamber property surfaces a mission selects (IBR-54).

    ``mission.cea_table_path`` is ``"catalog"`` (default: the packaged NASA
    CEA v2 table, frozen-chamber baseline), a v2 table path, or the explicit
    ``"constant"`` screening mode (flat surfaces from the mission's labelled
    constants).  O/F is a physically meaningful lever only with a table and an
    unpinned O/F.  See :func:`lrekit.optimization.properties.surfaces_for_mission`.
    """
    from lrekit.optimization.properties import surfaces_for_mission

    return surfaces_for_mission(mission)


def solve_engine(x: DesignVector, mission: MissionSpec, *,
                 couple_eta_cstar: bool = False,
                 surfaces: ChamberSurfaces | None = None,
                 topo: GridTopology = GridTopology(),
                 contour_provider: ContourProviderSelection = None,
                 rtol: float = 1e-12, atol: float = 1e-12,
                 max_steps: int = 64) -> EngineResult:
    """Solve the coupled engine at design point ``x`` and assemble every block.

    Differentiable end-to-end: the outer (Rt, mdot) root and the inner cooling
    wall-temperature root are each closed by the IFT, so ``jax.grad`` of any
    output flows through both plus the explicit injector/pump chain.
    """
    surfaces = surfaces if surfaces is not None else chamber_surfaces_for(mission)
    scales = StateScales.from_mission(mission)

    def fn(y, args):
        return engine_residual(y, args, mission, surfaces, scales,
                               couple_eta_cstar)

    sol = optx.root_find(fn, optx.Newton(rtol=rtol, atol=atol),
                         _initial_state(x, mission, surfaces, scales),
                         args=x, max_steps=max_steps, throw=False)
    y = sol.value
    resid = fn(y, x)
    Rt = y[0] * scales.Rt_ref
    mdot = y[1] * scales.mdot_ref
    Pc, eps = x.Pc, x.eps
    of = _resolve_of(x, mission)

    gamma = surfaces.gamma(Pc, of)
    Tc = surfaces.Tc(Pc, of)
    eta_cs = _eta_cstar(mdot, x, mission, surfaces, couple_eta_cstar)
    cstar_del = eta_cs * surfaces.c_star_ideal(Pc, of)

    # --- performance ------------------------------------------------------- #
    Cf_ideal = jt.ambient_thrust_coefficient(eps, gamma, Pc, mission.Pa)
    Cf = mission.eta_CF * Cf_ideal
    Me = mach_from_area_ratio(eps, gamma, supersonic=True)
    Pe = Pc * isentropic_pressure_ratio(Me, gamma)
    Isp = Cf * cstar_del / mission.g0
    # The helper exposes the raw attached-flow ratio Pe/p_sep.  Design
    # admission requires the SP-8120-style 20% reserve, while vacuum is an
    # automatic finite pass because an ambient-referenced separation criterion
    # has no physical threshold there.
    sep_raw_margin = jt.schmucker_separation_margin(eps, gamma, Pc, mission.Pa)
    sep_margin = jnp.where(
        mission.Pa <= 0.0, 1.0,
        sep_raw_margin - mission.separation_design_margin,
    )

    mdot_f, mdot_o = _split(mdot, mission, of)

    # --- cooling (inner IFT solve on the stationwise wall temperatures) ----- #
    contour_outcome = evaluate_contour(
        Rt, eps, mission, topo, gamma=gamma, provider=contour_provider
    )
    grid = contour_outcome.grid
    # Defined architecture: ``film_frac`` is a fuel branch that bypasses the
    # regenerative jacket.  Only the remainder reaches that jacket; sending
    # total fuel through it double-counts film and overstates heat capacity.
    mdot_film = mdot_f * x.film_frac
    mdot_cool = mission.cooling_fraction * (mdot_f - mdot_film)
    # Bartz/recovery gas transport and the core gas constant from the same
    # chamber surfaces (contract item 2): CEA frozen cp/Pr/mu of the v2 table,
    # or the labelled SP-125 estimates in constant mode.
    gas = surfaces.transport(Pc, of)
    T_wg, cooling = solve_cooling(grid, Pc=Pc, gamma=gamma, Tc=Tc,
                                  c_star_del=cstar_del, mdot_cool=mdot_cool,
                                  gas_cp=gas.cp, gas_Pr=gas.Pr, gas_mu=gas.mu,
                                  gas_R=surfaces.R_gas(Pc, of),
                                  mission=mission, channel_width=x.channel_width,
                                  channel_height=x.channel_height,
                                  film_frac=x.film_frac, mdot_film=mdot_film,
                                  t_wall=x.t_wall,
                                  coolant_outlet_pressure=(
                                      Pc * (1.0 + x.dp_f_frac)
                                  ))
    dp_regen = cooling.dp_total

    # --- injector ---------------------------------------------------------- #
    # The MDO jacket is fuel-cooled, so the fuel reaches the injector at the
    # jacket-outlet state.  With a coolant property table the injector
    # metering uses that density, rho(T_coolant_exit, p_jacket_outlet)
    # (IBR-54 round 3); the pump/suction keep the tank density.  Constant
    # mode keeps mission.rho_fuel (unchanged).  The bypass branch of a
    # cooling_fraction < 1 jacket is not mixed in (default 1.0).  With the
    # optional eta_c* feedback (couple_eta_cstar, default off) the injector
    # is evaluated inside the outer (Rt, mdot) root, before the cooling solve
    # exists, so that mode keeps the tank density for a self-consistent
    # fixed point.
    coolant_surfaces = coolant_surfaces_for(mission)
    if coolant_surfaces is not None and not couple_eta_cstar:
        rho_fuel_injector = coolant_surfaces.rho(
            cooling.T_coolant_exit, Pc * (1.0 + x.dp_f_frac))
    else:
        rho_fuel_injector = None
    injector = injector_readouts(
        Pc=Pc, chi_f=x.dp_f_frac, chi_o=x.dp_o_frac, D_pintle=x.D_pintle,
        mdot_fuel=mdot_f, mdot_ox=mdot_o, mission=mission,
        t_post=x.t_post, D_cg=x.D_cg, rho_fuel=rho_fuel_injector)
    # The pintle as a hardware component: post (and valve rod) mass, post
    # pressure screen, Son opening over the throttle range, and fits.
    pintle = pintle_component(
        D_pintle=x.D_pintle, t_post=x.t_post, D_cg=x.D_cg, Pc=Pc,
        chi_f=x.dp_f_frac, Rt=Rt, injector=injector, mission=mission)
    movable = is_movable(mission)
    inert = jnp.asarray(INERT_MARGIN, dtype=jnp.float64)

    # --- CLOSE the §5 hydraulic edge: cooling Δp + injector Δp → pump rise --- #
    dp_rise_f = (Pc * (1.0 + x.dp_f_frac) + dp_regen
                 + mission.line_dp_allowance - mission.P_tank_fuel)
    dp_rise_o = (Pc * (1.0 + x.dp_o_frac)
                 + mission.line_dp_allowance - mission.P_tank_ox)
    feed = electric_feed(mdot_fuel=mdot_f, mdot_ox=mdot_o,
                         dp_rise_fuel=dp_rise_f, dp_rise_ox=dp_rise_o,
                         N_rpm=x.N_rpm, mission=mission)

    # --- §3 mass ledger (battery max = reporting epigraph only) ------------- #
    m_batt_objective = _smooth_max(jnp.stack([
        feed.battery.energy_limited_mass, feed.battery.power_limited_mass]), 2.0) \
        * mission.battery_structural_margin
    m_batt_energy_installed = (
        feed.battery.energy_limited_mass * mission.battery_structural_margin
    )
    m_batt_power_installed = (
        feed.battery.power_limited_mass * mission.battery_structural_margin
    )
    m_batt_exact = jnp.maximum(
        m_batt_energy_installed, m_batt_power_installed
    )
    # Thrust-chamber structure is integrated geometrically (Pappus/shell
    # volume) from the same station grid the cooling march uses.  SP-125 eq.
    # 8-32 is a propellant-tank relation that corroborates the geometry; it is
    # not a prescribed thrust-chamber mass model (see mdo/mass.py).  Thus the
    # optimizer can trade wall thickness and channel geometry against feed-
    # system mass instead of minimising only the electric package.  The pintle
    # post (and valve rod) now enters the same way, from its own geometry; the
    # rest of the injector needs the resolved machined layout, which lives on
    # the host side (lrekit.assembly.mass.injector_mass_ledger), so the injector
    # total stays unavailable rather than being written as a misleading zero.
    chamber = chamber_mass(
        grid, mission,
        t_wall=x.t_wall,
        channel_width=x.channel_width,
        channel_height=x.channel_height,
        # The jacket is sized against the SOLVED jacket pressure, so the
        # structure and the hydraulics cannot disagree about the load.
        coolant_pressure=cooling.coolant_pressure,
    )
    # SP-8087 sec. 2.1.3 nozzle hoop-compression collapse.  The jacket alone
    # is screened (conservative: crediting the land-stiffened liner/jacket
    # sandwich needs SP-8007 sec. 4.4), over the full divergent length, which
    # assumes no retainer bands.
    collapse = nozzle_collapse_screen(
        grid, mission,
        gas_pressure=cooling.gas_pressure,
        shell_thickness=chamber.closeout_thickness,
        shell_length=(mission.length_pct / 100.0)
        * (Rt * jnp.sqrt(x.eps) - Rt) / jnp.tan(jnp.deg2rad(15.0)),
    )
    # Local liner collapse is distinct from the closeout/nozzle-shell screen
    # above.  The coolant-over-gas differential compresses the liner between
    # adjacent ribs; mirror the traditional pipeline's long-plate screen using
    # the same resolved pressure profile, contour radius and channel width.
    liner_buckling = rib_supported_liner_buckling_screen(
        pressure_differential=cooling.liner_pressure_differential,
        inner_radius=grid.r,
        wall_thickness=x.t_wall,
        unsupported_span=x.channel_width,
        elastic_modulus=mission.liner_E,
        poisson_ratio=mission.liner_poisson,
    )
    # SP-125 §2.1 item 6: the smallest enclosing cylinder of the cooled thrust
    # chamber.  A LOWER BOUND on the installed envelope -- it has no flange,
    # injector body or feed hardware; see lrekit.optimization.envelope.
    envelope = chamber_envelope(
        grid,
        t_wall=x.t_wall,
        channel_height=x.channel_height,
        # Reuse the jacket the mass ledger already solved, so the envelope and
        # the mass cannot describe different jackets.
        closeout_thickness=chamber.closeout_thickness,
    )
    envelope_d_margin, envelope_l_margin = envelope_margins(envelope, mission)
    ledger = {
        "pumps": feed.pump_mass, "motors": feed.motor_mass,
        "inverters": feed.inverter_mass,
        "battery_energy_installed": m_batt_energy_installed,
        "battery_power_installed": m_batt_power_installed,
        "battery_selected_exact": m_batt_exact,
        "battery_objective_smooth": m_batt_objective,
        "thrust_chamber_liner": chamber.liner,
        "thrust_chamber_lands": chamber.lands,
        "thrust_chamber_closeout": chamber.closeout,
        "thrust_chamber": chamber.total,
        "pintle_post": pintle.post_mass,
        "pintle_rod": pintle.rod_mass,
        "pintle_component": pintle.mass,
    }
    electric_package_objective_mass = (
        feed.pump_mass
        + feed.motor_mass
        + feed.inverter_mass
        + m_batt_objective
    )
    electric_package_exact_mass = (
        feed.pump_mass
        + feed.motor_mass
        + feed.inverter_mass
        + m_batt_exact
    )
    dry_mass_partial_objective_mass = (
        electric_package_objective_mass + chamber.total + pintle.mass
    )
    dry_mass_partial_exact_mass = (
        electric_package_exact_mass + chamber.total + pintle.mass
    )
    ledger.update({
        "electric_package_objective_smooth": electric_package_objective_mass,
        "electric_package_exact": electric_package_exact_mass,
        "dry_mass_partial_objective_smooth": dry_mass_partial_objective_mass,
        "dry_mass_partial_exact": dry_mass_partial_exact_mass,
    })

    # --- constraint margins (reporting scalars; ≥0 feasible) ---------------- #
    outer_residual_max = jnp.max(jnp.abs(resid))
    outer_status_ok = sol.result == optx.RESULTS.successful
    of_valid = jnp.isfinite(of) & (of > 0.0)
    base_finite = (jnp.all(jnp.isfinite(y)) & jnp.all(jnp.isfinite(resid))
                   & jnp.isfinite(Cf) & jnp.isfinite(Isp) & cooling.finite
                   & of_valid)
    # The root API is intentionally called with throw=False so infeasible NLP
    # probes remain differentiable.  Residual closure plus finiteness is the
    # JIT-safe solver-success predicate carried into feasibility below.
    outer_tol = jnp.asarray(max(rtol, atol), dtype=jnp.float64) * 10.0
    solver_status_ok = outer_status_ok & cooling.solver_status_ok

    chart_scale = jnp.stack([
        grid.chart_domain_violation[0] / 46.0,
        grid.chart_domain_violation[1] / 46.0,
        grid.chart_domain_violation[2] / 40.0,
        grid.chart_domain_violation[3] / 40.0,
    ])
    coolant_name = get_propellant(mission.propellant_name).coolant_name
    coking_applicable = not htd_is_applicable(coolant_name)

    constraints = {
        "thrust_residual": resid[0],
        "separation_margin": sep_margin,
        # Retain the exact stationwise extrema for IFT wall constraints: a
        # broad smooth envelope perturbs their root sensitivities.  The active
        # stations are fixed-topology and tied only at measure-zero points.
        "coking_margin_min": (
            jnp.min(cooling.coking_margin)
            if coking_applicable else jnp.asarray(1.0, dtype=jnp.float64)
        ),
        "land_min": cooling.land_min,
        "chug_margin_min": _smooth_min(jnp.stack([
            injector.chug_margin_fuel, injector.chug_margin_ox]), 100.0),
        # Son two-branch transition: only the movable valve has a moving tip.
        # A slotted post previously carried this row with no hardware behind
        # it; it is now inert there and marked not applicable.
        "pintle_transition_margin": (
            injector.transition_margin if movable else inert
        ),
        "nss_margin_min": _smooth_min(jnp.stack([
            feed.fuel.nss_margin, feed.ox.nss_margin]), 100.0),
        "tip_speed_margin_min": _smooth_min(jnp.stack([
            feed.fuel.tip_speed_margin, feed.ox.tip_speed_margin]), 10.0),
        # HARCC aspect-ratio validity cap (Pizzarelli/Carlile/Mirzamoghadam)
        "aspect_ratio_margin": (mission.channel_aspect_ratio_max
                                - x.channel_height / x.channel_width),
        # blockage-factor band — BF with TMR are the two master pintle knobs
        # (Hwang 2022; Freeberg 2019).  Slots exist only on the fixed post; a
        # continuous radial gap has no blockage factor.
        "blockage_lo_margin": (
            inert if movable
            else injector.blockage_factor - mission.blockage_factor_min
        ),
        "blockage_hi_margin": (
            inert if movable
            else mission.blockage_factor_max - injector.blockage_factor
        ),
        # Pintle component rows (lrekit.optimization.pintle).
        "pintle_post_stress_margin": pintle.post_stress_margin,
        "pintle_wall_fit_margin": pintle.wall_fit_margin,
        "pintle_min_opening_margin": pintle.min_opening_margin,
        "pintle_center_gap_fit_margin": pintle.center_gap_fit_margin,
        "pintle_module_fit_margin": pintle.module_fit_margin,
        # SP-125 combined liner stress. ``liner_sigma_allow`` is already the
        # post-FOS allowable; post-processing reconstructs the traditional
        # material yield as allowable*FOS so both pipelines enforce the same
        # governing inequality.
        "structural_stress_margin": (
            mission.liner_sigma_allow
            - jnp.max(
                cooling.sigma_thermal
                + jnp.abs(cooling.sigma_pressure_profile)
            )
        ),
        # Classical rib-bay plate screen, kept separate from SP-125 eq. 4-29.
        # The stationwise fractional form 1 - applied/critical has exactly the
        # same zero/sign as the traditional critical/applied >= 1 gate and is
        # an interpretable O(1) distance from the modeled collapse boundary.
        "liner_buckling_margin": jnp.min(
            1.0
            - liner_buckling.compressive_stress_profile
            / jnp.maximum(liner_buckling.critical_stress_profile, 1.0e-9)
        ),
        # allowable gas-side wall temperature (Mirzamoghadam: a primary design
        # criterion).  Required now that t_wall is a variable — a thicker wall
        # lowers T_wc but RAISES T_wg, so both sides must be bounded.
        "wall_temp_margin": mission.liner_T_wg_max - jnp.max(T_wg),
        # Film system must provide the required flow with its configured
        # capacity margin (SP-8087 design point commonly sets this to 2x).
        "film_capacity_margin": (mission.film_system_capacity_fraction
                                 - mission.film_capacity_margin * x.film_frac),
        # Both interpolant and chart evaluators clamp only for numerical safety;
        # their actual valid domains are hard NLP constraints.
        # A sampled CEA surface has a real validity box.  The constant fallback
        # has only interpolator-scaffolding axes, so ``domain_margin`` returns an
        # inert value and the manifest marks this row not applicable.  The exact
        # normalized min gives exactly zero at a sampled boundary (no log-sum-
        # exp bias that turns a valid boundary point into a small violation).
        "property_domain_margin": surfaces.domain_margin(Pc, of),
        # The coolant (T, p) property-table box (contract item 3; inert 1.0
        # for a constant-property coolant).
        "coolant_property_domain_margin": cooling.coolant_property_margin,
        # Sieder-Tate validity: smooth-max coolant-side wall below the coolant
        # pseudo-critical temperature at the jacket property pressure, /100 K
        # (IBR-54 round 3; inert 1.0 for a constant-property coolant).
        "coolant_wall_subcritical_margin": cooling.coolant_wall_subcritical_margin,
        "chart_domain_margin": -_smooth_max(chart_scale, 40.0),
        "wall_monotonic_margin": grid.wall_monotonic_margin,
        # The chamber barrel must have non-negative length.  SP-125 defines the
        # chamber volume as injector face to throat plane (printed p. 88), so
        # the shoulder, convergent cone and upstream throat arc already consume
        # part of L*.A_t; at small L*, high contraction ratio or a shallow
        # convergent angle they can consume all of it.  Reported as a margin
        # rather than clamped: clamping would manufacture chamber volume the
        # design does not have.
        "chamber_volume_margin": chamber_barrel_length(Rt, mission),
        # SP-125 (printed p. 336): the thin-shell hoop treatment used to size
        # the structural jacket is only valid while t/r <= ~1/15.  A jacket
        # thick enough to violate it is reporting that the alloy or the jacket
        # pressure is wrong -- e.g. a copper closeout at this Pc needs 5-7 mm
        # on a 91 mm radius, which is outside the model.
        "jacket_thin_shell_margin": chamber.closeout_thin_shell_margin,
        # SP-8087 sec. 2.1.3's third structural job: "hoop support about the
        # expansion nozzle to resist collapse from hoop compression ... during
        # operation at sea level, where jet separation occurs during start and
        # shutdown and the nozzle runs overexpanded".  SP-8120 sec. 2.2 records
        # the failure.  This is NOT the separation constraint -- separation asks
        # whether the flow detaches, collapse asks whether the shell survives
        # the external pressure while attached and overexpanded.
        "nozzle_collapse_margin": collapse.normalized_margin,
        # A contour provider reports failure explicitly.  Its fixed-shape
        # carrier grid lets this evaluation complete, but never turns provider
        # failure into an implicit TOP/Bézier fallback or a NaN sentinel.
        "contour_provider_margin": jnp.where(
            contour_outcome.available & ~contour_outcome.infeasible,
            1.0,
            -1.0,
        ),
        # --- SP-125 §2.1 requirement screens (items 5 and 6) ---------------- #
        # FRACTIONAL margins (1 - value/limit), dimensionless and O(1) at every
        # thrust class -- see lrekit.optimization.envelope.fractional_margin for why the
        # absolute form is unusable here.  Inert at the MissionSpec sentinel
        # defaults; they bind only when a requirement supplies a real limit.
        #
        # All three screen a LOWER BOUND on the true installed quantity, so a
        # satisfied margin does NOT prove the requirement is met.  That is why
        # the requirement layer classifies them as partially enforced rather
        # than enforced, and why the mass one is named for the partial quantity
        # it actually bounds.  Reporting them as full requirement satisfaction
        # would be exactly the "fake zero" failure mode the output contract
        # exists to prevent.
        "envelope_diameter_margin": envelope_d_margin,
        "envelope_length_margin": envelope_l_margin,
        # dry_mass_partial = smooth electric-feed objective + thrust-chamber
        # structure + pintle post/rod.  Missing: injector body, faceplate and
        # orifice plate, manifolds, valves, lines, gimbal, mounts (see
        # docs/subsystems/S10-interface-and-mass-ledger/HARDWARE_MASS_LEDGER.md `excludes`).
        "dry_mass_partial_margin": fractional_margin(
            dry_mass_partial_objective_mass, mission.dry_mass_max
        ),
        "engine_residual_margin": outer_tol - outer_residual_max,
        "cooling_residual_margin": (jnp.asarray(max(rtol, atol), dtype=jnp.float64)
                                    * 10.0 - cooling.solver_residual_max),
        "solver_status_margin": jnp.where(solver_status_ok, 1.0, -1.0),
        # Replaced below after every applicable discipline margin has been
        # included in the finite check.  The placeholder keeps the dict shape
        # static while constructing the remaining rows.
        "finite_margin": jnp.where(base_finite, 1.0, -1.0),
        # Nasuti & Pizzarelli (2021), Eq. (9), requires the bulk real-fluid
        # beta/cp(T,p) term.  The current cooling march has no such surface, so
        # this is deliberately NaN plus an unavailable mask in ConstraintState,
        # never a fabricated passing number.  RP-1-class coolants mark the row
        # not applicable and retain their SP-8087 coking constraint instead.
        "coolant_htd_margin": jnp.asarray(jnp.nan, dtype=jnp.float64),
    }
    # A finite root state is not enough if a downstream injector/feed/structure
    # margin became NaN.  The HTD row is deliberately NaN with an unavailable
    # mask until its real-fluid surface exists, so it is the sole excluded row.
    discipline_finite = jnp.all(jnp.stack([
        jnp.isfinite(value)
        for name, value in constraints.items()
        if name not in {"finite_margin", "coolant_htd_margin"}
    ]))
    finite = base_finite & discipline_finite
    constraints["finite_margin"] = jnp.where(finite, 1.0, -1.0)
    solver_converged = (solver_status_ok & finite
                        & (outer_residual_max <= outer_tol)
                        & cooling.solver_converged)
    # reported diagnostics (NOT constraints — the coolant-Mach margin is ~173x,
    # so constraining it would only add a dead Jacobian column, §10.4)
    diagnostics = {
        # IBR-54 coolant variable-property state (contract item 3).
        "coolant_mu_wall_clamped_count": cooling.mu_wall_clamped_count,
        "coolant_property_pressure_spread": cooling.property_pressure_spread,
        "coolant_reynolds_min": jnp.min(cooling.reynolds),
        "coolant_mu_bulk_min": jnp.min(cooling.mu_bulk),
        "coolant_mu_wall_max": jnp.max(cooling.mu_wall),
        "coolant_density_min": jnp.min(cooling.coolant_density),
        "coolant_cp_max": jnp.max(cooling.coolant_cp),
        # Fuel density at the injector (jacket outlet with a coolant table;
        # the tank value mission.rho_fuel otherwise).
        "injector_fuel_density": (
            rho_fuel_injector if rho_fuel_injector is not None
            else jnp.asarray(mission.rho_fuel, dtype=jnp.float64)),
        # Minimum station Reynolds number relative to the range the coolant
        # correlation is used in (report-only).  Re >= 1e4 is the turbulent
        # range commonly quoted for Sieder-Tate (Sieder & Tate 1936; the
        # traditional screen warns below it) -- source not page-verified
        # here (verified_on_page = false).
        "coolant_reynolds_min_vs_sieder_tate_range": (
            jnp.min(cooling.reynolds) / SIEDER_TATE_RE_MIN),
        # Chamber gas state used by Bartz (frozen transport) and diagnostics.
        "gas_cp": gas.cp,
        "gas_Pr": gas.Pr,
        "gas_mu": gas.mu,
        "gamma_eq_diagnostic": surfaces.gamma_eq(Pc, of),
        "c_star_eq_diagnostic": surfaces.c_star_eq(Pc, of),
        "coolant_mach": cooling.coolant_mach,
        "coolant_mach_limit": jnp.asarray(0.35),
        "coolant_velocity": cooling.coolant_velocity,
        "sigma_thermal_max": jnp.max(cooling.sigma_thermal),
        "sigma_pressure": cooling.sigma_pressure,
        "sigma_combined_max": jnp.max(
            cooling.sigma_thermal
            + jnp.abs(cooling.sigma_pressure_profile)
        ),
        "liner_buckling_safety_ratio_min": liner_buckling.margin,
        "film_capacity_required": (x.film_frac * mission.film_capacity_margin),
        "film_system_capacity": jnp.asarray(mission.film_system_capacity_fraction),
        "eta_film_cooling": film_cooling_efficiency(
            mdot_film, grid, mission),
        # Physical counterparts of the three fractional requirement margins,
        # kept here so a report can print metres and kilograms while the NLP
        # consumes the dimensionless form.  All three are LOWER BOUNDS on the
        # installed quantity (no flange, injector body or feed hardware).
        "envelope_diameter_partial": envelope.diameter,
        "envelope_length_partial": envelope.length,
        "dry_mass_partial_objective": dry_mass_partial_objective_mass,
        "dry_mass_partial_exact": dry_mass_partial_exact_mass,
        # Deprecated diagnostic alias retained for one compatibility release.
        "dry_mass_partial": dry_mass_partial_objective_mass,
        "contour_provider_available": contour_outcome.available,
        "contour_provider_infeasible": contour_outcome.infeasible,
        "contour_provider_reason_code": contour_outcome.reason_code,
        "contour_provider_model_code": contour_outcome.provider_model_code,
        # Pintle component readouts in physical units (mdo/pintle.py).
        "pintle_post_hoop_stress": pintle.post_hoop_stress,
        "pintle_post_inner_diameter": pintle.post_inner_diameter,
        "pintle_opening_full": pintle.opening_full,
        "pintle_opening_throttle_min": pintle.opening_throttle_min,
        "pintle_module_diameter": pintle.module_diameter,
        "pintle_chamber_diameter": pintle.chamber_diameter,
    }
    if cooling.coolant_table_backed:
        # The pseudo-critical line is a property of the coolant table, so
        # these keys exist only for a table-backed coolant (no placeholder
        # numbers in constant mode).  coolant_T_pc_ref is the reference of
        # the hard coolant_wall_subcritical row [K]; the literature-Tc margin
        # (Tc_lit - max T_wc) is report-only [K].
        diagnostics["coolant_T_pc_ref"] = cooling.T_pc_ref
        diagnostics["coolant_wall_Tc_literature_margin"] = (
            cooling.coolant_wall_Tc_literature_margin)
        diagnostics["coolant_wall_subcritical_margin_K"] = (
            cooling.coolant_wall_subcritical_margin * COOLANT_WALL_MARGIN_SCALE_K)

    return EngineResult(
        Rt=Rt, mdot=mdot, T_wg=T_wg, eta_cstar=eta_cs, Cf_ideal=Cf_ideal,
        Cf=Cf, Isp=Isp, Me=Me, Pe=Pe,
        OF=of,
        thrust_residual=resid[0], contour_outcome=contour_outcome,
        cooling=cooling, injector=injector, pintle=pintle, feed=feed,
        dp_regen=dp_regen, dp_rise_fuel=dp_rise_f, dp_rise_ox=dp_rise_o,
        electric_package_objective_mass=electric_package_objective_mass,
        dry_mass_partial_objective_mass=dry_mass_partial_objective_mass,
        electric_package_exact_mass=electric_package_exact_mass,
        dry_mass_partial_exact_mass=dry_mass_partial_exact_mass,
        chamber_mass=chamber,
        envelope=envelope,
        mass_ledger=ledger,
        constraints=constraints,
        diagnostics=diagnostics, solver_residual_max=outer_residual_max,
        solver_status_ok=solver_status_ok, solver_converged=solver_converged,
        finite=finite,
    )


# --------------------------------------------------------------------------- #
# Scalar accessor for AD / NLP (jit/jacfwd/jacrev-safe)                         #
# --------------------------------------------------------------------------- #
_SCALARS = {
    "Isp": lambda r: r.Isp,
    "objective_mass": lambda r: r.objective_mass,
    "electric_package_objective_mass": (
        lambda r: r.electric_package_objective_mass
    ),
    "dry_mass_partial_objective_mass": (
        lambda r: r.dry_mass_partial_objective_mass
    ),
    # Backward-compatible electric-only output name. New optimizer callers must
    # request one of the two explicit objective identities above.
    "package_mass": lambda r: r.package_mass,
    "P_electric": lambda r: r.feed.P_electric_total,
    "Rt": lambda r: r.Rt,
    "mdot": lambda r: r.mdot,
    "eta_cstar": lambda r: r.eta_cstar,
    "OF": lambda r: r.OF,
    "dp_regen": lambda r: r.dp_regen,
    "coking_margin_min": lambda r: r.constraints["coking_margin_min"],
    "separation_margin": lambda r: r.constraints["separation_margin"],
    "T_wc_max": lambda r: jnp.max(r.cooling.T_wc),
    # Thrust-chamber structural metal from the geometric Pappus/shell-volume
    # integration (SP-125 eq. 8-32 only corroborates it for a tank shell).
    "thrust_chamber_mass": lambda r: r.chamber_mass.total,
    # Pintle post plus, for the movable valve, its centre rod (mdo/pintle.py).
    "pintle_mass": lambda r: r.pintle.mass,
    # Electric feed package + thrust-chamber structure + pintle post/rod.
    # Still NOT a complete engine dry mass: the injector body, faceplate and
    # orifice plate, manifolds, valves, lines, gimbal and mounts are absent.
    "dry_mass_partial": lambda r: r.dry_mass_partial_objective_mass,
    # SP-125 §2.1 item 6.  Lower bounds on the installed envelope: the cooled
    # chamber only, with no flange, injector body or feed hardware.
    "envelope_diameter_partial": lambda r: r.envelope.diameter,
    "envelope_length_partial": lambda r: r.envelope.length,
}


def engine_outputs(x_arr: Array, mission: MissionSpec, *,
                   couple_eta_cstar: bool = False,
                   contour_provider: ContourProviderSelection = None,
                   outputs: tuple[str, ...] = ("Isp", "objective_mass")) -> Array:
    """``f(active_x) -> outputs`` through the explicit mission layout."""
    for k in outputs:
        if k not in _SCALARS:
            raise KeyError(f"output '{k}' not in {tuple(_SCALARS)}")
    layout = mission.design_layout()
    n_values = int(x_arr.shape[0])
    if n_values == layout.active_size:
        design = DesignVector.from_active_array(
            x_arr, layout, fixed_of=mission.OF
        )
    elif n_values == len(DesignVector.names()):
        # Public compatibility boundary for the fixed 13-value state contract.
        design = DesignVector.from_contract_array(x_arr, layout)
    elif n_values == 4:
        # Deprecated walking-skeleton prefix.  Its O/F intent is explicitly
        # fixed; the array length does not select fixed versus variable mode.
        warnings.warn(
            "4-value engine_outputs input is deprecated; pass the explicit "
            "12/13-value active design vector",
            DeprecationWarning,
            stacklevel=2,
        )
        design = DesignVector(
            Pc=x_arr[0],
            eps=x_arr[1],
            dp_f_frac=x_arr[2],
            dp_o_frac=x_arr[3],
            OF=mission.OF,
        )
    else:
        raise ValueError(
            f"engine_outputs received {n_values} values; expected the "
            f"{layout.active_size}-value active layout or 13-value contract"
        )
    r = solve_engine(
        design,
        mission,
        couple_eta_cstar=couple_eta_cstar,
        contour_provider=contour_provider,
    )
    return jnp.stack([_SCALARS[k](r) for k in outputs])


def ablation_delta(x: DesignVector, mission: MissionSpec,
                   key: str = "Isp", *,
                   contour_provider: ContourProviderSelection = None) -> Array:
    """RQ1 probe: (coupled − frozen) for a scalar output, bounding how much of
    the result rests on the η_c* correlation (plan §5)."""
    on = solve_engine(
        x, mission, couple_eta_cstar=True,
        contour_provider=contour_provider,
    )
    off = solve_engine(
        x, mission, couple_eta_cstar=False,
        contour_provider=contour_provider,
    )
    return _SCALARS[key](on) - _SCALARS[key](off)
