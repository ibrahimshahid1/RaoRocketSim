"""
physics.py - Screening physics for validated preliminary nozzle design.

The models in this module are intentionally conservative early-design checks.
They are suitable for design review triage, not hardware qualification.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lrekit.core.coolants import (
    RP1_COKING_WALL_LIMIT_K,
    RP1_HUBER2009_TC_K,
    SIEDER_TATE_GENERIC,
    SP125_EQ4_23_RP1,
    canonical_coolant_name,
    coolant_correlation,
    default_coolant_correlation,
)
from lrekit.core.gas_dynamics import (
    isentropic_pressure_ratio,
    isentropic_temperature_ratio,
    mach_from_area_ratio,
)
from lrekit.components.cooling.correlations import bartz_derate_factor
from lrekit.components.cooling.profile import helix_passage_lengths, normal_offset_contour
from lrekit.components.nozzle.separation import check_separation
from lrekit.components.cooling.thermofluids import (
    REAL_FLUID_BACKENDS,
    TABLE_STATUS,
    boiling_chf_screen,
    coolant_has_property_table,
    leccese_participating_gas_radiation,
    real_fluid_coolant_state,
    solve_annular_manifold_network,
    spectral_band_radiative_heat_flux,
)
from lrekit.thermochemistry.gas_transport import (
    chamber_gas_transport,
    sp125_prandtl_estimate,
    sp125_viscosity_estimate,
)


def boundary_layer_displacement(
    contour: dict,
    Pc: float,
    prop: Any,
    *,
    wall_temperature: float | None = None,
) -> dict:
    """Report a repository nozzle-displacement screening estimate.

    White's 7th-edition Eqs. (7.42), (7.46) instead give
    delta/x ~= 0.16 Re_x**(-1/7) and delta_star ~= delta/8 for an
    incompressible smooth flat plate. The one-fifth-power coefficient,
    temperature factor and nozzle-area application below are separate
    repository choices with no verified basis in those source equations.
    """
    x = np.asarray(contour["x"], dtype=float)
    y = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    gamma = float(prop.gamma)
    throat_idx = int(np.argmin(np.abs(y - Rt)))
    x0 = float(x[throat_idx])
    mu_ref = _gas_viscosity(float(prop.Tc))
    R = float(prop.R_gas)
    wall_temperature = wall_temperature or 900.0

    delta_star = np.zeros_like(x)
    mach = np.zeros_like(x)
    for i in range(throat_idx, len(x)):
        area_ratio = max((float(y[i]) / Rt) ** 2, 1.0 + 1e-8)
        try:
            mach[i] = mach_from_area_ratio(area_ratio, gamma, supersonic=True)
        except Exception:
            mach[i] = 1.0
        T = float(prop.Tc) * isentropic_temperature_ratio(float(mach[i]), gamma)
        p = Pc * isentropic_pressure_ratio(float(mach[i]), gamma)
        rho = p / max(R * T, 1e-30)
        V = float(mach[i]) * math.sqrt(max(gamma * R * T, 0.0))
        s = max(float(x[i] - x0), 1e-6)
        Re_x = max(rho * V * s / max(mu_ref, 1e-12), 1.0)
        compressibility = math.sqrt(max(T / wall_temperature, 0.2))
        delta_star[i] = 0.046 * s / (Re_x ** 0.2) * compressibility

    effective_radius = np.maximum(y - delta_star, 0.05 * Rt)
    effective_epsilon = float((effective_radius[-1] / Rt) ** 2)
    return {
        "x": x,
        "delta_star": delta_star,
        "max_delta_star": float(np.max(delta_star)),
        "exit_delta_star": float(delta_star[-1]),
        "effective_exit_radius": float(effective_radius[-1]),
        "effective_epsilon": effective_epsilon,
        "epsilon_loss_fraction": float(
            max(0.0, (float(contour["epsilon"]) - effective_epsilon)
                / max(float(contour["epsilon"]), 1e-30))
        ),
        "mach": mach,
        "model": "turbulent_flat_plate_displacement_screening",
        "source_support_state": "PARTIALLY_SUPPORTED",
        "correlation_basis": "REPOSITORY_HEURISTIC",
        "reference_formulation": "White 7th ed. Eqs.7.42,7.46: delta_star/x ~= 0.02 Re_x^(-1/7)",
        "implemented_formulation": "delta_star = 0.046*s*Re_s^(-1/5)*sqrt(max(T/T_wall,0.2))",
        "validity_state": "NO_VALIDITY_RANGE_LOCATED_FOR_NOZZLE_EXTENSION",
        "source_comparison_note": "Flat-plate definitions support the concept; the source's one-seventh-power derivation does not establish this coefficient/exponent, temperature correction or nozzle application.",
        "hardware_qualified": False,
    }


def prandtl_number_estimate(gamma: float) -> float:
    """Prandtl number estimate of combustion products, Pr = 4γ/(9γ−5).

    NASA SP-125 eq. (4-15), PDF p. 110 (delegates to
    :func:`lrekit.thermochemistry.gas_transport.sp125_prandtl_estimate`).
    An estimate for gases with no CEA transport data.
    """
    return sp125_prandtl_estimate(gamma)


def combustion_gas_viscosity(T_kelvin: float, Mw_g_per_mol: float) -> float:
    """Dynamic viscosity estimate μ [Pa·s] of combustion gas at ``T``.

    NASA SP-125 eq. (4-16), PDF p. 110: μ = 46.6e-10 · M^0.5 · T^0.6
    [lbm/(in·s), T in °R], converted exactly (1 lbm/(in·s) =
    0.45359237/0.0254 Pa·s; T_R = 1.8 T_K), i.e. 1.18409e-7 · M^0.5 · T_K^0.6.
    (The former hand-converted coefficient 1.1929e-7 was 0.74 % high.)
    Delegates to :func:`lrekit.thermochemistry.gas_transport
    .sp125_viscosity_estimate`; ``M`` in g/mol (= kg/kmol).
    """
    return sp125_viscosity_estimate(T_kelvin, Mw_g_per_mol)


def gas_transport_properties(
    prop: Any,
    *,
    cp: float | None = None,
    Pr: float | None = None,
    mu: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(cp, Pr, mu)`` for the Bartz correlation at chamber
    stagnation conditions.

    Resolved by :func:`lrekit.thermochemistry.gas_transport
    .chamber_gas_transport`: explicit arguments, then the propellant's frozen
    CEA chamber fields, then labelled SP-125 estimates.  Use
    ``chamber_gas_transport`` directly for the provenance (``source``,
    ``is_estimate``); :func:`bartz_heat_flux` reports both.
    """
    t = chamber_gas_transport(prop, cp=cp, Pr=Pr, mu=mu)
    return (t.cp, t.Pr, t.mu)


def bartz_sigma(
    mach,
    gamma: float,
    wall_temperature: float,
    Tc: float,
    *,
    omega: float = 0.6,
):
    """Bartz boundary-layer property-variation correction factor σ.

        σ = 1 / { [½ (T_wg/T_c)(1 + ½(γ−1)M²) + ½]^(0.8−ω/5)
                  · [1 + ½(γ−1)M²]^(ω/5) }

    (Bartz, *Jet Propulsion* 27(1), 1957; general viscosity-exponent ω
    form per Huzel & Huang.  ω ≈ 0.6 recovers the classic 0.68/0.12
    exponents.)  ``T_wg`` is the gas-side wall temperature, ``M`` the
    local Mach number.  Accepts scalars or arrays.
    """
    M = np.asarray(mach, dtype=float)
    f = 1.0 + 0.5 * (gamma - 1.0) * M * M
    tw_ratio = wall_temperature / max(Tc, 1e-9)
    base = 0.5 * tw_ratio * f + 0.5
    return 1.0 / (base ** (0.8 - omega / 5.0) * f ** (omega / 5.0))


def bartz_heat_transfer_coefficient(
    mach,
    area_throat_over_area,
    *,
    Dt: float,
    Pc: float,
    c_star: float,
    cp: float,
    Pr: float,
    mu: float,
    gamma: float,
    Tc: float,
    wall_temperature: float,
    throat_curvature_radius: float,
    omega: float = 0.6,
):
    """Gas-side convective heat-transfer coefficient h_g [W/(m²·K)] from
    the **full Bartz (1957) correlation**::

        h_g = (0.026 / Dt^0.2)
              · (μ^0.2 cp / Pr^0.6)          property group
              · (Pc / c*)^0.8                 chamber mass-flux term
              · (Dt / r_c)^0.1                throat-curvature term
              · (At/A)^0.9                    local area-ratio term
              · σ                             property-variation factor

    In SI the gravitational conversion g_c = 1, so the imperial
    ``(Pc·g/c*)`` reduces to ``(Pc/c*)``.  All inputs SI; the 0.026
    coefficient is the standard Colburn/Bartz constant and the formula
    is dimensionally consistent in any coherent unit system.  ``mach``
    and ``area_throat_over_area`` (= A_t/A_local ≤ 1) may be arrays.

    Refs: Bartz, *Jet Propulsion* 27(1) 1957; Huzel & Huang, NASA
    SP-125 §4.  See :func:`bartz_sigma` for σ and
    :func:`gas_transport_properties` for cp/Pr/μ.
    """
    At_over_A = np.asarray(area_throat_over_area, dtype=float)
    sigma = bartz_sigma(mach, gamma, wall_temperature, Tc, omega=omega)
    coeff = (
        0.026
        / max(Dt, 1e-12) ** 0.2
        * (mu ** 0.2 * cp / Pr ** 0.6)
        * (Pc / max(c_star, 1e-9)) ** 0.8
        * (Dt / max(throat_curvature_radius, 1e-12)) ** 0.1
    )
    return coeff * np.power(np.clip(At_over_A, 1e-9, 1.0), 0.9) * sigma


def bartz_heat_flux(
    contour: dict,
    Pc: float,
    prop: Any,
    *,
    wall_temperature: float = 900.0,
    cp: float | None = None,
    Pr: float | None = None,
    mu: float | None = None,
    throat_curvature_radius: float | None = None,
    omega: float = 0.6,
    derate: Any = None,
) -> dict:
    """Gas-side heat-flux distribution from the full Bartz (1957)
    correlation along a nozzle contour.

    For each station: the local Mach is recovered from the isentropic
    area ratio (subsonic upstream of the throat, supersonic downstream),
    h_g from :func:`bartz_heat_transfer_coefficient`, the adiabatic-wall
    (recovery) temperature with turbulent recovery factor r = Pr^(1/3),

        T_aw = Tc · (1 + r·½(γ−1)M²) / (1 + ½(γ−1)M²),

    and the heat flux q = h_g · (T_aw − T_wg).

    Gas transport properties default to the documented Bartz estimates
    (:func:`gas_transport_properties`); pass ``cp``/``Pr``/``mu`` to use
    CEA/measured values.  ``throat_curvature_radius`` defaults to the
    contour's downstream throat-arc radius ``Rd`` (Bartz's r_c; the
    (Dt/r_c)^0.1 term is weak, so the choice is second-order).

    ``derate`` (opt-in, default none) multiplies h_g by a per-region
    factor; see :func:`lrekit.components.cooling.correlations.resolve_bartz_derate`
    for the accepted forms.  The un-derated coefficient is returned as
    ``h_g_bartz`` and the multiplier as ``h_g_derate_factor``.

    Backward-compatible keys (``q``, ``q_max``, ``x_q_max``,
    ``throat_q``, ``adiabatic_wall_temperature``) are preserved for the
    cooling/structural screens; ``model`` is now ``"bartz_1957"``.
    """
    x = np.asarray(contour["x"], dtype=float)
    y = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    gamma = float(prop.gamma)
    Dt = 2.0 * Rt
    Tc = float(prop.Tc)
    c_star = max(float(prop.c_star), 1.0)
    throat_idx = int(np.argmin(np.abs(y - Rt)))
    rc = float(
        throat_curvature_radius
        if throat_curvature_radius is not None
        else contour.get("Rd", 0.382 * Rt)
    )
    gas_transport = chamber_gas_transport(prop, cp=cp, Pr=Pr, mu=mu)
    cp_v, Pr_v, mu_v = gas_transport.cp, gas_transport.Pr, gas_transport.mu

    # Local Mach from the area ratio (A/At = (y/Rt)^2), branch by side
    # of the throat.  At/A = (Rt/y)^2 is the Bartz area term (<= 1).
    mach = np.ones_like(x)
    for i in range(len(x)):
        area_ratio = max((float(y[i]) / Rt) ** 2, 1.0 + 1e-12)
        supersonic = i >= throat_idx
        try:
            mach[i] = mach_from_area_ratio(area_ratio, gamma,
                                           supersonic=supersonic)
        except Exception:
            mach[i] = 1.0
    At_over_A = np.clip((Rt / np.maximum(y, 1e-12)) ** 2, 1e-9, 1.0)

    h_g = bartz_heat_transfer_coefficient(
        mach, At_over_A, Dt=Dt, Pc=Pc, c_star=c_star, cp=cp_v, Pr=Pr_v,
        mu=mu_v, gamma=gamma, Tc=Tc, wall_temperature=wall_temperature,
        throat_curvature_radius=rc, omega=omega,
    )
    h_g_bartz = h_g
    derate_factor, derate_info = bartz_derate_factor(
        derate, (y / Rt) ** 2, np.arange(len(x)) >= throat_idx)
    if derate_info is not None:
        h_g = h_g_bartz * derate_factor

    # Adiabatic-wall (recovery) temperature, turbulent r = Pr^(1/3).
    r_factor = Pr_v ** (1.0 / 3.0)
    f = 1.0 + 0.5 * (gamma - 1.0) * mach * mach
    Taw = Tc * (1.0 + r_factor * 0.5 * (gamma - 1.0) * mach * mach) / f
    T_static = Tc / f
    q = h_g * np.maximum(Taw - wall_temperature, 0.0)

    peak_idx = int(np.argmax(q))
    return {
        "x": x,
        "q": q,
        "convective_heat_flux": q,
        "radiative_heat_flux": np.zeros_like(q),
        "h_g": h_g,
        "h_g_bartz": h_g_bartz,
        "h_g_derate_factor": derate_factor,
        "gas_side_derate": derate_info,
        "mach": mach,
        "recovery_temperature": Taw,
        "static_temperature": T_static,
        "q_max": float(q[peak_idx]),
        "x_q_max": float(x[peak_idx]),
        "throat_q": float(q[throat_idx]),
        "throat_h_g": float(h_g[throat_idx]),
        "adiabatic_wall_temperature": float(Taw[throat_idx]),
        "recovery_factor": float(r_factor),
        "gas_properties": {"cp": cp_v, "Pr": Pr_v, "mu": mu_v,
                           "throat_curvature_radius": rc},
        "gas_transport_source": gas_transport.source,
        "gas_transport_is_estimate": gas_transport.is_estimate,
        "wall_temperature": (
            np.asarray(wall_temperature, dtype=float)
            if np.ndim(wall_temperature) else float(wall_temperature)
        ),
        "units": {"q": "W/m^2", "h_g": "W/(m^2.K)", "T": "K"},
        "model": "bartz_1957",
        "radiation_model":
            "not_included_requires_spectral_model_or_user_supplied_heat_load",
        "reference": ("Bartz, Jet Propulsion 27(1) 1957; "
                      "Huzel & Huang NASA SP-125 sec. 4"),
    }


# --------------------------------------------------------------------------- #
# Regenerative cooling — Sieder-Tate coolant side + 1-D wall conduction        #
# --------------------------------------------------------------------------- #
# RP-1 constant-mode values: generated -- the packaged rp1_coolant_interim_v1
# table (content sha256 prefix in RP1_CONSTANT_MODE_SOURCE) evaluated at
# T = 300 K, p = 5 MPa with lrekit.optimization.coolant_properties.
RP1_RHO_300K_5MPA = 803.86     # kg/m3
RP1_CP_300K_5MPA = 1991.9      # J/(kg K)
RP1_MU_300K_5MPA = 1.6252e-3   # Pa s
RP1_K_300K_5MPA = 0.11362      # W/(m K)
RP1_CONSTANT_MODE_SOURCE = (
    "generated: rp1_coolant_interim_v1:7a91940d6013 table at (300 K, 5 MPa) "
    "(derived_interim ECS model calibrated to NIST data; constant mode only)"
)
#
# Reference values at ~300 K (liquid), for screening when CEA/measured
# coolant properties are not supplied.  ``andrade_B`` is the Andrade
# liquid-viscosity activation parameter for μ(T) = μ_ref·exp(B·(1/T −
# 1/T_ref)) (the Sieder-Tate (μ_b/μ_w)^0.14 term needs μ at both bulk
# and wall temperature).  Cryogens use a milder dependence.
#
# RP-1/kerosene (IBR-54): the regen solve uses the packaged sampled property
# table (``rp1_coolant_interim_v1``, ρ/c_p/μ/k over T and p; μ_w at the
# coolant-side wall temperature) under backend "auto"/"table".  The entries
# below are used only in explicit constant mode; they are that table's values
# at (300 K, 5 MPa) -- see COOLANT_PROPERTY_SOURCES -- with one constant μ
# (the former μ_ref 1.6e-3 / Andrade B 1200 K were unsourced and are removed).
_RP1_CONSTANT_MODE = {
    "rho": RP1_RHO_300K_5MPA, "mu": RP1_MU_300K_5MPA, "k": RP1_K_300K_5MPA,
    "cp": RP1_CP_300K_5MPA,
    "coolant_wall_temperature_limit": RP1_COKING_WALL_LIMIT_K,
}
COOLANT_PROPERTIES: dict[str, dict[str, float]] = {
    # name:       rho[kg/m3] mu_ref[Pa.s] T_ref[K]  andrade_B[K]  k[W/mK] cp[J/kgK]
    "rp1":      dict(_RP1_CONSTANT_MODE),
    "kerosene": dict(_RP1_CONSTANT_MODE),
    "ethanol":  {"rho": 789.0, "mu_ref": 1.1e-3, "T_ref": 300.0, "andrade_B": 1600.0, "k": 0.17, "cp": 2440.0},
    "methane":  {"rho": 423.0, "mu_ref": 1.1e-4, "T_ref": 110.0, "andrade_B": 400.0,  "k": 0.19, "cp": 3450.0},
    # Gaseous N2 near 300 K / 5 MPa (NIST); a placeholder only: gas density
    # scales with pressure, so the CoolProp backend is used when installed.
    "nitrogen": {"rho": 56.0,  "mu_ref": 1.85e-5, "T_ref": 300.0, "andrade_B": 0.0,  "k": 0.027, "cp": 1100.0},
    "water":    {"rho": 1000.0, "mu_ref": 8.9e-4, "T_ref": 300.0, "andrade_B": 1900.0, "k": 0.61, "cp": 4186.0},
    "lh2":      {"rho": 71.0,  "mu_ref": 1.3e-5, "T_ref": 25.0,  "andrade_B": 60.0,   "k": 0.10, "cp": 9800.0},
    "hydrogen": {"rho": 71.0,  "mu_ref": 1.3e-5, "T_ref": 25.0,  "andrade_B": 60.0,   "k": 0.10, "cp": 9800.0},
}
_DEFAULT_COOLANT = "rp1"
#: Provenance label of each constant-mode entry that has one.
COOLANT_PROPERTY_SOURCES: dict[str, str] = {
    "rp1": RP1_CONSTANT_MODE_SOURCE,
    "kerosene": RP1_CONSTANT_MODE_SOURCE,
}


def default_coolant_inlet_temperature(coolant: str | None) -> float:
    """Return the central preliminary inlet-temperature default [K]."""
    name = canonical_coolant_name(coolant)
    if name == "methane":
        return 120.0
    if name == "hydrogen":
        return 25.0
    return 300.0


def resolve_coolant_inlet_temperature(cooling: Any) -> float:
    """Resolve an explicit inlet temperature or a coolant-specific default."""
    value = getattr(cooling, "coolant_inlet_temperature", None)
    if value is None:
        value = default_coolant_inlet_temperature(
            getattr(cooling, "coolant", None)
        )
    value = float(value)
    if value <= 0.0:
        raise ValueError("coolant_inlet_temperature must be positive")
    return value


def resolve_coolant_properties(cooling: Any) -> dict[str, float]:
    """Coolant ρ, μ(T) parameters, k, cp from a ``CoolingSpec``.

    Looks up :data:`COOLANT_PROPERTIES` by ``cooling.coolant`` name
    (case-insensitive; defaults to RP-1) and overlays any explicit
    ``coolant_density`` / ``coolant_viscosity`` / ``coolant_conductivity``
    / ``coolant_cp`` fields the spec carries.  Supply CEA/measured
    values via those fields for accuracy.
    """
    name = canonical_coolant_name(getattr(cooling, "coolant", None))
    props = dict(COOLANT_PROPERTIES.get(name, COOLANT_PROPERTIES[_DEFAULT_COOLANT]))
    rho = getattr(cooling, "coolant_density", None)
    mu = getattr(cooling, "coolant_viscosity", None)
    k = getattr(cooling, "coolant_conductivity", None)
    cp = getattr(cooling, "coolant_cp", None)
    wall_limit = getattr(cooling, "coolant_wall_temperature_limit", None)
    if rho:
        props["rho"] = float(rho)
    if mu:                       # an explicit μ disables the Andrade T-model
        props["mu_ref"] = float(mu)
        props["andrade_B"] = 0.0
    if k:
        props["k"] = float(k)
    if cp:
        props["cp"] = float(cp)
    if wall_limit is not None:
        if float(wall_limit) > 0.0:
            props["coolant_wall_temperature_limit"] = float(wall_limit)
        else:
            props.pop("coolant_wall_temperature_limit", None)
    return props


def coolant_viscosity(props: dict[str, float], T: float) -> float:
    """Andrade liquid viscosity μ(T) = μ_ref·exp(B·(1/T − 1/T_ref)) [Pa·s];
    a constant ``mu`` (or ``mu_ref`` with no Andrade parameter) otherwise."""
    B = float(props.get("andrade_B", 0.0))
    if B <= 0.0:
        return float(props["mu_ref"] if "mu_ref" in props else props["mu"])
    T_ref = float(props["T_ref"])
    return float(props["mu_ref"]) * math.exp(
        B * (1.0 / max(T, 1.0) - 1.0 / T_ref)
    )


def hydraulic_diameter(width: float, height: float) -> float:
    """Hydraulic diameter of a rectangular channel: D_h = 2wh/(w+h)."""
    w = max(float(width), 1e-12)
    h = max(float(height), 1e-12)
    return 2.0 * w * h / (w + h)


def rectangular_duct_laminar_nusselt(aspect_ratio):
    """Fully-developed laminar ``Nu`` for a rectangular duct.

    The Shah-London all-walls-uniform-heat-flux polynomial is expressed in
    terms of ``alpha = min(width, height) / max(width, height)``::

        Nu = 8.235 (1 - 2.0421 a + 3.0853 a^2 - 2.4765 a^3
                    + 1.0578 a^4 - 0.1861 a^5)

    It approaches 8.235 for parallel plates and approximately 3.61 for a
    square duct.  Entrance effects and unequal wall heating still require a
    higher-fidelity model, but this avoids applying the circular-pipe value
    4.36 to the rectangular regenerative channels.
    """

    alpha = np.asarray(aspect_ratio, dtype=float)
    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0.0) or np.any(alpha > 1.0):
        raise ValueError("aspect_ratio must be finite and in (0, 1]")
    poly = (
        1.0
        - 2.0421 * alpha
        + 3.0853 * alpha**2
        - 2.4765 * alpha**3
        + 1.0578 * alpha**4
        - 0.1861 * alpha**5
    )
    result = 8.235 * poly
    return float(result) if result.ndim == 0 else result


def sieder_tate_coefficient(
    mass_flux, D_h: float, props: dict[str, float],
    *, mu_bulk, mu_wall, rectangular_aspect_ratio: float | None = None,
    correlation: str = SIEDER_TATE_GENERIC.correlation_id,
):
    """Coolant-side film coefficient h_c [W/(m²·K)] from Sieder-Tate-form
    turbulent forced convection, with a geometry-aware laminar branch::

        Nu = h_c D_h / k = C1 · Re^0.8 · Pr^n · (μ_b/μ_w)^0.14

    ``correlation`` selects (C1, n) from
    :data:`lrekit.core.coolants.COOLANT_CORRELATIONS`:

    * ``"sieder_tate_generic"`` (default here): C1 = 0.027, n = 1/3
      (Sieder & Tate, *Ind. Eng. Chem.* 28, 1936);
    * ``"sp125_eq4_23_rp1"``: C1 = 0.0214, n = 0.4 -- NASA SP-125 eq. 4-23
      (PDF p.115) with the RP-1 constant of sample calculation 4-4 (PDF
      p.119, "experimental data for RP-1 (C1 = 0.0214)").

    Re = G·D_h/μ_b (G = coolant mass flux in the channel), Pr =
    μ_b·cp/k.  The (μ_b/μ_w)^0.14 term is the Sieder-Tate property
    correction for the bulk↔wall viscosity difference across the heated
    film (μ_w at the coolant-side wall temperature, SP-125 PDF p.115).
    Accepts arrays.
    """
    corr = coolant_correlation(correlation)
    G = np.asarray(mass_flux, dtype=float)
    k = np.asarray(props["k"], dtype=float)
    cp = np.asarray(props["cp"], dtype=float)
    mu_b = np.asarray(mu_bulk, dtype=float)
    mu_w = np.asarray(mu_wall, dtype=float)
    Re = G * D_h / np.maximum(mu_b, 1e-12)
    Pr = mu_b * cp / np.maximum(k, 1e-12)
    Nu_turbulent = (
        corr.C1 * np.power(np.maximum(Re, 1.0), corr.re_exponent)
        * np.power(np.maximum(Pr, 1e-6), corr.pr_exponent)
        * np.power(mu_b / np.maximum(mu_w, 1e-12), corr.wall_exponent)
    )
    if rectangular_aspect_ratio is None:
        # Backward-compatible circular-duct API.  Actual rectangular regen
        # calls pass their aspect ratio explicitly below.
        Nu_laminar = 4.36
    else:
        Nu_laminar = rectangular_duct_laminar_nusselt(
            rectangular_aspect_ratio
        )
    Nu = np.where(Re < 2300.0, Nu_laminar, Nu_turbulent)
    return Nu * k / np.maximum(D_h, 1e-12)


# Gas-coolant wall-temperature exponents (Dittus-Boelter form with a
# (T_w/T_b)^-n property correction).  Meyer, NASA TM-106985 (1995), p.5,
# regressed n = 0.3 on heated gaseous-nitrogen tube data (Re_b 4e5-1.5e6,
# T_w/T_b 1-2, P 2.1-8.3 MPa).  Taylor's form, as quoted in Meyer Table 1 /
# Fig. 5, is n = 0.57 - 1.59/(x/D) with x measured from the heated-channel
# entrance; Meyer prints Pr^0.8 in Table 1 and Pr^0.4 in Fig. 5, and the
# Pr^0.4 form is used here.
GAS_COOLANT_MODELS = {
    "sieder_tate": (
        "Sieder-Tate form, SP-125 eq. 4-23, with the coolant's sourced "
        "constant (RP-1: C1 0.0214, Pr^0.4, SP-125 PDF p.119); generic "
        "0.027 Re^0.8 Pr^(1/3) (mu_b/mu_w)^0.14 otherwise (liquid default)"),
    "sieder_tate_generic": (
        "Sieder-Tate 0.027 Re^0.8 Pr^(1/3) (mu_b/mu_w)^0.14 for every coolant "
        "(explicit A/B option)"),
    "sp125_eq4_23_rp1": (
        "SP-125 eq. 4-23 RP-1 constant 0.0214 Re^0.8 Pr^0.4 (mu_b/mu_w)^0.14 "
        "(RP-1 only)"),
    "dittus_boelter": "0.023 Re^0.8 Pr^0.4, no wall-temperature correction",
    "gas_meyer1995": "0.023 Re^0.8 Pr^0.4 (T_w/T_b)^-0.3 (Meyer NASA TM-106985, GN2)",
    "gas_taylor": "0.023 Re^0.8 Pr^0.4 (T_w/T_b)^-(0.57 - 1.59/(x/D)) (Taylor, via Meyer)",
}
#: Liquid (Sieder-Tate-form) model keys; every other key is a gas correlation.
LIQUID_COOLANT_MODELS = ("sieder_tate", "sieder_tate_generic", "sp125_eq4_23_rp1")
MEYER1995_WALL_EXPONENT = 0.3
TAYLOR_MIN_X_OVER_D = 2.0


def resolve_coolant_heat_transfer_model(name: str | None) -> str:
    """Validate a ``coolant_heat_transfer_model`` name (default Sieder-Tate)."""
    key = str(name or "sieder_tate").strip().lower()
    if key not in GAS_COOLANT_MODELS:
        raise ValueError(
            f"unknown coolant_heat_transfer_model {name!r}; known: "
            f"{sorted(GAS_COOLANT_MODELS)}")
    return key


def resolve_liquid_coolant_correlation(model: str | None,
                                       coolant: str | None, *,
                                       table_backed: bool = True) -> str | None:
    """Registered correlation id behind a liquid ``coolant_heat_transfer_model``.

    ``"sieder_tate"`` (the default) is SP-125's Sieder-Tate equation 4-23
    with the coolant's own sourced constant where one exists and the coolant
    properties come from its sampled table
    (:func:`lrekit.core.coolants.default_coolant_correlation`; table-backed
    RP-1 -> ``"sp125_eq4_23_rp1"``), and the generic 0.027/Pr^(1/3) form
    otherwise -- the constant-property screen keeps its historical form, the
    same rule as the MDO (``lrekit.optimization.cooling``).
    ``"sieder_tate_generic"`` forces the generic form (A/B option).
    ``"sp125_eq4_23_rp1"`` is refused for a coolant other than RP-1 (its
    constant is RP-1 experimental data).  Returns ``None`` for the gas
    correlations.
    """
    key = resolve_coolant_heat_transfer_model(model)
    if key not in LIQUID_COOLANT_MODELS:
        return None
    if key == "sieder_tate":
        if not table_backed:
            return SIEDER_TATE_GENERIC.correlation_id
        return default_coolant_correlation(coolant)
    if key == SP125_EQ4_23_RP1.correlation_id and canonical_coolant_name(coolant) != "rp1":
        raise ValueError(
            "coolant_heat_transfer_model 'sp125_eq4_23_rp1' is the SP-125 RP-1 "
            f"constant; it does not apply to coolant {coolant!r}")
    return key


def gas_coolant_coefficient(
    mass_flux, D_h, props: dict, *, mu_bulk, T_bulk, T_wall,
    model: str = "gas_meyer1995", x_over_D=None,
    rectangular_aspect_ratio=None,
):
    """Coolant-side film coefficient h_c [W/(m^2 K)] for a gaseous or
    supercritical coolant::

        Nu = 0.023 Re_b^0.8 Pr_b^0.4 (T_w/T_b)^(-n)

    with bulk properties.  ``model`` sets n: ``"gas_meyer1995"`` n = 0.3,
    ``"gas_taylor"`` n = 0.57 - 1.59/(x/D) (``x_over_D`` required; it is held
    at >= 2 so the entrance term cannot run away), ``"dittus_boelter"`` n = 0.
    ``T_wall`` is the coolant-side wall temperature.  Below Re 2300 the same
    laminar branch as :func:`sieder_tate_coefficient` is used.

    For gases mu rises with T, so Sieder-Tate's (mu_b/mu_w)^0.14 hardly
    corrects for a hot wall; against Meyer's GN2 tube data it over-predicts
    Nu by 25-38 % (IBR-32 T2 coolant comparison), while the n = 0.3 form is
    the author's own regression of the same data, so agreement there is
    calibration, not independent validation.
    """
    model = resolve_coolant_heat_transfer_model(model)
    if model in LIQUID_COOLANT_MODELS:
        raise ValueError("use sieder_tate_coefficient for the Sieder-Tate model")
    G = np.asarray(mass_flux, dtype=float)
    D = np.asarray(D_h, dtype=float)
    k = np.asarray(props["k"], dtype=float)
    cp = np.asarray(props["cp"], dtype=float)
    mu_b = np.asarray(mu_bulk, dtype=float)
    Tb = np.maximum(np.asarray(T_bulk, dtype=float), 1e-9)
    Tw = np.maximum(np.asarray(T_wall, dtype=float), 1e-9)
    Re = G * D / np.maximum(mu_b, 1e-12)
    Pr = mu_b * cp / np.maximum(k, 1e-12)
    if model == "gas_meyer1995":
        n = MEYER1995_WALL_EXPONENT
    elif model == "gas_taylor":
        if x_over_D is None:
            raise ValueError("gas_taylor needs x_over_D (distance from the channel entrance / D_h)")
        xd = np.maximum(np.asarray(x_over_D, dtype=float), TAYLOR_MIN_X_OVER_D)
        n = 0.57 - 1.59 / xd
    else:
        n = 0.0
    Nu_turbulent = (
        0.023 * np.power(np.maximum(Re, 1.0), 0.8)
        * np.power(np.maximum(Pr, 1e-6), 0.4)
        * np.power(Tw / Tb, -n)
    )
    if rectangular_aspect_ratio is None:
        Nu_laminar = 4.36
    else:
        Nu_laminar = rectangular_duct_laminar_nusselt(rectangular_aspect_ratio)
    Nu = np.where(Re < 2300.0, Nu_laminar, Nu_turbulent)
    return Nu * k / np.maximum(D, 1e-12)


def fin_efficiency(h_c, k_wall: float, land_width, channel_height) -> Any:
    """Fin (channel-land) efficiency η_f = tanh(mH)/(mH), m =
    √(2 h_c / (k_wall · t_land)).

    The lands (ribs) between coolant channels conduct heat from the
    inner wall down their height ``H`` into the coolant on both sides —
    a fin with coolant on two faces of thickness ``t_land``.  η_f → 1
    for short, thick, high-conductivity fins; < 1 as they get tall/thin
    (the tip runs hotter than the base).  Standard regen channel
    practice (Huzel & Huang NASA SP-125 §4).
    """
    import numpy as _np
    t_land = _np.maximum(_np.asarray(land_width, dtype=float), 1e-9)
    H = _np.asarray(channel_height, dtype=float)
    m = _np.sqrt(2.0 * _np.asarray(h_c, dtype=float) / (max(k_wall, 1e-9) * t_land))
    mH = _np.maximum(m * H, 1e-12)
    return _np.tanh(mH) / mH


def curvature_correction_factor(Re, D_h: float, R_c_signed) -> Any:
    """Niino-Kumakawa/Taylor coolant-side curvature multiplier ``C``::

        C = (max(Re · κ², 1))^(±0.05),   κ = D_h / (2 |R_c|)

    ``+`` exponent where the channel wall is **concave** toward the gas
    (the throat region — secondary/Dean vortices enhance the
    coolant-side transfer on the heated wall), ``−`` where **convex**.
    The sign is taken from ``R_c_signed`` (signed meridional radius of
    curvature: positive = concave on the gas side).

    Sources (rendered pages read, IBR-54 round 4):

    * Torres, Stefanini & Suslov, *Progress in Propulsion Physics* 1 (2009)
      171-184 (EUCASS), PDF p.2-3 (printed 172-173): the Niino-Kumakawa
      adaptation of Taylor, ``Nu_curved/Nu_straight = [Re·κ²]^(±0.05)`` with
      ``κ = D_h/(2R_c)``; "+" concave (enhancement), "−" convex.  This is the
      form coded here.
    * Pizzarelli et al., *Numer. Heat Transfer A* (2011), eq. 45, PDF p.21
      (printed 20): ``C_I = [Re (R_h/R_c)²]^(±0.05)`` with the hydraulic
      RADIUS ``R_h = D_h/4`` -- a quarter of Torres' length ratio, i.e. an
      argument 4x smaller (C differs by 4^0.05 = 1.072 at equal Re, R_c).
      The two cited restatements disagree; the code keeps the Torres
      definition (recorded, not resolved).

    Neither source states a validity range for ``Re·κ²`` on the pages read
    (verified_on_page = True for the formulas, no range found).  Both
    describe the relation as fitted to / tested with supercritical HYDROGEN
    (Pizzarelli PDF p.20: Niino's correlation "is fitted to supercritical
    hydrogen flow in rough curved channels"; Torres p.173: the experimental
    domain "is far away from the real rocket-engine conditions"), and NASA
    SP-8087 cautions against applying liquid-coolant enhancement without
    experimental calibration -- so this stays opt-in screening physics,
    disabled by default in ``regenerative_cooling_analysis``.

    Floor ``max(Re·κ², 1)`` (IBR-54 round 4, numerical-method/validity
    choice, no physical coefficient): it is continuous at ``Re·κ² = 1``
    (C = 1 there for either sign) and gives the straight-pipe limit
    ``C -> 1`` as ``|R_c| -> inf``.  The previous floor (1e-12) made a
    nominally straight wall (``|R_c| ~ 1e9 m`` with a round-off sign) return
    1e-12^(±0.05) = 3.981 or 0.251, alternating station to station
    (builds/ibr54/coolant/r3/curv_ab.json).
    """
    import numpy as _np
    Re = _np.maximum(_np.asarray(Re, dtype=float), 1.0)
    Rc = _np.asarray(R_c_signed, dtype=float)
    sign = _np.sign(Rc)
    sign = _np.where(sign == 0.0, 1.0, sign)
    kappa = D_h / (2.0 * _np.maximum(_np.abs(Rc), 1e-9))
    arg = _np.maximum(Re * kappa ** 2, 1.0)
    return arg ** (0.05 * sign)


def darcy_friction_factor(Re, relative_roughness=0.0) -> Any:
    """Blasius turbulent Darcy friction factor f = 0.316 Re^(−0.25)
    for a smooth channel, Swamee-Jain for a rough turbulent channel, and
    ``64/Re`` below Re = 2300.

    Swamee-Jain is the explicit rough-passage relation used in Atefi &
    Naraghi's regenerative-channel optimization (AIAA 2019-3938). The
    transition interval is still a screening discontinuity.
    """
    import numpy as _np
    Re = _np.maximum(_np.asarray(Re, dtype=float), 1.0)
    eps_rel = _np.maximum(_np.asarray(relative_roughness, dtype=float), 0.0)
    smooth = 0.316 * Re ** (-0.25)
    rough = 0.25 / _np.maximum(
        _np.log10(eps_rel / 3.7 + 5.74 / Re ** 0.9) ** 2,
        1e-12,
    )
    turb = _np.where(eps_rel > 0.0, rough, smooth)
    return _np.where(Re < 2300.0, 64.0 / Re, turb)


def coolant_pressure_profile(
    pressure_loss_per_station,
    flow_order,
    *,
    outlet_pressure: float,
) -> np.ndarray:
    """Recover the absolute coolant pressure at each wall station.

    ``pressure_loss_per_station`` contains the Darcy-Weisbach loss assigned
    to each station and ``flow_order`` lists station indices from coolant
    inlet to coolant outlet.  Pressure decreases along that order.  The
    supplied ``outlet_pressure`` is the jacket pressure immediately before
    the coolant enters the injector/manifold downstream of the cooling
    passages.

    Station values are cell-centred: half of the local loss lies upstream
    and half downstream.  This gives the pressure required by the SP-125
    liner load ``p_coolant(x) - p_gas(x)`` without inventing a fixed
    fraction of chamber pressure.
    """
    losses = np.maximum(np.asarray(pressure_loss_per_station, dtype=float), 0.0)
    order = np.asarray(flow_order, dtype=int)
    if losses.ndim != 1 or order.ndim != 1 or len(losses) != len(order):
        raise ValueError("loss and flow-order arrays must be one-dimensional and equal length")
    loss_flow = losses[order]
    remaining = np.cumsum(loss_flow[::-1])[::-1]
    pressure_flow = float(outlet_pressure) + remaining - 0.5 * loss_flow
    pressure = np.empty_like(pressure_flow)
    pressure[order] = pressure_flow
    return pressure


def _wall_radius_of_curvature_signed(x, y):
    """Signed meridional radius of curvature R_c of the wall polyline.

    Positive where the wall is concave toward the gas (the throat
    region), negative where convex, large where nearly straight.  Uses
    the PARAMETRIC curvature κ = (x'y'' − y'x'')/(x'²+y'²)^1.5 with
    derivatives w.r.t. the node index, so it is robust to duplicate or
    non-monotone x (the convergent/throat segment has repeated x)."""
    import numpy as _np
    x = _np.asarray(x, dtype=float)
    y = _np.asarray(y, dtype=float)
    xp = _np.gradient(x)
    yp = _np.gradient(y)
    xpp = _np.gradient(xp)
    ypp = _np.gradient(yp)
    denom = _np.maximum((xp * xp + yp * yp) ** 1.5, 1e-30)
    kappa = (xp * ypp - yp * xpp) / denom
    radius = _np.sign(kappa + 1e-30) * 1e9
    _np.divide(1.0, kappa, out=radius, where=_np.abs(kappa) > 1e-9)
    return radius


#: Coolant-wall reference temperatures (``coolant_wall_reference``).
COOLANT_WALL_REFERENCES = ("pseudo_critical", "critical_literature")


def sp125_eq4_25_vapor_film_hc(mass_flux, D_h, *, cp, mu, k, T_bulk, T_wall):
    """NASA SP-125 eq. 4-25 (PDF p.115) vapor-film coolant coefficient::

        h_c = 0.029 cp mu^0.2 / Pr^(2/3) * (G^0.8 / d^0.2) * (T_co/T_wc)^0.55

    (Stanton form, consistent in SI; temperatures absolute).  SP-125: "When
    the heat is transferred through a vapor-film boundary layer (coolant at
    supercritical pressure and temperature ...)".  Report-only here.
    """
    G = np.asarray(mass_flux, dtype=float)
    cp = np.asarray(cp, dtype=float)
    mu = np.asarray(mu, dtype=float)
    Pr = mu * cp / np.asarray(k, dtype=float)
    return (0.029 * cp * mu ** 0.2 / Pr ** (2.0 / 3.0)
            * G ** 0.8 / np.asarray(D_h, dtype=float) ** 0.2
            * (np.asarray(T_bulk, dtype=float) / np.asarray(T_wall, dtype=float)) ** 0.55)


def coolant_wall_validity_report(coolant: str | None, *, T_coolant, T_wall,
                                 pressure, mass_flux, D_h, h_c_used,
                                 reference: str = "pseudo_critical",
                                 table_backed: bool = True) -> dict[str, Any]:
    """Report the Sieder-Tate validity of a solved jacket (no regime switch).

    SP-125 (PDF p.115) restricts eq. 4-23 to the nonboiling region with the
    wall below the coolant critical temperature.  For a table-backed coolant
    the reference is the table's pseudo-critical temperature at the local
    property pressure (``reference="pseudo_critical"``) or the literature Tc;
    stations above it get the SP-125 eq. 4-25 / eq. 4-23 h_c ratio at the same
    state (report-only).  Constant-property coolants report ``evaluated``
    False.
    """
    ref = str(reference or "pseudo_critical").strip().lower()
    if ref not in COOLANT_WALL_REFERENCES:
        raise ValueError(
            f"coolant_wall_reference must be one of {COOLANT_WALL_REFERENCES}, got {reference!r}")
    if not table_backed or coolant is None:
        return {"evaluated": False, "reason": "constant_property_coolant",
                "reference": ref}
    from lrekit.optimization.coolant_properties import evaluate_coolant_state

    T_c = np.asarray(T_coolant, dtype=float)
    T_w = np.asarray(T_wall, dtype=float)
    p = np.broadcast_to(np.asarray(pressure, dtype=float), T_c.shape)
    bulk = evaluate_coolant_state(coolant, T_c, p)
    Tc_lit = bulk["Tc_literature"]
    if ref == "pseudo_critical":
        T_ref = np.asarray(bulk["T_pc"], dtype=float)
    else:
        if Tc_lit is None:
            raise ValueError("coolant table records no literature Tc")
        T_ref = np.full(T_c.shape, float(Tc_lit))
    margin = T_ref - T_w
    above = np.flatnonzero(margin < 0.0)
    ratio = None
    if above.size:
        h_425 = sp125_eq4_25_vapor_film_hc(
            np.broadcast_to(np.asarray(mass_flux, dtype=float), T_c.shape)[above],
            np.broadcast_to(np.asarray(D_h, dtype=float), T_c.shape)[above],
            cp=bulk["cp"][above], mu=bulk["mu"][above], k=bulk["k"][above],
            T_bulk=T_c[above], T_wall=T_w[above])
        ratio = h_425 / np.asarray(h_c_used, dtype=float)[above]
    return {
        "evaluated": True,
        "reference": ref,
        "reference_temperature": T_ref,
        "reference_in_table": np.asarray(bulk["T_pc_in_box"], dtype=bool),
        "critical_temperature_literature": Tc_lit,
        "margin_min_K": float(np.min(margin)),
        "Tc_literature_margin_K": (float(Tc_lit - np.max(T_w)) if Tc_lit is not None else None),
        "stations_above_reference": above,
        "sp125_eq4_25_over_eq4_23_hc_ratio": ratio,
        "basis": "NASA SP-125 PDF p.115 (eq. 4-23 validity; eq. 4-25 vapor film)",
    }


#: Upstream tolerance of a film-effectiveness profile [m]: the contour may
#: start at most this far upstream of the profile's first point (the first
#: eta is held there).  Numerical-method choice: 1 mm absorbs contour/station
#: round-off between the MDO grid and the host contour, far below any
#: chamber length.
FILM_PROFILE_UPSTREAM_TOLERANCE_M = 1.0e-3


def parse_film_effectiveness_profile(profile: Any) -> dict[str, Any]:
    """Validate a ``CoolingSpec.film_effectiveness_profile`` mapping.

    Required keys: ``x_from_throat_m`` (strictly increasing sequence, >= 2
    points, metres from the throat, negative upstream -- the chamber
    convention shared with the MDO grid), ``eta`` (same length, each in
    [0, 1]), ``film_inlet_temperature_K`` (> 0) and ``source`` (non-empty
    str).  Raises ``ValueError`` on any schema violation.
    """
    from collections.abc import Mapping as _Mapping

    if not isinstance(profile, _Mapping):
        raise ValueError(
            "film_effectiveness_profile must be a mapping with keys "
            "'x_from_throat_m', 'eta', 'film_inlet_temperature_K', 'source'")
    missing = [k for k in ("x_from_throat_m", "eta", "film_inlet_temperature_K",
                           "source") if k not in profile]
    if missing:
        raise ValueError(f"film_effectiveness_profile is missing {missing}")
    try:
        xs = np.asarray(tuple(profile["x_from_throat_m"]), dtype=float)
        eta = np.asarray(tuple(profile["eta"]), dtype=float)
        T_in = float(profile["film_inlet_temperature_K"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"film_effectiveness_profile has non-numeric data: {exc}") from None
    source = profile["source"]
    if xs.ndim != 1 or xs.size < 2:
        raise ValueError("film_effectiveness_profile.x_from_throat_m needs >= 2 points")
    if eta.shape != xs.shape:
        raise ValueError(
            "film_effectiveness_profile.eta must have the same length as "
            f"x_from_throat_m ({eta.size} != {xs.size})")
    if not (np.all(np.isfinite(xs)) and np.all(np.diff(xs) > 0.0)):
        raise ValueError(
            "film_effectiveness_profile.x_from_throat_m must be finite and "
            "strictly increasing")
    if not (np.all(np.isfinite(eta)) and np.all(eta >= 0.0) and np.all(eta <= 1.0)):
        raise ValueError("film_effectiveness_profile.eta values must lie in [0, 1]")
    if not (math.isfinite(T_in) and T_in > 0.0):
        raise ValueError(
            "film_effectiveness_profile.film_inlet_temperature_K must be > 0")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("film_effectiveness_profile.source must be a non-empty string")
    return {"x_from_throat_m": xs, "eta": eta,
            "film_inlet_temperature_K": T_in, "source": source.strip()}


def film_effectiveness_on_contour(profile: dict[str, Any],
                                  x_from_throat: np.ndarray) -> np.ndarray:
    """Linear interpolation of a parsed profile onto contour stations.

    Upstream of the first profile point (within the 1 mm tolerance) the first
    eta is held; downstream of the last point eta = 0 (the film is consumed).
    Raises ``ValueError`` if the contour starts more than
    :data:`FILM_PROFILE_UPSTREAM_TOLERANCE_M` upstream of the first point.
    """
    xs = profile["x_from_throat_m"]
    eta = profile["eta"]
    xq = np.asarray(x_from_throat, dtype=float)
    if float(xq.min()) < float(xs[0]) - FILM_PROFILE_UPSTREAM_TOLERANCE_M:
        raise ValueError(
            "the contour starts {:.4g} mm upstream of the film-effectiveness "
            "profile's first point (tolerance {:.3g} mm)".format(
                (float(xs[0]) - float(xq.min())) * 1e3,
                FILM_PROFILE_UPSTREAM_TOLERANCE_M * 1e3))
    out = np.interp(xq, xs, eta)
    return np.where(xq > float(xs[-1]), 0.0, out)


def regenerative_cooling_analysis(
    heat_flux: dict,
    contour: dict,
    cooling: Any,
    material: Any,
    wall_thickness: float | None,
    prop: Any,
    Pc: float,
    *,
    flow_from: str = "exit",
    n_iter: int = 30,
    omega: float = 0.6,
    fin_correction: bool = True,
    curvature_correction: bool = False,
    pressure_drop: bool = True,
    helix_turns: float = 0.0,
    wall_profile: Any = None,
    coolant_outlet_pressure: float | None = None,
    injector_pressure_drop: float = 0.0,
) -> dict:
    """Coupled 1-D regenerative-cooling solve along the contour.

    The steady heat flux passes in series through the gas film, the
    wall, and the coolant film (Huzel & Huang NASA SP-125 §4):

        q = (T_aw − T_c) / (1/h_g + t_w/k_w + 1/h_c)
        T_wg = T_aw − q/h_g          (gas-side wall temperature)
        T_wc = T_c  + q/h_c          (coolant-side wall temperature)

    h_g is the **full Bartz** gas-side coefficient (re-evaluated at the
    local T_wg each pass, so the σ property factor is self-consistent);
    h_c is **Sieder-Tate** in the channels; the coolant bulk temperature
    T_c is marched along the flow path from the inlet
    (``flow_from='exit'`` = counter-current to the gas, the common
    single-pass layout; ``'throat'`` co-current).  Iterated to a fixed
    point.

    ``curvature_correction`` (default ``False``, IBR-54 round 4) applies the
    opt-in Niino-Kumakawa/Taylor multiplier
    (:func:`curvature_correction_factor`).  The default matches this
    function's own status label ("disabled_by_default_for_liquid_sizing"),
    the runner and ``cooling.design``; callers that did not pass the keyword
    (``RegenWallProfile.cooling``, the 2-D/3-D wrappers) previously
    inherited ``True``.

    Returns per-station arrays (``q``, ``T_wg``, ``T_wc``,
    ``T_coolant``, ``h_c``) plus the screen-compatible summary keys.
    """
    x = np.asarray(contour["x"], dtype=float)
    y = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    throat_idx = int(np.argmin(np.abs(y - Rt)))

    n_st = len(x)
    mdot = float(getattr(cooling, "coolant_mass_flow", 0.0) or 0.0)
    inlet_T = resolve_coolant_inlet_temperature(cooling)
    k_wall = max(float(getattr(material, "conductivity", 15.0) or 15.0), 1e-9)
    cprops = resolve_coolant_properties(cooling)
    coolant_name = canonical_coolant_name(getattr(cooling, "coolant", None))
    ht_model = resolve_coolant_heat_transfer_model(
        getattr(cooling, "coolant_heat_transfer_model", None))
    gas_derate = getattr(cooling, "bartz_derate", None)
    property_backend = str(
        getattr(cooling, "coolant_property_backend", "auto") or "auto"
    ).lower()
    if property_backend not in REAL_FLUID_BACKENDS:
        raise ValueError(f"Unknown coolant_property_backend {property_backend!r}")
    # A coolant with a packaged sampled property table (RP-1) uses it under
    # "auto" and "table"; explicit constant overrides on the spec mean the
    # caller wants constants -- with "table" that is a contradiction.
    explicit_overrides = [
        name for name in ("coolant_density", "coolant_viscosity",
                          "coolant_conductivity", "coolant_cp")
        if getattr(cooling, name, None)
    ]
    # Only consult the catalog for a table request. A damaged catalog must
    # propagate to auto/table callers without blocking explicit constants.
    table_coolant = (
        property_backend == "table"
        or (property_backend == "auto" and not explicit_overrides)
    ) and coolant_has_property_table(coolant_name)
    if property_backend == "table":
        if not table_coolant:
            raise ValueError(
                f"coolant_property_backend='table' but {coolant_name!r} has no "
                "packaged coolant property table")
        if explicit_overrides:
            raise ValueError(
                "coolant_property_backend='table' conflicts with explicit "
                f"constant overrides {explicit_overrides}; use 'constant'")
    table_requested = table_coolant
    # Liquid (Sieder-Tate-form) correlation id, or None for a gas model
    # (IBR-54: table-backed RP-1 defaults to SP-125 eq. 4-23, C1 = 0.0214,
    # Pr^0.4; the constant-property screen keeps the generic form).
    liquid_corr = resolve_liquid_coolant_correlation(
        ht_model, coolant_name, table_backed=table_requested)
    # Optional fuel-film effectiveness profile (IBR-54 round 3; contract item
    # 2): T_aw_eff = T_aw - eta (T_aw - T_film_in) on every pass.
    film_profile_raw = getattr(cooling, "film_effectiveness_profile", None)
    film_profile = None
    if film_profile_raw is not None:
        film_profile = parse_film_effectiveness_profile(film_profile_raw)
        if not float(getattr(cooling, "fuel_film_mass_flow", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "film_effectiveness_profile requires fuel_film_mass_flow > 0 "
                "(a film effectiveness without a film flow)")
    real_fluid_requested = (
        property_backend == "coolprop"
        or table_requested
        or (
            property_backend == "auto"
            and coolant_name in {"methane", "hydrogen", "nitrogen"}
        )
    )
    real_fluid_status = "constant_property_screen"
    real_fluid_backend = "constant_property_screen"
    coolant_table_file_sha256 = None
    # Establish the absolute outlet boundary before the coupled property
    # iteration so a real-fluid backend has a pressure state to evaluate.
    explicit_outlet = coolant_outlet_pressure
    if explicit_outlet is None:
        explicit_outlet = getattr(cooling, "coolant_outlet_pressure", None)
    if explicit_outlet is None:
        spec_injector_drop = getattr(cooling, "injector_pressure_drop", None)
        used_injector_drop = (
            float(spec_injector_drop)
            if spec_injector_drop is not None
            else float(injector_pressure_drop)
        )
        outlet_pressure = float(Pc) + max(used_injector_drop, 0.0)
        pressure_boundary_source = "minimum_injector_entry_pressure_Pc_plus_injector_drop"
    else:
        outlet_pressure = float(explicit_outlet)
        pressure_boundary_source = "user_supplied_coolant_outlet_pressure"
    channel_roughness = max(
        float(getattr(cooling, "channel_roughness", 0.0) or 0.0), 0.0
    )

    # Channel geometry as per-station arrays.  A RegenWallProfile can vary
    # t_hot/w/h along the contour (SP-125 passage-area tapering); scalars
    # broadcast to a constant array, so the uniform case is unchanged.
    land_override = None
    if wall_profile is not None:
        w_arr = np.asarray(wall_profile.channel_width, dtype=float)
        h_arr = np.asarray(wall_profile.channel_height, dtype=float)
        t_arr = np.maximum(np.asarray(wall_profile.t_hot, dtype=float), 1e-9)
        N = int(wall_profile.channel_count)
        helix_turns = float(wall_profile.helix_turns)
        land_override = np.asarray(wall_profile.land_width, dtype=float)
    else:
        N = int(getattr(cooling, "channel_count", 0) or 0)
        w_arr = np.full(n_st, float(getattr(cooling, "channel_width", 0.0) or 0.0))
        h_arr = np.full(n_st, float(getattr(cooling, "channel_height", 0.0) or 0.0))
        t_arr = np.full(n_st, max(float(wall_thickness or 0.0), 1e-9))
    w = float(np.mean(w_arr)); h = float(np.mean(h_arr))   # representative (msgs)
    t_wall = float(np.mean(t_arr))

    warnings: list[str] = []
    if N <= 0 or np.any(w_arr <= 0.0) or np.any(h_arr <= 0.0):
        warnings.append("Regenerative cooling requires positive channel geometry.")
    if mdot <= 0.0:
        warnings.append("Regenerative cooling requires positive coolant mass flow.")

    A_ch = np.maximum(w_arr * h_arr, 1e-12)             # per-channel area [m²]
    D_h = 2.0 * w_arr * h_arr / np.maximum(w_arr + h_arr, 1e-12)
    mdot_per_channel = mdot / max(N, 1)
    G = mdot_per_channel / A_ch                 # channel mass flux [kg/m²s]
    rho_profile = np.full(n_st, float(cprops["rho"]))
    cp_profile = np.full(n_st, float(cprops["cp"]))
    k_cool_profile = np.full(n_st, float(cprops["k"]))
    V_cool = G / np.maximum(rho_profile, 1e-9)   # channel velocity [m/s]

    # Per-station coolant path length: meridional (ds_arc) and, when the
    # channels are wound helically, the longer path (ds_path).  Their ratio
    # also converts the circumference pitch into the pitch normal to the
    # helical flow direction, consistent with channel_width = hydraulic
    # cross-section width.
    ds_path, ds_arc = helix_passage_lengths(
        x, y, helix_turns=helix_turns, t_wall=t_arr, channel_height=h_arr)
    helix_stretch = ds_path / np.maximum(ds_arc, 1e-15)
    _, r_channel_mid = normal_offset_contour(
        x, y, t_arr + 0.5 * h_arr
    )

    # Level-1 channel-cross-section geometry (per station): the land (rib)
    # width and fin enhancement use the pitch transverse to coolant flow.
    pitch = (
        2.0 * math.pi * np.maximum(r_channel_mid, 1e-9)
        / max(N, 1)
        / helix_stretch
    )
    land_width_raw = land_override if land_override is not None else (pitch - w_arr)
    land_width = np.maximum(land_width_raw, 1e-5 * Rt)
    aspect_ratio = h_arr / np.maximum(w_arr, 1e-12)
    if np.any(aspect_ratio > 12.0):
        warnings.append(
            "Channel height/width exceeds 12 at some stations; high-aspect-"
            "ratio thermal stratification can limit the fin-area benefit."
        )
    # Channels must physically fit the circumference: N·(w+land) ≤ 2πr.
    tight = int(np.argmin(land_width_raw))
    if float(np.min(land_width_raw)) <= 0.0:
        warnings_geom = (
            f"Channels do not fit transverse to flow: {N} × "
            f"{w_arr[tight]*1e3:.2f} mm exceeds the local normal pitch at "
            f"r={float(r_channel_mid[tight])*1e3:.1f} mm "
            f"(pitch {float(pitch[tight])*1e3:.2f} mm, helix stretch "
            f"{float(helix_stretch[tight]):.3f}); reduce "
            "channel count or width.  Fin model degraded there."
        )
    else:
        warnings_geom = None
    if warnings_geom:
        warnings.append(warnings_geom)
    R_c_signed = _wall_radius_of_curvature_signed(x, y)
    # Gas-side heated area per station (the heat the coolant removes).  The
    # area follows the WALL ARC LENGTH ds_wall = hypot(dx, dr), NOT the axial
    # spacing dx: in the sloped convergent and curved throat the wall is
    # longer than its axial projection, so axial spacing under-counts the
    # heated area (and thus the coolant ΔT, wall T and margins).
    area_weight = 2.0 * math.pi * np.maximum(y, 1e-9)
    _, ds_wall = helix_passage_lengths(x, y)
    dA_wall = area_weight * ds_wall          # heated area per station [m²]

    # Coolant march order: index sequence in the direction of coolant flow.
    if flow_from == "throat":
        order = np.arange(len(x))
    else:                                       # 'exit' (counter-current)
        order = np.arange(len(x))[::-1]
    inv = np.argsort(order)

    if film_profile is not None:
        eta_film = film_effectiveness_on_contour(
            film_profile, x - float(x[throat_idx]))
        T_film_in = film_profile["film_inlet_temperature_K"]
    else:
        eta_film = np.zeros_like(x)
        T_film_in = None

    Taw = np.asarray(heat_flux["recovery_temperature"], dtype=float)
    if T_film_in is not None:
        Taw = Taw - eta_film * (Taw - T_film_in)
    T_wg = 0.6 * Taw                            # initial guess
    T_c = np.full_like(x, inlet_T)
    p_property = np.full_like(x, outlet_pressure)
    q_rad = np.zeros_like(x)
    radiation_status = "not_included"
    radiation_detail: dict[str, Any] | None = None
    # Gas-coolant models use T_w/T_b, so they carry the relaxed coolant-side
    # wall temperature between passes.  So does a table-backed coolant (mu_w
    # at the previous pass's coolant-side wall temperature).  Constant-property
    # Sieder-Tate keeps its historical provisional wall temperature for mu_w
    # (results unchanged).
    T_wc_iter: np.ndarray | None = None
    # Distance from the channel entrance along the coolant path (Taylor's
    # entrance term), at station midpoints.
    s_from_inlet = np.cumsum(ds_path[order])[inv] - 0.5 * ds_path
    x_over_D = s_from_inlet / np.maximum(D_h, 1e-12)
    wall_clamped = 0
    sound_speed_profile: np.ndarray | None = None

    for _ in range(max(n_iter, 1)):
        # Gas side, self-consistent σ at the current wall temperature.
        hf = bartz_heat_flux(contour, Pc, prop, wall_temperature=T_wg,
                             omega=omega, derate=gas_derate)
        h_g = np.asarray(hf["h_g"], dtype=float)
        Taw = np.asarray(hf["recovery_temperature"], dtype=float)
        if T_film_in is not None:
            # Film-protected driving temperature (same form as the MDO march).
            Taw = Taw - eta_film * (Taw - T_film_in)

        # Coolant side (Sieder-Tate); wall-side coolant temp for μ_w.
        T_wc = T_c + (Taw - T_c) * 0.3          # provisional, refined below
        if (liquid_corr is None or table_requested) and T_wc_iter is not None:
            T_wc = T_wc_iter
        real_state = (
            real_fluid_coolant_state(
                coolant_name, T_c, p_property, backend=property_backend
            )
            if real_fluid_requested else {"available": False}
        )
        if property_backend == "coolprop" and not real_state.get("available"):
            raise RuntimeError(
                "CoolProp real-fluid properties were required but could not "
                f"be evaluated: {real_state.get('status', 'unknown failure')}"
            )
        if real_state.get("available"):
            rho_profile = np.asarray(real_state["rho"], dtype=float)
            cp_profile = np.asarray(real_state["cp"], dtype=float)
            k_cool_profile = np.asarray(real_state["k"], dtype=float)
            mu_b = np.asarray(real_state["mu"], dtype=float)
            wall_state = real_fluid_coolant_state(
                coolant_name,
                np.maximum(T_wc, 1.0),
                p_property,
                backend=property_backend,
            )
            mu_w = (
                np.asarray(wall_state["mu"], dtype=float)
                if wall_state.get("available") else mu_b
            )
            real_fluid_status = real_state["status"]
            real_fluid_backend = real_state.get("backend", real_fluid_backend)
            coolant_table_file_sha256 = real_state.get("file_sha256")
            # Bulk sound speed at the marched state when the backend provides
            # one (the packaged table does); used only for the liquid Mach
            # diagnostic, never for a gate.
            sound_speed_profile = (
                np.asarray(real_state["w"], dtype=float)
                if real_state.get("w") is not None else None
            )
            if table_requested:
                wall_clamped = int(wall_state.get("clamped_count", 0) or 0)
        else:
            coolant_table_file_sha256 = None
            mu_b = np.array([
                coolant_viscosity(cprops, float(t)) for t in T_c
            ])
            mu_w = np.array([
                coolant_viscosity(cprops, float(t)) for t in T_wc
            ])
            real_fluid_status = (
                real_state.get("status", "constant_property_screen")
                if real_fluid_requested else "constant_property_screen"
            )
        V_cool = G / np.maximum(rho_profile, 1e-9)
        film_props = dict(cprops)
        film_props["cp"] = cp_profile
        film_props["k"] = k_cool_profile
        rectangular_aspect_ratio = (
            np.minimum(w_arr, h_arr) / np.maximum(w_arr, h_arr)
        )
        if liquid_corr is not None:
            h_c_straight = sieder_tate_coefficient(
                G,
                D_h,
                film_props,
                mu_bulk=mu_b,
                mu_wall=mu_w,
                rectangular_aspect_ratio=rectangular_aspect_ratio,
                correlation=liquid_corr,
            )
        else:
            h_c_straight = gas_coolant_coefficient(
                G,
                D_h,
                film_props,
                mu_bulk=mu_b,
                T_bulk=T_c,
                T_wall=T_wc,
                model=ht_model,
                x_over_D=x_over_D,
                rectangular_aspect_ratio=rectangular_aspect_ratio,
            )
        # Level-1 geometry: optional exploratory curvature multiplier, then
        # the literature-standard fin (land) area correction.
        Re_cool = G * D_h / np.maximum(mu_b, 1e-12)
        if np.any(Re_cool < 2300.0):
            msg = (
                "Laminar coolant stations use the fully-developed rectangular-"
                "duct all-walls-uniform-heat-flux correlation; unequal wall "
                "heating and entrance effects remain unresolved."
            )
            if msg not in warnings:
                warnings.append(msg)
        elif np.any(Re_cool < 1.0e4):
            msg = (
                "Some coolant stations are below the usual turbulent "
                "Sieder-Tate range (Re < 10,000)."
            )
            if msg not in warnings:
                warnings.append(msg)
        c_curv = (curvature_correction_factor(Re_cool, D_h, R_c_signed)
                  if curvature_correction else np.ones_like(x))
        h_c_film = h_c_straight * c_curv
        if fin_correction:
            eta_f = fin_efficiency(h_c_film, k_wall, land_width, h_arr)
            fin_factor = (w_arr + 2.0 * eta_f * h_arr) / np.maximum(pitch, 1e-12)
        else:
            eta_f = np.ones_like(x)
            fin_factor = np.ones_like(x)
        # Effective coolant-side conductance referred to the gas-side
        # area (channel base + fin-efficient side walls).
        h_c = h_c_film * fin_factor

        # Participating-gas radiation is an additive wall heat source.  The
        # multiband path is used when explicit band data are supplied;
        # otherwise the Leccese CH4/H2 gray preset is available by request.
        radiation_model = str(
            getattr(cooling, "radiation_model", "none") or "none"
        ).lower()
        path_length = getattr(cooling, "radiation_path_length", None)
        L_rad = (
            np.full_like(x, float(path_length))
            if path_length is not None
            else np.maximum(y, 1e-9)
        )
        emissivity = float(
            getattr(cooling, "radiation_wall_emissivity", 1.0) or 1.0
        )
        if radiation_model in {"spectral", "multiband"}:
            bands = getattr(cooling, "radiation_bands", ()) or ()
            if bands:
                radiation_detail = spectral_band_radiative_heat_flux(
                    hf["static_temperature"], T_wg, L_rad, bands,
                    wall_emissivity=emissivity,
                )
                q_rad = np.maximum(
                    np.asarray(radiation_detail["q"], dtype=float), 0.0
                )
                radiation_status = "spectral_multiband_enabled"
            else:
                q_rad = np.zeros_like(x)
                radiation_status = "spectral_requested_but_no_bands_supplied"
        elif radiation_model in {"leccese", "leccese_gray", "gray"}:
            family = getattr(cooling, "radiation_propellant_family", None)
            if family:
                radiation_detail = leccese_participating_gas_radiation(
                    hf["static_temperature"], T_wg, L_rad,
                    float(Pc) * np.asarray([
                        isentropic_pressure_ratio(float(M), float(prop.gamma))
                        for M in np.asarray(hf["mach"], dtype=float)
                    ]),
                    propellant_family=family,
                    wall_emissivity=emissivity,
                )
                q_rad = np.maximum(
                    np.asarray(radiation_detail["q"], dtype=float), 0.0
                )
                radiation_status = "leccese_gray_enabled"
            else:
                q_rad = np.zeros_like(x)
                radiation_status = "leccese_gray_requested_but_family_missing"
        else:
            q_rad = np.zeros_like(x)
            radiation_status = "not_included"

        # Series thermal circuit with radiation evaluated at the previous
        # wall-temperature iterate:
        # q_total = h_g(T_aw-T_wg) + q_rad,
        # T_wg = T_c + q_total(t/k + 1/h_c).
        R_cool_wall = t_arr / k_wall + 1.0 / np.maximum(h_c, 1e-9)
        q = np.maximum(
            (h_g * (Taw - T_c) + q_rad)
            / np.maximum(1.0 + h_g * R_cool_wall, 1e-12),
            0.0,
        )
        T_wg_new = T_c + q * R_cool_wall
        q_conv = np.maximum(h_g * (Taw - T_wg_new), 0.0)
        T_wc = T_c + q / np.maximum(h_c, 1e-9)
        T_wc_iter = T_wc if T_wc_iter is None else 0.5 * T_wc_iter + 0.5 * T_wc

        # March the coolant bulk temperature along the flow path.  Heat
        # picked up per station = q · (wall arc-length area dA_wall).
        dT = (q * dA_wall) / np.maximum(mdot * cp_profile, 1e-9)
        T_c_marched = inlet_T + np.cumsum(dT[order])[inv]

        # Couple the next real-fluid property evaluation to the current
        # distributed pressure estimate.  The final manifold offset is added
        # after the network solve; channel friction is pressure-coupled here.
        if real_state.get("available") and pressure_drop:
            f_iter = darcy_friction_factor(
                Re_cool,
                channel_roughness / np.maximum(D_h, 1e-12),
            )
            dP_iter = (
                f_iter
                * ds_path / np.maximum(D_h, 1e-12)
                * 0.5 * rho_profile * V_cool ** 2
            )
            p_target = coolant_pressure_profile(
                dP_iter, order, outlet_pressure=outlet_pressure
            )
            p_property = 0.5 * p_property + 0.5 * p_target

        # Relax for stability.
        T_wg = 0.5 * T_wg + 0.5 * T_wg_new
        T_c = 0.5 * T_c + 0.5 * T_c_marched

    derate_info = hf.get("gas_side_derate")
    if derate_info is not None:
        if derate_info.get("conservatism") == "NON_CONSERVATIVE":
            warnings.append(
                f"Gas-side h_g is derated ({derate_info['model']}); this lowers "
                "predicted heat flux and wall temperature and is non-conservative "
                "unless the engine's own data support it.")
        if derate_info.get("stations_outside_fitted_area_ratio_range"):
            warnings.append(
                f"{derate_info['stations_outside_fitted_area_ratio_range']} stations "
                "lie outside the area-ratio range the Bartz derate was fitted on; "
                "the end-of-range multiplier is held there.")
    if liquid_corr is None:
        msg = (f"Coolant-side h_c uses {ht_model} ({GAS_COOLANT_MODELS[ht_model]}); "
               "it is a gas/supercritical correlation and is not intended for "
               "subcooled liquids.")
        warnings.append(msg)
    coolant_out = float(T_c[order[-1]])
    peak_T_wg = float(np.max(T_wg))
    max_wall = float(getattr(cooling, "max_wall_temperature", 950.0) or 950.0)
    margin = max_wall / max(peak_T_wg, 1e-9)
    total_heat = float(np.sum(q * dA_wall))   # integrate over the wall area

    # Coolant pressure drop (Darcy-Weisbach, friction only) along the
    # channel: Δp = Σ f (ds/D_h) (ρ V²/2).
    if pressure_drop:
        Re_dp = G * D_h / np.maximum(mu_b, 1e-12)
        if np.any((Re_dp >= 2300.0) & (Re_dp < 4000.0)):
            msg = (
                "Coolant pressure-drop stations in 2,300 <= Re < 4,000 use "
                "the turbulent branch; transition detail is unresolved."
            )
            if msg not in warnings:
                warnings.append(msg)
        if channel_roughness == 0.0 and np.any(Re_dp > 1.0e5):
            msg = (
                "Smooth-wall Blasius friction is extrapolated above "
                "Re=100,000; roughness and a broader correlation are not "
                "included."
            )
            if msg not in warnings:
                warnings.append(msg)
        relative_roughness = (
            channel_roughness / np.maximum(D_h, 1e-12)
        )
        f_profile = np.asarray(
            darcy_friction_factor(Re_dp, relative_roughness), dtype=float
        )
        dynamic_head = 0.5 * rho_profile * V_cool ** 2
        # Δp = Σ f (ds_path / D_h) (ρ V²/2): ds_path is the HELICAL length
        # when the channels are wound, so more turns ⇒ proportionally more Δp.
        dP = f_profile * (ds_path / np.maximum(D_h, 1e-12)) * dynamic_head
        dP_meridional_reference = (
            f_profile * (ds_arc / np.maximum(D_h, 1e-12)) * dynamic_head
        )
        total_dP = float(np.sum(dP))
        f_darcy = float(np.mean(f_profile))
    else:
        f_darcy = 0.0
        dP = np.zeros_like(x)
        dP_meridional_reference = np.zeros_like(x)
        total_dP = 0.0

    peak_velocity = float(np.max(V_cool))
    # Liquid coolant Mach diagnostic (IBR-54): only when the property backend
    # supplied a station-wise sound speed; otherwise reported as None, not
    # estimated from a constant.
    peak_coolant_mach = (
        float(np.max(V_cool / np.maximum(sound_speed_profile, 1e-9)))
        if sound_speed_profile is not None else None
    )
    if peak_velocity > 61.0:
        warnings.append(
            "Peak liquid-coolant velocity exceeds the NASA SP-8087 "
            "preliminary-design recommendation of 61 m/s."
        )

    coolant_wall_limit = cprops.get("coolant_wall_temperature_limit")
    if coolant_wall_limit is not None:
        coolant_wall_peak = float(np.max(T_wc))
        coolant_chemistry_margin = (
            float(coolant_wall_limit) / max(coolant_wall_peak, 1e-9)
        )
        coolant_chemistry_feasible = coolant_chemistry_margin >= 1.0
        if not coolant_chemistry_feasible:
            warnings.append(
                "Coolant-side wall temperature exceeds the coolant-specific "
                f"limit {float(coolant_wall_limit):.0f} K (RP-1/kerosene: "
                "NASA SP-8087 PDF p. 78, liquid-wall coking limit 850 °F = "
                "728 K)."
            )
        coolant_chemistry_status = "coolant_specific_limit_applied"
    else:
        coolant_chemistry_margin = float("inf")
        coolant_chemistry_feasible = True
        coolant_chemistry_status = "not_evaluated_no_coolant_specific_limit"

    channel_friction_dP = float(total_dP)
    hydraulic_network = None
    representative_outlet_manifold_loss = 0.0
    if bool(getattr(cooling, "hydraulic_network", False)) and pressure_drop:
        try:
            network_kwargs = dict(
                channel_count=N,
                ports_per_manifold=int(
                    getattr(cooling, "ports_per_manifold", 4) or 4
                ),
                total_mass_flow=mdot,
                channel_pressure_drop=channel_friction_dP,
                channel_total_area=float(N * A_ch[throat_idx]),
                manifold_radius=float(
                    0.5 * (r_channel_mid[order[0]] + r_channel_mid[order[-1]])
                ),
                port_area_ratio=float(
                    getattr(cooling, "port_area_ratio", 1.0) or 1.0
                ),
                port_diameter=getattr(cooling, "port_diameter", None),
                plenum_area_ratio=float(
                    getattr(cooling, "plenum_area_ratio", 2.0) or 2.0
                ),
                plenum_hydraulic_diameter=getattr(
                    cooling, "plenum_hydraulic_diameter", None
                ),
                roughness=channel_roughness,
                port_loss_coefficient=float(
                    getattr(cooling, "port_loss_coefficient", 1.5) or 1.5
                ),
                channel_entry_loss_coefficient=float(
                    getattr(cooling, "channel_entry_loss_coefficient", 0.5)
                ),
                channel_exit_loss_coefficient=float(
                    getattr(cooling, "channel_exit_loss_coefficient", 1.0)
                ),
            )
            network_density = float(np.mean(rho_profile))
            for _ in range(4):
                hydraulic_network = solve_annular_manifold_network(
                    density=network_density,
                    **network_kwargs,
                )
                if (
                    not hydraulic_network["converged"]
                    or not real_fluid_requested
                ):
                    break
                network_state = real_fluid_coolant_state(
                    coolant_name,
                    float(np.mean(T_c)),
                    outlet_pressure
                    + 0.5 * float(hydraulic_network["total_pressure_drop"]),
                    backend=property_backend,
                )
                if not network_state.get("available"):
                    break
                target_density = float(np.asarray(network_state["rho"]))
                if abs(target_density - network_density) <= 1e-3 * network_density:
                    network_density = target_density
                    break
                network_density = 0.5 * network_density + 0.5 * target_density
            hydraulic_network["density_used"] = float(network_density)
            hydraulic_network["density_coupling"] = (
                "real_fluid_mean_network_pressure_iterated"
                if real_fluid_requested
                else "constant_or_channel_mean_density"
            )
            if hydraulic_network["converged"]:
                total_dP = float(hydraulic_network["total_pressure_drop"])
                representative_outlet_manifold_loss = float(np.mean(
                    hydraulic_network["outlet_ring_pressures"]
                ))
                if hydraulic_network["maldistribution_fraction"] > 0.10:
                    warnings.append(
                        "The plenum network predicts more than 10% channel-"
                        "flow maldistribution; the axisymmetric thermal solve "
                        "still uses the mean branch flow."
                    )
            else:
                warnings.append(
                    "The plenum/channel hydraulic graph did not converge; "
                    "the pressure budget falls back to channel friction only."
                )
        except Exception as exc:
            warnings.append(
                "Plenum/channel hydraulic graph unavailable "
                f"({type(exc).__name__}); channel friction only."
            )
            hydraulic_network = {
                "converged": False,
                "status": f"{type(exc).__name__}: {exc}",
            }

    # The external boundary is downstream of the outlet ports.  The wall
    # channel therefore sees that pressure plus the solved outlet-manifold
    # loss before its distributed pressure rise is marched upstream.
    channel_outlet_pressure = (
        outlet_pressure + representative_outlet_manifold_loss
    )
    p_coolant = coolant_pressure_profile(
        dP, order, outlet_pressure=channel_outlet_pressure
    )
    p_gas = float(Pc) * np.asarray(
        [isentropic_pressure_ratio(float(M), float(prop.gamma))
         for M in np.asarray(hf["mach"], dtype=float)],
        dtype=float,
    )
    p_diff = p_coolant - p_gas

    boiling = (
        boiling_chf_screen(
            coolant_name,
            T_c,
            T_wc,
            p_coolant,
            q,
            backend=property_backend,
        )
        if bool(getattr(cooling, "boiling_chf", False))
        else {
            "evaluated": False,
            "status": "disabled",
            "gates_feasibility": False,
            "feasible": True,
        }
    )
    chf_gate = bool(getattr(cooling, "gate_chf", False))
    chf_feasible = bool(boiling.get("feasible", True))
    # Sieder-Tate validity (SP-125 PDF p.115): coolant-side wall vs the
    # coolant's pseudo-critical / critical temperature; report-only, no regime
    # switch (IBR-54 round 3, C3-3).
    wall_validity = (
        coolant_wall_validity_report(
            coolant_name, T_coolant=T_c, T_wall=T_wc, pressure=p_property,
            mass_flux=G, D_h=D_h, h_c_used=h_c_straight,
            reference=getattr(cooling, "coolant_wall_reference", None)
            or "pseudo_critical",
            table_backed=table_requested)
        if liquid_corr is not None
        else {"evaluated": False, "reason": "gas_coolant_correlation"}
    )

    return {
        "method": getattr(cooling, "method", "regenerative"),
        "x": x,
        "q": q,
        "convective_heat_flux": q_conv,
        "radiative_heat_flux": q_rad,
        "h_c": h_c,
        "h_c_film": h_c_film,
        "fin_efficiency": eta_f,
        "fin_area_factor": fin_factor,
        "curvature_factor": c_curv,
        "land_width": land_width,
        "transverse_pitch": pitch,
        "helix_stretch_factor_profile": helix_stretch,
        "gas_side_wall_temperature": T_wg,
        "coolant_side_wall_temperature": T_wc,
        "coolant_temperature": T_c,
        "estimated_wall_temperature": peak_T_wg,
        "peak_gas_side_wall_temperature": peak_T_wg,
        "x_peak_wall_temperature": float(x[int(np.argmax(T_wg))]),
        "throat_wall_temperature": float(T_wg[throat_idx]),
        "coolant_outlet_temperature": coolant_out,
        "coolant_inlet_temperature": inlet_T,
        "coolant_inlet_temperature_source": (
            "user_supplied"
            if getattr(cooling, "coolant_inlet_temperature", None) is not None
            else "central_coolant_default"
        ),
        "coolant_temperature_rise": float(coolant_out - inlet_T),
        "channel_flow_area": float(N * A_ch[throat_idx]),
        "channel_hydraulic_diameter": float(D_h[throat_idx]),
        "channel_mass_flux": float(G[throat_idx]),
        "channel_velocity": float(V_cool[throat_idx]),
        "channel_velocity_profile": V_cool,
        "peak_channel_velocity": peak_velocity,
        "coolant_sound_speed_profile": sound_speed_profile,
        "peak_coolant_mach": peak_coolant_mach,
        "liquid_velocity_recommendation": 61.0,
        "liquid_velocity_margin": 61.0 / max(peak_velocity, 1e-9),
        "coolant_reynolds_profile": Re_cool,
        "channel_aspect_ratio_profile": aspect_ratio,
        "channel_roughness": channel_roughness,
        "relative_roughness_profile":
            channel_roughness / np.maximum(D_h, 1e-12),
        "hydraulic_diameter_profile": D_h,
        "coolant_pressure_drop": total_dP,
        "channel_friction_pressure_drop": channel_friction_dP,
        "hydraulic_network": hydraulic_network,
        "hydraulic_network_status": (
            "full_channel_graph_converged"
            if hydraulic_network and hydraulic_network.get("converged")
            else (
                "requested_but_unavailable"
                if bool(getattr(cooling, "hydraulic_network", False))
                else "disabled"
            )
        ),
        "darcy_friction_factor": f_darcy,
        "pressure_drop_correlation": (
            "darcy_64_over_Re_laminar_and_swamee_jain_rough_turbulent"
            if channel_roughness > 0.0
            else "darcy_64_over_Re_laminar_and_smooth_blasius_turbulent"
        ),
        "pressure_loss_profile": dP,
        "coolant_pressure": p_coolant,
        "coolant_flow_order": order,
        "coolant_outlet_pressure": float(outlet_pressure),
        "coolant_channel_outlet_pressure": float(channel_outlet_pressure),
        "coolant_inlet_pressure": float(outlet_pressure + total_dP),
        "coolant_pressure_boundary_source": pressure_boundary_source,
        "gas_pressure": p_gas,
        "liner_pressure_differential": p_diff,
        "helix_turns": float(helix_turns),
        "passage_length": float(np.sum(ds_path)),
        "passage_length_axial": float(np.sum(ds_arc)),
        "passage_length_factor": float(np.sum(ds_path) / max(np.sum(ds_arc), 1e-12)),
        # This is the exact multiplier for this solver's friction integral.
        # It differs slightly from the purely geometric length factor when
        # D_h, velocity, viscosity, or friction factor vary by station.
        "pressure_drop_path_factor": float(
            np.sum(dP) / max(np.sum(dP_meridional_reference), 1e-12)
        ) if pressure_drop else 1.0,
        "throat_h_c": float(h_c[throat_idx]),
        "throat_fin_efficiency": float(eta_f[throat_idx]) if fin_correction else 1.0,
        "total_heat_load": total_heat,
        "cooling_margin": float(margin),
        "coolant_wall_temperature_limit": coolant_wall_limit,
        "coolant_chemistry_margin": coolant_chemistry_margin,
        "coolant_chemistry_feasible": coolant_chemistry_feasible,
        "coolant_chemistry_status": coolant_chemistry_status,
        "coolant_properties": cprops,
        "coolant_density_profile": rho_profile,
        "coolant_cp_profile": cp_profile,
        "coolant_conductivity_profile": k_cool_profile,
        "coolant_property_backend": (
            "CoolProp_HEOS"
            if real_fluid_status == "real_fluid_properties_evaluated"
            else real_fluid_backend
            if str(real_fluid_status).startswith(TABLE_STATUS)
            else "constant_property_screen"
        ),
        "coolant_property_status": real_fluid_status,
        "coolant_property_table_file_sha256": coolant_table_file_sha256,
        "coolant_wall_viscosity_points_clamped": int(wall_clamped),
        "coolant_property_source": (
            real_fluid_backend
            if str(real_fluid_status).startswith(TABLE_STATUS)
            or real_fluid_status == "real_fluid_properties_evaluated"
            else (
                f"explicit CoolingSpec overrides {explicit_overrides}; other "
                "constants: "
                + COOLANT_PROPERTY_SOURCES.get(
                    coolant_name, "COOLANT_PROPERTIES screening constant")
            )
            if explicit_overrides
            else COOLANT_PROPERTY_SOURCES.get(
                coolant_name, "COOLANT_PROPERTIES screening constant")
        ),
        "coolant_property_pressure_coupling":
            "distributed_channel_pressure_iterated_then_manifold_offset_added",
        "boiling_chf": boiling,
        "boiling_chf_status": boiling.get("status"),
        "boiling_chf_gates_feasibility": chf_gate,
        "boiling_chf_feasible": (chf_feasible if chf_gate else True),
        "model": "sieder_tate_1d_regen",
        "fidelity": "1d_finned",
        "corrections": {"fin": fin_correction,
                        "curvature": curvature_correction,
                        "pressure_drop": pressure_drop},
        "curvature_correlation_status": (
            "niino_kumakawa_screening_enabled"
            if curvature_correction else "disabled_by_default_for_liquid_sizing"
        ),
        "gas_radiation_status": radiation_status,
        "gas_radiation_model": (
            radiation_detail.get("model") if radiation_detail else None
        ),
        "gas_radiation_detail": radiation_detail,
        "coolant_heat_transfer_correlation": (
            "sieder_tate_turbulent_with_shah_london_rectangular_laminar_branch"
            if liquid_corr is not None
            else f"{ht_model}_turbulent_with_shah_london_rectangular_laminar_branch"
        ),
        "coolant_heat_transfer_model": ht_model,
        # Registered liquid correlation actually used (contract item 5), or
        # the gas model key.
        "coolant_wall_validity": wall_validity,
        "film_effectiveness_applied": film_profile is not None,
        "film_effectiveness_source": (
            film_profile["source"] if film_profile is not None else None),
        "film_effectiveness": eta_film,
        "film_inlet_temperature": T_film_in,
        "adiabatic_wall_temperature_effective": Taw,
        "coolant_correlation_id": liquid_corr if liquid_corr is not None else ht_model,
        "coolant_correlation_citation": (
            coolant_correlation(liquid_corr).citation
            if liquid_corr is not None else GAS_COOLANT_MODELS[ht_model]
        ),
        "gas_side_derate": hf.get("gas_side_derate"),
        "h_g_bartz": np.asarray(hf["h_g_bartz"], dtype=float),
        "h_g_derate_factor": np.asarray(hf["h_g_derate_factor"], dtype=float),
        "warnings": warnings,
    }


def _solve_wall_cross_section(
    *, t_w, H, w_half, land_half, k_wall, h_g, T_aw, h_c, T_c,
    n_s=12, n_xi=16,
):
    """Steady 2-D conduction on one symmetric half-pitch of the
    channel-land wall cross-section (s = circumferential, ξ = radial).

    Cell-centred finite volume.  The L-shaped solid = the inner wall
    (0 ≤ ξ ≤ t_w over the full half-pitch) plus the land/fin (s ≥
    w_half, up to ξ = t_w+H).  BCs: gas convection (h_g, T_aw) on the
    hot face ξ=0; coolant convection (h_c, T_c) on every solid face
    bordering the channel void; adiabatic on the symmetry planes (s=0
    channel centre, s=p/2 land centre), the fin tip, and the outer
    closeout.  Returns the (n_s, n_xi) temperature field (NaN in the
    void) — the land-centre gas-side node is the real hot spot.
    """
    s_edges = np.linspace(0.0, w_half + land_half, n_s + 1)
    xi_edges = np.linspace(0.0, t_w + H, n_xi + 1)
    ds = s_edges[1] - s_edges[0]
    dxi = xi_edges[1] - xi_edges[0]
    s_c = 0.5 * (s_edges[:-1] + s_edges[1:])
    xi_c = 0.5 * (xi_edges[:-1] + xi_edges[1:])

    # Solid mask: base slab (ξ ≤ t_w) OR land (s ≥ w_half).
    S, X = np.meshgrid(s_c, xi_c, indexing="ij")
    solid = (X <= t_w) | (S >= w_half)
    idx = -np.ones((n_s, n_xi), dtype=int)
    ids = np.argwhere(solid)
    for n, (i, j) in enumerate(ids):
        idx[i, j] = n
    M = len(ids)
    A = np.zeros((M, M))
    b = np.zeros(M)

    G_s = k_wall * dxi / ds          # conductance, s-direction face
    G_x = k_wall * ds / dxi          # conductance, ξ-direction face

    def robin(h, length, dist):
        return length / (1.0 / max(h, 1e-30) + dist / (2.0 * k_wall))

    for n, (i, j) in enumerate(ids):
        diag = 0.0
        # s neighbours
        for di in (-1, 1):
            ii = i + di
            if 0 <= ii < n_s and solid[ii, j]:
                A[n, idx[ii, j]] += G_s
                diag += G_s
            elif 0 <= ii < n_s and not solid[ii, j]:
                # face borders the coolant void (channel side wall).
                g = robin(h_c, dxi, ds)
                diag += g
                b[n] += g * T_c
            # else domain edge in s -> adiabatic (symmetry); no term.
        # ξ neighbours
        for dj in (-1, 1):
            jj = j + dj
            if 0 <= jj < n_xi and solid[i, jj]:
                A[n, idx[i, jj]] += G_x
                diag += G_x
            elif jj < 0:
                # gas-side hot face (ξ = 0).
                g = robin(h_g, ds, dxi)
                diag += g
                b[n] += g * T_aw
            elif 0 <= jj < n_xi and not solid[i, jj]:
                # channel base (coolant void above the inner wall).
                g = robin(h_c, ds, dxi)
                diag += g
                b[n] += g * T_c
            # jj == n_xi (outer / fin tip) -> adiabatic.
        A[n, n] = -diag

    T = np.linalg.solve(A, -b)
    field = np.full((n_s, n_xi), np.nan)
    for n, (i, j) in enumerate(ids):
        field[i, j] = T[n]
    return field, s_c, xi_c


def regenerative_cooling_2d(
    heat_flux: dict,
    contour: dict,
    cooling: Any,
    material: Any,
    wall_thickness: float | None,
    prop: Any,
    Pc: float,
    *,
    n_s: int = 12,
    n_xi: int = 16,
    stations: int | None = 40,
    **kwargs,
) -> dict:
    """Level-2 quasi-2-D regen analysis: the Level-1 axial coupling for
    T_c(x)/h_g(x)/h_c(x), then a 2-D wall cross-section conduction solve
    (:func:`_solve_wall_cross_section`) at each station to resolve the
    **circumferential** temperature distribution — the land-midpoint hot
    spot the 1-D series circuit averages away.

    Returns the 1-D result's keys plus per-station 2-D peaks
    (``T_wg_land`` hot spot, ``T_wg_channel`` cool spot, their spread)
    and the governing ``peak_gas_side_wall_temperature`` REPLACED by the
    2-D land hot spot (the failure-relevant temperature).  ``stations``
    subsamples the axial grid for the 2-D solves (None = all).
    """
    base = regenerative_cooling_analysis(
        heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
        **kwargs)
    x = np.asarray(base["x"]); y = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    throat_idx = int(np.argmin(np.abs(y - Rt)))
    k_wall = max(float(getattr(material, "conductivity", 15.0) or 15.0), 1e-9)
    t_w = max(float(wall_thickness or 0.0), 1e-9)
    H = float(getattr(cooling, "channel_height", 0.0) or 0.0)
    w = float(getattr(cooling, "channel_width", 0.0) or 0.0)
    N = int(getattr(cooling, "channel_count", 0) or 0)

    Taw = np.asarray(heat_flux["recovery_temperature"], dtype=float)
    hf = bartz_heat_flux(contour, Pc, prop,
                         wall_temperature=np.asarray(base["gas_side_wall_temperature"]),
                         derate=getattr(cooling, "bartz_derate", None))
    h_g = np.asarray(hf["h_g"], dtype=float)
    h_c_film = np.asarray(base["h_c_film"], dtype=float)   # true film, not fin-effective
    T_c = np.asarray(base["coolant_temperature"], dtype=float)

    n = len(x)
    peak_idx_1d = int(np.argmax(np.asarray(base["gas_side_wall_temperature"])))
    if stations is None:
        sel = np.arange(n)
    else:
        sel = np.unique(np.concatenate([
            np.linspace(0, n - 1, min(stations, n)).astype(int),
            [throat_idx, peak_idx_1d],
        ]))
    T_land = np.full(n, np.nan)
    T_chan = np.full(n, np.nan)
    for i in sel:
        pitch = 2.0 * math.pi * max(float(y[i]), 1e-9) / max(N, 1)
        w_half = 0.5 * w
        land_half = max(0.5 * (pitch - w), 1e-6)
        field, s_c, xi_c = _solve_wall_cross_section(
            t_w=t_w, H=H, w_half=w_half, land_half=land_half, k_wall=k_wall,
            h_g=float(h_g[i]), T_aw=float(Taw[i]),
            h_c=float(h_c_film[i]), T_c=float(T_c[i]),
            n_s=n_s, n_xi=n_xi)
        gas_row = field[:, 0]                  # ξ = 0 (gas-side hot face)
        T_land[i] = float(np.nanmax(gas_row))  # land midpoint (s = p/2)
        T_chan[i] = float(np.nanmin(gas_row))  # channel centre (s = 0)

    peak_land = float(np.nanmax(T_land))
    max_wall = float(getattr(cooling, "max_wall_temperature", 950.0) or 950.0)
    out = dict(base)
    out.update({
        "T_wg_land": T_land,
        "T_wg_channel": T_chan,
        "circumferential_spread": T_land - T_chan,
        "peak_gas_side_wall_temperature": peak_land,
        "estimated_wall_temperature": peak_land,
        "peak_land_wall_temperature": peak_land,
        "throat_circumferential_spread": float(T_land[throat_idx] - T_chan[throat_idx])
        if not np.isnan(T_land[throat_idx]) else float("nan"),
        "cooling_margin": float(max_wall / max(peak_land, 1e-9)),
        "stations_solved": int(len(sel)),
        "model": "regen_2d_cross_section",
        "fidelity": "2d_cross_section",
    })
    return out


def wall_cross_section_field(
    cooling_result: dict, heat_flux: dict, contour: dict, cooling: Any,
    material: Any, wall_thickness, prop: Any, Pc: float,
    *, station="peak", n_s: int = 24, n_xi: int = 24,
) -> dict:
    """One station's full 2-D channel-land wall temperature field.

    Wraps :func:`_solve_wall_cross_section` for a single axial station
    (``station="peak"`` = the 1-D gas-side hot spot, ``"throat"``, or an
    int index), reusing the geometry and the gas/coolant film coefficients
    behind an already-computed 1-D ``cooling_result``.  Returns the
    ``(n_s, n_xi)`` ``field`` (NaN in the coolant void), the ``s``/``xi``
    cell centres, the half-pitch geometry, and the land/channel gas-side
    temperatures — the burn-through-relevant land hot spot the 1-D series
    circuit averages away (Pizzarelli 2011/2013; fin model Atefi &
    Naraghi 2019).  ``wall_thickness`` may be a scalar or a per-station
    array (e.g. a sized ``t_hot(x)``).
    """
    y = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    T_wg = np.asarray(cooling_result["gas_side_wall_temperature"], dtype=float)
    if station == "peak":
        i = int(np.argmax(T_wg))
    elif station == "throat":
        i = int(np.argmin(np.abs(y - Rt)))
    else:
        i = int(station)

    k_wall = max(float(getattr(material, "conductivity", 15.0) or 15.0), 1e-9)
    tw_arr = np.asarray(wall_thickness, dtype=float)
    t_w = max(float(tw_arr[i] if tw_arr.ndim else tw_arr), 1e-9)
    H = float(getattr(cooling, "channel_height", 0.0) or 0.0)
    w = float(getattr(cooling, "channel_width", 0.0) or 0.0)
    N = int(getattr(cooling, "channel_count", 0) or 0)
    if H <= 0.0 or w <= 0.0 or N <= 0:
        raise ValueError(
            "wall_cross_section_field needs channel_height/width/count > 0")

    Taw = np.asarray(heat_flux["recovery_temperature"], dtype=float)
    hf = bartz_heat_flux(contour, Pc, prop, wall_temperature=T_wg,
                         derate=getattr(cooling, "bartz_derate", None))
    h_g = np.asarray(hf["h_g"], dtype=float)
    h_c_film = np.asarray(cooling_result["h_c_film"], dtype=float)
    T_c = np.asarray(cooling_result["coolant_temperature"], dtype=float)

    pitch = 2.0 * math.pi * max(float(y[i]), 1e-9) / max(N, 1)
    w_half = 0.5 * w
    land_half = max(0.5 * (pitch - w), 1e-6)
    field, s_c, xi_c = _solve_wall_cross_section(
        t_w=t_w, H=H, w_half=w_half, land_half=land_half, k_wall=k_wall,
        h_g=float(h_g[i]), T_aw=float(Taw[i]),
        h_c=float(h_c_film[i]), T_c=float(T_c[i]), n_s=n_s, n_xi=n_xi)
    gas_row = field[:, 0]
    return {
        "field": field, "s": s_c, "xi": xi_c,
        "t_w": t_w, "channel_height": H, "w_half": w_half,
        "land_half": land_half, "station_index": i,
        "station_x": float(np.asarray(cooling_result["x"])[i]),
        "T_land": float(np.nanmax(gas_row)),
        "T_channel": float(np.nanmin(gas_row)),
        "circumferential_spread":
            float(np.nanmax(gas_row) - np.nanmin(gas_row)),
        "T_aw": float(Taw[i]), "T_coolant": float(T_c[i]),
        "model": "regen_2d_cross_section_single_station",
    }


def regenerative_cooling(
    heat_flux: dict,
    contour: dict,
    cooling: Any,
    material: Any,
    wall_thickness: float | None,
    prop: Any,
    Pc: float,
    *,
    fidelity: str = "1d",
    **kwargs,
) -> dict:
    """Unified regenerative-cooling entry point with a fidelity ladder:

    * ``"1d"``  — :func:`regenerative_cooling_analysis`: coupled
      Sieder-Tate / 1-D wall conduction with the Level-1 fin (land)
      area, optional exploratory curvature multiplier, and Darcy-Weisbach
      pressure-drop
      corrections.  Cheap; the engineering preliminary-design model.
    * ``"2d"``  — :func:`regenerative_cooling_2d`: adds a per-station
      2-D (r-θ) cross-section conduction solve resolving the
      circumferential land hot spot (the burnthrough-relevant peak the
      1-D circuit averages away).
    * ``"3d"``  — :func:`regenerative_cooling_3d`: a single 3-D
      conjugate conduction solve of the channel sector with **axial**
      conduction, which relieves the throat hot spot the per-station
      2-D model cannot share.  (3-D conduction with convective
      gas/coolant BCs; full coolant CFD is out of scope.)

    Extra ``kwargs`` pass through to the selected solver (grid sizes,
    correction toggles).
    """
    if fidelity == "1d":
        return regenerative_cooling_analysis(
            heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
            **kwargs)
    if fidelity == "2d":
        return regenerative_cooling_2d(
            heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
            **kwargs)
    if fidelity == "3d":
        return regenerative_cooling_3d(
            heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
            **kwargs)
    raise ValueError(f"fidelity must be '1d', '2d', or '3d', got {fidelity!r}")


def regenerative_cooling_3d(
    heat_flux: dict,
    contour: dict,
    cooling: Any,
    material: Any,
    wall_thickness: float | None,
    prop: Any,
    Pc: float,
    *,
    n_x: int = 40,
    n_s: int = 10,
    n_xi: int = 12,
    n_outer: int = 6,
    flow_from: str = "exit",
    **kwargs,
) -> dict:
    """Level-3 **3-D conjugate** regen analysis: a single finite-volume
    conduction solve over the whole channel sector (axial x, circumferential
    s half-pitch, radial ξ), so the wall conducts in all three directions
    at once — including **axially**, which relieves the throat hot spot
    that the per-station Level-2 model cannot share between stations.

    Honest scope: this is 3-D conjugate *conduction* of the solid wall
    with convective gas (full Bartz) and coolant (Sieder-Tate) boundary
    conditions and a 1-D coolant energy march (outer-iterated to a fixed
    point).  Resolving the turbulent coolant *flow field* itself is
    CFD-tool territory; here the coolant enters through the validated
    convective BC.

    Returns the 1-D keys plus the 3-D field summary; the governing
    ``peak_gas_side_wall_temperature`` is the 3-D gas-side land hot spot
    (typically below the Level-2 value by the axial-conduction relief).
    """
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla

    base = regenerative_cooling_analysis(
        heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
        **kwargs)

    x_full = np.asarray(base["x"]); y_full = np.asarray(contour["y"], dtype=float)
    Rt = float(contour["Rt"])
    k_wall = max(float(getattr(material, "conductivity", 15.0) or 15.0), 1e-9)
    t_w = max(float(wall_thickness or 0.0), 1e-9)
    H = float(getattr(cooling, "channel_height", 0.0) or 0.0)
    w = float(getattr(cooling, "channel_width", 0.0) or 0.0)
    N = int(getattr(cooling, "channel_count", 0) or 0)
    mdot = float(getattr(cooling, "coolant_mass_flow", 0.0) or 0.0)
    inlet_T = resolve_coolant_inlet_temperature(cooling)
    cprops = resolve_coolant_properties(cooling)
    cp_cool = float(cprops["cp"])

    # Downsample the axial grid (always keep the throat).
    nf = len(x_full)
    throat_full = int(np.argmin(np.abs(y_full - Rt)))
    xs_idx = np.unique(np.concatenate([
        np.linspace(0, nf - 1, min(n_x, nf)).astype(int), [throat_full]]))
    nx = len(xs_idx)
    xg = x_full[xs_idx]; yg = y_full[xs_idx]
    Taw_g = np.asarray(heat_flux["recovery_temperature"], dtype=float)[xs_idx]
    # Gas-side h_g at the base wall temperature, on the coarse grid.
    hf_g = bartz_heat_flux(contour, Pc, prop,
                           wall_temperature=np.asarray(base["gas_side_wall_temperature"]),
                           derate=getattr(cooling, "bartz_derate", None))
    h_g_g = np.asarray(hf_g["h_g"], dtype=float)[xs_idx]
    h_c_g = np.asarray(base["h_c_film"], dtype=float)[xs_idx]
    dx = np.gradient(xg)
    dxi = (t_w + H) / n_xi
    throat_g = int(np.argmin(np.abs(yg - Rt)))

    # Per-station cross-section geometry.
    pitch = 2.0 * math.pi * np.maximum(yg, 1e-9) / max(N, 1)
    half_pitch = 0.5 * pitch
    w_half = 0.5 * w
    ds = half_pitch / n_s
    xi_c = (np.arange(n_xi) + 0.5) * dxi
    # Solid + channel-void masks per (k, i, j).
    solid = np.zeros((nx, n_s, n_xi), dtype=bool)
    for k in range(nx):
        s_c = (np.arange(n_s) + 0.5) * ds[k]
        S, X = np.meshgrid(s_c, xi_c, indexing="ij")
        solid[k] = (X <= t_w) | (S >= w_half)
    gid = -np.ones((nx, n_s, n_xi), dtype=int)
    cells = np.argwhere(solid)
    for n, (k, i, j) in enumerate(cells):
        gid[k, i, j] = n
    M = len(cells)

    def robin(h, area, dist):
        return area / (1.0 / max(h, 1e-30) + dist / (2.0 * k_wall))

    T_c = np.full(nx, inlet_T)
    order = np.arange(nx) if flow_from == "throat" else np.arange(nx)[::-1]
    inv = np.argsort(order)
    T = np.full(M, inlet_T)

    for _outer in range(max(n_outer, 1)):
        rows: list[int] = []; cols: list[int] = []; vals: list[float] = []
        b = np.zeros(M)
        for n, (k, i, j) in enumerate(cells):
            diag = 0.0
            A_s = dxi * dx[k]            # s-face area
            A_xi = ds[k] * dx[k]         # ξ-face area
            A_x = ds[k] * dxi            # axial-face area
            # s neighbours (circumferential)
            for di in (-1, 1):
                ii = i + di
                if 0 <= ii < n_s and solid[k, ii, j]:
                    g = k_wall * A_s / ds[k]
                    rows.append(n); cols.append(gid[k, ii, j]); vals.append(g); diag += g
                elif 0 <= ii < n_s and not solid[k, ii, j]:
                    g = robin(h_c_g[k], A_s, ds[k]); diag += g; b[n] -= g * T_c[k]
                # domain edge in s -> adiabatic symmetry
            # ξ neighbours (radial)
            for dj in (-1, 1):
                jj = j + dj
                if 0 <= jj < n_xi and solid[k, i, jj]:
                    g = k_wall * A_xi / dxi
                    rows.append(n); cols.append(gid[k, i, jj]); vals.append(g); diag += g
                elif jj < 0:
                    g = robin(h_g_g[k], A_xi, dxi); diag += g; b[n] -= g * Taw_g[k]
                elif 0 <= jj < n_xi and not solid[k, i, jj]:
                    g = robin(h_c_g[k], A_xi, dxi); diag += g; b[n] -= g * T_c[k]
                # jj == n_xi (outer/fin tip) -> adiabatic
            # x neighbours (AXIAL conduction — the Level-3 physics)
            for dk in (-1, 1):
                kk = k + dk
                if 0 <= kk < nx and solid[kk, i, j]:
                    dist = abs(xg[kk] - xg[k]) + 1e-12
                    g = k_wall * A_x / dist
                    rows.append(n); cols.append(gid[kk, i, j]); vals.append(g); diag += g
            rows.append(n); cols.append(n); vals.append(-diag)
        A = _sp.csr_matrix((vals, (rows, cols)), shape=(M, M))
        T = _spla.spsolve(A, b)

        # Coolant energy march from the coolant-face heat pickup per station.
        Qk = np.zeros(nx)
        for n, (k, i, j) in enumerate(cells):
            A_s = dxi * dx[k]; A_xi = ds[k] * dx[k]
            for di in (-1, 1):
                ii = i + di
                if 0 <= ii < n_s and not solid[k, ii, j]:
                    g = robin(h_c_g[k], A_s, ds[k]); Qk[k] += g * (T[n] - T_c[k])
            jj = j + 1
            if jj < n_xi and not solid[k, i, jj]:
                g = robin(h_c_g[k], A_xi, dxi); Qk[k] += g * (T[n] - T_c[k])
        Qk_per_channel = np.maximum(Qk, 0.0)
        dT = Qk_per_channel / max(mdot / max(N, 1) * cp_cool, 1e-12)
        T_c = inlet_T + np.cumsum(dT[order])[inv]

    # Extract the gas-side (ξ=0) land hot spot and channel-centre per station.
    T_land = np.full(nx, np.nan); T_chan = np.full(nx, np.nan)
    for n, (k, i, j) in enumerate(cells):
        if j == 0:
            T_land[k] = np.nanmax([T_land[k], T[n]]) if not np.isnan(T_land[k]) else T[n]
            T_chan[k] = np.nanmin([T_chan[k], T[n]]) if not np.isnan(T_chan[k]) else T[n]

    peak_land = float(np.nanmax(T_land))
    max_wall = float(getattr(cooling, "max_wall_temperature", 950.0) or 950.0)
    out = dict(base)
    out.update({
        "x_3d": xg,
        "T_wg_land_3d": T_land,
        "T_wg_channel_3d": T_chan,
        "coolant_temperature_3d": T_c,
        "peak_gas_side_wall_temperature": peak_land,
        "estimated_wall_temperature": peak_land,
        "peak_land_wall_temperature": peak_land,
        "throat_wall_temperature": float(T_land[throat_g]),
        "coolant_outlet_temperature": float(T_c[order[-1]]),
        "cooling_margin": float(max_wall / max(peak_land, 1e-9)),
        "grid": {"n_x": nx, "n_s": n_s, "n_xi": n_xi, "cells": int(M)},
        "model": "regen_3d_conjugate",
        "fidelity": "3d_conjugate_conduction",
    })
    return out


def regenerative_cooling_screen(
    heat_flux: dict,
    contour: dict,
    cooling: Any,
    material: Any,
    wall_thickness: float | None,
    prop: Any | None = None,
    Pc: float | None = None,
) -> dict:
    """Screen rectangular regenerative cooling channels.

    When ``prop`` and ``Pc`` are supplied this runs the real coupled
    Sieder-Tate / 1-D wall-conduction analysis
    (:func:`regenerative_cooling_analysis`); the gas side is the full
    Bartz coefficient.  Without them (legacy two-argument callers) it
    falls back to a fixed-resistance estimate using the heat-flux dict's
    own gas-side coefficient — no coupled solve, but still grounded in
    h_g rather than the old ad-hoc ``1000 + 2e8·area`` film model.
    """
    method = getattr(cooling, "method", "none")
    coolant_inlet = resolve_coolant_inlet_temperature(cooling)
    if method != "regenerative":
        Taw = float(heat_flux["adiabatic_wall_temperature"])
        return {
            "method": method,
            "estimated_wall_temperature": Taw,
            "coolant_outlet_temperature": None,
            "channel_flow_area": 0.0,
            "cooling_margin": 0.0,
            "warnings": ["No active cooling model selected."],
        }

    if prop is not None and Pc is not None:
        return regenerative_cooling_analysis(
            heat_flux, contour, cooling, material, wall_thickness, prop, Pc,
        )

    # Legacy fallback (no gas thermochemistry passed): single-station
    # series resistance at the peak flux using Sieder-Tate for h_c.
    N = int(getattr(cooling, "channel_count", 0) or 0)
    w = float(getattr(cooling, "channel_width", 0.0) or 0.0)
    h = float(getattr(cooling, "channel_height", 0.0) or 0.0)
    mdot = float(getattr(cooling, "coolant_mass_flow", 0.0) or 0.0)
    coolant_cp = float(getattr(cooling, "coolant_cp", 3500.0) or 3500.0)
    k_wall = max(float(getattr(material, "conductivity", 15.0) or 15.0), 1e-9)
    thickness = max(float(wall_thickness or 0.0), 1e-9)
    cprops = resolve_coolant_properties(cooling)

    A_ch = max(w * h, 1e-12)
    D_h = hydraulic_diameter(w, h)
    G = (mdot / max(N, 1)) / A_ch
    mu_b = coolant_viscosity(cprops, coolant_inlet)
    aspect_ratio = min(w, h) / max(w, h, 1e-12)
    # Constant-property legacy estimate: the generic Sieder-Tate form unless a
    # liquid correlation is requested explicitly (a gas model request falls
    # back to it too: this estimate has no wall-temperature state for T_w/T_b).
    coolant_key = canonical_coolant_name(getattr(cooling, "coolant", None))
    liquid_corr = resolve_liquid_coolant_correlation(
        getattr(cooling, "coolant_heat_transfer_model", None), coolant_key,
        table_backed=False,
    ) or SIEDER_TATE_GENERIC.correlation_id
    h_c = float(sieder_tate_coefficient(
        G,
        D_h,
        cprops,
        mu_bulk=mu_b,
        mu_wall=mu_b,
        rectangular_aspect_ratio=aspect_ratio,
        correlation=liquid_corr,
    ))

    x = np.asarray(contour["x"], dtype=float)
    y = np.asarray(contour["y"], dtype=float)
    q = np.asarray(heat_flux["q"], dtype=float)
    h_g_arr = np.asarray(heat_flux.get("h_g", np.zeros_like(q)), dtype=float)
    # Heat area follows the wall arc length, not the axial spacing.
    _, ds_wall = helix_passage_lengths(x, y)
    area_weight = 2.0 * math.pi * y
    total_heat = float(np.sum(q * area_weight * ds_wall))
    coolant_rise = total_heat / max(mdot * coolant_cp, 1e-9) if mdot > 0 else float("inf")
    coolant_out = coolant_inlet + coolant_rise

    q_max = float(heat_flux["q_max"])
    Taw = float(heat_flux["adiabatic_wall_temperature"])
    h_g_peak = float(h_g_arr.max()) if h_g_arr.size and h_g_arr.max() > 0 else (
        q_max / max(Taw - 900.0, 1.0))
    wall_temp = coolant_out + q_max * (thickness / k_wall + 1.0 / max(h_c, 1e-9))
    max_wall = float(getattr(cooling, "max_wall_temperature", 950.0) or 950.0)
    margin = max_wall / max(wall_temp, 1e-9)

    warnings: list[str] = []
    if N <= 0 or w <= 0.0 or h <= 0.0:
        warnings.append("Regenerative cooling requires positive channel geometry.")
    if mdot <= 0.0:
        warnings.append("Regenerative cooling requires positive coolant mass flow.")
    warnings.append("Coupled Sieder-Tate solve skipped (no gas thermochemistry "
                    "passed); reported wall temperature is a peak-flux estimate.")

    return {
        "method": method,
        "estimated_wall_temperature": float(wall_temp),
        "coolant_inlet_temperature": coolant_inlet,
        "coolant_inlet_temperature_source": (
            "user_supplied"
            if getattr(cooling, "coolant_inlet_temperature", None) is not None
            else "central_coolant_default"
        ),
        "coolant_outlet_temperature": float(coolant_out) if math.isfinite(coolant_out) else None,
        "coolant_temperature_rise": float(coolant_rise) if math.isfinite(coolant_rise) else None,
        "channel_flow_area": float(N * A_ch),
        "channel_hydraulic_diameter": float(D_h),
        "throat_h_c": float(h_c),
        "total_heat_load": total_heat,
        "cooling_margin": float(margin),
        "coolant_properties": cprops,
        "model": "sieder_tate_peak_flux_estimate",
        "coolant_correlation_id": liquid_corr,
        "warnings": warnings,
    }


def coaxial_shell_wall_stress(
    *,
    pressure_differential: float,
    inner_radius: float,
    wall_thickness: float,
    heat_flux: float,
    elastic_modulus: float,
    thermal_expansion: float,
    poisson_ratio: float,
    conductivity: float,
    yield_strength: float | None = None,
) -> dict:
    """Combined inner-liner wall stress — NASA SP-125 eq. 4-31.

    For a coaxial-shell (liner + jacket) regen wall, the maximum stress is
    at the inner-wall surface of the inner shell and combines the
    pressure-differential stress with the thermal stress from the
    through-wall temperature gradient (Huzel & Huang, SP-125 printed
    p. 109, ``propulsion_texts/19710019929.pdf``):

        S_c = (p_co - p_g) R / t  +  E a q t / (2 (1 - v) k)
              \\_____pressure_____/    \\________thermal________/

    where ``p_co - p_g`` is the coolant/gas pressure differential, ``R``
    the liner radius, ``t`` the liner thickness, ``q`` the local heat
    flux, ``E`` the modulus, ``a`` the thermal-expansion coefficient,
    ``v`` Poisson's ratio and ``k`` the conductivity.  The thermal term
    grows with both ``q`` and ``t`` (a thicker wall runs a steeper
    gradient), while the conduction limit on wall temperature wants ``t``
    small — the two-sided squeeze on liner thickness SP-125 describes.

    All inputs SI; returns the two stress components, their sum and (if
    ``yield_strength`` is given) the yield margin ``S_y / S_c``.
    """
    t = max(float(wall_thickness), 1e-12)
    k = max(float(conductivity), 1e-12)
    pressure_stress = float(pressure_differential) * float(inner_radius) / t
    thermal_stress = (
        float(elastic_modulus) * float(thermal_expansion) * float(heat_flux) * t
        / (2.0 * (1.0 - float(poisson_ratio)) * k)
    )
    combined = abs(pressure_stress) + thermal_stress
    out = {
        "pressure_stress": pressure_stress,
        "thermal_stress": thermal_stress,
        "combined_stress": combined,
        "model": "sp125_coaxial_shell_eq_4_31",
    }
    if yield_strength:
        out["stress_margin"] = float(yield_strength) / max(combined, 1e-9)
    return out


def channel_pressure_hoop_radius(channel_width, wall_thickness=None):
    """Equivalent tube radius for the SP-125 eq. 4-27/4-31 liner hoop term.

    NASA SP-125 (printed p.108) eq. 4-27 ``S_t = (P_co - P_g) r / t`` defines
    ``r`` as the **tube radius** — the coolant-passage scale, NOT the nozzle
    shell radius.  For a milled rectangular channel the hot liner spans the
    channel WIDTH between adjacent lands, so the equivalent-tube radius is the
    half-width ``w/2``.  A narrower channel genuinely carries *less* hoop, so
    (unlike the eq. 4-29 buckling radius) this is NOT floored at the wall
    thickness — only at a tiny epsilon for numerical safety.  ``wall_thickness``
    is accepted for call-signature symmetry but unused.  Passing the nozzle
    shell radius (``contour['y']`` ~ 0.1-0.35 m) here instead of the
    sub-millimetre channel scale overstates the pressure stress by O(1000x).
    """
    w = np.maximum(np.asarray(channel_width, dtype=float), 0.0)
    return np.maximum(0.5 * w, 1e-9)


def coaxial_shell_wall_stress_profile(
    *,
    pressure_differential,
    inner_radius,
    wall_thickness,
    heat_flux,
    elastic_modulus: float,
    thermal_expansion: float,
    poisson_ratio: float,
    conductivity: float,
    yield_strength: float | None = None,
) -> dict:
    """Station-wise NASA SP-125 eq. 4-31 liner stress.

    Unlike :func:`coaxial_shell_wall_stress`, every load/geometry field may
    be an array.  The returned governing stress is the maximum combined
    pressure-plus-thermal stress at a common station, with the full profiles
    retained for audit and CAD sizing.
    """
    dp = np.asarray(pressure_differential, dtype=float)
    radius = np.asarray(inner_radius, dtype=float)
    thickness = np.maximum(np.asarray(wall_thickness, dtype=float), 1e-12)
    q = np.asarray(heat_flux, dtype=float)
    dp, radius, thickness, q = np.broadcast_arrays(dp, radius, thickness, q)
    k = max(float(conductivity), 1e-12)
    pressure = dp * radius / thickness
    thermal = (
        float(elastic_modulus) * float(thermal_expansion) * q * thickness
        / (2.0 * (1.0 - float(poisson_ratio)) * k)
    )
    combined = np.abs(pressure) + thermal
    idx = int(np.nanargmax(combined))
    out = {
        "pressure_stress_profile": pressure,
        "thermal_stress_profile": thermal,
        "combined_stress_profile": combined,
        "pressure_stress": float(pressure[idx]),
        "thermal_stress": float(thermal[idx]),
        "combined_stress": float(combined[idx]),
        "governing_index": idx,
        "model": "sp125_coaxial_shell_eq_4_31_stationwise",
    }
    if yield_strength:
        out["stress_margin_profile"] = float(yield_strength) / np.maximum(combined, 1e-9)
        out["stress_margin"] = float(yield_strength) / max(float(combined[idx]), 1e-9)
    return out


def sp125_inelastic_buckling_critical_stress(
    *,
    wall_thickness,
    local_radius,
    tangent_modulus_tension,
    tangent_modulus_compression,
    poisson_ratio: float,
) -> np.ndarray:
    """SP-125 equation 4-29 longitudinal inelastic-buckling stress.

    SP-125 printed p. 108 defines

    ``S_c = [4 E_t E_c / (sqrt(E_t)+sqrt(E_c))²] *
             t / [sqrt(3(1-v²)) r]``.

    ``E_t`` and ``E_c`` are tangent moduli at wall temperature from the
    tensile and compressive stress-strain curves.  They are *not* the elastic
    modulus.  The caller must therefore either supply qualified values or
    explicitly identify a screening knockdown used to derive them.
    """
    t = np.maximum(np.asarray(wall_thickness, dtype=float), 1e-12)
    radius = np.maximum(np.asarray(local_radius, dtype=float), 1e-12)
    Et = np.maximum(np.asarray(tangent_modulus_tension, dtype=float), 1e-9)
    Ec = np.maximum(np.asarray(tangent_modulus_compression, dtype=float), 1e-9)
    equivalent_modulus = (
        4.0 * Et * Ec / np.maximum((np.sqrt(Et) + np.sqrt(Ec)) ** 2, 1e-18)
    )
    return equivalent_modulus * t / (
        math.sqrt(max(3.0 * (1.0 - float(poisson_ratio) ** 2), 1e-12))
        * radius
    )


def rib_supported_liner_buckling_profile(
    *,
    pressure_differential,
    inner_radius,
    wall_thickness,
    unsupported_span,
    elastic_modulus: float,
    poisson_ratio: float,
    plate_coefficient: float = 4.0,
    knockdown: float = 0.65,
) -> dict:
    """External-pressure compression screen for a liner between ribs.

    This is deliberately separate from SP-125 equation 4-29.  The local
    coolant-over-gas pressure creates circumferential compression
    ``|Δp|R/t`` in the inner shell.  The rib-supported strip is screened as a
    simply supported plate under in-plane compression:

    ``sigma_cr = knockdown * k*pi²*E/[12(1-v²)] * (t/b)²``.

    ``b`` is the unsupported channel span between adjacent ribs.  The model
    is a preliminary local-collapse gate, not a substitute for nonlinear
    shell buckling FEA with imperfections.
    """
    dp = np.abs(np.asarray(pressure_differential, dtype=float))
    radius = np.maximum(np.asarray(inner_radius, dtype=float), 1e-12)
    t = np.maximum(np.asarray(wall_thickness, dtype=float), 1e-12)
    span = np.maximum(np.asarray(unsupported_span, dtype=float), 1e-12)
    compressive = dp * radius / t
    coefficient = (
        max(float(knockdown), 0.0) * float(plate_coefficient) * math.pi ** 2
        * float(elastic_modulus)
        / max(12.0 * (1.0 - float(poisson_ratio) ** 2), 1e-12)
    )
    critical = coefficient * (t / span) ** 2
    margin = critical / np.maximum(compressive, 1e-9)
    idx = int(np.nanargmin(margin))
    return {
        "compressive_stress_profile": compressive,
        "critical_stress_profile": critical,
        "margin_profile": margin,
        "margin": float(margin[idx]),
        "governing_index": idx,
        "model": "rib_supported_liner_plate_buckling_screen",
        "plate_coefficient": float(plate_coefficient),
        "knockdown": float(knockdown),
        "provenance_status":
            "classical_long_plate_relation_with_rib_bay_mapping_assumption",
        "qualification_status":
            "screening_only_requires_shell_panel_fea_with_imperfections",
    }


def thermal_fatigue_strain(
    delta_T_wall: float, *, thermal_expansion: float,
    poisson_ratio: float | None = None,
    mechanical_strain: float = 0.0,
    constraint_factor: float = 1.0,
) -> float:
    """Nominal strain-range proxy for one regen-liner thermal cycle.

    SP-125 equation 4-28 estimates the restrained longitudinal thermal
    stress as ``S_l = E α ΔT``.  Dividing that relation by ``E`` gives the
    corresponding nominal strain scale ``α ΔT`` — *not*
    ``α ΔT/(1-v)``.  A different biaxial restraint factor may be supplied
    explicitly through ``constraint_factor`` only when the assumed stress
    state justifies it.  ``poisson_ratio`` remains accepted for API
    compatibility but does not silently impose a plane-stress correction.

    ``ΔT`` is the hot-to-cold wall temperature difference at the fired
    state and ``mechanical_strain`` is an optional nominal pressure-strain
    contribution.  This is only an elastic strain-range proxy.  A
    qualification life calculation needs the stabilized local
    elastic-plastic hysteresis range from a thermomechanical cycle analysis.
    """
    if constraint_factor <= 0.0:
        raise ValueError("constraint_factor must be positive")
    return (
        float(constraint_factor)
        * float(thermal_expansion)
        * float(delta_T_wall)
        + float(mechanical_strain)
    )


def coffin_manson_cycles(
    strain_range: float, *, elastic_modulus: float,
    fatigue_strength_coeff: float, fatigue_strength_exp: float,
    fatigue_ductility_coeff: float, fatigue_ductility_exp: float,
    max_cycles: float = 1e9,
) -> float:
    """Cycles to failure ``N_f`` from the strain-life relation::

        Δε/2 = (σ_f'/E)(2N_f)^b + ε_f'(2N_f)^c

    the elastic (Basquin, ``σ_f'``/``b``) plus plastic (Coffin-Manson,
    ``ε_f'``/``c``) terms, ``b, c < 0``.  The right side decreases
    monotonically in ``N_f``, so it is inverted by bisection in
    ``log(2N_f)``.  Standard strain-life fatigue (Coffin 1954; Manson
    1953) — used here as an order-of-magnitude screen with handbook
    coefficients, NOT a certified life prediction.

    A strain range too large for even half a cycle returns ~0.5; one
    below the strain at ``max_cycles`` returns ``max_cycles`` (run-out).
    """
    half = 0.5 * float(strain_range)
    if half <= 0.0:
        return float(max_cycles)
    E = max(float(elastic_modulus), 1e-9)
    sf, b = float(fatigue_strength_coeff), float(fatigue_strength_exp)
    ef, c = float(fatigue_ductility_coeff), float(fatigue_ductility_exp)

    def rhs(two_Nf: float) -> float:        # predicted Δε/2 at this life
        return (sf / E) * two_Nf ** b + ef * two_Nf ** c

    lo, hi = 1.0, 2.0 * float(max_cycles)   # bounds on 2N_f
    if half >= rhs(lo):                     # over-strained: < half a cycle
        return 0.5
    if half <= rhs(hi):                     # under the run-out strain
        return float(max_cycles)
    for _ in range(200):                    # bisect (rhs is decreasing)
        mid = math.sqrt(lo * hi)
        if rhs(mid) > half:
            lo = mid
        else:
            hi = mid
    return 0.5 * math.sqrt(lo * hi)


def total_strain_life_cycles(
    strain_range: float,
    curves,
    *,
    temperature: float | None = None,
    max_cycles: float = 1e9,
) -> dict:
    """Invert sourced direct regressions ``Δε_t = A N_f**b``.

    ``curves`` contains ``(T_min, T_max, A, b, label)`` rows.  Curves that
    contain ``temperature`` are preferred; outside the tested range the
    conservative minimum life over all supplied curves is returned and the
    extrapolation is flagged.
    """
    de = max(float(strain_range), 1e-30)
    rows = tuple(curves or ())
    if not rows:
        return {
            "cycles": None,
            "status": "missing_total_strain_life_curve",
            "curve": None,
        }
    applicable = rows
    extrapolated = False
    if temperature is not None:
        inside = [
            row for row in rows
            if float(row[0]) <= float(temperature) <= float(row[1])
        ]
        if inside:
            applicable = inside
        else:
            extrapolated = True
    predictions = []
    for t_lo, t_hi, A, b, label in applicable:
        if A <= 0.0 or b >= 0.0:
            continue
        Nf = (de / float(A)) ** (1.0 / float(b))
        predictions.append((
            min(max(float(Nf), 0.5), float(max_cycles)),
            str(label),
            (float(t_lo), float(t_hi)),
        ))
    if not predictions:
        return {
            "cycles": None,
            "status": "invalid_total_strain_life_curve",
            "curve": None,
        }
    cycles, label, valid_T = min(predictions, key=lambda item: item[0])
    return {
        "cycles": cycles,
        "status": (
            "sourced_total_strain_life_extrapolated"
            if extrapolated else "sourced_total_strain_life"
        ),
        "curve": label,
        "valid_temperature_range": valid_T,
        "temperature": temperature,
    }


def structural_screen(
    contour: dict,
    Pc: float,
    Pa: float,
    prop: Any,
    material: Any,
    wall_thickness: float | None,
    thermal: dict,
    cooling: dict,
    channel_width: float | None = None,
) -> dict:
    """Evaluate thermal and hoop-stress screening margins.

    The hoop check is the thin-wall membrane stress ``Pc R / t``.  When
    the material carries the elastic/thermal properties (``elastic_
    modulus``, ``thermal_expansion``, ``poisson_ratio``) the screen also
    reports the SP-125 eq. 4-31 combined stress (pressure differential +
    through-wall thermal stress); the pressure differential is taken as
    the chamber-pressure hoop ``Pc`` as a conservative stand-in when the
    coolant pressure is not supplied.  ``stress_margin`` then uses the
    combined stress (the tighter, more physical bound)."""
    y = np.asarray(contour["y"], dtype=float)
    radius = float(np.max(y))
    thickness = float(wall_thickness or 0.0)
    if thickness > 0:
        hoop_stress = Pc * radius / thickness
    else:
        hoop_stress = float("inf")
    yield_strength = float(getattr(material, "yield_strength", 0.0) or 0.0)
    structural_fos = float(getattr(material, "structural_fos", 1.5) or 1.5)
    max_material_temp = float(getattr(material, "max_temperature", 0.0) or 0.0)
    max_heat_flux = float(getattr(material, "max_heat_flux", 0.0) or 0.0)
    wall_temp = float(cooling.get("estimated_wall_temperature") or thermal["adiabatic_wall_temperature"])

    try:
        sep = check_separation(contour, Pc, Pa, prop.gamma)
        sep_margin = float(sep["margin"])
    except Exception:
        sep_margin = 0.0

    # Combined SP-125 eq. 4-31 stress when the material has E, a, v.
    E = getattr(material, "elastic_modulus", None)
    alpha = getattr(material, "thermal_expansion", None)
    nu = getattr(material, "poisson_ratio", None)
    combined = None
    if thickness > 0 and E and alpha and nu is not None:
        # eq. 4-31 governs at the throat (peak flux), so co-locate the
        # radius with q_max there — the narrowest contour station.
        throat_radius = float(np.min(y))
        # SP-125 eq. 4-27 hoop radius is the TUBE (channel) radius, not the
        # nozzle shell radius `y`.  Use the channel half-width when known;
        # else fall back to the throat radius (smallest shell station), never
        # the full shell array which overstates the pressure stress O(1000x).
        cw = channel_width if channel_width is not None else cooling.get("channel_width")
        hoop_radius = channel_pressure_hoop_radius(cw, thickness) if cw else throat_radius
        p_diff = cooling.get("liner_pressure_differential")
        q_profile = cooling.get("q")
        if p_diff is not None and q_profile is not None:
            combined = coaxial_shell_wall_stress_profile(
                pressure_differential=p_diff, inner_radius=hoop_radius,
                wall_thickness=thickness, heat_flux=q_profile,
                elastic_modulus=float(E), thermal_expansion=float(alpha),
                poisson_ratio=float(nu),
                conductivity=float(getattr(material, "conductivity", 15.0) or 15.0),
                yield_strength=yield_strength or None,
            )
        else:
            combined = coaxial_shell_wall_stress(
                pressure_differential=Pc, inner_radius=throat_radius,
                wall_thickness=thickness, heat_flux=float(thermal["q_max"]),
                elastic_modulus=float(E), thermal_expansion=float(alpha),
                poisson_ratio=float(nu),
                conductivity=float(getattr(material, "conductivity", 15.0) or 15.0),
                yield_strength=yield_strength or None,
            )

    # Use the combined (pressure + thermal) stress for the margin when we
    # have it; otherwise fall back to the bare hoop stress.
    governing_stress = combined["combined_stress"] if combined else hoop_stress
    stress_margin = yield_strength / max(governing_stress, 1e-9) if yield_strength > 0 else 0.0
    temperature_margin = max_material_temp / max(wall_temp, 1e-9) if max_material_temp > 0 else 0.0
    heat_flux_margin = max_heat_flux / max(float(thermal["q_max"]), 1e-9) if max_heat_flux > 0 else 0.0

    result = {
        "hoop_stress": float(hoop_stress),
        "stress_margin": float(stress_margin),
        "required_structural_fos": structural_fos,
        "temperature_margin": float(temperature_margin),
        "heat_flux_margin": float(heat_flux_margin),
        "separation_margin": sep_margin,
        "wall_temperature": wall_temp,
        "passed": bool(
            stress_margin >= structural_fos
            and temperature_margin >= 1.0
            and heat_flux_margin >= 1.0
            and sep_margin >= 1.0
            and cooling.get("cooling_margin", 0.0) >= (1.0 if cooling.get("method") == "regenerative" else 0.0)
        ),
        "model": "thin_wall_thermal_structural_screening",
    }
    if combined:
        result["thermal_stress"] = float(combined["thermal_stress"])
        result["pressure_stress"] = float(combined["pressure_stress"])
        result["combined_stress"] = float(combined["combined_stress"])
        result["stress_model"] = combined["model"]
        # Retain the stationwise fields for the versioned analysis snapshot.
        # These are the same arrays used to select the governing scalar above;
        # omitting them previously made cross-pipeline profile parity impossible.
        for key in (
            "thermal_stress_profile",
            "pressure_stress_profile",
            "combined_stress_profile",
        ):
            if key in combined:
                result[key] = np.asarray(combined[key], dtype=float)
        if "governing_index" in combined:
            result["stress_governing_index"] = int(combined["governing_index"])
    return result


def _gas_viscosity(T: float) -> float:
    """Sutherland-like gas viscosity estimate for hot combustion products."""
    mu0 = 1.716e-5
    T0 = 273.15
    S = 110.4
    return mu0 * (T / T0) ** 1.5 * (T0 + S) / (T + S)
