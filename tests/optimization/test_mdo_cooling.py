"""
tests/test_mdo_cooling.py — Phase-4a acceptance gate for ``lrekit.optimization.cooling``.

Two comparisons per the §12.1 rule-4 discipline:

1. **NumPy parity oracle.** A plain-Python re-implementation of the same
   coolant energy march (Heun / explicit trapezoidal predictor-corrector per
   wall segment, IBR-54 round 4; the legacy first-order upwind step is kept
   as ``scheme="upwind"`` for A/B), built on the *audited* NumPy primitives
   (``physics.bartz_heat_transfer_coefficient``, ``physics.fin_efficiency``, the
   Sieder & Tate 1936 turbulent correlation at unit property ratio), must match
   the JAX ``cooling_march`` to ~1e-9.  Because the oracle uses ``physics.*`` and
   the block uses the ``jax.thermal.*`` mirrors, this also cross-validates the
   mirror claim.
2. **AD-vs-FD gate** (in test_mdo_cooling_gate.py) — kept separate so this file
   stays a pure parity check.

Also pins the two defects fixed while completing the block: the march crosses
each of the n-1 wall segments exactly once (no double-counted segment), and the
channel-fit land width is *exposed* (``land_min``), never clipped away.

IBR-54: the gas transport inputs are explicit (``_GAS``: the labelled SP-125
estimates for the MissionSpec constant-mode chamber, via
``lrekit.thermochemistry.gas_transport.estimate_chamber_transport``), and the
block has two property paths.  ``coolant_property_table="constant"`` keeps the
old uniform-property arithmetic (oracle 1); the default ``"catalog"`` uses the
packaged RP-1 table with bulk properties at T_c and μ_w at T_wc* (oracle 2,
built on the spline's NumPy host twin).
"""

from __future__ import annotations

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401  -- float64
import jax.numpy as jnp

import dataclasses

from lrekit import physics
from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
from lrekit.optimization.coolant_properties import coolant_surfaces_for
from lrekit.optimization.schema import MissionSpec
from lrekit.optimization.grid import build_station_grid
from lrekit.optimization.cooling import cooling_march, solve_cooling
from lrekit.thermochemistry.gas_transport import estimate_chamber_transport

# Gas transport test inputs: the labelled SP-125 estimates (eqs. 4-15/4-16,
# PDF p. 110) for the class-default constant-mode chamber (M 22.5 kg/kmol,
# gamma 1.222, Tc 6460 R; SP-125 PDF p. 94).  Test inputs, not runtime data.
_MW = 22.5
_TRANSPORT = estimate_chamber_transport(gamma=1.222, MW_kg_per_kmol=_MW,
                                        Tc=6460.0 / 1.8)
_GAS = dict(gas_cp=_TRANSPORT.cp, gas_Pr=_TRANSPORT.Pr, gas_mu=_TRANSPORT.mu,
            gas_R=R_UNIVERSAL_J_KMOL_K / _MW)
_P_OUT = 3.6e6          # jacket outlet (property reference) pressure [Pa]


def _gas_jnp():
    return {k: jnp.asarray(v) for k, v in _GAS.items()}


def _constant_mission(**kw):
    return MissionSpec(coolant_property_table="constant", **kw)


# --------------------------------------------------------------------------- #
# Independent NumPy oracle (audited physics.* + explicit Heun/upwind march)   #
# --------------------------------------------------------------------------- #
def _oracle_station_mach(grid):
    """Station Mach as the model defines it: M = 1 exactly at the sonic
    (throat) node, A/A* - 1 <= 1e-12 (IBR-54 round 3, C3-1: the grid's Newton
    inversion stalls there at M - 1 ~ -2.5e-9 with a singular derivative),
    grid.mach elsewhere.  Independent restatement, not a call into the
    module under test."""
    ar = np.asarray(grid.area_ratio, dtype=float)
    return np.where(ar - 1.0 <= 1.0e-12, 1.0, np.asarray(grid.mach, dtype=float))


def _numpy_cooling_march(T_wg, grid, mission, *, Pc, gamma, Tc, c_star_del,
                         mdot_cool, gas=_GAS, scheme="heun"):
    r = np.asarray(grid.r, dtype=float)
    ar = np.asarray(grid.area_ratio, dtype=float)
    mach = _oracle_station_mach(grid)
    dseg = np.asarray(grid.dseg, dtype=float)
    T_wg = np.asarray(T_wg, dtype=float)
    n = r.shape[0]
    Rt = float(r[grid.throat_index])
    Pr = gas["gas_Pr"]

    # recovery temperature, turbulent r = Pr^(1/3)
    rec = Pr ** (1.0 / 3.0)
    fM = 1.0 + 0.5 * (gamma - 1.0) * mach ** 2
    T_aw = Tc * (1.0 + rec * 0.5 * (gamma - 1.0) * mach ** 2) / fM

    # gas-side h_g via the audited Bartz oracle, station by station
    h_g = np.array([
        physics.bartz_heat_transfer_coefficient(
            float(mach[i]), float(1.0 / ar[i]), Dt=2.0 * Rt, Pc=Pc,
            c_star=c_star_del, cp=gas["gas_cp"], Pr=Pr, mu=gas["gas_mu"],
            gamma=gamma, Tc=Tc, wall_temperature=float(T_wg[i]),
            throat_curvature_radius=mission.throat_rd_factor * Rt)
        for i in range(n)
    ])

    # channel geometry (fixed N, w, h)
    N = mission.n_channels
    w = mission.channel_width
    h = mission.channel_height
    r_cool = r + mission.t_wall
    pitch = 2.0 * np.pi * r_cool / N
    land_raw = pitch - w
    land_min = float(land_raw.min())
    land = np.maximum(land_raw, 1e-5)
    A_chan = N * w * h
    Dh = 2.0 * w * h / (w + h)
    G = mdot_cool / A_chan
    u = G / mission.rho_cool
    Re = G * Dh / mission.mu_cool

    # coolant-side Sieder-Tate (0.027 Re^0.8 Pr^1/3, unit property ratio)
    Pr_c = mission.mu_cool * mission.cp_cool / mission.k_cool
    Nu = 0.027 * Re ** 0.8 * Pr_c ** (1.0 / 3.0)
    h_c = Nu * mission.k_cool / Dh
    eta_f = physics.fin_efficiency(h_c, mission.k_wall, land, h)
    area_enh = (w + 2.0 * eta_f * h) / pitch
    R_tot = 1.0 / h_g + mission.t_wall / mission.k_wall + 1.0 / (h_c * area_enh)

    # counterflow march (each of the n-1 segments crossed once): Heun
    # (trapezoidal predictor-corrector) or the legacy first-order upwind step
    P = 2.0 * np.pi * r
    dA = P[:-1] * dseg
    T_c = np.empty(n)
    T_c[n - 1] = mission.coolant_temperature
    cap = mdot_cool * mission.cp_cool
    for j in range(n - 2, -1, -1):
        T_in = T_c[j + 1]
        if scheme == "heun":
            s1 = (T_aw[j + 1] - T_in) / R_tot[j + 1] * P[j + 1] / cap
            T_p = T_in + s1 * dseg[j]
            s2 = (T_aw[j] - T_p) / R_tot[j] * P[j] / cap
            T_c[j] = T_in + 0.5 * (s1 + s2) * dseg[j]
        else:
            q_up = (T_aw[j + 1] - T_in) / R_tot[j + 1]
            T_c[j] = T_in + q_up * dA[j] / cap
    q = (T_aw - T_c) / R_tot
    residual = T_wg - (T_aw - q / h_g)
    T_wc = T_wg - q * (mission.t_wall / mission.k_wall)
    coking_margin = mission.rp1_coking_wall_temp_K - T_wc

    # Darcy Δp (smooth blend replicated exactly; uniform f, u)
    Re_c = max(Re, 1.0)
    f_lam = 64.0 / Re_c
    f_turb = 0.3164 / Re_c ** 0.25
    wgt = min(max((Re - 2100.0) / 400.0, 0.0), 1.0)
    s = wgt * wgt * (3.0 - 2.0 * wgt)
    f_darcy = (1.0 - s) * f_lam + s * f_turb
    dp = f_darcy * float(dseg.sum()) / Dh * 0.5 * mission.rho_cool * u ** 2

    return dict(T_coolant=T_c, q_flux=q, h_g=h_g, h_c=h_c, T_aw=T_aw,
                T_wc=T_wc, area_enh=area_enh, coking_margin=coking_margin,
                dp_total=dp, T_coolant_exit=T_c[0], land_min=land_min,
                residual=residual)


def _numpy_cooling_march_table(T_wg, grid, mission, *, Pc, gamma, Tc,
                               c_star_del, mdot_cool, p_out, gas=_GAS,
                               mu_wall_correction=True,
                               correlation="sp125_eq4_23_rp1", scheme="heun"):
    """Oracle 2: the variable-property march on the spline's NumPy host twin.

    IBR-54 round 3: table-backed RP-1 uses SP-125 eq. 4-23 with C1 = 0.0214,
    Pr^0.4 (PDF p.115/p.119); ``correlation="sieder_tate_generic"`` is the
    generic 0.027/Pr^(1/3) form (the A/B option).  Coefficients are written
    out here, not read from the registry, so the oracle stays independent.
    """
    C1, n_pr = {"sp125_eq4_23_rp1": (0.0214, 0.4),
                "sieder_tate_generic": (0.027, 1.0 / 3.0)}[correlation]
    surf = coolant_surfaces_for(mission)
    assert surf is not None

    def props(T):
        T = np.atleast_1d(np.asarray(T, dtype=float))
        v = surf.spline.evaluate_host(T, np.full(T.shape, p_out), check_domain=False)
        return {name: v[..., k] for k, name in enumerate(("rho", "cp", "mu", "k", "w"))}

    r = np.asarray(grid.r, dtype=float)
    ar = np.asarray(grid.area_ratio, dtype=float)
    mach = _oracle_station_mach(grid)
    dseg = np.asarray(grid.dseg, dtype=float)
    T_wg = np.asarray(T_wg, dtype=float)
    n = r.shape[0]
    Rt = float(r[grid.throat_index])
    Pr = gas["gas_Pr"]
    rec = Pr ** (1.0 / 3.0)
    fM = 1.0 + 0.5 * (gamma - 1.0) * mach ** 2
    T_aw = Tc * (1.0 + rec * 0.5 * (gamma - 1.0) * mach ** 2) / fM
    h_g = np.array([
        physics.bartz_heat_transfer_coefficient(
            float(mach[i]), float(1.0 / ar[i]), Dt=2.0 * Rt, Pc=Pc,
            c_star=c_star_del, cp=gas["gas_cp"], Pr=Pr, mu=gas["gas_mu"],
            gamma=gamma, Tc=Tc, wall_temperature=float(T_wg[i]),
            throat_curvature_radius=mission.throat_rd_factor * Rt)
        for i in range(n)
    ])
    N, w, h, tw, kw = (mission.n_channels, mission.channel_width,
                       mission.channel_height, mission.t_wall, mission.k_wall)
    pitch = 2.0 * np.pi * (r + tw) / N
    land = np.maximum(pitch - w, 1e-5)
    Dh = 2.0 * w * h / (w + h)
    G = mdot_cool / (N * w * h)
    T_wc_star = T_wg - h_g * (T_aw - T_wg) * tw / kw
    mu_w = props(T_wc_star)["mu"]

    def circuit(T, i):
        st = {k_: float(v[0]) for k_, v in props(T).items()}
        mu_b = st["mu"]
        mw = mu_w[i] if mu_wall_correction else mu_b
        Re = G * Dh / mu_b
        Pr_c = mu_b * st["cp"] / st["k"]
        h_c = C1 * Re ** 0.8 * Pr_c ** n_pr * (mu_b / mw) ** 0.14 * st["k"] / Dh
        eta_f = physics.fin_efficiency(h_c, kw, land[i], h)
        area = (w + 2.0 * eta_f * h) / pitch[i]
        R = 1.0 / h_g[i] + tw / kw + 1.0 / (h_c * area)
        return st, h_c, area, R

    P = 2.0 * np.pi * r
    dA = P[:-1] * dseg
    T_c = np.empty(n)
    T_c[n - 1] = mission.coolant_temperature
    for j in range(n - 2, -1, -1):
        T_in = T_c[j + 1]
        st1, _, _, R1 = circuit(T_in, j + 1)
        if scheme == "heun":
            s1 = (T_aw[j + 1] - T_in) / R1 * P[j + 1] / (mdot_cool * st1["cp"])
            T_p = T_in + s1 * dseg[j]
            st2, _, _, R2 = circuit(T_p, j)
            s2 = (T_aw[j] - T_p) / R2 * P[j] / (mdot_cool * st2["cp"])
            T_c[j] = T_in + 0.5 * (s1 + s2) * dseg[j]
        else:
            q_up = (T_aw[j + 1] - T_in) / R1
            T_c[j] = T_in + q_up * dA[j] / (mdot_cool * st1["cp"])
    h_c = np.empty(n); area = np.empty(n); R_tot = np.empty(n)
    rho = np.empty(n); mu_b = np.empty(n); w_snd = np.empty(n); cp = np.empty(n)
    for i in range(n):
        st, h_c[i], area[i], R_tot[i] = circuit(T_c[i], i)
        rho[i], mu_b[i], w_snd[i], cp[i] = st["rho"], st["mu"], st["w"], st["cp"]
    q = (T_aw - T_c) / R_tot
    residual = T_wg - (T_aw - q / h_g)
    T_wc = T_wg - q * tw / kw
    Re = G * Dh / mu_b
    # the block blends laminar/turbulent smoothly; all stations here are
    # turbulent (Re > 2500), where the smooth-wall blend is exactly Blasius
    assert np.all(Re > 2500.0)
    f = 0.3164 / Re ** 0.25
    u = G / rho
    dp = float(np.sum(f[1:] * dseg / Dh * 0.5 * rho[1:] * u[1:] ** 2))
    return dict(T_coolant=T_c, q_flux=q, h_g=h_g, h_c=h_c, T_aw=T_aw, T_wc=T_wc,
                area_enh=area, residual=residual, dp_total=dp,
                coolant_density=rho, coolant_cp=cp, mu_bulk=mu_b, mu_wall=mu_w,
                reynolds=Re, coolant_mach=float(np.max(u / w_snd)),
                coolant_velocity=float(np.max(u)))


# --------------------------------------------------------------------------- #
def _grid_and_case(mode="constant"):
    m = (_constant_mission() if mode == "constant" else MissionSpec())
    g = build_station_grid(jnp.asarray(0.025), jnp.asarray(8.0), m)
    case = dict(Pc=3.0e6, gamma=1.24, Tc=3550.0, c_star_del=1750.0,
                mdot_cool=1.02)
    return m, g, case


def _solve_kw(case, m):
    return dict(Pc=jnp.asarray(case["Pc"]), gamma=jnp.asarray(case["gamma"]),
                Tc=jnp.asarray(case["Tc"]),
                c_star_del=jnp.asarray(case["c_star_del"]),
                mdot_cool=jnp.asarray(case["mdot_cool"]), mission=m,
                coolant_outlet_pressure=jnp.asarray(_P_OUT), **_gas_jnp())


@pytest.mark.parametrize("scheme,scheme_id", [
    ("heun", None), ("heun", "heun_trapezoidal_v1"),
    ("upwind", "upwind_first_order_v0")])
def test_cooling_march_parity_numpy(scheme, scheme_id):
    """JAX cooling_march ≈ audited NumPy oracle to ~1e-9 at a fixed T_wg
    (default Heun march, and the legacy upwind A/B step)."""
    m, g, case = _grid_and_case()
    n = g.r.shape[0]
    # a non-trivial, non-constant wall-temperature probe
    T_wg = 700.0 + 300.0 * np.linspace(0.0, 1.0, n) ** 2

    jax_out = cooling_march(jnp.asarray(T_wg), g, **_solve_kw(case, m),
                            energy_march_scheme=scheme_id)
    assert jax_out.energy_march_scheme == (scheme_id or "heun_trapezoidal_v1")
    ref = _numpy_cooling_march(T_wg, g, m, scheme=scheme, **case)

    for key in ("T_coolant", "q_flux", "h_g", "h_c", "T_aw", "T_wc",
                "area_enh", "coking_margin", "residual"):
        got = np.asarray(getattr(jax_out, key))
        np.testing.assert_allclose(
            got, ref[key], rtol=1e-9, atol=1e-9,
            err_msg=f"parity mismatch on {key}")
    assert float(jax_out.dp_total) == pytest.approx(ref["dp_total"], rel=1e-9)
    assert float(jax_out.T_coolant_exit) == pytest.approx(
        ref["T_coolant_exit"], rel=1e-9)
    assert float(jax_out.land_min) == pytest.approx(ref["land_min"], rel=1e-9)
    # constant mode reports inert property diagnostics
    assert float(jax_out.coolant_property_margin) == 1.0
    assert float(jax_out.mu_wall_clamped_count) == 0.0
    np.testing.assert_array_equal(np.asarray(jax_out.mu_wall),
                                  np.asarray(jax_out.mu_bulk))


@pytest.mark.parametrize("mu_wall_correction,correlation,scheme", [
    (True, None, "heun"), (False, None, "heun"),
    (True, "sieder_tate_generic", "heun"), (True, None, "upwind")])
def test_cooling_march_parity_numpy_table(mu_wall_correction, correlation,
                                          scheme):
    """Variable-property (RP-1 table) march ≈ NumPy host-twin oracle to 1e-9
    (default SP-125 RP-1 correlation, and the generic A/B option; default
    Heun march, and the legacy upwind A/B step)."""
    m, g, case = _grid_and_case("table")
    n = g.r.shape[0]
    T_wg = 650.0 + 250.0 * np.linspace(0.0, 1.0, n) ** 2
    scheme_id = {"heun": None, "upwind": "upwind_first_order_v0"}[scheme]
    jax_out = cooling_march(jnp.asarray(T_wg), g, **_solve_kw(case, m),
                            mu_wall_correction=mu_wall_correction,
                            coolant_correlation=correlation,
                            energy_march_scheme=scheme_id)
    expected_id = correlation or "sp125_eq4_23_rp1"
    assert jax_out.coolant_correlation_id == expected_id
    assert jax_out.energy_march_scheme == (scheme_id or "heun_trapezoidal_v1")
    ref = _numpy_cooling_march_table(T_wg, g, m, p_out=_P_OUT,
                                     mu_wall_correction=mu_wall_correction,
                                     correlation=expected_id, scheme=scheme,
                                     **case)
    for key in ("T_coolant", "q_flux", "h_g", "h_c", "T_aw", "T_wc", "area_enh",
                "residual", "coolant_density", "coolant_cp", "mu_bulk", "reynolds"):
        np.testing.assert_allclose(np.asarray(getattr(jax_out, key)), ref[key],
                                   rtol=1e-9, atol=1e-9, err_msg=key)
    if mu_wall_correction:
        np.testing.assert_allclose(np.asarray(jax_out.mu_wall), ref["mu_wall"],
                                   rtol=1e-9)
    for key in ("dp_total", "coolant_mach", "coolant_velocity"):
        assert float(getattr(jax_out, key)) == pytest.approx(ref[key], rel=1e-9), key
    # h_c now varies by station (bulk properties follow the coolant heating)
    assert np.ptp(np.asarray(jax_out.h_c)) > 0.01 * float(np.mean(jax_out.h_c))
    assert float(jax_out.coolant_property_margin) > 0.0


def test_constant_mode_is_bit_identical_to_old_arithmetic():
    """Same constants -> same numbers: the constant path is the old code path
    (pinned against oracle 1 above and here against a direct re-evaluation of
    the uniform Sieder-Tate h_c)."""
    from lrekit.numerics.jax import thermal as jt
    m, g, case = _grid_and_case("constant")
    T_wg = jnp.full((g.r.shape[0],), 800.0)
    out = cooling_march(T_wg, g, **_solve_kw(case, m))
    Dh = 2 * m.channel_width * m.channel_height / (m.channel_width + m.channel_height)
    G = case["mdot_cool"] / (m.n_channels * m.channel_width * m.channel_height)
    h_c = jt.sieder_tate_hc(G, Dh, k=m.k_cool, cp=m.cp_cool, mu_bulk=m.mu_cool,
                            mu_wall=m.mu_cool)
    assert np.all(np.asarray(out.h_c) == float(h_c))
    assert float(out.coolant_velocity) == G / m.rho_cool
    assert float(out.coolant_mach) == (G / m.rho_cool) / m.coolant_sound_speed


def test_table_energy_closure_and_property_diagnostics():
    """Energy closure of the variable-cp Heun march, and the diagnostics.

    IBR-54 round 4 (C4-1): the march takes one Heun (trapezoidal
    predictor-corrector) step per segment.  Its corrector slope uses the
    predicted temperature, not the converged T_c[j], so there is no exact
    discrete identity on the reported station fields (the old upwind test
    asserted one at 1e-12).  Instead the trapezoidal heat input
    ∫ q·2πr dσ of the converged stations must equal the trapezoidal
    ∫ ṁ c_p dT of the marched states to second-order accuracy: observed
    -1.7e-5 on this 23-segment case (builds/ibr54/coolant/r4/refine_probe.json);
    the bound 5e-4 leaves a 30x margin.  The legacy upwind step (A/B) misses
    the same closure by +11 % here -- the defect the change removes (it
    charged each segment with the flux at its downstream-of-coolant node)."""
    m, g, case = _grid_and_case("table")
    T_wg, mar = solve_cooling(g, **_solve_kw(case, m))
    assert bool(mar.solver_converged)
    assert mar.energy_march_scheme == "heun_trapezoidal_v1"
    r = np.asarray(g.r); dseg = np.asarray(g.dseg)

    def closure(march):
        qP = np.asarray(march.q_flux) * 2 * np.pi * r
        Tc_ = np.asarray(march.T_coolant)
        cp_ = np.asarray(march.coolant_cp)
        heat_in = float(np.sum(0.5 * (qP[1:] + qP[:-1]) * dseg))
        absorbed = float(np.sum(case["mdot_cool"] * 0.5 * (cp_[1:] + cp_[:-1])
                                * (Tc_[:-1] - Tc_[1:])))
        return heat_in, absorbed

    heat_in, absorbed = closure(mar)
    print("energy (Heun): trapezoid q dA", heat_in, "trapezoid cp dT", absorbed,
          "rel", absorbed / heat_in - 1)
    assert absorbed == pytest.approx(heat_in, rel=5e-4)
    _, mar_up = solve_cooling(g, **_solve_kw(case, m),
                              energy_march_scheme="upwind_first_order_v0")
    assert mar_up.energy_march_scheme == "upwind_first_order_v0"
    heat_up, absorbed_up = closure(mar_up)
    assert absorbed_up / heat_up - 1.0 > 0.05
    Tc = np.asarray(mar.T_coolant)
    assert float(mar.coolant_property_margin) > 0.0
    assert float(mar.property_pressure_spread) == pytest.approx(
        float(mar.dp_total) / _P_OUT, rel=1e-12)
    # liquid heated at the wall: mu_w < mu_b wherever T_wc > T_c
    hot = np.asarray(mar.T_wc) > Tc + 1.0
    assert np.all(np.asarray(mar.mu_wall)[hot] < np.asarray(mar.mu_bulk)[hot])
    np.testing.assert_allclose(np.asarray(mar.reynolds),
                               case["mdot_cool"] / (m.n_channels * m.channel_width
                                                    * m.channel_height)
                               * np.asarray(mar.hydraulic_diameter)
                               / np.asarray(mar.mu_bulk), rtol=1e-12)


@pytest.mark.parametrize("mode", ["table", "constant"])
def test_energy_march_grid_refinement(mode):
    """IBR-54 round 4 (C4-1): halving the segment length (23 -> 46 segments,
    ``GridTopology(8, 12, 26)``) moves the jacket-outlet temperature of the
    default Heun march by well under a kelvin, at least 4x (observed ~40x)
    less than the legacy first-order upwind step moves on the same grids.
    Observed (builds/ibr54/coolant/r4/refine_probe.json): table Heun 646.32
    -> 646.65 K (upwind 674.63 -> 658.66); constant Heun 692.83 -> 693.28 K
    (upwind 723.90 -> 706.48); successive Heun changes shrink further at 92
    and 184 segments (0.05 K, 0.02 K)."""
    from lrekit.optimization.grid import GridTopology
    m, _, case = _grid_and_case(mode)
    exit_T = {}
    for scheme in ("heun_trapezoidal_v1", "upwind_first_order_v0"):
        for k in (1, 2):
            g = build_station_grid(jnp.asarray(0.025), jnp.asarray(8.0), m,
                                   GridTopology(4 * k, 6 * k, 13 * k))
            assert g.r.shape[0] - 1 == 23 * k
            _, mar = solve_cooling(g, **_solve_kw(case, m),
                                   energy_march_scheme=scheme)
            assert bool(mar.solver_converged)
            exit_T[scheme, k] = float(mar.T_coolant_exit)
    d_heun = abs(exit_T["heun_trapezoidal_v1", 2] - exit_T["heun_trapezoidal_v1", 1])
    d_up = abs(exit_T["upwind_first_order_v0", 2] - exit_T["upwind_first_order_v0", 1])
    print(mode, exit_T, "d_heun", d_heun, "d_upwind", d_up)
    assert d_heun < 1.0
    assert d_heun * 4.0 < d_up
    # the two schemes approach each other from opposite sides of the refined
    # Heun value: upwind over-integrates (throat flux charged to the long
    # convergent segment), Heun is within 1 K of its own refined value
    assert exit_T["upwind_first_order_v0", 1] > exit_T["heun_trapezoidal_v1", 2] + 10.0


def test_table_margin_covers_the_heun_predictor_states():
    """IBR-54 round 4: the corrector evaluates bulk properties at the Heun
    predictor temperature T_p, so ``coolant_property_margin`` is the minimum
    over the station states AND the predictor states.  T_p is rebuilt here
    from the reported station fields alone (s1 = q_{j+1} 2 pi r_{j+1} /
    (mdot c_p,{j+1})) and the margin recomputed on the host twin."""
    m, g, case = _grid_and_case("table")
    n = g.r.shape[0]
    T_wg = 650.0 + 250.0 * np.linspace(0.0, 1.0, n) ** 2
    out = cooling_march(jnp.asarray(T_wg), g, **_solve_kw(case, m))
    r = np.asarray(g.r); dseg = np.asarray(g.dseg)
    Tc = np.asarray(out.T_coolant); q = np.asarray(out.q_flux)
    cp = np.asarray(out.coolant_cp)
    Tp = Tc[1:] + q[1:] * 2 * np.pi * r[1:] / (case["mdot_cool"] * cp[1:]) * dseg
    surf = coolant_surfaces_for(m)
    T_all = np.concatenate([Tc, Tp])
    margin = float(np.min(surf.spline.margin_host(T_all, np.full(T_all.shape, _P_OUT))))
    assert float(out.coolant_property_margin) == pytest.approx(margin, rel=1e-12, abs=1e-14)


def test_energy_march_scheme_is_validated():
    """An unknown scheme id is an error, never a silent fallback."""
    m, g, case = _grid_and_case("constant")
    with pytest.raises(ValueError, match="energy_march_scheme"):
        cooling_march(jnp.full((g.r.shape[0],), 800.0), g, **_solve_kw(case, m),
                      energy_march_scheme="rk4")


def test_table_margin_goes_negative_below_the_pressure_floor():
    """A jacket pressure below the table floor (2.3 MPa, single-phase
    supercritical branch) is visible as a negative hard margin, never
    extrapolated silently."""
    m, g, case = _grid_and_case("table")
    kw = _solve_kw(case, m)
    kw["coolant_outlet_pressure"] = jnp.asarray(2.0e6)
    out = cooling_march(jnp.full((g.r.shape[0],), 700.0), g, **kw)
    assert float(out.coolant_property_margin) < 0.0
    assert np.all(np.isfinite(np.asarray(out.T_coolant)))


def test_cooling_solve_converges():
    """solve_cooling drives the stationwise residual to ~machine zero."""
    m, g, case = _grid_and_case()
    T_wg, march = solve_cooling(g, **_solve_kw(case, m))
    assert float(jnp.max(jnp.abs(march.residual))) < 1e-8
    # physical ordering: coolant floor < wall < recovery, everywhere
    assert float(jnp.min(T_wg)) > float(m.coolant_temperature)
    assert bool(jnp.all(T_wg < march.T_aw))
    # coolant heats monotonically from the nozzle-exit inlet to the injector
    assert float(march.T_coolant_exit) > float(m.coolant_temperature)


def test_cooling_coolant_heats_along_flow():
    """Counterflow: coolant strictly warms from station n-1 (inlet) to 0."""
    m, g, case = _grid_and_case()
    _, march = solve_cooling(g, **_solve_kw(case, m))
    Tc_arr = np.asarray(march.T_coolant)
    # flow order is n-1 -> 0, so reversed array must be monotincreasing
    dT = np.diff(Tc_arr[::-1])
    assert np.all(dT >= -1e-9)


def test_land_fit_constraint_is_exposed_not_clipped():
    """Over-packing the wall drives land_min negative — it must be reported,
    not silently clipped to the numerical floor (plan §9)."""
    m = MissionSpec(n_channels=4000)      # absurd count -> negative land
    g = build_station_grid(jnp.asarray(0.025), jnp.asarray(8.0), m)
    march = cooling_march(
        jnp.full((g.r.shape[0],), 800.0), g, Pc=jnp.asarray(3.0e6),
        gamma=jnp.asarray(1.24), Tc=jnp.asarray(3550.0),
        c_star_del=jnp.asarray(1750.0), mdot_cool=jnp.asarray(1.0), mission=m,
        coolant_outlet_pressure=jnp.asarray(_P_OUT), **_gas_jnp())
    assert float(march.land_min) < 0.0    # infeasible packing is visible


def test_coking_constraint_exposed_and_active():
    """SP-8087 RP-1 liquid-wall coking limit (728 K) is exposed as a stationwise
    margin; the fixed *screening* channel geometry violates it near the throat
    (T_wc ≫ limit), so the optimiser sees an active constraint instead of a
    hidden infeasibility — the ~733 K coolant finding made explicit."""
    m, g, case = _grid_and_case()
    T_wg, march = solve_cooling(g, **_solve_kw(case, m))
    T_wc = np.asarray(march.T_wc)
    Twg = np.asarray(T_wg)
    Tcool = np.asarray(march.T_coolant)
    # series-circuit ordering everywhere: T_coolant ≤ T_wc ≤ T_wg
    assert np.all(T_wc <= Twg + 1e-6)
    assert np.all(T_wc >= Tcool - 1e-6)
    # constraint is active: the peak-flux throat exceeds the 728 K coking limit
    assert float(march.coking_margin.min()) < 0.0
    assert float(T_wc[g.throat_index]) > m.rp1_coking_wall_temp_K
    # margin is exactly limit − T_wc (sign convention: ≥0 feasible)
    np.testing.assert_allclose(
        np.asarray(march.coking_margin),
        m.rp1_coking_wall_temp_K - T_wc, rtol=1e-12, atol=1e-9)


def test_gaseous_film_correlation_is_inapplicable_to_a_liquid_film():
    """The classical ε = C(X/VR)^(−0.8)Re^(0.2) family (Stollery/Hartnett/
    Tribus; Hatch & Papell TN D-130) is fitted to **gaseous** coolants over
    velocity ratios 0.45–33.3.  For a liquid RP-1 film, continuity through the
    tangential slot gives VR ≈ 1e−3 for *any* slot height in the tested range —
    three orders below that band — which is why the block uses the liquid
    phase-change model instead.  This test pins that finding."""
    from lrekit.optimization.cooling import film_slot_validity
    m, g, _ = _grid_and_case()
    for sh in (5.0e-4, 2.0e-3, 1.27e-2):     # the Hatch–Papell slot range
        d = film_slot_validity(jnp.asarray(0.05), jnp.asarray(sh), g, m,
                               mdot_film=jnp.asarray(0.053),
                               gamma=jnp.asarray(1.24), Tc=jnp.asarray(3550.0),
                               gas_R=jnp.asarray(_GAS["gas_R"]),
                               coolant_pressure=jnp.asarray(_P_OUT))
        assert float(d["velocity_ratio"]) < 0.45        # outside the fitted band
        assert not bool(d["gaseous_correlation_applicable"])
        assert float(d["v_film"]) < float(d["v_core"])  # liquid film is slow


def test_design_margins_default_nominal_and_are_conservative():
    """§10.3 — SP-8087/Mirzamoghadam design margins.  Defaults are 1.0 so
    nominal results are bit-identical; switching them on (+10 % heat flux for
    streaking, −10 % channel flow for maldistribution) must make the wall
    strictly hotter, i.e. the answer strictly more conservative."""
    m, g, case = _grid_and_case()
    assert (m.heat_flux_margin, m.channel_flow_margin) == (1.0, 1.0)
    kw = _solve_kw(case, m)
    kw.pop("mission")
    _, nom = solve_cooling(g, mission=m, **kw)
    m_marg = dataclasses.replace(m, heat_flux_margin=1.10,
                                 channel_flow_margin=0.90)
    _, marg = solve_cooling(g, mission=m_marg, **kw)
    assert float(jnp.max(marg.T_wc)) > float(jnp.max(nom.T_wc))
    assert float(jnp.min(marg.coking_margin)) < float(jnp.min(nom.coking_margin))


def test_thermal_stress_dominates_pressure_and_t_wall_matters():
    """§10.2 — the binding wall criterion is the THERMAL gradient, not pressure
    (the audit's original shell-radius hoop-stress recommendation was wrong):
    the SP-125 channel-half-span pressure term remains well below the
    constrained-expansion stress even after using the correct local
    coolant-minus-gas pressure.  Also pins that t_wall moves the solution."""
    m, g, case = _grid_and_case()
    kw = _solve_kw(case, m)
    _, thin = solve_cooling(g, t_wall=jnp.asarray(5.0e-4), **kw)
    _, thick = solve_cooling(g, t_wall=jnp.asarray(1.5e-3), **kw)
    np.testing.assert_allclose(
        np.asarray(thin.liner_pressure_differential),
        np.asarray(thin.coolant_pressure - thin.gas_pressure),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(thin.sigma_pressure_profile),
        np.asarray(
            thin.liner_pressure_differential
            * (0.5 * m.channel_width)
            / 5.0e-4
        ),
        rtol=1e-12,
    )
    # Thermal stress remains governing; the former 50x threshold was tied to
    # the incorrect use of jacket friction loss as the pressure differential.
    assert float(jnp.max(thin.sigma_thermal)) > 20.0 * float(thin.sigma_pressure)
    # a thicker wall raises the through-wall ΔT (more thermal stress) and lowers
    # the coolant-side wall temperature (helps coking) — the real design trade
    assert float(jnp.max(thick.sigma_thermal)) > float(jnp.max(thin.sigma_thermal))
    assert float(jnp.max(thick.T_wc)) < float(jnp.max(thin.T_wc))


def test_coolant_mach_diagnostic_is_reported_and_far_below_limit():
    """§10.4 — coolant Mach is a *diagnostic*, not a constraint: the margin is
    ~2 orders, so constraining it would only add a near-dead Jacobian column."""
    m, g, case = _grid_and_case()
    _, mar = solve_cooling(g, **_solve_kw(case, m))
    assert 0.0 < float(mar.coolant_mach) < 0.35      # Mirzamoghadam limit
    assert float(mar.coolant_mach) < 0.05            # comfortably non-binding
    assert float(mar.coolant_velocity) > 0.0


def test_film_cooling_efficiency_follows_knuth_transition():
    """η_fc is *derived* from the film state, not assumed: Stechman (1969) makes
    the liquid-coolant efficiency factor a function of coolant Reynolds number,
    and Grisson (AEDC-TR-91-1 §2.1) supplies the mechanism — below Knuth's
    critical flow-per-circumference Γ_cr = 1.01e5 μ_v²/μ_ℓ the film is smooth,
    above it waves shear droplets off and mass loss is 2–4× evaporation (η
    falls to ≈1/2–1/4)."""
    from lrekit.optimization.cooling import film_cooling_efficiency
    m, g, _ = _grid_and_case()
    gamma_cr = m.film_knuth_coeff * m.film_mu_vapor ** 2 / m.mu_cool
    D = 2.0 * float(g.r[0])
    # a flow well below and well above the critical value
    mdot_lo = 0.1 * gamma_cr * np.pi * D
    mdot_hi = 10.0 * gamma_cr * np.pi * D
    eta_lo = float(film_cooling_efficiency(jnp.asarray(mdot_lo), g, m))
    eta_hi = float(film_cooling_efficiency(jnp.asarray(mdot_hi), g, m))
    assert eta_lo > eta_hi                       # waves reduce efficiency
    assert eta_lo == pytest.approx(m.film_eta_smooth, abs=0.05)
    assert eta_hi == pytest.approx(m.film_eta_wavy, abs=0.05)
    # the wavy limit is Grisson's 2-4x mass loss, i.e. eta ~ 1/2 .. 1/4
    assert 0.25 <= m.film_eta_wavy <= 0.5
    # monotone and smooth across the transition (C1 for the optimiser)
    flows = np.linspace(0.2 * mdot_lo, 5.0 * mdot_hi, 60)
    etas = np.array([float(film_cooling_efficiency(jnp.asarray(f), g, m))
                     for f in flows])
    assert np.all(np.diff(etas) <= 1e-12)        # monotone decreasing


def test_liquid_film_effectiveness_follows_phase_change_balance():
    """ε comes from the liquid phase-change energy balance (Shine & Nidhi §4.3;
    Huzel & Huang SP-125 Eq. 4-34): more film flow buys a longer film-cooled
    length, so effectiveness rises with film fraction and decays downstream."""
    from lrekit.optimization.cooling import film_effectiveness
    m, g, case = _grid_and_case()
    kw = dict(slot_height=jnp.asarray(2.0e-3), gamma=jnp.asarray(case["gamma"]),
              Tc=jnp.asarray(case["Tc"]),
              h_g=jnp.full((g.r.shape[0],), 1.0e4),
              T_aw=jnp.full((g.r.shape[0],), 3400.0))
    e_lo = np.asarray(film_effectiveness(jnp.asarray(0.03), g, m,
                                         mdot_film=jnp.asarray(0.03), **kw))
    e_hi = np.asarray(film_effectiveness(jnp.asarray(0.10), g, m,
                                         mdot_film=jnp.asarray(0.10), **kw))
    assert e_hi.mean() > e_lo.mean()            # more film -> more protection
    assert e_hi[0] >= e_hi[-1]                  # decays downstream
    assert np.all((e_hi >= 0.0) & (e_hi <= 1.0))
    # zero film is an exact no-op
    zero = film_effectiveness(jnp.asarray(0.0), g, m,
                              mdot_film=jnp.asarray(0.0), **kw)
    assert float(jnp.max(zero)) == 0.0


def test_film_wall_temperature_is_monotone_and_smooth():
    """T_wc falls monotonically with film fraction and the axial profile has no
    artificial cliff (the correlation's X^(−0.8) decay replaced an on/off
    coverage mask that produced a non-physical jump)."""
    m, g, case = _grid_and_case()
    kw = _solve_kw(case, m)
    peaks = []
    for ff in (0.0, 0.02, 0.05, 0.10):
        _, mar = solve_cooling(g, film_frac=jnp.asarray(ff), **kw)
        peaks.append(float(jnp.max(mar.T_wc)))
    assert all(b < a for a, b in zip(peaks, peaks[1:])), peaks   # monotone down
    # no cliff: neighbouring-station jumps stay bounded
    _, mar = solve_cooling(g, film_frac=jnp.asarray(0.05), **kw)
    jumps = np.abs(np.diff(np.asarray(mar.T_wc)))
    assert float(jumps.max()) < 150.0


def test_film_cooling_reduces_wall_temperature():
    """film_frac > 0 lowers the coolant-side wall temperature (SP-8087/Papell
    screening film model over the protected chamber→throat region); the
    default film_frac = 0 is an exact no-op."""
    m, g, case = _grid_and_case()
    kw = _solve_kw(case, m)
    _, dry = solve_cooling(g, film_frac=jnp.asarray(0.0), **kw)
    _, wet = solve_cooling(g, film_frac=jnp.asarray(0.2), **kw)
    assert float(jnp.max(wet.T_wc)) < float(jnp.max(dry.T_wc)) - 50.0
    _, base = solve_cooling(g, **kw)          # default film_frac=0 == explicit 0
    assert float(jnp.max(base.T_wc)) == pytest.approx(
        float(jnp.max(dry.T_wc)), rel=1e-9)


def test_march_property_report_table_and_constant():
    """IBR-54 C7: the host property report of a solved march carries the table
    identity, the hard-row margin, the clamped count, the pressure spread, the
    measured-envelope fractions and the outlet state relative to the
    pseudo-critical point; constant mode reports only the screening identity."""
    from lrekit.optimization.coolant_properties import (
        coolant_property_identity, march_property_report)

    m, g, case = _grid_and_case("table")
    _, mar = solve_cooling(g, **_solve_kw(case, m))
    rep = march_property_report(m, mar)
    backend, sha = coolant_property_identity(m)
    assert rep["coolant_property_backend"] == backend
    assert rep["coolant_property_table_sha256"] == sha
    assert rep["status"] == "sampled_property_table"
    assert rep["source_class"] == "derived_interim"
    assert rep["property_pressure_Pa"] == pytest.approx(_P_OUT)
    assert rep["bulk_domain_margin"] == pytest.approx(
        float(mar.coolant_property_margin))
    assert rep["property_pressure_spread"] == pytest.approx(
        float(mar.property_pressure_spread))
    assert rep["wall_viscosity_points_clamped"] == int(
        round(float(mar.mu_wall_clamped_count)))
    assert set(rep["bulk_envelope"]) >= {"rho", "cp", "mu", "k", "w"}
    assert 0.0 <= rep["wall_viscosity_envelope"]["mu"]["fraction_beyond_measured"] <= 1.0
    # Huber et al. 2009 Table 3 (PDF p.4): Tc 677 K, pc 2.21 MPa
    assert rep["pseudo_critical_temperature_K"] == pytest.approx(677.0)
    assert rep["pseudo_critical_pressure_Pa"] == pytest.approx(2.21e6)
    assert rep["jacket_outlet_reduced_temperature"] == pytest.approx(
        float(mar.T_coolant_exit) / 677.0)

    mc = _constant_mission()
    _, mar_c = solve_cooling(g, **_solve_kw(case, mc))
    rep_c = march_property_report(mc, mar_c)
    assert rep_c["status"] == "constant_property_screen"
    assert rep_c["coolant_property_backend"].startswith("constant_screening(")
    assert rep_c["coolant_property_table_sha256"] is None


# --------------------------------------------------------------------------- #
# IBR-54 round 3: SP-125 eq. 4-23 RP-1 correlation (C3-2)                       #
# --------------------------------------------------------------------------- #
# SP-125 sample calculation 4-4 (PDF p.119-120, printed p.110-111), RP-1 tube
# at the throat, inch-pound-second units as printed: mu = 4.16e-5 lb/in-s,
# k = 1.78e-6 Btu/in^2-s-F/in, Cp = 0.5 Btu/lb-F at 600 R; mu_w = 0.416e-5
# lb/in-s at 1000 R; rho = 50.45/1728 lb/in^3; V = 2106/(N d^2 rho) in/s; the
# required h_c = 0.0075 Btu/in^2-s-F and the printed design relation
# eq. (d) N = 62.4 d^-2.25.
_LB, _IN = 0.45359237, 0.0254
_BTU = 1055.05585262            # J (International Table Btu)
_DEG_R = 1.0 / 1.8              # K per degree F/R


def _sp125_case_si(d_in=0.85):
    N = 62.4 * d_in ** -2.25
    rho_in = 50.45 / 1728.0
    G_imp = 2106.0 / (N * d_in ** 2)                 # lb/(in^2 s) = rho V
    return dict(
        G=G_imp * _LB / _IN ** 2,
        D=d_in * _IN,
        mu_b=4.16e-5 * _LB / _IN,
        mu_w=0.416e-5 * _LB / _IN,
        k=1.78e-6 * _BTU / (_IN * _DEG_R),
        cp=0.5 * _BTU / (_LB * _DEG_R),
        rho=rho_in * _LB / _IN ** 3,
    )


def test_sp125_rp1_correlation_exact_formula():
    from lrekit.core.coolants import SP125_EQ4_23_RP1, COOLANT_CORRELATIONS
    from lrekit.optimization.cooling import coolant_side_hc

    assert SP125_EQ4_23_RP1.C1 == 0.0214
    assert SP125_EQ4_23_RP1.pr_exponent == 0.4
    assert SP125_EQ4_23_RP1.wall_exponent == 0.14
    assert COOLANT_CORRELATIONS["sieder_tate_generic"].C1 == 0.027
    G, D, k, cp, mu_b, mu_w = 9000.0, 1.6e-3, 0.11, 2300.0, 6.0e-4, 3.0e-4
    Re = G * D / mu_b
    Pr = mu_b * cp / k
    expected = 0.0214 * Re ** 0.8 * Pr ** 0.4 * (mu_b / mu_w) ** 0.14 * k / D
    got = float(coolant_side_hc(jnp.asarray(G), jnp.asarray(D), k=k, cp=cp,
                                mu_bulk=mu_b, mu_wall=mu_w,
                                correlation_id="sp125_eq4_23_rp1"))
    assert got == pytest.approx(expected, rel=1e-14)


def test_generic_correlation_routes_to_the_audited_primitive_bitwise():
    from lrekit.numerics.jax import thermal as jt
    from lrekit.optimization.cooling import coolant_side_hc

    args = (jnp.asarray(9000.0), jnp.asarray(1.6e-3))
    kw = dict(k=0.11, cp=2300.0, mu_bulk=6.0e-4, mu_wall=3.0e-4)
    assert float(coolant_side_hc(*args, **kw)) == float(jt.sieder_tate_hc(*args, **kw))


def test_sp125_sample_calculation_4_4_arithmetic_in_si():
    """SP-125 p.119-120: at the printed design relation N = 62.4 d^-2.25 the
    RP-1 correlation returns the required h_c = 0.0075 Btu/in^2-s-F.  Done in
    SI through both pipelines' functions (unit-invariance of Re, Pr, Nu)."""
    from lrekit.components.cooling.screens import sieder_tate_coefficient
    from lrekit.optimization.cooling import coolant_side_hc

    c = _sp125_case_si(0.85)
    target = 0.0075 * _BTU / (_IN ** 2 * _DEG_R)     # 22077 W/(m^2 K)
    h_mdo = float(coolant_side_hc(jnp.asarray(c["G"]), jnp.asarray(c["D"]),
                                  k=c["k"], cp=c["cp"], mu_bulk=c["mu_b"],
                                  mu_wall=c["mu_w"],
                                  correlation_id="sp125_eq4_23_rp1"))
    h_trad = float(sieder_tate_coefficient(
        c["G"], c["D"], {"k": c["k"], "cp": c["cp"]}, mu_bulk=c["mu_b"],
        mu_wall=c["mu_w"], correlation="sp125_eq4_23_rp1"))
    assert h_mdo == pytest.approx(h_trad, rel=1e-13)
    # printed coefficients (4220, 115000, 62.4) are 3-figure roundings
    assert h_mdo == pytest.approx(target, rel=1e-3)


def test_mdo_and_traditional_rp1_correlation_parity_at_fixed_state():
    """Same (G, D_h, T_b, T_wc, p) -> same h_c in both pipelines to 1e-12,
    with table properties (bulk at T_b, mu_w at T_wc)."""
    from lrekit.components.cooling.screens import sieder_tate_coefficient
    from lrekit.optimization.coolant_properties import (
        evaluate_coolant_state, load_coolant_table)
    from lrekit.optimization.cooling import coolant_side_hc

    surf = load_coolant_table(coolant="rp1")
    G, D, T_b, T_wc, p = 12000.0, 1.8e-3, 420.0, 640.0, 3.4e6
    st = surf.state(jnp.asarray(T_b), jnp.asarray(p))
    mu_w = surf.mu(jnp.asarray(T_wc), jnp.asarray(p))
    h_mdo = float(coolant_side_hc(jnp.asarray(G), jnp.asarray(D), k=st["k"],
                                  cp=st["cp"], mu_bulk=st["mu"], mu_wall=mu_w,
                                  correlation_id="sp125_eq4_23_rp1"))
    hs_b = evaluate_coolant_state("rp1", T_b, p)
    hs_w = evaluate_coolant_state("rp1", T_wc, p)
    h_trad = float(sieder_tate_coefficient(
        G, D, {"k": float(hs_b["k"]), "cp": float(hs_b["cp"])},
        mu_bulk=float(hs_b["mu"]), mu_wall=float(hs_w["mu"]),
        correlation="sp125_eq4_23_rp1"))
    assert abs(h_mdo - h_trad) <= 1e-12 * abs(h_trad)


def test_rp1_correlation_ad_matches_fd():
    import jax
    from lrekit.optimization.cooling import coolant_side_hc

    def f(v):
        G, D, mu_b, mu_w = v[0], v[1], v[2], v[3]
        return coolant_side_hc(G, D, k=0.11, cp=2300.0, mu_bulk=mu_b,
                               mu_wall=mu_w, correlation_id="sp125_eq4_23_rp1")

    v0 = jnp.asarray([9000.0, 1.6e-3, 6.0e-4, 3.0e-4])
    g = np.asarray(jax.grad(f)(v0))
    for i in range(4):
        h = 1e-6 * float(v0[i])
        e = jnp.zeros(4).at[i].set(h)
        fd = (float(f(v0 + e)) - float(f(v0 - e))) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-7)


def test_correlation_selection_rule():
    from lrekit.optimization.cooling import resolve_coolant_correlation

    m = MissionSpec()
    assert resolve_coolant_correlation(m, table_backed=True) == "sp125_eq4_23_rp1"
    assert resolve_coolant_correlation(m, table_backed=False) == "sieder_tate_generic"
    assert resolve_coolant_correlation(
        m, table_backed=True, requested="sieder_tate_generic") == "sieder_tate_generic"
    with pytest.raises(KeyError):
        resolve_coolant_correlation(m, table_backed=True, requested="nope")


def test_constant_mode_keeps_the_generic_correlation():
    m, g, case = _grid_and_case("constant")
    out = cooling_march(jnp.full((g.r.shape[0],), 800.0), g, **_solve_kw(case, m))
    assert out.coolant_correlation_id == "sieder_tate_generic"
    assert out.coolant_table_backed is False
    # inert validity row and placeholders in constant mode
    assert float(out.coolant_wall_subcritical_margin) == 1.0


# --------------------------------------------------------------------------- #
# IBR-54 round 3: coolant_wall_subcritical (C3-3) and film fields (C3-4)       #
# --------------------------------------------------------------------------- #
def test_coolant_wall_subcritical_margin_definition_and_reference_options():
    import jax.scipy.special as jss
    from lrekit.optimization.cooling import (
        COOLANT_WALL_SMOOTH_MAX_SHARPNESS as beta)

    m, g, case = _grid_and_case("table")
    _, mar = solve_cooling(g, **_solve_kw(case, m))
    surf = coolant_surfaces_for(m)
    T_pc = float(surf.pseudo_critical_temperature(jnp.asarray(_P_OUT)))
    assert float(mar.T_pc_ref) == pytest.approx(T_pc, rel=1e-14)
    T_wc = np.asarray(mar.T_wc)
    env = float(jss.logsumexp(beta * jnp.asarray(T_wc)) / beta)
    assert T_wc.max() <= env <= T_wc.max() + np.log(T_wc.size) / beta
    assert float(mar.coolant_wall_subcritical_margin) == pytest.approx(
        (T_pc - env) / 100.0, rel=1e-12)
    assert float(mar.coolant_wall_Tc_literature_margin) == pytest.approx(
        677.0 - T_wc.max(), rel=1e-12)
    # MissionSpec.coolant_wall_reference = "critical_literature" (the field
    # is read with a "pseudo_critical" default, so a subclass carries it here
    # whether or not MissionSpec declares it yet).
    @dataclasses.dataclass(frozen=True)
    class _LitMission(MissionSpec):
        coolant_wall_reference: str = "critical_literature"

    _, mar_lit = solve_cooling(g, **_solve_kw(case, _LitMission()))
    assert mar_lit.coolant_wall_reference == "critical_literature"
    assert float(mar_lit.T_pc_ref) == 677.0
    assert float(mar_lit.coolant_wall_subcritical_margin) == pytest.approx(
        (677.0 - float(jss.logsumexp(beta * mar_lit.T_wc) / beta)) / 100.0,
        rel=1e-12)

    @dataclasses.dataclass(frozen=True)
    class _BadMission(MissionSpec):
        coolant_wall_reference: str = "boiling_point"

    with pytest.raises(ValueError, match="coolant_wall_reference"):
        cooling_march(mar.T_wc, g, **_solve_kw(case, _BadMission()))


def test_coolant_wall_subcritical_margin_ad_matches_fd():
    """d margin / d (channel width, t_wall, p_ref) through the IFT root."""
    import jax

    m, g, case = _grid_and_case("table")
    kw = _solve_kw(case, m)
    kw.pop("coolant_outlet_pressure")

    def f(v):
        _, mar = solve_cooling(g, channel_width=v[0], t_wall=v[1],
                               coolant_outlet_pressure=v[2], **kw)
        return mar.coolant_wall_subcritical_margin

    v0 = jnp.asarray([m.channel_width, m.t_wall, _P_OUT])
    grad = np.asarray(jax.grad(f)(v0))
    for i in range(3):
        h = 1e-5 * float(v0[i])
        e = jnp.zeros(3).at[i].set(h)
        fd = (float(f(v0 + e)) - float(f(v0 - e))) / (2 * h)
        assert grad[i] == pytest.approx(fd, rel=2e-5, abs=1e-12), i


def test_film_fields_exposed_and_zero_without_film():
    m, g, case = _grid_and_case("table")
    kw = _solve_kw(case, m)
    _, dry = solve_cooling(g, **kw)
    assert np.asarray(dry.eta_film).shape == (g.r.shape[0],)
    assert np.all(np.asarray(dry.eta_film) == 0.0)
    assert float(dry.T_film_in) == m.coolant_temperature
    _, wet = solve_cooling(g, film_frac=jnp.asarray(0.1), **kw)
    eta = np.asarray(wet.eta_film)
    assert eta.max() > 0.0 and np.all((eta >= 0.0) & (eta <= 1.0))
    # T_aw_eff = T_aw - eta (T_aw - T_film_in), reconstructed from the fields
    from lrekit.numerics.jax import thermal as jt
    T_aw0 = np.asarray(jt.recovery_temperature(_oracle_station_mach(g), case["gamma"],
                                               case["Tc"], _GAS["gas_Pr"]))
    np.testing.assert_allclose(
        np.asarray(wet.T_aw), T_aw0 - eta * (T_aw0 - float(wet.T_film_in)),
        rtol=1e-12)
