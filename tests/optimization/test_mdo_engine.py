"""
tests/test_mdo_engine.py — Phase-7 coupled whole-engine gate.

Pins the integration milestone: all four blocks solve as one differentiable
evaluation, the §5 hydraulic edge (cooling Δp → pump rise) is genuinely closed,
the η_c* combustion loop is a real (optional) fixed point with a measurable
ablation, and a single gradient flows from x through every block and both IFT
solves and matches finite differences.
"""

from __future__ import annotations

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401  -- float64
import jax
import jax.numpy as jnp

from lrekit.optimization.schema import MissionSpec, DesignVector
from lrekit.optimization.grid import (
    build_station_grid,
    rao_chart_domain_violation,
    rao_wall_angles,
)
from lrekit.optimization.cooling import solve_cooling
from lrekit.optimization.coolant_properties import coolant_surfaces_for
from lrekit.optimization.injector import injector_readouts
from lrekit.optimization.pump import electric_feed
from lrekit.optimization.engine import (
    solve_engine, engine_outputs, ablation_delta, eta_cstar_coupled,
    chamber_surfaces_for,
)


def _chamber_kwargs(m, Pc):
    """Chamber gas inputs exactly as the engine evaluates them (IBR-54): the
    selected chamber surfaces at (Pc, mission O/F) -- gamma_fr, Tc, CPG c*,
    and the frozen transport for Bartz -- instead of MissionSpec constants."""

    s = chamber_surfaces_for(m)
    gas = s.transport(Pc, m.OF)
    return dict(gamma=s.gamma(Pc, m.OF), Tc=s.Tc(Pc, m.OF),
                gas_cp=gas.cp, gas_Pr=gas.Pr, gas_mu=gas.mu,
                gas_R=s.R_gas(Pc, m.OF)), s.c_star_ideal(Pc, m.OF)


def _x():
    return DesignVector(Pc=jnp.asarray(3.0e6), eps=jnp.asarray(8.0),
                        dp_f_frac=jnp.asarray(0.2), dp_o_frac=jnp.asarray(0.2))


def _active(mission, *, Pc=3.0e6, eps=8.0, dp_f_frac=0.2, dp_o_frac=0.2):
    """Explicit active design vector for ``engine_outputs``.

    Equivalent to the retired four-value prefix: the named variables are set
    and every remaining variable keeps its ``DesignVector`` default, but the
    layout is now stated rather than inferred from the array length.
    """
    design = DesignVector(
        Pc=jnp.asarray(Pc), eps=jnp.asarray(eps),
        dp_f_frac=jnp.asarray(dp_f_frac), dp_o_frac=jnp.asarray(dp_o_frac),
        OF=jnp.asarray(mission.OF),
    )
    layout = mission.design_layout()
    return jnp.asarray([getattr(design, name) for name in layout.active_names])


def test_engine_converges_and_reports_constraints():
    m = MissionSpec()
    r = solve_engine(_x(), m)
    assert abs(float(r.thrust_residual)) < 1e-9      # thrust closed
    assert float(r.Rt) > 0 and float(r.mdot) > 0
    assert 150.0 < float(r.Isp) < 400.0              # sane sea-level Isp
    for key in ("separation_margin", "coking_margin_min", "chug_margin_min",
                "pintle_transition_margin", "nss_margin_min",
                "tip_speed_margin_min"):
        assert key in r.constraints


def test_jax_rao_angles_match_repository_linear_chart_between_knots():
    """MDO's differentiable chart path preserves the contour-oracle values."""
    from lrekit.components.nozzle.geometry import lookup_angles

    eps, length_pct = 12.3, 76.4
    tn, te = rao_wall_angles(jnp.asarray(eps), jnp.asarray(length_pct))
    ref_n, ref_e = lookup_angles(eps, length_pct)
    assert float(jnp.rad2deg(tn)) == pytest.approx(ref_n, rel=1e-12)
    assert float(jnp.rad2deg(te)) == pytest.approx(ref_e, rel=1e-12)


@pytest.mark.parametrize(
    ("eps", "length_pct"),
    (
        (4.0, 60.0),
        (4.0, 100.0),
        (50.0, 60.0),
        (50.0, 100.0),
    ),
)
def test_jax_rao_angles_match_all_chart_domain_corners(eps, length_pct):
    from lrekit.components.nozzle.geometry import lookup_angles

    actual = rao_wall_angles(
        jnp.asarray(eps),
        jnp.asarray(length_pct),
    )
    expected = lookup_angles(eps, length_pct)
    assert float(jnp.rad2deg(actual[0])) == pytest.approx(expected[0])
    assert float(jnp.rad2deg(actual[1])) == pytest.approx(expected[1])
    assert np.all(
        np.asarray(rao_chart_domain_violation(eps, length_pct)) <= 0.0
    )


def test_jax_rao_out_of_domain_clipping_is_finite_and_explicitly_infeasible():
    outside = rao_wall_angles(jnp.asarray(3.0), jnp.asarray(55.0))
    clipped = rao_wall_angles(jnp.asarray(4.0), jnp.asarray(60.0))
    assert np.allclose(np.asarray(outside), np.asarray(clipped))

    violation = np.asarray(
        jax.jit(rao_chart_domain_violation)(
            jnp.asarray(3.0),
            jnp.asarray(55.0),
        )
    )
    assert violation == pytest.approx([1.0, -47.0, 5.0, -45.0])
    assert np.max(violation) > 0.0


def test_jax_rao_chart_has_finite_nonzero_interior_design_derivatives():
    def angles(inputs):
        return jnp.stack(rao_wall_angles(inputs[0], inputs[1]))

    jacobian = np.asarray(
        jax.jit(jax.jacrev(angles))(jnp.asarray([12.3, 76.4]))
    )
    assert jacobian.shape == (2, 2)
    assert np.all(np.isfinite(jacobian))
    assert np.all(np.linalg.norm(jacobian, axis=0) > 0.0)


def test_hydraulic_edge_is_closed():
    """Cooling jacket Δp feeds the fuel pump rise (previously a 0 placeholder);
    the fuel rise exceeds the ox rise by exactly the regen Δp."""
    m = MissionSpec()
    r = solve_engine(_x(), m)
    assert float(r.dp_regen) > 0.0
    # dp_rise_fuel = Pc(1+χ_f) + Δp_regen − P_tank_f ; dp_rise_ox has no regen
    expected_fuel = (float(_x().Pc) * 1.2 + float(r.dp_regen) - m.P_tank_fuel)
    assert float(r.dp_rise_fuel) == pytest.approx(expected_fuel, rel=1e-9)
    gap = float(r.dp_rise_fuel) - float(r.dp_rise_ox)
    assert gap == pytest.approx(float(r.dp_regen) + (m.P_tank_ox - m.P_tank_fuel),
                                rel=1e-9)


def test_film_branch_bypasses_regenerative_jacket():
    """The defined MDO architecture sends the film branch around the jacket."""
    m = MissionSpec()
    x = DesignVector(Pc=jnp.asarray(3.0e6), eps=jnp.asarray(8.0),
                     dp_f_frac=jnp.asarray(0.2), dp_o_frac=jnp.asarray(0.2),
                     film_frac=jnp.asarray(0.10))
    r = solve_engine(x, m)
    mdot_f = r.mdot / (1.0 + m.OF)
    mdot_film = mdot_f * x.film_frac
    mdot_regen = m.cooling_fraction * (mdot_f - mdot_film)
    chamber, cstar_ideal = _chamber_kwargs(m, x.Pc)
    grid = build_station_grid(r.Rt, x.eps, m, gamma=chamber["gamma"])
    _, expected = solve_cooling(
        grid, Pc=x.Pc, **chamber,
        c_star_del=r.eta_cstar * cstar_ideal,
        mdot_cool=mdot_regen, mdot_film=mdot_film, mission=m,
        film_frac=x.film_frac,
        coolant_outlet_pressure=x.Pc * (1.0 + x.dp_f_frac),
    )
    assert float(r.cooling.dp_total) == pytest.approx(float(expected.dp_total), rel=1e-9)


def test_nozzle_efficiency_and_separation_reserve_are_explicit():
    m = MissionSpec()
    r = solve_engine(_x(), m)
    assert float(r.Cf) == pytest.approx(float(r.Cf_ideal) * m.eta_CF, rel=1e-12)
    # eps=8 is attached with the configured 20% SP-8120 design reserve.
    assert float(r.constraints["separation_margin"]) > 0.0
    rv = solve_engine(_x(), MissionSpec(Pa=0.0))
    assert np.isfinite(float(rv.constraints["separation_margin"]))
    assert float(rv.constraints["separation_margin"]) > 0.0


def test_integration_parity_with_standalone_blocks():
    """The engine's sub-results equal the blocks called standalone at the
    engine's converged (Rt, mdot) — integration changes no block physics."""
    m = MissionSpec()
    r = solve_engine(_x(), m)
    mdot_f = float(r.mdot) / (1.0 + m.OF)
    mdot_o = float(r.mdot) * m.OF / (1.0 + m.OF)
    chamber, cstar_ideal = _chamber_kwargs(m, _x().Pc)
    grid = build_station_grid(r.Rt, _x().eps, m, gamma=chamber["gamma"])
    _, cool = solve_cooling(grid, Pc=_x().Pc, **chamber,
                            c_star_del=r.eta_cstar * cstar_ideal,
                            mdot_cool=jnp.asarray(m.cooling_fraction * mdot_f),
                            mission=m,
                            coolant_outlet_pressure=_x().Pc * (1.0 + _x().dp_f_frac))
    assert float(cool.dp_total) == pytest.approx(float(r.dp_regen), rel=1e-9)
    # IBR-54 round 3: with the RP-1 table the injector meters fuel at the
    # jacket-outlet density rho(T_coolant_exit, Pc (1 + dp_f_frac)).
    rho_inj = coolant_surfaces_for(m).rho(
        cool.T_coolant_exit, _x().Pc * (1.0 + _x().dp_f_frac))
    assert float(r.diagnostics["injector_fuel_density"]) == pytest.approx(
        float(rho_inj), rel=1e-9)
    inj = injector_readouts(Pc=_x().Pc, chi_f=_x().dp_f_frac, chi_o=_x().dp_o_frac,
                            D_pintle=jnp.asarray(m.pintle_diameter),
                            mdot_fuel=jnp.asarray(mdot_f), mdot_ox=jnp.asarray(mdot_o),
                            mission=m, rho_fuel=rho_inj)
    assert float(inj.momentum_ratio) == pytest.approx(
        float(r.injector.momentum_ratio), rel=1e-9)


def test_end_to_end_differentiable_through_closed_edge():
    """AD of objective mass w.r.t. Pc — Pc → state → cooling → Δp_regen
    → pump → battery — matches central differences (both IFT solves included)."""
    m = MissionSpec()

    def pkg(pc):
        return engine_outputs(_active(m, Pc=pc), m, outputs=("package_mass",))[0]

    x0 = 3.0e6
    ad = float(jax.grad(pkg)(jnp.asarray(x0)))
    h = 1e-6 * x0
    fd = (float(pkg(jnp.asarray(x0 + h))) - float(pkg(jnp.asarray(x0 - h)))) / (2 * h)
    assert ad == pytest.approx(fd, rel=2e-4)
    assert abs(ad) > 0.0                              # the edge actually couples


def test_isp_ad_matches_fd():
    m = MissionSpec()
    fn = lambda e: engine_outputs(_active(m, eps=e), m, outputs=("Isp",))[0]
    ad = float(jax.grad(fn)(jnp.asarray(8.0)))
    h = 1e-6 * 8.0
    fd = (float(fn(jnp.asarray(8.0 + h))) - float(fn(jnp.asarray(8.0 - h)))) / (2 * h)
    assert ad == pytest.approx(fd, rel=1e-4)


def test_eta_cstar_frozen_by_default_and_ablation_measurable():
    m = MissionSpec()
    r_off = solve_engine(_x(), m, couple_eta_cstar=False)
    assert float(r_off.eta_cstar) == pytest.approx(m.eta_cstar, rel=1e-12)
    r_on = solve_engine(_x(), m, couple_eta_cstar=True)
    # coupled η_c* is the self-consistent fixed point of the surrogate at TMR*
    tmr = float(r_on.injector.momentum_ratio)
    assert float(r_on.eta_cstar) == pytest.approx(
        float(eta_cstar_coupled(jnp.asarray(tmr), m)), rel=1e-9)
    # ablation is nonzero and matches the direct Isp difference
    d = float(ablation_delta(_x(), m, "Isp"))
    assert abs(d) > 1e-3
    assert d == pytest.approx(float(r_on.Isp) - float(r_off.Isp), rel=1e-6)


def test_coupled_solve_is_jittable():
    m = MissionSpec()
    xa = _x().to_array()
    f = jax.jit(lambda a: engine_outputs(a, m, outputs=("Isp", "package_mass")))
    out = np.asarray(f(xa))
    ref = np.asarray(engine_outputs(xa, m, outputs=("Isp", "package_mass")))
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- #
# IBR-54 round 3: injector fuel density at the jacket outlet (C3-5)            #
# --------------------------------------------------------------------------- #
def _inj_kw(m, **kw):
    base = dict(Pc=jnp.asarray(3.0e6), chi_f=jnp.asarray(0.2),
                chi_o=jnp.asarray(0.2), D_pintle=jnp.asarray(m.pintle_diameter),
                mdot_fuel=jnp.asarray(1.2), mdot_ox=jnp.asarray(2.9), mission=m)
    base.update(kw)
    return base


def test_injector_readout_with_explicit_fuel_density():
    m = MissionSpec()
    tank = injector_readouts(**_inj_kw(m))
    same = injector_readouts(**_inj_kw(m, rho_fuel=jnp.asarray(m.rho_fuel)))
    for f in ("area_fuel", "v_fuel", "momentum_ratio"):
        assert float(getattr(same, f)) == float(getattr(tank, f))
    rho = 0.85 * m.rho_fuel
    hot = injector_readouts(**_inj_kw(m, rho_fuel=jnp.asarray(rho)))
    # G = Cd sqrt(2 rho dp), v = G / rho: v ~ rho^-1/2, A ~ rho^-1/2
    r = rho / m.rho_fuel
    assert float(hot.dp_fuel) == float(tank.dp_fuel)
    assert float(hot.v_fuel) == pytest.approx(float(tank.v_fuel) * r ** -0.5, rel=1e-12)
    assert float(hot.area_fuel) == pytest.approx(float(tank.area_fuel) * r ** -0.5, rel=1e-12)
    assert float(hot.momentum_ratio) == pytest.approx(
        float(tank.momentum_ratio) * r ** -0.5, rel=1e-12)


def test_injector_rows_ad_matches_fd_in_fuel_density():
    m = MissionSpec()

    def rows(rho):
        o = injector_readouts(**_inj_kw(m, rho_fuel=rho))
        return jnp.stack([o.area_fuel, o.v_fuel, o.momentum_ratio, o.blockage_factor,
                          o.transition_margin])

    r0 = jnp.asarray(0.9 * m.rho_fuel)
    jac = np.asarray(jax.jacfwd(rows)(r0))
    jrev = np.asarray(jax.jacrev(rows)(r0))
    h = 1e-6 * float(r0)
    fd = (np.asarray(rows(r0 + h)) - np.asarray(rows(r0 - h))) / (2 * h)
    np.testing.assert_allclose(jac, fd, rtol=1e-7, atol=1e-14)
    np.testing.assert_allclose(jrev, jac, rtol=1e-12, atol=0)


def test_engine_injector_density_ab_constant_mode_unchanged():
    """Table mode meters fuel at the (hot, lighter) jacket-outlet density:
    v_f and A_f rise, TMR rises, dp_f is unchanged.  Constant mode keeps the
    tank density (diagnostic = mission.rho_fuel)."""
    m = MissionSpec()
    r = solve_engine(_x(), m)
    rho_inj = float(r.diagnostics["injector_fuel_density"])
    assert rho_inj < m.rho_fuel
    assert float(r.injector.dp_fuel) == pytest.approx(0.2 * 3.0e6, rel=1e-12)
    mdot_f = float(r.mdot) / (1.0 + float(r.OF))
    mdot_o = float(r.mdot) - mdot_f
    tank = injector_readouts(Pc=_x().Pc, chi_f=_x().dp_f_frac, chi_o=_x().dp_o_frac,
                             D_pintle=jnp.asarray(m.pintle_diameter),
                             mdot_fuel=jnp.asarray(mdot_f), mdot_ox=jnp.asarray(mdot_o),
                             mission=m)
    assert float(r.injector.v_fuel) > float(tank.v_fuel)
    assert float(r.injector.area_fuel) > float(tank.area_fuel)
    assert float(r.injector.momentum_ratio) > float(tank.momentum_ratio)
    mc = MissionSpec(coolant_property_table="constant")
    rc = solve_engine(_x(), mc)
    assert float(rc.diagnostics["injector_fuel_density"]) == mc.rho_fuel
    assert "coolant_T_pc_ref" not in rc.diagnostics
    assert float(rc.constraints["coolant_wall_subcritical_margin"]) == 1.0


def test_engine_reports_coolant_wall_subcritical_row_and_diagnostics():
    m = MissionSpec()
    r = solve_engine(_x(), m)
    marg = float(r.constraints["coolant_wall_subcritical_margin"])
    T_ref = float(r.diagnostics["coolant_T_pc_ref"])
    assert T_ref == pytest.approx(float(coolant_surfaces_for(m).pseudo_critical_temperature(
        _x().Pc * (1.0 + _x().dp_f_frac))), rel=1e-14)
    assert marg * 100.0 == pytest.approx(
        float(r.diagnostics["coolant_wall_subcritical_margin_K"]), rel=1e-14)
    assert marg * 100.0 <= T_ref - float(jnp.max(r.cooling.T_wc)) + 1e-9
    assert float(r.diagnostics["coolant_wall_Tc_literature_margin"]) == pytest.approx(
        677.0 - float(jnp.max(r.cooling.T_wc)), rel=1e-12)
    assert float(r.diagnostics["coolant_reynolds_min_vs_sieder_tate_range"]) == pytest.approx(
        float(jnp.min(r.cooling.reynolds)) / 1.0e4, rel=1e-14)
    assert r.cooling.coolant_correlation_id == "sp125_eq4_23_rp1"
