"""Opt-in gas-side Bartz derate and gas-coolant heat-transfer option (IBR-32).

Both options are off by default; these tests pin that the default path is
unchanged, the preset values and their blending, input validation, the
gas-coolant formula, the coupled-solve wiring and the JAX twins.

Evidence for the options: tests/experiments/validation/nasa_hotfire/
(Back-Massier-Gier 1965 for the derate, Meyer NASA TM-106985 for the gas form).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lrekit.application.design import CoolingSpec
from lrekit.components.cooling.correlations import (
    BMG1965_AIR_DERATE,
    bartz_derate_factor,
    resolve_bartz_derate,
)
from lrekit.components.cooling.screens import (
    bartz_heat_flux,
    gas_coolant_coefficient,
    regenerative_cooling_analysis,
    resolve_coolant_heat_transfer_model,
)
from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.thermochemistry.propellants import custom_propellant

GAMMA = 1.24
PC = 7.0e6


class _Cool:
    method = "regenerative"
    coolant = "rp1"
    channel_count = 100
    channel_width = 0.0006
    channel_height = 0.0025
    coolant_mass_flow = 12.0
    coolant_cp = 2010.0
    coolant_inlet_temperature = 300.0
    max_wall_temperature = 1200.0
    coolant_density = None
    coolant_viscosity = None
    coolant_conductivity = None


class _Mat:
    conductivity = 350.0
    max_temperature = 1300.0


def _cool(**kw):
    c = _Cool()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


@pytest.fixture(scope="module")
def prop():
    return custom_propellant(gamma=GAMMA, Mw=0.022, Tc=3500.0)


@pytest.fixture(scope="module")
def contour():
    return bell_nozzle_contour(Rt=0.020, epsilon=10.0, gamma=GAMMA, length_pct=80.0)


@pytest.fixture(scope="module")
def heat(contour, prop):
    return bartz_heat_flux(contour, PC, prop, wall_temperature=900.0)


def _regen(contour, prop, heat, cooling, **kw):
    return regenerative_cooling_analysis(
        heat, contour, cooling, _Mat(), 0.0008, prop, PC, n_iter=25, **kw)


# --------------------------------------------------------------------------- #
# Bartz derate                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec", [None, "none", "off", 1.0, {}, {"throat": 1.0}])
def test_no_derate_forms_resolve_to_none(spec):
    assert resolve_bartz_derate(spec) is None


@pytest.mark.parametrize("spec", ["bogus", -1.0, 0.0, float("nan"), 10.0,
                                  {"chamber": 0.5}, {"throat": -0.2}])
def test_invalid_derate_raises(spec):
    with pytest.raises(ValueError):
        resolve_bartz_derate(spec)


def test_default_bartz_unchanged(contour, prop, heat):
    again = bartz_heat_flux(contour, PC, prop, wall_temperature=900.0, derate=None)
    np.testing.assert_array_equal(again["h_g"], heat["h_g"])
    np.testing.assert_array_equal(heat["h_g"], heat["h_g_bartz"])
    np.testing.assert_array_equal(heat["h_g_derate_factor"], 1.0)
    assert heat["gas_side_derate"] is None


def test_uniform_derate_scales_hg_and_q(contour, prop, heat):
    d = bartz_heat_flux(contour, PC, prop, wall_temperature=900.0, derate=0.8)
    np.testing.assert_allclose(d["h_g"], 0.8 * heat["h_g"], rtol=1e-14)
    np.testing.assert_allclose(d["q"], 0.8 * heat["q"], rtol=1e-14)
    np.testing.assert_array_equal(d["h_g_bartz"], heat["h_g"])
    assert d["gas_side_derate"]["model"] == "user_uniform"
    assert d["gas_side_derate"]["conservatism"] == "NON_CONSERVATIVE"


def test_multiplier_above_one_is_flagged_conservative(contour, prop):
    d = bartz_heat_flux(contour, PC, prop, derate={"convergent": 1.5})
    assert d["gas_side_derate"]["conservatism"] == "CONSERVATIVE_OR_NEUTRAL"


def test_preset_values_and_blend():
    ar = np.array([1.0, 1.08, 1.155, 1.23, 3.0, 1.0, 1.08, 1.135, 1.19, 2.0, 5.0])
    sup = np.array([False] * 5 + [True] * 6)
    f, info = bartz_derate_factor("bmg1965_air", ar, sup)
    t, c, d = (BMG1965_AIR_DERATE[k] for k in ("throat", "convergent", "divergent"))
    np.testing.assert_allclose(f[[0, 1, 5, 6]], t)
    np.testing.assert_allclose(f[2], 0.5 * (t + c))
    np.testing.assert_allclose(f[[3, 4]], c)
    np.testing.assert_allclose(f[7], 0.5 * (t + d))
    np.testing.assert_allclose(f[[8, 9, 10]], d)
    assert info["stations_outside_fitted_area_ratio_range"] == 1   # A/A* 5 > 2.41
    # Values pinned to the IBR-32 BMG fit (1 / (1 + section bias)).
    assert BMG1965_AIR_DERATE == {"convergent": 0.727, "throat": 0.571, "divergent": 0.639}


def test_preset_along_contour_is_continuous(contour, prop):
    d = bartz_heat_flux(contour, PC, prop, derate="bmg1965_air")
    f = d["h_g_derate_factor"]
    assert f.min() == pytest.approx(BMG1965_AIR_DERATE["throat"])
    assert np.max(np.abs(np.diff(f))) < 0.05
    y = np.asarray(contour["y"])
    throat = int(np.argmin(np.abs(y - contour["Rt"])))
    assert f[throat] == pytest.approx(BMG1965_AIR_DERATE["throat"])


def test_regen_derate_lowers_wall_temperature_and_warns(contour, prop, heat):
    base = _regen(contour, prop, heat, _cool())
    der = _regen(contour, prop, heat, _cool(bartz_derate="bmg1965_air"))
    assert base["gas_side_derate"] is None
    assert der["gas_side_derate"]["model"] == "bmg1965_air"
    assert np.max(der["gas_side_wall_temperature"]) < np.max(base["gas_side_wall_temperature"])
    assert any("non-conservative" in w for w in der["warnings"])
    assert not any("non-conservative" in w for w in base["warnings"])


# --------------------------------------------------------------------------- #
# Gas-coolant correlation                                                      #
# --------------------------------------------------------------------------- #
_PROPS = {"k": 0.03, "cp": 1100.0}


def _hand(G, D, mu, Tb, Tw, n, props=_PROPS):
    Re = G * D / mu
    Pr = mu * props["cp"] / props["k"]
    return 0.023 * Re ** 0.8 * Pr ** 0.4 * (Tw / Tb) ** (-n) * props["k"] / D


def test_model_names():
    assert resolve_coolant_heat_transfer_model(None) == "sieder_tate"
    assert resolve_coolant_heat_transfer_model(" Gas_Meyer1995 ") == "gas_meyer1995"
    with pytest.raises(ValueError):
        resolve_coolant_heat_transfer_model("gnielinski")
    with pytest.raises(ValueError):
        gas_coolant_coefficient(1.0, 1e-3, _PROPS, mu_bulk=1e-5, T_bulk=1, T_wall=1,
                                model="sieder_tate")


def test_meyer_form_matches_hand_value():
    G, D, mu, Tb, Tw = 900.0, 4e-3, 1.9e-5, 300.0, 540.0
    h = gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu, T_bulk=Tb, T_wall=Tw,
                                model="gas_meyer1995")
    assert float(h) == pytest.approx(_hand(G, D, mu, Tb, Tw, 0.3), rel=1e-12)
    db = gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu, T_bulk=Tb, T_wall=Tw,
                                 model="dittus_boelter")
    assert float(db) == pytest.approx(_hand(G, D, mu, Tb, Tw, 0.0), rel=1e-12)
    assert float(h) < float(db)          # hot wall lowers gas Nu


def test_taylor_entrance_term():
    G, D, mu, Tb, Tw = 900.0, 4e-3, 1.9e-5, 300.0, 600.0
    far = gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu, T_bulk=Tb, T_wall=Tw,
                                  model="gas_taylor", x_over_D=1e9)
    assert float(far) == pytest.approx(_hand(G, D, mu, Tb, Tw, 0.57), rel=1e-6)
    near = gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu, T_bulk=Tb, T_wall=Tw,
                                   model="gas_taylor", x_over_D=0.1)
    assert float(near) == pytest.approx(_hand(G, D, mu, Tb, Tw, 0.57 - 1.59 / 2.0), rel=1e-12)
    with pytest.raises(ValueError):
        gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu, T_bulk=Tb, T_wall=Tw,
                                model="gas_taylor")


def test_gas_laminar_branch_matches_sieder_tate_branch():
    h = gas_coolant_coefficient(1.0, 1e-3, _PROPS, mu_bulk=1e-3, T_bulk=300, T_wall=500,
                                model="gas_meyer1995", rectangular_aspect_ratio=1.0)
    assert float(h) == pytest.approx(3.6079 * _PROPS["k"] / 1e-3, rel=1e-3)


def test_regen_default_reports_sieder_tate(contour, prop, heat):
    r = _regen(contour, prop, heat, _cool())
    assert r["coolant_heat_transfer_model"] == "sieder_tate"
    assert r["coolant_heat_transfer_correlation"].startswith("sieder_tate")


def test_regen_gas_model_with_nitrogen(contour, prop, heat):
    pytest.importorskip("CoolProp")
    common = dict(coolant="nitrogen", coolant_mass_flow=1.5, coolant_cp=None,
                  coolant_inlet_temperature=280.0, coolant_outlet_pressure=8.0e6)
    st = _regen(contour, prop, heat, _cool(**common), pressure_drop=False)
    gm = _regen(contour, prop, heat, _cool(coolant_heat_transfer_model="gas_meyer1995", **common),
                pressure_drop=False)
    tl = _regen(contour, prop, heat, _cool(coolant_heat_transfer_model="gas_taylor", **common),
                pressure_drop=False)
    assert gm["coolant_property_backend"] == "CoolProp_HEOS"
    assert gm["coolant_heat_transfer_model"] == "gas_meyer1995"
    for r in (st, gm, tl):
        assert np.all(np.isfinite(r["gas_side_wall_temperature"]))
    # Sieder-Tate over-predicts gas h_c (Meyer comparison): the gas form gives
    # a lower film coefficient and a hotter wall on the same inputs.
    assert np.median(gm["h_c_film"] / st["h_c_film"]) < 0.95
    assert np.max(gm["gas_side_wall_temperature"]) > np.max(st["gas_side_wall_temperature"])
    assert any("gas/supercritical correlation" in w for w in gm["warnings"])


# --------------------------------------------------------------------------- #
# Spec defaults, validation and JAX twins                                      #
# --------------------------------------------------------------------------- #
def test_cooling_spec_defaults_keep_old_behaviour():
    spec = CoolingSpec()
    assert spec.bartz_derate is None
    assert spec.coolant_heat_transfer_model == "sieder_tate"


def test_jax_twins_match_numpy(contour, prop):
    jt = pytest.importorskip("lrekit.numerics.jax.thermal")
    from lrekit.components.cooling.screens import (
        bartz_heat_transfer_coefficient,
        gas_transport_properties,
    )
    cp, Pr, mu = gas_transport_properties(prop)
    kw = dict(Dt=0.04, Pc=PC, c_star=float(prop.c_star), cp=cp, Pr=Pr, mu=mu,
              gamma=GAMMA, Tc=3500.0, wall_temperature=800.0,
              throat_curvature_radius=0.015)
    ref = 0.571 * float(bartz_heat_transfer_coefficient(1.0, 1.0, **kw))
    assert float(jt.bartz_hg(1.0, 1.0, hg_multiplier=0.571, **kw)) == pytest.approx(ref, rel=1e-12)
    G, D, mu_b, Tb, Tw = 900.0, 4e-3, 1.9e-5, 300.0, 540.0
    h_np = float(gas_coolant_coefficient(G, D, _PROPS, mu_bulk=mu_b, T_bulk=Tb, T_wall=Tw))
    h_jx = float(jt.gas_coolant_hc(G, D, k=_PROPS["k"], cp=_PROPS["cp"], mu_bulk=mu_b,
                                   T_bulk=Tb, T_wall=Tw))
    assert h_jx == pytest.approx(h_np, rel=1e-12)
    assert math.isfinite(h_jx)
