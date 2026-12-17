"""IBR-54 round 3: traditional regen -- SP-125 RP-1 correlation, coolant-wall
validity report, and the fuel-film effectiveness profile (C3-2/C3-3/C3-4).

* Table-backed RP-1 uses NASA SP-125 eq. 4-23 with C1 = 0.0214, Pr^0.4
  (PDF p.115, p.119); the generic Sieder-Tate form stays an explicit A/B key
  and the constant-property screen keeps it by default.
* ``CoolingSpec.film_effectiveness_profile`` (optional mapping) lowers the
  driving temperature T_aw_eff = T_aw - eta (T_aw - T_film_in) on every pass,
  with a strict schema; absent, results are unchanged.
"""
from __future__ import annotations

import numpy as np
import pytest

from lrekit.components.cooling.screens import (
    FILM_PROFILE_UPSTREAM_TOLERANCE_M,
    bartz_heat_flux,
    film_effectiveness_on_contour,
    parse_film_effectiveness_profile,
    regenerative_cooling_analysis,
    resolve_liquid_coolant_correlation,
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
    coolant_cp = None           # no constant overrides -> packaged RP-1 table
    coolant_inlet_temperature = 300.0
    max_wall_temperature = 1200.0
    coolant_density = None
    coolant_viscosity = None
    coolant_conductivity = None
    fuel_film_mass_flow = 0.0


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
    # x from -21.2 mm (convergent start) to +130 mm, throat at x = 0
    return bell_nozzle_contour(Rt=0.020, epsilon=10.0, gamma=GAMMA, length_pct=80.0)


@pytest.fixture(scope="module")
def heat(contour, prop):
    return bartz_heat_flux(contour, PC, prop, wall_temperature=900.0)


def _regen(contour, prop, heat, cooling, **kw):
    return regenerative_cooling_analysis(
        heat, contour, cooling, _Mat(), 0.0008, prop, PC, n_iter=25, **kw)


@pytest.fixture(scope="module")
def base(contour, prop, heat):
    return _regen(contour, prop, heat, _cool())


# --------------------------------------------------------------------------- #
# Correlation selection and reporting (C3-2)                                   #
# --------------------------------------------------------------------------- #
def test_correlation_resolution_rule():
    assert resolve_liquid_coolant_correlation(None, "rp1") == "sp125_eq4_23_rp1"
    assert resolve_liquid_coolant_correlation(
        None, "rp1", table_backed=False) == "sieder_tate_generic"
    assert resolve_liquid_coolant_correlation(None, "methane") == "sieder_tate_generic"
    assert resolve_liquid_coolant_correlation(
        "sieder_tate_generic", "rp1") == "sieder_tate_generic"
    assert resolve_liquid_coolant_correlation("gas_meyer1995", "nitrogen") is None
    with pytest.raises(ValueError, match="RP-1"):
        resolve_liquid_coolant_correlation("sp125_eq4_23_rp1", "ethanol")


def test_table_backed_rp1_defaults_to_sp125_and_records_it(base):
    assert base["coolant_correlation_id"] == "sp125_eq4_23_rp1"
    assert "SP-125" in base["coolant_correlation_citation"]
    assert base["coolant_heat_transfer_model"] == "sieder_tate"
    assert not any("gas/supercritical correlation" in w for w in base["warnings"])


def test_generic_ab_option_and_direction(contour, prop, heat, base):
    """The generic 0.027 Pr^(1/3) form is a few percent hotter-side optimistic
    for RP-1 (Pr ~ 5-20: 0.0214 Pr^0.4 < 0.027 Pr^(1/3)), so the SP-125
    default gives a lower h_c and a hotter coolant-side wall."""
    gen = _regen(contour, prop, heat,
                 _cool(coolant_heat_transfer_model="sieder_tate_generic"))
    assert gen["coolant_correlation_id"] == "sieder_tate_generic"
    assert np.median(base["h_c_film"] / gen["h_c_film"]) < 1.0
    assert (np.max(base["coolant_side_wall_temperature"])
            > np.max(gen["coolant_side_wall_temperature"]))


def test_constant_property_screen_keeps_generic(contour, prop, heat):
    r = _regen(contour, prop, heat, _cool(coolant_property_backend="constant",
                                          coolant_cp=2010.0))
    assert r["coolant_correlation_id"] == "sieder_tate_generic"


# --------------------------------------------------------------------------- #
# Film-effectiveness profile (C3-4)                                            #
# --------------------------------------------------------------------------- #
def _profile(**kw):
    p = {"x_from_throat_m": (-0.0215, -0.01, 0.0, 0.01, 0.02),
         "eta": (0.6, 0.5, 0.35, 0.15, 0.05),
         "film_inlet_temperature_K": 300.0,
         "source": "test: synthetic decay"}
    p.update(kw)
    return p


_BAD_PROFILES = [
    "not a mapping",
    {"eta": (0.1, 0.2)},                              # missing keys
    _profile(x_from_throat_m=(0.0, 0.0, 0.1, 0.2, 0.3)),  # not increasing
    _profile(x_from_throat_m=(0.0,), eta=(0.1,)),     # < 2 points
    _profile(eta=(0.6, 0.5, 0.35, 0.15)),             # length mismatch
    _profile(eta=(0.6, 0.5, 1.2, 0.15, 0.05)),        # eta > 1
    _profile(eta=(0.6, 0.5, -0.1, 0.15, 0.05)),       # eta < 0
    _profile(eta=(0.6, 0.5, float("nan"), 0.15, 0.05)),
    _profile(film_inlet_temperature_K=0.0),
    _profile(film_inlet_temperature_K=float("nan")),
    _profile(source=""),
    _profile(source=None),
]


@pytest.mark.parametrize("bad", _BAD_PROFILES)
def test_profile_schema_violations_raise(bad):
    with pytest.raises(ValueError):
        parse_film_effectiveness_profile(bad)


def test_profile_interpolation_rules():
    prof = parse_film_effectiveness_profile(_profile())
    x = np.array([-0.0215 - 0.5e-3, -0.0215, -0.005, 0.015, 0.02, 0.0201, 0.1])
    eta = film_effectiveness_on_contour(prof, x)
    np.testing.assert_allclose(eta, [0.6, 0.6, 0.425, 0.10, 0.05, 0.0, 0.0])
    with pytest.raises(ValueError, match="upstream"):
        film_effectiveness_on_contour(
            prof, np.array([-0.0215 - FILM_PROFILE_UPSTREAM_TOLERANCE_M - 1e-4, 0.0]))


def test_profile_requires_film_flow_and_coverage(contour, prop, heat):
    with pytest.raises(ValueError, match="fuel_film_mass_flow"):
        _regen(contour, prop, heat, _cool(film_effectiveness_profile=_profile()))
    late = _profile(x_from_throat_m=(-0.015, -0.01, 0.0, 0.01, 0.02))
    with pytest.raises(ValueError, match="upstream"):
        _regen(contour, prop, heat, _cool(film_effectiveness_profile=late,
                                          fuel_film_mass_flow=0.5))


def test_no_profile_is_unchanged(contour, prop, heat, base):
    again = _regen(contour, prop, heat, _cool(film_effectiveness_profile=None))
    assert base["film_effectiveness_applied"] is False
    assert base["film_effectiveness_source"] is None
    assert np.all(base["film_effectiveness"] == 0.0)
    for key in ("gas_side_wall_temperature", "coolant_side_wall_temperature",
                "coolant_temperature", "q"):
        np.testing.assert_array_equal(again[key], base[key])


def test_profile_lowers_driving_temperature_and_wall(contour, prop, heat, base):
    r = _regen(contour, prop, heat, _cool(film_effectiveness_profile=_profile(),
                                          fuel_film_mass_flow=0.5))
    assert r["film_effectiveness_applied"] is True
    assert r["film_effectiveness_source"] == "test: synthetic decay"
    x = np.asarray(contour["x"])
    y = np.asarray(contour["y"])
    x_thr = x[int(np.argmin(np.abs(y - contour["Rt"])))]
    expected = film_effectiveness_on_contour(
        parse_film_effectiveness_profile(_profile()), x - x_thr)
    np.testing.assert_array_equal(r["film_effectiveness"], expected)
    assert r["film_inlet_temperature"] == 300.0
    protected = expected > 0.0
    assert np.all(r["gas_side_wall_temperature"][protected]
                  < base["gas_side_wall_temperature"][protected])
    # unprotected stations change only through the coolant march
    assert np.max(r["gas_side_wall_temperature"]) < np.max(base["gas_side_wall_temperature"])


def test_pinned_mdo_profile_reproduces_mdo_driving_temperature():
    """A profile built from an MDO march (x, eta_film, T_film_in) reproduces
    the MDO T_aw_eff on the MDO stations to 1e-9 (relative) when applied
    with the traditional interpolation + film formula."""
    import jax.numpy as jnp

    from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
    from lrekit.numerics.jax import thermal as jt
    from lrekit.optimization.cooling import solve_cooling
    from lrekit.optimization.grid import build_station_grid
    from lrekit.optimization.schema import MissionSpec
    from lrekit.thermochemistry.gas_transport import estimate_chamber_transport

    tr = estimate_chamber_transport(gamma=1.222, MW_kg_per_kmol=22.5, Tc=6460.0 / 1.8)
    m = MissionSpec()
    g = build_station_grid(jnp.asarray(0.025), jnp.asarray(8.0), m)
    _, mar = solve_cooling(
        g, Pc=jnp.asarray(3.0e6), gamma=jnp.asarray(1.24), Tc=jnp.asarray(3550.0),
        c_star_del=jnp.asarray(1750.0), mdot_cool=jnp.asarray(1.02), mission=m,
        gas_cp=jnp.asarray(tr.cp), gas_Pr=jnp.asarray(tr.Pr),
        gas_mu=jnp.asarray(tr.mu), gas_R=jnp.asarray(R_UNIVERSAL_J_KMOL_K / 22.5),
        film_frac=jnp.asarray(0.1), coolant_outlet_pressure=jnp.asarray(3.6e6))
    x = np.asarray(g.x)
    eta = np.asarray(mar.eta_film)
    keep = np.r_[True, np.diff(x) > 0.0]        # profile x must be strictly increasing
    prof = parse_film_effectiveness_profile({
        "x_from_throat_m": tuple(x[keep]), "eta": tuple(eta[keep]),
        "film_inlet_temperature_K": float(mar.T_film_in),
        "source": "MDO cooling march (test)"})
    eta_trad = film_effectiveness_on_contour(prof, x)
    np.testing.assert_allclose(eta_trad, eta, rtol=0, atol=1e-12)
    T_aw0 = np.asarray(jt.recovery_temperature(g.mach, 1.24, 3550.0, tr.Pr))
    T_aw_eff = T_aw0 - eta_trad * (T_aw0 - prof["film_inlet_temperature_K"])
    np.testing.assert_allclose(T_aw_eff, np.asarray(mar.T_aw), rtol=1e-9)


# --------------------------------------------------------------------------- #
# Coolant-wall validity report (C3-3, traditional side: report-only)           #
# --------------------------------------------------------------------------- #
def test_sp125_eq4_25_formula():
    from lrekit.components.cooling.screens import sp125_eq4_25_vapor_film_hc

    G, D, cp, mu, k, Tb, Tw = 12000.0, 1.8e-3, 2600.0, 3.0e-4, 0.09, 450.0, 720.0
    Pr = mu * cp / k
    expected = 0.029 * cp * mu ** 0.2 / Pr ** (2 / 3) * G ** 0.8 / D ** 0.2 * (Tb / Tw) ** 0.55
    assert float(sp125_eq4_25_vapor_film_hc(G, D, cp=cp, mu=mu, k=k, T_bulk=Tb,
                                            T_wall=Tw)) == pytest.approx(expected, rel=1e-14)


def test_regen_reports_coolant_wall_validity(base):
    rep = base["coolant_wall_validity"]
    assert rep["evaluated"] is True and rep["reference"] == "pseudo_critical"
    assert rep["critical_temperature_literature"] == 677.0
    T_ref = np.asarray(rep["reference_temperature"])
    T_wc = np.asarray(base["coolant_side_wall_temperature"])
    assert rep["margin_min_K"] == pytest.approx(float(np.min(T_ref - T_wc)))
    above = np.asarray(rep["stations_above_reference"])
    if above.size:
        assert rep["sp125_eq4_25_over_eq4_23_hc_ratio"].shape == above.shape
    else:
        assert rep["sp125_eq4_25_over_eq4_23_hc_ratio"] is None


def test_validity_report_flags_hot_stations_and_ratio():
    from lrekit.components.cooling.screens import coolant_wall_validity_report

    T_c = np.array([350.0, 420.0, 480.0])
    T_w = np.array([600.0, 760.0, 700.0])
    rep = coolant_wall_validity_report(
        "rp1", T_coolant=T_c, T_wall=T_w, pressure=3.57e6, mass_flux=12000.0,
        D_h=1.8e-3, h_c_used=np.array([2.0e4, 2.0e4, 2.0e4]))
    # T_pc(3.57 MPa) ~ 721.8 K: only the 760 K station is above it
    assert list(rep["stations_above_reference"]) == [1]
    assert rep["sp125_eq4_25_over_eq4_23_hc_ratio"].shape == (1,)
    lit = coolant_wall_validity_report(
        "rp1", T_coolant=T_c, T_wall=T_w, pressure=3.57e6, mass_flux=12000.0,
        D_h=1.8e-3, h_c_used=np.full(3, 2.0e4), reference="critical_literature")
    assert list(lit["stations_above_reference"]) == [1, 2]
    with pytest.raises(ValueError):
        coolant_wall_validity_report("rp1", T_coolant=T_c, T_wall=T_w, pressure=3e6,
                                     mass_flux=1.0, D_h=1.0, h_c_used=T_c,
                                     reference="nope")
    off = coolant_wall_validity_report("rp1", T_coolant=T_c, T_wall=T_w, pressure=3e6,
                                       mass_flux=1.0, D_h=1.0, h_c_used=T_c,
                                       table_backed=False)
    assert off["evaluated"] is False
