"""
Full Bartz (1957) gas-side heat-transfer correlation.

Pins the exact formula (σ factor, the pressure/area/curvature exponents,
the recovery temperature, the SI gas-property estimates) and the
physical behaviour (textbook throat heat-flux magnitude, peak near the
throat, σ and Mach trends).  Refs: Bartz, *Jet Propulsion* 27(1) 1957;
Huzel & Huang, NASA SP-125 §4.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.components.cooling.screens import (
    bartz_heat_flux,
    bartz_heat_transfer_coefficient,
    bartz_sigma,
    combustion_gas_viscosity,
    gas_transport_properties,
    prandtl_number_estimate,
)
from lrekit.thermochemistry.propellants import custom_propellant


GAMMA = 1.24


@pytest.fixture(scope="module")
def prop():
    return custom_propellant(gamma=GAMMA, Mw=0.022, Tc=3500.0)


@pytest.fixture(scope="module")
def contour():
    return bell_nozzle_contour(Rt=0.020, epsilon=10.0, gamma=GAMMA,
                               length_pct=80.0)


# ---------------------------------------------------------------------
#  Gas-property estimates (the documented Bartz defaults).
# ---------------------------------------------------------------------


def test_prandtl_eucken_estimate():
    assert prandtl_number_estimate(GAMMA) == pytest.approx(
        4.0 * GAMMA / (9.0 * GAMMA - 5.0))
    # bounded in (0, 1] for physical gases
    for g in (1.14, 1.2, 1.3, 1.4):
        assert 0.6 < prandtl_number_estimate(g) <= 1.0


def test_cp_from_gamma_and_R(prop):
    cp, Pr, mu = gas_transport_properties(prop)
    assert cp == pytest.approx(GAMMA * prop.R_gas / (GAMMA - 1.0))
    assert Pr == pytest.approx(prandtl_number_estimate(GAMMA))
    assert mu > 0.0


def test_huzel_huang_viscosity_si_magnitude():
    # Combustion gas at 3500 K, ~22 g/mol -> ~7.5e-5 Pa.s
    mu = combustion_gas_viscosity(3500.0, 22.0)
    assert mu == pytest.approx(7.49e-5, rel=0.02)
    # T^0.6 scaling
    assert (combustion_gas_viscosity(7000.0, 22.0)
            / combustion_gas_viscosity(3500.0, 22.0)) == pytest.approx(
        2.0 ** 0.6, rel=1e-6)


def test_property_overrides_are_used(prop):
    cp, Pr, mu = gas_transport_properties(prop, cp=2000.0, Pr=0.7, mu=1e-4)
    assert (cp, Pr, mu) == (2000.0, 0.7, 1e-4)


# ---------------------------------------------------------------------
#  The σ correction factor (exact formula).
# ---------------------------------------------------------------------


def test_sigma_exact_formula_omega_0p6():
    M, Tw, Tc = 1.0, 900.0, 3500.0
    f = 1.0 + 0.5 * (GAMMA - 1.0) * M * M
    base = 0.5 * (Tw / Tc) * f + 0.5
    expected = 1.0 / (base ** (0.8 - 0.6 / 5.0) * f ** (0.6 / 5.0))
    assert float(bartz_sigma(M, GAMMA, Tw, Tc)) == pytest.approx(expected)
    # ω=0.6 gives the classic 0.68 / 0.12 exponents
    assert 0.8 - 0.6 / 5.0 == pytest.approx(0.68)
    assert 0.6 / 5.0 == pytest.approx(0.12)


def test_sigma_decreases_downstream():
    # Higher Mach (further from throat) -> smaller σ.
    s = bartz_sigma(np.array([1.0, 2.0, 3.9]), GAMMA, 900.0, 3500.0)
    assert s[0] > s[1] > s[2]
    assert float(s[0]) == pytest.approx(1.3306, abs=1e-3)


# ---------------------------------------------------------------------
#  The per-station h_g (exponents) and the full distribution.
# ---------------------------------------------------------------------


def test_hg_pressure_exponent_is_0p8(prop):
    cp, Pr, mu = gas_transport_properties(prop)
    kw = dict(Dt=0.04, c_star=prop.c_star, cp=cp, Pr=Pr, mu=mu,
              gamma=GAMMA, Tc=prop.Tc, wall_temperature=900.0,
              throat_curvature_radius=0.00764)
    h1 = float(bartz_heat_transfer_coefficient(1.0, 1.0, Pc=7e6, **kw))
    h2 = float(bartz_heat_transfer_coefficient(1.0, 1.0, Pc=14e6, **kw))
    assert h2 / h1 == pytest.approx(2.0 ** 0.8, rel=1e-9)


def test_hg_area_ratio_exponent_is_0p9(prop):
    cp, Pr, mu = gas_transport_properties(prop)
    kw = dict(Dt=0.04, Pc=7e6, c_star=prop.c_star, cp=cp, Pr=Pr, mu=mu,
              gamma=GAMMA, Tc=prop.Tc, wall_temperature=900.0,
              throat_curvature_radius=0.00764)
    # At the same Mach, h_g ∝ (At/A)^0.9.
    h_full = float(bartz_heat_transfer_coefficient(3.0, 1.0, **kw))
    h_half = float(bartz_heat_transfer_coefficient(3.0, 0.5, **kw))
    assert h_half / h_full == pytest.approx(0.5 ** 0.9, rel=1e-9)


def test_throat_heat_flux_is_textbook_magnitude(contour, prop):
    """A 7 MPa engine should see O(10-100) MW/m² at the throat."""
    hf = bartz_heat_flux(contour, Pc=7.0e6, prop=prop,
                         wall_temperature=900.0)
    assert hf["model"] == "bartz_1957"
    assert 10e6 < hf["throat_q"] < 160e6
    assert 5e3 < hf["throat_h_g"] < 60e3       # W/(m²·K)
    # Peak heat flux sits at/near the throat (within a throat radius).
    assert abs(hf["x_q_max"]) < float(contour["Rt"])


def test_recovery_temperature_uses_cube_root_pr(contour, prop):
    hf = bartz_heat_flux(contour, Pc=7.0e6, prop=prop)
    _, Pr, _ = gas_transport_properties(prop)
    assert hf["recovery_factor"] == pytest.approx(Pr ** (1.0 / 3.0))
    # T_aw below Tc (recovery < 1) and above the wall temperature.
    assert 900.0 < hf["adiabatic_wall_temperature"] < prop.Tc


def test_mach_branch_subsonic_then_supersonic(contour, prop):
    hf = bartz_heat_flux(contour, Pc=7.0e6, prop=prop)
    x = np.asarray(contour["x"])
    y = np.asarray(contour["y"])
    Rt = float(contour["Rt"])
    M = np.asarray(hf["mach"])
    throat_idx = int(np.argmin(np.abs(y - Rt)))
    assert M[throat_idx] == pytest.approx(1.0, abs=0.05)
    assert M[0] < 1.0                           # convergent inlet subsonic
    assert M[-1] > 1.5                           # exit supersonic
    # exit Mach near the isentropic area-ratio value for eps=10
    from lrekit.core.gas_dynamics import mach_from_area_ratio
    assert M[-1] == pytest.approx(
        mach_from_area_ratio(10.0, GAMMA, supersonic=True), rel=0.05)


def test_backward_compatible_keys_present(contour, prop):
    """The cooling/structural screens read these keys."""
    hf = bartz_heat_flux(contour, Pc=7.0e6, prop=prop)
    for k in ("x", "q", "q_max", "x_q_max", "throat_q",
              "adiabatic_wall_temperature", "model"):
        assert k in hf
    assert np.asarray(hf["q"]).shape == np.asarray(contour["x"]).shape


# ---------------------------------------------------------------------
#  Table transport (IBR-54): the traditional Bartz reads the packaged NASA
#  CEA v2 frozen chamber transport -- the same numbers the MDO uses -- and
#  the SP-125 eq. 4-15/4-16 estimates above are a labelled fallback only.
# ---------------------------------------------------------------------

_PC_TABLE, _OF_TABLE = 2.176e6, 2.27     # IBR-54 audit point (LOX/RP-1)


@pytest.fixture(scope="module")
def table_prop():
    from lrekit.thermochemistry.cea import (
        SOURCE_PACKAGED_TABLE,
        THERMO_CONSTANT_GAMMA,
        resolve_thermochemistry,
    )

    res = resolve_thermochemistry(thermo_mode=THERMO_CONSTANT_GAMMA,
                                  propellant_name="LOX/RP-1", Pc=_PC_TABLE,
                                  mixture_ratio=_OF_TABLE)
    assert res.source == SOURCE_PACKAGED_TABLE
    return res.propellant


@pytest.fixture(scope="module")
def table_contour(table_prop):
    return bell_nozzle_contour(Rt=0.020, epsilon=5.0, gamma=table_prop.gamma,
                               length_pct=80.0)


def test_table_transport_reaches_bartz_labelled_and_matches_the_mdo_h_g(
        table_prop, table_contour):
    """Pipeline parity of the gas side: the traditional numpy Bartz with the
    table transport equals the MDO JAX Bartz with ChamberSurfaces.transport
    at the same point, wall temperature and c* (relative 1e-6; the residual
    is the throat station's discrete area ratio)."""

    import lrekit.numerics.jax  # noqa: F401
    from lrekit.numerics.jax import thermal as jt
    from lrekit.optimization.schema import MissionSpec

    T_wg = 700.0
    hf = bartz_heat_flux(table_contour, _PC_TABLE, table_prop, wall_temperature=T_wg)
    assert hf["gas_transport_is_estimate"] is False
    assert hf["gas_transport_source"].startswith("packaged_cea_table_v2:")
    # CEA 3.3.4 frozen chamber transport at (21.76 bar, O/F 2.27):
    # cp_fr 2087.5 J/(kg K), mu 1.0477e-4 Pa s, Pr_fr 0.621 (IBR-54 scout).
    gas = hf["gas_properties"]
    assert gas["cp"] == pytest.approx(2087.5, rel=2e-3)
    assert gas["mu"] == pytest.approx(1.0477e-4, rel=2e-3)
    assert gas["Pr"] == pytest.approx(0.621, rel=2e-3)

    surfaces = MissionSpec().chamber_surfaces()
    transport = surfaces.transport(_PC_TABLE, _OF_TABLE)
    h_mdo = float(jt.bartz_hg(
        1.0, 1.0, Dt=2.0 * float(table_contour["Rt"]), Pc=_PC_TABLE,
        c_star=table_prop.c_star, cp=transport.cp, Pr=transport.Pr, mu=transport.mu,
        gamma=surfaces.gamma(_PC_TABLE, _OF_TABLE), Tc=surfaces.Tc(_PC_TABLE, _OF_TABLE),
        wall_temperature=T_wg,
        throat_curvature_radius=gas["throat_curvature_radius"]))
    assert hf["throat_h_g"] == pytest.approx(h_mdo, rel=1e-6)


def test_estimate_path_is_flagged_and_reads_low_against_cea_transport(
        table_prop, table_contour):
    """The pre-IBR-54 traditional default (SP-125 eq. 4-15/4-16 estimates)
    gives Pr 0.815 vs the CEA frozen 0.621 and mu ~30 % low, i.e. a throat
    h_g ~21 % below the CEA-transport value at the same gamma/M/Tc.  It is
    kept only as a labelled fallback."""

    est = custom_propellant(gamma=table_prop.gamma, Mw=table_prop.Mw, Tc=table_prop.Tc)
    T_wg = 700.0
    h_table = bartz_heat_flux(table_contour, _PC_TABLE, table_prop,
                              wall_temperature=T_wg)
    h_est = bartz_heat_flux(table_contour, _PC_TABLE, est, wall_temperature=T_wg)
    assert h_est["gas_transport_is_estimate"] is True
    assert h_est["gas_transport_source"].startswith("estimate:")
    assert h_est["gas_properties"]["Pr"] == pytest.approx(
        prandtl_number_estimate(table_prop.gamma))
    ratio = h_est["throat_h_g"] / h_table["throat_h_g"]
    assert 0.75 < ratio < 0.83
