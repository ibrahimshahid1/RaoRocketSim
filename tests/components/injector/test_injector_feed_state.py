"""RP-1 injector feed properties come from the packaged coolant table (IBR-54).

The pintle feed resolver used to describe RP-1 with five unsourced constants
(rho 810, mu 1.6e-3, Tcrit 678 K, ...).  It now evaluates the hash-pinned RP-1
coolant table at the feed (T, P), splits liquid-like from dense-gas states at
0.98*T_pc(P) with T_pc derived from the same table, refuses (typed) anything
outside the table box, and lets explicit overrides win.
"""

from __future__ import annotations

import pytest

from lrekit.components.injector.design import (
    InjectorSpec,
    InjectorUnsupportedState,
    PintleGeometrySpec,
    PropellantFeedSpec,
    RP1_PSEUDO_CRITICAL_MARGIN,
    RP1_SCREENING_CONSTANT_LABEL,
    RP1_SCREENING_SURFACE_TENSION_N_M,
    RP1_SCREENING_VAPOR_PRESSURE_PA,
    resolve_feed_state,
    size_pintle_injector,
    uses_rp1_coolant_table,
)
from lrekit.optimization.coolant_properties import (
    evaluate_coolant_state,
    load_coolant_table,
)


@pytest.fixture(scope="module")
def table():
    return load_coolant_table(coolant="rp1")


def _feed(T, P, **overrides):
    return resolve_feed_state(
        PropellantFeedSpec(role="fuel", name="RP-1", inlet_temperature=T,
                           **overrides),
        default_pressure=P,
    )


def test_feed_at_300K_3p4MPa_equals_the_table_host_values(table):
    fs = _feed(300.0, 3.4e6)
    host = evaluate_coolant_state("rp1", 300.0, 3.4e6, strict=True)
    for attr, key in (("density", "rho"), ("viscosity", "mu"),
                      ("cp", "cp"), ("conductivity", "k")):
        assert getattr(fs, attr) == pytest.approx(float(host[key]), rel=1e-12)
    assert fs.phase == "liquid" and fs.liquid_ok and not fs.gas_ok
    assert fs.critical_temperature == pytest.approx(
        float(table.pseudo_critical_temperature_host(3.4e6)), rel=1e-12)
    # Critical pressure is the table metadata value (Huber et al. 2009).
    assert fs.critical_pressure == pytest.approx(table.pseudo_critical_point[1])
    assert table.backend_id in fs.source          # label + sha12
    assert table.label in fs.source


def test_surface_tension_and_vapour_pressure_are_labelled_unsourced():
    fs = _feed(300.0, 3.4e6)
    assert fs.surface_tension == RP1_SCREENING_SURFACE_TENSION_N_M
    assert fs.vapor_pressure == RP1_SCREENING_VAPOR_PRESSURE_PA
    assert RP1_SCREENING_CONSTANT_LABEL == "unsourced screening constant (owner action)"
    assert fs.source.count(RP1_SCREENING_CONSTANT_LABEL) == 2


def test_regen_heated_jacket_outlet_is_liquid_like_below_the_margin(table):
    # The default-job jacket outlet that used to trip the 0.98*678 K literature
    # boundary: T_pc(3.6 MPa) from the table is ~722.6 K, boundary ~708 K.
    T_pc = float(table.pseudo_critical_temperature_host(3.6e6))
    assert 715.0 < T_pc < 730.0
    fs = _feed(669.7, 3.6e6)
    assert fs.phase == "liquid" and fs.liquid_ok
    assert 669.7 < RP1_PSEUDO_CRITICAL_MARGIN * T_pc
    host = evaluate_coolant_state("rp1", 669.7, 3.6e6, strict=True)
    assert fs.density == pytest.approx(float(host["rho"]), rel=1e-12)


def test_above_the_pseudo_critical_margin_is_dense_gas_without_gamma(table):
    T = RP1_PSEUDO_CRITICAL_MARGIN * float(
        table.pseudo_critical_temperature_host(3.6e6)) + 2.0
    fs = _feed(T, 3.6e6)
    assert fs.phase == "supercritical"
    assert not fs.liquid_ok and not fs.gas_ok
    assert "T_pc" in fs.reason and "gamma/R" in fs.reason


def test_supercritical_feed_is_a_typed_refusal_in_sizing(table):
    T = RP1_PSEUDO_CRITICAL_MARGIN * float(
        table.pseudo_critical_temperature_host(8.4e6)) + 5.0
    spec = InjectorSpec(
        type="pintle",
        fuel=PropellantFeedSpec(role="fuel", name="RP-1", inlet_temperature=T),
        oxidizer=PropellantFeedSpec(role="oxidizer", name="LOX"),
        geometry=PintleGeometrySpec(pintle_diameter=0.02, slot_count=24,
                                    radial_stream="fuel"),
    )
    with pytest.raises(InjectorUnsupportedState):
        size_pintle_injector(
            spec, mdot_fuel=0.5, mdot_oxidizer=1.3, Pc=7.0e6,
            mixture_ratio=2.6, chamber_radius=0.034, chamber_length=0.1,
            gamma=1.22, Tc=3500.0, R_gas=370.0)


@pytest.mark.parametrize("P", [2.29e6, 1.8e6, 4.0e5])
def test_below_the_table_floor_is_refused(P):
    with pytest.raises(InjectorUnsupportedState,
                       match="below the coolant table floor.*supply overrides"):
        _feed(298.0, P)


@pytest.mark.parametrize("T", [250.0, 850.0])
def test_outside_the_table_temperature_range_is_refused(T):
    with pytest.raises(InjectorUnsupportedState, match="outside the coolant table"):
        _feed(T, 5.0e6)


def test_full_overrides_win_even_below_the_floor():
    fs = _feed(298.0, 1.8e6, density=810.0, viscosity=1.6e-3,
               surface_tension=0.02, vapor_pressure=2.0e3)
    assert fs.density == 810.0 and fs.viscosity == 1.6e-3
    assert fs.surface_tension == 0.02 and fs.liquid_ok


def test_partial_overrides_win_field_by_field():
    host = evaluate_coolant_state("rp1", 300.0, 3.4e6, strict=True)
    fs = _feed(300.0, 3.4e6, density=799.0, surface_tension=0.025)
    assert fs.density == 799.0
    assert fs.viscosity == pytest.approx(float(host["mu"]), rel=1e-12)
    assert fs.surface_tension == 0.025
    assert "user overrides: density" in fs.source
    assert "user-supplied" in fs.source


def test_caller_provenance_note_keeps_the_table_identity(table):
    fs = resolve_feed_state(
        PropellantFeedSpec(role="fuel", name="RP-1", inlet_temperature=300.0,
                           density=802.0, property_source="MDO parity input"),
        default_pressure=3.4e6,
    )
    assert fs.source.startswith("MDO parity input; resolver: ")
    assert table.backend_id in fs.source


def test_default_inlet_temperature_is_the_documented_storage_state():
    fs = resolve_feed_state(PropellantFeedSpec(role="fuel", name="RP-1"),
                            default_pressure=3.4e6)
    assert fs.temperature == 298.0


def test_only_rp1_names_use_the_table_other_fluids_unchanged():
    assert uses_rp1_coolant_table("RP-1")
    assert uses_rp1_coolant_table("rp1")
    assert uses_rp1_coolant_table("Kerosene")
    assert not uses_rp1_coolant_table("Jet-A")
    jet = resolve_feed_state(
        PropellantFeedSpec(role="fuel", name="Jet-A", inlet_temperature=298.0),
        default_pressure=1.8e6,
    )
    assert jet.density == 810.0           # labelled literature constants
    assert "Jet-A/JP-8 alias" in jet.source
    mmh = resolve_feed_state(PropellantFeedSpec(role="fuel", name="MMH"),
                             default_pressure=8e6)
    assert mmh.density == 874.0
