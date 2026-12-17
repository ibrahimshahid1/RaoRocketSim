"""Traditional-pipeline thermochemistry on the packaged v2 tables (IBR-54, G6/G7).

* constant-gamma mode reads the packaged NASA CEA table at (Pc, O/F);
* a pair with no table, or a point outside the table box, uses the built-in
  labelled constants under a typed source and a warning;
* a failed live RocketCEA solve falls back to the packaged table with the
  typed source ``packaged_cea_table_v2_after_live_cea_failure`` and
  ``cea_available=False``; with no table it raises;
* the pinned MDO chamber state carries the frozen transport and table sha;
* the optional live-CEA re-check reports ok / deviation / unavailable.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("jax")

from lrekit.thermochemistry import live_cea_check  # noqa: E402
from lrekit.thermochemistry.cea import (  # noqa: E402
    SOURCE_BUILT_IN_NO_TABLE,
    SOURCE_BUILT_IN_OUTSIDE_TABLE,
    SOURCE_PACKAGED_AFTER_LIVE_FAILURE,
    SOURCE_PACKAGED_TABLE,
    THERMO_CEA_FROZEN,
    THERMO_CONSTANT_GAMMA,
    THERMO_PINNED_CHAMBER,
    PinnedChamberState,
    resolve_thermochemistry,
    rocketcea_fuel_card,
)
from lrekit.thermochemistry.gas_transport import chamber_gas_transport  # noqa: E402
from lrekit.core.gas_dynamics import characteristic_velocity  # noqa: E402


def test_constant_gamma_mode_reads_the_packaged_table_at_pc_and_of():
    r = resolve_thermochemistry(thermo_mode=THERMO_CONSTANT_GAMMA,
                                propellant_name="LOX/RP-1", Pc=2.176e6,
                                mixture_ratio=2.27)
    p = r.propellant
    assert r.source == SOURCE_PACKAGED_TABLE
    assert abs(p.Tc - 3421.5) <= 0.3
    assert abs(p.gamma - 1.2222) <= 2.0e-4
    assert p.c_star == pytest.approx(characteristic_velocity(p.gamma, p.R_gas, p.Tc),
                                     rel=1e-12)
    assert p.transport_source.startswith(f"{SOURCE_PACKAGED_TABLE}:")
    assert len(p.table_sha256) == 64
    # SP-125 frozen-composition efficiencies (PDF pp. 94-95)
    assert (p.eta_cstar, p.eta_CF) == (0.975, 0.98)
    t = chamber_gas_transport(p)
    assert t.is_estimate is False
    assert t.cp == pytest.approx(p.cp_frozen)
    assert r.chamber_state["cp_frozen"] == pytest.approx(p.cp_frozen)


def test_outside_the_table_box_uses_labelled_constants_with_a_warning():
    r = resolve_thermochemistry(thermo_mode=THERMO_CONSTANT_GAMMA,
                                propellant_name="LOX/RP-1", Pc=20.0e6,
                                mixture_ratio=2.27)
    assert r.source == SOURCE_BUILT_IN_OUTSIDE_TABLE
    assert any("outside the packaged CEA chamber table" in w for w in r.warnings)
    assert r.propellant.gamma == pytest.approx(1.222)


def test_pair_without_a_table_uses_labelled_constants():
    r = resolve_thermochemistry(thermo_mode=THERMO_CONSTANT_GAMMA,
                                propellant_name="N2O/Ethanol", Pc=3.0e6,
                                mixture_ratio=5.5)
    assert r.source == SOURCE_BUILT_IN_NO_TABLE
    assert any("No packaged CEA chamber table" in w for w in r.warnings)


def test_failed_live_cea_falls_back_to_the_packaged_table(monkeypatch):
    monkeypatch.setitem(sys.modules, "rocketcea.cea_obj_w_units", None)
    r = resolve_thermochemistry(thermo_mode=THERMO_CEA_FROZEN,
                                propellant_name="LOX/RP-1", oxidizer="LOX",
                                fuel="RP-1", Pc=3.0e6, mixture_ratio=2.4)
    assert r.source == SOURCE_PACKAGED_AFTER_LIVE_FAILURE
    assert r.cea_available is False
    assert any("Live CEA requested but unavailable" in w for w in r.warnings)
    assert r.propellant.transport_source.startswith(SOURCE_PACKAGED_AFTER_LIVE_FAILURE)
    with pytest.raises(RuntimeError, match="no packaged CEA"):
        resolve_thermochemistry(thermo_mode=THERMO_CEA_FROZEN,
                                propellant_name="N2O/Ethanol", oxidizer="N2O",
                                fuel="Ethanol", Pc=3.0e6, mixture_ratio=5.5)
    with pytest.raises(RuntimeError, match="required"):
        resolve_thermochemistry(thermo_mode=THERMO_CEA_FROZEN,
                                propellant_name="LOX/RP-1", oxidizer="LOX",
                                fuel="RP-1", Pc=3.0e6, mixture_ratio=2.4,
                                require_cea=True)


def test_rp1_uses_the_nasa_rocketcea_card():
    assert rocketcea_fuel_card("RP-1") == "RP1_NASA"
    assert rocketcea_fuel_card("LH2") == "LH2"


def test_pinned_state_carries_transport_and_table_identity():
    g, T, R = 1.2222, 3421.5, 379.4
    pinned = PinnedChamberState(
        gamma=g, Tc=T, R_gas=R, c_star_ideal=characteristic_velocity(g, R, T),
        source="pinned_from_mdo_EngineState:cea_frozen_chamber_v2:abc",
        cp_frozen=2087.5, mu_chamber=1.0477e-4, Pr_frozen=0.6212,
        k_frozen=0.352, transport_source="NASA CEA frozen transport",
        table_sha256="f" * 64,
    )
    assert PinnedChamberState.from_mapping(pinned.as_dict()) == pinned
    r = resolve_thermochemistry(thermo_mode=THERMO_PINNED_CHAMBER,
                                propellant_name="LOX/RP-1", Pc=2.176e6,
                                mixture_ratio=2.27, pinned_chamber_state=pinned)
    p = r.propellant
    assert (p.cp_frozen, p.mu_chamber, p.Pr_frozen) == (2087.5, 1.0477e-4, 0.6212)
    assert p.table_sha256 == "f" * 64
    with pytest.raises(ValueError, match="cp_frozen"):
        PinnedChamberState(gamma=g, Tc=T, R_gas=R,
                           c_star_ideal=characteristic_velocity(g, R, T),
                           source="x", cp_frozen=-1.0)


def test_live_cea_recheck_statuses(monkeypatch):
    table = {"Tc": 3421.5, "MW": 21.912, "gamma_fr": 1.22215, "cp_fr": 2087.5,
             "mu": 1.0477e-4, "k_fr": 0.352, "Pr_fr": 0.6212}

    def fake_ok(key, Pc, OF):
        return dict(table), "3.3.4"

    def fake_off(key, Pc, OF):
        out = dict(table)
        out["Tc"] *= 1.001
        return out, "3.3.4"

    def fake_missing(key, Pc, OF):
        raise ImportError("No module named 'cea'")

    monkeypatch.setattr(live_cea_check, "_solve_with_cea", fake_ok)
    assert live_cea_check.recheck_chamber_state("LOX/RP-1", 2.176e6, 2.27, table).status == "ok"
    monkeypatch.setattr(live_cea_check, "_solve_with_cea", fake_off)
    off = live_cea_check.recheck_chamber_state("LOX/RP-1", 2.176e6, 2.27, table)
    assert off.status == "deviation_exceeds_tolerance"
    assert off.deviations["Tc"] == pytest.approx(1.0 - 1.0 / 1.001, rel=1e-9)
    monkeypatch.setattr(live_cea_check, "_solve_with_cea", fake_missing)
    missing = live_cea_check.recheck_chamber_state("LOX/RP-1", 2.176e6, 2.27, table)
    assert missing.status == "unavailable" and "not installed" in missing.reason
    assert live_cea_check.recheck_chamber_state("N2O/Ethanol", 3e6, 5.5, table).status == "unavailable"


@pytest.mark.parametrize("side", ["live", "table"])
@pytest.mark.parametrize("bad", [None, 0.0, float("nan"), float("inf")])
def test_live_recheck_cannot_pass_on_partial_or_invalid_evidence(monkeypatch, side, bad):
    table = dict.fromkeys(live_cea_check.COMPARED_FIELDS, 1.5)
    live = table.copy()
    changed = live if side == "live" else table
    if bad is None:
        changed.pop("mu")
    else:
        changed["mu"] = bad
    monkeypatch.setattr(live_cea_check, "_solve_with_cea", lambda *args: (live, "3.3.4"))
    report = live_cea_check.recheck_chamber_state("LOX/RP-1", 2.176e6, 2.27, table)
    assert report.status == "unavailable"
    assert "mu" in report.reason


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_inputs_do_not_fall_back_to_screening_constants(bad):
    for pc, of in ((bad, 2.27), (2.176e6, bad)):
        with pytest.raises(ValueError, match="finite and positive"):
            resolve_thermochemistry(thermo_mode=THERMO_CONSTANT_GAMMA,
                                    propellant_name="LOX/RP-1", Pc=pc, mixture_ratio=of)


def _install_fake_rocketcea(monkeypatch, transport):
    """A stub CEA_Obj whose chamber transport call is ``transport``."""

    import types

    from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K

    class FakeCEA:
        def __init__(self, **_kwargs):
            pass

        def get_Chamber_MolWt_gamma(self, Pc, MR):
            return 22.0, 1.21

        def get_Chamber_Cp(self, Pc, MR, eps=40.0, frozen=0):
            return 1.21 * (R_UNIVERSAL_J_KMOL_K / 22.0) / 0.21

        def get_Tcomb(self, Pc, MR):
            return 3600.0

        def get_Chamber_Transport(self, Pc, MR, frozen=0):
            return transport()

    module = types.ModuleType("rocketcea.cea_obj_w_units")
    module.CEA_Obj = FakeCEA
    monkeypatch.setitem(sys.modules, "rocketcea", types.ModuleType("rocketcea"))
    monkeypatch.setitem(sys.modules, "rocketcea.cea_obj_w_units", module)


def _boom():
    raise ValueError("transport table missing for this species set")


@pytest.mark.parametrize("transport, needle", [
    (_boom, "ValueError: transport table missing"),
    (lambda: (float("nan"), 0.8, 0.5, 0.6), "non-finite or non-positive"),
])
def test_failed_live_transport_is_recorded_not_swallowed(monkeypatch, transport, needle):
    """IBR-54 G3-4: the live RocketCEA transport failure text reaches the
    propellant's ``transport_source`` and the resolver warnings; the transport
    fields stay unset so consumers use the labelled SP-125 estimate."""
    from lrekit.thermochemistry.cea import LIVE_TRANSPORT_UNAVAILABLE_PREFIX
    from lrekit.thermochemistry.gas_transport import SOURCE_ESTIMATE

    _install_fake_rocketcea(monkeypatch, transport)
    r = resolve_thermochemistry(thermo_mode=THERMO_CEA_FROZEN,
                                propellant_name="LOX/RP-1", oxidizer="LOX",
                                fuel="RP-1", Pc=3.0e6, mixture_ratio=2.4)
    prop = r.propellant
    assert r.source == "rocketcea" and r.cea_available
    assert prop.transport_source.startswith(LIVE_TRANSPORT_UNAVAILABLE_PREFIX)
    assert needle in prop.transport_source
    assert any(needle in w for w in r.warnings)
    assert prop.cp_frozen is None and prop.mu_chamber is None
    assert chamber_gas_transport(prop).source == SOURCE_ESTIMATE


def test_successful_live_transport_is_labelled_live(monkeypatch):
    _install_fake_rocketcea(monkeypatch, lambda: (2000.0, 0.9, 0.5, 0.6))
    r = resolve_thermochemistry(thermo_mode=THERMO_CEA_FROZEN,
                                propellant_name="LOX/RP-1", oxidizer="LOX",
                                fuel="RP-1", Pc=3.0e6, mixture_ratio=2.4)
    assert r.propellant.transport_source.startswith("rocketcea live frozen transport")
    assert r.propellant.mu_chamber == pytest.approx(0.9e-4)
    assert not any("transport failed" in w for w in r.warnings)
