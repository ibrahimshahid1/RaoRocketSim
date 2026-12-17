"""
tests/test_mdo_propellants.py — propellant as a first-class MDO input.

Pins that the MDO is a *design tool*, not a single-engine script: the chamber
gases, L*, densities, coolant properties and the coolant wall limit all follow
the selected propellant combination, and hydrogen correctly carries **no**
coking limit (no carbon) so the gas-side material limit governs instead.
"""

from __future__ import annotations

import pytest

import lrekit.numerics.jax  # noqa: F401  -- float64

from lrekit.optimization.schema import MissionSpec
from lrekit.optimization.propellants import get_propellant, available, PROPELLANTS


def test_table_covers_the_repo_propellants():
    names = available()
    for expect in ("lox/rp-1", "lox/lch4", "lox/lh2", "n2o4/mmh"):
        assert expect in names
    # aliases resolve
    assert get_propellant("kerolox").name == "LOX/RP-1"
    assert get_propellant("hydrolox").name == "LOX/LH2"
    assert get_propellant("METHALOX").name == "LOX/LCH4"
    with pytest.raises(KeyError):
        get_propellant("unobtainium/handwavium")


def test_lstar_matches_sp125_table_4_1():
    """L* values come from SP-125 Table 4-1 (in inches, converted)."""
    inch = 0.0254
    assert get_propellant("lox/rp-1").l_star == pytest.approx(45.0 * inch)
    # SP-125: LOX/LH2 30-40 in (LH2 injection); N2O4/hydrazine-base 30-35 in
    assert 30 * inch <= get_propellant("lox/lh2").l_star <= 40 * inch
    assert 30 * inch <= get_propellant("n2o4/mmh").l_star <= 35 * inch


def test_coolant_wall_limits_follow_sp8087():
    """SP-8087: RP-1 850 °F (728 K); hydrazine family / alcohols 600 °F (589 K);
    hydrogen cannot coke at all."""
    assert get_propellant("lox/rp-1").coolant_wall_limit_K == pytest.approx(728.0)
    assert get_propellant("n2o4/mmh").coolant_wall_limit_K == pytest.approx(589.0)
    assert get_propellant("lox/lh2").coolant_wall_limit_K is None


def test_estimates_are_flagged_not_hidden():
    """Methane and N2O/ethanol post-date SP-125/SP-8087 — their L*/wall limits
    are engineering estimates and must say so."""
    assert get_propellant("lox/lch4").estimated is True
    assert get_propellant("n2o/ethanol").estimated is True
    assert get_propellant("lox/rp-1").estimated is False
    for p in PROPELLANTS.values():
        if p.estimated:
            assert "ESTIMATE" in p.notes.upper()


def test_mission_for_propellant_drives_the_constants():
    """The mission's gases, L*, densities and coolant properties change with
    the selected combination — the whole point of the refactor."""
    rp1 = MissionSpec.for_propellant("lox/rp-1", 13.0e3)
    lh2 = MissionSpec.for_propellant("lox/lh2", 13.0e3)
    assert rp1.propellant_name == "LOX/RP-1"
    assert lh2.propellant_name == "LOX/LH2"
    assert lh2.Tc != rp1.Tc and lh2.gamma != rp1.gamma
    assert lh2.R_gas > rp1.R_gas            # light exhaust ⇒ larger R
    assert lh2.rho_cool < rp1.rho_cool      # LH2 is far less dense
    assert lh2.l_star < rp1.l_star          # SP-125: 35 in vs 45 in


def test_mdo_inputs_and_efficiency_split_match_traditional_propellants():
    """The MDO defaults/factory do not drift from repository performance data."""
    from lrekit.thermochemistry.propellants import get_propellant as get_traditional

    base = MissionSpec()
    traditional = get_traditional("LOX/RP-1")
    assert base.OF == pytest.approx(traditional.OF)
    assert base.R_gas == pytest.approx(traditional.R_gas)
    assert base.Tc == pytest.approx(traditional.Tc)
    assert base.eta_cstar == pytest.approx(traditional.eta_cstar)
    assert base.eta_CF == pytest.approx(traditional.eta_CF)

    for name in ("lox/rp-1", "lox/lch4", "lox/lh2", "n2o4/mmh"):
        mdo = get_propellant(name)
        legacy = get_traditional(mdo.name)
        mission = MissionSpec.for_propellant(name, 13.0e3)
        assert mission.eta_cstar == pytest.approx(legacy.eta_cstar)
        assert mission.eta_CF == pytest.approx(legacy.eta_CF)
        assert mdo.eta_cstar == pytest.approx(legacy.eta_cstar)
        assert mdo.eta_CF == pytest.approx(legacy.eta_CF)


def test_hydrogen_has_no_binding_coking_screen():
    """No carbon ⇒ no coking limit; the screen is set beyond any attainable
    wall temperature so the gas-side material constraint governs."""
    lh2 = MissionSpec.for_propellant("lox/lh2", 13.0e3)
    assert lh2.rp1_coking_wall_temp_K > 5.0e3
    rp1 = MissionSpec.for_propellant("lox/rp-1", 13.0e3)
    assert rp1.rp1_coking_wall_temp_K == pytest.approx(728.0)


def test_film_capacity_is_explicitly_sized_for_sp8087_reserve():
    m = MissionSpec()
    assert m.film_capacity_margin == pytest.approx(2.0)
    assert m.film_system_capacity_fraction == pytest.approx(0.60)


def test_explicit_overrides_win():
    m = MissionSpec.for_propellant("lox/rp-1", 13.0e3, OF=2.9, burn_time=42.0)
    assert m.OF == pytest.approx(2.9)
    assert m.burn_time == pytest.approx(42.0)


def test_efficiencies_and_constant_mode_values_are_sourced_or_labelled():
    """IBR-54 G5: the SP-125 frozen-composition efficiencies where SP-125
    quotes them (PDF pp. 94-95), an explicit "unsourced" label elsewhere, and
    every efficiency multiplies the frozen-chamber ideal."""
    from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K

    rp1 = get_propellant("lox/rp-1")
    assert (rp1.eta_cstar, rp1.eta_CF) == (0.975, 0.98)
    assert "SP-125 PDF p94" in rp1.eta_source and "p95" in rp1.eta_source
    # SP-125 PDF p94 frozen example: Tc 6460 R, M 22.5, gamma 1.222
    assert rp1.gamma == pytest.approx(1.222)
    assert rp1.Tc == pytest.approx(6460.0 / 1.8)
    assert rp1.R_gas == pytest.approx(R_UNIVERSAL_J_KMOL_K / 22.5, rel=1e-12)
    assert rp1.OF_default == pytest.approx(2.27)
    lh2 = get_propellant("lox/lh2")
    assert (lh2.eta_cstar, lh2.eta_CF) == (0.975, 1.01)
    assert "SP-125 PDF p95" in lh2.eta_source
    for name in ("lox/lch4", "n2o4/mmh", "n2o/ethanol"):
        assert get_propellant(name).eta_source == "unsourced screening estimate"
    for p in PROPELLANTS.values():
        assert p.efficiency_baseline == "frozen_chamber"
        assert p.chamber_constants_source != "unspecified"
    m = MissionSpec()
    assert m.efficiency_baseline == "frozen_chamber"
    with pytest.raises(ValueError, match="frozen_chamber"):
        MissionSpec(efficiency_baseline="shifting_equilibrium")


def test_rp1_liquid_constants_are_the_packaged_table_host_values():
    """IBR-54 G3-4: the LOX/RP-1 coolant/fuel liquid constants are a
    generated block evaluated from the packaged RP-1 coolant table; any table
    regeneration (identity or value drift) fails here until regenerated."""
    import lrekit.optimization.propellants as props
    from lrekit.optimization.coolant_properties import (
        evaluate_coolant_state,
        load_coolant_table,
    )

    table = load_coolant_table(coolant="rp1")
    assert props.RP1_COOLANT_TABLE_ID == table.backend_id
    assert props.RP1_COOLANT_TABLE_SHA256 == table.content_sha256
    assert props.RP1_COOLANT_TABLE_ID.endswith(table.content_sha256[:12])

    T, p = props.RP1_COOLANT_REFERENCE_STATE
    assert (T, p) == (300.0, 5.0e6)
    host = evaluate_coolant_state("rp1", T, p, strict=True)
    rp1 = get_propellant("lox/rp-1")
    for attr, key in (("rho_cool", "rho"), ("cp_cool", "cp"),
                      ("k_cool", "k"), ("mu_cool", "mu"),
                      ("coolant_sound_speed", "w")):
        assert getattr(rp1, attr) == pytest.approx(float(host[key]), rel=1e-12)
    Tf, pf = props.RP1_FUEL_REFERENCE_STATE
    assert (Tf, pf) == (300.0, 2.3e6)
    feed = evaluate_coolant_state("rp1", Tf, pf, strict=True)
    assert rp1.rho_fuel == pytest.approx(float(feed["rho"]), rel=1e-12)
    # The screens.py rounded reference values (same table, same state).
    assert rp1.rho_cool == pytest.approx(803.86, abs=5e-3)
    assert rp1.cp_cool == pytest.approx(1991.9, abs=5e-2)
    assert rp1.k_cool == pytest.approx(0.11362, abs=5e-6)
    assert rp1.mu_cool == pytest.approx(1.6252e-3, abs=5e-8)
    assert rp1.coolant_sound_speed == pytest.approx(1320.67, abs=5e-3)


def test_rp1_constant_blocks_are_labelled():
    rp1 = get_propellant("lox/rp-1")
    assert "generated from the packaged RP-1 coolant table" in rp1.coolant_constants_source
    assert "rp1_coolant_interim_v1:7a91940d6013" in rp1.coolant_constants_source
    assert "NOT the Huber 2009 multi-fluid model" in rp1.coolant_constants_source
    assert rp1.film_constants_source == "unsourced screening estimate (owner action)"
    # Values of the unsourced film block are unchanged (labelled, not tuned).
    assert (rp1.film_latent_heat, rp1.cp_cool_vapor, rp1.film_mu_vapor,
            rp1.p_vapor_fuel) == (2.5e5, 2.5e3, 1.0e-5, 3.0e3)
    for name in ("lox/lch4", "lox/lh2", "n2o4/mmh", "n2o/ethanol"):
        p = get_propellant(name)
        assert p.coolant_constants_source == "unsourced screening estimate"
        assert p.film_constants_source == "unsourced screening estimate"
    m = MissionSpec.for_propellant("lox/rp-1", 13.0e3)
    assert m.coolant_constants_source == rp1.coolant_constants_source
    assert m.film_constants_source == rp1.film_constants_source
    assert m.rho_fuel == rp1.rho_fuel and m.rho_cool == rp1.rho_cool
