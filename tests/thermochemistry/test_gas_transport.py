"""Chamber-gas transport resolver (IBR-54, contract item 5).

Precedence: explicit arguments > the propellant's frozen chamber fields > the
labelled NASA SP-125 eq. 4-15/4-16 estimates (PDF p. 110) with
``is_estimate=True``.  No unlabelled number is ever returned.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
from lrekit.thermochemistry.gas_transport import (
    LBM_PER_IN_S_TO_PA_S,
    SOURCE_ESTIMATE,
    SOURCE_EXPLICIT,
    GasTransport,
    chamber_gas_transport,
    estimate_chamber_transport,
    sp125_prandtl_estimate,
    sp125_viscosity_estimate,
)


def _gas(**extra):
    base = dict(gamma=1.222, Mw=0.0225, Tc=6460.0 / 1.8)
    base.update(extra)
    return SimpleNamespace(**base)


def test_sp125_estimates_reproduce_the_imperial_equations_exactly():
    gamma, M, T_R = 1.222, 22.5, 6460.0
    assert sp125_prandtl_estimate(gamma) == pytest.approx(4 * gamma / (9 * gamma - 5), rel=1e-15)
    mu_imperial = 46.6e-10 * M ** 0.5 * T_R ** 0.6          # lbm/(in s)
    expected = mu_imperial * 0.45359237 / 0.0254
    assert sp125_viscosity_estimate(T_R / 1.8, M) == pytest.approx(expected, rel=1e-13)
    assert LBM_PER_IN_S_TO_PA_S == pytest.approx(17.857967, rel=1e-7)


def test_estimate_path_is_labelled_and_cp_is_the_cpg_identity():
    t = chamber_gas_transport(_gas())
    assert t.is_estimate is True
    assert t.source == SOURCE_ESTIMATE
    R = R_UNIVERSAL_J_KMOL_K / 22.5
    assert t.cp == pytest.approx(1.222 * R / 0.222, rel=1e-14)
    assert t.conductivity == pytest.approx(t.mu * t.cp / t.Pr, rel=1e-15)


def test_prop_fields_beat_the_estimate_and_explicit_beats_both():
    prop = _gas(cp_frozen=2087.5, Pr_frozen=0.6212, mu_chamber=1.0477e-4,
                transport_source="packaged_cea_table_v2:abc")
    t = chamber_gas_transport(prop)
    assert (t.cp, t.Pr, t.mu) == (2087.5, 0.6212, 1.0477e-4)
    assert t.is_estimate is False
    assert t.source == "packaged_cea_table_v2:abc"
    t2 = chamber_gas_transport(prop, cp=2100.0)
    assert t2.cp == 2100.0 and t2.Pr == 0.6212
    assert "cp: " + SOURCE_EXPLICIT in t2.source
    assert t2.is_estimate is False


def test_partial_prop_fields_mix_with_labelled_estimates():
    t = chamber_gas_transport(_gas(cp_frozen=2087.5, transport_source="cea"))
    assert t.cp == 2087.5
    assert t.is_estimate is True
    assert "cp: cea" in t.source and "Pr: estimate" in t.source


def test_r_gas_only_propellant_and_invalid_inputs():
    R = R_UNIVERSAL_J_KMOL_K / 22.5
    t = chamber_gas_transport(SimpleNamespace(gamma=1.222, R_gas=R, Tc=3588.9))
    ref = estimate_chamber_transport(gamma=1.222, MW_kg_per_kmol=22.5, Tc=3588.9)
    assert t.as_tuple() == pytest.approx(ref.as_tuple(), rel=1e-12)
    with pytest.raises(ValueError):
        chamber_gas_transport(_gas(), cp=-1.0)
    with pytest.raises(ValueError):
        estimate_chamber_transport(gamma=1.0, MW_kg_per_kmol=22.5, Tc=3000.0)
    with pytest.raises(ValueError):
        GasTransport(cp=math.nan, Pr=0.6, mu=1e-4, source="x", is_estimate=False)
