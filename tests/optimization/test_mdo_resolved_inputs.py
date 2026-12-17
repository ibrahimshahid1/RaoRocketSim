"""The single host-side input contract (remediation item 9).

These gates encode the invariant the contract exists for: one resolved
definition of every convention, consumed by both pipelines, with no field
reconstructible from a default and no quantity re-derived in a second place.
"""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import pytest

from lrekit.optimization.engine import chamber_surfaces_for, solve_engine
from lrekit.optimization.resolved_inputs import (
    RESOLVED_INPUTS_SCHEMA_VERSION,
    ResolvedEngineInputs,
    resolve_engine_inputs,
)
from lrekit.optimization.schema import DesignVector, MissionSpec, default_design_space


def _solved(mission):
    layout = mission.design_layout()
    vals = {v.name: v.ref() for v in default_design_space(mission)}
    x = DesignVector.from_active_array(
        jnp.asarray([vals[n] for n in layout.active_names]),
        layout,
        fixed_of=mission.OF,
    )
    surfaces = chamber_surfaces_for(mission)
    return x, surfaces, solve_engine(x, mission, surfaces=surfaces)


def _resolve(mission, **kw):
    x, surfaces, r = _solved(mission)
    kw.setdefault("effective_of", float(r.OF))
    kw.setdefault("of_source", "mission_nominal")
    kw.setdefault("total_mass_flow", float(r.mdot))
    kw.setdefault("surfaces", surfaces)
    return resolve_engine_inputs(
        x.as_contract_dict(effective_of=r.OF), mission, **kw
    )


def test_contract_is_frozen_and_versioned():
    inputs = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    assert inputs.schema_version == RESOLVED_INPUTS_SCHEMA_VERSION
    with pytest.raises(Exception):
        inputs.target_thrust = 1.0  # type: ignore[misc]


def test_mass_flow_split_is_defined_once_and_uses_the_effective_of():
    """Re-deriving the split in a second place is how the optimum was lost."""
    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    inputs = _resolve(mission, effective_of=2.65, of_source="optimized")
    assert inputs.propellant.mixture_ratio == pytest.approx(2.65)
    assert inputs.propellant.mixture_ratio_source == "optimized"
    assert inputs.fuel_mass_flow == pytest.approx(
        inputs.total_mass_flow / 3.65
    )
    assert inputs.fuel_mass_flow + inputs.oxidizer_mass_flow == pytest.approx(
        inputs.total_mass_flow
    )
    # The mission nominal must not leak back in.
    assert inputs.propellant.mixture_ratio != pytest.approx(float(mission.OF))


def test_regen_and_film_branches_close_to_total_fuel_flow():
    inputs = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    inputs.assert_flow_closure()

    broken = replace(
        inputs,
        thermal=replace(inputs.thermal, film_mass_flow=inputs.thermal.film_mass_flow + 1.0),
    )
    with pytest.raises(ValueError, match="must equal total fuel"):
        broken.assert_flow_closure()


def test_factor_of_safety_is_recoverable_without_double_application():
    from lrekit.core.materials import get_material

    inputs = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    assert inputs.material.liner_yield_strength == pytest.approx(
        get_material("GRCop-84").yield_strength
    )


def test_material_selection_is_carried_and_unresolved_defaults_are_flagged():
    resolved = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    assert resolved.material.liner_name == "GRCop-84"
    assert resolved.material.liner_selection_resolved
    assert "liner_material" not in resolved.unavailable

    unattributed = _resolve(MissionSpec.for_thrust(13.0e3))
    assert unattributed.material.liner_name is None
    assert not unattributed.material.liner_selection_resolved
    assert "liner_material" in unattributed.unavailable


def test_uncatalogued_coolant_identity_is_inferred_but_labelled_as_such():
    """Fuel-as-coolant is the architecture, not a guess at an unknown fluid.

    The inference must still be recorded, so nothing downstream can mistake it
    for a catalog-backed identity. Which wall-side mechanism governs stays
    ``unknown`` separately, through the constraint manifest.

    ``solve_engine`` rejects an uncatalogued propellant outright, so the
    resolver is exercised directly here: it is the layer that would have to
    stay honest once a registered custom propellant becomes reachable.
    """
    good = MissionSpec.for_material("GRCop-84", 13.0e3)
    x, surfaces, r = _solved(good)
    mission = replace(good, propellant_name="LOX/Unobtainium")

    inputs = resolve_engine_inputs(
        x.as_contract_dict(effective_of=r.OF),
        mission,
        effective_of=float(r.OF),
        of_source="mission_nominal",
        total_mass_flow=float(r.mdot),
        surfaces=surfaces,
    )
    assert inputs.propellant.oxidizer == "LOX"
    assert inputs.propellant.fuel == "Unobtainium"
    assert inputs.propellant.coolant == "Unobtainium"
    assert "coolant_identity" in inputs.unavailable
    assert inputs.model_identities["coolant_identity_basis"] == (
        "inferred_from_regenerative_architecture"
    )

    catalogued = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    assert catalogued.propellant.coolant == "RP-1"
    assert catalogued.model_identities["coolant_identity_basis"] == "catalog"
    assert "coolant_identity" not in catalogued.unavailable


def test_efficiency_convention_is_stated_once():
    inputs = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    perf = inputs.performance
    assert perf.eta_Isp == pytest.approx(perf.eta_cstar_effective * perf.eta_CF)
    assert perf.delivered_convention == "eta_cstar_times_eta_CF"


def test_digest_is_content_addressed_and_changes_with_a_real_input_change():
    a = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    b = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    c = _resolve(MissionSpec.for_material("NARloy-Z", 13.0e3))
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()


def test_property_table_identity_is_carried_for_parity_proof():
    inputs = _resolve(MissionSpec.for_material("GRCop-84", 13.0e3))
    assert inputs.model_identities["property_table_sha256"]
    assert inputs.model_identities["contour_provider"]


@pytest.mark.parametrize("selector", ["constant", "catalog"])
def test_resolved_thermochemistry_identity_uses_selector_semantics(selector):
    from pathlib import Path

    mission = MissionSpec(cea_table_path=Path(selector))
    design = {spec.name: spec.ref() for spec in default_design_space(mission)}
    inputs = resolve_engine_inputs(
        design, mission, effective_of=mission.OF, of_source="mission_nominal",
        total_mass_flow=1.0, surfaces=mission.chamber_surfaces(),
    )
    expected = "mdo_constant_property" if selector == "constant" else "mdo_cea_surface"
    assert inputs.model_identities["thermochemistry"] == expected


def test_postsolve_contour_evidence_is_content_addressed_and_cannot_orphan():
    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    policy = {
        "policy_id": "top-vs-variational-screening-tolerances-v1",
        "max_radius_error_over_rt": 0.05,
        "rms_radius_error_over_rt": 0.02,
        "relative_divergent_length_error": 0.02,
        "relative_thrust_coefficient_error": 0.03,
    }
    inputs = _resolve(
        mission,
        postsolve_contour_validator_id="top_vs_rao_variational_postsolve_v1",
        rao_convergence_domain_sha256="a" * 64,
        contour_comparison_policy=policy,
    )

    assert inputs.model_identities["postsolve_contour_validator"] == (
        "top_vs_rao_variational_postsolve_v1"
    )
    assert inputs.model_identities["rao_convergence_domain_sha256"] == "a" * 64
    assert inputs.model_identities["contour_comparison_policy"] == policy

    with pytest.raises(ValueError, match="require a selected"):
        _resolve(
            mission,
            rao_convergence_domain_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="SHA-256"):
        _resolve(
            mission,
            postsolve_contour_validator_id="top_vs_rao_variational_postsolve_v1",
            rao_convergence_domain_sha256="not-a-hash",
            contour_comparison_policy=policy,
        )


@pytest.mark.parametrize("liner", ["GRCop-84", "NARloy-Z", "CuCrZr"])
def test_traditional_bridge_carries_exactly_the_resolved_conventions(liner):
    """Anti-drift gate for remediation item 9.

    Note what this does and does not prove now that the switch is done.
    ``to_design_input`` *consumes* the contract, so for a correctly wired
    field this compares a value with itself. It is therefore no longer
    evidence of two independent derivations agreeing -- that was its role
    during the switch, and it held (zero drift) at that point.

    What it still catches, and why it stays: a mis-wired field (oxidizer tank
    pressure landing on the fuel line reads the wrong contract slot and
    diverges), and any future reintroduction of a direct ``mission.``/design
    read in place of a contract read. Both are live failure modes.
    """
    from lrekit.optimization.postprocess import to_design_input
    from lrekit.optimization.resolved_inputs import crosscheck_design_input

    mission = MissionSpec.for_material(liner, 13.0e3)
    x, surfaces, r = _solved(mission)
    design = x.as_contract_dict(effective_of=r.OF)

    resolved = resolve_engine_inputs(
        design, mission, effective_of=float(r.OF),
        of_source="mission_nominal", total_mass_flow=float(r.mdot),
        surfaces=surfaces,
    )
    design_input = to_design_input(design, mission, effective_of=float(r.OF))

    drift = crosscheck_design_input(resolved, design_input)
    assert drift == (), "resolved inputs and DesignInput disagree:\n  " + \
        "\n  ".join(drift)


def test_crosscheck_actually_detects_a_planted_divergence():
    """A gate that cannot fail proves nothing."""
    from dataclasses import replace as _replace

    from lrekit.optimization.postprocess import to_design_input
    from lrekit.optimization.resolved_inputs import crosscheck_design_input

    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    x, surfaces, r = _solved(mission)
    design = x.as_contract_dict(effective_of=r.OF)
    resolved = resolve_engine_inputs(
        design, mission, effective_of=float(r.OF),
        of_source="mission_nominal", total_mass_flow=float(r.mdot),
        surfaces=surfaces,
    )
    design_input = to_design_input(design, mission, effective_of=float(r.OF))
    design_input.material.conductivity = float(
        design_input.material.conductivity
    ) * 1.05

    drift = crosscheck_design_input(resolved, design_input)
    assert any("liner_conductivity" in row for row in drift)


def test_solved_injector_fuel_density_is_a_contract_input():
    """IBR-54: the injector meters the fuel at the MDO-solved injector-inlet
    density (jacket-outlet table density for a table-backed regen fuel); the
    pump lines keep the tank-state densities.  Both are contract slots the
    crosscheck guards."""
    from lrekit.optimization.postprocess import to_design_input
    from lrekit.optimization.resolved_inputs import crosscheck_design_input

    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    x, surfaces, r = _solved(mission)
    design = x.as_contract_dict(effective_of=r.OF)
    rho_inj = 0.75 * float(mission.rho_fuel)
    resolved = resolve_engine_inputs(
        design, mission, effective_of=float(r.OF),
        of_source="mission_nominal", total_mass_flow=float(r.mdot),
        surfaces=surfaces, fuel_injector_density=rho_inj,
    )
    assert resolved.propellant.fuel_injector_density == rho_inj
    assert resolved.propellant.injector_fuel_density == rho_inj
    assert resolved.propellant.fuel_density == float(mission.rho_fuel)
    # Without a solved value the injector density is the tank density.
    bare = _resolve(mission)
    assert bare.propellant.fuel_injector_density is None
    assert bare.propellant.injector_fuel_density == float(mission.rho_fuel)
    assert bare.digest() != resolved.digest()

    design_input = to_design_input(
        design, mission, effective_of=float(r.OF),
        fuel_injector_density=rho_inj,
    )
    assert design_input.injector.fuel.density == rho_inj
    feed = design_input.injector.feed_system
    assert feed.fuel.density == float(mission.rho_fuel)
    assert feed.oxidizer.density == float(mission.rho_ox)
    assert crosscheck_design_input(resolved, design_input) == ()

    # The crosscheck catches the hot density leaking into the pump line, and
    # a handoff that silently drops the solved injector density.
    design_input.injector.feed_system.fuel.density = rho_inj
    assert any(
        "propellant.fuel_density" in row
        for row in crosscheck_design_input(resolved, design_input)
    )
    tank_input = to_design_input(design, mission, effective_of=float(r.OF))
    assert any(
        "propellant.injector_fuel_density" in row
        for row in crosscheck_design_input(resolved, tank_input)
    )
    with pytest.raises(ValueError, match="fuel_injector_density"):
        resolve_engine_inputs(
            design, mission, effective_of=float(r.OF),
            of_source="mission_nominal", total_mass_flow=float(r.mdot),
            surfaces=surfaces, fuel_injector_density=0.0,
        )


def test_bridge_derives_physics_only_from_the_contract():
    """``to_design_input`` must stay a consumer, not drift back to a builder.

    Once the contract is resolved, no physical value may be re-read from the
    mission or the raw design dict -- that is precisely how two definitions of
    one convention reappear. The single tolerated read is the thermochemistry
    *backend* selection, which is analysis configuration rather than a
    physical input and is recorded in ``model_identities``.
    """
    import inspect
    import re

    from lrekit.optimization import postprocess

    source = inspect.getsource(postprocess.to_design_input)
    _, _, body = source.partition("resolved.assert_flow_closure()")
    assert body, "the contract-resolution anchor moved; update this guard"

    offenders = [
        line.strip()
        for line in body.splitlines()
        if re.search(r"\bmission\.|d\[\"", line)
    ]
    # IBR-54 (gas track) renamed the backend switch cea_table_path ->
    # uses_chamber_table; it is still the one tolerated configuration read.
    allowed = {
        'else ("cea_frozen" if mission.uses_chamber_table else "constant_gamma")'
    }
    unexpected = [line for line in offenders if line not in allowed]
    assert not unexpected, (
        "to_design_input re-derives physics instead of reading the resolved "
        "contract:\n  " + "\n  ".join(unexpected)
    )


def test_parity_run_crosschecks_the_handoff_and_records_the_identity():
    """The contract must be load-bearing at run time, not only in tests.

    A real ``reevaluate`` has to resolve the contract, crosscheck the
    traditional handoff against it, and record the content-addressed identity
    so a parity claim can be checked against the inputs rather than assumed.
    """
    from lrekit.optimization.postprocess import reevaluate
    from lrekit.optimization.state import solve_engine_state

    # Constant-property coolant: the subject here is the input contract.  The
    # table-backed run of the same design is covered by the companion test
    # below (its fuel feed is sized from the coolant table).  The constant
    # path still runs the full traditional pipeline end to end.
    mission = replace(MissionSpec.for_material("GRCop-84", 13.0e3),
                      coolant_property_table="constant")
    x, surfaces, _ = _solved(mission)
    state = solve_engine_state(x, mission, surfaces=surfaces)
    design = {k: float(v) for k, v in x.as_dict().items()}

    reev = reevaluate(
        design, mission, mdo_result=state, mdo_surfaces=surfaces,
        mdo_summary={"Isp": float(state.performance.Isp_delivered)},
        size_pumps=False,
    )

    metadata = reev.authoritative_snapshot.optimizer_metadata or {}
    recorded = metadata.get("resolved_engine_inputs")
    assert recorded is not None, "parity run did not record the input contract"
    assert recorded["traditional_handoff_crosscheck"] == "agrees"
    assert recorded["schema_version"] == RESOLVED_INPUTS_SCHEMA_VERSION
    assert len(recorded["digest"]) == 64
    assert recorded["liner_material"] == "GRCop-84"
    assert recorded["closeout_material"] == "Inconel 718"

    assert not [
        w for w in reev.authoritative_snapshot.warnings if "disagree" in w.lower()
    ]
    assert recorded["model_identities"]["coolant_property_backend"].startswith(
        "constant_screening(")


def test_table_backed_parity_run_sizes_the_fuel_feed_from_the_coolant_table():
    """No silent fallback end to end (IBR-54 round 3, re-baselined).

    Before: the pintle feed resolver used RP-1 literature constants with
    T_crit = 677.2 K, so the ~676 K traditional jacket outlet at this
    reference design was refused as near-critical (``InjectorUnsupportedState``
    raised out of ``reevaluate``).  Now the RP-1 feed comes from the packaged
    coolant table, whose near-critical boundary is 0.98 * T_pc(p) (T_pc =
    722.6 K at the 3.6 MPa injector inlet), and the MDO's injector-inlet
    density is pinned into the traditional injector for parity.  At this
    design the traditional outlet is ~530 K, so the feed is sized as a
    table-backed liquid with labelled provenance.  The refusal path itself is
    covered by ``test_forced_supercritical_injector_feed_is_indeterminate``
    (typed INDETERMINATE) and ``test_injector_feed_state.py``.
    """
    from lrekit.optimization.coolant_properties import load_coolant_table
    from lrekit.optimization.postprocess import reevaluate
    from lrekit.optimization.state import solve_engine_state

    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    assert mission.coolant_property_table == "catalog"
    x, surfaces, _ = _solved(mission)
    state = solve_engine_state(x, mission, surfaces=surfaces)
    reev = reevaluate(
        {k: float(v) for k, v in x.as_dict().items()}, mission,
        mdo_result=state, mdo_surfaces=surfaces,
        mdo_summary={"Isp": float(state.performance.Isp_delivered)},
        size_pumps=False,
    )
    injector = reev.result.report_sections["injector"]
    assert injector.get("status") != "unsupported_state"
    fuel = injector["feed"]["fuel"]
    table = load_coolant_table(coolant="rp1")
    p_inlet = float(x.Pc) * (1.0 + float(x.dp_f_frac))
    assert fuel["pressure_pa"] == pytest.approx(p_inlet)
    assert fuel["phase"] == "liquid"
    # Density: the MDO-solved injector-inlet value (jacket-outlet table
    # density), not the tank constant.
    assert fuel["density_kg_m3"] == pytest.approx(
        float(state.injector.fuel_density), rel=1e-12)
    assert fuel["density_kg_m3"] < float(mission.rho_fuel)
    # Viscosity: the table at the traditional jacket-outlet state.
    T_feed = float(fuel["temperature_K"])
    assert T_feed < 0.98 * float(table.pseudo_critical_temperature_host(p_inlet))
    props = table.evaluate_host(T_feed, p_inlet, strict=True)
    assert fuel["viscosity_pa_s"] == pytest.approx(float(props["mu"]), rel=1e-9)
    assert table.backend_id in fuel["source"]
    assert "unsourced screening constant (owner action)" in fuel["source"]


def test_nonphysical_inputs_are_rejected_at_construction():
    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    with pytest.raises(ValueError, match="effective_of must be positive"):
        _resolve(mission, effective_of=0.0)
    with pytest.raises(ValueError, match="must be positive"):
        _resolve(mission, total_mass_flow=-1.0)


def test_coolant_property_identity_table_and_constant():
    """IBR-54: an RP-1 contract carries the sampled coolant table identity and
    no constant coolant properties; constant mode carries the labelled
    constants and ``constant_screening(<coolant>)``."""
    from lrekit.optimization.coolant_properties import load_coolant_table

    surf = load_coolant_table(coolant="rp1")
    mission = MissionSpec.for_material("GRCop-84", 13.0e3)
    inputs = _resolve(mission)
    ids = inputs.model_identities
    assert ids["coolant_property_backend"] == (
        f"rp1_coolant_interim_v1:{surf.content_sha256[:12]}")
    assert ids["thermochemistry_baseline"] == "frozen_chamber"
    th = inputs.thermal
    assert th.coolant_property_backend == "table"
    assert th.coolant_property_table_sha256 == surf.content_sha256
    assert (th.coolant_density, th.coolant_viscosity,
            th.coolant_conductivity, th.coolant_cp) == (None, None, None, None)

    const = _resolve(replace(mission, coolant_property_table="constant"))
    assert const.model_identities["coolant_property_backend"] == (
        "constant_screening(RP-1)")
    assert const.thermal.coolant_property_backend == "constant"
    assert const.thermal.coolant_density == pytest.approx(mission.rho_cool)
    assert const.thermal.coolant_property_table_sha256 is None
    assert const.digest() != inputs.digest()
