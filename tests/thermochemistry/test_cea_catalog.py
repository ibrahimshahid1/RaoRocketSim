"""Installed, hash-pinned CEA catalog resources and explicit sentinel wiring."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from importlib import resources
import json
from pathlib import Path

import numpy as np
import pytest

from lrekit.optimization.engine import chamber_surfaces_for
from lrekit.optimization.job import (
    ArchitectureSelection,
    EngineJobSpec,
    MissionRequest,
    ModelSelection,
    resolve_engine_job,
)
from lrekit.optimization.properties import (
    CEA_CATALOG_MANIFEST_RESOURCE,
    CEA_CATALOG_SENTINEL,
    load_cea_catalog_manifest,
    load_chamber_surfaces,
    CatalogTableUnavailable,
    resolve_catalog_cea_table,
)
from lrekit.optimization.schema import MissionSpec


# v2 catalog (IBR-54): NASA CEA 3.3.4 frozen-at-chamber tables, Pc 1-8 MPa
# geometric.  Content hashes are read from the versioned manifest and
# recomputed by the resolver; the grid is whatever the generator's hold-out
# gate accepted (recorded in the manifest and pinned here by domain).
_EXPECTED = {
    "LOX/RP-1": {"file": "lox_rp1_chamber_v2.npz", "domain": (1.0e6, 8.0e6, 1.6, 3.4)},
    "LOX/LCH4": {"file": "lox_lch4_chamber_v2.npz", "domain": (1.0e6, 8.0e6, 2.2, 4.4)},
    "LOX/LH2": {"file": "lox_lh2_chamber_v2.npz", "domain": (1.0e6, 8.0e6, 3.5, 8.0)},
    "N2O4/MMH": {"file": "n2o4_mmh_chamber_v2.npz", "domain": (1.0e6, 8.0e6, 1.3, 2.8)},
}


def _resource(relative_path: str):
    item = resources.files("lrekit")
    for part in relative_path.split("/"):
        item = item.joinpath(part)
    return item


def _manifest_hash(propellant: str) -> str:
    entry = next(e for e in load_cea_catalog_manifest()["tables"]
                 if e["propellant"] == propellant)
    return entry["table"]["content_sha256"]


def test_installed_manifest_and_all_declared_table_resources_are_present():
    """Uses importlib.resources so the same assertion runs after wheel install."""

    manifest_resource = _resource(CEA_CATALOG_MANIFEST_RESOURCE)
    assert manifest_resource.is_file()
    manifest = load_cea_catalog_manifest()
    assert manifest["manifest_schema_version"] == 2
    assert manifest["catalog_version"]
    assert {entry["propellant"] for entry in manifest["tables"]} == set(_EXPECTED)
    for expected in _EXPECTED.values():
        assert _resource(f"data/cea_tables/{expected['file']}").is_file()
    # the retired v1 resources are no longer shipped
    assert not _resource("data/cea_tables/catalog_v1.json").is_file()


@pytest.mark.parametrize("propellant", tuple(_EXPECTED))
def test_catalog_resolver_pins_identity_domain_grid_and_validation(propellant):
    expected = _EXPECTED[propellant]
    resolved = resolve_catalog_cea_table(propellant)
    surfaces = load_chamber_surfaces(
        CEA_CATALOG_SENTINEL,
        expected_propellant=propellant,
        require_of_dependence=True,
    )
    content = _manifest_hash(propellant)
    assert resolved.resource_name == expected["file"]
    assert resolved.table_content_sha256 == content
    assert surfaces.content_sha256 == content
    assert surfaces.provenance == f"cea_frozen_chamber_v2:{content[:12]}"
    assert surfaces.thermochemistry_mode == "frozen_chamber"
    lo_pc, hi_pc = surfaces.Pc_bounds
    lo_of, hi_of = surfaces.OF_bounds
    assert (lo_pc, hi_pc, lo_of, hi_of) == pytest.approx(expected["domain"])
    grid = resolved.manifest_entry["grid"]
    assert surfaces.table.shape == (grid["Pc_nodes"], grid["OF_nodes"])
    validation = resolved.manifest_entry["validation"]
    assert validation["status"] == "passed"
    assert validation["gate"] == "ibr54_heldout_values_and_cea_fd_gradients"
    assert validation["worst_holdout_relative_error"] <= 1.0e-4
    assert validation["worst_gradient_ratio"] <= 0.03


def test_path_sentinel_resolves_and_default_mission_uses_the_catalog():
    catalog = load_chamber_surfaces(
        Path(CEA_CATALOG_SENTINEL), expected_propellant="LOX/RP-1"
    )
    assert catalog.content_sha256 == _manifest_hash("LOX/RP-1")

    # Re-baseline (IBR-54): the default mission now selects the packaged
    # table ("catalog"); constants require the explicit "constant" mode.
    default_mission = MissionSpec.for_propellant("LOX/RP-1", 13.0e3)
    assert default_mission.cea_table_path == "catalog"
    assert chamber_surfaces_for(default_mission).provenance.startswith(
        "cea_frozen_chamber_v2:")


def test_catalog_resolution_requires_context_and_refuses_uncertified_pairs():
    with pytest.raises(ValueError, match="requires a selected mission propellant"):
        load_chamber_surfaces(CEA_CATALOG_SENTINEL)
    with pytest.raises(CatalogTableUnavailable, match="N2O.*gas"):
        load_chamber_surfaces(
            CEA_CATALOG_SENTINEL, expected_propellant="N2O/Ethanol"
        )
    with pytest.raises(CatalogTableUnavailable, match="no validated.*Foo/Bar"):
        resolve_catalog_cea_table("Foo/Bar")


@pytest.mark.parametrize(
    "alias,canonical",
    (
        ("kerolox", "LOX/RP-1"),
        ("methalox", "LOX/LCH4"),
        ("hydrolox", "LOX/LH2"),
        ("mmh", "N2O4/MMH"),
    ),
)
def test_public_catalog_aliases_resolve_consistently(alias, canonical):
    resolved = resolve_catalog_cea_table(alias)
    surfaces = load_chamber_surfaces(
        CEA_CATALOG_SENTINEL,
        expected_propellant=alias,
        require_of_dependence=True,
    )
    assert resolved.propellant == canonical
    assert resolved.table_content_sha256 == _manifest_hash(canonical)
    assert surfaces.content_sha256 == _manifest_hash(canonical)
    assert surfaces.provenance.startswith("cea_frozen_chamber_v2:")


@pytest.mark.parametrize(
    "custom_name,base_name",
    (
        ("O2/Kerosene", "LOX/RP-1"),
        # This exact key is also a public alias.  Runtime registration must not
        # be erased by alias expansion and mistaken for the built-in methalox.
        ("LOX/CH4", "LOX/LCH4"),
    ),
)
def test_user_registered_alias_equivalent_pair_cannot_inherit_certification(
    custom_name, base_name
):
    from lrekit.optimization.properties import _catalog_surfaces_cached
    from lrekit.optimization.propellants import (
        get_propellant,
        register_propellant,
        unregister_propellant,
    )

    evidence = {
        key: "catalog-boundary regression fixture"
        for key in (
            "chamber_gas",
            "l_star_basis",
            "efficiency_basis",
            "coolant_properties",
            "wall_limit_basis",
            "material_compatibility",
        )
    }
    if custom_name == "LOX/CH4":
        assert _catalog_surfaces_cached(custom_name).propellant == base_name
    stored = register_propellant(
        replace(get_propellant(base_name), name=custom_name),
        evidence=evidence,
    )
    try:
        assert stored.provenance == "user_registered"
        with pytest.raises(CatalogTableUnavailable, match="user-registered"):
            _catalog_surfaces_cached(custom_name)
        with pytest.raises(
            ValueError, match="refuses user-registered.*cannot be inherited"
        ):
            resolve_catalog_cea_table(custom_name)
        with pytest.raises(ValueError, match="refuses user-registered"):
            load_chamber_surfaces(
                CEA_CATALOG_SENTINEL,
                expected_propellant=custom_name,
            )
    finally:
        unregister_propellant(custom_name)


def test_catalog_resolver_rejects_manifest_identity_drift(monkeypatch):
    import lrekit.optimization.properties as properties

    tampered = deepcopy(load_cea_catalog_manifest())
    tampered["tables"][0]["table"]["content_sha256"] = "0" * 64
    monkeypatch.setattr(properties, "load_cea_catalog_manifest", lambda: tampered)
    with pytest.raises(ValueError, match="content SHA-256 mismatch"):
        resolve_catalog_cea_table("LOX/RP-1")


def test_catalog_rejects_duplicate_manifest_key(monkeypatch, tmp_path):
    import lrekit.optimization.properties as properties

    path = tmp_path / "catalog.json"
    raw = _resource(CEA_CATALOG_MANIFEST_RESOURCE).read_text(encoding="utf-8")
    path.write_text(raw.replace("{", '{"tables":[],', 1), encoding="utf-8")
    monkeypatch.setattr(properties, "_catalog_resource", lambda name: path)
    with pytest.raises(ValueError, match="duplicate JSON key 'tables'"):
        load_cea_catalog_manifest()


@pytest.mark.parametrize("defect", ["missing", "content_sha256", "metadata"])
def test_catalog_rejects_missing_or_mismatched_sidecar(monkeypatch, tmp_path, defect):
    import lrekit.optimization.properties as properties

    entry = load_cea_catalog_manifest()["tables"][0]
    sidecar_name = f"data/cea_tables/{entry['metadata_resource']}"
    path = tmp_path / entry["metadata_resource"]
    if defect != "missing":
        sidecar = json.loads(_resource(sidecar_name).read_text(encoding="utf-8"))
        if defect == "metadata":
            sidecar["metadata"]["source_class"] = "synthetic"
        else:
            sidecar[defect] = "0" * 64
        path.write_text(json.dumps(sidecar), encoding="utf-8")
    monkeypatch.setattr(
        properties, "_catalog_resource",
        lambda name: path if name == sidecar_name else _resource(name),
    )
    with pytest.raises(ValueError, match="metadata sidecar"):
        resolve_catalog_cea_table(entry["propellant"])


@pytest.mark.parametrize(
    "mutation",
    (
        ("validation", "status", "failed"),
        ("validation", "gate", "phase_2_heldout_cea_values_and_gradients"),
        ("validation", "holdout_points", 0),
        ("validation", "worst_holdout_relative_error", 0.0),
        ("validation", "worst_gradient_ratio", 1.0),
        ("generator", "tool", "rocketcea"),
        ("generator", "version", "other"),
        ("generator", "script_sha256", "0" * 64),
        ("table", "gamma_definition", "equilibrium_gamma_s"),
        ("table", "thermochemistry_mode", "frozen"),
    ),
)
def test_catalog_resolver_rejects_ineligible_or_v1_style_entries(monkeypatch, mutation):
    import lrekit.optimization.properties as properties

    section, key, value = mutation
    tampered = deepcopy(load_cea_catalog_manifest())
    tampered["tables"][0][section][key] = value
    monkeypatch.setattr(properties, "load_cea_catalog_manifest", lambda: tampered)
    with pytest.raises(ValueError):
        resolve_catalog_cea_table("LOX/RP-1")


def test_catalog_rejects_conflicting_blocked_pair(monkeypatch):
    import lrekit.optimization.properties as properties

    tampered = load_cea_catalog_manifest()
    tampered["blocked_pairs"].append({"propellant": "LOX/RP-1", "reason": "test"})
    monkeypatch.setattr(properties, "load_cea_catalog_manifest", lambda: tampered)
    with pytest.raises(ValueError, match="both blocked and available"):
        resolve_catalog_cea_table("LOX/RP-1")


def _mdo_args(**updates):
    values = dict(
        target_thrust=13.0e3,
        pump_rpm=None,
        engine_mdo_ambient=None,
        burn_time=None,
        design_margins=False,
        mdo_chamber_property_table=None,
        mdo_pc_search_min_pa=None,
        mdo_pc_search_max_pa=None,
        mdo_propellant=None,
        material=None,
        jacket_material=None,
        mdo_of_mode=None,
        mixture_ratio=None,
    )
    values.update(updates)
    return argparse.Namespace(**values)


def test_cli_path_sentinel_stays_portable_and_selects_mission_pair():
    from lrekit.application.requirements import MixtureRatioMode
    from lrekit.application.runner import _mission_from_mdo_args

    mission, mode = _mission_from_mdo_args(
        _mdo_args(
            mdo_chamber_property_table=Path(CEA_CATALOG_SENTINEL),
            mdo_propellant="LOX/LCH4",
            mdo_of_mode="optimize",
        ),
        optimization_capable=True,
    )
    assert mode is MixtureRatioMode.OPTIMIZE
    assert mission.cea_table_path == CEA_CATALOG_SENTINEL
    assert mission.propellant_name == "LOX/LCH4"
    of_spec = mission.of_design_space()[0]
    assert (of_spec.lower, of_spec.upper) == pytest.approx((2.2, 4.4))


def test_requirement_api_catalog_sentinel_resolves_selected_propellant():
    from lrekit.application.requirements import (
        EngineRequirement,
        MixtureRatioMode,
        RequirementAnalysisConfig,
        resolve_requirement,
    )

    resolved = resolve_requirement(EngineRequirement(
        thrust=13.0e3,
        thrust_condition="sea_level",
        flight_duration=10.0,
        propellant="LOX/LH2",
        mixture_ratio_mode=MixtureRatioMode.OPTIMIZE,
        analysis_config=RequirementAnalysisConfig(
            chamber_property_table=CEA_CATALOG_SENTINEL
        ),
    ))
    assert resolved.mission.cea_table_path == CEA_CATALOG_SENTINEL
    assert resolved.mission.propellant_name == "LOX/LH2"
    of_spec = resolved.mission.of_design_space()[0]
    assert (of_spec.lower, of_spec.upper) == pytest.approx((3.5, 8.0))


def test_job_resolution_eagerly_validates_catalog_selection():
    valid = EngineJobSpec(
        mission=MissionRequest(thrust="13 kN"),
        architecture=ArchitectureSelection(propellant="N2O4/MMH"),
        models=ModelSelection(chamber_property_table=CEA_CATALOG_SENTINEL),
    )
    resolved = resolve_engine_job(valid)
    assert resolved.mission.cea_table_path == CEA_CATALOG_SENTINEL
    assert resolved.mission.propellant_name == "N2O4/MMH"

    blocked = EngineJobSpec(
        mission=MissionRequest(thrust="13 kN"),
        architecture=ArchitectureSelection(propellant="N2O/Ethanol"),
        models=ModelSelection(chamber_property_table=CEA_CATALOG_SENTINEL),
    )
    with pytest.raises(ValueError, match="N2O"):
        resolve_engine_job(blocked)
    # the explicit constant mode remains available for the blocked pair
    constant = EngineJobSpec(
        mission=MissionRequest(thrust="13 kN"),
        architecture=ArchitectureSelection(propellant="N2O/Ethanol"),
        models=ModelSelection(chamber_property_table="constant"),
    )
    assert resolve_engine_job(constant).mission.cea_table_path == "constant"
