"""Single-manifest and tri-state feasibility contract gates."""

from __future__ import annotations

import numpy as np
import pytest

from lrekit.optimization.constraints import (
    CONSTRAINT_MANIFEST,
    ENGINE_CONSTRAINT_SPECS,
    OPTIMIZER_CONSTRAINT_NAMES,
    constraint_metadata,
    status_from_rows,
)
from lrekit.optimization.nlp import DEFAULT_ENFORCED
from lrekit.optimization.properties import constant_chamber_surfaces
from lrekit.optimization.schema import MissionSpec


def _constant_surfaces(mission):
    return constant_chamber_surfaces(
        gamma=mission.gamma, Tc=mission.Tc, R_gas=mission.R_gas
    )


def test_manifest_names_and_engine_keys_are_unique():
    names = [row.name for row in CONSTRAINT_MANIFEST]
    keys = [row.engine_key for row in ENGINE_CONSTRAINT_SPECS]
    assert len(names) == len(set(names))
    assert len(keys) == len(set(keys))


def test_nlp_default_rows_are_generated_from_manifest():
    assert DEFAULT_ENFORCED == OPTIMIZER_CONSTRAINT_NAMES
    roles = {row.name: row.optimizer_role for row in CONSTRAINT_MANIFEST}
    assert roles["engine_residual"] == "final_gate"
    assert roles["cooling_residual"] == "final_gate"
    assert "engine_residual" not in DEFAULT_ENFORCED
    assert "cooling_residual" not in DEFAULT_ENFORCED


def test_residuals_remain_mandatory_final_gates():
    required = {
        row.name for row in CONSTRAINT_MANIFEST
        if row.optimizer_role == "final_gate"
    }
    assert {
        "engine_residual", "cooling_residual", "solver_status", "finite",
        "coolant_htd",
    } <= required


def test_rp1_uses_coking_and_marks_htd_not_applicable():
    mission = MissionSpec.for_propellant("LOX/RP-1", 13.0e3)
    app, available, required, _ = constraint_metadata(
        mission, _constant_surfaces(mission)
    )
    index = {row.name: i for i, row in enumerate(ENGINE_CONSTRAINT_SPECS)}
    assert app[index["coking"]] and available[index["coking"]]
    assert not app[index["coolant_htd"]]
    assert not required[index["coolant_htd"]]
    assert not app[index["property_domain"]]


def test_methane_requires_unavailable_htd_and_does_not_use_coking():
    mission = MissionSpec.for_propellant("LOX/LCH4", 13.0e3)
    app, available, required, _ = constraint_metadata(
        mission, _constant_surfaces(mission)
    )
    index = {row.name: i for i, row in enumerate(ENGINE_CONSTRAINT_SPECS)}
    assert not app[index["coking"]]
    assert app[index["coolant_htd"]]
    assert not available[index["coolant_htd"]]
    assert required[index["coolant_htd"]]


def test_tri_state_reduction_preserves_fail_unknown_and_pass():
    values = np.array([1.0, 1.0])
    applicable = np.array([True, True])
    required = np.array([True, True])
    assert status_from_rows(
        values, applicable, np.array([True, True]), required
    ) == "pass"
    assert status_from_rows(
        values, applicable, np.array([True, False]), required
    ) == "unknown"
    # A known violation takes precedence over a separate unavailable row.
    assert status_from_rows(
        np.array([-1.0, 1.0]), applicable,
        np.array([True, False]), required,
    ) == "fail"


def test_uncatalogued_propellant_cannot_silently_drop_the_wall_side_gate():
    """An unresolved coolant identity must reduce to unknown, never to pass.

    Regression: the metadata builder used to fall back to the raw propellant
    string, so a mistyped methane/hydrogen mission reported ``coking`` as an
    applicable, available, satisfied row and lost its governing HTD gate.
    """
    from dataclasses import replace

    from lrekit.optimization.constraints import ConstraintReasonCode, reason_text

    mission = replace(
        MissionSpec.for_propellant("LOX/LCH4", 13.0e3),
        propellant_name="LOX/LCH4-typo",
    )
    app, available, required, reasons = constraint_metadata(
        mission, _constant_surfaces(mission)
    )
    index = {row.name: i for i, row in enumerate(ENGINE_CONSTRAINT_SPECS)}

    for name in ("coking", "coolant_htd"):
        i = index[name]
        assert app[i], f"{name} must stay applicable while the coolant is unknown"
        assert not available[i], f"{name} cannot be available without a coolant"
        assert required[i]
        assert reasons[i] == int(ConstraintReasonCode.COOLANT_UNRESOLVED)
        assert "not in the catalog" in reason_text(
            int(reasons[i]), ENGINE_CONSTRAINT_SPECS[i], mission
        )

    # Every margin passing must still not produce a feasible verdict.
    values = np.ones(len(ENGINE_CONSTRAINT_SPECS))
    assert status_from_rows(values, app, available, required) == "unknown"


def test_catalogued_propellants_keep_their_resolved_wall_side_mechanism():
    """The unresolved-coolant guard must not perturb known propellants."""
    expected = {
        "LOX/RP-1": ("coking", "coolant_htd"),
        "N2O4/MMH": ("coking", "coolant_htd"),
        "LOX/LCH4": ("coolant_htd", "coking"),
        "LOX/LH2": ("coolant_htd", "coking"),
    }
    for propellant, (governing, inactive) in expected.items():
        mission = MissionSpec.for_propellant(propellant, 13.0e3)
        app, _, _, _ = constraint_metadata(mission, _constant_surfaces(mission))
        index = {row.name: i for i, row in enumerate(ENGINE_CONSTRAINT_SPECS)}
        assert app[index[governing]], f"{propellant}: {governing} must apply"
        assert not app[index[inactive]], f"{propellant}: {inactive} must not apply"


def test_new_policy_sensitive_rows_have_exact_source_ids():
    source = {row.name: row.source_id for row in CONSTRAINT_MANIFEST}
    assert "PDF137-printed128" in (source["chug"] or "")
    assert "PDF293-294" in (source["chug"] or "")
    assert source["coolant_htd"] == (
        "Nasuti-Pizzarelli-2021-sec-2.2-Eq9-PDF6"
    )


def test_every_manifest_row_declares_its_basis():
    """MDO issues audit 2026-10-16 §1.4 item 22: every hard row carries a
    page-verified source_id or an explicit basis label."""
    from lrekit.optimization.constraints import BASIS_CLASSES, CONSTRAINT_MANIFEST

    for spec in CONSTRAINT_MANIFEST:
        assert spec.basis_class in BASIS_CLASSES, spec.name
        if spec.basis_class == "literature":
            assert spec.source_id, spec.name
        if spec.optimizer_role == "hard" and not spec.source_id:
            assert spec.basis_class != "literature", spec.name
    by_name = {spec.name: spec for spec in CONSTRAINT_MANIFEST}
    expected = {
        "land_fit": "geometric_definition",
        "blockage_lo": "literature",
        "blockage_hi": "repository_rule",
        "pintle_wall_fit": "repository_rule",
        "wall_temp": "repository_rule",
        "property_domain": "model_validity_domain",
        "coolant_property_domain": "model_validity_domain",
        "chart_domain": "model_validity_domain",
        "wall_monotonic": "geometric_definition",
    }
    for name, basis in expected.items():
        assert by_name[name].basis_class == basis, name
    assert "Freeberg-2019" in by_name["blockage_lo"].source_id


def test_basis_class_is_validated():
    from lrekit.optimization.constraints import ConstraintSpec

    with pytest.raises(ValueError):
        ConstraintSpec("x", None, "inequality", "hard", "geometry", 1.0, None,
                       None, basis_class="vibes")
    with pytest.raises(ValueError):
        ConstraintSpec("x", None, "inequality", "hard", "geometry", 1.0, None,
                       None, basis_class="literature")
    legacy = ConstraintSpec("x", None, "inequality", "hard", "geometry", 1.0,
                            None, None, "always")
    assert legacy.basis_class is None


def test_coolant_property_domain_row_is_a_hard_model_validity_row():
    """IBR-54: the sampled coolant (T, p) table box is a hard row carried by
    ``coolant_property_domain_margin`` (inert 1.0 for constant coolants)."""
    by_name = {spec.name: spec for spec in CONSTRAINT_MANIFEST}
    row = by_name["coolant_property_domain"]
    assert row.engine_key == "coolant_property_domain_margin"
    assert row.kind == "inequality" and row.optimizer_role == "hard"
    assert row.basis_class == "model_validity_domain"
    assert row.applicability == "sampled_coolant_property_table"
    assert "coolant_property_domain" in OPTIMIZER_CONSTRAINT_NAMES


#: Manifest row order at the IBR-54 base commit (origin/main 391385c).  IBR-54
#: rows must come after all of these so no pre-existing row index moves (merge
#: hygiene with IBR-53, which appends nozzle rows to the same manifest).
_BASE_MANIFEST_ORDER = (
    "isp_epsilon", "thrust_closure", "separation", "coking", "land_fit", "chug",
    "pintle_transition", "pump_suction", "pump_tip_speed", "aspect_ratio",
    "blockage_lo", "blockage_hi", "pintle_post_stress", "pintle_wall_fit",
    "pintle_min_opening", "pintle_center_gap_fit", "pintle_module_fit",
    "structural_stress", "wall_temp", "film_capacity", "property_domain",
    "chart_domain", "wall_monotonic", "chamber_volume", "jacket_thin_shell",
    "nozzle_collapse", "envelope_diameter", "envelope_length",
    "dry_mass_partial", "contour_provider", "liner_buckling", "engine_residual",
    "cooling_residual", "solver_status", "finite", "coolant_htd",
)
_IBR54_ROWS = ("coolant_property_domain", "coolant_wall_subcritical")


def test_ibr54_rows_are_appended_after_every_base_row():
    """IBR-54 round 4 (C4-3): ``coolant_property_domain`` moved from its
    round-1 slot before ``chart_domain`` to the end, next to
    ``coolant_wall_subcritical``.  Every base-commit row keeps its index; the
    IBR-54 rows follow all of them, adjacent and in this order.  Rows another
    branch appends later are allowed after them."""
    names = [spec.name for spec in CONSTRAINT_MANIFEST]
    base = len(_BASE_MANIFEST_ORDER)
    assert tuple(names[:base]) == _BASE_MANIFEST_ORDER
    first = names.index(_IBR54_ROWS[0])
    assert first >= base
    assert tuple(names[first:first + len(_IBR54_ROWS)]) == _IBR54_ROWS
    # optimizer (hard-row) view: same relative order, base rows first
    opt = list(OPTIMIZER_CONSTRAINT_NAMES)
    base_hard = [n for n in opt if n in _BASE_MANIFEST_ORDER]
    assert opt[:len(base_hard)] == base_hard
    assert opt.index("coolant_property_domain") + 1 == opt.index(
        "coolant_wall_subcritical")


def test_coolant_wall_subcritical_row_is_appended_hard_validity_row():
    """IBR-54 round 3: SP-125 eq. 4-23 validity (wall below the coolant's
    pseudo-critical temperature, PDF p.115) is a hard model-validity row,
    appended after every pre-existing row so no index moves."""
    names = [spec.name for spec in CONSTRAINT_MANIFEST]
    assert names[-1] == "coolant_wall_subcritical"
    # round 4 (C4-3): coolant_property_domain now sits between coolant_htd
    # and coolant_wall_subcritical (was: coolant_htd at len - 2)
    assert names.index("coolant_property_domain") == len(names) - 2
    assert names.index("coolant_htd") == len(names) - 3
    row = CONSTRAINT_MANIFEST[-1]
    assert row.engine_key == "coolant_wall_subcritical_margin"
    assert row.kind == "inequality" and row.optimizer_role == "hard"
    assert row.basis_class == "model_validity_domain"
    assert row.applicability == "sampled_coolant_property_table"
    assert "PDF115" in row.source_id
    assert OPTIMIZER_CONSTRAINT_NAMES[-1] == "coolant_wall_subcritical"
