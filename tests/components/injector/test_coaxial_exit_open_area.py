"""IBR-48: radial metering exits must be open on the built coaxial solids.

The 2026-11-11 CAD provenance audit (defect 1) found the replaceable-tip
spigot ended on the exit plane and walled off the lower half of every radial
exit.  These tests pin the built-solid open-area gate, prove it fails on the
old joint construction, and prove the default build realises the hydraulic
metering area through every exit.
"""

import copy
import json
import math

import pytest

from lrekit.components.injector.design import (
    InjectorSpec,
    PintleGeometrySpec,
    PropellantFeedSpec,
    evaluate_pintle_injector,
)

PC, MR = 7.0e6, 2.6
MDOT = 1.8116689741766580
MDOT_F = MDOT / (1.0 + MR)
MDOT_O = MR * MDOT_F


def _inj(radial_exit_style):
    fuel = PropellantFeedSpec(
        role="fuel", name="rp-1", inlet_temperature=298.0, density=810.0,
        viscosity=1.6e-3, surface_tension=2.3e-2, vapor_pressure=2.0e3,
    )
    ox = PropellantFeedSpec(
        role="oxidizer", name="lox", inlet_temperature=90.0, density=1140.0,
        viscosity=1.9e-4, surface_tension=1.3e-2, vapor_pressure=1.0e5,
    )
    spec = InjectorSpec(
        type="pintle", sizing="auto", fuel=fuel, oxidizer=ox,
        geometry=PintleGeometrySpec(
            pintle_diameter=0.02, slot_count=24,
            radial_exit_style=radial_exit_style, radial_stream="fuel",
            deflector_angle=15.0, face_od=0.10,
        ),
    )
    inj = evaluate_pintle_injector(
        spec, mdot_fuel=MDOT_F, mdot_oxidizer=MDOT_O, Pc=PC, mixture_ratio=MR,
        chamber_radius=0.035, chamber_length=0.13, gamma=1.2, Tc=3500.0,
        R_gas=350.0, fuel_name="rp-1", oxidizer_name="lox",
    )
    return inj, spec


def _old_joint_layout(layout):
    """Planted defect: the pre-IBR-48 joint (spigot top on the exit plane)."""
    old = copy.deepcopy(layout)
    S = old["coaxial"]
    S["z_tip_joint"] = S["z_holes"]
    S["z_tip_socket_bottom"] = S["z_holes"] - S["tip_engage"]
    return old


def _require_cadquery():
    from lrekit.components.injector.cad import cadquery_available

    if not cadquery_available():
        pytest.skip("CadQuery not installed")


@pytest.mark.parametrize("style", ["slots", "holes"])
def test_tip_joint_sits_below_exit_row_with_recorded_basis(style):
    from lrekit.components.injector.coaxial import (
        analytic_radial_exit_window,
        resolve_coaxial_layout,
    )

    inj, spec = _inj(style)
    layout = resolve_coaxial_layout(inj, spec=spec)
    S = layout["coaxial"]
    extent = S["hole_d"] if style == "holes" else S["slot_height_m"]
    assert S["exit_axial_extent_m"] == pytest.approx(extent)
    assert S["exit_joint_ligament_m"] == pytest.approx(S["min_tool"])
    assert S["z_tip_joint"] <= (
        S["z_holes"] - 0.5 * extent - S["min_tool"] + 1.0e-12
    )
    assert S["z_tip_socket_bottom"] == pytest.approx(
        S["z_tip_joint"] - S["tip_engage"]
    )
    # The round-hole length still equals the tip wall the hole crosses.
    if style == "holes":
        assert S["physical_hole_length_m"] == pytest.approx(S["Rp"] - S["Ri"])

    window = analytic_radial_exit_window(layout)
    assert window["passed"], window
    gates = {g["name"]: g for g in layout["manufacturing_gates"]}
    assert gates["radial_exit_window_clear_of_tip_joint"]["status"] == "pass"
    assert not analytic_radial_exit_window(_old_joint_layout(layout))["passed"]

    basis = layout["mechanical_features"]["replaceable_tip"]["dimension_basis"]
    assert basis["exit_axial_extent_m"]["class"] == "derived"
    assert basis["exit_joint_ligament_m"]["class"] == "manufacturing_limit"
    assert basis["z_tip_joint_m"]["class"] == "derived"
    assert basis["z_tip_joint_m"]["value"] == pytest.approx(S["z_tip_joint"])
    assert all(entry.get("class") for entry in basis.values())


def test_old_joint_construction_fails_the_open_area_gate():
    """Planted fixture: the gate must measure the half-blocked exits."""

    _require_cadquery()
    from lrekit.components.injector.coaxial import (
        audit_part_set_radial_exit_open_area,
        build_coaxial_part_set,
        resolve_coaxial_layout,
    )

    inj, spec = _inj("slots")
    old = _old_joint_layout(resolve_coaxial_layout(inj, spec=spec))
    part_set = build_coaxial_part_set(inj, spec=spec, layout=old)
    audit = audit_part_set_radial_exit_open_area(part_set)

    assert not audit["passed"]
    assert audit["status"] == "fail"
    assert audit["failing_exit_indices"] == list(range(inj.slot_count))
    # The spigot fills z < z_holes over r in [Ri, tip_thread_major]: exactly
    # the lower half of every exit (an even sample grid splits it evenly).
    assert audit["minimum_exit_open_fraction"] == pytest.approx(0.5, abs=1e-12)
    assert audit["realised_to_intended_area_ratio"] == pytest.approx(0.5)
    S = old["coaxial"]
    for item in audit["exits"]:
        assert item["blocking_bodies"] == ["pintle_body"]
        lo, hi = item["blocked_radial_span_m"]
        assert lo == pytest.approx(S["Ri"], abs=1e-6)
        assert hi == pytest.approx(S["tip_thread_major"], abs=1e-6)


@pytest.mark.parametrize("style", ["slots", "holes"])
def test_default_build_realises_hydraulic_area_through_every_exit(style):
    _require_cadquery()
    from lrekit.components.injector.coaxial import (
        audit_component_interference,
        audit_flow_connectivity,
        audit_part_set_radial_exit_open_area,
        build_coaxial_part_set,
        resolve_coaxial_layout,
    )

    inj, spec = _inj(style)
    layout = resolve_coaxial_layout(inj, spec=spec)
    part_set = build_coaxial_part_set(inj, spec=spec, layout=layout)
    audit = audit_part_set_radial_exit_open_area(part_set)

    assert audit["passed"], {k: v for k, v in audit.items() if k != "exits"}
    assert audit["intended_area_total_m2"] == pytest.approx(inj.slots.area)
    assert audit["realised_to_intended_area_ratio"] == pytest.approx(1.0)
    assert audit["exit_count"] == inj.slot_count == len(audit["exits"])
    # Every exit, including exit 0 on the revolved-face seam angle (which the
    # round-hole Boolean used to skip silently), is fully open.
    assert [item["open_fraction"] for item in audit["exits"]] == [1.0] * len(
        audit["exits"]
    )
    assert "pintle_body" not in audit["bodies_evaluated"]
    assert audit["sample_weight_fraction"] < 0.5 * (
        1.0 - audit["min_open_fraction_required"]
    )

    bodies = {name: part.body for name, part in part_set.parts.items()}
    assert audit_component_interference(bodies)["passed"]
    assert audit_flow_connectivity(layout)["passed"]


def test_round_hole_on_seam_angle_removes_its_full_wall_volume():
    """Regression: exit 0 used to be a no-op Boolean in the SI tip body."""

    _require_cadquery()
    import cadquery as cq
    from lrekit.components.injector.coaxial import (
        build_pintle_tip,
        resolve_coaxial_layout,
    )

    inj, spec = _inj("holes")
    S = resolve_coaxial_layout(inj, spec=spec)["coaxial"]
    blank = build_pintle_tip(cq, {**S, "n_exit": 0}).val().Volume()
    one = build_pintle_tip(cq, {**S, "n_exit": 1}).val().Volume()
    expected = math.pi * S["hole_d"] ** 2 / 4.0 * (S["Rp"] - S["Ri"])
    assert blank - one == pytest.approx(expected, rel=1.0e-3)


def test_export_reports_open_area_audit_and_fails_closed(tmp_path, monkeypatch):
    _require_cadquery()
    import lrekit.components.injector.coaxial as coaxial
    from lrekit.components.injector.cad import export_machined_pintle_cad

    inj, spec = _inj("slots")
    result = export_machined_pintle_cad(inj, tmp_path / "ok", spec=spec)
    cad = result["layout"]["cad_export"]
    assert cad["radial_exit_open_area_audit"]["passed"]
    assert cad["radial_exit_window_audit"]["passed"]
    report = json.loads(
        (tmp_path / "ok" / "injector_manufacturing_report.json").read_text()
    )
    assert report["cad_export"]["radial_exit_open_area_audit"][
        "realised_to_intended_area_ratio"
    ] == pytest.approx(1.0)

    real_audit = coaxial.audit_radial_exit_open_area

    def blocked_audit(*args, **kwargs):
        audit = real_audit(*args, **kwargs)
        audit.update(
            passed=False, status="fail", minimum_exit_open_fraction=0.5,
            realised_to_intended_area_ratio=0.5, failing_exit_indices=[0],
        )
        return audit

    monkeypatch.setattr(coaxial, "audit_radial_exit_open_area", blocked_audit)
    with pytest.raises(RuntimeError, match="required geometry/export gate"):
        export_machined_pintle_cad(inj, tmp_path / "bad", spec=spec)
    failed = json.loads(
        (tmp_path / "bad" / "injector_manufacturing_report.json").read_text()
    )
    assert failed["cad_export"]["status"] == "step_export_failed"
    assert "radial-exit open-area gate failed" in failed["cad_export"]["error"]
