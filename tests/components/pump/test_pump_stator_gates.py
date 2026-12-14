"""IBR-48 stator gates: volute scroll placement and diffuser vane span.

Each gate is shown to FAIL on the pre-IBR-48 construction (reproduced here
verbatim as a planted-defect fixture: the scroll centred on a fixed
0.68 D2 circle, and straight vane boxes of chord (r4 - r3)/max(sin a, 0.25))
and to PASS on the default construction.  The layout tests need no CadQuery.
"""
from __future__ import annotations

import math

import pytest

from lrekit.components.injector.design import FeedSystemLedger
from lrekit.components.pump.brep import (
    _ROTOR_STATOR_RADIAL_CLEARANCE_MM,
    _diffuser_vane_layout,
    _scroll_layout_mm,
    _scroll_loft,
    audit_diffuser_vane_geometry,
    audit_volute_scroll_placement,
    build_diffuser_ring,
    build_pump_parts,
    cadquery_available,
)
from lrekit.components.pump.cad import pump_reference_geometry
from lrekit.components.pump.design import (
    SP8109_VANED_DIFFUSER_TONGUE_RADIUS_RATIO,
    PumpSizingSpec,
    size_electric_pumps,
    volute_scroll_layout,
)

from tests.components.pump.test_pump_cad_brep import _feed_line

needs_cq = pytest.mark.skipif(
    not cadquery_available(), reason="CadQuery/OpenCascade not installed")

_MM = 1000.0


@pytest.fixture(scope="module")
def pump():
    ledger = FeedSystemLedger(
        architecture="pump_fed",
        lines={
            "fuel": _feed_line("fuel", 810.0, 0.35),
            "oxidizer": _feed_line("oxidizer", 1141.0, 0.80),
        },
        governing_required_pressure=3.2e6,
        notes=[],
    )
    return size_electric_pumps(ledger)


@pytest.fixture(scope="module")
def components(pump):
    return pump_reference_geometry(pump)["components"]


# --------------------------------------------------------------------------
# Layout (no CadQuery)
# --------------------------------------------------------------------------

def test_layout_base_circle_clears_vaned_diffuser_by_sp8109_ratio():
    d2, area = 0.024, 1.4e-4
    lay = volute_scroll_layout(d2, area, 8)
    r4 = lay["upstream_outlet_radius_m"]
    assert lay["required_min_scroll_radius_m"] == pytest.approx(
        SP8109_VANED_DIFFUSER_TONGUE_RADIUS_RATIO * r4)
    assert lay["base_circle_radius_m"] > 1.05 * r4
    a_exit = math.sqrt(area / math.pi)
    assert lay["casing_radius_m"] == pytest.approx(
        lay["base_circle_radius_m"] + a_exit)
    assert lay["outer_wetted_radius_m"] == pytest.approx(
        lay["base_circle_radius_m"] + 2.0 * a_exit)
    # The scroll's inner edge sits on the base circle at every wrap angle,
    # independent of the section size (the old 0.68 D2 centre failed here).
    for theta in (0.3, math.pi, 2.0 * math.pi):
        rho = a_exit * math.sqrt(theta / (2.0 * math.pi))
        centre = lay["base_circle_radius_m"] + rho
        assert centre - rho >= lay["required_min_scroll_radius_m"]


def test_layout_vaneless_scroll_starts_outside_stator_ring():
    lay = volute_scroll_layout(0.03, 2.0e-4, 0)
    assert lay["upstream_outlet"] == "vaneless_stator_ring_exit"
    assert lay["required_min_scroll_radius_m"] == pytest.approx(
        lay["upstream_outlet_radius_m"])
    assert lay["base_circle_radius_m"] > lay["upstream_outlet_radius_m"]


def test_four_former_068_sites_share_one_casing_radius(pump, components):
    for role, line in pump.lines.items():
        ref = line.reference_geometry
        layout = ref.volute_scroll["volute_layout"]
        casing_r = ref.volute_scroll["casing_inner_radius_m"]
        assert casing_r == pytest.approx(layout["casing_radius_m"], rel=1e-12)
        # meridional volute station, thermal ledger, manifest
        stations = {row["station"]: row for row in ref.meridional_profile}
        assert stations["volute_exit"]["radius_m"] == pytest.approx(casing_r)
        assert stations["diffuser_exit"]["radius_m"] == pytest.approx(
            layout["upstream_outlet_radius_m"])
        assert line.thermal_stress.loads["casing_inner_radius_m"] == (
            pytest.approx(casing_r))
        ring = components[role]["diffuser_volute"]
        assert ring["volute_base_circle_radius_m"] == pytest.approx(
            layout["base_circle_radius_m"])
        # Not the retired fixed centre.
        d2 = ref.impeller_disk["outer_diameter_m"]
        assert abs(casing_r - 0.68 * d2) > 1.0e-4


# --------------------------------------------------------------------------
# Planted-defect fixtures: the pre-IBR-48 constructions
# --------------------------------------------------------------------------

def _legacy_scroll(cq, ring_comp, d2_m, sections=24):
    """Pre-IBR-48 scroll: ruled loft centred on casing_r = 0.68 D2."""
    casing_r = 0.68 * d2_m * _MM
    b_v = ring_comp["axial_width_m"] * _MM
    a_exit = math.sqrt(ring_comp["volute_exit_area_m2"] * _MM ** 2 / math.pi)
    z_mid = -0.5 * b_v
    wires = []
    for i in range(1, sections + 1):
        theta = 2.0 * math.pi * i / sections
        radius = a_exit * math.sqrt(theta / (2.0 * math.pi))
        center = cq.Vector(
            casing_r * math.cos(theta), casing_r * math.sin(theta), z_mid)
        normal = cq.Vector(-math.sin(theta), math.cos(theta), 0.0)
        wires.append(cq.Wire.makeCircle(radius, center, normal))
    return cq.Solid.makeLoft(wires, True)


def _legacy_vane_ring(cq, ring_comp):
    """Pre-IBR-48 ring: straight boxes, chord = dr / max(sin a, 0.25)."""
    def washer(r0, r1, z0, z1):
        return (cq.Workplane("XZ").polyline(
            [(r0, z0), (r1, z0), (r1, z1), (r0, z1)]).close()
            .revolve(360.0, (0, 0, 0), (0, 1, 0)).val())
    inner = ring_comp["inner_radius_m"] * _MM + _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    outer = ring_comp["outer_radius_m"] * _MM
    b_v = ring_comp["axial_width_m"] * _MM
    t_wall = ring_comp["casing_wall_thickness_m"] * _MM
    count = int(ring_comp["vane_count"])
    alpha = math.radians(max(float(ring_comp["vane_angle_deg"]), 5.0))
    r_mid = 0.5 * (inner + outer)
    t_vane = 0.22 * 2.0 * math.pi * r_mid / count
    chord = (outer - inner) / max(math.sin(alpha), 0.25)
    band = washer(inner, outer, -b_v - 0.5 * t_wall, 0.5 * t_wall)
    body = washer(inner, outer, 0.0, t_wall).fuse(
        washer(inner, outer, -b_v - t_wall, -b_v))
    vanes = []
    for k in range(count):
        phi = 360.0 * k / count
        box = cq.Solid.makeBox(
            chord, t_vane, b_v + t_wall,
            cq.Vector(-0.5 * chord, -0.5 * t_vane, -b_v - 0.5 * t_wall))
        box = box.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1),
                         phi + 90.0 - math.degrees(alpha))
        box = box.translate(cq.Vector(
            r_mid * math.cos(math.radians(phi)),
            r_mid * math.sin(math.radians(phi)), 0.0))
        vanes.append(box.intersect(band))
    return body.fuse(*vanes)


# --------------------------------------------------------------------------
# Volute scroll placement gate
# --------------------------------------------------------------------------

@needs_cq
@pytest.mark.parametrize("role", ["fuel", "oxidizer"])
def test_scroll_gate_fails_on_legacy_068_d2_scroll(components, role):
    import cadquery as cq

    ring = components[role]["diffuser_volute"]
    d2 = components[role]["impeller"]["outer_diameter_m"]
    layout = _scroll_layout_mm(ring)
    gate = audit_volute_scroll_placement(
        cq, _legacy_scroll(cq, ring, d2), layout, stations=12)
    assert not gate["passed"]
    assert not gate["clearance_passed"]
    assert not gate["area_passed"]
    # It digs inside the vaned-diffuser exit, and even inside the impeller
    # tip, for both reference roles (b2/D2 = 0.044 and 0.085).
    assert gate["min_inner_radius_mm"] < layout["upstream_outlet_radius_mm"]
    assert gate["min_inner_radius_minus_impeller_tip_mm"] < 0.0


@needs_cq
@pytest.mark.parametrize("role", ["fuel", "oxidizer"])
def test_scroll_gate_passes_on_default_scroll(components, role):
    import cadquery as cq

    layout = _scroll_layout_mm(components[role]["diffuser_volute"])
    gate = audit_volute_scroll_placement(
        cq, _scroll_loft(cq, layout), layout, stations=24)
    assert gate["passed"], {k: v for k, v in gate.items() if k != "stations"}
    assert gate["min_clearance_to_required_mm"] > 0.0
    assert gate["max_collecting_area_error"] <= 0.01
    assert gate["min_inner_radius_mm"] >= 1.05 * layout[
        "upstream_outlet_radius_mm"]


# --------------------------------------------------------------------------
# Diffuser vane span gate
# --------------------------------------------------------------------------

@needs_cq
def test_vane_gate_fails_on_legacy_short_boxes(components):
    import cadquery as cq

    ring_comp = components["fuel"]["diffuser_volute"]
    assert ring_comp["vane_angle_deg"] < 14.5  # inside the defect range
    layout = _diffuser_vane_layout(ring_comp)
    gate = audit_diffuser_vane_geometry(
        cq, _legacy_vane_ring(cq, ring_comp), layout)
    assert not gate["passed"]
    # The legacy blocks are thick (t = 0.22 pitch, ~2.3 mm) and laid almost
    # tangentially, so the r3/r4 band clip leaves only short flow-wise side
    # faces: measured coverage 0.16 at alpha = 6.36 deg (2026-12-12), far
    # below the 0.98 the gate requires.
    assert gate["min_radial_coverage"] < 0.5


@needs_cq
def test_vane_gate_passes_on_default_ring(components):
    import cadquery as cq

    ring_comp = components["fuel"]["diffuser_volute"]
    layout = _diffuser_vane_layout(ring_comp)
    gate = audit_diffuser_vane_geometry(
        cq, build_diffuser_ring(cq, ring_comp), layout,
        impeller_blade_count=components["fuel"]["impeller"]["blade_count"])
    assert gate["passed"], {k: v for k, v in gate.items() if k != "vanes"}
    assert gate["separate_vane_solids"] == ring_comp["vane_count"]
    assert gate["min_radial_coverage"] >= 0.98
    assert gate["spans_r3_to_r4"]
    assert gate["built_inlet_angle_deg"] == pytest.approx(
        ring_comp["vane_angle_deg"], abs=0.5)
    # Advisory SP-8109 checks are reported, not gated.
    assert gate["advisory"]["radius_ratio_within_sp8109_1p4"]
    assert "vane_count_matches_sp8109_rule" in gate["advisory"]


@needs_cq
def test_vane_gate_detects_vane_vane_interference(components):
    import cadquery as cq

    ring_comp = dict(components["fuel"]["diffuser_volute"])
    layout = _diffuser_vane_layout(ring_comp)
    # Planted defect: vanes thicker than the flow-normal pitch merge.
    ring_comp["vane_thickness_m"] = 1.2 * layout["flow_normal_pitch_r3_mm"] / _MM
    thick = _diffuser_vane_layout(ring_comp)
    gate = audit_diffuser_vane_geometry(
        cq, build_diffuser_ring(cq, ring_comp), thick)
    assert not gate["passed"]
    assert not gate["no_vane_vane_interference"]


@needs_cq
def test_vaneless_stator_builds_without_ring_part():
    """Small-flow vaneless case (phi 0.08, 0.1 kg/s LOX; alpha ~2.3 deg).

    The pre-IBR-48 ring was two unconnected side plates when vane_count = 0
    (hidden behind a split-casing bolt failure); the casing covers now form
    the vaneless walls and the scroll still starts outside the stator ring.
    """
    ledger = FeedSystemLedger(
        architecture="pump_fed",
        lines={"oxidizer": _feed_line("oxidizer", 1141.0, 0.10)},
        governing_required_pressure=3.2e6,
        notes=[],
    )
    result = size_electric_pumps(ledger, PumpSizingSpec(flow_coefficient=0.08))
    ring_comp = pump_reference_geometry(result)["components"]["oxidizer"][
        "diffuser_volute"]
    assert int(ring_comp.get("vane_count") or 0) == 0
    with pytest.raises(ValueError, match="vaneless"):
        import cadquery as cq
        build_diffuser_ring(cq, ring_comp)
    diag: dict = {}
    parts, notes = build_pump_parts(result, "oxidizer", build_diagnostics=diag)
    assert "diffuser_ring" not in parts
    assert any("vaneless stator" in n for n in notes)
    assert diag["volute_scroll_placement"]["passed"]
    assert diag["volute_scroll_placement"]["min_clearance_to_required_mm"] > 0
    assert diag["diffuser_vane_geometry"]["status"] == "not_applicable_vaneless"
