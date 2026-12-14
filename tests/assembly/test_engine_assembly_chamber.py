"""IBR-48 item A (IBR-21): engine assembly of a regen-sized chamber.

``--engine-assembly --wall-sizing regen`` aborted with a 2,730 mm^3
wall/jacket "interference".  Root cause: the assembly translated every
chamber STEP by its OWN bounding-box minimum, and the wall's bounding box
includes the flange disk upstream of the injector-end station, so the jacket
slid upstream by one flange length into the flange.  The chamber parts are
exported in one contour frame and must share one datum.  The same transform
also rotated the chamber's bolt pattern by 90 deg about the engine axis,
off the injector-face holes whenever the bolt count is not a multiple of 4.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lrekit.assembly.cad import (
    audit_bolt_pattern_coincidence,
    audit_engine_component_interference,
    cadquery_available,
    export_engine_assembly,
)
from lrekit.assembly.interfaces import resolve_cooled_body_interface_geometry
from lrekit.components.chamber.geometry import (
    auto_shoulder_factor,
    chamber_contour,
    full_engine_contour,
)
from lrekit.components.cooling.profile import (
    RegenWallProfile,
    normal_offset_contour,
)
from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.components.nozzle.throat import ThroatGeometrySpec

pytestmark = pytest.mark.skipif(
    not cadquery_available(), reason="CadQuery/OpenCascade not installed"
)

RT = 0.02
T_HOT = 0.0008
H = 0.002
T_JACKET = 0.001
BOLTS = 6        # deliberately NOT a multiple of four (clocking defect)


@pytest.fixture(scope="module")
def chamber(tmp_path_factory):
    import cadquery as cq

    from lrekit.geometry.export import export_step

    spec = ThroatGeometrySpec()
    shoulder = auto_shoulder_factor(
        RT, 3.0, throat_geometry=spec, fill_fraction=0.8
    )
    contour = full_engine_contour(
        chamber_contour(
            RT, L_star=1.0, contraction_ratio=3.0, throat_geometry=spec,
            shoulder_radius_factor=shoulder, minimum_cylindrical_length=0.03,
        ),
        bell_nozzle_contour(RT, 6.5, throat_geometry=spec),
    )
    x = np.asarray(contour["x"])
    y = np.asarray(contour["y"])
    profile = RegenWallProfile.uniform(
        contour, channel_count=40, channel_width=0.001,
        channel_height=H, t_hot=T_HOT, t_jacket=T_JACKET,
    )
    res = resolve_cooled_body_interface_geometry(
        wall_profile=profile, chamber_radius=float(y[0]),
        chamber_pressure=3.0e6, wall_thickness=T_HOT, bolt_count=BOLTS,
    )
    out = tmp_path_factory.mktemp("ibr48_assembly")
    wall = export_step(
        x, y, out / "wall.step", n_angular=48, wall_thickness=T_HOT,
        flange_od=res.flange_outer_diameter, flange_length=res.flange_length,
        bolt_count=res.bolt_count,
        bolt_circle_diameter=res.bolt_circle_diameter,
        bolt_hole_diameter=res.bolt_hole_diameter, require_brep=True,
    )
    jx, jr = normal_offset_contour(x, y, T_HOT + H)
    jacket = export_step(
        jx, jr, out / "jacket.step", n_angular=48, wall_thickness=T_JACKET,
        require_brep=True,
    )
    # Injector faceplate stand-in in the pintle STEP convention
    # (components/injector/cad.py): face plane Z = 0, plate at Z <= 0,
    # bolt holes at _points_on_circle(BCD/2, N, 0 deg) in XY.
    mm = 1000.0
    t_face = res.face_thickness * mm
    pts = [
        (
            0.5 * res.bolt_circle_diameter * mm * math.cos(2 * math.pi * i / BOLTS),
            0.5 * res.bolt_circle_diameter * mm * math.sin(2 * math.pi * i / BOLTS),
        )
        for i in range(BOLTS)
    ]
    face = (
        cq.Workplane("XY").workplane(offset=-t_face)
        .circle(0.5 * res.face_outer_diameter * mm).extrude(t_face)
    )
    face = face.cut(
        cq.Workplane("XY").workplane(offset=-t_face - 0.01).pushPoints(pts)
        .circle(0.5 * res.bolt_hole_diameter * mm).extrude(t_face + 0.02)
    )
    injector = out / "faceplate.step"
    cq.exporters.export(face, str(injector))
    return {
        "wall": wall, "jacket": jacket, "pintle_injector": injector,
        "interface": res.to_dict(), "out": out,
    }


def _load(cq, path):
    shape = cq.importers.importStep(str(path))
    return cq.Compound.makeCompound([s for v in shape.vals() for s in v.Solids()])


def test_per_part_bounding_box_datum_reproduces_the_ibr21_overlap(chamber):
    """Planted defect: the pre-fix placement rule fails the interference gate."""
    import cadquery as cq

    placed = {}
    for name in ("wall", "jacket"):
        shape = _load(cq, chamber[name]).rotate(
            cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), -90.0
        )
        placed[name] = shape.translate(
            cq.Vector(0, 0, -shape.BoundingBox().zmin)
        )
    audit = audit_engine_component_interference(placed)
    assert not audit["passed"]
    assert audit["maximum_overlap_mm3"] > 1.0
    # Old clocking: the chamber holes sit 90 deg off; 6 holes cannot coincide.
    old_coincidence = audit_bolt_pattern_coincidence(
        placed["wall"], _load(cq, chamber["pintle_injector"]),
        chamber["interface"],
    )
    assert not old_coincidence["passed"]
    assert old_coincidence["unmatched_chamber_holes"] == BOLTS


def test_shared_chamber_datum_assembles_without_interference(chamber):
    info = export_engine_assembly(
        chamber["out"] / "engine_assembly.step",
        {k: chamber[k] for k in ("wall", "jacket", "pintle_injector")},
        interface=chamber["interface"],
    )
    gates = info["assembly_gates"]
    assert gates["component_interference"]["passed"]
    assert gates["component_interference"]["maximum_overlap_mm3"] <= 1e-6
    coincidence = gates["bolt_pattern_coincidence"]
    assert coincidence["passed"]
    assert coincidence["chamber_hole_count"] == BOLTS
    assert coincidence["max_axis_deviation_mm"] < 1e-3
    boxes = info["component_bounding_boxes_mm"]
    # Flange sealing face on the injector face plane; the jacket starts one
    # flange length downstream, flush with the flange's back face.
    assert boxes["wall"]["zmin"] == pytest.approx(0.0, abs=1e-6)
    flange_mm = chamber["interface"]["flange_length_m"] * 1000.0
    assert boxes["jacket"]["zmin"] == pytest.approx(flange_mm, abs=1e-3)
    assert boxes["pintle_injector"]["zmax"] == pytest.approx(0.0, abs=1e-6)


def test_regen_body_supersedes_liner_wall_and_separate_jacket(chamber):
    info = export_engine_assembly(
        chamber["out"] / "engine_assembly_regen.step",
        {
            "regen_wall": chamber["wall"],   # stand-in body with the flange
            "wall": chamber["wall"],
            "jacket": chamber["jacket"],
            "pintle_injector": chamber["pintle_injector"],
        },
        interface=chamber["interface"],
    )
    assert set(info["children"]) == {"regen_wall", "pintle_injector"}
    assert any("wall omitted" in n for n in info["notes"])
    assert any("jacket omitted" in n for n in info["notes"])
    assert info["assembly_gates"]["bolt_pattern_coincidence"]["chamber_child"] \
        == "regen_wall"
