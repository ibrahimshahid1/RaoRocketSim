"""IBR-48 defect 4: the chamber flange must bolt up around the cooled body.

On the regen path the runner used to hand the bolted-interface resolver the
hot-wall thickness ``t_hot`` as the wall, so the flange bore / bolt circle was
measured from the liner OD and ignored the coolant channel and the closeout
jacket.  These tests plant that defect (liner-OD resolution on a thick
channel + jacket body) and show the gate fails on it and passes once the
resolution is made around the cooled-body OD.
"""

from __future__ import annotations

import numpy as np
import pytest

from lrekit.assembly.interfaces import (
    InterfaceGeometryResolution,
    flange_body_clearance_gate,
    resolve_bolted_interface_geometry,
    resolve_cooled_body_interface_geometry,
    screen_injector_chamber_interface,
)
from lrekit.components.cooling.profile import (
    RegenWallProfile,
    cooled_body_outer_radius,
)

RC = 0.035
T_HOT = 0.0008
H = 0.005
T_JACKET = 0.002


def _contour():
    """Cylindrical chamber (joint station is a cylinder), cone, short bell."""
    x_cyl = np.linspace(0.0, 0.05, 26)
    x_con = np.linspace(0.05, 0.08, 16)[1:]
    x_div = np.linspace(0.08, 0.13, 26)[1:]
    r_cyl = np.full_like(x_cyl, RC)
    r_con = RC + (0.018 - RC) * (x_con - 0.05) / 0.03
    r_div = 0.018 + (0.040 - 0.018) * (x_div - 0.08) / 0.05
    return {
        "x": np.concatenate([x_cyl, x_con, x_div]),
        "y": np.concatenate([r_cyl, r_con, r_div]),
        "Rt": 0.018,
    }


@pytest.fixture(scope="module")
def profile():
    return RegenWallProfile.uniform(
        _contour(), channel_count=60, channel_width=0.0015,
        channel_height=H, t_hot=T_HOT, t_jacket=T_JACKET,
    )


def test_cooled_body_radius_is_liner_plus_channel_plus_jacket(profile):
    assert cooled_body_outer_radius(profile) == pytest.approx(
        RC + T_HOT + H + T_JACKET, abs=1e-12
    )
    # Over the cylindrical span the radius is constant; the window is honoured.
    assert cooled_body_outer_radius(profile, 0.0, 0.02) == pytest.approx(
        RC + T_HOT + H + T_JACKET, abs=1e-12
    )
    with pytest.raises(ValueError):
        cooled_body_outer_radius(profile, 0.02, 0.0)


def test_liner_od_resolution_fails_and_cooled_body_resolution_passes(profile):
    """Planted defect: the old runner call (wall = t_hot) vs the fix."""
    kwargs = dict(chamber_radius=RC, chamber_pressure=3.0e6, wall_thickness=T_HOT)
    body_r = cooled_body_outer_radius(profile)

    old = resolve_bolted_interface_geometry(**kwargs)
    assert old.chamber_outer_diameter_basis == "bore_plus_wall_thickness"
    assert old.chamber_outer_diameter == pytest.approx(2 * (RC + T_HOT))
    old_gate = flange_body_clearance_gate(old, body_r)
    assert old_gate.status == "fail"
    # The liner-OD bolt circle leaves less than the 1.5-hole edge land to the
    # jacket: 2.5 hole from the liner OD minus the 7 mm channel+jacket stack.
    assert old_gate.value < old_gate.limit

    new = resolve_cooled_body_interface_geometry(wall_profile=profile, **kwargs)
    assert new.chamber_outer_diameter_basis == (
        "cooled_body_outer_diameter_at_joint"
    )
    assert new.chamber_outer_diameter == pytest.approx(2 * body_r)
    new_gate = flange_body_clearance_gate(new, body_r)
    assert new_gate.status == "pass"
    assert new_gate.value >= new.edge_distance_requirement - 1e-12
    # Only the bore datum moved; the hole and flange-length rules did not.
    assert new.bolt_hole_diameter == pytest.approx(old.bolt_hole_diameter)
    assert new.flange_length == pytest.approx(old.flange_length)
    assert new.bolt_circle_diameter > old.bolt_circle_diameter


def test_cooled_body_resolution_uses_the_flange_span_maximum():
    """A jacket that thickens inside the flange span sets the bore datum."""
    contour = _contour()
    n = len(contour["x"])
    t_jacket = np.full(n, T_JACKET)
    t_jacket[1:4] = 2.0 * T_JACKET          # inside the first flange length
    profile = RegenWallProfile.uniform(
        contour, channel_count=60, channel_width=0.0015,
        channel_height=H, t_hot=T_HOT, t_jacket=t_jacket,
    )
    res = resolve_cooled_body_interface_geometry(
        wall_profile=profile, chamber_radius=RC, wall_thickness=T_HOT,
    )
    span_r = cooled_body_outer_radius(profile, 0.0, res.flange_length)
    assert span_r > cooled_body_outer_radius(profile)
    assert res.chamber_outer_diameter == pytest.approx(2 * span_r)
    assert flange_body_clearance_gate(res, span_r).status == "pass"


def test_uniform_wall_path_is_unchanged():
    res = resolve_bolted_interface_geometry(
        chamber_radius=RC, chamber_pressure=3.0e6, wall_thickness=0.002,
    )
    assert res.chamber_outer_diameter == pytest.approx(2 * (RC + 0.002))
    assert res.chamber_outer_diameter_basis == "bore_plus_wall_thickness"


def test_body_outer_diameter_cannot_be_inside_the_liner():
    with pytest.raises(ValueError, match="body_outer_diameter"):
        resolve_bolted_interface_geometry(
            chamber_radius=RC, wall_thickness=0.002,
            body_outer_diameter=2 * RC + 0.001,
        )
    with pytest.raises(TypeError):
        resolve_cooled_body_interface_geometry(
            wall_profile=None, chamber_radius=RC, body_outer_diameter=0.1,
        )


def test_screen_measures_the_bolt_land_to_the_cooled_body(profile):
    res = resolve_cooled_body_interface_geometry(
        wall_profile=profile, chamber_radius=RC, chamber_pressure=3.0e6,
        wall_thickness=T_HOT,
    )
    common = dict(
        chamber_pressure=3.0e6, chamber_radius=RC, wall_thickness=T_HOT,
        face_outer_diameter=res.face_outer_diameter,
        flange_outer_diameter=res.flange_outer_diameter,
        bolt_count=res.bolt_count,
        bolt_circle_diameter=res.bolt_circle_diameter,
        bolt_hole_diameter=res.bolt_hole_diameter,
    )
    bore_datum = screen_injector_chamber_interface(**common)
    body_datum = screen_injector_chamber_interface(
        **common, body_outer_diameter=res.chamber_outer_diameter
    )
    assert body_datum.inner_edge_distance == pytest.approx(
        res.inner_edge_distance
    )
    assert body_datum.inner_edge_distance < bore_datum.inner_edge_distance
    lands = next(g for g in body_datum.gates if g.name == "bolt_pattern_lands")
    assert lands.status == "pass"


def test_resolution_round_trips_through_its_summary_dict(profile):
    res = resolve_cooled_body_interface_geometry(
        wall_profile=profile, chamber_radius=RC, wall_thickness=T_HOT,
    )
    back = InterfaceGeometryResolution.from_dict(res.to_dict())
    assert back == res
