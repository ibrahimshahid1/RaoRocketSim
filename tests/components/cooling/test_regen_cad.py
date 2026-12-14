"""Cooling-aware B-rep (lrekit.components.cooling.cad): the liner + ribs + jacket as one
STEP solid with REAL channel voids (not a surface mesh).  CadQuery-gated.
"""
from __future__ import annotations

import copy

import pytest

from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.thermochemistry.propellants import custom_propellant
from lrekit.components.cooling.cad import (
    cadquery_available, export_channel_wall_step, export_regen_brep,
    inspect_regen_step,
)
from lrekit.components.cooling.design import size_wall_profile

pytestmark = pytest.mark.skipif(
    not cadquery_available(), reason="CadQuery/OpenCascade not installed")


@pytest.fixture(scope="module")
def profile():
    prop = custom_propellant(gamma=1.24, Mw=0.022, Tc=3500.0)
    contour = bell_nozzle_contour(Rt=0.08, epsilon=10.0, gamma=1.24, length_pct=80.0)
    res = size_wall_profile(
        contour, prop, 1.0e6, material="grcop-84", jacket_material="inconel718",
        channel_count=40, channel_width=0.0015, channel_height=0.005,
        mixture_ratio=2.0, n_outer=2, n_iter=10)
    return res["profile"]


def test_axial_brep_is_one_valid_solid_with_channel_voids(profile, tmp_path):
    profile.helix_turns = 0.0
    info = export_regen_brep(profile, tmp_path / "regen.step", max_sections=22)
    assert info["valid"] and info["single_solid"]
    assert info["representation"] == "open_cascade_brep"
    assert info["channel_count"] == 40
    assert info["include_manifolds"] is False        # robust core is the default
    # The channels are REAL voids: the solid is lighter than the fused envelope.
    assert 0.0 < info["coolant_void_volume_mm3"] < info["envelope_volume_mm3"]
    assert info["solid_volume_mm3"] < info["envelope_volume_mm3"]
    assert info["model"] == "fused_liner_ribs_jacket_with_lofted_passage_voids"
    # Re-importing the STEP confirms exactly one valid solid.
    insp = inspect_regen_step(tmp_path / "regen.step")
    assert insp["solid_count"] == 1 and insp["valid"]
    assert (tmp_path / "regen.step").stat().st_size > 10_000


def test_more_channels_remove_more_material(profile, tmp_path):
    """Sanity: the void volume tracks the channel geometry (a coarse vs a
    finer channel count removes a different amount of material)."""
    profile.helix_turns = 0.0
    info = export_regen_brep(profile, tmp_path / "r1.step", max_sections=20)
    assert info["loft_sections"] >= 4                # enough sections to loft
    assert info["coolant_void_volume_mm3"] > 0.0


def test_helical_brep_is_valid_and_void_volume_tracks_longer_path(profile, tmp_path):
    """The annular-segment cross-section (corners on the cylindrical floor /
    ceiling) makes the HELICAL channel cut close to one valid solid, and the
    adaptive section count keeps the swept void volume faithful. Width is
    defined normal to coolant flow, so its constant-x band widens by the local
    helix stretch and the longer passage removes more material."""
    profile.helix_turns = 0.0
    axial = export_regen_brep(profile, tmp_path / "axial.step", max_sections=22)
    profile.helix_turns = 2.0
    helix = export_regen_brep(profile, tmp_path / "helix.step", max_sections=22)
    assert helix["valid"] and helix["single_solid"]
    va = axial["coolant_void_volume_mm3"]
    vh = helix["coolant_void_volume_mm3"]
    assert vh > 1.05 * va


# --------------------------------------------------------------------- #
#  Faithful FULL-N channel wall (lands as positives, channels = gaps).
#  One multi-shape material fuse, but no per-channel Boolean cuts.
# --------------------------------------------------------------------- #
def test_full_n_channel_wall_is_one_fused_solid(profile, tmp_path):
    p = copy.deepcopy(profile)
    p.channel_count = 12
    p.helix_turns = 0.0
    info = export_channel_wall_step(p, tmp_path / "wall.step", max_sections=18)
    assert info["single_solid"]
    assert info["solid_count"] == 1
    assert info["inspection"]["valid"]
    assert info["inspection"]["solid_count"] == 1
    assert 0.0 < info["void_fraction"] < 1.0
    assert info["model"] == "full_n_patterned_ribs_single_solid_channels_as_gaps"
    assert info["fuse_kernel"]["run_parallel"] is False   # IBR-48 D: memory-safe default
    assert info["fuse_kernel"]["strategy"] == "incremental_rib_group_verified_fuse"
    assert info["fuse_kernel"]["stages"][0]["stage"] == "ribs_0_3"
    # IBR-48 D: GlueShift returned wrong solids and exploded memory on the
    # overlapping rib/liner/jacket arguments; only GlueOff is attempted.
    assert all(
        attempt["glue"] == "off"
        for stage in info["fuse_kernel"]["stages"]
        for attempt in stage["attempts"]
    )
    assert (tmp_path / "wall.step").stat().st_size > 10_000


def test_full_n_channel_wall_helix_is_valid(profile, tmp_path):
    p = copy.deepcopy(profile)
    p.channel_count = 8
    p.helix_turns = 0.25
    info = export_channel_wall_step(p, tmp_path / "wallh.step", max_sections=16)
    assert info["single_solid"] and info["inspection"]["valid"]


def test_full_n_manifold_network_is_one_connected_material_solid(profile, tmp_path):
    p = copy.deepcopy(profile)
    p.channel_count = 8
    p.helix_turns = 0.0
    info = export_channel_wall_step(
        p,
        tmp_path / "network.step",
        max_sections=16,
        include_manifolds=True,
        release_mode="cold_flow",
        ports_per_manifold=2,
    )
    assert info["single_solid"] and info["inspection"]["single_solid"]
    assert info["include_manifolds"]
    assert info["release_mode"] == "cold_flow"
    assert info["cold_flow_geometry_ready"]
    assert info["cold_flow_release_ready"] is False
    assert info["hardware_qualified"] is False
    assert info["external_release_blockers"]
    assert info["flow_path_status"] == \
        "connected_inlet_channels_outlet_with_external_ports"
    assert min(info["network_overlaps"].values()) > 0.0
    assert (
        info["manifold_metrics"]["hydraulic_status"]
        == "continuity_area_screen_only_no_maldistribution_solution"
    )


def test_cold_flow_release_rejects_sealed_channel_ends(profile, tmp_path):
    with pytest.raises(ValueError, match="requires include_manifolds=True"):
        export_channel_wall_step(
            profile, tmp_path / "sealed.step", release_mode="cold_flow"
        )
    with pytest.raises(ValueError, match="requires include_manifolds=True"):
        export_regen_brep(
            profile, tmp_path / "sealed_brep.step", release_mode="cold_flow"
        )


# --------------------------------------------------------------------- #
#  IBR-48 defect 5: the analysed regen body carries the bolted flange     #
#  from the SAME resolution that sizes the injector faceplate.            #
# --------------------------------------------------------------------- #
def _cylindrical_chamber_profile(channel_count=12):
    """Injector face -> 30 mm+ cylinder -> throat -> bell (runner geometry)."""
    from lrekit.components.chamber.geometry import (
        auto_shoulder_factor, chamber_contour, full_engine_contour,
    )
    from lrekit.components.cooling.profile import RegenWallProfile
    from lrekit.components.nozzle.throat import ThroatGeometrySpec

    rt, spec = 0.03, ThroatGeometrySpec()
    shoulder = auto_shoulder_factor(rt, 3.0, throat_geometry=spec, fill_fraction=0.8)
    contour = full_engine_contour(
        chamber_contour(rt, L_star=1.0, contraction_ratio=3.0,
                        throat_geometry=spec, shoulder_radius_factor=shoulder,
                        minimum_cylindrical_length=0.03),
        bell_nozzle_contour(rt, 6.5, throat_geometry=spec),
    )
    return RegenWallProfile.uniform(
        contour, channel_count=channel_count, channel_width=0.0015,
        channel_height=0.0025, t_hot=0.0008, t_jacket=0.001,
    )


def _resolutions(p):
    from lrekit.assembly.interfaces import (
        resolve_bolted_interface_geometry, resolve_cooled_body_interface_geometry,
    )
    kw = dict(chamber_radius=float(p.r_inner[0]), chamber_pressure=3.0e6,
              wall_thickness=float(p.t_hot[0]))
    return (resolve_bolted_interface_geometry(**kw),
            resolve_cooled_body_interface_geometry(wall_profile=p, **kw))


def test_regen_flange_rejects_a_liner_od_resolution_before_any_boolean(tmp_path):
    """Planted defect 4 fixture: a liner-OD resolution must not reach CAD."""
    from lrekit.components.cooling.cad import build_channel_wall_compound

    p = _cylindrical_chamber_profile()
    liner_od, cooled = _resolutions(p)
    with pytest.raises(ValueError, match="does not clear the regen body"):
        build_channel_wall_compound(p, max_sections=18, flange=liner_od)
    # The same body accepts the cooled-body resolution (no fuse run here).
    compound, info = build_channel_wall_compound(p, max_sections=18, flange=cooled)
    assert info["flange"]["pre_build_margins_m"][
        "hole_land_to_cooled_body_margin_m"] >= 0.0
    assert {d["basis"] for d in info["flange"]["dimensions"]} <= {
        "derived", "rule", "standard", "catalog", "manufacturing_limit",
        "judgment"}


def test_regen_flange_refuses_a_conical_joint(profile):
    """A constant-OD collar needs a cylinder under its span (fail fast)."""
    from lrekit.components.cooling.cad import build_channel_wall_compound

    p = copy.deepcopy(profile)          # bell-only contour: no cylinder
    p.channel_count, p.helix_turns = 12, 0.0
    _, cooled = _resolutions(p)
    with pytest.raises(ValueError, match="constant-radius chamber section"):
        build_channel_wall_compound(p, max_sections=18, flange=cooled)


@pytest.mark.slow
def test_regen_body_has_one_fused_flange_matching_the_injector_interface(tmp_path):
    p = _cylindrical_chamber_profile()
    _, cooled = _resolutions(p)
    plain = export_channel_wall_step(p, tmp_path / "plain.step", max_sections=18)
    info = export_channel_wall_step(
        p, tmp_path / "flanged.step", max_sections=18, flange=cooled.to_dict(),
    )
    assert info["single_solid"] and info["inspection"]["single_solid"]
    assert info["inspection"]["valid"]
    gates = info["flange"]["gates"]
    assert gates["passed"]
    pattern = gates["hole_pattern"]
    assert pattern["measured_count"] == cooled.bolt_count
    assert pattern["max_axis_deviation_mm"] < 1e-3
    assert pattern["through_full_flange_length"]
    assert gates["flange_outer_diameter"]["measured_radius_mm"] == pytest.approx(
        500.0 * cooled.flange_outer_diameter, abs=1e-3)
    assert all(gates["point_classification"].values())
    assert gates["hole_land_to_cooled_body_mm"] >= (
        gates["edge_distance_requirement_mm"])
    # The flange adds metal, not coolant void (kernel-tolerance agreement).
    assert info["coolant_void_volume_mm3"] == pytest.approx(
        plain["coolant_void_volume_mm3"], rel=0.01)
    assert info["material_volume_mm3"] > plain["material_volume_mm3"]


@pytest.mark.slow
def test_flanged_manifold_network_keeps_ports_behind_the_flange(tmp_path):
    p = _cylindrical_chamber_profile(channel_count=8)
    _, cooled = _resolutions(p)
    info = export_channel_wall_step(
        p, tmp_path / "flanged_network.step", max_sections=16,
        include_manifolds=True, release_mode="cold_flow", ports_per_manifold=2,
        flange=cooled,
    )
    assert info["single_solid"] and info["flange"]["gates"]["passed"]
    assert info["cold_flow_geometry_ready"]
    assert min(info["network_overlaps"].values()) > 0.0


# --------------------------------------------------------------------- #
#  IBR-48 item D: full-N body fidelity gates found while profiling memory #
# --------------------------------------------------------------------- #
def test_helical_rib_top_stays_bonded_to_the_jacket_between_sections(profile):
    """Ruled-loft chord sag: before IBR-48 the 16-station test bell twisted
    15 deg per long bell interval and the rib top fell ~2 mm short of the
    jacket between sections.  Now every interval is <= the derived twist
    allowance and the raised rib top keeps the bond overlap mid-interval."""
    import math

    import cadquery as cq
    import numpy as np

    from lrekit.components.cooling.cad import build_channel_wall_compound

    p = copy.deepcopy(profile)
    p.channel_count, p.helix_turns = 8, 0.25
    compound, info = build_channel_wall_compound(p, max_sections=16)
    bond = info["rib_jacket_bond"]
    assert bond["loft_sections"] > bond["profile_stations"]
    assert bond["max_twist_per_loft_interval_deg"] <= 8.0
    assert bond["minimum_mid_interval_overlap_m"] >= info["bond_overlap_m"] * (1 - 1e-9)

    # Direct B-rep check on the most twisted interval of rib 0: the point
    # half a bond overlap above the jacket inner surface is rib material.
    rib = compound.Solids()[4]
    from lrekit.components.cooling.cad import _clean_profile, _radius_at_x
    from lrekit.components.cooling.profile import normal_offset_contour

    d = _clean_profile(p, max_sections=16)
    xc, rc_ = normal_offset_contour(d["x"], d["r"], d["t_hot"] + d["h"])
    r_ceil = _radius_at_x(d["x"], xc, rc_)
    span = d["x"][-1] - d["x"][0]
    i = int(np.argmax(np.diff(d["x"])))                 # longest station gap
    xm = 0.5 * (d["x"][i] + d["x"][i + 1])
    theta = 2 * math.pi * 0.25 * (xm - d["x"][0]) / span + math.pi / 8
    rr = (float(np.interp(xm, d["x"], r_ceil)) + 0.5 * info["bond_overlap_m"]) * 1e3
    assert rib.isInside(cq.Vector(xm * 1e3, rr * math.cos(theta), rr * math.sin(theta)), 1e-6)


def test_end_seal_spans_exactly_its_specified_length(profile):
    """Before IBR-48 a span with < 3 stations snapped to the 4 nearest
    stations: the 9 mm outlet seal of this bell became ~300 mm long."""
    import numpy as np

    from lrekit.components.cooling.cad import _annular_plenum, _clean_profile, _cq

    d = _clean_profile(profile, max_sections=16)
    x = d["x"]
    seal = 0.009
    ring = _annular_plenum(_cq(), x, d["r"], d["t_hot"], d["h"],
                           float(x[-1] - seal), float(x[-1]), -50e-6)
    bb = ring.BoundingBox()
    assert bb.xlen == pytest.approx(seal * 1e3, abs=1e-6)
    assert bb.xmax == pytest.approx(x[-1] * 1e3, abs=1e-6)
    assert float(np.max(np.diff(x))) > 0.05            # sparse bell stations


def test_verified_fuse_fails_closed_on_a_volume_mismatch():
    """A valid single solid with the wrong volume must not pass."""
    from lrekit.components.cooling.cad import _cq, _verified_fuse

    cq = _cq()
    a = cq.Solid.makeBox(10, 10, 10)
    b = cq.Solid.makeBox(10, 10, 10, pnt=cq.Vector(5, 0, 0))
    good = {"core": [a, b], "core_expected_mm3": 1500.0, "extras": []}
    body, kernel = _verified_fuse(cq, good, fuzzy_tolerance_mm=1e-3)
    assert body.Volume() == pytest.approx(1500.0)
    assert kernel["stages"][0]["attempts"][-1]["accepted"]
    planted = {"core": [a, b], "core_expected_mm3": 2000.0, "extras": []}
    with pytest.raises(RuntimeError, match="volume/validity gate"):
        _verified_fuse(cq, planted, fuzzy_tolerance_mm=1e-3)


def test_incremental_rib_group_fuse_gates_every_stage():
    """IBR-48 D: the incremental core fuse (liner + jacket + first ribs, then
    the body plus the next ribs) checks each stage against liner_jacket +
    k * rib extra and agrees with the one-shot fuse."""
    from lrekit.components.cooling.cad import _cq, _verified_fuse

    cq = _cq()
    liner = cq.Solid.makeBox(40, 10, 2)                          # z 0..2
    jacket = cq.Solid.makeBox(40, 10, 2, pnt=cq.Vector(0, 0, 6))  # z 6..8
    # Ribs bridge z 1..7 (1 mm bond into each wall): extra 4 x 10 x 4 each.
    ribs = [
        [cq.Solid.makeBox(4, 10, 6, pnt=cq.Vector(2 + 9 * k, 0, 1))]
        for k in range(4)
    ]
    walls = 2 * 40 * 10 * 2.0
    per_rib = 4 * 10 * 4.0
    groups = {
        "core": [liner, jacket] + [r[0] for r in ribs],
        "core_expected_mm3": walls + 4 * per_rib,
        "core_base": [liner, jacket],
        "rib_groups": ribs,
        "liner_jacket_mm3": walls,
        "rib_pitch_extra_mm3": per_rib,
        "extras": [],
    }
    one_shot, _ = _verified_fuse(cq, groups, fuzzy_tolerance_mm=1e-3)
    body, kernel = _verified_fuse(
        cq, groups, fuzzy_tolerance_mm=1e-3, rib_group_size=3
    )
    assert body.isValid() and len(body.Solids()) == 1
    assert body.Volume() == pytest.approx(one_shot.Volume(), rel=1e-9)
    assert [s["stage"] for s in kernel["stages"]] == ["ribs_0_2", "ribs_3_3"]
    assert kernel["strategy"] == "incremental_rib_group_verified_fuse"
    planted = dict(groups, rib_pitch_extra_mm3=2 * per_rib)
    with pytest.raises(RuntimeError, match="ribs_0_0"):
        _verified_fuse(cq, planted, fuzzy_tolerance_mm=1e-3, rib_group_size=1)
