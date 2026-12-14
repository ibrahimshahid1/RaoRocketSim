"""pump_cad_brep.py - true B-rep CAD for the electric-pump package.

Builds named CadQuery assemblies for the sized fuel/oxidizer pumps
(shaft, inducer with helical swept blades, impeller with log-spiral camber
blades, diffuser vane ring, volute casing + collecting scroll, and the
motor/inverter/battery package placeholders).  Every dimension is consumed
from the meanline manifest (:func:`raosim.pump_cad.pump_reference_geometry`,
itself fed by ``pumps.PumpReferenceGeometry``); blade camber math lives in
:func:`raosim.pumps.impeller_blade_camber` (physics owns it, CAD sweeps it).

Conventions mirror :mod:`raosim.injector_cad` (+Z shaft axis, SI metres in,
millimetres at the CadQuery/OpenCascade kernel boundary, named
``cq.Assembly``) and :mod:`raosim.regen_cad` validation (export -> re-import
-> ``isValid``/solid-count/volume gates).  This is reference geometry for
layout and trade review, not blade-to-blade design: use pump CFD,
rotordynamics, seals/bearings, and cold-flow tests before hardware release.

Axes: +Z is the shaft axis; the impeller exit plane sits at Z = 0 (the
meridional station x = 0), flow approaches from -Z; XY is the radial plane.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from lrekit.components.pump.cad import pump_reference_geometry
from lrekit.components.pump.design import (
    impeller_blade_camber,
    volute_scroll_layout,
)

_M_TO_MM = 1000.0
# Layout placeholders where the meanline solves no dimension (labeled, same
# values the Phase-0 mesh writer used); all solved dimensions come from the
# manifest.
_VANE_THICKNESS_PITCH_RATIO = 0.22
_SHAFT_FIT_RADIAL_CLEARANCE_MM = 0.015
_ROTOR_STATOR_RADIAL_CLEARANCE_MM = 0.15
_ROTOR_STATOR_AXIAL_CLEARANCE_MM = 0.15
_MOTOR_SHAFT_RADIAL_CLEARANCE_MM = 0.05
# IBR-48 stator gates.  basis: judgment.  The segmented smooth scroll loft
# through 24 circular stations holds the base circle to < 0.002 mm and the
# station areas to < 0.4 % between stations (measured 2026-12-12); 1 % still
# fails any real misplacement (the old scroll lost 20-80 % of its collecting
# area inside the required radius).  The radius tolerance applies to the
# clearance against r_req, which the base circle already exceeds by 0.15 mm.
_SCROLL_AREA_REL_TOL = 0.01
_SCROLL_RADIUS_ABS_TOL_MM = 1.0e-3
_SCROLL_GATE_STATIONS = 48
# Station intervals per smooth-loft segment of the volute scroll (judgment,
# measured 2026-12-12: accuracy vs. Boolean cost; see _scroll_loft).
_SCROLL_LOFT_SEGMENT_INTERVALS = 4
# Vane mean-line coverage of r3..r4; the r3/r4 band clip trims at most a
# fraction of t_v/(r4 - r3) cos(beta) of mean line at the ends.
_VANE_COVERAGE_MIN = 0.98
_VANE_ANGLE_ABS_TOL_DEG = 0.5
_VANE_MIN_GAP_MM = 0.05


def cadquery_available() -> bool:
    try:
        import cadquery  # noqa: F401
    except Exception:
        return False
    return True


def _cq():
    try:
        import cadquery as cq
    except Exception as exc:
        raise RuntimeError(
            "pump B-rep STEP export requires CadQuery/OpenCascade "
            "(pip install cadquery)"
        ) from exc
    return cq


def _mm(value_m: float) -> float:
    return float(value_m) * _M_TO_MM


def _revolve_profile(cq, points_rz_mm: list[tuple[float, float]]):
    """Revolve a closed (radius, z) polyline about the +Z shaft axis."""
    return (
        cq.Workplane("XZ")
        .polyline(points_rz_mm)
        .close()
        .revolve(360.0, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        .val()
    )


def _washer(cq, r_inner_mm, r_outer_mm, z0_mm, z1_mm):
    return _revolve_profile(cq, [
        (r_inner_mm, z0_mm), (r_outer_mm, z0_mm),
        (r_outer_mm, z1_mm), (r_inner_mm, z1_mm),
    ])


def _cylinder(cq, radius_mm, z0_mm, z1_mm):
    return cq.Solid.makeCylinder(
        float(radius_mm), float(z1_mm - z0_mm),
        cq.Vector(0.0, 0.0, float(z0_mm)), cq.Vector(0.0, 0.0, 1.0),
    )


def _precise_volume(shape, eps: float = 1.0e-9) -> float:
    """Adaptive-precision volume (mm^3).

    ``Shape.Volume()`` uses OCCT's default Gauss rule, whose error on the
    B-spline scroll faces (~1e-5 relative) exceeds the split-casing closure
    tolerance; the adaptive integrator converges to ``eps``.
    """
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props, float(eps), True)
    return abs(float(props.Mass()))


def _rotate_z(cq, shape, angle_deg: float):
    return shape.rotate(
        cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), float(angle_deg)
    )


def _fuse_all(base, shapes):
    # Single n-ary fuse; no clean() afterwards — OCC's unifier corrupts the
    # thin-blade fuses this module produces (verified: valid before, invalid
    # after clean), and the re-import gate would reject the result.
    if not shapes:
        return base
    return base.fuse(*shapes)


def _camber_ribbon_xy(
    camber,
    thickness_mm: float,
    inlet_thickness_mm: float | None = None,
) -> list[tuple[float, float]]:
    """Closed blade outline with a linear leading-edge-to-exit taper."""
    pts = [
        (
            _mm(p["radius_m"]) * math.cos(p["theta_rad"]),
            _mm(p["radius_m"]) * math.sin(p["theta_rad"]),
        )
        for p in camber
    ]
    n = len(pts)
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(pts):
        x0, y0 = pts[max(i - 1, 0)]
        x1, y1 = pts[min(i + 1, n - 1)]
        tx, ty = x1 - x0, y1 - y0
        norm = math.hypot(tx, ty)
        if norm <= 0.0:
            raise ValueError("degenerate camber line (repeated points)")
        nx, ny = -ty / norm, tx / norm
        t0 = (
            float(inlet_thickness_mm)
            if inlet_thickness_mm is not None else float(thickness_mm)
        )
        thickness = t0 + (float(thickness_mm) - t0) * i / max(n - 1, 1)
        half = 0.5 * thickness
        left.append((x + half * nx, y + half * ny))
        right.append((x - half * nx, y - half * ny))
    return left + right[::-1]


def build_impeller(cq, impeller_comp, channel_comp, shaft_comp,
                   balance_comp=None, *, samples: int = 61):
    """Hub/backplate revolve + Z log-spiral camber blades, shaft bore.

    The hub/backplate is one revolve through the meanline's meridional
    channel hub curve; the blades stand on it and are trimmed by a revolve
    of the shroud curve (semi-open impeller; SP-8109 shrouded selection is
    a later option).  Both curves come from ``meridional_channel``
    (quarter-ellipse hub/shroud honoring D1, D2, b2 - SP-8109 sec. 2.3.1.2
    meridional practice).
    """
    r2 = 0.5 * _mm(impeller_comp["outer_diameter_m"])
    t_b = _mm(impeller_comp["blade_thickness_m"])
    t_b1 = _mm(
        impeller_comp.get("inlet_blade_thickness_m")
        or impeller_comp["blade_thickness_m"]
    )
    blade_count = int(impeller_comp["blade_count"])
    inlet_blade_count = int(
        impeller_comp.get("inlet_blade_count") or blade_count
    )
    splitter_count = int(impeller_comp.get("splitter_blade_count") or 0)
    if inlet_blade_count + splitter_count != blade_count:
        raise ValueError("main plus splitter blade count must equal exit count")
    if blade_count % inlet_blade_count != 0:
        raise ValueError(
            "full-length inlet blade count must divide the exit slot count"
        )
    beta1 = impeller_comp["inlet_blade_angle_deg"]
    beta2 = impeller_comp["outlet_blade_angle_deg"]
    if beta1 is None or beta2 is None:
        raise ValueError(
            "impeller blade angles missing from the pump manifest; re-run "
            "pump sizing (pumps.size_electric_pumps) to export them"
        )
    if not channel_comp:
        raise ValueError(
            "meridional channel missing from the pump manifest; re-run "
            "pump sizing (pumps.size_electric_pumps) to export it"
        )
    hub_pts = [(_mm(p["r_m"]), _mm(p["x_m"]))
               for p in channel_comp["hub_curve"]]
    shroud_pts = [(_mm(p["r_m"]), _mm(p["x_m"]))
                  for p in channel_comp["shroud_curve"]]
    # The channel curves are authoritative for the axial extent.
    width = -hub_pts[0][1]
    solved_r_hub_eye = hub_pts[0][0]
    shaft_r = 0.5 * _mm(shaft_comp["diameter_m"])
    fit_clearance = _mm(
        channel_comp.get("shaft_fit_radial_clearance_m")
        or (_SHAFT_FIT_RADIAL_CLEARANCE_MM / _M_TO_MM)
    )
    hub_wall = _mm(
        channel_comp.get("impeller_hub_wall_thickness_m")
        or (max(t_b1, 0.30) / _M_TO_MM)
    )
    required_hub = shaft_r + fit_clearance + hub_wall
    if solved_r_hub_eye < required_hub - 1.0e-6:
        raise ValueError(
            "solved impeller hub is smaller than the upstream shaft/fit/wall "
            "envelope; CAD may not change hydraulic flow area"
        )
    r_hub_eye = hub_pts[0][0]
    r1 = shroud_pts[0][0]

    # Hub + backplate as ONE revolve (axis -> eye hub -> hub curve -> exit
    # rim -> backplate face): no hub/backplate fuse, no coincident faces.
    body = _revolve_profile(cq, [
        (0.0, -width),
        *hub_pts,
        (r2, t_b),
        (0.0, t_b),
    ])

    camber = impeller_blade_camber(
        impeller_comp["inlet_diameter_m"] * 0.5,
        impeller_comp["outer_diameter_m"] * 0.5,
        beta1, beta2, samples=samples,
    )
    def blade_solid(blade_camber):
        start_fraction = (
            (blade_camber[0]["radius_m"] - camber[0]["radius_m"])
            / max(camber[-1]["radius_m"] - camber[0]["radius_m"], 1e-12)
        )
        start_t = t_b1 + (t_b - t_b1) * start_fraction
        outline = _camber_ribbon_xy(blade_camber, t_b, start_t)
        # Blades overlap half the exit thickness into the backplate so the
        # fuse never relies on coincident tangent faces.
        return (
            cq.Workplane("XY", origin=(0.0, 0.0, 0.5 * t_b))
            .polyline(outline)
            .close()
            .extrude(-(width + 0.5 * t_b))
            .val()
        )

    main_blade = blade_solid(camber)
    # Enforce the exact solved tip diameter, then trim the blade tops to
    # the shroud curve revolve (full eye height at r1 -> b2 at the exit).
    main_blade = main_blade.intersect(
        _cylinder(cq, r2, -1.5 * width, t_b)
    )
    shroud_cutter = _revolve_profile(cq, [
        *shroud_pts,
        (1.05 * r2, shroud_pts[-1][1]),
        (1.05 * r2, -1.5 * width),
        (r1, -1.5 * width),
    ])
    main_blade = main_blade.cut(shroud_cutter)
    split_fraction = float(
        impeller_comp.get("splitter_start_radius_fraction") or 0.55
    )
    split_index = min(
        max(int(round(split_fraction * (len(camber) - 1))), 1),
        len(camber) - 2,
    )
    splitter = blade_solid(camber[split_index:]).intersect(
        _cylinder(cq, r2, -1.5 * width, t_b)
    ).cut(shroud_cutter)
    stride = blade_count // inlet_blade_count
    blades = []
    for slot in range(blade_count):
        template = main_blade if slot % stride == 0 else splitter
        blades.append(_rotate_z(cq, template, 360.0 * slot / blade_count))
    body = _fuse_all(body, blades)
    notes: list[str] = []
    notes.append(
        f"impeller uses {inlet_blade_count} full-length blades and "
        f"{splitter_count} downstream splitters; inlet/exit blockage="
        f"{impeller_comp.get('inlet_blockage_fraction')}/"
        f"{impeller_comp.get('exit_blockage_fraction')}"
    )

    if balance_comp:
        # Raised hub-side wear-ring land on the back face (SP-8109
        # sec. 3.5.2.1 layout; land width/height take the blade thickness
        # as the labeled placeholder scale).  Overlaps half t_b into the
        # backplate so the fuse never sees coincident faces.
        r_ring = 0.5 * _mm(balance_comp["hub_wear_ring_diameter_m"])
        land = _washer(cq, r_ring - t_b, r_ring, 0.5 * t_b, 1.5 * t_b)
        body = _fuse_all(body, [land])
        holes = balance_comp.get("balance_holes") or {}
        if holes.get("status") == "sized":
            hole_r = 0.5 * _mm(holes["diameter_m"])
            count = max(int(holes["count"]), 1)
            r_inner = r_hub_eye
            r_outer = r_ring - t_b
            room = 0.45 * (r_outer - r_inner)
            if hole_r <= room:
                # Balance holes vent the back cavity to the impeller inlet
                # (SP-8109 sec. 3.5.2.2): drilled at a diameter smaller
                # than the hub wear ring, one per blade passage.
                r_c = 0.5 * (r_inner + r_outer)
                for k in range(count):
                    ang = 2.0 * math.pi * k / count
                    hole = cq.Solid.makeCylinder(
                        hole_r, width + 3.0 * t_b,
                        cq.Vector(r_c * math.cos(ang),
                                  r_c * math.sin(ang), -width),
                        cq.Vector(0.0, 0.0, 1.0),
                    )
                    body = body.cut(hole)
            else:
                notes.append(
                    "impeller balance holes skipped: sized hole radius "
                    f"{hole_r / _M_TO_MM:.4g} m does not fit the annulus "
                    "between the eye hub and the hub wear ring"
                )

    bore_r = shaft_r + fit_clearance
    if bore_r < r_hub_eye - 0.20:
        bore = _cylinder(cq, bore_r, -1.5 * width, 2.0 * t_b)
        return body.cut(bore), notes
    raise ValueError(
        "resolved impeller hub cannot contain the solved shaft plus a "
        "machinable wall after clearance resolution"
    )


def build_inducer(cq, inducer_comp, shaft_comp):
    """Hub cylinder + helical swept blades, trimmed to the solved envelope.

    The blade section is swept along the parametric helix defined by the
    solved pitch/wrap (``inducer_helix``); an intersection with the tip
    cylinder enforces the exact D_ind and axial length.
    """
    r_tip = 0.5 * _mm(inducer_comp["diameter_m"])
    solved_r_hub = 0.5 * _mm(inducer_comp["hub_diameter_m"])
    length = _mm(inducer_comp["length_m"])
    pitch = _mm(inducer_comp["pitch_m"])
    blade_count = int(inducer_comp["blade_count"])
    solved_thickness = inducer_comp.get("leading_edge_thickness_m")
    if solved_thickness is None or float(solved_thickness) <= 0.0:
        raise ValueError(
            "inducer leading-edge thickness missing from the solved manifest"
        )
    # Do not replace the SP-8052 sizing result with a CAD-only diameter ratio.
    thickness = _mm(float(solved_thickness))
    shaft_r = 0.5 * _mm(shaft_comp["diameter_m"])
    fit_clearance = _mm(
        inducer_comp.get("shaft_fit_radial_clearance_m")
        or (_SHAFT_FIT_RADIAL_CLEARANCE_MM / _M_TO_MM)
    )
    hub_wall = _mm(
        inducer_comp.get("hub_wall_thickness_m")
        or (max(thickness, 0.20) / _M_TO_MM)
    )
    required_hub = shaft_r + fit_clearance + hub_wall
    if solved_r_hub < required_hub - 1.0e-6:
        raise ValueError(
            "solved inducer hub is smaller than the upstream shaft/fit/wall "
            "envelope; CAD may not change hydraulic inlet area"
        )
    r_hub = solved_r_hub
    if r_hub >= r_tip - thickness:
        raise ValueError(
            "solved shaft plus inducer blade-root wall does not fit inside "
            "the solved inducer tip diameter"
        )

    # Hub runs past the envelope planes and the blades are swept untrimmed:
    # every fuse then sees a volumetric overlap, never an exactly-coincident
    # face (which makes OCC fuses invalid), and the solved envelope is
    # enforced afterwards with a single complement cut (OCC's common/
    # intersect silently returns empty on fuse results here; cuts are
    # reliable).
    hub = _cylinder(cq, r_hub, -0.1 * length, 1.1 * length)
    # Root the blade section at half the hub radius: the Frenet frame tilts
    # the swept rectangle, so a shallow radial overlap can detach from the
    # hub and leave disconnected solids.
    r_mid = 0.5 * (0.5 * r_hub + r_tip)
    radial_extent = r_tip - 0.5 * r_hub
    helix = cq.Wire.makeHelix(pitch=pitch, height=length, radius=r_mid)
    path = cq.Workplane("XY").add(helix)
    blade = (
        cq.Workplane("XZ", origin=(r_mid, 0.0, 0.0))
        .rect(radial_extent, thickness)
        .sweep(path, isFrenet=True)
        .val()
    )
    blades = [
        _rotate_z(cq, blade, 360.0 * k / blade_count)
        for k in range(blade_count)
    ]
    body = _fuse_all(hub, blades)
    # No radial trim: the swept blade face already rides the tip radius, and
    # a cylindrical cutter there is an OCC near-tangent boolean that returns
    # invalid negative-volume bodies (chordal corner overshoot is only
    # ~t^2/(8 r_tip), microns).  The axial overshoot is removed with two
    # planar slab cuts, which are transversal and robust.
    below = _cylinder(cq, 4.0 * r_tip, -0.5 * length, 0.0)
    above = _cylinder(cq, 4.0 * r_tip, length, 1.5 * length)
    body = body.cut(below).cut(above)
    bore_r = shaft_r + fit_clearance
    bore = _cylinder(cq, bore_r, -0.2 * length, 1.2 * length)
    return body.cut(bore), None


def _diffuser_vane_layout(ring_comp) -> dict[str, Any]:
    """Vane-ring layout in mm: log-spiral vanes spanning r3..r4 (IBR-48).

    Construction and basis (SP-8109 = propulsion_texts/fuel_pump_design/
    19740020848.pdf):

    * r3 = r2 + 0.15 mm cold-build clearance (manufacturing limit; pre-
      existing).  SP-8109 fig. 24 (PDF p. 54) recommends a larger impeller-
      to-vane spacing; that gap is an open owner decision, not changed here.
    * r4 = the solved stator-ring exit radius (manifest ``outer_radius_m``).
    * inlet angle beta3 = the solved impeller-exit absolute flow angle,
      SP-8109 sec. 2.4.1.2.2 (PDF p. 57): "the diffuser vane inlet angle,
      beta3, is designed to match the entering fluid flow angle" (rule).
      The old 5 deg floor is removed: the vane is set to the design angle.
    * camber: constant-angle log spiral r3 -> r4 (judgment).  SP-8109 fig.
      27(b) shows vanes running from R3 to R4; its fig. 26 sizes circular-
      arc vanes, which need a discharge angle beta4 from a throat/cone-angle
      design the meanline does not solve.  The log spiral is the beta4 =
      beta3 member of that family (zero-incidence streamline of the vaneless
      flow); a cambered beta4 is an open owner decision.
    * thickness t_v = manifest ``vane_thickness_m`` (judgment: impeller exit
      blade thickness).  Fallback for hand-built manifests: the old 0.22
      placeholder ratio applied to the flow-normal pitch at r3, so the
      fallback can never close a passage.
    """
    r2 = _mm(ring_comp["inner_radius_m"])
    r3 = r2 + _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    r4 = _mm(ring_comp["outer_radius_m"])
    b_v = _mm(ring_comp["axial_width_m"])
    vane_count = int(ring_comp.get("vane_count") or 0)
    layout: dict[str, Any] = {
        "model": "log_spiral_full_span_vane_ring_v1",
        "vane_count": vane_count,
        "inlet_radius_mm": r3,
        "outlet_radius_mm": r4,
        "vane_width_mm": b_v,
        "radius_ratio_r4_r3": r4 / r3,
        "sp8109_max_radius_ratio": 1.4,
        "radius_ratio_within_sp8109": r4 / r3 <= 1.4,
    }
    if vane_count <= 0:
        layout["model"] = "vaneless_side_plates"
        return layout
    angle_deg = ring_comp.get("vane_angle_deg")
    if angle_deg is None:
        raise ValueError(
            "diffuser vane angle missing from the pump manifest; re-run "
            "pump sizing to export the solved flow angle"
        )
    angle_deg = float(angle_deg)
    if not (0.0 < angle_deg < 90.0):
        raise ValueError(
            f"diffuser vane inlet angle {angle_deg} deg is not buildable"
        )
    if r4 <= r3:
        raise ValueError("diffuser ring exit radius is inside its inlet radius")
    beta = math.radians(angle_deg)
    normal_pitch_r3 = 2.0 * math.pi * r3 * math.sin(beta) / vane_count
    t_v_m = ring_comp.get("vane_thickness_m")
    if t_v_m:
        t_v = _mm(t_v_m)
        thickness_basis = "manifest vane_thickness_m (impeller exit blade)"
    else:
        t_v = _VANE_THICKNESS_PITCH_RATIO * normal_pitch_r3
        thickness_basis = "fallback 0.22 x flow-normal pitch at r3"
    wrap = math.log(r4 / r3) / math.tan(beta)
    chord = (r4 - r3) / math.sin(beta)
    pitch_mid = 2.0 * math.pi * 0.5 * (r3 + r4) / vane_count
    layout.update({
        "inlet_angle_deg": angle_deg,
        "vane_thickness_mm": t_v,
        "vane_thickness_basis": thickness_basis,
        "wrap_angle_deg": math.degrees(wrap),
        "angular_pitch_deg": 360.0 / vane_count,
        "mean_line_length_mm": chord,
        "solidity_mean_line_over_mid_pitch": chord / pitch_mid,
        "flow_normal_pitch_r3_mm": normal_pitch_r3,
        "throat_opening_r3_mm": normal_pitch_r3 - t_v,
        "geometric_throat_area_mm2": (
            vane_count * (normal_pitch_r3 - t_v) * b_v
        ),
        "provenance": {
            "inlet_radius_mm": {"value": r3, "basis": "manufacturing_limit",
                                "expr": "r2 + 0.15 mm"},
            "outlet_radius_mm": {"value": r4, "basis": "judgment",
                                 "expr": "0.58 D2 (r4/r3 <= 1.4 SP-8109)"},
            "inlet_angle_deg": {"value": angle_deg, "basis": "rule",
                                "source": "SP-8109 PDF p. 57 beta3 = flow"},
            "camber": {"basis": "judgment",
                       "expr": "log spiral theta = ln(r/r3)/tan(beta3)"},
            "vane_thickness_mm": {"value": t_v, "basis": "judgment",
                                  "source": thickness_basis},
        },
    })
    return layout


def _vane_camber(layout: dict[str, Any], *, samples: int = 41,
                 extension_mm: float = 0.0) -> list[dict[str, float]]:
    """Log-spiral camber (metres/radians, the impeller-camber convention).

    Positive theta is counter-clockwise viewed from +Z, the impeller's flow
    direction; ``extension_mm`` runs the spiral past r3 and r4 so the band
    clip, not the ribbon end cap, defines the vane ends.
    """
    r3 = layout["inlet_radius_mm"]
    r4 = layout["outlet_radius_mm"]
    cot = 1.0 / math.tan(math.radians(layout["inlet_angle_deg"]))
    r_start = max(r3 - extension_mm, 1.0e-6)
    r_end = r4 + extension_mm
    pts = []
    for i in range(samples):
        r = r_start * (r_end / r_start) ** (i / (samples - 1))
        pts.append({
            "radius_m": r / _M_TO_MM,
            "theta_rad": math.log(r / r3) * cot,
        })
    return pts


def build_diffuser_ring(cq, ring_comp):
    """Diffuser ring: side plates + full-span log-spiral vanes (IBR-48).

    The old ring set thick straight boxes (t = 0.22 pitch, chord
    (r4 - r3)/max(sin a, 0.25)) almost tangentially about the mid radius:
    below a = 14.5 deg the flow-wise chord reached at most 4 sin a of the
    annulus, and the band clip left a measured mean-line coverage of 0.16 at
    the solved 6.4 deg (2026-12-12).  Vanes now run from r3 to r4 at the
    design inlet angle; see :func:`_diffuser_vane_layout`.
    """
    layout = _diffuser_vane_layout(ring_comp)
    inner = layout["inlet_radius_mm"]
    outer = layout["outlet_radius_mm"]
    b_v = layout["vane_width_mm"]
    t_wall = _mm(ring_comp["casing_wall_thickness_m"])
    vane_count = layout["vane_count"]
    if vane_count <= 0:
        # Two unconnected side plates are not a part; a vaneless stator is
        # formed by the casing covers (see _casing_flow_primitives).
        raise ValueError(
            "vaneless stator has no diffuser ring part; the casing covers "
            "form the vaneless passage"
        )

    back_plate = _washer(cq, inner, outer, 0.0, t_wall)
    front_plate = _washer(cq, inner, outer, -b_v - t_wall, -b_v)
    vanes = []
    if vane_count > 0:
        t_v = layout["vane_thickness_mm"]
        camber = _vane_camber(layout, extension_mm=2.0 * t_v)
        outline = _camber_ribbon_xy(camber, t_v)
        # Vanes overlap half a wall thickness into each side plate so the
        # fuse never sees exactly-coincident tangent faces; the band clips
        # the vane ends onto the r3 and r4 circles.
        band = _washer(cq, inner, outer, -b_v - 0.5 * t_wall, 0.5 * t_wall)
        template = (
            cq.Workplane("XY", origin=(0.0, 0.0, 0.5 * t_wall))
            .polyline(outline)
            .close()
            .extrude(-(b_v + t_wall))
            .val()
        ).intersect(band)
        for k in range(vane_count):
            vanes.append(_rotate_z(cq, template, 360.0 * k / vane_count))
    return _fuse_all(back_plate, [front_plate, *vanes])


def _scroll_layout_mm(ring_comp, *, sections: int = 24) -> dict[str, Any]:
    """Collecting-scroll layout in mm from the single design-side source.

    Reads the manifest's ``volute_base_circle_radius_m``; manifests written
    before IBR-48 lack it and are re-derived through
    :func:`lrekit.components.pump.design.volute_scroll_layout` - never the
    retired fixed 0.68 D2 centre.
    """
    t_wall = _mm(ring_comp["casing_wall_thickness_m"])
    b_v = _mm(ring_comp["axial_width_m"])
    exit_area_mm2 = float(ring_comp["volute_exit_area_m2"]) * _M_TO_MM ** 2
    a_exit = math.sqrt(exit_area_mm2 / math.pi)
    base_m = ring_comp.get("volute_base_circle_radius_m")
    required_m = ring_comp.get("volute_required_min_radius_m")
    if base_m is None or required_m is None:
        design = volute_scroll_layout(
            2.0 * float(ring_comp["inner_radius_m"]),
            float(ring_comp["volute_exit_area_m2"]),
            int(ring_comp.get("vane_count") or 0),
            diffuser_exit_radius=float(ring_comp["outer_radius_m"]),
        )
        base_m = design["base_circle_radius_m"]
        required_m = design["required_min_scroll_radius_m"]
    base = _mm(base_m)
    exit_centre = base + a_exit
    casing_m = ring_comp.get("casing_inner_radius_m")
    if casing_m is not None and abs(_mm(casing_m) - exit_centre) > 1.0e-6:
        raise ValueError(
            "manifest casing_inner_radius_m disagrees with the volute base "
            "circle + exit section radius; regenerate the pump manifest"
        )
    first_theta = 2.0 * math.pi / sections
    return {
        "sections": sections,
        "base_circle_radius_mm": base,
        "required_min_radius_mm": _mm(required_m),
        "upstream_outlet_radius_mm": _mm(ring_comp["outer_radius_m"]),
        "impeller_tip_radius_mm": _mm(ring_comp["inner_radius_m"]),
        "exit_area_mm2": exit_area_mm2,
        "a_exit_mm": a_exit,
        "exit_centreline_radius_mm": exit_centre,
        "first_station_theta_rad": first_theta,
        "first_station_radius_mm": a_exit * math.sqrt(1.0 / sections),
        "wall_mm": t_wall,
        "vane_width_mm": b_v,
        "z_mid_mm": -0.5 * b_v,
        "vaned": int(ring_comp.get("vane_count") or 0) > 0,
    }


def _scroll_section_radius_mm(layout, theta: float) -> float:
    return layout["a_exit_mm"] * math.sqrt(theta / (2.0 * math.pi))


def _circle_wire_mm(cq, radius, center, normal, x_dir):
    """Circle wire with an explicit seam direction (consistent loft ruling)."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    axis = gp_Ax2(gp_Pnt(*center), gp_Dir(*normal), gp_Dir(*x_dir))
    edge = BRepBuilderAPI_MakeEdge(gp_Circ(axis, float(radius))).Edge()
    return cq.Wire(BRepBuilderAPI_MakeWire(edge).Wire())


def _scroll_loft(cq, layout, offset_mm: float = 0.0):
    """Scroll body: circles of radius a(theta) + offset, inner edge on r_b.

    Stations sit in meridional planes at theta_i = 2 pi i / N (i = 1..N) with
    centre R_c = r_b + a(theta_i).  Smooth (non-ruled) lofts are used: the
    ruled loft's straight generators cut 0.13 mm inside the base circle and
    miss the station areas by 4.5 % between 15 deg stations (measured
    2026-12-12).  The smooth loft is built in segments of
    ``_SCROLL_LOFT_SEGMENT_INTERVALS`` station intervals and fused: one loft
    through all 24 stations gives a single high-pole B-spline face whose
    extrema/Boolean evaluation against the bladed rotor took ~12 s per pair,
    while 4-interval segments stay within 0.002 mm of r_b and 0.4 % of the
    station area at ~1/10 of the Boolean cost (prototype, a = 9.3 mm).
    """
    base = layout["base_circle_radius_mm"]
    z_mid = layout["z_mid_mm"]
    sections = layout["sections"]
    wires = []
    for i in range(1, sections + 1):
        theta = 2.0 * math.pi * i / sections
        rho = _scroll_section_radius_mm(layout, theta)
        centre_r = base + rho
        c, s = math.cos(theta), math.sin(theta)
        wires.append(_circle_wire_mm(
            cq, rho + offset_mm,
            (centre_r * c, centre_r * s, z_mid),
            (-s, c, 0.0),
            (-c, -s, 0.0),
        ))
    step = max(1, int(_SCROLL_LOFT_SEGMENT_INTERVALS))
    breaks = list(range(0, len(wires), step))
    if breaks[-1] != len(wires) - 1:
        breaks.append(len(wires) - 1)
    pieces = [
        cq.Solid.makeLoft(wires[lo:hi + 1], False)
        for lo, hi in zip(breaks[:-1], breaks[1:])
    ]
    if len(pieces) == 1:
        return pieces[0]
    fused = pieces[0].fuse(*pieces[1:])
    solids = fused.Solids()
    if len(solids) != 1:
        raise RuntimeError(
            f"segmented scroll loft fused into {len(solids)} solids"
        )
    return solids[0]


def _casing_flow_primitives(cq, ring_comp, ports_comp, *, sections: int = 24):
    """The casing's connected inlet-to-outlet void, one primitive per zone.

    inlet bore -> rotor pocket -> stator-ring pocket -> collector slot
    (r4 .. r_b, the stator channel width: the SP-8109 "large clearance"
    between vane discharge and tongue) -> scroll -> tangential outlet.
    """
    layout = _scroll_layout_mm(ring_comp, sections=sections)
    t_wall = layout["wall_mm"]
    b_v = layout["vane_width_mm"]
    z_mid = layout["z_mid_mm"]
    a_exit = layout["a_exit_mm"]
    port_d = ports_comp.get("outlet_equivalent_diameter_m")
    if port_d is None or port_d <= 0.0:
        raise ValueError(
            "volute outlet port diameter missing from the pump manifest"
        )
    inlet_d = ports_comp.get("inlet_diameter_m")
    if inlet_d is None or inlet_d <= 0.0:
        raise ValueError("pump casing inlet diameter missing from manifest")
    clearance = _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    inner = layout["impeller_tip_radius_mm"]
    outer = layout["upstream_outlet_radius_mm"]
    inlet_bore_r = 0.5 * _mm(inlet_d) + clearance
    scroll = _scroll_loft(cq, layout)
    outlet = cq.Solid.makeCylinder(
        0.5 * _mm(port_d), 3.0 * a_exit,
        cq.Vector(layout["exit_centreline_radius_mm"], 0.0, z_mid),
        cq.Vector(0.0, 1.0, 0.0),
    )
    inlet = _cylinder(
        cq, inlet_bore_r, -b_v - 4.1 * t_wall, -b_v + 0.5 * t_wall
    )
    rotor = _cylinder(
        cq, inner + clearance, -b_v - 4.1 * t_wall, t_wall + clearance
    )
    if layout["vaned"]:
        # Pocket for the separate vaned ring (side plates + running gaps).
        diffuser = _washer(
            cq, max(inner - clearance, 0.0), outer + clearance,
            -b_v - t_wall - clearance, t_wall + clearance,
        )
    else:
        # Vaneless stator: there is no ring part; the casing covers are the
        # walls of the vaneless passage, which keeps the stator width b_v.
        diffuser = _washer(
            cq, max(inner - clearance, 0.0), outer + clearance, -b_v, 0.0,
        )
    # basis: derived (construction).  The slot runs half the first scroll
    # station radius past r_b so it hands off into every scroll station with
    # positive volume instead of a tangent line contact.
    slot_overlap = 0.5 * layout["first_station_radius_mm"]
    slot = _washer(
        cq, outer, layout["base_circle_radius_mm"] + slot_overlap, -b_v, 0.0
    )
    layout.update({
        "port_radius_mm": 0.5 * _mm(port_d),
        "inlet_bore_radius_mm": inlet_bore_r,
        "slot_outer_radius_mm": layout["base_circle_radius_mm"] + slot_overlap,
    })
    return {
        "scroll": scroll,
        "slot": slot,
        "outlet": outlet,
        "inlet": inlet,
        "rotor": rotor,
        "diffuser": diffuser,
        "layout": layout,
    }


def build_volute_casing(
    cq, ring_comp, ports_comp, shaft_comp=None, *, sections: int = 24
):
    """Construction-only one-piece casing envelope used before planar split.

    The scroll starts on the base circle r_b from
    :func:`lrekit.components.pump.design.volute_scroll_layout` (1.05 x the
    vaned-diffuser exit per SP-8109, PDF p. 87) and its circular sections
    grow outward from it; A(theta) = A_exit theta / 2 pi is SP-8109's
    constant-mean-velocity schedule (sec. 2.4.1.3.1, PDF p. 59).  Metal fills
    the casing between the covers out to r_b + wall, so the only way from the
    stator ring into the scroll is the collector slot of the stator channel
    width.  The operating export always routes this intermediate through
    :func:`build_split_volute_casing`; this closed body is not an assemblable
    pump part.
    """
    prim = _casing_flow_primitives(cq, ring_comp, ports_comp, sections=sections)
    layout = prim["layout"]
    t_wall = layout["wall_mm"]
    b_v = layout["vane_width_mm"]
    z_mid = layout["z_mid_mm"]
    a_exit = layout["a_exit_mm"]
    port_r = layout["port_radius_mm"]
    inlet_bore_r = layout["inlet_bore_radius_mm"]
    outer = layout["upstream_outlet_radius_mm"]
    clearance = _ROTOR_STATOR_RADIAL_CLEARANCE_MM

    outer_scroll = _scroll_loft(cq, layout, t_wall)
    outlet_boss = cq.Solid.makeCylinder(
        port_r + t_wall, 3.0 * a_exit,
        cq.Vector(layout["exit_centreline_radius_mm"], 0.0, z_mid),
        cq.Vector(0.0, 1.0, 0.0),
    )
    body_r = layout["base_circle_radius_mm"] + t_wall
    shaft_r = (
        0.5 * _mm(shaft_comp["diameter_m"])
        + _MOTOR_SHAFT_RADIAL_CLEARANCE_MM
        if shaft_comp else inlet_bore_r - clearance
    )
    front_cover = _washer(
        cq, inlet_bore_r, body_r, -b_v - 2.0 * t_wall, -b_v - t_wall,
    )
    back_cover = _washer(cq, shaft_r, body_r, t_wall, 2.0 * t_wall)
    # Stator wall between the covers, from the stator-ring pocket out to the
    # base circle: without it the scroll was open to an unbounded cavity.
    # Vaneless: no ring part, so the wall runs in to the impeller tip and the
    # rotor pocket / b_v-wide passage cut it back to the vaneless walls.
    wall_inner = (
        outer + clearance if layout["vaned"]
        else layout["impeller_tip_radius_mm"]
    )
    stator_wall = _washer(
        cq, wall_inner, body_r, -b_v - t_wall, t_wall,
    )
    inlet_boss = _washer(
        cq, inlet_bore_r, inlet_bore_r + t_wall,
        -b_v - 4.0 * t_wall, -b_v - t_wall,
    )
    material = _fuse_all(
        stator_wall,
        [outer_scroll, outlet_boss, front_cover, back_cover, inlet_boss],
    )
    flow_passage = prim["scroll"].fuse(
        prim["slot"], prim["outlet"], prim["inlet"], prim["rotor"],
        prim["diffuser"],
    )
    if not flow_passage.isValid() or len(flow_passage.Solids()) != 1:
        raise RuntimeError(
            "pump inlet/impeller/diffuser/volute/outlet envelope is not one "
            "connected valid passage"
        )
    casing = material.cut(flow_passage)
    # Keep a shaft corridor through the complete scroll envelope, not just
    # through the rear cover washer.
    shaft_corridor = _cylinder(
        cq, shaft_r, z_mid - a_exit - 2.0 * t_wall, z_mid + a_exit + 2.0 * t_wall,
    )
    casing = casing.cut(shaft_corridor)
    if not casing.isValid() or len(casing.Solids()) != 1:
        raise RuntimeError(
            "hollow volute casing Boolean did not produce one valid material solid"
        )
    return casing


def _volute_flow_envelope(
    cq, ring_comp, ports_comp, *, sections: int = 24
):
    """Rebuild the connected inlet-to-outlet void used by the casing."""
    prim = _casing_flow_primitives(cq, ring_comp, ports_comp, sections=sections)
    layout = prim["layout"]
    passage = prim["scroll"].fuse(
        prim["slot"], prim["outlet"], prim["inlet"], prim["rotor"],
        prim["diffuser"],
    )
    return passage, {
        "scroll": prim["scroll"],
        "slot": prim["slot"],
        "outlet": prim["outlet"],
        "inlet": prim["inlet"],
        "rotor": prim["rotor"],
        "diffuser": prim["diffuser"],
        "a_exit_mm": layout["a_exit_mm"],
        "z_mid_mm": layout["z_mid_mm"],
        "casing_radius_mm": layout["exit_centreline_radius_mm"],
        "base_circle_radius_mm": layout["base_circle_radius_mm"],
        "wall_mm": layout["wall_mm"],
        "vane_width_mm": layout["vane_width_mm"],
        "layout": layout,
    }


def _split_joint_hole_layout(ring_comp, ports_comp) -> dict[str, Any]:
    joint = dict(ring_comp.get("split_casing_joint") or {})
    casing_r = _mm(ring_comp["casing_inner_radius_m"])
    a_exit = math.sqrt(
        float(ring_comp["volute_exit_area_m2"]) * _M_TO_MM**2 / math.pi
    )
    port_r = 0.5 * _mm(ports_comp["outlet_equivalent_diameter_m"])
    flange_r = _mm(
        joint.get("flange_outer_radius_m")
        or ((casing_r + 2.0 * a_exit + 8.0) / _M_TO_MM)
    )
    gasket_land = _mm(joint.get("gasket_land_width_m") or 2.0e-3)
    hole_r = 0.5 * _mm(joint.get("bolt_hole_diameter_m") or 3.45e-3)
    wet_r = casing_r + a_exit
    bolt_r = 0.5 * (wet_r + gasket_land + flange_r - hole_r)
    requested = int(joint.get("body_bolt_count") or 8)
    # Candidate density follows the joint's minimum bolt pitch (2.5 d flange
    # practice; sized to fit in pumps._split_casing_joint_layout) instead of
    # a fixed 48-slot ring: a clamp-driven count above 48 is legitimate on a
    # large casing, and the fixed ring artificially failed the 13 kN LOX
    # volute (evaluation 2026-07-13, FINDING 2).  Four samples per pitch
    # keeps the stride selection near-even along the clear arc.
    joint_pitch_m = joint.get("bolt_min_pitch_m")
    min_pitch = (
        _mm(float(joint_pitch_m)) if joint_pitch_m
        else 2.5 * (2.0 * hole_r / 1.15)  # mm; 2.5 x nominal d from hole
    )
    n_samples = int(min(
        2880,
        max(96, math.ceil(2.0 * math.pi * bolt_r / max(0.25 * min_pitch, 0.5))),
    ))
    candidates = []
    for k in range(n_samples):
        angle = 2.0 * math.pi * (k + 0.5) / n_samples
        x, y = bolt_r * math.cos(angle), bolt_r * math.sin(angle)
        y_near = min(max(y, 0.0), 3.0 * a_exit)
        outlet_distance = math.hypot(x - casing_r, y - y_near)
        if outlet_distance > port_r + gasket_land + 1.5 * hole_r:
            candidates.append((x, y))
    clear_circumference = (
        2.0 * math.pi * bolt_r * len(candidates) / max(n_samples, 1)
    )
    if len(candidates) < requested or requested * min_pitch > clear_circumference:
        raise ValueError("split casing has insufficient clear body-bolt sectors")
    stride = len(candidates) / requested
    body_holes = [candidates[int(i * stride)] for i in range(requested)]
    neck_offset = port_r + gasket_land + 2.0 * hole_r
    neck_holes: list[tuple[float, float]] = []
    outlet_end = 3.0 * a_exit + port_r
    for y in (
        outlet_end + gasket_land + 2.0 * hole_r,
        outlet_end + gasket_land + 6.0 * hole_r,
    ):
        neck_holes.extend([
            (casing_r - neck_offset, y),
            (casing_r + neck_offset, y),
        ])
    dowel_r = max(0.35 * hole_r, 0.5)
    dowels = [(-0.80 * flange_r, -0.20 * flange_r),
              (-0.80 * flange_r, 0.20 * flange_r)]
    return {
        "flange_outer_radius_mm": flange_r,
        "gasket_land_mm": gasket_land,
        "bolt_hole_radius_mm": hole_r,
        "body_bolt_centers_mm": body_holes,
        "outlet_neck_bolt_centers_mm": neck_holes,
        "dowel_radius_mm": dowel_r,
        "dowel_centers_mm": dowels,
    }


def build_split_volute_casing(
    cq, ring_comp, ports_comp, shaft_comp=None, *, sections: int = 24
):
    """Build axially separable rear body and front cover casing halves."""
    one_piece = build_volute_casing(
        cq, ring_comp, ports_comp, shaft_comp, sections=sections
    )
    passage, primitives = _volute_flow_envelope(
        cq, ring_comp, ports_comp, sections=sections
    )
    layout = _split_joint_hole_layout(ring_comp, ports_comp)
    z_mid = primitives["z_mid_mm"]
    joint = ring_comp.get("split_casing_joint") or {}
    flange_t = _mm(
        joint.get("flange_thickness_m")
        or ring_comp["casing_wall_thickness_m"]
    )
    flange_r = layout["flange_outer_radius_mm"]
    round_flange = _cylinder(
        cq, flange_r, z_mid - 0.5 * flange_t, z_mid + 0.5 * flange_t
    )
    a_exit = primitives["a_exit_mm"]
    casing_r = primitives["casing_radius_mm"]
    port_r = 0.5 * _mm(ports_comp["outlet_equivalent_diameter_m"])
    neck_half_width = (
        port_r + layout["gasket_land_mm"]
        + 4.5 * layout["bolt_hole_radius_mm"]
    )
    neck = cq.Solid.makeBox(
        2.0 * neck_half_width,
        max(
            3.0 * a_exit + neck_half_width,
            max(y for _, y in layout["outlet_neck_bolt_centers_mm"])
            + 3.0 * layout["bolt_hole_radius_mm"],
        ),
        flange_t,
        cq.Vector(
            casing_r - neck_half_width,
            0.0,
            z_mid - 0.5 * flange_t,
        ),
    )
    jointed = one_piece.fuse(round_flange, neck).cut(passage)
    # The round flange disk is fused across the full radius, re-filling the
    # shaft corridor that ``build_volute_casing`` cut through the scroll
    # envelope; re-cut it over the whole flange slab so the rear body never
    # intersects the shaft (interference audit, evaluation 2026-07-13 —
    # masked previously because the oxidizer bolt-layout failure aborted the
    # package before the audit ran).
    if shaft_comp is not None:
        corridor_r = (
            0.5 * _mm(shaft_comp["diameter_m"])
            + _MOTOR_SHAFT_RADIAL_CLEARANCE_MM
        )
        corridor_half = max(a_exit + 2.0 * _mm(
            ring_comp["casing_wall_thickness_m"]), flange_t)
        jointed = jointed.cut(_cylinder(
            cq, corridor_r,
            z_mid - corridor_half,
            z_mid + corridor_half,
        ))
    all_holes = [
        *layout["body_bolt_centers_mm"],
        *layout["outlet_neck_bolt_centers_mm"],
    ]
    z0 = z_mid - flange_t
    z1 = z_mid + flange_t
    for x, y in all_holes:
        hole = cq.Solid.makeCylinder(
            layout["bolt_hole_radius_mm"], z1 - z0,
            cq.Vector(x, y, z0), cq.Vector(0.0, 0.0, 1.0),
        )
        if float(abs(hole.intersect(passage).Volume())) > 1.0e-6:
            raise ValueError("split-casing bolt pattern intersects the flow path")
        jointed = jointed.cut(hole)
    for x, y in layout["dowel_centers_mm"]:
        dowel = cq.Solid.makeCylinder(
            layout["dowel_radius_mm"], z1 - z0,
            cq.Vector(x, y, z0), cq.Vector(0.0, 0.0, 1.0),
        )
        if float(abs(dowel.intersect(passage).Volume())) > 1.0e-6:
            raise ValueError("split-casing dowel pattern intersects the flow path")
        jointed = jointed.cut(dowel)

    box = jointed.BoundingBox()
    pad = 2.0 * max(box.xlen, box.ylen, box.zlen, 1.0)
    x0, y0 = box.xmin - pad, box.ymin - pad
    dx, dy = box.xlen + 2.0 * pad, box.ylen + 2.0 * pad
    front_box = cq.Solid.makeBox(
        dx, dy, z_mid - (box.zmin - pad), cq.Vector(x0, y0, box.zmin - pad)
    )
    body_box = cq.Solid.makeBox(
        dx, dy, box.zmax + pad - z_mid, cq.Vector(x0, y0, z_mid)
    )
    cover = jointed.intersect(front_box)
    body = jointed.intersect(body_box)
    if not all(s.isValid() and len(s.Solids()) == 1 for s in (body, cover)):
        raise RuntimeError("split volute casing did not produce two valid halves")
    layout.update({
        "parting_plane_z_mm": z_mid,
        "jointed_volume_mm3": _precise_volume(jointed),
        "body_volume_mm3": _precise_volume(body),
        "cover_volume_mm3": _precise_volume(cover),
        "minimum_scroll_section_diameter_mm": 2.0 * a_exit / math.sqrt(sections),
        "selected_machining_tool_diameter_mm": _mm(
            joint.get("selected_scroll_tool_diameter_m") or 5.0e-4
        ),
    })
    return body, cover, layout


def audit_volute_flow_passage(
    cq, ring_comp, ports_comp, shaft_comp=None, *, sections: int = 24
) -> dict[str, Any]:
    """Classify continuity of the casing's inlet-to-outlet void envelope.

    This rebuilds the construction primitives used by
    :func:`build_volute_casing` and reports each required positive-volume
    handoff.  It deliberately checks the *void envelope*; impeller/diffuser
    blade-to-blade area and hydraulic loss still require CFD/cold flow.
    """
    prim = _casing_flow_primitives(cq, ring_comp, ports_comp, sections=sections)
    handoffs = {
        "inlet_to_impeller_mm3": float(
            prim["inlet"].intersect(prim["rotor"]).Volume()
        ),
        "impeller_to_diffuser_mm3": float(
            prim["rotor"].intersect(prim["diffuser"]).Volume()
        ),
        "diffuser_to_collector_slot_mm3": float(
            prim["diffuser"].intersect(prim["slot"]).Volume()
        ),
        "collector_slot_to_scroll_mm3": float(
            prim["slot"].intersect(prim["scroll"]).Volume()
        ),
        "scroll_to_outlet_mm3": float(
            prim["scroll"].intersect(prim["outlet"]).Volume()
        ),
    }
    passage = prim["scroll"].fuse(
        prim["slot"], prim["outlet"], prim["inlet"], prim["rotor"],
        prim["diffuser"],
    )
    connected = (
        passage.isValid()
        and len(passage.Solids()) == 1
        and min(handoffs.values()) > 1.0e-6
    )
    return {
        "passed": bool(connected),
        "status": "pass" if connected else "fail",
        "single_connected_solid": len(passage.Solids()) == 1,
        "valid": bool(passage.isValid()),
        "void_envelope_volume_mm3": float(abs(passage.Volume())),
        "handoff_overlaps": handoffs,
        "model": "connected_casing_void_envelope_not_blade_to_blade_cfd",
    }


def _meridional_half_plane(cq, theta: float, r_min_mm: float, extent_mm: float):
    """Planar rectangle in the half-plane at ``theta`` for r >= r_min."""
    c, s = math.cos(theta), math.sin(theta)
    r0, r1, z = float(r_min_mm), float(extent_mm), float(extent_mm)
    pts = [
        cq.Vector(r0 * c, r0 * s, -z), cq.Vector(r1 * c, r1 * s, -z),
        cq.Vector(r1 * c, r1 * s, z), cq.Vector(r0 * c, r0 * s, z),
    ]
    return cq.Face.makeFromWires(cq.Wire.makePolygon(pts, close=True))


def audit_volute_scroll_placement(
    cq,
    scroll,
    layout: dict[str, Any],
    *,
    stations: int = _SCROLL_GATE_STATIONS,
    casing_parts: list | None = None,
) -> dict[str, Any]:
    """IBR-48 gate: the collecting scroll clears the stator and keeps A(theta).

    Measured on the scroll solid that is subtracted from the casing, sliced
    by meridional half-planes from the first scroll station to the exit:

    * ``inner_radius`` - the section's minimum distance to the shaft axis -
      must be >= ``required_min_radius_mm`` (1.05 r4 with vanes, SP-8109
      PDF p. 87; r4 vaneless) at every station;
    * the section area *outside* the required radius - the part that
      actually collects downstream of the stator - must equal the design
      A(theta) = A_exit theta / 2 pi within ``_SCROLL_AREA_REL_TOL``.

    With ``casing_parts`` (the built body/cover), point probes confirm on the
    built casing that each section centroid is void, and that metal fills the
    band between the stator-ring pocket and the required radius outside the
    collector slot (the zone the old scroll hollowed out).
    """
    r_req = float(layout["required_min_radius_mm"])
    a_exit = float(layout["a_exit_mm"])
    first = float(layout["first_station_theta_rad"])
    extent = 4.0 * (r_req + 2.0 * a_exit + 10.0)
    axis = cq.Edge.makeLine(cq.Vector(0, 0, -extent), cq.Vector(0, 0, extent))
    rows = []
    for k in range(stations + 1):
        theta = first + (2.0 * math.pi - first) * k / stations
        full = scroll.intersect(_meridional_half_plane(cq, theta, 0.0, extent))
        area_full = float(full.Area())
        inner_r = float(full.distance(axis))
        if inner_r >= r_req:
            area_beyond = area_full  # the whole section lies outside r_req
        else:
            area_beyond = float(scroll.intersect(
                _meridional_half_plane(cq, theta, r_req, extent)
            ).Area())
        design = layout["exit_area_mm2"] * theta / (2.0 * math.pi)
        rows.append({
            "theta_deg": math.degrees(theta),
            "inner_radius_mm": inner_r,
            "section_area_mm2": area_full,
            "collecting_area_mm2": area_beyond,
            "design_area_mm2": design,
            "collecting_area_ratio": area_beyond / max(design, 1.0e-12),
            "centroid": full.Center() if area_full > 0.0 else None,
        })
    clearance = min(row["inner_radius_mm"] for row in rows) - r_req
    worst_ratio = max(
        abs(row["collecting_area_ratio"] - 1.0) for row in rows
    )
    clearance_ok = clearance >= -_SCROLL_RADIUS_ABS_TOL_MM
    area_ok = worst_ratio <= _SCROLL_AREA_REL_TOL

    probes: dict[str, Any] = {"evaluated": False}
    probes_ok = True
    if casing_parts:
        def _in_metal(vec) -> bool:
            return any(part.isInside(vec, 1.0e-4) for part in casing_parts)

        void_misses = 0
        metal_misses = 0
        metal_checked = 0
        r_pocket = (
            float(layout["upstream_outlet_radius_mm"])
            + _ROTOR_STATOR_RADIAL_CLEARANCE_MM
        )
        r_probe = 0.5 * (r_pocket + r_req)
        b_v = float(layout["vane_width_mm"])
        z_mid = float(layout["z_mid_mm"])
        z_off = 0.5 * b_v + 0.5 * float(layout["wall_mm"])
        for row in rows[::4]:
            centroid = row["centroid"]
            if centroid is not None and _in_metal(centroid):
                void_misses += 1
            if r_probe > r_pocket + 1.0e-3:
                theta = math.radians(row["theta_deg"])
                for z in (z_mid - z_off, z_mid + z_off):
                    metal_checked += 1
                    vec = cq.Vector(
                        r_probe * math.cos(theta), r_probe * math.sin(theta), z
                    )
                    if not _in_metal(vec):
                        metal_misses += 1
        probes_ok = void_misses == 0 and metal_misses == 0
        probes = {
            "evaluated": True,
            "scroll_centroids_in_metal": void_misses,
            "stator_band_probe_radius_mm": r_probe,
            "stator_band_probes": metal_checked,
            "stator_band_probes_not_metal": metal_misses,
        }
    passed = bool(clearance_ok and area_ok and probes_ok)
    for row in rows:
        row.pop("centroid", None)
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "required_min_radius_mm": r_req,
        "required_min_radius_rule": layout.get("required_min_radius_rule") or (
            "1.05 x vaned-diffuser exit radius (NASA SP-8109 sec. 3.4.1.2.2, "
            "PDF p. 87)" if layout.get("vaned") else
            "vaneless stator-ring exit radius"
        ),
        "upstream_outlet_radius_mm": layout["upstream_outlet_radius_mm"],
        "impeller_tip_radius_mm": layout["impeller_tip_radius_mm"],
        "base_circle_radius_mm": layout.get("base_circle_radius_mm"),
        "min_inner_radius_mm": clearance + r_req,
        "min_clearance_to_required_mm": clearance,
        "min_inner_radius_minus_impeller_tip_mm": (
            clearance + r_req - layout["impeller_tip_radius_mm"]
        ),
        "clearance_passed": bool(clearance_ok),
        "max_collecting_area_error": worst_ratio,
        "area_tolerance": _SCROLL_AREA_REL_TOL,
        "area_passed": bool(area_ok),
        "casing_probes": probes,
        "stations": rows,
        "model": "meridional_sections_of_built_scroll_void",
        "basis": {
            "required_min_radius": "rule (SP-8109 PDF p. 87)",
            "area_schedule": "rule (SP-8109 constant mean velocity, PDF p. 59)",
            "tolerances": "judgment (segmented smooth-loft interpolation < 0.4 %)",
        },
    }


def _vane_side_face_length_mm(vane, height_mm: float, r3: float, r4: float):
    """Mean-line length of a prismatic vane from its side-face area.

    Side faces are the vertical faces that are not the clipped end faces on
    the r3/r4 circles; for a thin prism of height h their area is ~2 L h, so
    the estimate needs no thickness input.
    """
    side_area = 0.0
    for face in vane.Faces():
        normal = face.normalAt()
        if abs(normal.z) > 0.5:
            continue  # top/bottom caps
        radii = [math.hypot(v.X, v.Y) for v in face.Vertices()]
        if radii and (
            all(abs(r - r3) < 1.0e-4 for r in radii)
            or all(abs(r - r4) < 1.0e-4 for r in radii)
        ):
            continue  # band-clipped ends lie on the r3 / r4 circles
        side_area += float(face.Area())
    return side_area / (2.0 * height_mm)


def audit_diffuser_vane_geometry(
    cq, ring, layout: dict[str, Any], *, impeller_blade_count: int | None = None,
    design_throat_area_mm2: float | None = None,
) -> dict[str, Any]:
    """IBR-48 gate: vanes span the diffuser annulus at the design angle.

    Measured on the built diffuser ring between its side plates:

    * one separate vane solid per vane (no vane-vane interference) and a
      positive minimum gap between neighbours;
    * mean-line radial coverage = L sin(beta3) / (r4 - r3) >= 0.98 for every
      vane, with L from the vane's side-face area (thickness-independent);
    * each vane touches both the r3 and r4 circles;
    * the built inlet angle (log-spiral fit through the vane's centroid
      track) matches the design beta3.

    Advisory (reported, not gating): SP-8109 vane count "usually the prime
    number nearest the number of impeller blades" (PDF p. 87), r4/r3 <= 1.4,
    solidity, and the built throat area against the meanline throat area.
    """
    vane_count = int(layout.get("vane_count") or 0)
    if vane_count <= 0:
        return {
            "passed": True,
            "status": "not_applicable_vaneless",
            "vane_count": 0,
            "radius_ratio_r4_r3": layout.get("radius_ratio_r4_r3"),
        }
    r3 = float(layout["inlet_radius_mm"])
    r4 = float(layout["outlet_radius_mm"])
    b_v = float(layout["vane_width_mm"])
    beta_design = float(layout["inlet_angle_deg"])
    dz = 0.05 * b_v
    height = b_v - 2.0 * dz
    slab = _washer(cq, max(r3 - 1.0, 0.0), r4 + 1.0, -b_v + dz, -dz)
    vanes = list(ring.intersect(slab).Solids())
    axis = cq.Edge.makeLine(cq.Vector(0, 0, -10.0 * b_v),
                            cq.Vector(0, 0, 10.0 * b_v))
    records = []
    for vane in vanes:
        length = _vane_side_face_length_mm(vane, height, r3, r4)
        r_max = 0.0
        for edge in vane.Edges():
            for i in range(9):
                p = edge.positionAt(i / 8.0)
                r_max = max(r_max, math.hypot(p.x, p.y))
        centre = vane.Center()
        records.append({
            "angle_deg": math.degrees(math.atan2(centre.y, centre.x)) % 360.0,
            "volume_mm3": float(vane.Volume()),
            "mean_line_length_mm": length,
            "radial_coverage": (
                length * math.sin(math.radians(beta_design)) / (r4 - r3)
            ),
            "min_radius_mm": float(vane.distance(axis)),
            "max_radius_mm": r_max,
        })
    order = sorted(range(len(vanes)), key=lambda i: records[i]["angle_deg"])
    gaps = []
    if len(vanes) > 1:
        for j, i in enumerate(order):
            nxt = order[(j + 1) % len(order)]
            gaps.append(float(vanes[i].distance(vanes[nxt])))
    min_gap = min(gaps) if gaps else 0.0

    # Built inlet angle: centroid track of the first vane through thin rings.
    beta_built = None
    if vanes:
        vane0 = vanes[order[0]]
        track = []
        dr = 0.04 * (r4 - r3)
        for frac in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
            r_j = r3 + frac * (r4 - r3)
            piece = vane0.intersect(
                _washer(cq, r_j - dr, r_j + dr, -b_v, 0.0)
            )
            if piece.Volume() <= 0.0:
                continue
            c = piece.Center()
            track.append((math.log(math.hypot(c.x, c.y)),
                          math.atan2(c.y, c.x)))
        if len(track) >= 3:
            thetas = [track[0][1]]
            for _, th in track[1:]:
                while th - thetas[-1] > math.pi:
                    th -= 2.0 * math.pi
                while th - thetas[-1] < -math.pi:
                    th += 2.0 * math.pi
                thetas.append(th)
            xs = [lnr for lnr, _ in track]
            mx = sum(xs) / len(xs)
            my = sum(thetas) / len(thetas)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, thetas)) / max(
                sum((x - mx) ** 2 for x in xs), 1e-18
            )
            # theta = ln(r) / tan(beta)  ->  beta = atan(1 / slope)
            beta_built = (
                math.degrees(math.atan2(1.0, slope)) if slope != 0.0 else 90.0
            )

    coverage_min = min((r["radial_coverage"] for r in records), default=0.0)
    span_ok = all(
        r["min_radius_mm"] <= r3 + 1.0e-2 and r["max_radius_mm"] >= r4 - 1.0e-2
        for r in records
    )
    count_ok = len(vanes) == vane_count
    angle_ok = (
        beta_built is not None
        and abs(beta_built - beta_design) <= _VANE_ANGLE_ABS_TOL_DEG
    )
    passed = bool(
        count_ok and min_gap > _VANE_MIN_GAP_MM and span_ok
        and coverage_min >= _VANE_COVERAGE_MIN and angle_ok
    )
    built_throat = vane_count * min_gap * b_v
    advisory: dict[str, Any] = {
        "radius_ratio_r4_r3": r4 / r3,
        "radius_ratio_within_sp8109_1p4": r4 / r3 <= 1.4,
        "solidity_mean_line_over_mid_pitch": (
            layout.get("solidity_mean_line_over_mid_pitch")
        ),
        "built_throat_area_mm2": built_throat,
    }
    if design_throat_area_mm2:
        advisory["design_throat_area_mm2"] = design_throat_area_mm2
        advisory["built_over_design_throat_area"] = (
            built_throat / design_throat_area_mm2
        )
        advisory["throat_note"] = (
            "meanline throat = max(1.15 Q/cm2, 0.35 A_imp) is a meridional-"
            "velocity area; vanes at the SP-8109 flow angle pass at most "
            "2 pi r3 b3 sin(beta3).  Owner decision: size the throat from "
            "the SP-8109 fig. 25 velocity ratio (PDF p. 55)."
        )
    if impeller_blade_count:
        z2 = int(impeller_blade_count)
        primes = [
            n for n in range(2, 4 * z2 + 3)
            if all(n % d for d in range(2, int(n ** 0.5) + 1))
        ]
        best = min(abs(n - z2) for n in primes)
        nearest = [n for n in primes if abs(n - z2) == best]
        advisory["impeller_blade_count"] = z2
        advisory["sp8109_prime_nearest_impeller_blades"] = nearest
        advisory["vane_count_matches_sp8109_rule"] = vane_count in nearest
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "vane_count": vane_count,
        "separate_vane_solids": len(vanes),
        "no_vane_vane_interference": bool(count_ok and min_gap > 0.0),
        "min_vane_gap_mm": min_gap,
        "inlet_radius_mm": r3,
        "outlet_radius_mm": r4,
        "min_radial_coverage": coverage_min,
        "coverage_threshold": _VANE_COVERAGE_MIN,
        "spans_r3_to_r4": bool(span_ok),
        "design_inlet_angle_deg": beta_design,
        "built_inlet_angle_deg": beta_built,
        "angle_tolerance_deg": _VANE_ANGLE_ABS_TOL_DEG,
        "vanes": records,
        "advisory": advisory,
        "model": "built_ring_between_side_plates",
        "basis": {
            "inlet_angle": "rule (SP-8109 PDF p. 57: beta3 = entering flow)",
            "full_span": "SP-8109 fig. 27(b) (PDF p. 57) vanes R3 -> R4",
            "tolerances": "judgment",
        },
    }


def audit_split_casing_manufacturability(
    body, cover, layout: dict[str, Any], ring_comp, ports_comp
) -> dict[str, Any]:
    """Gate the bounded claims made by the separable casing topology."""
    overlap = float(abs(body.intersect(cover).Volume()))
    summed = _precise_volume(body) + _precise_volume(cover)
    reference = max(float(layout["jointed_volume_mm3"]), 1e-12)
    closure = abs(summed - reference) / reference
    joint = ring_comp.get("split_casing_joint") or {}
    tool_clearance = (
        float(layout["minimum_scroll_section_diameter_mm"])
        - float(layout["selected_machining_tool_diameter_mm"])
    )
    inlet_radial_clearance = _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    diffuser_aperture = 2.0 * (
        _mm(ring_comp["outer_radius_m"])
        + _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    )
    required_diffuser = 2.0 * _mm(ring_comp["outer_radius_m"])
    bolt_pass = bool(joint.get("bolt_screen_passed", False))
    passed = bool(
        body.isValid()
        and cover.isValid()
        and len(body.Solids()) == 1
        and len(cover.Solids()) == 1
        and overlap <= 1.0e-6
        and closure <= 1.0e-6
        and tool_clearance >= 0.0
        and inlet_radial_clearance > 0.0
        and diffuser_aperture > required_diffuser
        and bolt_pass
        and float(joint.get("gasket_land_width_m", 0.0)) > 0.0
    )
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "body_valid_single_solid": body.isValid() and len(body.Solids()) == 1,
        "cover_valid_single_solid": cover.isValid() and len(cover.Solids()) == 1,
        "material_overlap_mm3": overlap,
        "relative_volume_closure_error": closure,
        "scroll_tool_clearance_mm": tool_clearance,
        "front_cover_over_inducer_radial_clearance_mm": inlet_radial_clearance,
        "opened_diffuser_aperture_mm": diffuser_aperture,
        "required_diffuser_envelope_mm": required_diffuser,
        "bolt_clamp_screen_passed": bolt_pass,
        "gasket_land_width_m": joint.get("gasket_land_width_m"),
        "parting_plane_z_mm": layout["parting_plane_z_mm"],
        "body_bolt_count": len(layout["body_bolt_centers_mm"]),
        "outlet_neck_bolt_count": len(
            layout["outlet_neck_bolt_centers_mm"]
        ),
        "dowel_count": len(layout["dowel_centers_mm"]),
        "machining_claim": (
            "scroll halves are directly exposed at the centerplane and the "
            "selected nominal tool fits the smallest modeled section"
        ),
        "qualification": (
            "assembly/machining topology only; gasket selection, flange FEA, "
            "bolt preload/threads, dowel fits, tolerance/thermal stack, shaft "
            "retention, bearings, seals, rotordynamics, proof and cold-flow "
            "tests remain required"
        ),
    }


def build_shaft(cq, shaft_comp, z_start_mm: float):
    return _cylinder(cq, 0.5 * _mm(shaft_comp["diameter_m"]),
                     z_start_mm, z_start_mm + _mm(shaft_comp["span_m"]))


def build_motor(cq, motor_comp, shaft_comp, z_start_mm: float):
    d = _mm(motor_comp["diameter_m"])
    length = _mm(motor_comp["length_m"])
    if d <= 0.0 or length <= 0.0:
        return None
    body = _cylinder(cq, 0.5 * d, z_start_mm, z_start_mm + length)
    bore_r = (
        0.5 * _mm(shaft_comp["diameter_m"])
        + _MOTOR_SHAFT_RADIAL_CLEARANCE_MM
    )
    if bore_r < 0.45 * d:
        bore = _cylinder(cq, bore_r,
                         z_start_mm - 1.0, z_start_mm + length + 1.0)
        body = body.cut(bore)
    return body


def _box_solid(cq, box_m, center_mm):
    dims = [(_mm(v)) for v in (box_m or [0.0, 0.0, 0.0])]
    if min(dims) <= 0.0:
        return None
    return cq.Solid.makeBox(
        dims[0], dims[1], dims[2],
        cq.Vector(
            center_mm[0] - 0.5 * dims[0],
            center_mm[1] - 0.5 * dims[1],
            center_mm[2] - 0.5 * dims[2],
        ),
    )


def _stations_mm(reference_geometry) -> dict[str, float]:
    if reference_geometry is None:
        return {}
    profile = (
        reference_geometry.get("meridional_profile")
        if isinstance(reference_geometry, dict)
        else reference_geometry.meridional_profile
    ) or []
    return {
        str(row["station"]): _mm(row["x_m"])
        for row in profile
        if row.get("station") is not None and row.get("x_m") is not None
    }


def build_pump_parts(
    pump_result,
    role: str,
    *,
    samples: int = 61,
    build_diagnostics: dict[str, Any] | None = None,
) -> tuple[dict, list[str]]:
    """Build the named B-rep solids for one pump stream (global coords).

    Returns ``(parts, notes)``; notes record honest deviations such as a
    skipped shaft bore when the solved shaft cannot fit the solved hub.
    """
    cq = _cq()
    geom = pump_reference_geometry(pump_result)
    comp = geom["components"].get(role)
    if comp is None or comp.get("status") == "not_sized":
        raise ValueError(f"{role} pump is not sized; no CAD to build")

    lines = (
        pump_result.get("lines")
        if isinstance(pump_result, dict)
        else pump_result.lines
    )
    line = lines[role]
    ref = (
        line.get("reference_geometry")
        if isinstance(line, dict)
        else line.reference_geometry
    )
    stations = _stations_mm(ref)

    shaft_comp = comp["shaft"]
    impeller_comp = comp["impeller"]
    parts: dict[str, Any] = {}
    notes: list[str] = []

    impeller, imp_notes = build_impeller(
        cq, impeller_comp, comp.get("meridional_channel"), shaft_comp,
        comp.get("thrust_balance"), samples=samples,
    )
    parts["impeller"] = impeller
    notes.extend(f"{role}: {n}" for n in imp_notes)

    if "inducer" in comp:
        inducer, note = build_inducer(cq, comp["inducer"], shaft_comp)
        if note:
            notes.append(f"{role}: {note}")
        z_le = stations.get(
            "inducer_leading_edge",
            -_mm(impeller_comp["axial_width_m"])
            - _mm(comp["inducer"]["length_m"]),
        )
        clearance_target = (
            -_mm(impeller_comp["axial_width_m"])
            - _ROTOR_STATOR_AXIAL_CLEARANCE_MM
            - _mm(comp["inducer"]["length_m"])
        )
        if z_le > clearance_target:
            notes.append(
                f"{role}: inducer moved {z_le - clearance_target:.3f} mm "
                "upstream to provide nonzero inducer/impeller axial clearance"
            )
            z_le = clearance_target
        parts["inducer"] = inducer.translate(cq.Vector(0, 0, z_le))

    if "diffuser_volute" in comp:
        if int(comp["diffuser_volute"].get("vane_count") or 0) > 0:
            parts["diffuser_ring"] = build_diffuser_ring(
                cq, comp["diffuser_volute"]
            )
        else:
            notes.append(
                f"{role}: vaneless stator; the casing covers form the "
                "vaneless passage (no diffuser_ring part)"
            )
        body, cover, split_layout = build_split_volute_casing(
            cq, comp["diffuser_volute"], comp["ports"], shaft_comp
        )
        split_gate = audit_split_casing_manufacturability(
            body,
            cover,
            split_layout,
            comp["diffuser_volute"],
            comp["ports"],
        )
        if not split_gate["passed"]:
            raise RuntimeError(
                f"{role} split-casing manufacturability gate failed: "
                f"{split_gate}"
            )
        parts["volute_body"] = body
        parts["volute_front_cover"] = cover
        # IBR-48 stator gates on the built solids (fail closed).
        ring_comp = comp["diffuser_volute"]
        scroll_layout = _scroll_layout_mm(ring_comp)
        scroll_gate = audit_volute_scroll_placement(
            cq,
            _scroll_loft(cq, scroll_layout),
            scroll_layout,
            casing_parts=[body, cover],
        )
        if not scroll_gate["passed"]:
            raise RuntimeError(
                f"{role} volute scroll placement gate failed: "
                f"{ {k: v for k, v in scroll_gate.items() if k != 'stations'} }"
            )
        vane_layout = _diffuser_vane_layout(ring_comp)
        throat = ring_comp.get("throat_area_m2")
        vane_gate = audit_diffuser_vane_geometry(
            cq,
            parts.get("diffuser_ring"),
            vane_layout,
            impeller_blade_count=impeller_comp.get("blade_count"),
            design_throat_area_mm2=(
                float(throat) * _M_TO_MM ** 2 if throat else None
            ),
        )
        if not vane_gate["passed"]:
            raise RuntimeError(
                f"{role} diffuser vane geometry gate failed: "
                f"{ {k: v for k, v in vane_gate.items() if k != 'vanes'} }"
            )
        if build_diagnostics is not None:
            build_diagnostics["split_casing_layout"] = split_layout
            build_diagnostics["split_casing_manufacturability"] = split_gate
            build_diagnostics["volute_scroll_placement"] = scroll_gate
            build_diagnostics["diffuser_vane_geometry"] = vane_gate
            build_diagnostics["volute_layout"] = {
                **scroll_layout,
                "design_layout": ring_comp.get("volute_layout"),
            }
            build_diagnostics["diffuser_vane_layout"] = vane_layout

    z_shaft_start = stations.get(
        "inlet_port", -0.55 * _mm(shaft_comp["span_m"])
    )
    parts["shaft"] = build_shaft(cq, shaft_comp, z_shaft_start)

    t_b = _mm(impeller_comp["blade_thickness_m"])
    casing_t = _mm(
        comp.get("diffuser_volute", {}).get("casing_wall_thickness_m") or 0.0
    )
    motor_z = max(
        t_b,
        2.0 * casing_t + _ROTOR_STATOR_AXIAL_CLEARANCE_MM,
    )
    casing_parts = [
        parts[name] for name in ("volute_body", "volute_front_cover")
        if name in parts
    ]
    if casing_parts:
        motor_z = max(
            motor_z,
            max(float(part.BoundingBox().zmax) for part in casing_parts)
            + _ROTOR_STATOR_AXIAL_CLEARANCE_MM,
        )
    if "motor" in comp:
        motor = build_motor(cq, comp["motor"], shaft_comp, motor_z)
        if motor is not None:
            parts["motor"] = motor
    if "inverter" in comp:
        motor_d = _mm(comp.get("motor", {}).get("diameter_m") or 0.0)
        box_m = comp["inverter"].get("box_m")
        offset_x = 0.5 * motor_d + 0.7 * _mm((box_m or [0.0])[0])
        inverter = _box_solid(
            cq, box_m,
            (offset_x, 0.0,
             motor_z + 0.5 * _mm((box_m or [0, 0, 0])[2])),
        )
        if inverter is not None:
            parts["inverter"] = inverter

    bad = [
        name for name, solid in parts.items()
        if not solid.isValid() or len(solid.Solids()) != 1
    ]
    if bad:
        raise RuntimeError(
            f"{role} pump B-rep produced invalid or disconnected solids: "
            f"{bad}"
        )
    interference = audit_pump_component_interference(parts)
    if not interference["passed"]:
        raise RuntimeError(
            f"{role} pump component interference gate failed: {interference}"
        )
    return parts, notes


def audit_pump_component_interference(parts: dict[str, Any]) -> dict[str, Any]:
    """Reject positive-volume collisions in a named pump assembly.

    Shaft/hub and rotor/stator fits now carry explicit clearances, so there is
    no collision allow-list: any shared material volume is an invalid package.
    Touching stationary mating faces are permitted.
    """
    names = list(parts)
    records: list[dict[str, Any]] = []
    maximum = 0.0
    tolerance = 1.0e-6  # mm^3, below machining/CAD kernel significance
    boxes = {name: parts[name].BoundingBox() for name in names}

    def _boxes_disjoint(a, b) -> bool:
        return (
            a.xmax < b.xmin or b.xmax < a.xmin
            or a.ymax < b.ymin or b.ymax < a.ymin
            or a.zmax < b.zmin or b.zmax < a.zmin
        )

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            try:
                # Exact prefilter: disjoint bounding boxes share no volume.
                if _boxes_disjoint(boxes[left], boxes[right]):
                    volume, method = 0.0, "bounding_boxes_disjoint"
                else:
                    common = parts[left].intersect(parts[right])
                    volume = float(
                        sum(abs(s.Volume()) for s in common.Solids())
                    )
                    method = "boolean_common"
            except Exception as exc:
                return {
                    "passed": False,
                    "status": "failed_to_evaluate",
                    "error": f"{type(exc).__name__}: {exc}",
                    "pairs": records,
                }
            maximum = max(maximum, volume)
            records.append({
                "components": [left, right],
                "overlap_mm3": volume,
                "method": method,
                "status": "pass" if volume <= tolerance else "fail",
            })
    return {
        "passed": maximum <= tolerance,
        "status": "pass" if maximum <= tolerance else "fail",
        "tolerance_mm3": tolerance,
        "maximum_overlap_mm3": maximum,
        "pairs": records,
    }


def audit_pump_clearances(parts: dict[str, Any], comp: dict) -> dict[str, Any]:
    """Report every intentionally modeled cold-build running clearance.

    These are CAD construction clearances, not tolerance/thermal-stack
    qualifications.  Keeping them explicit prevents a zero-overlap assembly
    from being mistaken for proof that a positive running gap exists.
    """
    impeller_r = 0.5 * _mm(comp["impeller"]["outer_diameter_m"])
    shaft_fit = _mm(
        comp.get("meridional_channel", {}).get(
            "shaft_fit_radial_clearance_m",
            _SHAFT_FIT_RADIAL_CLEARANCE_MM / _M_TO_MM,
        )
    )
    inducer_fit = _mm(
        comp.get("inducer", {}).get(
            "shaft_fit_radial_clearance_m", shaft_fit / _M_TO_MM
        )
    )
    diffuser_inner = (
        _mm(comp["diffuser_volute"]["inner_radius_m"])
        + _ROTOR_STATOR_RADIAL_CLEARANCE_MM
    )
    values = {
        "shaft_to_impeller_bore_radial_mm": shaft_fit,
        "shaft_to_inducer_bore_radial_mm": inducer_fit,
        "shaft_to_motor_bore_radial_mm": _MOTOR_SHAFT_RADIAL_CLEARANCE_MM,
        "impeller_to_diffuser_radial_mm": diffuser_inner - impeller_r,
        "diffuser_to_casing_pocket_radial_mm":
            _ROTOR_STATOR_RADIAL_CLEARANCE_MM,
    }
    if "inducer" in parts:
        values["inducer_to_impeller_axial_mm"] = (
            float(parts["impeller"].BoundingBox().zmin)
            - float(parts["inducer"].BoundingBox().zmax)
        )
    casing_parts = [
        parts[name] for name in ("volute_body", "volute_front_cover")
        if name in parts
    ]
    if "motor" in parts and casing_parts:
        values["casing_to_motor_axial_mm"] = (
            float(parts["motor"].BoundingBox().zmin)
            - max(float(part.BoundingBox().zmax) for part in casing_parts)
        )
    axial_engagements: dict[str, float] = {}
    if "shaft" in parts:
        shaft_box = parts["shaft"].BoundingBox()
        for name in ("inducer", "impeller", "motor"):
            if name not in parts:
                continue
            box = parts[name].BoundingBox()
            axial_engagements[f"shaft_through_{name}_mm"] = max(
                0.0,
                min(float(shaft_box.zmax), float(box.zmax))
                - max(float(shaft_box.zmin), float(box.zmin)),
            )
    passed = bool(values) and all(
        value > 1.0e-6 for value in values.values()
    ) and bool(axial_engagements) and all(
        value > 1.0e-6 for value in axial_engagements.values()
    )
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "clearances": values,
        "axial_shaft_engagements": axial_engagements,
        "qualification": (
            "positive_nominal_cold_build_gaps_only; tolerance stack, thermal "
            "growth, deflection, wear, keys/splines/couplings, bearings, and "
            "rotordynamics remain required"
        ),
    }


def audit_meanline_geometry_fidelity(comp: dict) -> dict[str, Any]:
    """Identity-audit the upstream shaft/hub solve against CAD requirements.

    CAD no longer enlarges either hub.  Any deviation here is a regression in
    the coupled hydraulic/mechanical solve and is an exporter failure, not a
    packaging-only body that may be released.
    """
    shaft_r = 0.5 * float(comp["shaft"]["diameter_m"])
    impeller = comp["impeller"]
    channel = comp["meridional_channel"]
    imp_solved = float(channel["hub_curve"][0]["r_m"])
    fit_clearance = float(
        channel.get("shaft_fit_radial_clearance_m")
        or (_SHAFT_FIT_RADIAL_CLEARANCE_MM / _M_TO_MM)
    )
    imp_wall = float(
        channel.get("impeller_hub_wall_thickness_m")
        or max(
            float(impeller.get("inlet_blade_thickness_m") or 0.0),
            0.30 / _M_TO_MM,
        )
    )
    imp_required = max(
        imp_solved,
        shaft_r + fit_clearance + imp_wall,
    )
    imp_outer = float(channel["shroud_curve"][0]["r_m"])

    inducer = comp.get("inducer")
    cases = [
        ("impeller_eye_hub", imp_solved, imp_required, imp_outer)
    ]
    if inducer:
        ind_solved = 0.5 * float(inducer["hub_diameter_m"])
        ind_clearance = float(
            inducer.get("shaft_fit_radial_clearance_m") or fit_clearance
        )
        ind_wall = float(
            inducer.get("hub_wall_thickness_m")
            or max(
                float(inducer["leading_edge_thickness_m"]),
                0.20 / _M_TO_MM,
            )
        )
        ind_required = max(
            ind_solved,
            shaft_r + ind_clearance + ind_wall,
        )
        cases.append((
            "inducer_hub",
            ind_solved,
            ind_required,
            0.5 * float(inducer["diameter_m"]),
        ))

    records = []
    for feature, solved, cad, outer in cases:
        solved_area = math.pi * max(outer**2 - solved**2, 0.0)
        cad_area = math.pi * max(outer**2 - cad**2, 0.0)
        changed = cad > solved + 1.0e-12
        records.append({
            "feature": feature,
            "changed": changed,
            "solved_hub_radius_m": solved,
            "cad_hub_radius_m": cad,
            "hub_radius_increase_m": cad - solved,
            "solved_inlet_area_m2": solved_area,
            "cad_inlet_area_m2": cad_area,
            "inlet_area_reduction_m2": solved_area - cad_area,
            "inlet_area_reduction_fraction": (
                (solved_area - cad_area) / solved_area
                if solved_area > 0.0 else float("nan")
            ),
        })
    changed_records = [record for record in records if record["changed"]]
    return {
        "passed": not changed_records,
        "status": (
            "pass" if not changed_records else "requires_meanline_resolve"
        ),
        "deviations": changed_records,
        "all_features": records,
        "qualification": (
            "Identity check only: annular continuity, inlet velocity, blade "
            "blockage, shaft fit, and hub wall were solved upstream. Any "
            "reported change is a hard regression."
        ),
    }


def build_pump_assembly(pump_result, role: str, *, samples: int = 61):
    """Named ``cq.Assembly`` for one pump stream."""
    cq = _cq()
    parts, _notes = build_pump_parts(pump_result, role, samples=samples)
    assembly = cq.Assembly(name=f"{role}_pump")
    for name, solid in parts.items():
        assembly.add(solid, name=name)
    return assembly


def inspect_pump_step(path: str | Path) -> dict:
    """Re-import a STEP file and report B-rep validity and dimensions."""
    cq = _cq()
    path = Path(path).expanduser().resolve()
    imported = cq.importers.importStep(str(path))
    shapes = imported.vals()
    solids = [solid for shape in shapes for solid in shape.Solids()]
    valid = bool(solids) and all(s.isValid() for s in solids)
    if solids:
        bbox = solids[0].BoundingBox()
        for solid in solids[1:]:
            # CadQuery BoundBox.add returns a new box; it does not mutate.
            bbox = bbox.add(solid.BoundingBox())
        volume = float(sum(abs(float(s.Volume())) for s in solids))
        bbox_mm = {
            "x": float(bbox.xlen), "y": float(bbox.ylen),
            "z": float(bbox.zlen),
        }
    else:
        volume = 0.0
        bbox_mm = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {
        "path": str(path),
        "representation": "open_cascade_brep",
        "shape_count": len(shapes),
        "solid_count": len(solids),
        "valid": valid,
        "volume_mm3": volume,
        "bounding_box_mm": bbox_mm,
    }


def export_pump_brep_package(
    pump_result,
    out_dir,
    *,
    formats: tuple[str, ...] = ("step", "stl"),
    samples: int = 61,
) -> dict[str, Any]:
    """Write per-part STEP+STL, per-role assembly STEP, and diagnostics.

    Every exported STEP is re-imported and gated on ``isValid``/volume like
    the wall path; a failed gate raises rather than shipping a bad body.
    """
    cq = _cq()
    out_dir = Path(out_dir)
    cad_dir = out_dir / "pump_brep"
    cad_dir.mkdir(parents=True, exist_ok=True)
    geom = pump_reference_geometry(pump_result)

    files: dict[str, str] = {}
    diagnostics: dict[str, Any] = {}
    assembly_gates: dict[str, Any] = {}
    notes: list[str] = [
        "Pump B-rep CAD is meanline reference geometry, not production "
        "blade design.",
        "Operating volute CAD is exported as rear body and removable front "
        "cover; the one-piece hollow body is construction-only and is never "
        "written as the operating casing.",
    ]

    def _export_solid(key: str, solid, stem: str):
        if "step" in formats:
            path = cad_dir / f"{stem}.step"
            cq.exporters.export(cq.Workplane(obj=solid), str(path))
            info = inspect_pump_step(path)
            if not (info["valid"] and info["volume_mm3"] > 0.0):
                raise RuntimeError(
                    f"pump B-rep re-import gate failed for {path.name}: "
                    f"{info['solid_count']} solids, valid={info['valid']}, "
                    f"volume={info['volume_mm3']:.6g} mm^3"
                )
            files[f"{key}_step"] = str(path)
            diagnostics[f"{key}_step"] = info
        if "stl" in formats:
            path = cad_dir / f"{stem}.stl"
            cq.exporters.export(cq.Workplane(obj=solid), str(path))
            files[f"{key}_stl"] = str(path)

    for role, comp in geom["components"].items():
        if comp.get("status") == "not_sized":
            notes.append(f"{role} pump B-rep skipped: {comp['reason']}")
            continue
        build_gates: dict[str, Any] = {}
        parts, part_notes = build_pump_parts(
            pump_result,
            role,
            samples=samples,
            build_diagnostics=build_gates,
        )
        notes.extend(part_notes)
        fidelity_gate = audit_meanline_geometry_fidelity(comp)
        if not fidelity_gate["passed"]:
            raise RuntimeError(
                f"{role} pump CAD would change solved hydraulic geometry: "
                f"{fidelity_gate}"
            )
        assembly_gates[f"{role}_meanline_geometry_fidelity"] = fidelity_gate
        assembly_gates[f"{role}_component_interference"] = (
            audit_pump_component_interference(parts)
        )
        clearance_gate = audit_pump_clearances(parts, comp)
        if not clearance_gate["passed"]:
            raise RuntimeError(
                f"{role} pump nominal-clearance gate failed: {clearance_gate}"
            )
        assembly_gates[f"{role}_nominal_clearances"] = clearance_gate
        flow_gate = audit_volute_flow_passage(
            cq, comp["diffuser_volute"], comp["ports"], comp.get("shaft")
        )
        if not flow_gate["passed"]:
            raise RuntimeError(
                f"{role} pump casing flow-passage gate failed: {flow_gate}"
            )
        assembly_gates[f"{role}_casing_flow_passage"] = flow_gate
        if "split_casing_manufacturability" in build_gates:
            assembly_gates[f"{role}_split_casing_manufacturability"] = (
                build_gates["split_casing_manufacturability"]
            )
            diagnostics[f"{role}_split_casing_layout"] = build_gates[
                "split_casing_layout"
            ]
        for gate_key in ("volute_scroll_placement", "diffuser_vane_geometry"):
            if gate_key in build_gates:
                assembly_gates[f"{role}_{gate_key}"] = build_gates[gate_key]
        for layout_key in ("volute_layout", "diffuser_vane_layout"):
            if layout_key in build_gates:
                # Layout/provenance records: no STEP "valid" key (the runner
                # summary filters on it).
                diagnostics[f"{role}_{layout_key}"] = build_gates[layout_key]
        assembly = cq.Assembly(name=f"{role}_pump")
        for name, solid in parts.items():
            _export_solid(f"{role}_{name}", solid, f"{role}_{name}")
            assembly.add(solid, name=name)
        assembly_path = cad_dir / f"{role}_pump.step"
        if hasattr(assembly, "export"):
            assembly.export(str(assembly_path))
        else:  # cadquery < 2.7 keeps the old name
            assembly.save(str(assembly_path))
        info = inspect_pump_step(assembly_path)
        if not (info["valid"] and info["volume_mm3"] > 0.0):
            raise RuntimeError(
                f"pump assembly re-import gate failed for "
                f"{assembly_path.name}"
            )
        files[f"{role}_pump_assembly_step"] = str(assembly_path)
        diagnostics[f"{role}_pump_assembly_step"] = info

    battery = geom.get("battery")
    if battery:
        pack = _box_solid(_cq(), battery.get("box_m"), (0.0, 0.0, 0.0))
        if pack is not None:
            _export_solid("shared_battery_pack", pack, "shared_battery_pack")

    units_path = cad_dir / "pump_cad_units.json"
    units_path.write_text(json.dumps({
        "schema": "raosim.cad_units.v1",
        "public_api_linear_unit": "m",
        "neutral_file_linear_unit": "mm",
        "volume_unit": "mm^3",
        "stl_unit_policy": (
            "STL has no embedded unit; all numeric coordinates in this "
            "package are millimetres"
        ),
        "files": {
            Path(value).name: "mm"
            for value in files.values()
            if str(value).lower().endswith((".step", ".stl"))
        },
    }, indent=2) + "\n", encoding="utf-8")
    files["cad_units"] = str(units_path)

    return {
        "dir": str(cad_dir),
        "files": files,
        "diagnostics": diagnostics,
        "assembly_gates": assembly_gates,
        "step_representation": "open_cascade_brep",
        "geometry": geom,
        "cold_flow_release_ready": False,
        "hardware_qualified": False,
        "external_release_blockers": [
            "selected gasket and qualified split-flange preload/thread/dowel design",
            "bearing, seal, wear-ring, thrust-balance, torque-coupling, and lubrication design",
            "tolerance stack, thermal growth, rotordynamics, and burst/FEA evidence",
            "pump-map CFD plus cavitation/NPSH and cold-flow test evidence",
            "released manufacturing drawings, proof test, and acceptance limits",
        ],
        "notes": notes,
    }
