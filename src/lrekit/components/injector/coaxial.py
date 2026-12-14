"""injector_coaxial_cad.py — coaxial (TRW/Nardi) pintle injector CAD.

The machined-pintle export in :mod:`raosim.injector_cad` modelled the injector
as two concentric ring-manifolds cut into a faceplate plus radial transfer
drills.  That scheme cannot realise a pintle's coaxial flow topology: the inner
(radial) propellant lives in the *central bore* while the outer (axial)
propellant lives in the *surrounding annulus*, so an outer-radius ring manifold
can neither feed the central bore nor stay sealed from it.

This module builds the physically-coherent architecture from Rezende (Nardi),
*Experiments with the Pintle Injector*, and the TRW/Elverum patent lineage — the
five solids of revolution of the classic exploded view:

* **pintle body**  — inner propellant enters axially at the top and flows down
  the central bore;
* **pintle tip** (replaceable) — the ring of radial metering exits (round jets,
  the paper's preferred multi-jet, or rectangular slots) at the skip-distance
  line, one pintle-diameter into the chamber;
* **injector body** — outer propellant enters *laterally* into a *toroidal
  plenum* wrapping the pintle body;
* **orifice plate** — a ring of holes distributing the outer propellant evenly
  down into the annular collector;
* **faceplate** — the continuous **metering gap** between the pintle body and
  the faceplate that meters the axial sheet onto the pintle surface.

Sealed by construction: the inner propellant is fully enclosed by the pintle
body/tip walls, the outer propellant lives in the surrounding plenum/annulus,
and the two only meet in the chamber at the tip.  The layout is driven entirely
by the hydraulic sizing already resolved in
:func:`raosim.injector_cad.resolve_machined_pintle_layout`, so it generalises to
any solved pintle injector.

Convention (shared with ``injector_cad``): axis +Z, injector face at Z=0,
chamber downstream at Z>0, feed manifolds at Z<0.  Geometry is built in SI
metres and scaled to millimetres at the STEP boundary (repo convention;
see :func:`raosim.injector_cad._to_mm_step_solid`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from lrekit.components.injector.cad import (
    _cq,
    _points_on_circle,
    _to_mm_step_solid,
    cadquery_available,
    inspect_machined_step,
    resolve_machined_pintle_layout,
    write_machined_pintle_report,
)


# ----------------------------------------------------------------------
#  Layout
# ----------------------------------------------------------------------
def resolve_coaxial_layout(inj, spec=None) -> dict:
    """Extend the machined hydraulic layout with coaxial-architecture stations.

    Reuses :func:`resolve_machined_pintle_layout` for the sized radii,
    manufacturing floors and per-stream (inlet/manifold) data, then adds the
    axial stack (faceplate / orifice plate / injector body / feed stub) and the
    plenum/collector/tip stations that realise the sealed coaxial circuit.
    """
    base = resolve_machined_pintle_layout(inj, spec=spec)
    r = base["resolved"]
    roles = base["roles"]

    # Which propellant is inner (radial, down the bore) vs outer (axial, annulus).
    inner_role = next(
        (k for k, d in roles.items() if d["feeds"] in ("slots", "holes")),
        None,
    )
    outer_role = next((k for k, d in roles.items() if d["feeds"] == "annulus"), None)
    if inner_role is None or outer_role is None:
        # Fall back to the pintle radial_stream convention.
        inner_role = base["hydraulic_basis"]["radial_stream"]
        outer_role = "oxidizer" if inner_role == "fuel" else "fuel"

    Rp = r["pintle_outer_radius_m"]
    Ri = r["pintle_inner_radius_m"]
    Dp = 2.0 * Rp
    gap = r["annulus_gap_m"]
    Ro = r["annulus_outer_radius_m"]           # metering-gap outer radius
    tol = r["tolerance_m"]
    min_tool = r["min_tool_diameter_m"]
    land = r["gasket_land_width_m"]
    clear = max(tol, 1.0e-4)                    # radial running clearance
    seal_type = r["seal_type"]
    seal_w = r["o_ring_groove_width_m"]
    seal_d = r["o_ring_groove_depth_m"]

    # Radial collector just outboard of the metering gap.
    col_o = Ro + max(3.0e-3, 2.0 * gap, 3.0 * min_tool)

    # Toroidal plenum: cross-section >= 2x the outer stream area (velocity floor
    # already baked into the resolved manifold area).
    ox = roles[outer_role]
    plenum_area = max(ox["manifold_cross_section_area_m2"], 2.0 * ox["stream_area_m2"])
    plenum_h = max(4.0e-3, math.sqrt(plenum_area), ox["manifold_depth_m"])
    w_pl = max(plenum_area / plenum_h, 3.0 * min_tool)
    pl_i = Rp + clear
    pl_o = max(col_o + land, pl_i + w_pl)
    plate_R = pl_o + 2.0 * land + seal_w

    # Axial stack (in -Z from the face): faceplate, orifice plate, injector body.
    # The metering land forms the annular gap's flow length; honour the
    # hydraulic model's L/Dh so the Cd assumption holds (annulus Dh = 2*gap).
    length_over_dh = float(inj.annulus.detail.get("length_over_dh", 2.0) or 2.0)
    land_h = max(length_over_dh * 2.0 * gap, 1.5 * gap, 2.0e-3, 2.0 * min_tool)
    col_h = max(3.0e-3, 2.0 * min_tool)                 # collector recess
    face_t = max(r["faceplate_thickness_m"], land_h + col_h + 2.0e-3)
    op_t = max(2.5e-3, 3.0 * min_tool)                  # orifice plate thickness
    seal_h = max(4.0e-3, 3.0 * min_tool)                # upper seal land
    body_h = plenum_h + seal_h + max(3.0e-3, 2.0 * min_tool)
    feed_stub = max(8.0e-3, Dp)                         # pintle feed stub
    tip_engage = max(3.0e-3, 2.0 * min_tool)            # body<->tip mating length
    # Pintle-body retention: a mounting flange seating on the injector-body
    # top (feed-side) face — the Nardi/TRW pintle is fixed from the top, not
    # floating in the clearance bore.
    flange_t = max(3.0e-3, 2.0 * min_tool)
    post_seal_center = Rp + clear + land + 0.5 * seal_w
    retention_bolt_d = max(2.0 * min_tool, 2.0e-3)
    retention_bolt_c = (
        post_seal_center + 0.5 * seal_w + land + 0.5 * retention_bolt_d
    )
    retention_bolt_count = 4
    flange_r = max(
        Rp + max(6.0e-3, 4.0 * min_tool),
        retention_bolt_c + 0.5 * retention_bolt_d + land,
    )

    z_fp_top = -face_t
    z_op_top = z_fp_top - op_t
    z_body_bot = z_op_top
    z_body_top = z_body_bot - body_h
    z_pl_bot = z_body_bot
    z_pl_top = z_pl_bot - plenum_h
    z_feed_top = z_body_top - feed_stub

    # Chamber side: first hole line one pintle diameter into the chamber (skip).
    skip = Dp
    z_holes = skip
    tip_nose = Rp

    # Real stepped spigot/socket envelope for the replaceable tip.  Standard
    # threads are represented by their major/minor envelopes and a drawing
    # callout rather than fragile tessellated helical faces.
    tip_thread_major = Ri + 0.55 * (Rp - Ri)
    tip_thread_socket = tip_thread_major + clear
    shoulder_span = Rp - tip_thread_socket
    if shoulder_span <= 0.0:
        raise ValueError(
            "replaceable-tip socket leaves no radial shoulder for retention/seal"
        )
    tip_seal_w = min(
        seal_w,
        max(0.25 * shoulder_span, min_tool),
        0.80 * shoulder_span,
    )
    tip_seal_d = min(seal_d, 0.30 * tip_engage)
    tip_seal_center = 0.5 * (tip_thread_socket + Rp)

    # Bolt circle / outer diameter (respect the resolved values, but keep the
    # plenum + land inside the bolt circle).
    face_od = max(
        r["faceplate_outer_diameter_m"],
        2.0 * (plate_R + land + r["bolt_hole_diameter_m"]),
    )
    bolt_r = 0.5 * r["bolt_hole_diameter_m"]
    bolt_c = max(0.5 * r["bolt_circle_diameter_m"], plate_R + land + bolt_r)
    face_od = max(face_od, 2.0 * (bolt_c + bolt_r + land))
    n_bolt = int(r["bolt_count"])

    # Inner (radial) exit sizing.
    inner_stream = inj.streams[inner_role]
    inner_area = inner_stream.area
    n_slot = max(int(base["hydraulic_basis"]["slot_count"]), 1)
    radial_exit_style = str(inner_stream.geometry)
    if radial_exit_style == "holes":
        hole_d = float(inner_stream.detail["hole_diameter"])
        hole_length = float(inner_stream.detail["hole_length"])
        physical_hole_length = Rp - Ri
        if not math.isclose(
            physical_hole_length, hole_length, rel_tol=1.0e-6, abs_tol=1.0e-9
        ):
            raise RuntimeError(
                "coaxial CAD pintle wall does not reproduce the solved "
                f"round-hole length ({physical_hole_length:.6g} vs "
                f"{hole_length:.6g} m)"
            )
        radial_area_from_dimensions = n_slot * math.pi * hole_d**2 / 4.0
    elif radial_exit_style == "slots":
        hole_d = None
        hole_length = None
        physical_hole_length = None
        radial_area_from_dimensions = (
            n_slot
            * float(inner_stream.detail["slot_width"])
            * float(inner_stream.detail["slot_height"])
        )
    else:
        raise ValueError(
            f"unsupported solved radial exit geometry {radial_exit_style!r}"
        )
    radial_area_error = (
        radial_area_from_dimensions - inner_area
    ) / max(inner_area, 1.0e-30)
    if abs(radial_area_error) > 1.0e-10:
        raise RuntimeError(
            "coaxial CAD radial-opening dimensions do not reproduce the "
            f"hydraulic area (relative error {radial_area_error:.3e})"
        )

    # Replaceable-tip joint placement relative to the radial exit row
    # (IBR-48; CAD_GEOMETRY_PROVENANCE_DECISION_2026-11-11 defect 1, P0.1).
    # The spigot/socket joint used to end exactly on the exit plane (spigot
    # top = z_holes), so the body spigot r in [Ri, tip_thread_major] walled
    # off the lower half of every radial exit: measured on the built solids,
    # 0.500 open per slot and 0.479 of the hydraulic area in total for round
    # holes (see audit_radial_exit_open_area).  The whole joint now sits below
    # the exit row, so each exit passes through the tip's own full wall
    # [Ri, Rp] and its physical length stays exactly Rp - Ri (the solved
    # round-hole length checked above).  Basis classes:
    #   exit_axial_extent   [DERIVED] axial size of the cutter the builder
    #                       uses: hole_d (holes) or slot_height (slots), both
    #                       from the hydraulic solve.
    #   exit_joint_ligament [MFG] = min_tool, this module's minimum-ligament
    #                       convention (orifice_plate_hole_ligament gate):
    #                       tip-wall material between the exit's lower edge
    #                       and the spigot-top/tip-shoulder contact face.
    #   z_tip_joint         [DERIVED] = z_holes - exit_axial_extent/2
    #                       - exit_joint_ligament (spigot top face).
    #   tip_engage          [unchanged] max(3 mm, 2*min_tool): HEURISTIC
    #                       while the 3 mm literal binds, MFG otherwise.
    exit_axial_extent = (
        float(hole_d) if radial_exit_style == "holes"
        else float(r["slot_height_m"])
    )
    exit_joint_ligament = min_tool
    z_tip_joint = z_holes - 0.5 * exit_axial_extent - exit_joint_ligament
    z_tip_socket_bottom = z_tip_joint - tip_engage
    # [HEURISTIC] axial cylindrical wall above the exit centreline before the
    # closed nose; the 0.5 mm literal is carried over unchanged (named here so
    # the report shows it).  The P0.0 rule cap >= exit_axial_extent/2 is
    # reported by analytic_radial_exit_window, not enforced.
    tip_cap_t = 0.5e-3

    # Outer lateral inlet(s) and distribution holes.  The annular gap remains
    # the primary metering element; the orifice plate holes are sized with
    # margin so they distribute the outer stream without becoming the bottleneck.
    inlet_d = max(ox["inlet_diameter_m"], min_tool)
    inlet_count = max(int(ox.get("inlet_count", 1) or 1), 1)
    inlet_angle = float(ox.get("inlet_angle_deg", 0.0) or 0.0)
    # Distribution-hole count follows the hydraulic exit pattern, not the
    # chamber-flange bolt count.  Coupling it to ``2*n_bolt`` made a large
    # auto-sized flange create dozens of overlapping holes on a small ring,
    # fragmenting the orifice plate into disconnected islands.  Keep enough
    # circumferential samples for distribution while preserving a machinable
    # ligament between neighboring bores.
    op_count = max(12, n_slot)
    op_area = max(1.25 * ox["stream_area_m2"],
                  op_count * math.pi * (0.5 * min_tool) ** 2)
    op_hole_d = max(
        min_tool,
        math.sqrt(4.0 * op_area / (math.pi * op_count)),
    )
    op_ring_radius = 0.5 * (Ro + col_o)
    op_pitch = 2.0 * math.pi * op_ring_radius / op_count
    op_web = op_pitch - op_hole_d
    if op_web < min_tool:
        raise RuntimeError(
            "orifice-plate distribution holes do not fit with the configured "
            f"minimum ligament: count={op_count}, diameter={op_hole_d:.6g} m, "
            f"pitch={op_pitch:.6g} m, web={op_web:.6g} m, "
            f"required={min_tool:.6g} m. Increase collector radius or reduce "
            "the distribution-hole count through a re-solved layout."
        )

    stations = {
        "inner_role": inner_role,
        "outer_role": outer_role,
        "Rp": Rp, "Ri": Ri, "Dp": Dp, "gap": gap, "Ro": Ro,
        "clear": clear, "col_o": col_o,
        "pl_i": pl_i, "pl_o": pl_o, "plate_R": plate_R,
        "plenum_h": plenum_h,
        "land_h": land_h, "col_h": col_h, "face_t": face_t, "op_t": op_t,
        "seal_h": seal_h, "body_h": body_h, "feed_stub": feed_stub,
        "tip_engage": tip_engage, "flange_t": flange_t, "flange_r": flange_r,
        "post_seal_center": post_seal_center,
        "retention_bolt_d": retention_bolt_d,
        "retention_bolt_c": retention_bolt_c,
        "retention_bolt_count": retention_bolt_count,
        "seal_type": seal_type, "seal_w": seal_w, "seal_d": seal_d,
        "joint_seal_center": r["seal_center_radius_m"],
        "plate_body_seal_center": pl_o + land + 0.5 * seal_w,
        "plate_face_seal_center": col_o + land + 0.5 * seal_w,
        "tip_thread_major": tip_thread_major,
        "tip_thread_socket": tip_thread_socket,
        "tip_seal_w": tip_seal_w, "tip_seal_d": tip_seal_d,
        "tip_seal_center": tip_seal_center,
        "exit_axial_extent_m": exit_axial_extent,
        "exit_joint_ligament_m": exit_joint_ligament,
        "z_tip_joint": z_tip_joint,
        "z_tip_socket_bottom": z_tip_socket_bottom,
        "tip_cap_t": tip_cap_t,
        "z_fp_top": z_fp_top, "z_op_top": z_op_top,
        "z_body_bot": z_body_bot, "z_body_top": z_body_top,
        "z_pl_bot": z_pl_bot, "z_pl_top": z_pl_top, "z_feed_top": z_feed_top,
        "skip": skip, "z_holes": z_holes,
        # The nose hemisphere starts above the cap ring, so the tip end is
        # z_holes + cap + Rp (the old station omitted the cap).
        "z_tip_end": z_holes + tip_cap_t + tip_nose, "tip_nose": tip_nose,
        "face_od": face_od, "bolt_r": bolt_r, "bolt_c": bolt_c, "n_bolt": n_bolt,
        "n_exit": n_slot, "hole_d": hole_d,
        "hole_length_m": hole_length,
        "physical_hole_length_m": physical_hole_length,
        "radial_exit_style": radial_exit_style,
        "radial_opening_area_m2": radial_area_from_dimensions,
        "radial_opening_area_error_fraction": radial_area_error,
        "slot_width_m": r["slot_width_m"], "slot_height_m": r["slot_height_m"],
        "inlet_d": inlet_d, "inlet_count": inlet_count,
        "inlet_angle_deg": inlet_angle,
        "orifice_plate_hole_count": op_count,
        "orifice_plate_hole_diameter_m": op_hole_d,
        "orifice_plate_hole_pitch_m": op_pitch,
        "orifice_plate_minimum_web_m": op_web,
        "orifice_plate_open_area_m2": op_count * math.pi * (0.5 * op_hole_d) ** 2,
        "min_tool": min_tool, "tol": tol,
    }
    base["coaxial"] = stations
    base.setdefault("manufacturing_gates", []).append({
        "name": "orifice_plate_hole_ligament",
        "status": "pass",
        "detail": (
            f"distribution-hole web {op_web * 1e3:.3f} mm vs minimum "
            f"{min_tool * 1e3:.3f} mm; {op_count} holes are independent of "
            "the chamber-flange bolt count"
        ),
    })
    window = analytic_radial_exit_window(base)
    base["manufacturing_gates"].append({
        "name": "radial_exit_window_clear_of_tip_joint",
        "status": window["status"],
        "detail": (
            f"tip joint top {window['joint_top_z_m'] * 1e3:.3f} mm vs exit "
            f"lower edge {window['exit_lower_edge_z_m'] * 1e3:.3f} mm; "
            f"ligament {window['ligament_m'] * 1e3:.3f} mm vs minimum "
            f"{window['minimum_ligament_m'] * 1e3:.3f} mm (layout twin of "
            "the built-solid radial_exit_open_area gate)"
        ),
    })
    base["architecture"] = "coaxial_five_part_center_bore_annular_sheet"
    base["flow_continuity"] = {
        "status": "coaxial_circuits_sealed_until_chamber_exit",
        "inner_stream": (
            f"{inner_role} enters axially from the top, flows through the "
            "central pintle bore, and exits radially at the replaceable tip"
        ),
        "outer_stream": (
            f"{outer_role} enters laterally, fills the toroidal plenum, passes "
            "through the orifice plate into the collector, and exits through "
            "the annular metering gap as an axial sheet"
        ),
        "features": [
            "central bore inside pintle body and pintle tip",
            "replaceable pintle tip with radial holes or slots",
            "pintle-body retention flange seating on the injector-body top face",
            "matched pintle-retention holes with blind body engagement",
            "post, plate, chamber-joint, and replaceable-tip seal glands",
            "stepped tip spigot/socket with standard-thread envelopes, "
            "wholly below the radial exit row",
            "lateral outer-stream inlet(s) into a toroidal plenum",
            "orifice plate distribution holes upstream of the annular collector",
            "faceplate land forming the continuous annular metering gap at the "
            "hydraulic model's L/Dh",
        ],
        "limits": (
            "This is reference CAD generated from 1-D hydraulic sizing. "
            "Seal glands and retention envelopes are represented, but seal "
            "dash numbers/squeeze, thread class, fastener preload, thermal "
            "growth, and cold-flow distribution still need drawing review."
        ),
    }
    base["mechanical_features"] = {
        "release_status": "geometry_complete_preliminary_not_drawing_released",
        "pintle_retention": {
            "flange_modeled": True,
            "fastener_holes_modeled": True,
            "fastener_count": retention_bolt_count,
            "fastener_hole_diameter_m": retention_bolt_d,
        },
        "replaceable_tip": {
            "spigot_socket_modeled": True,
            "joint_below_radial_exit_row": True,
            "shoulder_seal_gland_modeled": seal_type == "o_ring",
            "thread_envelopes_modeled": True,
            "thread_form_modeled": False,
            "required_drawing_callout": (
                "thread standard/class, proof load, locking method, and "
                "anti-galling coating"
            ),
            # Basis class of each tip-joint dimension placed by IBR-48.
            "dimension_basis": {
                "exit_axial_extent_m": {
                    "value": exit_axial_extent, "class": "derived",
                    "rule": "hole_d (holes) or slot_height (slots) from the "
                            "hydraulic solve",
                },
                "exit_joint_ligament_m": {
                    "value": exit_joint_ligament,
                    "class": "manufacturing_limit",
                    "rule": "= min_tool_diameter, the module's minimum "
                            "ligament (orifice_plate_hole_ligament gate)",
                },
                "z_tip_joint_m": {
                    "value": z_tip_joint, "class": "derived",
                    "rule": "z_holes - exit_axial_extent/2 - "
                            "exit_joint_ligament",
                },
                "tip_engage_m": {
                    "value": tip_engage,
                    "class": (
                        "judgment" if 2.0 * min_tool <= 3.0e-3
                        else "manufacturing_limit"
                    ),
                    "rule": "max(3 mm, 2*min_tool), unchanged; 3 mm literal "
                            "has no recorded source",
                },
                "tip_cap_t_m": {
                    "value": tip_cap_t, "class": "judgment",
                    "rule": "0.5 mm literal, unchanged; no recorded source",
                },
            },
        },
        "seals": {
            "type": seal_type,
            "chamber_joint_gland_modeled": seal_type == "o_ring",
            "post_face_gland_modeled": seal_type == "o_ring",
            "plate_outer_glands_modeled": seal_type == "o_ring",
            "selected_standard_and_squeeze_verified": False,
        },
    }
    return base


# ----------------------------------------------------------------------
#  Body builders (SI metres)
# ----------------------------------------------------------------------
def _ring(cq, z0, h, r_out, r_in):
    return (cq.Workplane("XY").workplane(offset=z0)
            .circle(r_out).circle(r_in).extrude(h))


def _bolts(cq, S, z0, h):
    pts = _points_on_circle(S["bolt_c"], S["n_bolt"], 0.0)
    return (cq.Workplane("XY").workplane(offset=z0 - 1e-4)
            .pushPoints(pts).circle(S["bolt_r"]).extrude(h + 2e-4))


def _radial_cylinder(cq, radius_start, radius_end, z, diameter, angle_deg):
    length = max(radius_end - radius_start, diameter)
    cyl = (cq.Workplane("YZ").workplane(offset=radius_start)
           .center(0.0, z).circle(0.5 * diameter).extrude(length))
    return cyl.rotate((0, 0, 0), (0, 0, 1), angle_deg)


def _radial_exit_angles_deg(S) -> list[float]:
    """Exit clocking shared by the tip builder and the open-area gate."""
    n = int(S["n_exit"])
    return [360.0 * i / n for i in range(n)]


def build_pintle_body(cq, S):
    # Post shoulder at the tip socket bottom; the threaded spigot rises from
    # it to z_tip_joint, which the layout places wholly below the radial exit
    # row (see resolve_coaxial_layout and audit_radial_exit_open_area).
    z0, z1 = S["z_feed_top"], S["z_tip_socket_bottom"]
    post = _ring(cq, z0, z1 - z0, S["Rp"], S["Ri"])
    post = post.union(_ring(
        cq, z1, S["z_tip_joint"] - z1, S["tip_thread_major"], S["Ri"]
    ))
    # Retention flange seating on the injector-body top (feed-side) face at
    # z_body_top: fixes the pintle axially instead of floating in the bore.
    flange = _ring(cq, S["z_body_top"] - S["flange_t"], S["flange_t"],
                   S["flange_r"], S["Ri"])
    post = post.union(flange)
    if S["seal_type"] == "o_ring":
        post = post.cut(_ring(
            cq,
            S["z_body_top"] - S["seal_d"],
            S["seal_d"],
            S["post_seal_center"] + 0.5 * S["seal_w"],
            S["post_seal_center"] - 0.5 * S["seal_w"],
        ))
    pts = _points_on_circle(
        S["retention_bolt_c"], S["retention_bolt_count"], 45.0
    )
    holes = (cq.Workplane("XY")
             .workplane(offset=S["z_body_top"] - S["flange_t"] - 1.0e-4)
             .pushPoints(pts).circle(0.5 * S["retention_bolt_d"])
             .extrude(S["flange_t"] + 2.0e-4))
    return post.cut(holes)


def build_pintle_tip(cq, S, radial_style=None):
    Rp, Ri = S["Rp"], S["Ri"]
    zt = S["z_holes"]
    z_joint = S["z_tip_joint"]
    stub_bot = S["z_tip_socket_bottom"]
    cap_t = S["tip_cap_t"]
    # Threaded socket sleeve over the body spigot ...
    tip = _ring(cq, stub_bot, z_joint - stub_bot, Rp, S["tip_thread_socket"])
    if S["seal_type"] == "o_ring":
        # The replaceable-tip seal belongs in the tip's feed-side shoulder.
        # The prior cutter was applied to the smaller body-thread envelope,
        # outside that body's material, so metadata claimed a gland that did
        # not exist.  Cut the annular axial-face gland in its actual owning
        # part, just inside the tip shoulder.
        tip = tip.cut(_ring(
            cq,
            stub_bot,
            S["tip_seal_d"],
            S["tip_seal_center"] + 0.5 * S["tip_seal_w"],
            S["tip_seal_center"] - 0.5 * S["tip_seal_w"],
        ))
    # ... then the tip's own full wall [Ri, Rp] from the spigot-top contact
    # face up through the exit row, so no body ring crosses an exit.
    if zt - z_joint > 0.0:
        tip = tip.union(_ring(cq, z_joint, zt - z_joint, Rp, Ri))
    tip = tip.union(_ring(cq, zt, cap_t, Rp, Ri))       # thin cap ring
    nose = cq.Workplane("XY").workplane(offset=zt + cap_t).sphere(Rp)
    upper = (cq.Workplane("XY").workplane(offset=zt + cap_t)
             .box(2.2 * Rp, 2.2 * Rp, 2.2 * Rp, centered=(True, True, False)))
    tip = tip.union(nose.intersect(upper))
    n = int(S["n_exit"])
    # Topology only, no dimension: turn the solid-of-revolution blank half an
    # exit pitch so its seam edges (at +X) fall mid-web.  With the seam inside
    # exit 0, the SI-unit Boolean silently removed nothing there: the round-
    # hole tip shipped with 23 of 24 holes (measured: exit 0 open fraction
    # 0.0, volume removed 2e-21 m^3).
    if n > 0:
        tip = tip.rotate((0, 0, 0), (0, 0, 1), 180.0 / n)
    radial_style = radial_style or S["radial_exit_style"]
    if radial_style == "slots":
        w, h = S["slot_width_m"], S["slot_height_m"]
        depth = (Rp - Ri) + 2.0e-3
        for ang in _radial_exit_angles_deg(S):
            cutter = (cq.Workplane("XY").workplane(offset=zt)
                      .center(Rp - 0.5 * depth, 0.0)
                      .box(depth, w, h, centered=(True, True, True))
                      .rotate((0, 0, 0), (0, 0, 1), ang))
            tip = tip.cut(cutter)
    elif radial_style == "holes":                      # round jets
        d = S["hole_d"]
        for ang in _radial_exit_angles_deg(S):
            cutter = (cq.Workplane("YZ").workplane(offset=0.0)
                      .center(0.0, zt).circle(0.5 * d).extrude(Rp + 1e-3)
                      .rotate((0, 0, 0), (0, 0, 1), ang))
            tip = tip.cut(cutter)
    else:
        raise ValueError("radial_style must be 'slots' or 'holes'")
    return tip


def build_orifice_plate(cq, S):
    z0, z1 = S["z_op_top"], S["z_fp_top"]
    plate = _ring(cq, z0, z1 - z0, S["plate_R"], S["Rp"] + S["clear"])
    n = int(S["orifice_plate_hole_count"])
    r_ring = 0.5 * (S["Ro"] + S["col_o"])
    hd = S["orifice_plate_hole_diameter_m"]
    pts = _points_on_circle(r_ring, n, 0.0)
    holes = (cq.Workplane("XY").workplane(offset=z0 - 1e-4)
             .pushPoints(pts).circle(0.5 * hd).extrude((z1 - z0) + 2e-4))
    plate = plate.cut(holes)
    if S["seal_type"] == "o_ring":
        sr = S["plate_face_seal_center"]
        plate = plate.cut(_ring(
            cq, z1 - S["seal_d"], S["seal_d"],
            sr + 0.5 * S["seal_w"], sr - 0.5 * S["seal_w"],
        ))
    return plate


def build_faceplate(cq, S):
    z0 = S["z_fp_top"]
    fp = _ring(cq, z0, -z0, 0.5 * S["face_od"], S["col_o"])
    land = _ring(cq, -S["land_h"], S["land_h"], S["col_o"], S["Ro"])
    fp = fp.union(land)
    fp = fp.cut(_bolts(cq, S, z0, -z0))
    if S["seal_type"] == "o_ring":
        sr = S["joint_seal_center"]
        fp = fp.cut(_ring(
            cq, -S["seal_d"], S["seal_d"],
            sr + 0.5 * S["seal_w"], sr - 0.5 * S["seal_w"],
        ))
    return fp


def build_injector_body(cq, S):
    z_top, z_bot = S["z_body_top"], S["z_body_bot"]
    body = _ring(cq, z_top, z_bot - z_top, 0.5 * S["face_od"], S["Rp"] + S["clear"])
    plenum = _ring(cq, S["z_pl_top"], S["z_pl_bot"] - S["z_pl_top"],
                   S["pl_o"], S["pl_i"])
    body = body.cut(plenum)
    z_mid = 0.5 * (S["z_pl_top"] + S["z_pl_bot"])
    for i in range(int(S["inlet_count"])):
        ang = S["inlet_angle_deg"] + 360.0 * i / int(S["inlet_count"])
        inlet = _radial_cylinder(
            cq, S["pl_i"], 0.5 * S["face_od"] + 2e-3,
            z_mid, S["inlet_d"], ang,
        )
        body = body.cut(inlet)
    body = body.cut(_bolts(cq, S, z_top, z_bot - z_top))
    pts = _points_on_circle(
        S["retention_bolt_c"], S["retention_bolt_count"], 45.0
    )
    engage = min(0.75 * S["seal_h"], 0.30 * (z_bot - z_top))
    ret = (cq.Workplane("XY").workplane(offset=z_top - 1.0e-5)
           .pushPoints(pts).circle(0.5 * S["retention_bolt_d"])
           .extrude(engage + 1.0e-5))
    body = body.cut(ret)
    if S["seal_type"] == "o_ring":
        sr = S["plate_body_seal_center"]
        body = body.cut(_ring(
            cq, z_bot - S["seal_d"], S["seal_d"],
            sr + 0.5 * S["seal_w"], sr - 0.5 * S["seal_w"],
        ))
    return body


def _resolved_radial_style(inj, radial_style=None) -> str:
    solved = str(inj.slots.geometry)
    style = solved if radial_style is None else str(radial_style)
    if style not in ("slots", "holes"):
        raise ValueError("radial_style must be 'slots' or 'holes'")
    if style != solved:
        raise ValueError(
            f"requested CAD radial_style={style!r} disagrees with solved "
            f"hydraulic geometry {solved!r}; re-solve the injector instead "
            "of changing the metering topology at export"
        )
    return style


def build_coaxial_bodies(inj, *, spec=None, layout=None, radial_style=None):
    """Return ``{name: cadquery solid}`` (SI metres) for the five coaxial parts."""
    cq = _cq()
    layout = layout or resolve_coaxial_layout(inj, spec=spec)
    radial_style = _resolved_radial_style(inj, radial_style)
    S = layout["coaxial"]
    return {
        "pintle_body": build_pintle_body(cq, S),
        "pintle_tip": build_pintle_tip(cq, S, radial_style=radial_style),
        "injector_body": build_injector_body(cq, S),
        "orifice_plate": build_orifice_plate(cq, S),
        "faceplate": build_faceplate(cq, S),
    }


@dataclass(frozen=True)
class BuiltCoaxialPart:
    """One construction body plus its validated STEP-boundary body."""

    name: str
    # SI-valued body retained for assembly/interference audits.
    body: Any
    # Millimetre-valued body measured here and handed directly to STEP export.
    export_body: Any
    volume_m3: float
    # False only for diagnostic exports whose existing manufacturing gate is
    # already failed and whose in-memory BREP needs STEP round-trip healing.
    valid_for_mass: bool = True


@dataclass(frozen=True)
class CoaxialPartSet:
    """Build-once record shared by mass accounting and neutral-file export."""

    parts: Mapping[str, BuiltCoaxialPart]
    geometry_id: str
    layout: Mapping[str, Any]
    radial_style: str


def coaxial_geometry_id(layout: Mapping[str, Any], radial_style: str) -> str:
    """Bind reports and ledgers to the resolved production CAD dimensions."""

    payload = {
        "schema": "coaxial_injector_geometry@1",
        "architecture": layout.get("architecture"),
        "radial_style": radial_style,
        "coaxial": layout.get("coaxial"),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return "injector:" + hashlib.sha256(encoded).hexdigest()


def build_coaxial_part_set(
    inj, *, spec=None, layout=None, radial_style=None
) -> CoaxialPartSet:
    """Build, validate, and measure each production body exactly once.

    Each body is constructed once in the repository's SI modelling convention,
    then transformed once to the millimetre-valued OpenCascade body used at the
    neutral-file boundary.  Volume is measured from that exact export body and
    converted back to SI.  This also avoids rejecting otherwise valid small
    metering features merely because OpenCascade's absolute modelling tolerance
    is ill-scaled in a metre-valued construction body.
    """

    resolved_layout = layout or resolve_coaxial_layout(inj, spec=spec)
    resolved_style = _resolved_radial_style(inj, radial_style)
    bodies = build_coaxial_bodies(
        inj,
        spec=spec,
        layout=resolved_layout,
        radial_style=resolved_style,
    )
    expected = {
        "pintle_body",
        "pintle_tip",
        "injector_body",
        "orifice_plate",
        "faceplate",
    }
    if set(bodies) != expected:
        raise RuntimeError(
            "coaxial builder did not return the complete five-part set: "
            f"expected {sorted(expected)}, got {sorted(bodies)}"
        )

    diagnostic_only = any(
        gate.get("status") == "fail"
        for gate in resolved_layout.get("manufacturing_gates", [])
    )

    parts: dict[str, BuiltCoaxialPart] = {}
    for name, body in bodies.items():
        export_body = _to_mm_step_solid(body)
        export_solid = (
            export_body.val() if hasattr(export_body, "val") else export_body
        )
        solids = list(export_solid.Solids())
        solid_valid = bool(export_solid.isValid())
        if len(solids) != 1 or (not solid_valid and not diagnostic_only):
            raise RuntimeError(
                f"STEP-boundary coaxial part {name!r} is not one valid solid"
            )
        volume = float(abs(export_solid.Volume())) * 1.0e-9
        if not math.isfinite(volume) or volume <= 0.0:
            raise RuntimeError(
                f"built coaxial part {name!r} has invalid volume {volume!r} m^3"
            )
        parts[name] = BuiltCoaxialPart(
            name=name,
            body=body,
            export_body=export_body,
            volume_m3=volume,
            valid_for_mass=solid_valid,
        )

    return CoaxialPartSet(
        parts=parts,
        geometry_id=coaxial_geometry_id(resolved_layout, resolved_style),
        layout=resolved_layout,
        radial_style=resolved_style,
    )


# ----------------------------------------------------------------------
#  Flow-circuit seal audit
# ----------------------------------------------------------------------
def analytic_flow_separation(layout: dict) -> dict:
    """CadQuery-free seal invariant for the coaxial topology."""
    S = layout["coaxial"]
    radial_clearance = (S["Rp"] + S["clear"]) - S["Ri"]
    return {
        "inner_role": S["inner_role"],
        "outer_role": S["outer_role"],
        "method": "analytic_coaxial_radial_envelope",
        "inner_bore_outer_radius_m": S["Ri"],
        "outer_circuit_inner_radius_m": S["Rp"] + S["clear"],
        "minimum_radial_separation_m": radial_clearance,
        "inner_outer_overlap_m3": 0.0 if radial_clearance > 0.0 else float("nan"),
        "circuits_sealed": bool(radial_clearance > 0.0),
    }


def audit_flow_separation(layout: dict) -> dict:
    """Verify the inner-bore fluid and outer-plenum fluid volumes are disjoint.

    This is the invariant the old concentric-ring geometry violated: the two
    propellant circuits must not intersect anywhere inside the injector.
    """
    analytic = analytic_flow_separation(layout)
    if not cadquery_available():
        return analytic
    cq = _cq()
    S = layout["coaxial"]
    inner = (cq.Workplane("XY").workplane(offset=S["z_feed_top"])
             .circle(S["Ri"]).extrude(S["z_holes"] - S["z_feed_top"])).val()
    outer = (cq.Workplane("XY").workplane(offset=S["z_pl_top"])
             .circle(S["pl_o"]).circle(S["Rp"] + S["clear"])
             .extrude(S["z_fp_top"] - S["z_pl_top"])).val()
    try:
        overlap = inner.intersect(outer)
        vol = sum(s.Volume() for s in overlap.Solids())
    except Exception:
        vol = float("nan")
    sealed = math.isfinite(vol) and abs(vol) <= 1e-9
    return {
        **analytic,
        "method": "cadquery_volume_intersection",
        "inner_role": S["inner_role"],
        "outer_role": S["outer_role"],
        "inner_outer_overlap_m3": float(vol),
        "circuits_sealed": bool(sealed),
    }


def audit_flow_connectivity(layout: dict) -> dict:
    """Verify both propellant voids connect continuously to their exits.

    This complements :func:`audit_flow_separation`: two disjoint circuits can
    still each contain a blocked inlet, isolated plenum, or decorative exit.
    The audit reconstructs the exact coaxial void primitives, requires a
    positive-volume handoff at every interface, and requires each complete
    circuit to fuse into one solid.  It is a topology gate, not a pressure-loss
    or maldistribution solution.
    """
    if not cadquery_available():
        return {
            "passed": False,
            "status": "not_evaluated_cadquery_unavailable",
            "model": "void_topology_only_not_hydraulic_cfd",
        }

    cq = _cq()
    S = layout["coaxial"]
    eps = max(2.0 * float(S["tol"]), 1.0e-4)
    threshold = 1.0e-18  # m^3 in the SI-valued construction model

    # Inner circuit: feed bore -> every radial opening.
    exit_height = (
        float(S["hole_d"])
        if S["radial_exit_style"] == "holes"
        else float(S["slot_height_m"])
    )
    bore = (
        cq.Workplane("XY")
        .workplane(offset=S["z_feed_top"] - eps)
        .circle(S["Ri"])
        .extrude(S["z_holes"] - S["z_feed_top"] + 2.0 * eps)
        .val()
    )
    exits = []
    for i in range(int(S["n_exit"])):
        angle = 360.0 * i / int(S["n_exit"])
        if S["radial_exit_style"] == "holes":
            opening = _radial_cylinder(
                cq,
                S["Ri"] - eps,
                S["Rp"] + eps,
                S["z_holes"],
                S["hole_d"],
                angle,
            ).val()
        else:
            depth = S["Rp"] - S["Ri"] + 2.0 * eps
            opening = (
                cq.Workplane("XY")
                .workplane(offset=S["z_holes"])
                .center(S["Rp"] - 0.5 * depth, 0.0)
                .box(
                    depth,
                    S["slot_width_m"],
                    exit_height,
                    centered=(True, True, True),
                )
                .rotate((0, 0, 0), (0, 0, 1), angle)
                .val()
            )
        exits.append(opening)

    # Outer circuit: lateral inlet(s) -> toroidal plenum -> distribution
    # holes -> collector -> the continuous annular metering sheet.
    plenum = _ring(
        cq,
        S["z_pl_top"],
        S["z_pl_bot"] - S["z_pl_top"],
        S["pl_o"],
        S["pl_i"],
    ).val()
    z_pl_mid = 0.5 * (S["z_pl_top"] + S["z_pl_bot"])
    inlets = [
        _radial_cylinder(
            cq,
            S["pl_i"] - eps,
            0.5 * S["face_od"] + eps,
            z_pl_mid,
            S["inlet_d"],
            S["inlet_angle_deg"] + 360.0 * i / int(S["inlet_count"]),
        ).val()
        for i in range(int(S["inlet_count"]))
    ]
    r_distribution = 0.5 * (S["Ro"] + S["col_o"])
    distribution = []
    for i in range(int(S["orifice_plate_hole_count"])):
        theta = 2.0 * math.pi * i / int(S["orifice_plate_hole_count"])
        distribution.append(cq.Solid.makeCylinder(
            0.5 * S["orifice_plate_hole_diameter_m"],
            S["z_fp_top"] - S["z_op_top"] + 2.0 * eps,
            cq.Vector(
                r_distribution * math.cos(theta),
                r_distribution * math.sin(theta),
                S["z_op_top"] - eps,
            ),
            cq.Vector(0.0, 0.0, 1.0),
        ))
    collector = _ring(
        cq,
        S["z_fp_top"] - eps,
        (-S["land_h"] + eps) - (S["z_fp_top"] - eps),
        S["col_o"],
        S["Rp"] + S["clear"],
    ).val()
    metering_gap = _ring(
        cq,
        -S["land_h"] - eps,
        S["land_h"] + 2.0 * eps,
        S["Ro"],
        S["Rp"],
    ).val()

    handoffs = {
        "minimum_inner_bore_to_exit_m3": min(
            float(abs(bore.intersect(opening).Volume())) for opening in exits
        ),
        "minimum_outer_inlet_to_plenum_m3": min(
            float(abs(plenum.intersect(inlet).Volume())) for inlet in inlets
        ),
        "minimum_plenum_to_distribution_hole_m3": min(
            float(abs(plenum.intersect(hole).Volume()))
            for hole in distribution
        ),
        "minimum_distribution_hole_to_collector_m3": min(
            float(abs(collector.intersect(hole).Volume()))
            for hole in distribution
        ),
        "collector_to_metering_gap_m3": float(
            abs(collector.intersect(metering_gap).Volume())
        ),
    }
    inner = bore.fuse(*exits)
    outer = plenum.fuse(*inlets, *distribution, collector, metering_gap)
    inner_connected = inner.isValid() and len(inner.Solids()) == 1
    outer_connected = outer.isValid() and len(outer.Solids()) == 1
    passed = bool(
        inner_connected
        and outer_connected
        and min(handoffs.values()) > threshold
    )
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "inner_single_connected_void": bool(inner_connected),
        "outer_single_connected_void": bool(outer_connected),
        "handoff_overlap_volumes_m3": handoffs,
        "minimum_required_overlap_m3": threshold,
        "model": "void_topology_only_not_pressure_loss_or_maldistribution_cfd",
    }


def audit_nominal_clearances(layout: dict) -> dict:
    """Report positive nominal gaps explicitly represented in the assembly."""
    S = layout["coaxial"]
    clearances = {
        "pintle_body_to_injector_body_radial_m":
            (S["Rp"] + S["clear"]) - S["Rp"],
        "replaceable_tip_thread_envelope_radial_m":
            S["tip_thread_socket"] - S["tip_thread_major"],
        "orifice_plate_bore_to_pintle_radial_m":
            (S["Rp"] + S["clear"]) - S["Rp"],
        "annular_metering_gap_m": S["Ro"] - S["Rp"],
    }
    passed = all(value > 0.0 for value in clearances.values())
    return {
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "clearances": clearances,
        "qualification": (
            "positive_nominal_geometry_only; tolerance stack, seal squeeze, "
            "thermal growth, pressure deflection, and surface finish remain "
            "drawing/analysis requirements"
        ),
    }


# ----------------------------------------------------------------------
#  Radial-exit open-area gate (measured on the built solids)
# ----------------------------------------------------------------------
# Minimum straight-through open fraction every radial exit must realise.
# Basis [RULE]: CAD_GEOMETRY_PROVENANCE_DECISION_2026-11-11 §7 P0.1 acceptance
# ("at least 0.98·A_design").  Hydraulic meaning: the orifice law at fixed mdot
# gives dp ∝ A^-2, so a passing part keeps the CAD-induced inner-stream dp
# error below (1/0.98)^2 - 1 = 4.1 %.  Applied per exit, not only to the
# total, so one missing jet in a large pattern still fails.
RADIAL_EXIT_MIN_OPEN_FRACTION = 0.98
# Sample lines per side of each exit's design cross-section (cell-centred).
# 12 gives 112 lines in a round hole (0.89 % of the aperture each) and 144 in
# a slot (0.69 % each), so the 2 % band is resolved by at least two lines.
# The even count keeps every line off the exit centreline, where a joint face
# through the exit plane would otherwise be sampled edge-on.
RADIAL_EXIT_GRID_CELLS = 12
# Hit-merging / contact length tolerance: 1 µm, 50x below the module's 50 µm
# default machining tolerance and 10x above OCCT's 1e-7 confusion tolerance in
# the metre-valued construction bodies.
_RADIAL_EXIT_LENGTH_TOL_M = 1.0e-6
# Neutral-file scale applied by cad._to_mm_step_solid to the export bodies.
_EXPORT_BODY_UNITS_PER_M = 1000.0


def analytic_radial_exit_window(layout: Mapping[str, Any]) -> dict:
    """CadQuery-free layout twin of :func:`audit_radial_exit_open_area`.

    The pintle-body spigot fills r in [Ri, tip_thread_major] up to
    ``z_tip_joint``; every radial exit spans ``z_holes ± exit_axial_extent/2``
    through r in [Ri, Rp].  The exits are clear of the joint only if the
    spigot top sits at least ``exit_joint_ligament`` below the exits' lower
    edge.  This checks resolved dimensions, not the built solids.
    """
    S = layout["coaxial"]
    extent = float(S["exit_axial_extent_m"])
    lower_edge = float(S["z_holes"]) - 0.5 * extent
    joint_top = float(S["z_tip_joint"])
    ligament = lower_edge - joint_top
    minimum = float(S["exit_joint_ligament_m"])
    passed = ligament >= minimum - 1.0e-12
    return {
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "method": "analytic_layout_twin_of_built_solid_open_area_gate",
        "joint_top_z_m": joint_top,
        "exit_lower_edge_z_m": lower_edge,
        "ligament_m": ligament,
        "minimum_ligament_m": minimum,
        # Reported only (P0.0 rule from the 2026-11-11 audit): with a cap
        # thinner than half the exit, the exit's top breaks into the nose.
        "cap_covers_exit_upper_half": bool(
            float(S["tip_cap_t"]) >= 0.5 * extent
        ),
    }


def _radial_exit_cross_section(S: Mapping[str, Any]) -> tuple[float, float]:
    """(tangential width, axial height) of one exit's design cross-section."""
    if S["radial_exit_style"] == "holes":
        diameter = float(S["hole_d"])
        return diameter, diameter
    return float(S["slot_width_m"]), float(S["slot_height_m"])


def _radial_exit_section_samples(S, cells: int) -> list[tuple[float, float]]:
    """Cell-centred (t, s) sample offsets inside one exit's cross-section."""
    width, height = _radial_exit_cross_section(S)
    round_hole = S["radial_exit_style"] == "holes"
    samples = []
    for i in range(cells):
        t = (-0.5 + (i + 0.5) / cells) * width
        for j in range(cells):
            s = (-0.5 + (j + 0.5) / cells) * height
            if round_hole and t * t + s * s > (0.5 * width) ** 2:
                continue
            samples.append((t, s))
    return samples


def _material_intervals_along(probe, start, direction, length, tol):
    """Material intervals [u0, u1] along ``start + u*direction``, 0<=u<=length.

    ``start`` lies outside the body's bounding box, so the walk begins outside
    material and OCCT's In/Out transitions give exact intervals.  Hits closer
    than ``tol`` are merged (an edge shared by two faces reports one hit per
    face).  If the transitions do not alternate, or the walk ends inside
    material that the solid classifier says is outside, the segment is
    re-classified at the midpoints between hits.  Returns
    ``(intervals, reclassified)``.
    """
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Lin, gp_Pnt
    from OCP.IntCurveSurface import IntCurveSurface_TransitionOnCurve as Tr
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    def point(u):
        return gp_Pnt(
            start.X() + u * direction.X(),
            start.Y() + u * direction.Y(),
            start.Z() + u * direction.Z(),
        )

    def is_material(u):
        classifier = probe.get("classifier")
        if classifier is None:
            classifier = BRepClass3d_SolidClassifier(probe["shape"])
            probe["classifier"] = classifier
        classifier.Perform(point(u), tol)
        return classifier.State() in (TopAbs_IN, TopAbs_ON)

    intersector = probe["intersector"]
    intersector.Perform(gp_Lin(start, direction), 0.0, length)
    done = bool(intersector.IsDone())
    hits = sorted(
        (
            (intersector.WParameter(k), intersector.Transition(k))
            for k in range(1, intersector.NbPnt() + 1)
        ),
        key=lambda hit: hit[0],
    ) if done else []
    groups: list[list[Any]] = []
    for u, transition in hits:
        if groups and u - groups[-1][0] <= tol:
            groups[-1][1].append(transition)
        else:
            groups.append([u, [transition]])

    consistent = done
    intervals: list[tuple[float, float]] = []
    inside, begin = False, 0.0
    for u, transitions in groups if consistent else []:
        n_in = transitions.count(Tr.IntCurveSurface_In)
        n_out = transitions.count(Tr.IntCurveSurface_Out)
        if n_in == n_out:            # tangent touch or graze: no change
            continue
        if n_in and n_out:
            consistent = False
            break
        if n_in:
            if inside:
                consistent = False
                break
            inside, begin = True, u
        else:
            if not inside:
                consistent = False
                break
            inside = False
            intervals.append((begin, u))
    if consistent and inside:
        # Legitimate when the segment ends in material; verify that once.
        if is_material(length):
            intervals.append((begin, length))
        else:
            consistent = False
    if consistent:
        return intervals, False

    cuts = sorted({0.0, float(length), *(u for u, _ in groups if 0.0 < u < length)})
    intervals = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= tol or not is_material(0.5 * (a + b)):
            continue
        if intervals and abs(intervals[-1][1] - a) <= tol:
            intervals[-1] = (intervals[-1][0], b)
        else:
            intervals.append((a, b))
    return intervals, True


def audit_radial_exit_open_area(
    bodies: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    length_scale: float = 1.0,
    min_open_fraction: float = RADIAL_EXIT_MIN_OPEN_FRACTION,
    grid_cells: int = RADIAL_EXIT_GRID_CELLS,
) -> dict:
    """Measure each radial exit's open cross-section on the built solids.

    For every exit, a cell-centred grid of lines parallel to the exit axis is
    laid over the exit's design cross-section (the hole circle or slot
    rectangle the hydraulic model sized).  Each line is intersected with every
    assembly body whose bounding box reaches the exit, and is *blocked* if
    any body has material on it inside the metering passage r in [Ri, Rp].
    The exit's open fraction is the share of unblocked lines, i.e. the
    straight-through open area as a fraction of the design area; the realised
    area is that fraction times the hydraulic model's per-exit area.

    ``bodies`` is ``{name: solid}`` in model units of ``length_scale`` per
    metre (1.0 for the SI construction bodies, 1000.0 for the millimetre
    export bodies).  Point sampling along lines is used instead of Boolean
    probes, per the 2026-11-11 audit (OCCT Booleans on sub-millimetre caps are
    fragile; a silent Boolean failure is one of the defects this gate found).
    This is a geometric gate, not a discharge-coefficient or pressure-loss
    result, and it does not see blockages thinner than the 1 µm tolerance.
    """
    from OCP.gp import gp_Dir, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

    S = layout["coaxial"]
    n_exit = int(S["n_exit"])
    scale = float(length_scale)
    tol = _RADIAL_EXIT_LENGTH_TOL_M * scale
    Ri, Rp, z_exit = float(S["Ri"]), float(S["Rp"]), float(S["z_holes"])
    width, height = _radial_exit_cross_section(S)
    samples = _radial_exit_section_samples(S, int(grid_cells))
    if n_exit < 1 or not samples:
        raise ValueError("radial-exit open-area gate needs exits and samples")
    intended_total = float(
        layout["hydraulic_basis"]["radial_opening_area_total_m2"]
    )
    intended_each = intended_total / n_exit
    w_lo, w_hi = Ri * scale, Rp * scale
    # Lines start outside the bodies on the chamber side and stop a quarter
    # wall inside the bore radius: a sampling window, not a design dimension.
    w_end = max(w_lo - 0.25 * (w_hi - w_lo), 0.0)

    probes: dict[str, dict[str, Any]] = {}
    for name, body in bodies.items():
        shape = body.val() if hasattr(body, "val") else body
        bb = shape.BoundingBox()
        intersector = IntCurvesFace_ShapeIntersector()
        intersector.Load(shape.wrapped, tol)
        probes[name] = {
            "shape": shape.wrapped,
            "bbox": (bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax),
            "intersector": intersector,
        }

    exits: list[dict[str, Any]] = []
    reclassified = 0
    evaluated: set[str] = set()
    for index, angle in enumerate(_radial_exit_angles_deg(S)):
        a = math.radians(angle)
        er = (math.cos(a), math.sin(a))
        et = (-math.sin(a), math.cos(a))
        corners = [
            ((r * er[0] + t * et[0]) * scale, (r * er[1] + t * et[1]) * scale)
            for r in (Ri, Rp) for t in (-0.5 * width, 0.5 * width)
        ]
        box = (
            min(c[0] for c in corners), min(c[1] for c in corners),
            (z_exit - 0.5 * height) * scale,
            max(c[0] for c in corners), max(c[1] for c in corners),
            (z_exit + 0.5 * height) * scale,
        )
        local = {
            name: probe for name, probe in probes.items()
            if all(
                probe["bbox"][k] <= box[k + 3] + tol
                and box[k] <= probe["bbox"][k + 3] + tol
                for k in range(3)
            )
        }
        evaluated.update(local)
        inward = gp_Dir(-er[0], -er[1], 0.0)
        blocked = 0
        blockers: set[str] = set()
        span = [math.inf, -math.inf]
        for t, s in samples:
            ox, oy, oz = t * et[0] * scale, t * et[1] * scale, (z_exit + s) * scale
            line_blocked = False
            for name, probe in local.items():
                bb = probe["bbox"]
                w_far = math.sqrt(
                    max(abs(bb[0] - ox), abs(bb[3] - ox)) ** 2
                    + max(abs(bb[1] - oy), abs(bb[4] - oy)) ** 2
                    + max(abs(bb[2] - oz), abs(bb[5] - oz)) ** 2
                ) + 1.0e-3 * scale
                start = gp_Pnt(ox + w_far * er[0], oy + w_far * er[1], oz)
                intervals, redone = _material_intervals_along(
                    probe, start, inward, w_far - w_end, tol
                )
                reclassified += int(redone)
                for u0, u1 in intervals:
                    lo = max(w_far - u1, w_lo)
                    hi = min(w_far - u0, w_hi)
                    if hi - lo > tol:
                        line_blocked = True
                        blockers.add(name)
                        span[0] = min(span[0], lo / scale)
                        span[1] = max(span[1], hi / scale)
            blocked += int(line_blocked)
        fraction = 1.0 - blocked / len(samples)
        exits.append({
            "index": index,
            "angle_deg": angle,
            "open_fraction": fraction,
            "open_area_m2": fraction * intended_each,
            "blocked_sample_count": blocked,
            "blocking_bodies": sorted(blockers),
            "blocked_radial_span_m": (
                None if blocked == 0 else [span[0], span[1]]
            ),
        })

    realised_total = sum(item["open_area_m2"] for item in exits)
    failing = [
        item["index"] for item in exits
        if item["open_fraction"] < min_open_fraction
    ]
    passed = not failing
    return {
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "method": "built_solid_line_sampling_parallel_to_each_exit_axis",
        "model": (
            "straight-through geometric open area of the built solids; not a "
            "discharge-coefficient or pressure-loss result"
        ),
        "radial_exit_style": S["radial_exit_style"],
        "exit_count": n_exit,
        "exit_plane_z_m": z_exit,
        "metering_passage_radial_span_m": [Ri, Rp],
        "design_cross_section_m": {"width": width, "height": height},
        "intended_area_total_m2": intended_total,
        "intended_area_per_exit_m2": intended_each,
        "cad_dimension_area_total_m2": float(S["radial_opening_area_m2"]),
        "realised_open_area_total_m2": realised_total,
        "realised_to_intended_area_ratio": realised_total / intended_total,
        "minimum_exit_open_fraction": min(
            item["open_fraction"] for item in exits
        ),
        "min_open_fraction_required": float(min_open_fraction),
        "failing_exit_indices": failing,
        "samples_per_exit": len(samples),
        "sample_weight_fraction": 1.0 / len(samples),
        "lines_reclassified_by_point_classifier": reclassified,
        "length_unit_scale_per_m": scale,
        "length_tolerance_m": _RADIAL_EXIT_LENGTH_TOL_M,
        "bodies_evaluated": sorted(evaluated),
        "tolerance_basis": (
            "per-exit open fraction >= 0.98 from the 2026-11-11 CAD audit "
            "P0.1 acceptance; dp ∝ A^-2 bounds the CAD-induced inner-stream "
            "dp error to 4.1 %"
        ),
        "exits": exits,
    }


def audit_part_set_radial_exit_open_area(
    part_set: "CoaxialPartSet", **kwargs: Any
) -> dict:
    """Run the open-area gate on a part set's exact millimetre export bodies."""
    bodies = {name: part.export_body for name, part in part_set.parts.items()}
    return audit_radial_exit_open_area(
        bodies,
        part_set.layout,
        length_scale=_EXPORT_BODY_UNITS_PER_M,
        **kwargs,
    )


def audit_component_interference(bodies: dict[str, Any]) -> dict:
    """Pairwise positive-volume interference gate for assembled hardware.

    Coincident mating faces are allowed; any positive shared material volume
    is rejected.  Bodies are supplied in SI model units, hence intersection
    volumes are numeric m^3 here (before neutral-file scaling).
    """
    names = list(bodies)
    pairs: list[dict[str, Any]] = []
    max_overlap = 0.0
    tolerance = 1.0e-15  # m^3 = 1e-6 mm^3, below kernel significance
    for i, left in enumerate(names):
        a = bodies[left].val() if hasattr(bodies[left], "val") else bodies[left]
        for right in names[i + 1:]:
            b = bodies[right].val() if hasattr(bodies[right], "val") else bodies[right]
            try:
                overlap = a.intersect(b)
                volume = float(sum(abs(s.Volume()) for s in overlap.Solids()))
            except Exception as exc:
                return {
                    "status": "failed_to_evaluate",
                    "error": f"{type(exc).__name__}: {exc}",
                    "pairs": pairs,
                    "passed": False,
                }
            max_overlap = max(max_overlap, volume)
            pairs.append({
                "components": [left, right],
                "overlap_m3": volume,
                "status": "pass" if volume <= tolerance else "fail",
            })
    return {
        "status": "pass" if max_overlap <= tolerance else "fail",
        "tolerance_m3": tolerance,
        "maximum_overlap_m3": max_overlap,
        "pairs": pairs,
        "passed": max_overlap <= tolerance,
    }


# ----------------------------------------------------------------------
#  Export
# ----------------------------------------------------------------------
_COLORS = {
    "pintle_body": (0.72, 0.30, 0.30),
    "pintle_tip": (0.30, 0.62, 0.32),
    "injector_body": (0.78, 0.74, 0.60),
    "orifice_plate": (0.32, 0.55, 0.72),
    "faceplate": (0.34, 0.36, 0.68),
}

# STEP is a boundary-representation interchange format, so export/import can
# re-fit analytic curves at the receiving OpenCascade tolerance.  A 1e-4
# relative volume gate (0.01 %) is still orders of magnitude tighter than the
# legacy 10 % face-only check and the 3--22 % analytic/CAD discrepancies this
# built-part contract replaces, while remaining stable for small perforated
# parts such as the replaceable pintle tip.
_STEP_ROUNDTRIP_VOLUME_REL_TOL = 1.0e-4


def export_coaxial_pintle_cad(
    inj,
    out_dir,
    *,
    spec=None,
    fmt="step",
    radial_style=None,
    part_set: CoaxialPartSet | None = None,
    build_part_set: bool = True,
    part_set_unavailable_reason: str | None = None,
) -> dict:
    """Export the five coaxial STEP bodies + a named assembly + a report.

    Bodies are built in SI metres and scaled to millimetres at the STEP
    boundary.  Each body is re-imported and gated as a single valid solid, and
    the inner/outer flow circuits are audited for separation.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    notes: list[str] = []
    radial_style = _resolved_radial_style(inj, radial_style)
    layout = resolve_coaxial_layout(inj, spec=spec)
    seal = analytic_flow_separation(layout)
    expected_geometry_id = coaxial_geometry_id(layout, radial_style)

    if fmt != "step":
        notes.append(f"coaxial mode is STEP-only; ignoring requested format {fmt!r}")

    if not cadquery_available():
        layout["cad_export"] = {
            "status": "cadquery_unavailable",
            "architecture": layout["architecture"],
            "radial_exit_style": radial_style,
            "geometry_id": coaxial_geometry_id(layout, radial_style),
            "representation": "report_only",
            "flow_separation_audit": seal,
            "radial_exit_window_audit": analytic_radial_exit_window(layout),
            "required_extra": "pip install -e .[cad]",
        }
        notes.append("coaxial STEP export requested but CadQuery/OpenCascade is "
                     "not installed; layout written, STEP skipped.")
        report = write_machined_pintle_report(
            layout, out_dir / "injector_manufacturing_report.json")
        files["manufacturing_report"] = str(report)
        return {"files": files, "notes": notes, "layout": layout}

    cq = _cq()
    failure: Exception | None = None
    try:
        if part_set is None:
            if not build_part_set:
                raise RuntimeError(
                    part_set_unavailable_reason
                    or "the production injector part set was unavailable after "
                    "the caller's build-once attempt"
                )
            part_set = build_coaxial_part_set(
                inj, spec=spec, layout=layout, radial_style=radial_style
            )
            part_set_source = "built_once_by_exporter"
        else:
            if part_set.geometry_id != expected_geometry_id:
                raise RuntimeError(
                    "supplied injector part-set geometry_id does not match the "
                    f"resolved export layout: {part_set.geometry_id!r} != "
                    f"{expected_geometry_id!r}"
                )
            if str(part_set.radial_style) != radial_style:
                raise RuntimeError(
                    "supplied injector part-set radial style does not match "
                    f"the export request: {part_set.radial_style!r} != "
                    f"{radial_style!r}"
                )
            part_set_source = "caller_supplied_build_once_record"
        expected_parts = set(_COLORS)
        supplied_parts = set(part_set.parts)
        if supplied_parts != expected_parts:
            raise RuntimeError(
                "production injector part set must contain exactly the five "
                f"exported bodies: expected {sorted(expected_parts)}, got "
                f"{sorted(supplied_parts)}"
            )
        bodies_si = {name: part.body for name, part in part_set.parts.items()}
        interference = audit_component_interference(bodies_si)
        if not interference["passed"]:
            raise RuntimeError(
                "coaxial injector component interference gate failed: "
                f"{interference}"
            )
        connectivity = audit_flow_connectivity(layout)
        if not connectivity["passed"]:
            raise RuntimeError(
                "coaxial injector flow-connectivity gate failed: "
                f"{connectivity}"
            )
        # Functional gate on the exact export bodies: every radial exit must
        # realise its hydraulic metering area (connectivity above only checks
        # idealised void primitives).
        exit_open_area = audit_radial_exit_open_area(
            {name: part.export_body for name, part in part_set.parts.items()},
            layout,
            length_scale=_EXPORT_BODY_UNITS_PER_M,
        )
        if not exit_open_area["passed"]:
            raise RuntimeError(
                "coaxial injector radial-exit open-area gate failed: minimum "
                "exit open fraction "
                f"{exit_open_area['minimum_exit_open_fraction']:.4f} < "
                f"{exit_open_area['min_open_fraction_required']:.2f}; "
                "realised/intended area "
                f"{exit_open_area['realised_to_intended_area_ratio']:.4f}; "
                f"failing exits {exit_open_area['failing_exit_indices']}"
            )
        clearances = audit_nominal_clearances(layout)
        if not clearances["passed"]:
            raise RuntimeError(
                "coaxial injector nominal-clearance gate failed: "
                f"{clearances}"
            )
        # These are the exact BREP objects already measured by the part-set
        # contract; do not rebuild or rescale them before neutral-file export.
        bodies = {
            name: part.export_body for name, part in part_set.parts.items()
        }

        inspections: dict[str, Any] = {}
        asm = cq.Assembly(name="pintle_injector_coaxial")
        for name, solid in bodies.items():
            path = out_dir / f"{name}.step"
            cq.exporters.export(solid, str(path), exportType="STEP")
            insp = inspect_machined_step(path)
            if not (insp["single_solid"] and insp["all_solids_valid"]):
                raise RuntimeError(
                    f"{name} STEP round-trip is not one valid solid: {insp}")
            expected_mm3 = part_set.parts[name].volume_m3 * 1.0e9
            roundtrip_mm3 = float(sum(insp["volumes_mm3"]))
            volume_error = abs(roundtrip_mm3 - expected_mm3) / max(
                expected_mm3, 1.0e-30
            )
            if (
                part_set.parts[name].valid_for_mass
                and volume_error > _STEP_ROUNDTRIP_VOLUME_REL_TOL
            ):
                raise RuntimeError(
                    f"{name} STEP round-trip volume changed by "
                    f"{volume_error:.3e}; built-part mass and artifact no "
                    "longer describe the same body"
                )
            insp["built_part_volume_m3"] = part_set.parts[name].volume_m3
            insp["roundtrip_volume_relative_error"] = volume_error
            insp["roundtrip_volume_relative_tolerance"] = (
                _STEP_ROUNDTRIP_VOLUME_REL_TOL
            )
            inspections[name] = insp
            files[name] = str(path)
            asm.add(solid, name=name, color=cq.Color(*_COLORS[name]))

        # Keep the ecosystem's "machined assembly" filename (the engine-assembly
        # child list and CLI look for it); the architecture is now coaxial.
        assembly_path = out_dir / "injector_assembly_machined.step"
        try:
            asm.export(str(assembly_path))
        except Exception:
            asm.save(str(assembly_path))
        assembly_insp = inspect_machined_step(assembly_path)
        if not (
            assembly_insp["all_solids_valid"]
            and assembly_insp["solid_count"] == len(bodies)
        ):
            raise RuntimeError(
                "coaxial assembly STEP round-trip failed: "
                f"{assembly_insp}"
            )
        files["machined_assembly"] = str(assembly_path)

        units_path = out_dir / "injector_cad_units.json"
        units_path.write_text(
            json.dumps({
                "schema": "raosim.cad_units.v1",
                "public_api_linear_unit": "m",
                "neutral_file_linear_unit": "mm",
                "volume_unit": "mm^3",
                "stl_unit_policy": (
                    "STL has no embedded unit; RaoRocketSim neutral CAD uses "
                    "millimetre numeric coordinates"
                ),
                "files": {
                    Path(value).name: "mm"
                    for value in files.values()
                    if str(value).lower().endswith(".step")
                },
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        files["cad_units"] = str(units_path)

        seal = audit_flow_separation(layout)
        if not seal["circuits_sealed"]:
            notes.append(
                f"WARNING: inner/outer flow circuits overlap by "
                f"{seal['inner_outer_overlap_m3']:.3e} m^3 — not sealed.")
        layout["cad_export"] = {
            "status": "step_written",
            "architecture": layout["architecture"],
            "radial_exit_style": radial_style,
            "representation": "coaxial_five_part_solids_of_revolution",
            "geometry_id": part_set.geometry_id,
            "part_set_source": part_set_source,
            "measured_part_volumes_m3": {
                name: part.volume_m3 for name, part in part_set.parts.items()
            },
            "roundtrip_artifact_part_volumes_m3": {
                name: float(sum(inspection["volumes_mm3"])) * 1.0e-9
                for name, inspection in inspections.items()
            },
            "cad_linked_mass_eligible": all(
                part.valid_for_mass for part in part_set.parts.values()
            ),
            "mass_ledger_builder": (
                "raosim.mass_ledger.injector_mass_ledger_from_built_parts"
            ),
            "files": files.copy(),
            "inspection": inspections,
            "assembly_inspection": assembly_insp,
            "component_interference_audit": interference,
            "flow_separation_audit": seal,
            "flow_connectivity_audit": connectivity,
            "radial_exit_window_audit": analytic_radial_exit_window(layout),
            "radial_exit_open_area_audit": exit_open_area,
            "nominal_clearance_audit": clearances,
            "geometry_topology_ready_for_cold_flow_build": not any(
                gate.get("status") == "fail"
                for gate in layout.get("manufacturing_gates", [])
            ),
            "cold_flow_release_ready": False,
            "hot_fire_release_ready": False,
            "hardware_qualified": False,
            "external_release_blockers": [
                "released toleranced drawings and process plan",
                "selected seal standards, squeeze, and pressure qualification",
                "fastener/thread preload, proof, and locking substantiation",
                "proof/leak test and cold-flow distribution evidence",
                "thermal/structural/stability analysis and hot-fire evidence",
            ],
            "parts": [
                "pintle body (inner propellant down the central bore)",
                "pintle tip (replaceable; radial %s at skip = 1 pintle diameter)"
                % ("jets" if radial_style == "holes" else "slots"),
                "injector body (lateral inlet + toroidal plenum for the outer stream)",
                "orifice plate (distributes the outer stream into the collector)",
                "faceplate (continuous metering gap -> axial sheet on the pintle)",
            ],
        }
    except Exception as exc:
        failure = exc
        layout["cad_export"] = {
            "status": "step_export_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        notes.append(f"coaxial STEP export failed: {type(exc).__name__}: {exc}")

    report = write_machined_pintle_report(
        layout, out_dir / "injector_manufacturing_report.json")
    files["manufacturing_report"] = str(report)
    if failure is not None:
        raise RuntimeError(
            "coaxial injector CAD failed a required geometry/export gate; "
            f"diagnostics were written to {report}: "
            f"{type(failure).__name__}: {failure}"
        ) from failure
    return {"files": files, "notes": notes, "layout": layout}
