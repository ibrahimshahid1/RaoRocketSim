"""OpenCascade regenerative-wall manufacturing geometry.

This module builds one material body containing:

* the hot-gas liner;
* the ribs/lands between passages;
* the outer closeout jacket;
* lofted rectangular channel voids following axial or helical paths;
* annular inlet/outlet plenums; and
* radial inlet/outlet ports.

All public geometry inputs use SI metres.  CadQuery/OpenCascade uses
millimetres internally, so the conversion is explicit at the kernel boundary.
The result is exported as a true STEP B-rep and re-imported for validation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from lrekit.components.cooling.profile import helix_stretch_factors, normal_offset_contour
from lrekit.components.cooling.volumes import integrate_regen_volumes, regen_geometry_id

_MM = 1000.0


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
            "cooling-aware B-rep export requires CadQuery/OpenCascade"
        ) from exc
    return cq


def _clean_profile(profile: Any, max_sections: int) -> dict[str, np.ndarray]:
    fields = {
        "x": np.asarray(profile.x, dtype=float),
        "r": np.asarray(profile.r_inner, dtype=float),
        "t_hot": np.asarray(profile.t_hot, dtype=float),
        "w": np.asarray(profile.channel_width, dtype=float),
        "h": np.asarray(profile.channel_height, dtype=float),
        "t_jacket": np.asarray(profile.t_jacket, dtype=float),
    }
    n = len(fields["x"])
    if any(a.shape != (n,) for a in fields.values()):
        raise ValueError("all RegenWallProfile arrays must have equal length")
    order = np.argsort(fields["x"], kind="stable")
    fields = {k: v[order] for k, v in fields.items()}
    span = max(float(np.ptp(fields["x"])), 1e-12)
    keep = np.concatenate([
        [True],
        np.diff(fields["x"]) > 1e-9 * span,
    ])
    fields = {k: v[keep] for k, v in fields.items()}
    if len(fields["x"]) < 4:
        raise ValueError("regen CAD needs at least four unique axial stations")
    if len(fields["x"]) > max_sections:
        idx = np.unique(
            np.linspace(0, len(fields["x"]) - 1, max_sections).astype(int)
        )
        fields = {k: v[idx] for k, v in fields.items()}
    if min(
        float(np.min(fields[k]))
        for k in ("r", "t_hot", "w", "h", "t_jacket")
    ) <= 0.0:
        raise ValueError("regen CAD dimensions must be positive")
    return fields


def _normal_offset_mm(x, r, distance):
    xo, ro = normal_offset_contour(x, r, distance)
    return xo * _MM, ro * _MM


def _radius_at_x(x_query, x_profile, r_profile):
    """Interpolate a normal-offset profile onto common axial sections."""
    order = np.argsort(np.asarray(x_profile, dtype=float), kind="stable")
    xp = np.asarray(x_profile, dtype=float)[order]
    rp = np.asarray(r_profile, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-12])
    return np.interp(np.asarray(x_query, dtype=float), xp[keep], rp[keep])


def _annular_sector_wire(cq, x_m, r_inner_m, r_outer_m, theta0, theta1):
    """Closed wall-conformal annular-sector wire in a plane normal to x."""
    x_mm = float(x_m) * _MM
    ri_mm = float(r_inner_m) * _MM
    ro_mm = float(r_outer_m) * _MM
    if not (0.0 < ri_mm < ro_mm):
        raise ValueError("annular-sector radii must satisfy 0 < inner < outer")
    if not theta1 > theta0:
        raise ValueError("annular-sector angles must be increasing")

    # CadQuery's circle in the YZ plane uses angle=-90 deg at +Y.
    a0 = math.degrees(float(theta0)) - 90.0
    a1 = math.degrees(float(theta1)) - 90.0
    floor = cq.Edge.makeCircle(
        ri_mm, (x_mm, 0.0, 0.0), (1.0, 0.0, 0.0), a0, a1
    )
    ceiling = cq.Edge.makeCircle(
        ro_mm, (x_mm, 0.0, 0.0), (1.0, 0.0, 0.0), a0, a1
    )

    def point(radius_mm, theta):
        return cq.Vector(
            x_mm,
            radius_mm * math.cos(float(theta)),
            radius_mm * math.sin(float(theta)),
        )

    side0 = cq.Edge.makeLine(point(ri_mm, theta0), point(ro_mm, theta0))
    side1 = cq.Edge.makeLine(point(ri_mm, theta1), point(ro_mm, theta1))
    wire = cq.Wire.assembleEdges([floor, side1, ceiling, side0])
    if not wire.isValid() or not wire.IsClosed():
        raise RuntimeError("failed to build a closed annular-sector wire")
    return wire


def _pattern_wrapped_shapes(base_shape, count: int):
    """Circular pattern using OCC locations/shared geometry, not deep copies."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

    wrapped = [base_shape.wrapped]
    axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0))
    for i in range(1, int(count)):
        trsf = gp_Trsf()
        trsf.SetRotation(axis, 2.0 * math.pi * i / int(count))
        wrapped.append(
            BRepBuilderAPI_Transform(
                base_shape.wrapped, trsf, False, False
            ).Shape()
        )
    return wrapped


def _kernel_boolean(
    cq,
    argument_shapes,
    tool_shapes=(),
    *,
    operation: str,
    fuzzy_tolerance_mm: float,
    glue: str = "off",
    run_parallel: bool = True,
):
    """One OpenCascade multi-shape Boolean operation (parallel by default)."""
    from OCP.BOPAlgo import BOPAlgo_GlueEnum
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape

    arguments = TopTools_ListOfShape()
    for shape in argument_shapes:
        arguments.Append(getattr(shape, "wrapped", shape))
    tools = TopTools_ListOfShape()
    for shape in tool_shapes:
        tools.Append(getattr(shape, "wrapped", shape))

    if operation == "fuse":
        if tools.IsEmpty():
            # BRepAlgoAPI_Fuse expects at least one argument and one tool.
            all_shapes = list(argument_shapes)
            if len(all_shapes) < 2:
                return all_shapes[0], {
                    "operation": "fuse",
                    "run_parallel": bool(run_parallel),
                    "glue": glue,
                }
            arguments = TopTools_ListOfShape()
            arguments.Append(getattr(all_shapes[0], "wrapped", all_shapes[0]))
            tools = TopTools_ListOfShape()
            for shape in all_shapes[1:]:
                tools.Append(getattr(shape, "wrapped", shape))
        op = BRepAlgoAPI_Fuse()
    elif operation == "cut":
        if tools.IsEmpty():
            raise ValueError("cut operation needs at least one tool")
        op = BRepAlgoAPI_Cut()
    else:
        raise ValueError(f"unknown Boolean operation {operation!r}")

    glue_map = {
        "off": BOPAlgo_GlueEnum.BOPAlgo_GlueOff,
        "shift": BOPAlgo_GlueEnum.BOPAlgo_GlueShift,
        "full": BOPAlgo_GlueEnum.BOPAlgo_GlueFull,
    }
    op.SetArguments(arguments)
    op.SetTools(tools)
    op.SetRunParallel(bool(run_parallel))
    op.SetUseOBB(True)
    op.SetNonDestructive(True)
    op.SetGlue(glue_map[glue])
    op.SetFuzzyValue(float(fuzzy_tolerance_mm))
    op.Build()
    if not op.IsDone():
        raise RuntimeError(f"OpenCascade {operation} did not complete")
    op.SimplifyResult(True, True)
    shape = cq.Shape.cast(op.Shape())
    return shape, {
        "operation": operation,
        "run_parallel": bool(run_parallel),
        "use_obb": True,
        "non_destructive": True,
        "glue": glue,
        "fuzzy_tolerance_mm": float(fuzzy_tolerance_mm),
    }


def _dominant_solid(cq, shape, *, max_sliver_fraction: float = 1e-5):
    """Return one valid dominant solid, tolerating only kernel-scale slivers."""
    solids = shape.Solids()
    if not solids:
        raise RuntimeError("Boolean result contains no solids")
    dominant = max(solids, key=lambda solid: float(solid.Volume()))
    dominant_volume = abs(float(dominant.Volume()))
    sliver_volume = sum(
        abs(float(solid.Volume()))
        for solid in solids
        if not solid.isSame(dominant)
    )
    fraction = sliver_volume / max(dominant_volume, 1e-12)
    if not dominant.isValid() or fraction > max_sliver_fraction:
        volumes = sorted(
            (float(solid.Volume()) for solid in solids), reverse=True
        )
        raise RuntimeError(
            "Boolean result is not one dominant valid solid "
            f"(solid_count={len(solids)}, sliver_fraction={fraction:.3e}, "
            f"volumes_mm3={volumes[:8]})"
        )
    return cq.Shape.cast(dominant.wrapped), {
        "raw_solid_count": len(solids),
        "discarded_sliver_volume_mm3": float(sliver_volume),
        "discarded_sliver_fraction": float(fraction),
        "max_sliver_fraction": float(max_sliver_fraction),
    }


def _shape_fix(cq, shape, *, precision_mm: float):
    """Run OpenCascade's general shape healer before STEP serialization."""
    from OCP.ShapeFix import ShapeFix_Shape

    fixer = ShapeFix_Shape(shape.wrapped)
    fixer.SetPrecision(float(precision_mm))
    fixer.SetMinTolerance(0.1 * float(precision_mm))
    fixer.SetMaxTolerance(10.0 * float(precision_mm))
    fixer.Perform()
    fixed = cq.Shape.cast(fixer.Shape())
    return fixed, {
        "performed": True,
        "precision_mm": float(precision_mm),
        "minimum_tolerance_mm": 0.1 * float(precision_mm),
        "maximum_tolerance_mm": 10.0 * float(precision_mm),
    }


def _revolve_between(cq, x, r_inner, r_outer_x, r_outer):
    points = list(zip(x * _MM, r_inner * _MM))
    points += list(zip(r_outer_x[::-1] * _MM, r_outer[::-1] * _MM))
    return (
        cq.Workplane("XY")
        .polyline([(float(a), float(b)) for a, b in points])
        .close()
        .revolve(360.0, (0, 0, 0), (1, 0, 0))
        .val()
    )


def _exact_span_band(cq, x, r, inner_offset, outer_offset, x_lo, x_hi):
    """Revolved band between two wall-normal offsets over EXACTLY [x_lo, x_hi].

    The offsets are taken at the profile stations and interpolated linearly
    in x (the liner/jacket revolves are linear between the same stations),
    and the end faces are constant-x planes like the body's own ends.

    IBR-48: the old construction snapped any span holding fewer than three
    stations to the four NEAREST stations, so a 9 mm end seal on the
    16-station test bell became a 300 mm annulus filling half the channels
    (and made the OCCT fuse drop the liner), and plenums grew the same way.
    """
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    x_lo = float(max(x_lo, x[0]))
    x_hi = float(min(x_hi, x[-1]))
    if not x_hi > x_lo:
        raise ValueError("annular band needs x_hi > x_lo inside the profile")
    xi, ri = normal_offset_contour(x, r, inner_offset)
    xo, ro = normal_offset_contour(x, r, outer_offset)
    r_in = _radius_at_x(x, xi, ri)
    r_out = _radius_at_x(x, xo, ro)
    xs = np.concatenate([[x_lo], x[(x > x_lo) & (x < x_hi)], [x_hi]])
    return _revolve_between(
        cq, xs, np.interp(xs, x, r_in), xs, np.interp(xs, x, r_out)
    )


def _annular_band(cq, x, r, inner_offset, outer_offset, x_lo, x_hi):
    """Band over the SAME axial span and end planes as :func:`_annular_plenum`."""
    return _exact_span_band(cq, x, r, inner_offset, outer_offset, x_lo, x_hi)


def _annular_plenum(cq, x, r, t_hot, h, x_lo, x_hi, clearance_m):
    t_hot = np.asarray(t_hot, dtype=float)
    h = np.asarray(h, dtype=float)
    return _exact_span_band(
        cq, x, r, t_hot + clearance_m, t_hot + h - clearance_m, x_lo, x_hi
    )


def _channel_loft(
    cq,
    *,
    x,
    r,
    t_hot,
    width,
    height,
    helix_turns,
    n_channels,
    x_lo,
    x_hi,
    clearance_m,
):
    """One channel void as a loft of ANNULAR-SEGMENT cross-sections.

    A regen channel is bounded by the cylindrical floor (liner OD) and
    ceiling (floor + h) — both surfaces of revolution — and two near-radial
    rib faces.  Building each loft section as an annular segment whose four
    corners lie ON those floor/ceiling radii (``r_floor``/``r_ceil``), rather
    than a flat frame-oriented rectangle, makes the void faces coincide with
    the body's revolved surfaces, so the Boolean cut is clean.  This matters
    for HELICAL channels: a flat rectangle's chord-vs-arc mismatch against the
    cylinders sheds many tiny sliver solids and the single-solid model fails;
    the annular segment cuts to one valid solid with no slivers.  The arc
    half-width is clamped below the half-pitch so neighbouring channels never
    overlap when the section is circular-patterned.
    """
    mask = (x >= x_lo) & (x <= x_hi)
    ids = np.flatnonzero(mask)
    if len(ids) < 4:
        raise ValueError("channel path has fewer than four loft sections")
    x = x[ids]
    r = r[ids]
    t_hot = t_hot[ids]
    width = width[ids]
    height = height[ids]

    # Resolve the helix finely enough that the angular step between loft
    # sections stays small (≈ 8°).  A ruled loft between widely-rotated
    # sections cuts a straight chord across the spiral, under-counting the
    # swept void volume (the void fraction otherwise shrinks as turns rise).
    # The channel sweeps ``helix_turns`` full turns over this active span.
    sweep_deg = 360.0 * abs(float(helix_turns))
    n_need = max(len(x), int(math.ceil(sweep_deg / 8.0)) + 1)
    if n_need > len(x):
        xn = np.linspace(float(x[0]), float(x[-1]), n_need)
        r = np.interp(xn, x, r)
        t_hot = np.interp(xn, x, t_hot)
        width = np.interp(xn, x, width)
        height = np.interp(xn, x, height)
        x = xn

    # Wall-normal offset curves shift both x and r.  Interpolate those curves
    # back onto common axial section planes so each arc lies on the same
    # revolved floor/ceiling surface used by the material envelope.
    xf, rf = normal_offset_contour(x, r, t_hot + clearance_m)
    xc, rc = normal_offset_contour(
        x, r, t_hot + height - clearance_m
    )
    xm, rm = normal_offset_contour(x, r, t_hot + 0.5 * height)
    r_floor = _radius_at_x(x, xf, rf)
    r_ceil = _radius_at_x(x, xc, rc)
    r_mid = _radius_at_x(x, xm, rm)
    frac = (x - x[0]) / max(float(x[-1] - x[0]), 1e-12)
    theta_c = 2.0 * math.pi * float(helix_turns) * frac
    half_pitch = math.pi / max(int(n_channels), 1)
    eff_width = np.maximum(width - 2.0 * clearance_m, 1e-6)
    stretch = helix_stretch_factors(
        x,
        r,
        helix_turns=helix_turns,
        t_wall=t_hot,
        channel_height=height,
    )
    half_arc = (
        eff_width * stretch
        / (2.0 * np.maximum(r_mid, 1e-9))
    )
    if np.any(half_arc >= half_pitch):
        raise ValueError(
            "channel width reaches or exceeds the circular pitch in the "
            "cooling-aware B-rep"
        )

    wires = []
    for i in range(len(x)):
        th0, th1 = theta_c[i] - half_arc[i], theta_c[i] + half_arc[i]
        wires.append(
            _annular_sector_wire(
                cq, x[i], r_floor[i], r_ceil[i], th0, th1
            )
        )
    return cq.Solid.makeLoft(wires, ruled=True)


def inspect_regen_step(path: str | Path) -> dict:
    """Re-import a STEP file and report B-rep topology and dimensions."""
    return _inspect_regen_step_solids(path)[0]


def _inspect_regen_step_solids(path: str | Path) -> tuple[dict, list]:
    """:func:`inspect_regen_step` plus the re-imported solids (for gates)."""
    cq = _cq()
    path = Path(path).expanduser().resolve()
    imported = cq.importers.importStep(str(path))
    shapes = imported.vals()
    solids = [solid for shape in shapes for solid in shape.Solids()]
    valid = bool(solids) and all(s.isValid() for s in solids)
    if solids:
        bbox = solids[0].BoundingBox()
        volume = float(sum(s.Volume() for s in solids))
        bbox_mm = {
            "x": float(bbox.xlen),
            "y": float(bbox.ylen),
            "z": float(bbox.zlen),
        }
    else:
        volume = 0.0
        bbox_mm = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {
        "path": str(path),
        "representation": "brep",
        "shape_count": len(shapes),
        "solid_count": len(solids),
        "valid": valid,
        "single_solid": len(solids) == 1,
        "volume_mm3": volume,
        "bounding_box_mm": bbox_mm,
    }, solids


# --------------------------------------------------------------------------- #
# Bolted-interface flange on the regen body (IBR-48 defect 5) and the B-rep    #
# measurements that gate it.  The flange dimensions are NOT chosen here: they  #
# come from the shared bolted-interface resolution that also sizes the         #
# injector faceplate (lrekit.assembly.interfaces).  Duck-typed so this         #
# component module does not import the assembly layer.                         #
# --------------------------------------------------------------------------- #
_FLANGE_FIELDS = (
    ("flange_outer_diameter", "flange_outer_diameter_m"),
    ("flange_length", "flange_length_m"),
    ("bolt_count", "bolt_count"),
    ("bolt_circle_diameter", "bolt_circle_diameter_m"),
    ("bolt_hole_diameter", "bolt_hole_diameter_m"),
    ("chamber_outer_diameter", "chamber_outer_diameter_m"),
    ("edge_distance_requirement", "edge_distance_requirement_m"),
)


def regen_flange_spec(flange: Any) -> dict:
    """Normalise a bolted-interface resolution (object or ``to_dict``)."""
    spec: dict[str, Any] = {}
    for attr, key in _FLANGE_FIELDS:
        if isinstance(flange, dict):
            value = flange.get(key, flange.get(attr))
        else:
            value = getattr(flange, attr, None)
        if value is None:
            raise ValueError(f"regen flange resolution is missing {attr}")
        spec[attr] = int(value) if attr == "bolt_count" else float(value)
    if spec["bolt_count"] < 3:
        raise ValueError("regen flange needs at least three bolts")
    for attr, value in spec.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"regen flange {attr} must be finite and positive")
    basis = (
        flange.get("chamber_outer_diameter_basis")
        if isinstance(flange, dict)
        else getattr(flange, "chamber_outer_diameter_basis", None)
    )
    spec["chamber_outer_diameter_basis"] = basis
    return spec


def _jacket_polyline_radius(x_query, x, r_outer_at_x):
    """Radius of the revolved jacket polyline (stations joined linearly)."""
    return np.interp(np.asarray(x_query, dtype=float), x, r_outer_at_x)


def _regen_flange_collar(
    cq,
    *,
    x,
    r,
    r_outer_at_x,
    spec: dict,
    bond_overlap: float,
    seal_center_radius: float | None = None,
    seal_groove_width: float | None = None,
):
    """Integral bolted flange collar on the regen jacket at the injector end.

    Geometry (axis +X, injector end at ``x0 = min(x)``):

    * axial span ``[x0, x0 + flange_length]`` so the flange's sealing face is
      coplanar with the body's injector-end face (liner + inlet seal + jacket),
      keeping the analysed chamber length and the cooled hot-gas surface
      intact (unlike the uniform ``wall.step`` disk, which sits upstream of
      ``x0``);
    * bore conformal to the jacket outer surface, sunk by the same
      ``bond_overlap`` the ribs use, so the one multi-shape fuse joins it to
      the jacket with a positive-volume bond rather than coincident faces;
    * outer radius ``flange_outer_diameter / 2``;
    * ``bolt_count`` axial through-holes on the bolt circle at
      ``theta_i = 2*pi*i/N`` in the YZ plane, the ``wall.step`` convention.

    Fails closed (ValueError) if the resolution does not clear this body:
    hole inner edge minus the jacket OD must meet the resolution's own
    edge-distance requirement, and the resolution's bore datum must cover
    the jacket (the P0.0 chamber invariant), so a liner-OD resolution
    (defect 4) cannot silently produce a flange whose holes cut the jacket.
    """
    x0 = float(x[0])
    length = float(spec["flange_length"])
    # The collar is a constant-OD ring: it needs a constant-radius chamber
    # section (the cylinder) under its whole span.  On a converging cone the
    # conformal bond is a thin conical sliver that OpenCascade's fuse does
    # not join (measured: separate solids after minutes), so refuse fast.
    # Tolerance = the kernel's 1e-3 mm fuzzy value, not a design number.
    r_span = np.interp(
        np.concatenate([[x0, x0 + length], x[(x > x0) & (x < x0 + length)]]),
        x, r,
    )
    if float(np.ptp(r_span)) > 1.0e-6:
        raise ValueError(
            "regen flange span [x0, x0 + flange_length] = "
            f"[{x0*1e3:.3f}, {(x0 + length)*1e3:.3f}] mm is not on a "
            "constant-radius chamber section (gas-side radius varies by "
            f"{np.ptp(r_span)*1e3:.3f} mm); a collar flange needs a "
            "cylindrical chamber at least one flange length long"
        )
    span_stations = x[(x > x0) & (x < x0 + length)]
    xs = np.unique(np.concatenate([
        np.linspace(x0, x0 + length, 9), span_stations,
    ]))
    r_body = _jacket_polyline_radius(xs, x, r_outer_at_x)
    r_body_max = float(np.max(r_body))
    r_flange = 0.5 * spec["flange_outer_diameter"]
    hole_r = 0.5 * spec["bolt_hole_diameter"]
    bolt_r = 0.5 * spec["bolt_circle_diameter"]
    hole_edge = bolt_r - hole_r
    edge_req = spec["edge_distance_requirement"]
    tol = 1.0e-9
    pre_gates = {
        "hole_land_to_cooled_body_margin_m": (
            hole_edge - r_body_max - edge_req
        ),
        "outer_land_margin_m": r_flange - (bolt_r + hole_r) - edge_req,
    }
    failed = {k: v for k, v in pre_gates.items() if v < -tol}
    # The bore datum is checked as a declared contract, not a float compare:
    # the resolver evaluates the full-resolution profile while this collar
    # sits on the down-sampled CAD jacket polyline, so the two radii differ
    # by discretisation on a sloped joint.  A resolution sized from the
    # liner OD (defect 4) is rejected outright.
    basis = spec.get("chamber_outer_diameter_basis")
    datum_margin = 0.5 * spec["chamber_outer_diameter"] - r_body_max
    if basis is not None and basis != "cooled_body_outer_diameter_at_joint":
        failed["bore_datum_basis"] = basis
    elif basis is None and datum_margin < -tol:
        failed["bore_datum_covers_cooled_body_m"] = datum_margin
    pre_gates["bore_datum_minus_cad_jacket_radius_m"] = datum_margin
    pre_gates["bore_datum_basis"] = basis
    if failed:
        raise ValueError(
            "bolted-interface resolution does not clear the regen body "
            f"(jacket OD radius {r_body_max*1e3:.3f} mm over the flange span; "
            f"failed: {failed}); resolve the interface around the cooled-body "
            "OD (resolve_cooled_body_interface_geometry)"
        )
    seal = None
    if seal_center_radius is not None and seal_groove_width is not None:
        seal_lo = float(seal_center_radius) - 0.5 * float(seal_groove_width)
        seal_hi = float(seal_center_radius) + 0.5 * float(seal_groove_width)
        seal = {
            "seal_center_radius_m": float(seal_center_radius),
            "seal_groove_width_m": float(seal_groove_width),
            "inner_land_m": seal_lo - float(r[0]),
            "outer_land_to_hole_edge_m": hole_edge - seal_hi,
        }
        if seal["inner_land_m"] <= 0.0 or seal["outer_land_to_hole_edge_m"] <= 0.0:
            raise ValueError(
                "injector seal groove does not land on the regen body's "
                f"solid joint face between bore and bolt holes: {seal}"
            )

    collar = _revolve_between(
        cq, xs, r_body - float(bond_overlap), xs, np.full_like(xs, r_flange)
    )
    count = int(spec["bolt_count"])
    eps_mm = max(1.0e-2, 1.0e-3 * length * _MM)
    cutters = []
    for i in range(count):
        theta = 2.0 * math.pi * i / count
        cutters.append(cq.Solid.makeCylinder(
            hole_r * _MM,
            length * _MM + 2.0 * eps_mm,
            pnt=(
                x0 * _MM - eps_mm,
                bolt_r * _MM * math.cos(theta),
                bolt_r * _MM * math.sin(theta),
            ),
            dir=(1.0, 0.0, 0.0),
        ))
    collar = collar.cut(cq.Compound.makeCompound(cutters))
    solids = collar.Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise RuntimeError("regen flange collar is not one valid solid")
    record = {
        "model": "integral_collar_on_regen_jacket_from_shared_bolted_interface",
        "joint_plane_x_m": x0,
        "axial_span_m": [x0, x0 + length],
        "jacket_outer_radius_max_over_span_m": r_body_max,
        "pre_build_margins_m": pre_gates,
        "seal_land": seal,
        "bolt_hole_angles_deg": [360.0 * i / count for i in range(count)],
        "dimensions": regen_flange_dimension_basis(spec, bond_overlap),
    }
    return cq.Shape.cast(solids[0].wrapped), record


def regen_flange_dimension_basis(spec: dict, bond_overlap: float) -> list[dict]:
    """Basis-class record for every flange dimension (owner rule 2026-11-13)."""
    return [
        {
            "key": "flange_outer_diameter",
            "value": spec["flange_outer_diameter"],
            "unit": "m",
            "basis": "rule",
            "source": (
                "resolve_bolted_interface_geometry: max(bore+4*edge, "
                "BCD+hole+2*edge), matched to the injector face OD; edge = "
                "1.5*hole is a machine-design heuristic (interfaces.py)"
            ),
        },
        {
            "key": "flange_length",
            "value": spec["flange_length"],
            "unit": "m",
            "basis": "judgment",
            "source": (
                "resolver max(2*hole, 3*t_hot, 6*min_tool, 6 mm); the 6 mm "
                "floor and multipliers are layout heuristics, not a flange "
                "bending/rotation solution"
            ),
        },
        {
            "key": "bolt_count",
            "value": spec["bolt_count"],
            "unit": "count",
            "basis": "rule",
            "source": (
                "resolver: even count >= default 8, raised by the clamp "
                "screen 1.5*Pc*pi*r^2 over 0.75*pi*(0.9*hole)^2*allowable"
            ),
        },
        {
            "key": "bolt_circle_diameter",
            "value": spec["bolt_circle_diameter"],
            "unit": "m",
            "basis": "judgment",
            "source": (
                "resolver: max(body OD + hole + 2*edge, N*3*hole/pi, injector "
                "layout minimum) with default body OD + 6*hole (heuristic)"
            ),
        },
        {
            "key": "bolt_hole_diameter",
            "value": spec["bolt_hole_diameter"],
            "unit": "m",
            "basis": "judgment",
            "source": (
                "resolver: max(6 mm, 0.06*bore, 2.5*min_tool, injector layout "
                "minimum); not keyed to an ISO clearance-hole size"
            ),
        },
        {
            "key": "flange_bore",
            "value": spec["chamber_outer_diameter"],
            "unit": "m",
            "basis": "derived",
            "source": (
                "cooled-body OD (liner + channel + jacket wall-normal offset) "
                "over the flange span; the collar bore follows the jacket"
            ),
        },
        {
            "key": "collar_bond_overlap",
            "value": float(bond_overlap),
            "unit": "m",
            "basis": "judgment",
            "source": (
                "same 50 um CAD-kernel bond overlap the ribs use "
                "(build_channel_wall_compound); a modelling device for a "
                "robust fuse, invisible in the fused body"
            ),
        },
    ]


def axial_hole_axes(
    shape, *, axis: str, hole_diameter: float, tol_mm: float = 1.0e-3
) -> list[dict]:
    """Measure cylindrical-hole axes of one diameter parallel to an axis.

    Reads the analytic cylinder of every face of ``shape`` (CadQuery units,
    mm) and keeps those whose radius matches ``hole_diameter / 2`` [m] and
    whose axis is parallel to ``axis`` ('x' or 'z').  Faces of one hole are
    merged.  Returns transverse axis coordinates (u, v) in mm, the polar
    radius/angle, and the axial extent covered by the hole's faces.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    if axis not in ("x", "z"):
        raise ValueError("axis must be 'x' or 'z'")
    target = 0.5 * float(hole_diameter) * _MM
    holes: list[dict] = []
    for face in shape.Faces():
        adaptor = BRepAdaptor_Surface(face.wrapped)
        if adaptor.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = adaptor.Cylinder()
        if abs(cylinder.Radius() - target) > tol_mm:
            continue
        direction = cylinder.Axis().Direction()
        location = cylinder.Axis().Location()
        if axis == "x":
            parallel = abs(direction.X())
            u, v = location.Y(), location.Z()
            bb = face.BoundingBox()
            lo, hi = bb.xmin, bb.xmax
        else:
            parallel = abs(direction.Z())
            u, v = location.X(), location.Y()
            bb = face.BoundingBox()
            lo, hi = bb.zmin, bb.zmax
        if abs(parallel - 1.0) > 1.0e-9:
            continue
        for hole in holes:
            if math.hypot(hole["u_mm"] - u, hole["v_mm"] - v) <= tol_mm:
                hole["axial_min_mm"] = min(hole["axial_min_mm"], lo)
                hole["axial_max_mm"] = max(hole["axial_max_mm"], hi)
                break
        else:
            holes.append({
                "u_mm": float(u), "v_mm": float(v),
                "radius_mm": float(cylinder.Radius()),
                "polar_radius_mm": float(math.hypot(u, v)),
                "angle_deg": float(math.degrees(math.atan2(v, u)) % 360.0),
                "axial_min_mm": float(lo), "axial_max_mm": float(hi),
            })
    return holes


def match_hole_axes(measured: list[dict], expected_uv_mm, tol_mm: float) -> dict:
    """Nearest-neighbour match of measured hole axes to expected positions."""
    deviations = []
    unmatched = 0
    for eu, ev in expected_uv_mm:
        if not measured:
            unmatched += 1
            continue
        d = min(math.hypot(h["u_mm"] - eu, h["v_mm"] - ev) for h in measured)
        deviations.append(d)
        if d > tol_mm:
            unmatched += 1
    max_dev = max(deviations) if deviations else None
    return {
        "expected_count": len(expected_uv_mm),
        "measured_count": len(measured),
        "unmatched_count": unmatched,
        "max_axis_deviation_mm": max_dev,
        "tolerance_mm": float(tol_mm),
        "passed": bool(
            unmatched == 0 and len(measured) == len(expected_uv_mm)
        ),
    }


def measure_regen_flange(
    solid,
    spec: dict,
    *,
    x0: float,
    r_bore: float,
    r_body_max: float,
    tol_mm: float = 1.0e-3,
    probe_mm: float = 0.05,
) -> dict:
    """Gate the fused regen flange on the built solid (measure, don't trust).

    * hole pattern: N cylindrical faces of the resolved hole radius whose
      axes coincide with the resolved bolt circle positions within
      ``tol_mm`` and which run through the full flange length;
    * flange OD: a cylindrical face of radius OD/2 on the engine axis;
    * point classification (``probe_mm`` off each surface): holes are void at
      mid-flange; the collar is fused to the jacket (material continuous from
      inside the jacket to the flange rim); the joint face is a continuous
      solid land from bore to rim with nothing upstream of the joint plane;
      and directly behind each hole's inner edge, out to the edge-distance
      land, there is no body material (bolt and nut clear the jacket).
    """
    cq = _cq()
    count = int(spec["bolt_count"])
    length_mm = spec["flange_length"] * _MM
    x0_mm = float(x0) * _MM
    bolt_r_mm = 0.5 * spec["bolt_circle_diameter"] * _MM
    hole_r_mm = 0.5 * spec["bolt_hole_diameter"] * _MM
    r_fl_mm = 0.5 * spec["flange_outer_diameter"] * _MM
    edge_mm = spec["edge_distance_requirement"] * _MM
    body_mm = float(r_body_max) * _MM
    bore_mm = float(r_bore) * _MM
    angles = [2.0 * math.pi * i / count for i in range(count)]

    holes = axial_hole_axes(
        solid, axis="x", hole_diameter=spec["bolt_hole_diameter"],
        tol_mm=tol_mm,
    )
    on_circle = [
        h for h in holes if abs(h["polar_radius_mm"] - bolt_r_mm) <= 0.5 * hole_r_mm
    ]
    pattern = match_hole_axes(
        on_circle,
        [(bolt_r_mm * math.cos(a), bolt_r_mm * math.sin(a)) for a in angles],
        tol_mm,
    )
    through = all(
        h["axial_min_mm"] <= x0_mm + tol_mm
        and h["axial_max_mm"] >= x0_mm + length_mm - tol_mm
        for h in on_circle
    )
    pattern["through_full_flange_length"] = bool(through and on_circle)
    pattern["passed"] = bool(pattern["passed"] and pattern["through_full_flange_length"])

    od_faces = axial_hole_axes(
        solid, axis="x", hole_diameter=spec["flange_outer_diameter"],
        tol_mm=tol_mm,
    )
    od_on_axis = [h for h in od_faces if h["polar_radius_mm"] <= tol_mm]
    od_gate = {
        "expected_radius_mm": r_fl_mm,
        "measured_radius_mm": od_on_axis[0]["radius_mm"] if od_on_axis else None,
        "axial_span_mm": (
            [od_on_axis[0]["axial_min_mm"], od_on_axis[0]["axial_max_mm"]]
            if od_on_axis else None
        ),
    }
    od_gate["passed"] = bool(
        od_on_axis
        and abs(od_on_axis[0]["axial_min_mm"] - x0_mm) <= tol_mm
        and abs(od_on_axis[0]["axial_max_mm"] - (x0_mm + length_mm)) <= tol_mm
    )

    def inside(x_mm, radius_mm, theta):
        return bool(solid.isInside(
            cq.Vector(
                x_mm, radius_mm * math.cos(theta), radius_mm * math.sin(theta)
            ),
            1.0e-6,
        ))

    mid = x0_mm + 0.5 * length_mm
    between = math.pi / count
    hole_void = [not inside(mid, bolt_r_mm, a) for a in angles]
    land_lo = body_mm - 0.5 * probe_mm
    fused_line = np.linspace(land_lo, r_fl_mm - probe_mm, 12)
    fused = [inside(mid, rr, between) for rr in fused_line]
    face_line = np.linspace(bore_mm + probe_mm, r_fl_mm - probe_mm, 16)
    face_solid = [inside(x0_mm + probe_mm, rr, between) for rr in face_line]
    upstream_clear = [
        not inside(x0_mm - probe_mm, rr, between) for rr in face_line
    ]
    behind = x0_mm + length_mm + probe_mm
    hole_edge_mm = bolt_r_mm - hole_r_mm
    nut_path = [
        not inside(behind, rr, a)
        for a in angles
        for rr in (hole_edge_mm - probe_mm, hole_edge_mm - edge_mm + probe_mm)
    ]
    points = {
        "hole_void_at_mid_flange": all(hole_void),
        "collar_fused_to_jacket": all(fused),
        "joint_face_continuous_land": all(face_solid),
        "nothing_upstream_of_joint_plane": all(upstream_clear),
        "bolt_path_clear_of_body_by_edge_land": all(nut_path),
    }
    measured_land_mm = hole_edge_mm - body_mm
    return {
        "hole_pattern": pattern,
        "flange_outer_diameter": od_gate,
        "point_classification": points,
        "hole_land_to_cooled_body_mm": measured_land_mm,
        "edge_distance_requirement_mm": edge_mm,
        "probe_offset_mm": float(probe_mm),
        "passed": bool(
            pattern["passed"] and od_gate["passed"] and all(points.values())
            and measured_land_mm >= edge_mm - tol_mm
        ),
    }


# --------------------------------------------------------------------------- #
# Full-N channel wall — lands as patterned positive solids and channels as     #
# gaps. This removes the N separate channel-cut operations; one final material #
# fuse is still required to produce a single neutral B-rep solid.              #
# --------------------------------------------------------------------------- #
def build_channel_wall_compound(
    profile: Any,
    *,
    max_sections: int = 24,
    end_seal_fraction: float = 0.015,
    bond_overlap: float = 50e-6,
    flange: Any | None = None,
    seal_center_radius: float | None = None,
    seal_groove_width: float | None = None,
    manifolds: dict | None = None,
    rib_segment_twist_deg: float | None = None,
):
    """Build patterned positive material for a full-N regenerative wall.

    The channels are the gaps between one patterned rib/land per pitch.  This
    avoids an expensive Boolean cut for every channel.  The returned compound
    is an intermediate topology containing liner, jacket, ribs, and two end
    seals; :func:`export_channel_wall_step` performs one kernel-level
    multi-shape fuse so the exported STEP is a single material solid.

    ``flange`` (a resolved bolted interface, object or ``to_dict``) adds the
    integral injector-end flange collar from :func:`_regen_flange_collar` to
    the same fuse (IBR-48 defect 5).

    ``manifolds`` (``manifold_length_fraction``, ``ports_per_manifold``,
    ``port_area_ratio``, ``port_diameter``) opens the two plenums and the
    radial ports in the small parts BEFORE the fuse: the ribs are removed
    over each plenum span from the one base land (then patterned) and the
    ports are cut through the jacket, so no second Boolean on the full N-rib
    body is needed (IBR-48 item D).  Unlike the old post-fuse cut, the liner
    and jacket keep their full thickness in the plenum spans (no 50 µm
    clearance groove).
    """
    cq = _cq()
    data = _clean_profile(profile, max_sections=max_sections)
    station_data = dict(data)       # un-resampled stations (manifold layout)
    x = data["x"]; r = data["r"]; t_hot = data["t_hot"]
    w = data["w"]; h = data["h"]; t_jacket = data["t_jacket"]
    N = int(profile.channel_count)
    if N < 2:
        raise ValueError("channel wall needs at least two channels")
    helix = float(profile.helix_turns)

    xf, rf = normal_offset_contour(x, r, t_hot)
    xc, rc = normal_offset_contour(x, r, t_hot + h)
    xo, ro = normal_offset_contour(x, r, t_hot + h + t_jacket)
    xm, rm = normal_offset_contour(x, r, t_hot + 0.5 * h)
    r_floor = _radius_at_x(x, xf, rf)
    r_ceil = _radius_at_x(x, xc, rc)
    r_outer = _radius_at_x(x, xo, ro)
    r_mid = _radius_at_x(x, xm, rm)

    # Liner, jacket, seals and flange stay on the profile stations.
    liner = _revolve_between(cq, x, r, x, r_floor)
    jacket = _revolve_between(cq, x, r_ceil, x, r_outer)
    if not (liner.isValid() and jacket.isValid()):
        raise RuntimeError("liner/jacket revolve is not a valid solid")
    envelope_volume = float(
        _revolve_between(cq, x, r, x, r_outer).Volume()
    )

    # Rib loft sections.  The helix must be resolved finely enough that the
    # rib twist per loft interval stays small (≤ 8°), so the swept land
    # volume is faithful, and (IBR-48) small enough that the chord-sag
    # over-reach of the rib top (_rib_chord_sag_overreach) stays one bond
    # overlap inside the jacket outer surface (derived allowance).  The twist
    # is applied per unit x, so only the intervals that need it are
    # subdivided, and the rib section radii are interpolated ON the station
    # polylines, i.e. exactly on the liner/jacket cone faces.  (Before
    # IBR-48 the whole contour was resampled uniformly, which moved the
    # liner/jacket stations, coarsened the throat, and on the 16-station
    # test bell left the ribs ~2 mm short of the jacket in the long bell
    # intervals; subdividing the revolve stations instead made OCCT split
    # the jacket.)
    xl = x
    if helix != 0.0:
        cos_needed = float(np.max(
            (r_ceil + bond_overlap) / (r_outer - 2.0 * bond_overlap)
        ))
        if not cos_needed < 1.0:
            raise ValueError(
                "closeout jacket is too thin for the rib bond overlap"
            )
        twist_allow = min(math.radians(8.0), 2.0 * math.acos(cos_needed))
        sweep = 2.0 * math.pi * abs(helix)
        span = max(float(x[-1] - x[0]), 1e-12)
        sections = [float(x[0])]
        for i in range(len(x) - 1):
            twist_i = sweep * float(x[i + 1] - x[i]) / span
            k = max(1, int(math.ceil(twist_i / twist_allow - 1e-12)))
            sections.extend(
                np.linspace(float(x[i]), float(x[i + 1]), k + 1)[1:]
            )
        xl = np.asarray(sections)

    def _at_sections(values):
        return np.interp(xl, x, values) if xl is not x else values

    rl = _at_sections(r)
    t_hot_l = _at_sections(t_hot)
    w_l = _at_sections(w)
    h_l = _at_sections(h)
    r_floor_l = _at_sections(r_floor)
    r_ceil_l = _at_sections(r_ceil)
    r_outer_l = _at_sections(r_outer)
    r_mid_l = _at_sections(r_mid)

    stretch = helix_stretch_factors(
        xl,
        rl,
        helix_turns=helix,
        t_wall=t_hot_l,
        channel_height=h_l,
    )
    half_arc = (
        w_l * stretch
        / (2.0 * np.maximum(r_mid_l, 1e-9))
    )
    if np.any(half_arc >= math.pi / N):
        raise ValueError(
            "channel width leaves zero or negative rib width at one or more "
            "stations"
        )
    frac = (xl - xl[0]) / max(float(xl[-1] - xl[0]), 1e-12)
    off = 2.0 * math.pi * helix * frac
    r_land_bottom = np.maximum(r_floor_l - bond_overlap, rl + 0.1 * t_hot_l)
    rib_bond = _rib_chord_sag_overreach(
        off, r=rl, r_ceil=r_ceil_l, r_outer=r_outer_l,
        r_inner_land=r_land_bottom,
        bond_overlap=bond_overlap,
    )
    r_land_top = rib_bond.pop("_r_land_top")
    rib_bond["loft_sections"] = int(len(xl))
    rib_bond["profile_stations"] = int(len(x))

    def _land_wire(i):
        # One rib spans from the right edge of channel 0 to the left edge of
        # channel 1: [off+half, off+2π/N−half], r_floor→r_ceil.
        a0 = off[i] + half_arc[i]
        a1 = off[i] + 2.0 * math.pi / N - half_arc[i]
        return _annular_sector_wire(
            cq,
            xl[i],
            float(r_land_bottom[i]),
            float(r_land_top[i]),
            a0,
            a1,
        )

    base_land = cq.Solid.makeLoft([_land_wire(i) for i in range(len(xl))], ruled=True)
    rib_segments = [(0, len(xl) - 1)]
    if rib_segment_twist_deg is not None and helix != 0.0:
        # IBR-48 D: a rib wrapping a full helix turn has a bounding box as
        # large as the whole annulus, so the fuse classifies every rib's
        # faces against every other rib (an N^2 term).  Split each rib at
        # loft sections into consecutive segments of bounded twist; the
        # segments share their section faces exactly (same wire).
        limit = math.radians(float(rib_segment_twist_deg))
        bounds = [0]
        for i in range(1, len(xl)):
            if abs(off[i] - off[bounds[-1]]) >= limit - 1e-12:
                bounds.append(i)
        if bounds[-1] != len(xl) - 1:
            bounds.append(len(xl) - 1)
        rib_segments = list(zip(bounds[:-1], bounds[1:]))
        base_land = [
            cq.Solid.makeLoft(
                [_land_wire(i) for i in range(a, b + 1)], ruled=True
            )
            for a, b in rib_segments
        ]
    base_pieces = base_land if isinstance(base_land, list) else [base_land]
    if not all(piece.isValid() for piece in base_pieces):
        raise RuntimeError("base land loft is not a valid solid")
    base_land = None

    length = float(x[-1] - x[0])
    seal_length = max(
        float(end_seal_fraction) * length,
        2.0 * float(np.max(t_jacket)),
    )
    if 2.0 * seal_length >= length:
        raise ValueError("end seals consume the available channel length")

    spec = regen_flange_spec(flange) if flange is not None else None
    manifold_tools = None
    land_pieces = list(base_pieces)
    if manifolds is not None:
        layout = _manifold_layout(
            station_data,
            channel_count=N,
            seal=seal_length,
            flange_end=(
                float(x[0]) + spec["flange_length"] if spec is not None
                else None
            ),
            **manifolds,
        )
        manifold_tools = _manifold_tools(
            cq, station_data, layout, bond_overlap=bond_overlap
        )
        ports = manifold_tools["inlet_ports"] + manifold_tools["outlet_ports"]
        # The plenum void is the channel band over the plenum span with the
        # ribs removed: cut the band from the ONE base rib before the
        # circular pattern (equal to cutting all N ribs), and cut only the
        # radial ports through the jacket.  The liner and jacket are NOT
        # bitten by the 50 µm plenum clearance any more (a kernel artefact
        # of the old post-fuse cut whose groove walls were coplanar with the
        # cut rib ends and made the fuse drop material).
        land_pieces = [
            cut_piece
            for piece in base_pieces
            for cut_piece in _cut_small(
                cq, piece, manifold_tools["land_bands"], "base land",
                allow_empty=True,
            )
        ]
        if not land_pieces:
            raise RuntimeError("manifold pre-cut removed the whole rib")
        # A rib piece lying wholly inside an end-seal span is redundant (the
        # seal + liner + jacket already fill that span radially) and would
        # leave coplanar faces on the seal end plane: drop it.
        seal_in_end = (float(x[0]) + seal_length) * _MM + 1e-6
        seal_out_start = (float(x[-1]) - seal_length) * _MM - 1e-6
        land_pieces = [
            piece for piece in land_pieces
            if not (
                piece.BoundingBox().xmax <= seal_in_end
                or piece.BoundingBox().xmin >= seal_out_start
            )
        ]
        liner_pieces = [liner]
        jacket_pieces = _cut_small(cq, jacket, ports, "jacket")
        manifold_tools["layout"] = layout
    lands = [
        cq.Shape.cast(shape)
        for piece in land_pieces
        for shape in _pattern_wrapped_shapes(piece, N)
    ]
    inlet_seal = _annular_plenum(
        cq, x, r, t_hot, h,
        float(x[0]), float(x[0] + seal_length), -bond_overlap,
    )
    outlet_seal = _annular_plenum(
        cq, x, r, t_hot, h,
        float(x[-1] - seal_length), float(x[-1]), -bond_overlap,
    )
    if manifold_tools is None:
        liner_pieces, jacket_pieces = [liner], [jacket]
    # Exact-span plenums start at/after the inlet seal and end at/before the
    # outlet seal, so the seals are never cut.
    seal_pieces = [inlet_seal, outlet_seal]
    parts = liner_pieces + jacket_pieces + seal_pieces + lands
    expected_material = _independent_union_volume(
        cq, liner_pieces, jacket_pieces, land_pieces, N, seal_pieces
    )
    fuse_groups = {
        "core": liner_pieces + jacket_pieces + lands,
        "core_expected_mm3": expected_material["core_mm3"],
        # Rib-major view of the same solids for the incremental fuse:
        # lands[j * N + k] is land piece j of rib k.
        "core_base": liner_pieces + jacket_pieces,
        "rib_groups": [
            [lands[j * N + k] for j in range(len(land_pieces))]
            for k in range(N)
        ],
        "liner_jacket_mm3": expected_material["liner_and_jacket_mm3"],
        "rib_pitch_extra_mm3": expected_material[
            "rib_pitch_outside_liner_jacket_mm3"
        ],
        "extras": [
            (f"seal_{i}", piece, extra)
            for i, (piece, extra) in enumerate(
                zip(seal_pieces, expected_material["seal_extra_each_mm3"])
            )
        ],
    }
    flange_record = None
    if spec is not None:
        if spec["flange_length"] + seal_length >= length:
            raise ValueError("regen flange overruns the outlet end seal")
        collar, flange_record = _regen_flange_collar(
            cq,
            x=x,
            r=r,
            r_outer_at_x=r_outer,
            spec=spec,
            bond_overlap=bond_overlap,
            seal_center_radius=seal_center_radius,
            seal_groove_width=seal_groove_width,
        )
        span = flange_record["axial_span_m"]
        xs = np.unique(np.concatenate([
            np.linspace(span[0], span[1], 9),
            x[(x > span[0]) & (x < span[1])],
        ]))
        r_body = _jacket_polyline_radius(xs, x, r_outer)
        bond_ring = _revolve_between(cq, xs, r_body - bond_overlap, xs, r_body)
        # Coolant void = envelope - material, so the flange material above
        # the jacket (holes excluded, bond ring counted once) joins the
        # envelope; otherwise the void fraction would absorb the flange.
        increment = float(collar.Volume()) - float(bond_ring.Volume())
        envelope_volume += increment
        flange_record["spec"] = spec
        flange_record["envelope_increment_mm3"] = increment
        # collar ∩ body = the bond ring (holes and rim lie outside the body).
        expected_material["flange_collar_extra_mm3"] = increment
        expected_material["total_mm3"] += increment
        fuse_groups["extras"].append(("flange_collar", collar, increment))
        parts.append(collar)
    compound = cq.Compound.makeCompound(parts)

    solids = compound.Solids()
    info = {
        "channel_count": N,
        "intermediate_solid_count": len(solids),
        "all_solids_valid": bool(all(s.isValid() for s in solids)),
        "helix_turns": helix,
        "envelope_volume_mm3": envelope_volume,
        "end_seal_length_m": seal_length,
        "bond_overlap_m": float(bond_overlap),
        "flange": flange_record,
        "rib_jacket_bond": rib_bond,
        "expected_material_volume": expected_material,
        "land_pieces_per_pitch": len(land_pieces),
        "model": "patterned_positive_ribs_channels_as_gaps_intermediate",
    }
    if manifold_tools is not None:
        # Private hand-off of the kernel solids for the connectivity audit;
        # export_channel_wall_step pops it before returning its report.
        info["_manifold_tools"] = manifold_tools
    info["_fuse_groups"] = fuse_groups      # popped by the exporter
    return compound, info


def _rib_chord_sag_overreach(
    off, *, r, r_ceil, r_outer, r_inner_land, bond_overlap: float,
) -> dict:
    """Rib top radius that keeps the jacket bond between loft sections.

    The rib is a RULED loft of annular sectors twisted by ``dθ`` per loft
    interval.  A straight ruling between two arc points ``dθ`` apart sits at
    ``ρ·cos(dθ/2)`` at mid-interval, so a rib top placed at
    ``r_ceil + bond_overlap`` only on the sections drops BELOW the jacket
    inner surface between them (IBR-48 D: 168 µm at 8°/section and
    r ≈ 49 mm versus the 50 µm bond, leaving lens gaps under the closeout
    over most of each interval).  The sectioned top is raised to
    ``(r_ceil + bond)/cos(dθ_max/2)`` (basis: derived, exact chord
    geometry) so the overlap holds everywhere; the over-reach is inside the
    jacket, so the coolant void is unchanged.  Fails closed if the raised top
    would reach the jacket outer surface or the lowered rib bottom would
    reach the hot-gas surface.
    """
    off = np.asarray(off, dtype=float)
    twist = np.zeros_like(off)
    if off.size > 1:
        d = np.abs(np.diff(off))
        twist[:-1] = d
        twist[1:] = np.maximum(twist[1:], d)
    cos_half = np.cos(0.5 * twist)
    r_top = (np.asarray(r_ceil) + bond_overlap) / cos_half
    if np.any(r_top >= np.asarray(r_outer) - bond_overlap):
        raise ValueError(
            "helical rib chord-sag over-reach would reach the jacket outer "
            "surface; use more loft sections (larger max_sections)"
        )
    bottom_mid = np.asarray(r_inner_land) * cos_half
    if np.any(bottom_mid <= np.asarray(r)):
        raise ValueError(
            "helical rib chord sag would reach the hot-gas surface; use more "
            "loft sections (larger max_sections)"
        )
    sag = np.asarray(r_ceil) * (1.0 - cos_half)
    return {
        "_r_land_top": r_top,
        "max_twist_per_loft_interval_deg": float(np.degrees(twist.max())),
        "max_chord_sag_at_jacket_m": float(sag.max()),
        "bond_overlap_m": float(bond_overlap),
        "minimum_mid_interval_overlap_m": float(
            np.min(r_top * cos_half - np.asarray(r_ceil))
        ),
        "basis": "derived: ruled-loft chord radius rho*cos(dtheta/2)",
    }


def _verified_fuse(
    cq, groups: dict, *, fuzzy_tolerance_mm: float, run_parallel: bool = False,
    rib_group_size: int | None = None,
):
    """Staged multi-shape fuse, each stage gated on its expected volume.

    The core stage(s) fuse liner + jacket + the N ribs (GlueOff, all at
    once or ``rib_group_size`` ribs per stage); later stages add each end
    seal and the flange collar to that body.  Every stage result must be
    one valid solid whose volume equals the independent small-Boolean
    expectation within the exporter's 2e-4 sliver budget.  IBR-48 D: one
    fuse of everything returned a valid single solid that had dropped the
    liner (both seals present), and GlueShift returned the bare jacket;
    checking each stage turns those silent losses into a hard failure.

    Memory (measured on the 13 kN profile, physical footprint, IBR-48 D):
    GlueShift returned the wrong solid (81,604 vs 413,639 mm^3 at N = 4)
    and, from N = 12 on, grew past 6 GB within ~4 s, in the old and the new
    code alike, so it is no longer tried.  The parallel BOP costs 2-3x the
    serial footprint (N = 8: 4.2 GB vs 1.47 GB; N = 12: > 7.4 GB vs
    2.63 GB), so the stages run serially unless ``run_parallel``.

    The one-shot serial core fuse still holds every rib's intersection data
    at once (~135 MB per helical rib in-process; full export 2.25 GB at
    N = 12, 5.44 GB at N = 24, killed at 6 GB at N = 48), so a 194-channel
    body cannot fit.  ``rib_group_size`` fuses the ribs incrementally
    (liner + jacket + first group, then body + next group); the transient
    is bounded by one group and the retained body is small (N = 12, one
    rib per stage: 0.36 GB peak vs 2.63 GB one-shot).  Every incremental
    stage carries its own volume gate.
    """
    budget_fraction = 2.0e-4
    stages = []

    def accept(shape, expected):
        return (
            shape is not None and shape.isValid()
            and len(shape.Solids()) == 1
            and abs(float(shape.Volume()) - expected)
            <= budget_fraction * abs(expected)
        )

    def fuse(shapes, expected, label):
        record = {"stage": label, "expected_mm3": float(expected), "attempts": []}
        glue = "off"
        try:
            result, kernel = _kernel_boolean(
                cq, shapes, operation="fuse",
                fuzzy_tolerance_mm=fuzzy_tolerance_mm, glue=glue,
                run_parallel=run_parallel,
            )
        except RuntimeError:
            record["attempts"].append({"glue": glue, "done": False})
        else:
            ok = accept(result, expected)
            record["attempts"].append({
                "glue": glue, "done": True,
                "solid_count": len(result.Solids()),
                "volume_mm3": float(result.Volume()), "accepted": ok,
            })
            if ok:
                record["kernel"] = kernel
                stages.append(record)
                return result
        stages.append(record)
        raise RuntimeError(
            f"regen fuse stage {label!r} failed its volume/validity gate: "
            f"{record}"
        )

    expected = float(groups["core_expected_mm3"])
    if rib_group_size is None:
        body = fuse(groups["core"], expected, "liner_jacket_ribs")
    else:
        # Incremental core: liner + jacket + the first ribs, then the body
        # with the next ``rib_group_size`` ribs per stage; each stage gated
        # on liner_jacket + k * one-pitch rib extra.
        step = max(1, int(rib_group_size))
        ribs = groups["rib_groups"]
        base = float(groups["liner_jacket_mm3"])
        per_rib = float(groups["rib_pitch_extra_mm3"])
        body = None
        k = 0
        while k < len(ribs):
            k1 = min(len(ribs), k + step)
            batch = [piece for rib in ribs[k:k1] for piece in rib]
            shapes = (
                list(groups["core_base"]) + batch if body is None
                else [body] + batch
            )
            body = fuse(shapes, base + k1 * per_rib, f"ribs_{k}_{k1 - 1}")
            k = k1
    for label, shape, extra in groups["extras"]:
        expected += float(extra)
        body = fuse([body, shape], expected, label)
    kernel = dict(stages[0]["kernel"])
    kernel.update({
        "strategy": (
            "staged_verified_fuse" if rib_group_size is None
            else "incremental_rib_group_verified_fuse"
        ),
        "rib_group_size": rib_group_size,
        "stages": stages,
        "volume_budget_fraction": budget_fraction,
    })
    return body, kernel


def _independent_union_volume(
    cq, liner_parts, jacket_parts, rib_pieces, count: int, seal_parts,
) -> dict:
    """Material volume of the union, from small Booleans only (IBR-48 D).

    The fused full-N body can come back as ONE valid solid that is still
    wrong (the pre-IBR-48 test bell lost its whole liner: 505,000 mm^3 of
    3.12e6), so the export compares the built volume with this independent
    inclusion-exclusion value.  Liner and jacket are disjoint; the N ribs
    are congruent, pairwise disjoint rotated copies, so one pitch's rib
    pieces outside the liner/jacket count N times; each axisymmetric seal
    meets every rib in a congruent piece.
    """
    body = cq.Compound.makeCompound(list(liner_parts) + list(jacket_parts))
    liner_jacket = sum(float(s.Volume()) for s in body.Solids())
    rib_extra = sum(float(piece.cut(body).Volume()) for piece in rib_pieces)
    seal_extras = []
    for seal in seal_parts:
        outside = seal.cut(body)
        shared = sum(
            float(outside.intersect(piece).Volume()) for piece in rib_pieces
        )
        seal_extras.append(float(outside.Volume()) - int(count) * shared)
    seal_extra = float(sum(seal_extras))
    core = liner_jacket + int(count) * rib_extra
    total = core + seal_extra
    return {
        "liner_and_jacket_mm3": liner_jacket,
        "rib_pitch_outside_liner_jacket_mm3": rib_extra,
        "rib_count": int(count),
        "core_mm3": core,
        "seal_extra_each_mm3": seal_extras,
        "seal_extra_mm3": seal_extra,
        "flange_collar_extra_mm3": 0.0,
        "total_mm3": total,
        "method": "inclusion_exclusion_on_one_rib_pitch_small_booleans",
    }


def _cut_small(cq, shape, tools, label: str, *, allow_empty: bool = False) -> list:
    """Boolean cut on one small part; returns its valid solid pieces."""
    result, _ = _kernel_boolean(
        cq, [shape], list(tools), operation="cut",
        fuzzy_tolerance_mm=1.0e-3, glue="off",
    )
    pieces = [s for s in result.Solids() if abs(float(s.Volume())) > 0.0]
    if allow_empty and not pieces:
        return []
    if not pieces or not all(s.isValid() for s in pieces):
        raise RuntimeError(f"manifold pre-cut left an invalid {label}")
    return pieces




def _manifold_layout(
    data: dict,
    *,
    channel_count: int,
    seal: float,
    flange_end: float | None,
    manifold_length_fraction: float = 0.06,
    ports_per_manifold: int = 4,
    port_area_ratio: float = 1.0,
    port_diameter: float | None = None,
) -> dict:
    """Axial plenum/port layout (pure geometry; same rules as before D)."""
    if not (0.0 < manifold_length_fraction < 0.25):
        raise ValueError("manifold_length_fraction must be in (0, 0.25)")
    if int(ports_per_manifold) < 1:
        raise ValueError("ports_per_manifold must be at least one")
    if port_area_ratio <= 0.0:
        raise ValueError("port_area_ratio must be positive")
    x = data["x"]; r = data["r"]; t_hot = data["t_hot"]
    w = data["w"]; h = data["h"]; t_jacket = data["t_jacket"]
    length = float(x[-1] - x[0])
    plenum_length = max(
        manifold_length_fraction * length,
        2.5 * float(np.max(h)),
    )
    # Radial ports cannot pass through the bolted flange: start the
    # injector-end plenum behind it (port centre = plenum centre and port
    # diameter <= plenum length, so the port clears the flange).
    inlet_lo = float(
        x[0] + seal if flange_end is None else max(x[0] + seal, flange_end)
    )
    inlet_hi = float(min(inlet_lo + plenum_length, x[-1] - 0.4 * length))
    outlet_hi = float(x[-1] - seal)
    outlet_lo = float(max(outlet_hi - plenum_length, x[0] + 0.4 * length))
    if outlet_lo <= inlet_hi:
        raise ValueError("no axial room remains between the two plenums")
    x_outer, r_outer = normal_offset_contour(x, r, t_hot + h + t_jacket)

    def port_geometry(x_port):
        local_w = float(np.interp(x_port, x, w))
        local_h = float(np.interp(x_port, x, h))
        total_channel_area = int(channel_count) * local_w * local_h
        diameter = (
            float(port_diameter)
            if port_diameter is not None
            else math.sqrt(
                4.0 * port_area_ratio * total_channel_area
                / (math.pi * int(ports_per_manifold))
            )
        )
        if diameter <= 0.0:
            raise ValueError("port diameter must be positive")
        if diameter > plenum_length:
            raise ValueError(
                f"area-sized port diameter {diameter*1e3:.2f} mm exceeds "
                f"the {plenum_length*1e3:.2f} mm plenum length; increase "
                "ports_per_manifold or manifold_length_fraction"
            )
        return {
            "x": float(x_port),
            "diameter": diameter,
            "channel_area": total_channel_area,
            "outer_radius": float(np.interp(x_port, x_outer, r_outer)),
            "floor_radius": float(np.interp(x_port, x, r + t_hot)),
            "local_h": local_h,
        }

    inlet = port_geometry(0.5 * (inlet_lo + inlet_hi))
    outlet = port_geometry(0.5 * (outlet_lo + outlet_hi))
    if flange_end is not None and (
        inlet["x"] - 0.5 * inlet["diameter"] < flange_end - 1.0e-12
    ):
        raise ValueError(
            "injector-end coolant port would pass through the bolted flange"
        )
    return {
        "plenum_length": float(plenum_length),
        "inlet_lo": inlet_lo, "inlet_hi": inlet_hi,
        "outlet_lo": outlet_lo, "outlet_hi": outlet_hi,
        "inlet": inlet, "outlet": outlet,
        "ports_per_manifold": int(ports_per_manifold),
        "port_area_ratio": float(port_area_ratio),
        "flange_end": flange_end,
    }


def _manifold_tools(cq, data: dict, layout: dict, *, bond_overlap: float) -> dict:
    """Plenum and radial-port solids (identical to the pre-D post-fuse cut)."""
    x = data["x"]; r = data["r"]; t_hot = data["t_hot"]; h = data["h"]
    inlet_plenum = _annular_plenum(
        cq, x, r, t_hot, h, layout["inlet_lo"], layout["inlet_hi"],
        -bond_overlap,
    )
    outlet_plenum = _annular_plenum(
        cq, x, r, t_hot, h, layout["outlet_lo"], layout["outlet_hi"],
        -bond_overlap,
    )
    # Rib cut tool: the plenum's axial span (same end normals) but radially
    # from below the hot-gas surface to above the jacket, so it contains the
    # whole rib cross-section including the helical chord sag/over-reach.
    # Rib material it removes outside the plenum's radial band lies inside
    # the liner or the jacket, which keep it in the union.
    tj = data["t_jacket"]
    band_lo = np.full_like(x, -bond_overlap)
    band_hi = t_hot + h + tj + bond_overlap
    land_bands = [
        _annular_band(cq, x, r, band_lo, band_hi, layout["inlet_lo"], layout["inlet_hi"]),
        _annular_band(cq, x, r, band_lo, band_hi, layout["outlet_lo"], layout["outlet_hi"]),
    ]
    count = int(layout["ports_per_manifold"])

    def build_ports(port, angular_offset):
        diameter = port["diameter"]
        solids = []
        for j in range(count):
            theta = angular_offset + 2.0 * math.pi * j / count
            outward = np.array([0.0, math.cos(theta), math.sin(theta)])
            start_radius_mm = (port["outer_radius"] + diameter) * _MM
            end_radius_mm = (
                port["floor_radius"] + 0.35 * port["local_h"]
            ) * _MM
            start = (
                np.array([port["x"] * _MM, 0.0, 0.0])
                + outward * start_radius_mm
            )
            solids.append(
                cq.Solid.makeCylinder(
                    0.5 * diameter * _MM,
                    start_radius_mm - end_radius_mm,
                    pnt=tuple(map(float, start)),
                    dir=tuple(map(float, -outward)),
                )
            )
        return solids

    return {
        "inlet_plenum": inlet_plenum,
        "outlet_plenum": outlet_plenum,
        "land_bands": land_bands,
        "inlet_ports": build_ports(layout["inlet"], 0.0),
        "outlet_ports": build_ports(layout["outlet"], math.pi / count),
    }


def export_channel_wall_step(
    profile: Any,
    path: str | Path,
    *,
    max_sections: int = 24,
    end_seal_fraction: float = 0.015,
    bond_overlap: float = 50e-6,
    fuzzy_tolerance_mm: float = 1e-3,
    include_manifolds: bool = False,
    release_mode: str = "reference",
    manifold_length_fraction: float = 0.06,
    ports_per_manifold: int = 4,
    port_area_ratio: float = 1.0,
    port_diameter: float | None = None,
    stl_path: str | Path | None = None,
    flange: Any | None = None,
    seal_center_radius: float | None = None,
    seal_groove_width: float | None = None,
    flange_tolerance_mm: float = 1.0e-3,
    run_parallel: bool = False,
    fuse_rib_group_size: int | None = 4,
) -> dict:
    """Export a full-N, single-solid regenerative wall STEP B-rep.

    One rib is patterned with shared OCC geometry and liner + jacket + ribs +
    end seals are joined by volume-gated multi-shape fuses (serial unless
    ``run_parallel``; ribs added ``fuse_rib_group_size`` at a time, None =
    one-shot; see :func:`_verified_fuse`).  Thus the channels
    remain geometric gaps and no per-channel subtraction is required.

    With ``flange`` (the shared bolted-interface resolution that also sizes
    the injector faceplate) an integral collar flange is fused at the
    injector end and gated on the re-imported STEP solid by
    :func:`measure_regen_flange` (hole axes within ``flange_tolerance_mm``,
    through holes, flange OD, fused collar, flat joint land, bolt path clear
    of the jacket).  The inlet plenum then starts behind the flange so the
    radial ports never pass through it.

    With ``include_manifolds=True``, two annular plenums and a configurable
    set of radial ports are removed in one additional multi-tool cut.
    Default port area equals the total channel flow area by continuity; this
    is a geometry/hydraulic-area screen, not a manifold-maldistribution CFD
    model.
    """
    release_mode = str(release_mode).strip().lower().replace("-", "_")
    if release_mode not in {"reference", "cold_flow"}:
        raise ValueError("release_mode must be 'reference' or 'cold_flow'")
    if release_mode == "cold_flow" and not include_manifolds:
        raise ValueError(
            "cold_flow regen export requires include_manifolds=True so every "
            "channel has connected inlet/outlet plenums and external ports"
        )
    cq = _cq()
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    compound, info = build_channel_wall_compound(
        profile,
        max_sections=max_sections,
        end_seal_fraction=end_seal_fraction,
        bond_overlap=bond_overlap,
        flange=flange,
        seal_center_radius=seal_center_radius,
        seal_groove_width=seal_groove_width,
        manifolds=(
            {
                "manifold_length_fraction": manifold_length_fraction,
                "ports_per_manifold": ports_per_manifold,
                "port_area_ratio": port_area_ratio,
                "port_diameter": port_diameter,
            }
            if include_manifolds else None
        ),
    )
    flange_record = info.get("flange")
    manifold_tools = info.pop("_manifold_tools", None)
    groups = info.pop("_fuse_groups")
    del compound
    body, fuse_kernel = _verified_fuse(
        cq, groups, fuzzy_tolerance_mm=fuzzy_tolerance_mm,
        run_parallel=run_parallel, rib_group_size=fuse_rib_group_size,
    )
    groups = None
    # With pre-cut manifolds the plenum slivers surface here, so keep the old
    # post-fuse manifold cut's 2e-4 budget in that case (1e-5 otherwise).
    body, fuse_healing = _dominant_solid(
        cq, body, max_sliver_fraction=2e-4 if include_manifolds else 1e-5
    )

    data = _clean_profile(profile, max_sections=max_sections)
    x = data["x"]; r = data["r"]; t_hot = data["t_hot"]
    h = data["h"]
    network_overlaps: dict[str, float] = {}
    cut_kernel = None
    manifold_metrics = None
    port_diameters: list[float] = []
    cut_healing = None

    if include_manifolds:
        # IBR-48 D: the plenums and ports were opened in the small parts
        # BEFORE the fuse (build_channel_wall_compound ``manifolds``), so no
        # second Boolean runs on the full N-rib body.  The connectivity audit
        # below uses the same plenum span and port solids.
        layout = manifold_tools["layout"]
        inlet_plenum = manifold_tools["inlet_plenum"]
        outlet_plenum = manifold_tools["outlet_plenum"]
        inlet_ports = manifold_tools["inlet_ports"]
        outlet_ports = manifold_tools["outlet_ports"]
        inlet_x = layout["inlet"]["x"]
        outlet_x = layout["outlet"]["x"]
        inlet_diameter = layout["inlet"]["diameter"]
        outlet_diameter = layout["outlet"]["diameter"]
        port_diameters = [inlet_diameter, outlet_diameter]
        # The audit channel must reach INTO both exact-span plenums, so the
        # plenum boundaries join the loft stations (otherwise a sparse bell
        # station grid can end the audit loft short of the outlet plenum).
        xa = np.unique(np.concatenate([x, [
            layout["inlet_lo"], layout["inlet_hi"],
            layout["outlet_lo"], layout["outlet_hi"],
        ]]))
        representative_channel = _channel_loft(
            cq,
            x=xa,
            r=np.interp(xa, x, r),
            t_hot=np.interp(xa, x, t_hot),
            width=np.interp(xa, x, data["w"]),
            height=np.interp(xa, x, h),
            helix_turns=float(profile.helix_turns),
            n_channels=int(profile.channel_count),
            x_lo=layout["inlet_lo"],
            x_hi=layout["outlet_hi"],
            clearance_m=0.5 * bond_overlap,
        )
        cut_kernel = {
            "operation": "cut",
            "strategy": (
                "pre_fuse: ribs removed over the plenum spans on one base rib "
                "(then patterned); ports cut through the jacket only"
            ),
            "tool_count": 2 + len(inlet_ports) + len(outlet_ports),
            "fuzzy_tolerance_mm": 0.0,
        }

        inlet_port_overlap = min(
            float(port.intersect(inlet_plenum).Volume())
            for port in inlet_ports
        )
        outlet_port_overlap = min(
            float(port.intersect(outlet_plenum).Volume())
            for port in outlet_ports
        )
        network_overlaps = {
            "channel_to_inlet_plenum_mm3": float(
                representative_channel.intersect(inlet_plenum).Volume()
            ),
            "channel_to_outlet_plenum_mm3": float(
                representative_channel.intersect(outlet_plenum).Volume()
            ),
            "minimum_inlet_port_to_plenum_mm3": inlet_port_overlap,
            "minimum_outlet_port_to_plenum_mm3": outlet_port_overlap,
        }
        if min(network_overlaps.values()) <= 1e-6:
            raise RuntimeError(
                f"port/plenum network is not connected: {network_overlaps}"
            )

        def plenum_area_ratio(x_port, channel_area):
            local_h = float(np.interp(x_port, x, h))
            local_mid = float(np.interp(x_port, x, r + t_hot + 0.5 * h))
            return 2.0 * math.pi * local_mid * local_h / max(
                channel_area, 1e-12
            )

        manifold_metrics = {
            "manifold_length_m": float(layout["plenum_length"]),
            "ports_per_manifold": int(ports_per_manifold),
            "port_area_ratio_to_total_channels": float(port_area_ratio),
            "inlet_port_diameter_m": float(inlet_diameter),
            "outlet_port_diameter_m": float(outlet_diameter),
            "inlet_plenum_area_ratio_to_channels": float(
                plenum_area_ratio(inlet_x, layout["inlet"]["channel_area"])
            ),
            "outlet_plenum_area_ratio_to_channels": float(
                plenum_area_ratio(outlet_x, layout["outlet"]["channel_area"])
            ),
            "hydraulic_status":
                "continuity_area_screen_only_no_maldistribution_solution",
        }
        manifold_tools = representative_channel = None

    body = body.clean()
    body, shape_fix = _shape_fix(
        cq, body, precision_mm=max(float(fuzzy_tolerance_mm), 1e-4)
    )
    body = body.clean()
    body, final_healing = _dominant_solid(cq, body)
    if not body.isValid():
        raise RuntimeError("final cleaned regenerative wall is not valid")

    inspection = None
    step_precision_mode = None
    reimported_solids: list = []
    for precision_mode in (0, 1, -1):
        body.exportStep(
            str(path),
            write_pcurves=True,
            precision_mode=precision_mode,
        )
        candidate, reimported_solids = _inspect_regen_step_solids(path)
        if candidate["valid"] and candidate["single_solid"]:
            inspection = candidate
            step_precision_mode = precision_mode
            break
    if stl_path is not None:
        stl_path = Path(stl_path).expanduser().resolve()
        cq.exporters.export(body, str(stl_path), exportType="STL")

    if inspection is None:
        inspection = inspect_regen_step(path)
        raise RuntimeError(
            "STEP round-trip validation failed for precision modes "
            f"0, 1, and -1: {inspection}"
        )
    if flange_record is not None:
        # Gate the flange on the re-imported STEP solid, not the build intent.
        flange_gates = measure_regen_flange(
            reimported_solids[0],
            flange_record["spec"],
            x0=float(x[0]),
            r_bore=float(r[0]),
            r_body_max=float(
                flange_record["jacket_outer_radius_max_over_span_m"]
            ),
            tol_mm=flange_tolerance_mm,
        )
        flange_record["gates"] = flange_gates
        if not flange_gates["passed"]:
            raise RuntimeError(
                f"regen flange failed its built-solid gates: {flange_gates}"
            )
    reimported_solids = []
    material_volume = float(body.Volume())
    envelope_volume = float(info["envelope_volume_mm3"])
    # IBR-48 D: a valid single solid can still be the WRONG solid (the old
    # test bell lost its liner), so gate the built material volume against
    # the independent small-Boolean union.  Budget: the 2e-4 sliver
    # fraction this exporter already accepts for the manifold cut
    # (judgment, kept, not loosened).
    expected = info["expected_material_volume"]
    volume_budget = 2.0e-4 * float(expected["total_mm3"])
    volume_error = material_volume - float(expected["total_mm3"])
    expected_void = envelope_volume - float(expected["total_mm3"])
    union_volume_gate = {
        "name": "fused_volume_equals_independent_union",
        "built_material_volume_mm3": material_volume,
        "independent_union_volume_mm3": float(expected["total_mm3"]),
        "error_mm3": volume_error,
        "budget_mm3": volume_budget,
        "budget_basis": "judgment: equals the existing 2e-4 manifold-cut sliver budget",
        "built_coolant_void_mm3": envelope_volume - material_volume,
        "independent_coolant_void_mm3": expected_void,
        "void_relative_error": (
            (envelope_volume - material_volume - expected_void)
            / max(abs(expected_void), 1e-9)
        ),
        "passed": bool(abs(volume_error) <= volume_budget),
    }
    if not union_volume_gate["passed"]:
        raise RuntimeError(
            "fused regenerative wall volume disagrees with the independent "
            f"union volume: {union_volume_gate}"
        )
    profile_geometry_id = regen_geometry_id(profile)
    analytic_volumes = integrate_regen_volumes(profile)
    cad_material_volume_m3 = material_volume * 1.0e-9
    info.update({
        "path": str(path),
        "stl_path": str(stl_path) if stl_path is not None else None,
        "representation": "open_cascade_brep",
        "single_solid": True,
        "valid": True,
        "solid_count": 1,
        "material_volume_mm3": material_volume,
        "material_volume_m3": cad_material_volume_m3,
        "geometry_id": profile_geometry_id,
        "geometry_id_scope": (
            "resolved liner/channel/land/closeout profile only; artifact end "
            "seals, bond overlap, manifolds/ports, and CAD discretization are "
            "reported separately"
        ),
        "cad_linked_mass_status": (
            "unavailable_single_body_contains_artifact_specific_features"
        ),
        "shared_kernel_volume_m3": analytic_volumes.total,
        "cad_minus_shared_kernel_volume_m3": (
            cad_material_volume_m3 - analytic_volumes.total
        ),
        "cad_volume_comparison_scope": (
            "profile metal kernel versus exported single body; end seals, "
            "bond overlaps, profile down-sampling, optional plenums/ports, "
            "and the optional bolted flange make a nonzero delta expected"
        ),
        "coolant_void_volume_mm3": envelope_volume - material_volume,
        "void_fraction": (
            envelope_volume - material_volume
        ) / max(envelope_volume, 1e-9),
        "include_manifolds": bool(include_manifolds),
        "release_mode": release_mode,
        "flow_path_status": (
            "connected_inlet_channels_outlet_with_external_ports"
            if include_manifolds else
            "reference_only_channels_sealed_at_both_ends"
        ),
        "cold_flow_geometry_ready": bool(
            release_mode == "cold_flow" and include_manifolds
            and network_overlaps and min(network_overlaps.values()) > 1.0e-6
        ),
        "cold_flow_release_ready": False,
        "hardware_qualified": False,
        "external_release_blockers": [
            "released port/manifold/channel drawings and tolerance stack",
            "liner/jacket material certificates and bond/process qualification",
            "proof/leak and hydrostatic test evidence",
            "cold-flow distribution and pressure-drop correlation evidence",
            "conjugate heat-transfer, structural-life, and hot-fire evidence",
        ],
        "manifold_metrics": manifold_metrics,
        "network_overlaps": network_overlaps,
        "port_diameters_m": port_diameters,
        "flange": flange_record,
        "union_volume_gate": union_volume_gate,
        "fuse_kernel": fuse_kernel,
        "fuse_healing": fuse_healing,
        "cut_kernel": cut_kernel,
        "cut_healing": cut_healing,
        "final_healing": final_healing,
        "shape_fix": shape_fix,
        "inspection": inspection,
        "step_precision_mode": step_precision_mode,
        "model": (
            "full_n_patterned_ribs_single_solid_with_plenums_and_ports"
            if include_manifolds
            else "full_n_patterned_ribs_single_solid_channels_as_gaps"
        ),
        "units": "CadQuery/OpenCascade millimetres; public API metres",
    })
    return info


def export_regen_brep(
    profile: Any,
    path: str | Path,
    *,
    max_sections: int = 28,
    manifold_length_fraction: float = 0.06,
    end_seal_fraction: float = 0.015,
    port_diameter: float | None = None,
    boolean_clearance: float = 5e-6,
    fuzzy_tolerance_mm: float = 1e-3,
    include_manifolds: bool = False,
    release_mode: str = "reference",
    stl_path: str | Path | None = None,
) -> dict:
    """Build and export one cooling-aware regenerative STEP solid.

    The outer envelope is the fused liner+ribs+jacket material.  One lofted
    passage is circular-patterned by ``channel_count`` and Boolean-cut from
    it, leaving the liner + ribs + jacket as a single B-rep with real channel
    voids — the robust default.

    ``include_manifolds=True`` additionally cuts annular inlet/outlet plenums
    that intersect every passage and radial ports to the exterior, forming a
    connected coolant network.  Those extra curved booleans are markedly less
    robust in OpenCascade (they can leave the body non-manifold or shatter
    it), so they are opt-in; the default ships the topology-checked channel-void
    solid.
    """
    release_mode = str(release_mode).strip().lower().replace("-", "_")
    if release_mode not in {"reference", "cold_flow"}:
        raise ValueError("release_mode must be 'reference' or 'cold_flow'")
    if release_mode == "cold_flow" and not include_manifolds:
        raise ValueError(
            "cold_flow regen export requires include_manifolds=True so every "
            "channel has connected inlet/outlet plenums and external ports"
        )
    cq = _cq()
    data = _clean_profile(profile, max_sections=max_sections)
    x = data["x"]
    r = data["r"]
    t_hot = data["t_hot"]
    w = data["w"]
    h = data["h"]
    t_jacket = data["t_jacket"]
    n_channels = int(profile.channel_count)
    if n_channels < 2:
        raise ValueError("regen B-rep needs at least two channels")
    if not (0.0 < manifold_length_fraction < 0.25):
        raise ValueError("manifold_length_fraction must be in (0, 0.25)")
    if not (0.0 < end_seal_fraction < manifold_length_fraction):
        raise ValueError(
            "end_seal_fraction must be positive and shorter than the manifold"
        )
    if boolean_clearance <= 0.0:
        raise ValueError("boolean_clearance must be positive")

    x_outer, r_outer = normal_offset_contour(
        x, r, t_hot + h + t_jacket
    )
    envelope = _revolve_between(cq, x, r, x_outer, r_outer)
    if not envelope.isValid() or len(envelope.Solids()) != 1:
        raise RuntimeError("failed to construct a valid one-solid wall envelope")
    envelope_volume = float(envelope.Volume())

    length = float(x[-1] - x[0])
    plenum_length = max(
        manifold_length_fraction * length,
        2.5 * float(np.max(h)),
    )
    seal = max(
        end_seal_fraction * length,
        float(np.max(t_jacket)),
    )
    if include_manifolds:
        inlet_lo = float(x[0] + seal)
        inlet_hi = float(min(inlet_lo + plenum_length, x[-1] - 0.4 * length))
        outlet_hi = float(x[-1] - seal)
        outlet_lo = float(max(outlet_hi - plenum_length, x[0] + 0.4 * length))
        channel_lo = 0.5 * (inlet_lo + inlet_hi)
        channel_hi = 0.5 * (outlet_lo + outlet_hi)
        if channel_hi <= channel_lo:
            raise ValueError("no axial room remains between the two manifolds")
    else:
        # No manifolds: passages span nearly the full wall, sealed at the ends.
        channel_lo = float(x[0] + seal)
        channel_hi = float(x[-1] - seal)

    base_channel = _channel_loft(
        cq,
        x=x,
        r=r,
        t_hot=t_hot,
        width=w,
        height=h,
        helix_turns=float(profile.helix_turns),
        n_channels=n_channels,
        x_lo=channel_lo,
        x_hi=channel_hi,
        clearance_m=boolean_clearance,
    )
    if not base_channel.isValid():
        raise RuntimeError("base channel loft is invalid")
    channel_tools = _pattern_wrapped_shapes(base_channel, n_channels)
    body, channel_kernel = _kernel_boolean(
        cq,
        [envelope],
        channel_tools,
        operation="cut",
        fuzzy_tolerance_mm=fuzzy_tolerance_mm,
        glue="off",
    )
    if not body.isValid():
        raise RuntimeError("channel Boolean cut produced an invalid body")

    overlaps: dict = {}
    inlet_diameter = outlet_diameter = None
    inlet_plenum = outlet_plenum = inlet_port = outlet_port = None
    if include_manifolds:
        inlet_plenum = _annular_plenum(
            cq, x, r, t_hot, h, inlet_lo, inlet_hi, boolean_clearance
        )
        outlet_plenum = _annular_plenum(
            cq, x, r, t_hot, h, outlet_lo, outlet_hi, boolean_clearance
        )
        # Sequential cuts are substantially more robust than one compound
        # Boolean for curved annular plenums.
        body = body.cut(inlet_plenum, tol=fuzzy_tolerance_mm)
        body = body.cut(outlet_plenum, tol=fuzzy_tolerance_mm)

        def _port(x_port, angle_deg):
            local_h = float(np.interp(x_port, x, h))
            local_outer = float(np.interp(x_port, x_outer, r_outer))
            local_floor = float(np.interp(x_port, x, r + t_hot))
            diameter = (
                0.75 * local_h
                if port_diameter is None
                else min(float(port_diameter), 0.90 * local_h)
            )
            if diameter <= 0.0:
                raise ValueError("port diameter must be positive")
            radius_mm = 0.5 * diameter * _MM
            start_radius_mm = (local_outer + diameter) * _MM
            end_radius_mm = (local_floor + 0.25 * local_h) * _MM
            length_mm = start_radius_mm - end_radius_mm
            theta = math.radians(angle_deg)
            outward = np.array([0.0, math.cos(theta), math.sin(theta)])
            start = np.array([x_port * _MM, 0.0, 0.0]) + outward * start_radius_mm
            return cq.Solid.makeCylinder(
                radius_mm,
                length_mm,
                pnt=tuple(map(float, start)),
                dir=tuple(map(float, -outward)),
            ), diameter

        inlet_x = 0.5 * (inlet_lo + inlet_hi)
        outlet_x = 0.5 * (outlet_lo + outlet_hi)
        inlet_port, inlet_diameter = _port(inlet_x, 0.0)
        outlet_port, outlet_diameter = _port(outlet_x, 180.0)
        body = body.cut(inlet_port, tol=fuzzy_tolerance_mm)
        body = body.cut(outlet_port, tol=fuzzy_tolerance_mm).clean()

    solids = body.Solids()
    if not solids:
        raise RuntimeError("regen Boolean model produced no solids")
    # OCC fuzzy booleans on curved revolved faces can shed near-zero sliver
    # fragments alongside the real body.  Keep the dominant manifold solid and
    # tolerate only negligible slivers; a genuine split (a real second solid)
    # still fails.
    manifold = max(solids, key=lambda s: float(s.Volume()))
    manifold_volume = float(manifold.Volume())
    sliver_volume = sum(abs(float(s.Volume())) for s in solids if s is not manifold)
    if not manifold.isValid() or sliver_volume > 1e-4 * max(manifold_volume, 1e-12):
        volumes = sorted((float(s.Volume()) for s in solids), reverse=True)
        raise RuntimeError(
            "regen Boolean model is not one valid solid "
            f"(solid_count={len(solids)}, volumes_mm3={volumes[:8]})"
        )
    body = manifold

    if include_manifolds:
        # Connectivity checks on one representative passage are sufficient
        # because the circular pattern and annular plenums are exact symmetries.
        overlaps = {
            "channel_to_inlet_plenum_mm3": float(base_channel.intersect(inlet_plenum).Volume()),
            "channel_to_outlet_plenum_mm3": float(base_channel.intersect(outlet_plenum).Volume()),
            "inlet_port_to_plenum_mm3": float(inlet_port.intersect(inlet_plenum).Volume()),
            "outlet_port_to_plenum_mm3": float(outlet_port.intersect(outlet_plenum).Volume()),
        }
        if any(value <= 1e-6 for value in overlaps.values()):
            raise RuntimeError(f"coolant network is not fully connected: {overlaps}")

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(body, str(path), exportType="STEP")
    if stl_path is not None:
        stl_path = Path(stl_path).expanduser().resolve()
        cq.exporters.export(body, str(stl_path), exportType="STL")

    inspection = inspect_regen_step(path)
    if not inspection["valid"] or not inspection["single_solid"]:
        raise RuntimeError(f"STEP re-import validation failed: {inspection}")
    body_volume = float(body.Volume())
    removed_volume = envelope_volume - body_volume
    profile_geometry_id = regen_geometry_id(profile)
    analytic_volumes = integrate_regen_volumes(profile)
    cad_material_volume_m3 = body_volume * 1.0e-9
    return {
        "step_path": str(path),
        "stl_path": str(stl_path) if stl_path is not None else None,
        "representation": "open_cascade_brep",
        "single_solid": True,
        "valid": True,
        "channel_count": n_channels,
        "loft_sections": int(np.count_nonzero(
            (x >= channel_lo) & (x <= channel_hi)
        )),
        "helix_turns": float(profile.helix_turns),
        "include_manifolds": bool(include_manifolds),
        "release_mode": release_mode,
        "flow_path_status": (
            "connected_inlet_channels_outlet_with_external_ports"
            if include_manifolds else
            "reference_only_channels_sealed_at_both_ends"
        ),
        "cold_flow_geometry_ready": bool(
            release_mode == "cold_flow" and include_manifolds
            and overlaps and min(overlaps.values()) > 1.0e-6
        ),
        "cold_flow_release_ready": False,
        "hardware_qualified": False,
        "external_release_blockers": [
            "released port/manifold/channel drawings and tolerance stack",
            "liner/jacket material certificates and bond/process qualification",
            "proof/leak and hydrostatic test evidence",
            "cold-flow distribution and pressure-drop correlation evidence",
            "conjugate heat-transfer, structural-life, and hot-fire evidence",
        ],
        "manifold_length_m": float(plenum_length) if include_manifolds else None,
        "end_seal_length_m": float(seal),
        "inlet_port_diameter_m": float(inlet_diameter) if inlet_diameter else None,
        "outlet_port_diameter_m": float(outlet_diameter) if outlet_diameter else None,
        "envelope_volume_mm3": envelope_volume,
        "solid_volume_mm3": body_volume,
        "solid_volume_m3": cad_material_volume_m3,
        "geometry_id": profile_geometry_id,
        "geometry_id_scope": (
            "resolved liner/channel/land/closeout profile only; artifact end "
            "seals, manifolds/ports, and CAD discretization are reported "
            "separately"
        ),
        "cad_linked_mass_status": (
            "unavailable_single_body_contains_artifact_specific_features"
        ),
        "shared_kernel_volume_m3": analytic_volumes.total,
        "cad_minus_shared_kernel_volume_m3": (
            cad_material_volume_m3 - analytic_volumes.total
        ),
        "cad_volume_comparison_scope": (
            "profile metal kernel versus exported single body; end seals, "
            "profile down-sampling, and optional plenums/ports make a nonzero "
            "delta expected"
        ),
        "coolant_void_volume_mm3": removed_volume,
        "network_overlaps": overlaps,
        "channel_boolean_kernel": channel_kernel,
        "inspection": inspection,
        "units": "CadQuery kernel/STEP millimetres; public API metres",
        "model": ("fused_liner_ribs_jacket_with_manifolds_and_ports"
                  if include_manifolds else
                  "fused_liner_ribs_jacket_with_lofted_passage_voids"),
    }
